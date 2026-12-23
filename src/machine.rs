//! Resources of the machine we run on. No external programs are called.

/// Fraction of physical memory a plan may use; the rest stays with the operating system and
/// other programs (a plan that fills all of it swaps and runs orders of magnitude slower).
const USABLE_FRACTION: f64 = 0.75;

/// Cores a plan may use unless told otherwise (`--max-cores`): every core the operating system
/// gives this process (on Linux this respects CPU affinity and cgroup limits).
pub fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// What a slower core adds in argo's loops, in units of a fast one: the second hardware thread of
/// a core (or an efficiency core). Measured on a Ryzen 5 3600 (6 cores, 12 threads; integral, J/K
/// and derivative loops on 6 against 10 threads): 0.25.
const SLOW_CORE_SPEED: f64 = 0.25;

/// What `cores` cores of this machine can compute, in units of its fastest core. The operating
/// system puts busy threads on the fastest cores first.
pub fn capacity(cores: usize) -> f64 {
    let fast = fast_cores().unwrap_or(cores);
    cores.min(fast) as f64 + SLOW_CORE_SPEED * cores.saturating_sub(fast) as f64
}

/// The same for loops split evenly over the cores (dense linear algebra): only the fastest cores
/// add to it, slower ones would hold up the others.
pub fn capacity_evenly_split(cores: usize) -> f64 {
    cores.min(fast_cores().unwrap_or(cores)) as f64
}

/// Number of performance cores, if the machine has cores of different speeds; on Linux the
/// physical cores, if they run several hardware threads each.
fn fast_cores() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let get = |name: &std::ffi::CStr| {
            let mut v: u32 = 0;
            let mut len = std::mem::size_of::<u32>();
            let r = unsafe {
                libc::sysctlbyname(name.as_ptr(), &mut v as *mut u32 as *mut _, &mut len, std::ptr::null_mut(), 0)
            };
            (r == 0).then_some(v as usize)
        };
        if get(c"hw.nperflevels")? > 1 { get(c"hw.perflevel0.physicalcpu") } else { None }
    }
    #[cfg(target_os = "linux")]
    {
        static CORES: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *CORES.get_or_init(|| {
            // One line per hardware thread: the threads of its core.
            let siblings: Vec<String> = (0..)
                .map_while(|i| {
                    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list"))
                        .ok()
                })
                .collect();
            let physical = siblings.iter().collect::<std::collections::HashSet<_>>().len();
            (0 < physical && physical < siblings.len()).then_some(physical)
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Memory a plan may use unless told otherwise (`--max-memory`): a fixed fraction of physical
/// memory.
pub fn memory() -> u64 {
    usable_memory_bytes()
}

/// Disk space left free for the operating system and other programs.
const DISK_RESERVE: u64 = 1_000_000_000;

/// Scratch space a plan may use in the current directory unless told otherwise (`--max-disk`):
/// the free space of its file system less a small reserve.
pub fn disk() -> u64 {
    free_disk_bytes().saturating_sub(DISK_RESERVE)
}

/// Free space of the file system of the current directory, or 0 if unknown.
fn free_disk_bytes() -> u64 {
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    let r = unsafe { libc::statvfs(c".".as_ptr(), &mut s) };
    if r == 0 { s.f_bavail as u64 * s.f_frsize as u64 } else { 0 }
}

/// Seconds per byte of reading and of writing scratch files.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiskSpeed {
    pub read_s_per_byte: f64,
    pub write_s_per_byte: f64,
    /// Extra seconds of each separate write (small scattered writes cost more than their bytes).
    pub write_latency_s: f64,
}

impl DiskSpeed {
    /// Seconds to write `bytes` in `writes` separate writes.
    pub fn write_s(&self, bytes: f64, writes: f64) -> f64 {
        bytes * self.write_s_per_byte + writes * self.write_latency_s
    }
}

/// Bytes the disk probe writes and reads back. Eight times as many gave the same speed of writing and a
/// quarter more of reading, but took 0.4 s: planning must be quick (issue #28).
const PROBE_BYTES: usize = 32 << 20;

/// How fast scratch files are read and written, measured by writing and reading back a scratch file
/// of 32 MB (about 0.05 s on a fast SSD). Not kept: the planner measures when it offers the disk.
pub fn disk_speed() -> Result<DiskSpeed, String> {
    // Values per piece: 8 MB, large enough for full-speed transfers; with the reader's two
    // pieces the probe holds 24 MB.
    let piece = 1 << 20;
    let n = PROBE_BYTES / 8;
    let f = crate::scratch::Scratch::new(n)?;
    let data: Vec<f64> = (0..piece).map(|i| i as f64 * 1.000001).collect();
    let t = std::time::Instant::now();
    for at in (0..n).step_by(piece) {
        f.write(at, &data[..piece.min(n - at)])?;
    }
    let write = t.elapsed().as_secs_f64();
    let pieces: Vec<(usize, usize)> = (0..n).step_by(piece).map(|at| (at, piece.min(n - at))).collect();
    let t = std::time::Instant::now();
    f.stream(&pieces, |_, _| -> Result<(), String> { Ok(()) })?;
    let read = t.elapsed().as_secs_f64();
    let b = PROBE_BYTES as f64;
    let (read_s_per_byte, write_s_per_byte) = (read / b, write / b);
    // Separate writes of 16 kB, a strip per 128 kB, as rows of a matrix written a block of columns
    // at a time.
    let small = 2048;
    let t = std::time::Instant::now();
    for i in 0..LATENCY_WRITES {
        f.write(i * (1 << 14), &data[..small])?;
    }
    let each = t.elapsed().as_secs_f64() / LATENCY_WRITES as f64;
    let write_latency_s = (each - (small * 8) as f64 * write_s_per_byte).max(0.0);
    Ok(DiskSpeed { read_s_per_byte, write_s_per_byte, write_latency_s })
}

/// Small writes the disk probe times.
const LATENCY_WRITES: usize = 200;

/// A size in bytes: a number, optionally followed by kB, MB, GB or TB (powers of 1000; KiB, MiB,
/// GiB, TiB for powers of 1024). The letters are not case sensitive and the B may be left out.
pub fn parse_bytes(text: &str) -> Option<u64> {
    let t = text.trim().to_ascii_lowercase();
    let split = t.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(t.len());
    let (number, unit) = t.split_at(split);
    let number: f64 = number.trim().parse().ok()?;
    let unit = unit.trim();
    let unit = unit.strip_suffix('b').unwrap_or(unit);
    let scale = match unit {
        "" => 1.0,
        "k" => 1e3,
        "m" => 1e6,
        "g" => 1e9,
        "t" => 1e12,
        "ki" => 1024.0,
        "mi" => 1024.0f64.powi(2),
        "gi" => 1024.0f64.powi(3),
        "ti" => 1024.0f64.powi(4),
        _ => return None,
    };
    (number.is_finite() && number > 0.0).then_some((number * scale) as u64)
}

/// A fixed fraction of physical memory.
pub fn usable_memory_bytes() -> u64 {
    (physical_memory_bytes() as f64 * USABLE_FRACTION) as u64
}

/// Physical memory in bytes, or 0 if unknown.
pub fn physical_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let r = unsafe {
            libc::sysctlbyname(c"hw.memsize".as_ptr(), &mut v as *mut u64 as *mut _, &mut len, std::ptr::null_mut(), 0)
        };
        if r == 0 { v } else { 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && size > 0 { pages as u64 * size as u64 } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn one_core_is_one_unit_of_capacity_and_more_cores_add_to_it() {
        assert_eq!(super::capacity(1), 1.0);
        assert!(super::capacity(2) > super::capacity(1));
    }

    #[test]
    fn plans_may_use_at_least_one_core() {
        assert!(super::cores() >= 1);
    }

    #[test]
    fn sizes_are_read_in_decimal_and_binary_units() {
        assert_eq!(super::parse_bytes("2GB"), Some(2_000_000_000));
        assert_eq!(super::parse_bytes("512 mb"), Some(512_000_000));
        assert_eq!(super::parse_bytes("1GiB"), Some(1 << 30));
        assert_eq!(super::parse_bytes("1.5g"), Some(1_500_000_000));
        assert_eq!(super::parse_bytes("4096"), Some(4096));
        assert_eq!(super::parse_bytes("lots"), None);
        assert_eq!(super::parse_bytes("-1GB"), None);
    }

    #[test]
    fn plans_may_use_three_quarters_of_physical_memory() {
        assert!(super::physical_memory_bytes() > 1 << 30);
        assert_eq!(super::usable_memory_bytes(), (super::physical_memory_bytes() as f64 * 0.75) as u64);
    }
}
