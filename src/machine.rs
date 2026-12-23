//! Resources of the machine we run on. No external programs are called.

use std::sync::OnceLock;
use std::time::Instant;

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
}

/// Bytes of the disk probe's small writes. They show what every write costs regardless of its size
/// (about 0.05 s on a hard disk).
const SMALL_WRITE: usize = 1 << 20;
const SMALL_WRITES: usize = 2;

/// Bytes of the large writes that are timed, and how many. Other programs can only make the disk look
/// slower, so the fastest counts: 6 of 300 probes of a hard disk were more than 30% off.
const LARGE_WRITE: usize = 16 << 20;
const LARGE_WRITES: usize = 4;

/// The disk is too slow for large writes in the time of the probe if no small one took less than
/// this, in seconds. (On a busy hard disk single ones took up to 0.7 s.)
const SLOW_SMALL_WRITE_S: f64 = 0.25;

/// Share of a large write's time that may count as its fixed cost: small writes vary too much to
/// trust them further.
const FIXED_SHARE: f64 = 0.2;

/// Pieces of 8 MB the disk probe reads back; the fastest counts.
const PROBE_READS: usize = 4;

/// The disk probe begins no further write after this many seconds, and no further read after this many
/// seconds of reading (usually 0.2 s are enough). A step that has begun is not interrupted.
const WRITE_LIMIT_S: f64 = 1.5;
const READ_LIMIT_S: f64 = 1.0;

/// Reading counts as at most this many times as fast as writing: drives may read back what was just
/// written from their cache.
const READ_OVER_WRITE: f64 = 1.5;

static DISK_SPEED: OnceLock<Result<DiskSpeed, String>> = OnceLock::new();

/// How fast scratch files are read and written, or why none can be written. Measured the first time
/// it is asked, which takes about 1 s on a hard disk: ask only if the calculation does not fit in
/// memory. A slow or busy disk is no error, its low speed makes plans that use it expensive.
pub fn disk_speed() -> Result<DiskSpeed, String> {
    DISK_SPEED.get_or_init(probe_disk).clone()
}

/// Why scratch files cannot be written, if it was tried and failed.
pub fn disk_unusable() -> Option<&'static str> {
    DISK_SPEED.get()?.as_ref().err().map(String::as_str)
}

/// Times the disk, not the caches in front of it: the data are random (some file systems and drives
/// compress), every write is timed until the drive confirms that it is stored, and the operating
/// system forgets the data before they are read back.
fn probe_disk() -> Result<DiskSpeed, String> {
    let start = Instant::now();
    let mut data = vec![0.0; LARGE_WRITE / 8];
    let mut state = std::process::id() as u64;
    let f = crate::scratch::Scratch::new((1 << 30) / 8)?;
    let mut at = 0;
    let mut write = |bytes: usize| -> Result<f64, String> {
        let values = &mut data[..bytes / 8];
        fill_random(values, &mut state);
        let t = Instant::now();
        f.write(at, values)?;
        f.flush()?;
        at += values.len();
        Ok(t.elapsed().as_secs_f64())
    };
    let (mut small, mut large) = (f64::INFINITY, f64::INFINITY);
    let (mut smalls, mut larges) = (0, 0);
    while smalls == 0 || (larges < LARGE_WRITES && start.elapsed().as_secs_f64() < WRITE_LIMIT_S) {
        if smalls < SMALL_WRITES || small > SLOW_SMALL_WRITE_S {
            small = small.min(write(SMALL_WRITE)?);
            smalls += 1;
        } else {
            large = large.min(write(LARGE_WRITE)?);
            larges += 1;
        }
    }
    let write_s_per_byte = if larges > 0 {
        (large - small.min(FIXED_SHARE * large)) / LARGE_WRITE as f64
    } else {
        small / SMALL_WRITE as f64
    };

    let written = at;
    let piece = written.min(1 << 20);
    let mut read = f64::INFINITY;
    let start = Instant::now();
    for i in 0..PROBE_READS.min(written / piece) {
        if i > 0 && start.elapsed().as_secs_f64() > READ_LIMIT_S {
            break;
        }
        let t = Instant::now();
        f.read(i * piece, &mut data[..piece])?;
        read = read.min(t.elapsed().as_secs_f64());
    }
    let read_s_per_byte = (read / (piece * 8) as f64).max(write_s_per_byte / READ_OVER_WRITE);
    Ok(DiskSpeed { read_s_per_byte, write_s_per_byte })
}

/// Fill `out` with random bits (splitmix64), which cannot be compressed.
fn fill_random(out: &mut [f64], state: &mut u64) {
    for x in out {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        *x = f64::from_bits(z ^ (z >> 31));
    }
}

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
