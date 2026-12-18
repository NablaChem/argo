//! Resources of the machine we run on. No external programs are called.

/// Fraction of physical memory a plan may use; the rest stays with the operating system and
/// other programs (a plan that fills all of it swaps and runs orders of magnitude slower).
const USABLE_FRACTION: f64 = 0.75;

/// Cores a plan may use: `ARGO_CORES` if set, else every core the operating system gives this
/// process (on Linux this respects CPU affinity and cgroup limits).
pub fn cores() -> Result<usize, String> {
    match std::env::var("ARGO_CORES") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(format!("ARGO_CORES must be a positive number of cores, not '{v}'")),
        },
        Err(_) => Ok(std::thread::available_parallelism().map_or(1, |n| n.get())),
    }
}

/// Speed of an efficiency core relative to a performance core in argo's loops, on machines that
/// have both (Apple silicon). Measured on an Apple M4 (integral loops, 4 against 10 cores): 0.33.
const EFFICIENCY_CORE_SPEED: f64 = 0.33;

/// What `cores` cores of this machine can compute, in units of its fastest core. The operating
/// system puts busy threads on the fastest cores first.
pub fn capacity(cores: usize) -> f64 {
    let fast = fast_cores().unwrap_or(cores);
    cores.min(fast) as f64 + EFFICIENCY_CORE_SPEED * cores.saturating_sub(fast) as f64
}

/// The same for loops split evenly over the cores (dense linear algebra): only the fastest cores
/// add to it, slower ones would hold up the others.
pub fn capacity_evenly_split(cores: usize) -> f64 {
    cores.min(fast_cores().unwrap_or(cores)) as f64
}

/// Number of performance cores, if the machine has cores of different speeds.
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
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Memory a plan may use: `ARGO_MEMORY` if set (e.g. `2GB`, `512MB`), else a fixed fraction of
/// physical memory. Setting it below the physical memory makes argo plan as on a smaller machine.
pub fn memory() -> Result<u64, String> {
    match std::env::var("ARGO_MEMORY") {
        Ok(v) => parse_bytes(&v).ok_or_else(|| format!("ARGO_MEMORY must be a size such as 2GB or 512MB, not '{v}'")),
        Err(_) => Ok(usable_memory_bytes()),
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
    (number.is_finite() && number > 0.0).then(|| (number * scale) as u64)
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
        assert!(super::cores().unwrap() >= 1);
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
