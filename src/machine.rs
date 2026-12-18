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

/// Memory a plan may use: a fixed fraction of physical memory.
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
    fn plans_may_use_at_least_one_core() {
        assert!(super::cores().unwrap() >= 1);
    }

    #[test]
    fn plans_may_use_three_quarters_of_physical_memory() {
        assert!(super::physical_memory_bytes() > 1 << 30);
        assert_eq!(super::usable_memory_bytes(), (super::physical_memory_bytes() as f64 * 0.75) as u64);
    }
}
