//! Scratch files: numbers that do not fit in memory, kept on disk in the current directory.
//!
//! A scratch file is created in the working directory and removed from it right away: it has no
//! name, so nothing is left behind however the run ends, and its space returns when the run ends.
//! Plans use them only if nothing fits in memory. The operating system may still keep part of them in
//! memory that is free at the moment (on Linux; on macOS its file cache is bypassed): reads and
//! writes then cost less than [`crate::machine::disk_speed`] says.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A nameless file of f64 values in the current directory.
pub struct Scratch {
    file: File,
    len: usize,
    /// The name it had for a moment.
    name: String,
}

static COUNT: AtomicUsize = AtomicUsize::new(0);

impl Scratch {
    /// A scratch file for `len` values (space is taken as they are written).
    pub fn new(len: usize) -> Result<Scratch, String> {
        let name = format!(".argo-scratch-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&name)
            .map_err(|e| format!("cannot create a scratch file in the current directory: {e}"))?;
        std::fs::remove_file(&name).map_err(|e| format!("cannot unlink scratch file {name}: {e}"))?;
        uncached(&file);
        Ok(Scratch { file, len, name })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Write `values` from position `at` on.
    pub fn write(&self, at: usize, values: &[f64]) -> Result<(), String> {
        assert!(at + values.len() <= self.len, "scratch write past the end");
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 8) };
        self.file
            .write_all_at(bytes, at as u64 * 8)
            .map_err(|e| format!("scratch file {} write failed (disk full?): {e}", self.name))
    }

    /// Wait until everything written is stored on the drive (not only in its cache) and drop it from
    /// the operating system's file cache: reading it again reads the disk.
    pub fn flush(&self) -> Result<(), String> {
        self.file.sync_data().map_err(|e| format!("scratch file {} write failed (disk full?): {e}", self.name))?;
        uncached(&self.file);
        Ok(())
    }

    /// Read `out.len()` values from position `at` on.
    pub fn read(&self, at: usize, out: &mut [f64]) -> Result<(), String> {
        assert!(at + out.len() <= self.len, "scratch read past the end");
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 8) };
        self.file.read_exact_at(bytes, at as u64 * 8).map_err(|e| format!("scratch file read failed: {e}"))
    }

    /// Read the pieces (position, length) in order and hand each to `f`, reading the next piece
    /// while `f` works on the current one, so that reading and computing overlap.
    pub fn stream<E: Send + From<String>>(
        &self,
        pieces: &[(usize, usize)],
        mut f: impl FnMut(usize, &[f64]) -> Result<(), E>,
    ) -> Result<(), E> {
        let largest = pieces.iter().map(|p| p.1).max().unwrap_or(0);
        let (full_tx, full_rx) = std::sync::mpsc::sync_channel::<Result<Vec<f64>, String>>(1);
        let (empty_tx, empty_rx) = std::sync::mpsc::channel::<Vec<f64>>();
        for _ in 0..2 {
            empty_tx.send(vec![0.0; largest]).unwrap();
        }
        std::thread::scope(|s| {
            s.spawn(move || {
                for &(at, len) in pieces {
                    let Ok(mut buf) = empty_rx.recv() else { return };
                    let r = self.read(at, &mut buf[..len]).map(|_| buf);
                    if full_tx.send(r).is_err() {
                        return;
                    }
                }
            });
            for (i, &(_, len)) in pieces.iter().enumerate() {
                let buf = full_rx.recv().unwrap()?;
                f(i, &buf[..len])?;
                let _ = empty_tx.send(buf);
            }
            drop(empty_tx);
            Ok(())
        })
    }
}

/// Bypass the operating system's file cache for `file`. On Linux this only drops what is in the
/// cache and already stored on the drive.
fn uncached(file: &File) {
    use std::os::fd::AsRawFd;
    #[cfg(target_os = "macos")]
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
    #[cfg(target_os = "linux")]
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_files_leave_nothing_in_the_directory_and_return_what_was_written() {
        let s = Scratch::new(1000).unwrap();
        assert!(!std::path::Path::new(&s.name).exists(), "a scratch file is visible in the directory");
        let v: Vec<f64> = (0..1000).map(|i| i as f64).collect();
        s.write(0, &v[..600]).unwrap();
        s.write(600, &v[600..]).unwrap();
        let mut out = vec![0.0; 300];
        s.read(500, &mut out).unwrap();
        assert_eq!(out, v[500..800]);
    }

    #[test]
    fn streaming_hands_over_every_piece_in_order() {
        let s = Scratch::new(100).unwrap();
        let v: Vec<f64> = (0..100).map(|i| i as f64).collect();
        s.write(0, &v).unwrap();
        let pieces = [(0, 10), (10, 40), (50, 50)];
        let mut seen = Vec::new();
        s.stream(&pieces, |i, x| -> Result<(), String> {
            seen.push((i, x.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[1].1, v[10..50]);
        assert_eq!(seen[2].1, v[50..]);
    }
}
