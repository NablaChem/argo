//! Parallel loops: the only places where work is spread over cores.
//!
//! Edges run inside the planner's thread pool (rayon, work stealing), sized to the cores the plan
//! offers. A heavy edge parallelizes its outermost loop with one of the functions below; everything
//! inside stays sequential code. Items are handed out one at a time, so cores that finish early
//! (or are slower, as efficiency cores are) take over work from the others; loops are best ordered
//! with the most expensive items first. With one core the loops run plainly in order.
//!
//! How well an edge's loop scales is part of that edge's cost model: [`wall_time`].

use std::sync::Mutex;

use rayon::prelude::*;

/// Cores of the pool the caller runs on.
pub fn cores() -> usize {
    rayon::current_num_threads()
}

/// Run `f(i)` for every `i` in `0..n`.
pub fn for_each(n: usize, f: impl Fn(usize) + Sync + Send) {
    if cores() == 1 {
        (0..n).for_each(f);
    } else {
        (0..n).into_par_iter().with_max_len(1).for_each(f);
    }
}

/// `f(i)` for every `i` in `0..n`, in order.
pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if cores() == 1 { (0..n).map(f).collect() } else { (0..n).into_par_iter().with_max_len(1).map(f).collect() }
}

/// Run `f(state, i)` for every `i` in `0..n`, with scratch space `state` of its own for every core
/// that takes part (made by `init` when the core takes its first item). Returns these states.
pub fn for_each_with<S: Send>(
    n: usize,
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize) + Sync + Send,
) -> Vec<S> {
    if cores() == 1 {
        let mut state = init();
        (0..n).for_each(|i| f(&mut state, i));
        return vec![state];
    }
    let slots: Vec<Mutex<Option<S>>> = (0..cores()).map(|_| Mutex::new(None)).collect();
    (0..n).into_par_iter().with_max_len(1).for_each(|i| {
        // Each core locks only its own slot: never contended.
        let core = rayon::current_thread_index().expect("par: loop outside its pool");
        let mut slot = slots[core].lock().unwrap();
        f(slot.get_or_insert_with(&init), i);
    });
    slots.into_iter().filter_map(|s| s.into_inner().unwrap()).collect()
}

/// Sum over `i` in `0..n` of contributions that `f(acc, i)` adds into an accumulator: every core
/// that takes part gets its own accumulator (made by `zero`), and these are added up with `add` at
/// the end. Use it where items add into the same result (J and K over integral blocks); the extra
/// memory is one accumulator per core.
pub fn accumulate<A: Send>(
    n: usize,
    zero: impl Fn() -> A + Sync + Send,
    f: impl Fn(&mut A, usize) + Sync + Send,
    add: impl Fn(&mut A, A) + Sync + Send,
) -> A {
    let parts = for_each_with(n, &zero, f);
    if parts.len() == 1 {
        return parts.into_iter().next().unwrap();
    }
    parts
        .into_par_iter()
        .reduce_with(|mut a, b| {
            add(&mut a, b);
            a
        })
        .unwrap_or_else(zero)
}

/// Accumulators of every core kept over several parallel loops (e.g. one loop per piece of data
/// read from disk), added up once at the end.
pub struct Accumulators<A> {
    slots: Vec<Mutex<Option<A>>>,
}

impl<A: Send> Accumulators<A> {
    pub fn new() -> Self {
        Accumulators { slots: (0..cores()).map(|_| Mutex::new(None)).collect() }
    }

    /// Run `f(acc, i)` for every `i` in `0..n`, adding into the accumulator of the core that runs
    /// it (made by `zero` when first needed).
    pub fn run(&self, n: usize, zero: impl Fn() -> A + Sync + Send, f: impl Fn(&mut A, usize) + Sync + Send) {
        let item = |i: usize| {
            let core =
                if cores() == 1 { 0 } else { rayon::current_thread_index().expect("par: loop outside its pool") };
            let mut slot = self.slots[core].lock().unwrap();
            f(slot.get_or_insert_with(&zero), i);
        };
        if cores() == 1 {
            (0..n).for_each(item);
        } else {
            (0..n).into_par_iter().with_max_len(1).for_each(item);
        }
    }

    /// The sum of all accumulators, or `zero()` if no item ran.
    pub fn finish(self, zero: impl Fn() -> A, add: impl Fn(&mut A, A) + Sync + Send) -> A {
        let parts: Vec<A> = self.slots.into_iter().filter_map(|s| s.into_inner().unwrap()).collect();
        if parts.len() <= 1 {
            return parts.into_iter().next().unwrap_or_else(zero);
        }
        parts
            .into_par_iter()
            .reduce_with(|mut a, b| {
                add(&mut a, b);
                a
            })
            .unwrap()
    }
}

impl<A: Send> Default for Accumulators<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// Element-wise `a += b`, in parallel for long slices.
pub fn add_into(a: &mut [f64], b: &[f64]) {
    const CHUNK: usize = 1 << 14;
    if cores() == 1 || a.len() < 2 * CHUNK {
        a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
    } else {
        a.par_chunks_mut(CHUNK)
            .zip(b.par_chunks(CHUNK))
            .for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(x, y)| *x += y));
    }
}

/// A slice that several items write to at once, each to positions no other item writes: for loops
/// whose items fill disjoint parts of one array.
pub struct Disjoint<'a, T> {
    ptr: *mut T,
    len: usize,
    _slice: std::marker::PhantomData<&'a mut [T]>,
}

unsafe impl<T: Send> Sync for Disjoint<'_, T> {}
unsafe impl<T: Send> Send for Disjoint<'_, T> {}

impl<'a, T> Disjoint<'a, T> {
    pub fn new(slice: &'a mut [T]) -> Self {
        Disjoint { ptr: slice.as_mut_ptr(), len: slice.len(), _slice: std::marker::PhantomData }
    }

    /// Write `v` at `i`.
    ///
    /// # Safety
    /// No other item reads or writes position `i` while the loop runs.
    #[inline(always)]
    pub unsafe fn write(&self, i: usize, v: T) {
        assert!(i < self.len);
        unsafe { self.ptr.add(i).write(v) }
    }

    /// The positions `start..start + len` as a slice.
    ///
    /// # Safety
    /// No other item reads or writes these positions while the loop runs.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }
}

/// A matrix that several items add into at once, each to elements no other item touches: for loops
/// whose items fill disjoint blocks (shell pairs), which then need no copy of it per core.
pub struct DisjointMat<'a> {
    ptr: *mut f64,
    rows: usize,
    cols: usize,
    stride: isize,
    _mat: std::marker::PhantomData<&'a mut faer::Mat<f64>>,
}

unsafe impl Sync for DisjointMat<'_> {}
unsafe impl Send for DisjointMat<'_> {}

impl<'a> DisjointMat<'a> {
    pub fn new(m: &'a mut faer::Mat<f64>) -> Self {
        let (rows, cols, stride) = (m.nrows(), m.ncols(), m.col_stride());
        DisjointMat { ptr: m.as_ptr_mut(), rows, cols, stride, _mat: std::marker::PhantomData }
    }

    /// Add `v` to the element (r, c).
    ///
    /// # Safety
    /// No other item reads or writes the element (r, c) while the loop runs.
    #[inline(always)]
    pub unsafe fn add(&self, r: usize, c: usize, v: f64) {
        assert!(r < self.rows && c < self.cols);
        unsafe { *self.ptr.offset(r as isize + c as isize * self.stride) += v }
    }

    /// Column `c`.
    ///
    /// # Safety
    /// No other item reads or writes the column while the loop runs.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn col(&self, c: usize) -> &mut [f64] {
        assert!(c < self.cols);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.offset(c as isize * self.stride), self.rows) }
    }
}

/// Wall time of a loop that takes `serial_s` on one core, spread over `cores`. The machine says
/// how much those cores compute together ([`crate::machine::capacity`], in units of one core);
/// the edge that runs the loop knows which share of every core beyond the first its loop puts to
/// use (`efficiency`: below 1 for loops limited by memory bandwidth, extra accumulators or too few
/// items) and passes it here.
pub fn wall_time(serial_s: f64, cores: usize, efficiency: f64) -> f64 {
    serial_s / (1.0 + efficiency * (crate::machine::capacity(cores.max(1)) - 1.0))
}

/// The number of cores, up to `offered`, for which `time` is least, and that time.
pub fn best_cores(offered: usize, time: impl Fn(usize) -> f64) -> (usize, f64) {
    (1..=offered.max(1)).map(|c| (c, time(c))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap()
}

/// Time per element of an accumulator a further core zeroes and adds up.
pub const SECONDS_PER_ACCUMULATED: f64 = 1e-9;

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(n: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()
    }

    #[test]
    fn accumulate_adds_every_item_once_on_any_number_of_cores() {
        for n in [1, 3] {
            let sum = pool(n).install(|| {
                let add = |a: &mut Vec<u64>, b: Vec<u64>| a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                accumulate(1000, || vec![0u64; 2], |a, i| a[i % 2] += i as u64, add)
            });
            assert_eq!(sum, [(0..1000).step_by(2).sum::<u64>(), (1..1000).step_by(2).sum::<u64>()]);
        }
    }

    #[test]
    fn accumulators_add_every_item_of_every_loop_once() {
        for n in [1, 3] {
            let sum = pool(n).install(|| {
                let acc = Accumulators::new();
                acc.run(100, || 0u64, |a, i| *a += i as u64);
                acc.run(10, || 0u64, |a, i| *a += 1000 * i as u64);
                acc.finish(|| 0, |a, b| *a += b)
            });
            assert_eq!(sum, 4950 + 45000);
        }
    }

    #[test]
    fn map_keeps_the_order_of_the_items() {
        assert_eq!(pool(3).install(|| map(100, |i| i * i)), (0..100).map(|i| i * i).collect::<Vec<_>>());
    }

    #[test]
    fn disjoint_writes_fill_the_whole_slice() {
        let mut v = vec![0usize; 1000];
        let d = Disjoint::new(&mut v);
        pool(3).install(|| for_each(1000, |i| unsafe { d.write(i, 2 * i) }));
        assert!(v.iter().enumerate().all(|(i, &x)| x == 2 * i));
    }

    #[test]
    fn disjoint_blocks_of_a_matrix_are_added_in_place() {
        // 5 rows: columns may be padded.
        let mut m = faer::Mat::from_fn(5, 40, |r, c| (r * c) as f64);
        let d = DisjointMat::new(&mut m);
        pool(3).install(|| for_each(200, |i| unsafe { d.add(i % 5, i / 5, i as f64) }));
        assert_eq!(m, faer::Mat::from_fn(5, 40, |r, c| (r * c + 5 * c + r) as f64));
    }

    #[test]
    fn best_cores_minimize_the_time() {
        assert_eq!(best_cores(10, |c| (c as f64 - 3.0).abs()), (3, 0.0));
    }

    #[test]
    fn wall_time_is_serial_time_on_one_core() {
        assert_eq!(wall_time(2.0, 1, 0.5), 2.0);
        assert!(wall_time(2.0, 3, 0.5) < 2.0);
    }
}
