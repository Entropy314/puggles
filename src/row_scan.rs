//! CPU map-reduce evaluation for objectives that scan a dataset.
//!
//! Evaluating one solution at a time streams the whole dataset once per solution, so a large
//! dataset makes evaluation memory-bandwidth bound (at 1 GB, 100 solutions read ~90 GB per
//! generation). [`RowScanEvaluator`] instead walks the rows once per generation: Rayon threads
//! take blocks of rows, and for each row every solution's accumulator is updated while the row is
//! still in cache. It is the CPU counterpart of `GpuEvaluator::with_partials`.
//!
//! Attach it like any device backend and run in `ExecutionMode::GPU` (meaning "use the attached
//! batch evaluator") or `ExecutionMode::Auto`. If your objective is built from sums of `weights ·
//! row`, [`crate::scan`] is faster and needs no kernel.
//!
//! ```
//! use puggles::{core::*, gatypes::*, genetic_algorithms_v2::*, row_scan::RowScanEvaluator};
//! use std::sync::Arc;
//!
//! // 1,000 rows of (a, b). Objective: mean squared distance of every row to the point x.
//! let rows = 1_000;
//! let data: Vec<f64> = (0..rows * 2).map(|i| (i % 7) as f64 / 7.0).collect();
//! let scan = RowScanEvaluator::new(
//!     data,
//!     2,                                    // columns per row
//!     1,                                    // sums kept per solution
//!     |x: &[f64]| x.to_vec(),               // prepare: once per solution per generation
//!     |x: &[f64], row: &[f64], acc: &mut [f64]| {
//!         acc[0] += (row[0] - x[0]).powi(2) + (row[1] - x[1]).powi(2);
//!     },
//!     move |s: &[f64]| vec![s[0] / rows as f64], // finish: sums -> objectives
//! );
//!
//! // The Problem's own objective is bypassed once an evaluator is attached.
//! let types = vec![SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))); 2];
//! let problem = Arc::new(Problem::new(2, 1, None, None, Some(vec![-1]), types, |x| vec![x[0]]));
//! let mut ga = NSGAII::new(problem, 20, ExecutionMode::GPU).with_batch_evaluator(scan);
//! ga.run(200);
//! assert!(!ga.get_archive().is_empty());
//! ```

use crate::core::BatchEvaluator;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Rows per Rayon task: big enough to amortize task overhead, small enough to balance.
const BLOCK_ROWS: usize = 4096;
/// Blocks are larger than that when there would be more than this many, as each keeps its own sums.
const MAX_BLOCKS: usize = 256;

/// `scan(rows, acc)` over blocks of rows on every thread, with the blocks' `width` sums added up.
///
/// The blocks depend only on the data and are added in order, so the result is the same to the
/// last bit whatever the thread count and scheduling.
pub(crate) fn sum_blocks(data: &[f64], cols: usize, width: usize, scan: impl Fn(&[f64], &mut [f64]) + Sync) -> Vec<f64> {
    let block_rows = BLOCK_ROWS.max((data.len() / cols).div_ceil(MAX_BLOCKS));
    let scan_block = |rows: &[f64]| {
        let mut acc = vec![0.0; width];
        scan(rows, &mut acc);
        acc
    };
    if data.len() <= block_rows * cols {
        return scan_block(data); // not worth handing to another thread
    }
    let blocks: Vec<Vec<f64>> = data.par_chunks(block_rows * cols).map(scan_block).collect();
    let mut total = vec![0.0; width];
    for block in blocks {
        total.iter_mut().zip(block).for_each(|(t, b)| *t += b);
    }
    total
}

/// Map-reduce evaluator over a row-major `rows × cols` f64 dataset.
///
/// - `prepare(solution)` runs once per solution per generation (e.g. normalize weights).
/// - `kernel(prepared, row, acc)` adds one row's contribution to that solution's `k` sums.
///   It runs rows × population times, so it is generic (inlined), not a function pointer.
/// - `finish(sums)` turns a solution's `k` summed values into its objectives.
pub struct RowScanEvaluator<P, K, F> {
    data: Arc<[f64]>,
    cols: usize,
    k: usize,
    prepare: P,
    kernel: K,
    finish: F,
    count: AtomicUsize,
}

impl<P, K, F> RowScanEvaluator<P, K, F>
where
    P: Fn(&[f64]) -> Vec<f64> + Send + Sync,
    K: Fn(&[f64], &[f64], &mut [f64]) + Send + Sync,
    F: Fn(&[f64]) -> Vec<f64> + Send + Sync,
{
    pub fn new(data: impl Into<Arc<[f64]>>, cols: usize, k: usize, prepare: P, kernel: K, finish: F) -> Self {
        let data = data.into();
        assert!(cols > 0 && data.len() % cols == 0, "data length must be a multiple of cols");
        RowScanEvaluator { data, cols, k, prepare, kernel, finish, count: AtomicUsize::new(0) }
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.cols
    }
}

impl<P, K, F> BatchEvaluator for RowScanEvaluator<P, K, F>
where
    P: Fn(&[f64]) -> Vec<f64> + Send + Sync,
    K: Fn(&[f64], &[f64], &mut [f64]) + Send + Sync,
    F: Fn(&[f64]) -> Vec<f64> + Send + Sync,
{
    fn evaluate_batch(&self, solutions: &[Vec<f64>]) -> Vec<Vec<f64>> {
        self.count.fetch_add(solutions.len(), Ordering::Relaxed);
        let prepared: Vec<Vec<f64>> = solutions.iter().map(|s| (self.prepare)(s)).collect();
        let (pop, k) = (prepared.len(), self.k);
        let sums = sum_blocks(&self.data, self.cols, pop * k, |rows, acc| {
            for row in rows.chunks_exact(self.cols) {
                for (w, a) in prepared.iter().zip(acc.chunks_exact_mut(k)) {
                    (self.kernel)(w, row, a);
                }
            }
        });
        sums.chunks_exact(k).map(|s| (self.finish)(s)).collect()
    }

    fn device_description(&self) -> String {
        format!("CPU row scan ({} threads)", rayon::current_num_threads())
    }

    fn evaluated_count(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_per_solution_scan() {
        // 10_003 rows: not a multiple of BLOCK_ROWS, so the last block is partial.
        let (rows, cols) = (10_003, 5);
        let data: Vec<f64> = (0..rows * cols).map(|i| ((i * 37) % 101) as f64 / 101.0 - 0.5).collect();
        let sols: Vec<Vec<f64>> = (0..7).map(|p| (0..cols).map(|i| ((p + i) % 4) as f64 + 0.5).collect()).collect();

        let normalize = |x: &[f64]| {
            let t: f64 = x.iter().sum();
            x.iter().map(|v| v / t).collect()
        };
        let ev = RowScanEvaluator::new(
            data.clone(),
            cols,
            2,
            normalize,
            |w: &[f64], row: &[f64], acc: &mut [f64]| {
                let r: f64 = w.iter().zip(row).map(|(a, b)| a * b).sum();
                acc[0] += r;
                acc[1] += r * r;
            },
            move |s: &[f64]| vec![s[0] / rows as f64, s[1] / rows as f64],
        );
        let got = ev.evaluate_batch(&sols);

        for (sol, g) in sols.iter().zip(&got) {
            let w = normalize(sol);
            let (mut s, mut s2) = (0.0, 0.0);
            for row in data.chunks_exact(cols) {
                let r: f64 = w.iter().zip(row).map(|(a, b)| a * b).sum();
                s += r;
                s2 += r * r;
            }
            assert!((g[0] - s / rows as f64).abs() < 1e-12 && (g[1] - s2 / rows as f64).abs() < 1e-12);
        }
        assert_eq!(ev.evaluated_count(), sols.len());

        // Threads used to add their blocks in whatever order they finished.
        for threads in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            assert_eq!(pool.install(|| ev.evaluate_batch(&sols)), got);
        }
    }
}
