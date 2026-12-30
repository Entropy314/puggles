//! Objectives built from sums over the rows of a large table, without writing a kernel.
//!
//! Every candidate is a weight per column, and each row gives it one value, `r = weights · row`
//! (a portfolio's return in one period, a plan's cost at one site). You choose which sums over the
//! rows you need ([`RowSum`]) and turn them into objectives. A generation reads the table once for
//! the whole population, on every CPU core or on the GPU.
//!
//! ```
//! use puggles::{core::*, gatypes::*, genetic_algorithms_v2::*, scan::*};
//! use std::sync::Arc;
//!
//! // 1,000 periods of 3 assets: minimize variance, maximize the mean.
//! let returns: Vec<f64> = (0..3_000).map(|i| ((i * 37) % 101) as f64 / 1e4 - (i % 3) as f64 * 1e-3).collect();
//! let scan = Scan::try_new(returns, 3, vec![RowSum::Sum, RowSum::SumOfSquares], true, ScanDevice::Cpu).unwrap();
//!
//! let types = vec![SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))); 3];
//! let mut problem = Problem::new(3, 2, None, None, Some(vec![-1, 1]), types, |_| unreachable!("replaced"));
//! problem.eval_fn = Arc::new(scan).objective(|s, n| {
//!     let n = n as f64;
//!     let mean: Vec<f64> = s[0].iter().map(|r| r / n).collect(); // s[sum][solution]
//!     let variance = s[1].iter().zip(&mean).map(|(r2, m)| r2 / n - m * m).collect();
//!     vec![variance, mean]
//! });
//! let mut ga = NSGAII::new(Arc::new(problem), 20, ExecutionMode::Sequential).with_seed(1);
//! ga.run(400);
//! assert!(ga.get_archive().len() > 1);
//! ```

use crate::core::{ConfigError, EvalFn};
use crate::row_scan::sum_blocks;
use rayon::prelude::*;
use std::sync::Arc;

#[cfg(feature = "gpu")]
use crate::gpu_evaluator::GpuEvaluator;

/// A sum over the rows, of a function of `r = weights · row`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSum {
    /// Σ r
    Sum,
    /// Σ r²
    SumOfSquares,
    /// Σ |r|
    SumOfAbsolutes,
    /// Σ min(r, 0)², the downside part of the squares.
    SumOfNegativeSquares,
}

/// Where a [`Scan`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScanDevice {
    /// Start on the CPU. Once the scans have taken about as long as starting the GPU would, try
    /// the GPU and keep whichever is faster. The GPU computes in f32 and the moment of the switch
    /// depends on timing, so a seeded run may differ from another; choose `Cpu` or `Gpu` for that.
    #[default]
    Auto,
    /// All CPU threads, in f64. Results don't depend on the thread count or the machine's SIMD.
    Cpu,
    /// The GPU, in f32 with the row blocks combined in f64. Needs the `gpu` feature.
    Gpu,
}

/// Solutions handled together, one per SIMD lane, so their sums stay in registers.
const LANES: usize = 16;
type Lanes = [f64; LANES];

/// Seconds to start a GPU (device, shader, upload): 0.15 to 0.5 measured. Spending this much on the
/// CPU before trying the GPU costs at most about twice the better choice, however long the run is.
// ponytail: one constant for every GPU; time the start-up itself if the switch point ever matters.
#[cfg(feature = "gpu")]
const GPU_START_SECONDS: f64 = 0.5;

/// A table (row-major `f64`) and the sums to take over it. See the [module docs](self).
pub struct Scan {
    data: Arc<dyn AsRef<[f64]> + Send + Sync>,
    cols: usize,
    sums: Vec<RowSum>,
    normalize: bool,
    /// The decided device: `Some` GPU, or `None` for the CPU. Unset while `Auto` is undecided.
    #[cfg(feature = "gpu")]
    gpu: std::sync::OnceLock<Option<GpuEvaluator>>,
    /// CPU seconds spent so far while undecided.
    #[cfg(feature = "gpu")]
    cpu_seconds: std::sync::Mutex<f64>,
}

impl Scan {
    /// `data` holds rows of `cols` values: a `Vec<f64>`, an `Arc<[f64]>`, a memory map, ...
    ///
    /// With `normalize`, each solution's weights are divided by their total first (equal weights
    /// if the total is not positive), so they sum to 1.
    ///
    /// Fails if the shape is wrong, a value is NaN or infinite, or `ScanDevice::Gpu` has no
    /// usable GPU.
    pub fn try_new(
        data: impl AsRef<[f64]> + Send + Sync + 'static,
        cols: usize,
        sums: Vec<RowSum>,
        normalize: bool,
        device: ScanDevice,
    ) -> Result<Self, ConfigError> {
        let values = data.as_ref();
        if cols == 0 || values.is_empty() || values.len() % cols != 0 {
            return Err(ConfigError::new(format!(
                "the data must be one or more full rows of {cols} column(s), got {} values",
                values.len()
            )));
        }
        if sums.is_empty() {
            return Err(ConfigError::new("choose at least one sum"));
        }
        // One bad value would make every solution's objectives NaN.
        if let Some(at) = values.par_iter().position_any(|v| !v.is_finite()) {
            return Err(ConfigError::new(format!(
                "the data has a NaN or infinite value at row {}, column {}",
                at / cols,
                at % cols
            )));
        }
        let scan = Scan {
            data: Arc::new(data),
            cols,
            sums,
            normalize,
            #[cfg(feature = "gpu")]
            gpu: std::sync::OnceLock::new(),
            #[cfg(feature = "gpu")]
            cpu_seconds: std::sync::Mutex::new(0.0),
        };
        #[cfg(feature = "gpu")]
        match device {
            ScanDevice::Auto => {}
            ScanDevice::Cpu => drop(scan.gpu.set(None)),
            ScanDevice::Gpu => drop(scan.gpu.set(Some(scan.start_gpu()?))),
        }
        #[cfg(not(feature = "gpu"))]
        if device == ScanDevice::Gpu {
            return Err(ConfigError::new("puggles was built without the `gpu` feature"));
        }
        Ok(scan)
    }

    pub fn rows(&self) -> usize {
        self.values().len() / self.cols
    }

    pub fn sums(&self) -> &[RowSum] {
        &self.sums
    }

    /// Where scans run right now, e.g. `"CPU (8 threads)"` or the GPU's name.
    pub fn device_description(&self) -> String {
        #[cfg(feature = "gpu")]
        if let Some(Some(gpu)) = self.gpu.get() {
            return gpu.device_description();
        }
        format!("CPU ({} threads)", rayon::current_num_threads())
    }

    /// The objective for [`Problem::eval_fn`](crate::core::Problem::eval_fn): `finish(s, rows)`
    /// gets `s[j][p]`, sum `j` for solution `p`, and returns one list per output (objectives, then
    /// constraints), each with one value per solution.
    pub fn objective(
        self: Arc<Self>,
        finish: impl Fn(&[Vec<f64>], usize) -> Vec<Vec<f64>> + Send + Sync + 'static,
    ) -> EvalFn {
        EvalFn::batch(move |solutions| {
            let outputs = finish(&self.evaluate(solutions), self.rows());
            assert!(
                outputs.iter().all(|o| o.len() == solutions.len()),
                "finish must return one value per solution for each output"
            );
            (0..solutions.len()).map(|p| outputs.iter().map(|o| o[p]).collect()).collect()
        })
    }

    /// `[j][p]`: sum `j` for solution `p`.
    pub fn evaluate(&self, solutions: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let weights: Vec<Vec<f64>> = solutions.iter().map(|x| self.weights(x)).collect();
        if weights.is_empty() {
            return vec![Vec::new(); self.sums.len()];
        }
        #[cfg(feature = "gpu")]
        match self.gpu.get() {
            Some(Some(gpu)) => return by_sum(gpu.evaluate_batch(&weights), self.sums.len()),
            Some(None) => {}
            None => return self.evaluate_undecided(&weights),
        }
        self.evaluate_cpu(&weights)
    }

    fn values(&self) -> &[f64] {
        (*self.data).as_ref()
    }

    fn weights(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols, "a solution needs one weight per column");
        if !self.normalize {
            return x.to_vec();
        }
        let total: f64 = x.iter().sum();
        if total > 1e-12 {
            x.iter().map(|v| v / total).collect()
        } else {
            vec![1.0 / self.cols as f64; self.cols]
        }
    }

    fn evaluate_cpu(&self, weights: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let (pop, k) = (weights.len(), self.sums.len());
        // One panel per LANES solutions: for each column, that column's weight in every solution.
        let panels: Vec<Lanes> = weights
            .chunks(LANES)
            .flat_map(|group| {
                (0..self.cols).map(move |c| std::array::from_fn(|lane| group.get(lane).map_or(0.0, |w| w[c])))
            })
            .collect();
        let width = pop.div_ceil(LANES) * k * LANES;
        let flat = sum_blocks(self.values(), self.cols, width, |rows, acc| {
            scan_rows(rows, self.cols, &panels, &self.sums, acc)
        });
        (0..k).map(|j| (0..pop).map(|p| flat[(p / LANES * k + j) * LANES + p % LANES]).collect()).collect()
    }

    /// `Auto` before it has settled: scan on the CPU, and try the GPU once that has cost as much as
    /// starting one.
    #[cfg(feature = "gpu")]
    fn evaluate_undecided(&self, weights: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let started = std::time::Instant::now();
        let result = self.evaluate_cpu(weights);
        let cpu = started.elapsed().as_secs_f64();
        let spent = {
            let mut seconds = self.cpu_seconds.lock().unwrap_or_else(|e| e.into_inner());
            *seconds += cpu;
            *seconds
        };
        if spent >= GPU_START_SECONDS {
            let gpu = self.start_gpu().ok().filter(|gpu| !gpu.is_software_renderer()).filter(|gpu| {
                gpu.evaluate_batch(weights); // warm-up
                let started = std::time::Instant::now();
                gpu.evaluate_batch(weights);
                started.elapsed().as_secs_f64() < cpu
            });
            let _ = self.gpu.set(gpu); // another thread may have decided first
        }
        result
    }

    #[cfg(feature = "gpu")]
    fn start_gpu(&self) -> Result<GpuEvaluator, ConfigError> {
        let vectors = self.cols.div_ceil(4);
        if vectors > MAX_GPU_VECTORS {
            return Err(ConfigError::new(format!(
                "a GPU scan supports up to {} columns, the data has {}",
                MAX_GPU_VECTORS * 4,
                self.cols
            )));
        }
        // Rows are padded with zeros to whole vec4s.
        let mut data = vec![0.0f32; self.rows() * vectors * 4];
        data.par_chunks_mut(vectors * 4).zip(self.values().par_chunks(self.cols)).for_each(|(to, from)| {
            to.iter_mut().zip(from).for_each(|(to, from)| *to = *from as f32);
        });
        let shader = shader(self.rows(), self.cols, &self.sums);
        let k = self.sums.len();
        let blocks = self.rows().div_ceil(1024).clamp(1, 256) as u32;
        Ok(GpuEvaluator::try_new_blocking(&shader, self.cols, k, &data)?.with_partials(blocks, k, <[f64]>::to_vec))
    }
}

/// `[p][j]` to `[j][p]`.
#[cfg(feature = "gpu")]
fn by_sum(by_solution: Vec<Vec<f64>>, k: usize) -> Vec<Vec<f64>> {
    (0..k).map(|j| by_solution.iter().map(|s| s[j]).collect()).collect()
}

/// Add every row's contribution to `acc[(panel * sums + j) * LANES + lane]`.
///
/// Each lane is a separate solution and nothing is fused or reordered, so every instruction set
/// gives the same bits. Finishing the `r` values of a tile of rows before summing them keeps both
/// loops in registers: up to 33% faster on narrow tables than one row at a time.
#[inline(always)]
fn scan_rows_generic(rows: &[f64], cols: usize, panels: &[Lanes], sums: &[RowSum], acc: &mut [f64]) {
    const TILE: usize = 32;
    let mut tile = [[0.0; LANES]; TILE];
    for rows in rows.chunks(TILE * cols) {
        for (weights, acc) in panels.chunks_exact(cols).zip(acc.chunks_exact_mut(sums.len() * LANES)) {
            for (row, out) in rows.chunks_exact(cols).zip(&mut tile) {
                let mut r = [0.0; LANES];
                for (x, w) in row.iter().zip(weights) {
                    for lane in 0..LANES {
                        r[lane] += x * w[lane];
                    }
                }
                *out = r;
            }
            let tile = &tile[..rows.len() / cols];
            for (sum, acc) in sums.iter().zip(acc.chunks_exact_mut(LANES)) {
                let acc: &mut Lanes = acc.try_into().expect("LANES long");
                match sum {
                    RowSum::Sum => add_up(tile, acc, |r| r),
                    RowSum::SumOfSquares => add_up(tile, acc, |r| r * r),
                    RowSum::SumOfAbsolutes => add_up(tile, acc, f64::abs),
                    RowSum::SumOfNegativeSquares => add_up(tile, acc, |r| {
                        let low = if r < 0.0 { r } else { 0.0 };
                        low * low
                    }),
                }
            }
        }
    }
}

#[inline(always)]
fn add_up(tile: &[Lanes], acc: &mut Lanes, term: impl Fn(f64) -> f64) {
    let mut total = *acc;
    for r in tile {
        for lane in 0..LANES {
            total[lane] += term(r[lane]);
        }
    }
    *acc = total;
}

/// [`scan_rows_generic`], compiled for the widest vectors this CPU has.
fn scan_rows(rows: &[f64], cols: usize, panels: &[Lanes], sums: &[RowSum], acc: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f")]
        unsafe fn avx512(rows: &[f64], cols: usize, panels: &[Lanes], sums: &[RowSum], acc: &mut [f64]) {
            scan_rows_generic(rows, cols, panels, sums, acc)
        }
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(rows: &[f64], cols: usize, panels: &[Lanes], sums: &[RowSum], acc: &mut [f64]) {
            scan_rows_generic(rows, cols, panels, sums, acc)
        }
        // SAFETY: each is only called on a CPU that reports the feature.
        if is_x86_feature_detected!("avx512f") {
            return unsafe { avx512(rows, cols, panels, sums, acc) };
        }
        if is_x86_feature_detected!("avx2") {
            return unsafe { avx2(rows, cols, panels, sums, acc) };
        }
    }
    scan_rows_generic(rows, cols, panels, sums, acc)
}

/// Widest row the shader takes, in vec4s: one tile row must fit in the 16 KiB of workgroup memory
/// every GPU has.
#[cfg(feature = "gpu")]
const MAX_GPU_VECTORS: usize = 1024;

/// Rows each thread adds up before adding to its total. One flat f32 running sum over many rows
/// loses precision.
#[cfg(feature = "gpu")]
fn tile_rows(cols: usize) -> usize {
    (MAX_GPU_VECTORS / cols.div_ceil(4)).min(64)
}

/// Map-reduce kernel for `GpuEvaluator::with_partials`: workgroup `b` owns a block of rows and
/// thread `p` a solution. Each tile of rows is loaded once into workgroup memory and shared by
/// every solution, so a generation reads the table once, not once per solution.
#[cfg(feature = "gpu")]
fn shader(rows: usize, cols: usize, sums: &[RowSum]) -> String {
    let (q, k, tile) = (cols.div_ceil(4), sums.len(), tile_rows(cols));
    // Weights live in q named vec4 registers and the dot product is unrolled: a loop-indexed
    // per-thread array spills out of registers and ran ~5× slower.
    let each = |n: usize, line: &dyn Fn(usize) -> String| (0..n).map(line).collect::<String>();
    let weight = |c: usize| if c < cols { format!("solutions[b + {c}u]") } else { "0.0".to_string() };
    let load = each(q, &|i| {
        let [x, y, z, w] = [0, 1, 2, 3].map(|c| weight(4 * i + c));
        format!("let w{i} = vec4<f32>({x}, {y}, {z}, {w});\n")
    });
    let dot = (0..q).map(|i| format!("dot(w{i}, tile[t * {q}u + {i}u])")).collect::<Vec<_>>().join(" + ");
    let term = |j: usize| match sums[j] {
        RowSum::Sum => "r",
        RowSum::SumOfSquares => "r * r",
        RowSum::SumOfAbsolutes => "abs(r)",
        RowSum::SumOfNegativeSquares => "min(r, 0.0) * min(r, 0.0)",
    };
    let totals = each(k, &|j| format!("var s{j}: f32 = 0.0;\n"));
    let subtotals = each(k, &|j| format!("var t{j}: f32 = 0.0;\n"));
    let add = each(k, &|j| format!("t{j} = t{j} + {};\n", term(j)));
    let fold = each(k, &|j| format!("s{j} = s{j} + t{j};\n"));
    let write = each(k, &|j| format!("objectives[(wid.x * pop + p) * {k}u + {j}u] = s{j};\n"));
    format!(
        r#"
@group(0) @binding(0) var<storage, read> solutions: array<f32>;
@group(0) @binding(1) var<storage, read_write> objectives: array<f32>;
struct Params {{ solution_length: u32, num_objectives: u32, pop_size: u32 }};
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> data: array<vec4<f32>>;

const ROWS: u32 = {rows}u;
const WG: u32 = 128u;
const TILE: u32 = {tile}u;
var<workgroup> tile: array<vec4<f32>, {tile_len}>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let pop = params.pop_size;
    let per = (ROWS + nwg.x - 1u) / nwg.x;
    let lo = min(wid.x * per, ROWS);
    let hi = min(lo + per, ROWS);
    // Loops below depend only on uniform values (pop, lo, hi), so every barrier is uniform.
    for (var first: u32 = 0u; first < pop; first = first + WG) {{
        let p = first + lid;
        let b = min(p, pop - 1u) * {cols}u;
        {load}
        {totals}
        for (var row: u32 = lo; row < hi; row = row + TILE) {{
            let count = min(TILE, hi - row);
            for (var j: u32 = lid; j < count * {q}u; j = j + WG) {{ tile[j] = data[row * {q}u + j]; }}
            workgroupBarrier();
            {subtotals}
            for (var t: u32 = 0u; t < count; t = t + 1u) {{
                let r = {dot};
                {add}
            }}
            {fold}
            workgroupBarrier();
        }}
        if (p < pop) {{
            {write}
        }}
    }}
}}
"#,
        tile_len = tile * q
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [RowSum; 4] =
        [RowSum::Sum, RowSum::SumOfSquares, RowSum::SumOfAbsolutes, RowSum::SumOfNegativeSquares];

    fn table(rows: usize, cols: usize) -> Vec<f64> {
        (0..rows * cols).map(|i| ((i * 7919) % 10_007) as f64 / 10_007.0 - 0.45).collect()
    }

    fn solutions(pop: usize, cols: usize) -> Vec<Vec<f64>> {
        (0..pop).map(|p| (0..cols).map(|c| ((p * 31 + c * 17) % 23) as f64 / 23.0).collect()).collect()
    }

    /// The sums one solution at a time, and for each the same sum with every term made positive
    /// (what rounding errors are relative to).
    fn naive(data: &[f64], cols: usize, w: &[f64]) -> ([f64; 4], [f64; 4]) {
        let (mut s, mut size) = ([0.0; 4], [0.0; 4]);
        for row in data.chunks_exact(cols) {
            let r: f64 = row.iter().zip(w).map(|(a, b)| a * b).sum();
            let a: f64 = row.iter().zip(w).map(|(a, b)| (a * b).abs()).sum();
            for (j, (v, m)) in [(r, a), (r * r, a * a), (r.abs(), a), (r.min(0.0).powi(2), a * a)].into_iter().enumerate() {
                s[j] += v;
                size[j] += m;
            }
        }
        (s, size)
    }

    #[test]
    fn matches_a_per_solution_scan() {
        // Populations around the panel width; more rows than one block; an odd column count.
        for (rows, cols, pop) in [(1, 1, 1), (300, 5, 16), (10_003, 7, 17), (10_003, 20, 100)] {
            let data = table(rows, cols);
            for normalize in [false, true] {
                let scan = Scan::try_new(data.clone(), cols, ALL.to_vec(), normalize, ScanDevice::Cpu).unwrap();
                let xs = solutions(pop, cols);
                let got = scan.evaluate(&xs);
                for (p, x) in xs.iter().enumerate() {
                    let total: f64 = x.iter().sum();
                    let w: Vec<f64> = match (normalize, total > 0.0) {
                        (false, _) => x.clone(),
                        (true, true) => x.iter().map(|v| v / total).collect(),
                        (true, false) => vec![1.0 / cols as f64; cols],
                    };
                    let (want, size) = naive(&data, cols, &w);
                    for j in 0..4 {
                        assert!((got[j][p] - want[j]).abs() <= 1e-12 * size[j], "{rows}x{cols} sum {j} solution {p}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_thread_count_does_not_change_a_bit() {
        let scan = Scan::try_new(table(50_000, 6), 6, ALL.to_vec(), true, ScanDevice::Cpu).unwrap();
        let xs = solutions(37, 6);
        let with = |threads| {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| scan.evaluate(&xs))
        };
        let one = with(1);
        assert!((0..5).all(|_| with(8) == one) && with(3) == one);
    }

    /// Every instruction set must agree with the portable build exactly.
    #[test]
    fn simd_does_not_change_a_bit() {
        let (data, cols) = (table(200, 9), 9);
        let panels: Vec<Lanes> = (0..2 * cols).map(|i| std::array::from_fn(|l| ((i * 5 + l) % 11) as f64 / 11.0)).collect();
        let (mut best, mut portable) = (vec![0.0; 2 * 4 * LANES], vec![0.0; 2 * 4 * LANES]);
        scan_rows(&data, cols, &panels, &ALL, &mut best);
        scan_rows_generic(&data, cols, &panels, &ALL, &mut portable);
        assert_eq!(best, portable);
    }

    #[test]
    fn bad_input_is_an_error() {
        let new = |data: Vec<f64>, cols, sums| Scan::try_new(data, cols, sums, true, ScanDevice::Cpu).err().map(|e| e.to_string());
        assert!(new(vec![1.0; 5], 2, ALL.to_vec()).unwrap().contains("full rows"));
        assert!(new(vec![], 2, ALL.to_vec()).is_some() && new(vec![1.0], 0, ALL.to_vec()).is_some());
        assert!(new(vec![1.0; 4], 2, vec![]).is_some());
        assert!(new(vec![1.0, 1.0, 1.0, f64::NAN], 2, ALL.to_vec()).unwrap().contains("row 1, column 1"));
        #[cfg(not(feature = "gpu"))]
        assert!(Scan::try_new(vec![1.0], 1, ALL.to_vec(), true, ScanDevice::Gpu).is_err());
    }

    /// The GPU agrees with f64 to within the standard bound for f32 sums: a sum whose terms pass
    /// through at most `d` roundings is off by at most about `d · 2⁻²⁴` times the sum of the
    /// terms' sizes. Here `d` counts the conversion to f32 and the product (3), the dot product's
    /// additions, one tile's rows and one block's tiles; squaring doubles what is in `r`.
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_is_within_the_f32_error_bound() {
        for (rows, cols, pop) in [(5, 3, 1), (70_001, 20, 130), (9_000, 101, 40)] {
            let data = table(rows, cols);
            let xs = solutions(pop, cols);
            let scan = Scan::try_new(data.clone(), cols, ALL.to_vec(), false, ScanDevice::Gpu).unwrap();
            let got = scan.evaluate(&xs);
            let block = rows.div_ceil(rows.div_ceil(1024).clamp(1, 256));
            let in_r = 3 + cols;
            let in_sum = tile_rows(cols) + block.div_ceil(tile_rows(cols));
            for (p, x) in xs.iter().enumerate() {
                let (want, size) = naive(&data, cols, x);
                for j in 0..4 {
                    let depth = if j % 2 == 0 { in_r } else { 2 * in_r + 1 } + in_sum;
                    let bound = depth as f64 * f64::powi(2.0, -24) * size[j];
                    let off = (got[j][p] - want[j]).abs();
                    assert!(off <= bound, "{rows}x{cols} sum {j} solution {p}: off by {off:e}, bound {bound:e}");
                }
            }
        }
    }

    /// `Auto` answers from the CPU while undecided and settles after enough work.
    #[cfg(feature = "gpu")]
    #[test]
    fn auto_settles_after_the_start_up_cost() {
        let scan = Scan::try_new(table(20_000, 8), 8, ALL.to_vec(), true, ScanDevice::Auto).unwrap();
        let cpu = Scan::try_new(table(20_000, 8), 8, ALL.to_vec(), true, ScanDevice::Cpu).unwrap();
        let xs = solutions(20, 8);
        assert_eq!(scan.evaluate(&xs), cpu.evaluate(&xs));
        assert!(scan.gpu.get().is_none(), "a short run must not start the GPU");
        *scan.cpu_seconds.lock().unwrap() = GPU_START_SECONDS;
        assert_eq!(scan.evaluate(&xs), cpu.evaluate(&xs), "the deciding scan still answers from the CPU");
        assert!(scan.gpu.get().is_some(), "decided, for the GPU or against it");
    }
}
