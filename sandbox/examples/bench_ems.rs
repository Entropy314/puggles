//! Ambulance-station placement worker: ONE (library, dataset) run per process, so the driver
//! (`bench_ems.py`) can measure each run's peak memory and CPU time in isolation.
//!
//! Problem: choose which of 32 candidate sites get a station (gene >= 0.5 = open). The dataset is a
//! call history, one row per incident = [x, y, severity] (km on a 60 x 60 km city). Every
//! evaluation scans EVERY row: each incident goes to its nearest open station.
//! Objectives, all minimized:
//!   0  build cost             max(sum of open sites' cost, 0.8)            (no data needed)
//!   1  mean response distance severity-weighted mean of the nearest-open-station distance (km)
//!   2  late calls             fraction of incidents farther than 6 km from every open station
//! With no station open every incident is 200 km away, so that rota is dominated.
//!
//! Usage: bench_ems <csv> <puggles-seq|puggles-par|puggles-rowscan|puggles-gpu> <nfe> <seed>
//!        bench_ems <csv> parity          (objectives of one fixed plan, per evaluator)
//! Output: RESULT\t<load_ms>\t<opt_ms>\t<evals>  then  FRONT\t<cost>\t<mean>\t<late>  lines.
//!         Final quality is always recomputed in f64 on the CPU from the genomes.
//! Sites are read from `ems_sites.csv` in the same directory as the incident file.

use polars::prelude::*;
use puggles::core::{BatchEvaluator, EvalFn, Problem};
use puggles::gatypes::{Real, SolutionDataTypes};
use puggles::genetic_algorithms_v2::{ExecutionMode, NSGAII};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const SITES: usize = 32;
const COLS: usize = 3; // row = [x, y, w]
const POP: usize = 100;
const RADIUS: f64 = 6.0; // km: a call farther than this from every open station is late
const CAP_D2: f64 = 200.0 * 200.0; // nearest distance when nothing is open
const MIN_COST: f64 = 0.8;

static DATA: OnceLock<Arc<[f64]>> = OnceLock::new();
/// (x, y, build cost) per candidate site.
static SITE: OnceLock<Vec<[f64; 3]>> = OnceLock::new();
/// Sum of severity weights over all rows (the mean-distance denominator).
static WSUM: OnceLock<f64> = OnceLock::new();

fn rows() -> usize {
    DATA.get().unwrap().len() / COLS
}

fn open_sites(x: &[f64]) -> Vec<usize> {
    (0..SITES).filter(|&i| x[i] >= 0.5).collect()
}

fn cost(x: &[f64]) -> f64 {
    let site = SITE.get().unwrap();
    open_sites(x).iter().map(|&i| site[i][2]).sum::<f64>().max(MIN_COST)
}

/// (sum of weight x distance, number of late rows), one pass over the data.
fn scan(x: &[f64]) -> (f64, f64) {
    let site = SITE.get().unwrap();
    let open: Vec<[f64; 2]> = open_sites(x).iter().map(|&i| [site[i][0], site[i][1]]).collect();
    let (mut sw, mut late) = (0.0, 0.0);
    for row in DATA.get().unwrap().chunks_exact(COLS) {
        let mut d2 = CAP_D2;
        for s in &open {
            let (dx, dy) = (row[0] - s[0], row[1] - s[1]);
            d2 = d2.min(dx * dx + dy * dy);
        }
        let d = d2.sqrt();
        sw += row[2] * d;
        late += (d > RADIUS) as u8 as f64;
    }
    (sw, late)
}

fn objectives(x: &[f64]) -> Vec<f64> {
    let (sw, late) = scan(x);
    vec![cost(x), sw / WSUM.get().unwrap(), late / rows() as f64]
}

fn objective_fn(x: &Vec<f64>) -> Vec<f64> {
    objectives(x)
}

fn load(path: &str) -> f64 {
    let t0 = Instant::now();
    let sites_path = std::path::Path::new(path).with_file_name("ems_sites.csv");
    let sdf = LazyCsvReader::new(sites_path).with_has_header(true).finish().unwrap().collect().unwrap();
    let sc = |n: &str| -> Vec<f64> { sdf.column(n).unwrap().cast(&DataType::Float64).unwrap().f64().unwrap().into_no_null_iter().collect() };
    let (sx, sy, sk) = (sc("x"), sc("y"), sc("cost"));
    assert_eq!(sx.len(), SITES);
    SITE.set((0..SITES).map(|i| [sx[i], sy[i], sk[i]]).collect()).unwrap();

    let df = LazyCsvReader::new(path).with_has_header(true).finish().unwrap().collect().unwrap();
    let col = |n: &str| -> Vec<f64> { df.column(n).unwrap().cast(&DataType::Float64).unwrap().f64().unwrap().into_no_null_iter().collect() };
    let (x, y, w) = (col("x"), col("y"), col("w"));
    drop(df);
    WSUM.set(w.iter().sum()).unwrap();
    let mut data = Vec::with_capacity(x.len() * COLS);
    for i in 0..x.len() {
        data.extend([x[i], y[i], w[i]]);
    }
    DATA.set(data.into()).unwrap();
    t0.elapsed().as_secs_f64() * 1000.0
}

/// The data-scanning objectives come from a device/CPU map-reduce evaluator that returns sums;
/// the build cost needs no data, so it is filled in here.
struct WithCost<E>(E);

impl<E: BatchEvaluator> BatchEvaluator for WithCost<E> {
    fn evaluate_batch(&self, solutions: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let mut out = self.0.evaluate_batch(solutions);
        for (x, f) in solutions.iter().zip(&mut out) {
            f[0] = cost(x);
        }
        out
    }
    fn device_description(&self) -> String {
        self.0.device_description()
    }
    fn evaluated_count(&self) -> usize {
        self.0.evaluated_count()
    }
}

/// Sums (weight x distance, late rows) -> objectives; slot 0 is filled in by `WithCost`.
fn finish(s: &[f64]) -> Vec<f64> {
    vec![0.0, s[0] / WSUM.get().unwrap(), s[1] / rows() as f64]
}

fn row_scan() -> WithCost<impl BatchEvaluator> {
    WithCost(puggles::row_scan::RowScanEvaluator::new(
        Arc::clone(DATA.get().unwrap()),
        COLS,
        2,
        // Packed (x, y) of the open stations, so the per-row loop runs over contiguous memory.
        |x: &[f64]| {
            let site = SITE.get().unwrap();
            open_sites(x).iter().flat_map(|&i| [site[i][0], site[i][1]]).collect::<Vec<f64>>()
        },
        |open: &[f64], row: &[f64], acc: &mut [f64]| {
            let mut d2 = CAP_D2;
            for s in open.chunks_exact(2) {
                let (dx, dy) = (row[0] - s[0], row[1] - s[1]);
                d2 = d2.min(dx * dx + dy * dy);
            }
            let d = d2.sqrt();
            acc[0] += row[2] * d;
            acc[1] += (d > RADIUS) as u8 as f64;
        },
        finish,
    ))
}

/// Map-reduce kernel: workgroup `b` owns a block of rows and thread `p` owns a solution. Each tile
/// of rows is loaded once into workgroup memory and shared by every solution. The data buffer is
/// 32 header vec4s (site x, y) followed by one vec4 (x, y, w) per row. A solution's open stations
/// are one u32 bit mask built from its genes. Writes (sum w*d, late count) per (block, solution);
/// the CPU sums blocks in f64. Sums go tile -> thread total, because one flat f32 running sum over
/// many rows loses precision.
fn shader(t: usize) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> solutions: array<f32>;
@group(0) @binding(1) var<storage, read_write> objectives: array<f32>;
struct Params {{ solution_length: u32, num_objectives: u32, pop_size: u32 }};
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> data: array<vec4<f32>>;

const T: u32 = {t}u;
const WG: u32 = 128u;
const TILE: u32 = 64u;
const S: u32 = {SITES}u;
const R: f32 = {RADIUS:?};
const CAP: f32 = 40000.0;
var<workgroup> tile: array<vec4<f32>, 64>;
var<workgroup> site: array<vec2<f32>, {SITES}>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {{
    let pop = params.pop_size;
    let per = (T + nwg.x - 1u) / nwg.x;
    let lo = min(wid.x * per, T);
    let hi = min(lo + per, T);
    if (lid < S) {{ site[lid] = data[lid].xy; }}
    workgroupBarrier();
    // Loops below depend only on uniform values (pop, lo, hi), so every barrier is uniform.
    for (var pg: u32 = 0u; pg < pop; pg = pg + WG) {{
        let p = pg + lid;
        let live = p < pop;
        let b = min(p, pop - 1u) * S;
        var mask: u32 = 0u;
        for (var i: u32 = 0u; i < S; i = i + 1u) {{
            if (solutions[b + i] >= 0.5) {{ mask = mask | (1u << i); }}
        }}
        var s: f32 = 0.0;
        var c: f32 = 0.0;
        for (var t0: u32 = lo; t0 < hi; t0 = t0 + TILE) {{
            let rows = min(TILE, hi - t0);
            if (lid < rows) {{ tile[lid] = data[S + t0 + lid]; }}
            workgroupBarrier();
            var ts: f32 = 0.0;
            var tc: f32 = 0.0;
            for (var r: u32 = 0u; r < rows; r = r + 1u) {{
                let row = tile[r];
                var d2: f32 = CAP;
                for (var i: u32 = 0u; i < S; i = i + 1u) {{
                    if (((mask >> i) & 1u) != 0u) {{
                        let dd = row.xy - site[i];
                        d2 = min(d2, dot(dd, dd));
                    }}
                }}
                let d = sqrt(d2);
                ts = ts + row.z * d;
                if (d > R) {{ tc = tc + 1.0; }}
            }}
            s = s + ts;
            c = c + tc;
            workgroupBarrier();
        }}
        if (live) {{
            let o = (wid.x * pop + p) * 2u;
            objectives[o] = s;
            objectives[o + 1u] = c;
        }}
    }}
}}
"#
    )
}

#[cfg(feature = "gpu")]
fn gpu_evaluator() -> Option<WithCost<puggles::gpu_evaluator::GpuEvaluator>> {
    // 32 header vec4s (site x, y), then one vec4 (x, y, w) per row.
    let mut data: Vec<f32> = SITE.get().unwrap().iter().flat_map(|s| [s[0] as f32, s[1] as f32, 0.0, 0.0]).collect();
    data.extend(DATA.get().unwrap().chunks_exact(COLS).flat_map(|r| [r[0] as f32, r[1] as f32, r[2] as f32, 0.0]));
    // ~1k rows per block, capped so huge files still give a few hundred workgroups.
    let blocks = rows().div_ceil(1024).clamp(1, 256) as u32;
    let make = || {
        puggles::gpu_evaluator::GpuEvaluator::new_blocking_with_data(&shader(rows()), SITES, 3, &data)
            .with_partials(blocks, 2, finish)
    };
    // A software renderer (llvmpipe) is not a GPU: timing it as one would be a false result.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(make))
        .ok()
        .filter(|ev| !ev.is_software_renderer())
        .map(WithCost)
}

fn problem() -> Arc<Problem> {
    Arc::new(Problem {
        solution_length: SITES,
        number_of_objectives: 3,
        objective_constraint: None,
        objective_constraint_operands: None,
        direction: Some(vec![-1; 3]),
        solution_data_types: (0..SITES).map(|_| SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0)))).collect(),
        variable_constraints: None,
        number_of_constraints: 0,
        encoding: puggles::core::Encoding::PerGene,
        eval_fn: EvalFn::single(objective_fn),
    })
}

fn run_puggles(lib: &str, nfe: usize, seed: u64) -> (Vec<Vec<f64>>, usize) {
    let exec = match lib {
        "puggles-par" => ExecutionMode::MultiThreaded,
        "puggles-gpu" | "puggles-rowscan" => ExecutionMode::GPU,
        _ => ExecutionMode::Sequential,
    };
    let mut ga = NSGAII::new(problem(), POP, exec).with_seed(seed);
    match lib {
        "puggles-rowscan" => ga = ga.with_batch_evaluator(row_scan()),
        #[cfg(feature = "gpu")]
        "puggles-gpu" => match gpu_evaluator() {
            Some(ev) => ga = ga.with_batch_evaluator(ev),
            None => {
                eprintln!("# no GPU adapter (none, or only a software renderer)");
                std::process::exit(3); // the driver records this as "no GPU"
            }
        },
        #[cfg(not(feature = "gpu"))]
        "puggles-gpu" => panic!("build with --features gpu for puggles-gpu"),
        _ => {}
    }
    ga.run(nfe);
    let nfe_done = ga.get_nfe();
    (ga.get_archive().iter().map(|s| s.solution.clone()).collect(), nfe_done)
}

/// One fixed plan, evaluated by every path, so the driver can check they agree.
fn parity() {
    let x: Vec<f64> = (0..SITES).map(|i| if (i * 5) % 7 < 3 { 0.75 } else { 0.25 }).collect();
    let show = |name: &str, f: &[f64]| println!("PARITY\t{name}\t{:.9}\t{:.9}\t{:.9}", f[0], f[1], f[2]);
    show("seq", &objectives(&x));
    show("rowscan", &row_scan().evaluate_batch(std::slice::from_ref(&x))[0]);
    #[cfg(feature = "gpu")]
    if let Some(ev) = gpu_evaluator() {
        show("gpu", &ev.evaluate_batch(std::slice::from_ref(&x))[0]);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let load_ms = load(&a[1]);
    if a[2] == "parity" {
        return parity();
    }
    let (lib, nfe, seed) = (a[2].as_str(), a[3].parse::<usize>().unwrap(), a[4].parse::<u64>().unwrap());
    let t0 = Instant::now();
    let (genomes, evals) = run_puggles(lib, nfe, seed);
    let opt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("RESULT\t{load_ms:.1}\t{opt_ms:.1}\t{evals}");
    for g in &genomes {
        let f = objectives(g);
        println!("FRONT\t{:e}\t{:e}\t{:e}", f[0], f[1], f[2]);
    }
}
