# puggles

A multi-objective evolutionary optimization library written in Rust. Implements **NSGA-II** and the reference-point **NSGA-III** (for 3+ objectives) for single- and multi-objective problems over continuous, integer, binary and permutation decision variables, and **CMA-ES** for smooth single-objective problems, with constraint handling, parallel (Rayon) evaluation, an island model, checkpoints, seeded reproducible runs, and optional GPU acceleration and browser plots.

> **Python:** `pip install puggles` ([PyPI](https://pypi.org/project/puggles/), source in `python/`). The live dashboard is an optional add-on: `pip install "puggles[dashboard]"` (source in `python-dashboard/`).
>
> **Full documentation:** see [GUIDE.md](GUIDE.md) for walkthroughs, the complete API, and configuration reference. Release notes: [CHANGELOG.md](CHANGELOG.md).
>
> **Upgrading from 0.1.0–0.3.0:** the default mutation in those releases could only *decrease* a value, which biased every search with real or integer variables toward the lower bounds. This is fixed since 0.3.1; rerun anything whose optimum may not sit at the lower bounds.
>
> **Upgrading to 0.5:** objectives can now be closures, and a few signatures changed. [CHANGELOG.md](CHANGELOG.md) lists what to edit.

---

## Add to your project

```toml
[dependencies]
puggles = "0.6"
# Optional features, all off by default:
# puggles = { version = "0.6", features = ["plot"] }  # browser plots and a live dashboard (adds serde_json)
# puggles = { version = "0.6", features = ["gpu"] }   # GPU evaluation via wgpu
```

| Feature | Adds | Dependencies |
| --- | --- | --- |
| *(none)* | NSGA-II, NSGA-III, CMA-ES, all encodings (incl. permutations), constraints, Rayon parallelism, island model, checkpoints, metrics | `rand`, `rayon`, `serde`, `smallvec` |
| `plot` | `puggles::plot`: ggplot-style figures, run recording, a live browser dashboard | + `serde_json` |
| `gpu` | `puggles::gpu_evaluator`: objectives in a WGSL compute shader | + `wgpu`, `pollster` |

---

## Quick start

```rust
use std::sync::Arc;
use puggles::core::Problem;
use puggles::gatypes::{Real, SolutionDataTypes};
use puggles::genetic_algorithms_v2::{ExecutionMode, NSGAII};

// Objective: minimize two conflicting functions. Returns one value per objective. Closures that
// capture data work too.
fn objectives(x: &Vec<f64>) -> Vec<f64> {
    let f1 = x[0] * x[0] + x[1] * x[1];
    let f2 = (x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2);
    vec![f1, f2]
}

fn main() {
    let problem = Arc::new(Problem::new(
        2,                                  // solution_length (decision variables)
        2,                                  // number_of_objectives
        None,                               // objective constraints
        None,                               // constraint operators
        Some(vec![-1, -1]),                 // direction: -1 = minimize, 1 = maximize
        vec![
            SolutionDataTypes::Real(Real::new(Some(-5.0), Some(5.0))),
            SolutionDataTypes::Real(Real::new(Some(-5.0), Some(5.0))),
        ],
        objectives,
    ));

    let mut ga = NSGAII::new(Arc::clone(&problem), 100, ExecutionMode::MultiThreaded);
    ga.run(10_000); // budget in objective-function evaluations (NFE); auto-initializes

    for sol in ga.get_archive() {
        println!("x = {:?}  f = {:?}", sol.solution, sol.objective_fitness_values);
    }
}
```

`get_archive()` returns the non-dominated (Pareto-optimal) set. On a `Solution`, decision variables are `sol.solution` and objective values are `sol.objective_fitness_values`.

---

## Variable types

```rust
use puggles::gatypes::{Real, Integer, BitBinary, SolutionDataTypes};

SolutionDataTypes::Real(Real::new(Some(-10.0), Some(10.0)))  // continuous float in [-10, 10]
SolutionDataTypes::Integer(Integer::new(Some(-100), Some(100))) // integer in [-100, 100]
SolutionDataTypes::BitBinary(BitBinary::new())               // 0 or 1
```

**Bounds are closed on both ends.** Generation, crossover, and mutation all draw from and clamp
into `[lower, upper]`, so the upper bound is reachable everywhere. `Real` requires finite bounds;
`try_new` reports invalid bounds as an error instead of panicking:

```rust
Real::try_new(Some(0.0), Some(1.0))?;   // Result<Real, ConfigError>
Problem::try_new(/* ... */)?;           // same, for whole-problem configuration
```

Mix them freely within one problem — crossover and mutation adapt per variable type. Defaults: `Real` → SBX crossover + polynomial mutation; `Integer` → uniform crossover + polynomial mutation (rounded); `BitBinary` → uniform crossover + bit-flip mutation. Every mutation runs at the conventional per-gene rate `1/n`.

### Permutation encoding

For ordering problems (TSP, scheduling), switch the whole problem to permutation encoding.
Every solution is then a permutation of `0..solution_length`, varied with order crossover (OX1)
and swap mutation so offspring stay valid permutations:

```rust
let problem = Problem::new(/* ... */).with_permutation_encoding();
```

---

## Constraints

**Returned with the objectives.** The simplest way: return each constraint `g(x) <= 0` after the objectives, and say how many there are. This works with every kind of evaluation, including batches and the GPU:

```rust
// Minimize x² + y² subject to x + y >= 1.
let objective = |x: &Vec<f64>| vec![x[0] * x[0] + x[1] * x[1], 1.0 - x[0] - x[1]];
let problem = Problem::new(2, 1, None, None, None, types, objective).with_constraints(1);
```

`sol.returned_constraints` holds the values.

**Bounds on the objective values** after evaluation: `objective[i] <op> bound`, where `<op>` is one of `<`, `>`, `<=`, `>=`, `==`, `!=`. Pass one entry per objective (`None` = unconstrained).

```rust
let problem = Arc::new(Problem::new(
    2,
    1,
    Some(vec![Some(1.0)]),               // bound per objective
    Some(vec![Some("<".to_string())]),   // objective[0] must be < 1.0
    Some(vec![-1]),
    vec![
        SolutionDataTypes::Real(Real::new(Some(-5.0), Some(5.0))),
        SolutionDataTypes::Real(Real::new(Some(-5.0), Some(5.0))),
    ],
    sphere,
));
```

**Separate functions of the variables**, `g(x) <= 0`, attach with a builder:

```rust
let problem = Problem::new(/* ... */)
    .with_variable_constraints(vec![|x: &Vec<f64>| 1.0 - x.iter().sum::<f64>()]); // sum(x) >= 1
```

Both optimizers use Deb's constrained-domination:

1. a feasible solution dominates any infeasible one;
2. among infeasible solutions, the smaller **total violation magnitude** wins — how far outside the feasible
   region the solution sits, not just how many constraints it breaks.

`sol.constraint_violation` counts broken constraints, `sol.constraint_violation_magnitude`
measures by how much, and `sol.feasible` is `true` when none are broken.

---

## Many objectives: NSGA-III

For 3 or more objectives, crowding distance stops spreading the front well; NSGA-III keeps diversity with a grid of reference points instead:

```rust
use puggles::nsga3::NSGAIII;

// 12 divisions on 3 objectives -> 91 reference points; population 0 = derived from them (92).
let mut ga = NSGAIII::new(Arc::clone(&problem), 0, 12, ExecutionMode::MultiThreaded).with_seed(42);
ga.run(40_000);
let front = ga.get_archive();
```

`focus_on(&aspiration, spread)` concentrates the search near target objective values mid-run (from `run_with`), and `clear_focus()` returns to the whole front.

---

## One smooth objective: CMA-ES

For a single objective over `Real` variables, CMA-ES learns how the variables interact and converges far more precisely than a genetic algorithm:

```rust
use puggles::cma_es::CmaEs;

let mut es = CmaEs::try_new(Arc::clone(&problem), ExecutionMode::MultiThreaded)?.with_seed(42);
es.run(10_000);
let best = &es.get_archive()[0];   // the best feasible solution; empty if there is none
```

With many local optima, or with integer, binary or permutation variables, use `NSGAII`, which also takes a single objective. CMA-ES suits up to a few hundred variables.

---

## Start from known solutions

`with_initial_solutions` puts your own solutions, such as an earlier front, into the starting population. The rest is random:

```rust
let mut ga = NSGAII::new(problem, 100, ExecutionMode::MultiThreaded)
    .with_initial_solutions(vec![vec![0.2, 0.8], vec![0.5, 0.5]])?;   // an error if one isn't valid
```

---

## Reproducible runs

`with_seed(seed)` (on every optimizer) seeds the initial population, crossover, mutation and selection, so a run repeats exactly — pair it with `ExecutionMode::Sequential`, since multithreaded evaluation interleaves non-deterministically. To pause and resume a run, see [Checkpoint & resume](#checkpoint--resume).

---

## Evaluate solutions yourself: ask and tell

When the objective lives somewhere else (a cluster, a lab, another program), take the solutions out and report the results back. The loop gives the same front as `run` with the same seed:

```rust
while ga.get_nfe() < 10_000 {
    let solutions = ga.ask(10_000 - ga.get_nfe());   // Vec<Vec<f64>>, one generation at most
    let outputs = evaluate_elsewhere(&solutions);    // objectives, then constraints
    ga.tell(outputs)?;
}
```

Every optimizer has it. See [`NSGAII::ask`](src/genetic_algorithms_v2.rs).

---

## Execution modes

Pass an [`ExecutionMode`](src/genetic_algorithms_v2.rs) to `NSGAII::new`:

| Mode | What runs |
| --- | --- |
| `Sequential` | Single-threaded CPU |
| `MultiThreaded` | All CPU cores via Rayon (**default**) |
| `GPU` | The attached device evaluator: a wgpu compute shader (see below) or any `BatchEvaluator` such as `RowScanEvaluator` |
| `Auto` | Times a few real evaluations on the first generation and picks the cheapest of the above; `execution_info()` says what it chose and why |

Because `GPU` can silently fall back to CPU (feature off, or no evaluator attached) and a batch objective bypasses per-solution parallelism, ask the optimizer what it will *actually* do:

```rust
let ga = NSGAII::new(problem, 100, ExecutionMode::GPU);
assert_eq!(ga.effective_mode(), ExecutionMode::MultiThreaded); // no GPU evaluator attached → CPU
```

---

## GPU acceleration (optional)

Build with `--features gpu` and attach a `GpuEvaluator` backed by a WGSL compute shader (see the shader interface documented at the top of [src/gpu_evaluator.rs](src/gpu_evaluator.rs)):

```rust
# // requires: features = ["gpu"]
use puggles::gpu_evaluator::GpuEvaluator;

// Panics without a usable GPU; `try_new_blocking` returns the error instead.
let evaluator = GpuEvaluator::new_blocking(shader_wgsl, solution_length, num_objectives);
let mut ga = NSGAII::new(problem, 200, ExecutionMode::GPU)
    .with_gpu_evaluator(evaluator);
ga.run(50_000);
```

On construction the evaluator prints the selected adapter to stderr (`puggles: GPU = ...`), so you can confirm a real device is in use. GPU applies only to single-objective-function problems (`EvalFn::Single`); batch problems always run their batch closure on the CPU. A CPU software renderer (e.g. llvmpipe) is detected and reported by `is_software_renderer()` rather than silently timed as a GPU.

---

## Objectives that scan a large dataset

When an objective reads a whole dataset (returns, call logs, sensor history), evaluating one solution at a time streams the data once per solution: at 1 GB and a population of 100, that is ~90 GB of memory traffic per generation. The evaluators here read each row once per generation for the whole population.

**Sums of `weights · row`** cover portfolios and other linear models. [`scan::Scan`](src/scan.rs) needs no kernel: pick the sums over all rows (`r`, `r²`, `|r|`, `min(r,0)²`) and turn them into objectives. It runs on every CPU core with SIMD, on the GPU, or decides by itself:

```rust
use puggles::scan::{RowSum, Scan, ScanDevice};

let scan = Scan::try_new(returns, assets, vec![RowSum::Sum, RowSum::SumOfSquares], true, ScanDevice::Auto)?;
problem.eval_fn = Arc::new(scan).objective(|s, n| {
    let n = n as f64;
    let mean: Vec<f64> = s[0].iter().map(|r| r / n).collect();   // s[sum][solution]
    let variance = s[1].iter().zip(&mean).map(|(r2, m)| r2 / n - m * m).collect();
    vec![variance, mean]
});
```

**Any other per-row work** needs a kernel, in Rust or WGSL. Both versions implement [`BatchEvaluator`](src/core.rs) and attach with `with_batch_evaluator`:

| Evaluator | Where | Notes |
| --- | --- | --- |
| [`RowScanEvaluator`](src/row_scan.rs) | CPU, Rayon over blocks of rows | f64, no feature flag. You write `prepare` / `kernel` / `finish` closures. |
| `GpuEvaluator::new_blocking_with_data(..).with_partials(blocks, k, finish)` | GPU (`gpu` feature) | A WGSL kernel writes one partial sum per row block; sums are combined in f64. f32 arithmetic on the device. |

```rust
use puggles::row_scan::RowScanEvaluator;

let scan = RowScanEvaluator::new(
    data,                                   // row-major rows × cols, f64
    cols,
    1,                                      // sums kept per solution
    |x: &[f64]| x.to_vec(),                 // prepare: once per solution per generation
    |x, row, acc| acc[0] += dist2(x, row),  // kernel: one row's contribution
    move |s| vec![s[0] / rows as f64],      // finish: sums -> objectives
);
let mut ga = NSGAII::new(problem, 100, ExecutionMode::GPU).with_batch_evaluator(scan);
```

On a 1 GB portfolio problem (2,000 evaluations) the per-solution path takes 25.8 s on 8 threads of an Intel Xeon and `Scan` 5.0 s; on an NVIDIA L4 `Scan` takes 1.5 s. A `RowScanEvaluator` gains less, because your kernel is called row by row: 1.0–1.9× over the per-solution path at 1 GB (single runs). Starting the GPU costs about half a second, so the CPU wins on small data; use `ExecutionMode::Auto` if the size varies. Methodology and numbers: [`sandbox/benchmarks_suite.md`](sandbox/benchmarks_suite.md) and [`sandbox/report_cuda_and_cloud.md`](sandbox/report_cuda_and_cloud.md). For a backend in another crate (e.g. CUDA), implement `BatchEvaluator` yourself — see [`puggles-cuda/`](puggles-cuda/).

---

## Built-in benchmark objectives

[`benchmark_objective_functions`](src/benchmark_objective_functions.rs) ships the standard test problems `zdt1`–`zdt4`, `zdt6` and `dtlz1`–`dtlz7` (any number of objectives), checked against pymoo's, plus a few small functions for smoke tests.

```rust
use puggles::benchmark_objective_functions::dtlz2;
let problem = Arc::new(Problem::new(12, 3, None, None, Some(vec![-1; 3]),
    types, |x| dtlz2(x, 3)));
```

---

## Convergence & stopping

Beyond a fixed evaluation budget, a run can stop when it stops improving:

```rust
ga.run_until_converged(max_nfe, patience, epsilon);          // per-objective-best plateau
ga.run_until_hv_converged(max_nfe, patience, epsilon, [11.0, 11.0]); // hypervolume plateau
```

Hypervolume is diversity-aware: it responds to the front filling in, not just extending.
`ga.archive_hypervolume(reference)` reports it directly, and `puggles::metrics` also provides
`hypervolume` for any number of objectives, `igd`, `igd_plus` and `spacing`.

---

## Island model

Several independent populations explored in parallel, then merged into one front. Trades
per-island depth for coverage, and is embarrassingly parallel:

```rust
use puggles::islands::{run_islands, IslandConfig};

let front = run_islands(problem, IslandConfig {
    islands: 8,
    population_size: 50,
    max_nfe_per_island: 10_000,
    seed: Some(0),
    ..Default::default()
});
```

Island `i` runs with `seed + i`, so a given base seed reproduces the whole run.

---

## Checkpoint & resume

`GaState` derives `serde`, so a run can be paused and resumed in any format:

```rust
let json = serde_json::to_string(&ga.save_state())?;
// ... later, against the same Problem ...
ga.load_state(serde_json::from_str(&json)?);
ga.run(cumulative_budget);
```

---

## Plots and a live dashboard (optional)

Enable the `plot` feature to watch a run in the browser, or to make ggplot-style interactive figures. Nothing visual is compiled in without it:

```rust
use puggles::plot::{aes, ggplot, Dashboard, RunMeta, Field::*};

let dash = Dashboard::start(RunMeta::from_problem(&problem), "127.0.0.1", 0)?;
dash.open_browser();
ga.run_with(10_000, |ga| dash.record(ga)); // live Pareto front, variables, convergence

ggplot(ga.get_archive()).aes(aes().x(Obj(0)).y(Obj(1)).color(Var(0))).geom_point().show()?;
```

The dashboard header shows whether evaluations run on the GPU, and on which device, or on CPU threads. Try it:

```bash
cargo run --release --features plot --example plot_pareto -- --live                              # ZDT1
cargo run --release --features plot --example plot_pareto -- --live --problem knapsack           # 250-item 0/1 knapsack
cargo run --release --features plot,gpu --example plot_pareto -- --live --problem knapsack --gpu # ...on the GPU
```

See [GUIDE.md](GUIDE.md#visualization--dashboard) for details.

---

## Runnable examples

```bash
cargo run --release --features plot --example plot_pareto        # figures; add `-- --live` for the dashboard
cargo run --release --features gpu --example native_cpu_gpu_quadratic  # CPU vs GPU on one problem
```

In a checkout of the repository, the `sandbox/` workspace (not shipped with the crate) has more: `cd sandbox && cargo run --release --example generic_opt` (also `portfolio_opt`, `supply_chain`, `bench_zdt1`).

---

## Testing

```bash
cargo test                              # core library (CPU paths)
cargo test --features gpu               # also compiles/exercises the GPU-gated code
cargo test --features plot,recorder-abi # plots, run recording, the dashboard server, and the
                                        # native interface the Python dashboard add-on uses
python scripts/check_versions.py        # the crate and both Python packages share one version
```

See [GUIDE.md](GUIDE.md) for the full API reference, custom operators, dominance/sorting internals, and tuning tips.
