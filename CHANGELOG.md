# Changelog

One version number covers the Rust crate (`puggles` on crates.io) and the Python packages
(`puggles` and, from 0.3.0, `puggles-dashboard` on PyPI). `scripts/check_versions.py` keeps
them in step.

## 0.6.0 — unreleased

Easier to switch to, and better at two things: portfolios, and smooth problems with one objective.

Seeded runs give different results than in 0.5.0, because NSGA-II picks parents differently and both
genetic algorithms replace repeated children.

### Added

- **pymoo problems run as they are (Python).** `pg.from_pymoo(problem)` takes a pymoo problem with
  bounds and inequality constraints, vectorized or elementwise, with real, integer or binary
  variables. Equality constraints and mixed variables given by `vars` raise `ValueError`.
- **CMA-ES**, for one objective over real variables: `CMAES` in Python, `cma_es::CmaEs` in Rust. On
  smooth problems it is far more precise than NSGA-II. With 10 variables and 10,000 evaluations
  (median of 15 seeds) it solves a rotated, badly scaled ellipsoid to an error of 1e-16, where
  NSGA-II is still at 3,000. With many local optima it is the other way round: on Rastrigin
  NSGA-II reaches 0.02 and CMA-ES 8. It supports constraints, batch, Numba, GPU and `ScanProblem`
  objectives, ask and tell, callbacks and the dashboard, and restarts when it stalls.
- **Start from solutions you have**, on every optimizer: `initial=X` in Python,
  `with_initial_solutions` in Rust. The rest of the starting population is random.
- **Fronts as arrays (Python).** `ga.front()` has `.X`, `.F` and `.G`, as pymoo's results do.
- `Problem::check_solution` (Rust) says whether a solution is valid for the problem.

### Changed

- **NSGA-II finds better portfolios.** Its tournaments now compare dominance before crowding, as
  pymoo does, instead of front rank. On portfolios of 20 assets with 1 KB to 1 GB of returns (31
  seeds), hypervolume rises at all five sizes and significantly at four, for example from 0.656 to
  0.698 at 1 KB. It was significantly behind pymoo at three sizes and now is at none. On 40 test
  problems, together with the next change, it is significantly better on 3 (TNK, Truss2D, BNH) and
  worse on 2 (ZDT1 by 0.0002 and ZDT6 by 0.002).
- **Children that repeat an existing solution are replaced** in NSGA-II and NSGA-III. This helps on
  problems with few variables. On the engineering problems RE31 to RE37 (31 seeds), NSGA-III is
  significantly better on 2 and worse on none.

### Breaking changes

- Rust: `CrowdingTournamentSelector::select_indices(n, size, better)` takes a function that says
  which of two contestants wins, instead of ranks and crowding distances.

## 0.5.0 — unreleased

Objectives can be closures, constraints can be returned with the objectives, you can evaluate
solutions yourself, and `ScanProblem` optimizes over large tables without writing a kernel. This
release changes some signatures; see "Breaking changes" below.

**Bug fixed from earlier versions:** the built-in `dtlz1`–`dtlz7` were not the published DTLZ
functions, so results from them can't be compared with other libraries. They are now. Seeded
runs give different results than in 0.4.0, because parent selection changed (see "Fixed").

### Added

- **Closures as objectives (Rust).** `Problem::new` takes any `Fn` that owns its data, so an
  objective no longer needs a global to reach a dataset. The same goes for batch objectives and
  variable constraints.
- **Constraints returned with the objectives.** `Problem::with_constraints(k)`, or
  `number_of_constraints=k` in Python: the objective returns `k` more values, each feasible when
  `<= 0`. Works for per-solution, batch, NumPy, Numba and GPU objectives and is saved in
  checkpoints. `Solution.returned_constraints` holds the values.
- **Ask and tell**, on both optimizers in Rust and Python: `ask()` returns the solutions to
  evaluate, `tell()` takes the results. The loop gives the same front as `run()` with the same seed.
  A Python `Problem` can leave out its objective.
- **`ScanProblem` (Python) and `scan::Scan` (Rust)** for objectives built from sums of
  `r = weights · row` over a large table: `r`, `r²`, `|r|` and `min(r, 0)²`. The table is read once
  per generation, on all CPU cores with SIMD or on the GPU, and is not copied. CPU results don't
  depend on the thread count or the SIMD width. On a 1 GB table (2,000 evaluations) it takes 5.0 s on
  8 threads of an Intel Xeon, against 8.3 s for pymoo with a Numba kernel, and 1.5 s on an NVIDIA L4.
- **ZDT1–4 and 6** as built-in problems, and `"dtlz4"` in `create_benchmark_problem`.
- **`hypervolume`** for any number of objectives and **`igd_plus`**. `archive_hypervolume` and
  `run_until_hv_converged` are no longer limited to 2 objectives.
- `NSGAIII` in Python takes `crossover_config` and `mutation_config`; in Rust its
  `crossover_manager` and `mutation_manager` are public.

### Faster

- **Large populations.** Non-dominated sorting no longer compares all pairs, and NSGA-III matches
  each solution with nearby reference directions only. Time per generation outside the objective,
  at population 10,000 on one core of an Apple M3 (median of 3 runs):

  | | Before | Now |
  | --- | --- | --- |
  | NSGA-II, ZDT1 (2 objectives) | 181 ms | 10 ms |
  | NSGA-II, DTLZ2 (3 objectives) | 397 ms | 11 ms |
  | NSGA-III, DTLZ2 (3 objectives) | 658 ms | 20 ms |

  Problems with constraints gain the most, and small populations gain too: about 2× at 100. This
  changes no result: a seeded run gives the same solutions as it does with the slow sort. In the full
  benchmark (Intel Xeon) the same three cases take 19, 22 and 35 ms, against 3,471, 2,237 and 3,374 ms
  for pymoo.

### Fixed

- **Every solution competes for parenthood equally often.** Tournaments drew contestants with
  replacement, so by chance about one solution in seven never competed in a generation. They now
  go through shuffled passes over the population, as in the original NSGA-II code. Over 31 seeds,
  NSGA-II's hypervolume is significantly better on 5 of 40 problems and worse on none. In the full
  benchmark against pymoo's NSGA-II with the same operators it is better on 1 (ZDT6), worse on 2 (TNK
  and Truss2D, by less than 0.001) and not significantly different on 37.
- **NSGA-III spreads its front as published.** It scaled objectives by the current range and always
  favoured the first of equally crowded reference directions. It now uses the paper's intercepts
  and picks at random. Together with the tournament change, over 31 seeds on 21 three-objective
  problems, hypervolume is significantly better on 10 (median on DTLZ5 0.184 → 0.193, C3-DTLZ1
  0.18 → 0.26) and worse on 1 (WFG1). In the full benchmark against pymoo's NSGA-III with the same
  operators it is better on 2 (WFG1 and C1-DTLZ1), worse on 2 (DTLZ2 by 0.0001, and WFG9) and not
  significantly different on 18.
- **Infeasible solutions are ranked by total violation,** as in the NSGA-II paper. The number of
  violated constraints used to come first. On 25 constrained test problems (31 seeds) neither rule
  was significantly better.
- **Python:** different problems can be optimized in different threads at the same time. They used
  to share one global objective.
- **Python:** an exception in an objective reaches you as itself. It used to become a
  `PanicException`.
- **Python:** `run_until_hv_converged` ignored `crossover_config` and `mutation_config`, and did not
  support batch objectives.
- `RowScanEvaluator` added its row blocks in an order that depended on thread scheduling, so two
  runs with the same seed could differ. The order is now fixed.
- A dataset larger than the GPU's buffer limit is an error that says so, not a panic.
- An objective that returns the wrong number of values is reported at the first evaluation.

### Breaking changes

Rust:

- `fast_non_dominated_sort` with a `Dominance` of your own uses a slower general sort. It now also
  honours it with one objective, where it used to apply Pareto dominance.
- `EvalFn::Single` and `EvalFn::Batch` hold an `Arc` of a closure. Write `EvalFn::single(f)` and
  `EvalFn::batch(f)`. Code that uses `Problem::new` doesn't change.
- `Problem` has a new field `number_of_constraints` (0 for none) and `Solution` a new field
  `returned_constraints`. This only matters if you build them as struct literals.
- `Problem.variable_constraints` holds `VariableConstraint` values. `with_variable_constraints`
  takes the same functions as before.
- `dtlz1`–`dtlz7` take the number of objectives: `|x| dtlz2(x, 3)`.
- Rust 1.89 or later is required, for the AVX-512 code.

Python:

- `dtlz1(x)`–`dtlz7(x)` take `number_of_objectives=3`; `alpha` of `dtlz4` moved to third place.
- An unknown `execution_mode` raises `ValueError`. It used to mean "sequential".
- A `Problem` without any objective is allowed, so forgetting one fails in `run()` and not in the
  constructor.

### Performance

- **[Full benchmark](sandbox/benchmarks_suite.md)** against pymoo, pymoors, moors, pygmo, DEAP, platypus
  and EvoMO: solution quality on 55 problems, optimizer overhead, large populations and large data,
  including where puggles loses.
- The optimizers are 2–3% slower with a cheap objective, the cost of closures and of keeping
  returned constraints with each solution: ZDT1 takes 15.6 ms instead of 15.1 ms, and DTLZ2 with 3
  objectives 47.7 ms instead of 46.4 ms (Apple M3).

## 0.4.0 — not published separately

All of this ships in 0.5.0.

The large-data and GPU paths below were described in the repository as part of 0.3.0, but that
release was published before they were written.

**Bug fixed from earlier versions:** in 0.1.0 to 0.3.0 the default mutation could only decrease a
value, so every search with real or integer variables was biased toward the lower bounds. That and
the other fixes in 0.3.1 (below) are included here. Rerun anything whose optimum may not sit at the
lower bounds.

### Changed defaults

- **SBX crossover** now crosses each gene with probability 0.5 and distribution index 15, as pymoo
  does. It used to cross every gene, with index 20. Over 31 seeds this is significantly better on
  ZDT1-4 and 6 and on DTLZ1, 2, 4 and 7, and about the same on Rastrigin and Rosenbrock. On
  3-objective DTLZ2 the hypervolume goes from 0.660 to 0.702 with NSGA-II (pymoo: 0.702) and from
  0.729 to 0.742 with NSGA-III (pymoo: 0.744).
- Seeded runs with real variables give different results from 0.3.1. To get the old behaviour, use
  `CrossoverConfig(sbx_probability=1.0, sbx_distribution_index=20.0)`, or in Rust
  `SimulatedBinaryCrossover::new(Some(1.0), Some(20.0))`.

### GPU from `pip install`

- The Python wheels include GPU evaluation (`GpuProblem`). It uses the system's Vulkan, Metal or
  DirectX 12 driver at run time, so the same wheel works on machines without a GPU.
- `GpuProblem` raises `RuntimeError` when there is no usable GPU or the shader is invalid, and
  `ValueError` for a bad problem definition, instead of a Rust panic.
- **Rust:** `GpuEvaluator::try_new_blocking` returns those errors as a `ConfigError`. The existing
  constructors still panic.

### Large-data evaluation

For objectives that scan a dataset, evaluating one solution at a time reads the data once per
solution. These paths read it once per generation for the whole population.

- **Rust:**
  - `core::BatchEvaluator` trait and `NSGAII/NSGAIII::with_batch_evaluator`: attach any device
    backend. It takes precedence over `with_gpu_evaluator`.
  - `row_scan::RowScanEvaluator`: CPU map-reduce over a row-major `f64` dataset
    (`prepare` / `kernel` / `finish` closures, Rayon over row blocks).
  - `GpuEvaluator::with_partials(blocks, k, finish)`: GPU map-reduce. A WGSL kernel writes one
    partial sum per row block and the CPU combines them in f64 (`core::reduce_partials`).
  - `ExecutionMode::Auto`: times a few real evaluations (and the attached device evaluator once)
    and picks the cheapest of sequential, multithreaded and device. `execution_info()` reports
    the choice.
  - The GPU evaluator detects CPU software renderers (`is_software_renderer()`) instead of
    silently timing them as a GPU.
- **Python:**
  - `Problem(batch_numpy=True)` hands the population to the batch objective as one `(P, n)`
    float64 array.
  - `Problem(objective_cfunc=..., cfunc_data=...)` runs a Numba `@cfunc` objective with the GIL
    released, so every Rayon thread calls it directly. `puggles.jit(f)` builds one from a plain
    function.
  - `GpuProblem(data=..., partial_blocks=..., partials_per_solution=..., finish=...)` exposes
    the GPU map-reduce mode.
- **`puggles-cuda/`:** an unpublished, standalone CUDA backend (`CudaEvaluator`, Rust-CUDA
  kernels, f64) that implements `BatchEvaluator`.
- On 1 GB of data the row scan is 1.0–1.9x faster than the per-solution path on 8 threads, and the
  GPU 2.3x (ambulance stations) to 22x (portfolios). The GPU loses to the CPU at 1 KB. Earlier
  versions of this file and the README said 9–11x and ~25x: those compared with pymoo, not with
  puggles' own per-solution path.

### Docs and tooling

- `benchmark_objective_functions::dtlz1`–`dtlz7` are documented as non-standard: they return
  `n - 1` objectives and need at least 6 variables. They were not changed.
- The GUIDE's batch-evaluation example now includes the `variable_constraints` and `encoding`
  fields that `Problem` requires.
- CI runs clippy with `-D warnings`. The crate is clippy-clean. Public objectives keep their
  `fn(&Vec<f64>)` signature, so the `ptr_arg` lint is allowed crate-wide.

## 0.3.1 — unreleased

Correctness fixes. **If you optimize real or integer variables with the default operators,
upgrade:** every earlier release (0.1.0 to 0.3.0) searched with a bias toward the lower bound.

### Fixed

- **Polynomial mutation could only decrease a gene.** It is the default for `Real` and `Integer`
  variables. The upper half of its distribution had the wrong sign, so it stepped down as well.
  Crossover hid part of the effect. On a 10-variable sphere (5,000 evaluations, median of 31
  seeds), the error with the optimum at the upper bound goes from 1.1e-1 to 2.1e-11, and with the
  optimum at 0.2 from 2.0e-3 to 4.2e-6.
- **SBX crossover** used the room below the parents to limit both children. The upper child could
  overshoot and was clamped, piling values up on the upper bound. Each child now uses its own side.
- **`pcx` and `undx` crossover** pulled children toward the sum of the parents instead of their
  mean. They are not used by default.
- **NaN objectives** tied with every value, so an invalid solution could dominate valid ones and
  take over the archive. A solution with a NaN objective now loses to every solution without one.
- **NaN decision-variable constraints** counted as satisfied. They now count as violated.

### Changed results

- Seeded runs give different results from 0.3.0.
- Results that looked good because the optimum was at the lower bound get slightly worse. ZDT1 is
  one: IGD goes from 0.0044 to 0.0050 in our benchmark. The same problem mirrored improves from a
  hypervolume of 0.782 to 0.869 (exact maximum: 0.877).
- With the same operator settings, NSGA-II now matches pymoo on the sphere, ZDT1 and
  3-objective DTLZ2.
- The README said NSGA-III was the best of any library measured. That compared it only with other
  libraries' NSGA-II. pymoo's NSGA-III does better on 3-objective DTLZ2 (hypervolume 0.744 against
  0.729), and the docs now say so.
- Speed is unchanged on ZDT1 and about 5% slower on DTLZ2.

### Tests

- Operators are checked for mirror symmetry, dominance for being a strict partial order, and every
  sort in the unit tests against the definition of a non-dominated front.

## 0.3.0 — 2026-10-30

### Visualization (optional everywhere)

- **Rust:** a new `plot` feature (adds only `serde_json`) with three parts:
  - `ggplot`-style interactive figures.
  - `RunHistory` run recording, saved as `.pgrun.json`.
  - A live browser `Dashboard`. The page shows:
    - the front in 2-D, 3-D, parallel coordinates or a scatter matrix
    - decision variables and convergence (IGD, hypervolume, ...)
    - pause and stop controls, and goals with NSGA-III steering
    - run comparison and grouped results with significance tests
    - custom columns, remote access with a token, and a standalone HTML export

  Nothing visual is compiled without the feature.
- **Python:** the dashboard is a separate, optional wheel, `puggles-dashboard`, installed with
  `pip install "puggles[dashboard]"`. The core `puggles` wheel contains no visual code.
  - With the add-on installed, `puggles.Dashboard`, `show`, `load`, `reference_front` and
    `python -m puggles.dashboard` load on first use.
  - Without it, those names raise an `ImportError` that gives the install command.
- The add-on records natively through a small versioned C ABI (`puggles::recorder_abi`,
  internal feature `recorder-abi`). With a built-in objective, a watched run keeps the GIL
  released and its full multithreaded speed.
- If the core and add-on versions don't match, the core issues a `RuntimeWarning` and falls
  back to calling the dashboard as a plain Python callback.

### Optimizers

- `run_with(max_nfe, |ga| -> bool)` on `NSGAII` and `NSGAIII` observes or steers every
  generation. With a seed, an observed run is identical to `run`.
- NSGA-III steering: `focus_on(&aspiration, spread)` and `clear_focus()`.
- `execution_info()` reports requested vs. effective execution mode, CPU threads, the GPU device,
  and the reason for any fallback.
- `last_generation_times()` reports seconds spent in variation, evaluation, selection and the
  archive.
- `take_archive()` added.
- NSGA-III also gets `effective_mode()` and `gpu_evaluations()`. From Python it now runs a
  `GpuProblem`, and its `run()` accepts `callback=`.
- The archive no longer collects copies of identical genomes.

### Performance

- **NSGA-II:** about 9% faster on ZDT1 (30 real variables). A small mixed-integer constrained
  problem runs at the same speed. Seeded runs evolve exactly the same populations as 0.2.0; the
  archive differs only by the duplicate removal above.
  - Archive de-duplication hashes genomes in place.
  - Archive survivors and batch/GPU outputs are moved rather than cloned.
  - Mutation runs on the owned child, with no extra clone and no per-gene operator lookup.
  - Crossover returns a pair rather than a `Vec`.
- **NSGA-III:** about 24% faster on DTLZ2. It sorts once per generation instead of two or three times,
  because the next generation reuses the survival ranks. Crowding ties are now broken by
  population index, so seeded NSGA-III results differ from 0.2.0. Front quality is unchanged
  (DTLZ2, 60 seeds).
  - Survivors are moved, not cloned.
  - Niching is single-pass, and reference-point norms are computed once.
- **Dashboard:**
  - The population is sampled while it's being copied, not copied and then thinned.
  - Each new frame is serialized once for all open tabs.
  - Getters no longer clone the whole run history.
- **Python:**
  - Results move into `Solution` objects instead of being copied.
  - Objective trampolines take the callable registry lock only for the lookup.

### Fixed

- **Security:** the Python bindings move from pyo3 0.25 to 0.29.3, which fixes
  GHSA-36hh-v3qg-5jq4 (high; out-of-bounds read in `PyList`/`PyTuple` iterators) and
  GHSA-chgr-c6px-7xpp (moderate; missing `Sync` bound on `PyCFunction::new_closure` closures).
- Python objectives were called with the callable registry locked. A callable that dropped a
  `Problem` (whose destructor takes the same lock) deadlocked the run.

### Packaging

- crates.io goes from 0.1.0 straight to 0.3.0. The 0.2.0 crate was never published, so its
  changes below reach crates.io for the first time here.
- The published crate now excludes the Python packages, CI files and scripts.

## 0.2.0 — 2026-09-11 (PyPI only)

- **Permutation encoding** for ordering problems (TSP, scheduling): `with_permutation_encoding()`
  in Rust, `permutation=True` in Python. It uses order crossover (OX1) and swap mutation.
- **Island model:** `islands::run_islands` and Python `run_island_model` run independent,
  seeded populations in parallel and merge their fronts.
- **Checkpoint & resume from Python:** `save_state()` returns JSON and `load_state(...)`
  restores it.
- **Front-quality metrics in Python:** `hypervolume_2d`, `igd`, `spacing`,
  `archive_hypervolume`, and `run_until_hv_converged` (stop when hypervolume plateaus).
- **Deb's constrained-domination:** ties between infeasible solutions are broken by total
  violation magnitude (`constraint_violation_magnitude`).
- **Closed bounds:** `[lower, upper]` everywhere.
- `try_new` constructors return `ConfigError`. Invalid configuration raises `ValueError` in
  Python instead of panicking.
- NSGA-III supports batch objectives and a GPU evaluator.
- `create_benchmark_problem` checks the objective count.

## 0.1.0 — 2026-08-31

- First release on crates.io and PyPI:
  - NSGA-II and NSGA-III
  - real, integer and binary variables
  - objective and decision-variable constraints
  - Rayon parallelism, batch objectives, and optional GPU evaluation (WGSL)
  - seeded runs, checkpoints and metrics
- Python bindings (abi3 wheels for CPython 3.9+).
