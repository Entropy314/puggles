# Changelog

One version number covers the Rust crate (`puggles` on crates.io) and the Python packages
(`puggles` and, from 0.3.0, `puggles-dashboard` on PyPI). `scripts/check_versions.py` keeps
them in step.

## 0.4.0 — unreleased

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
- Measured on a 1 GB dataset (Apple M3): the row scan is 9–11x faster than the per-solution
  path and the GPU ~25x. The GPU loses to the CPU at 1 KB. Results are in
  `sandbox/benchmarks_datasets.md` and `sandbox/benchmarks_ems.md`.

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
