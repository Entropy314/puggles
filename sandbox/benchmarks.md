# puggles Benchmark Analysis

> **Quality numbers under review.** Everything below except §4 was measured before the 0.3.1 fixes,
> when the default mutation could only decrease a variable. That helps on problems whose optimum is at
> the lower bound, such as ZDT1. Hypervolume, IGD and best-fitness comparisons need a rerun; timings
> are much less affected. See the [changelog](../CHANGELOG.md).

**Machine:** Apple M3 — 8 logical CPU cores, 10-core GPU (Metal)
**Rust:** release profile with `lto = true`, `codegen-units = 1`, rustc 1.94
**Python (.venv):** polars-py 1.40.1 · numpy 2.4.6 · pymoo 0.6.1.6 · DEAP 1.4 · platypus-opt 1.4.1
**Rust GA crates (§5):** genevo 0.7.1 · genetic_algorithm 0.27.2 (both single-objective)
**Date:** 2026-09-09

> **Optimized build.** These numbers reflect several performance changes: (1) `CrossoverManager`
> now calls each operator **once per pair** instead of once per gene (was O(D²) work + ~2D
> full-solution clones per pair); (2) parent selection reuses the ranks from environmental
> selection, so there is **one non-dominated sort per generation instead of two**; (3)
> survivors are **moved** out of the combined population and parents are indexed in place —
> no per-generation `Solution` clones for selection; (4) the RNG is `SmallRng` (xoshiro) rather
> than `StdRng` (ChaCha); and (5) `lto = true` + `codegen-units = 1`. Combined, the optimizer is
> **~3.8× faster** on the portfolio problem (176 ms → 46 ms) and **~2.3×** on ZDT1 (62 → 27 ms),
> with identical solution quality (IGD unchanged) and memory.
>
> **puggles is measured two ways.** *native* rows run the pure-Rust examples; *py* rows run the
> restored pyo3/maturin Python bindings (`python/` crate) with a **Python-callable objective** —
> apples-to-apples with how pymoo/platypus/DEAP are used. Every eval crosses the FFI boundary and
> re-acquires the GIL, so `py` runs always execute Sequential; it is still far faster than the
> other Python libraries because the GA machinery (sort/select/variation) stays in Rust. Install
> the bindings with `cd python && maturin develop --release` (pyo3 0.25 supports Python 3.14 natively).

**Run:**

```bash
cd sandbox
# Build + install the Python bindings once (for every "puggles (py)" row):
( cd ../python && ../sandbox/.venv/bin/maturin develop --release )

cargo run --release --example bench_zdt1                       # §1 + §2 (CPU, native)
.venv/bin/python bench_python.py                               # §1 (5-way: +puggles-py/pymoo/platypus/DEAP)
cargo run --release --features gpu --example bench_gpu         # §2 (GPU crossover)
cargo run --release --example bench_large_data                 # §3a pipeline timing + memory
cargo run --release --example bench_mem                        # §3b optimizer RSS (puggles native, isolated)
for l in puggles pymoo platypus deap; do .venv/bin/python bench_opt_mem.py $l; done  # §3b optimizer RSS (isolated)
.venv/bin/python bench_dtlz.py                                 # §4 (DTLZ2 3-obj 5-way: time + HV + IGD)
cargo run --release --example bench_singleobj                  # §5a (Rastrigin: puggles vs genevo vs genetic_algorithm)
cargo run --release --example bench_tsp                        # §5b (TSP/permutation: same three libraries)
```

---

## Contents

1. [ZDT1 NSGA-II — Algorithm Comparison](#1-zdt1-nsga-ii--algorithm-comparison)
2. [Objective Cost — When Parallelism and the GPU Win](#2-objective-cost--when-parallelism-and-the-gpu-win)
3. [Large Dataset Pipeline — 10 KB → 1 GB](#3-large-dataset-pipeline)
   - [3a. Preprocessing: CSV load + covariance](#3a-preprocessing-csv-load--covariance)
   - [3b. Optimizer comparison (size-invariant)](#3b-optimizer-comparison-size-invariant)
4. [Many-Objective: DTLZ2 (3 objectives)](#4-many-objective-dtlz2)
5. [Single-Objective & Permutation: puggles vs genevo vs genetic_algorithm](#5-single-objective--permutation--puggles-vs-genevo-vs-genetic_algorithm)
   - [5a. Rastrigin (real-valued)](#5a-rastrigin-real-valued)
   - [5b. TSP (permutation-encoded)](#5b-permutation-encoding--travelling-salesman)
6. [Bugs Fixed During Benchmarking](#6-bugs-fixed-during-benchmarking)
7. [Summary and Guidance](#7-summary-and-guidance)
8. [Dataset Scaling and Faster Evaluation Paths (Nov 2026)](#8-dataset-scaling-and-faster-evaluation-paths-nov-2026)

> **Update (Nov 2026):** §8 summarizes a new benchmark on real stock data from 1 KB to 1 GB, where every
> evaluation scans the full dataset, against all five other libraries. It also covers the new evaluation paths
> (map-reduce GPU kernel, NumPy array hand-off, GIL-free Numba callbacks, PyTorch/JAX, CubeCL, CUDA).
> Details: [`benchmarks_datasets.md`](benchmarks_datasets.md); what changed and why: [`performance_changes.md`](performance_changes.md).

---

## 1. ZDT1 NSGA-II — Algorithm Comparison

**Problem:** ZDT1 — canonical two-objective benchmark, N=10 continuous variables in [0,1].
`f1 = x1`, `g = 1 + 9/(N−1)·Σ(x2…xN)`, `f2 = g·(1 − √(f1/g))`. True front: `x2…xN = 0`, `f2 = 1 − √f1`.

**Settings:** pop=100 · NFE=10,000 · 5 runs (Rust) / 3 runs (Python) · 1 warm-up
**Metric:** IGD — mean distance from 100 reference points on the true front to the nearest archive point. Lower is better.

| library | ms / run | ±std | IGD | ±std |
| --- | --- | --- | --- | --- |
| **puggles (native, sequential)** | **19.6** | 1.2 | 0.0053 | 0.0001 |
| puggles (native, parallel) | 35.5 | 0.2 | 0.0051 | 0.0001 |
| **puggles (py)** | **31.8** | 3.1 | 0.0051 | 0.0003 |
| pymoo | 215.4 | 12.8 | 0.0045 | 0.0004 |
| DEAP | 843.4 | 4.2 | 0.0048 | 0.0003 |
| platypus | 1062.1 | 3.9 | 0.0108 | 0.0108 |

**Convergence:** all libraries reach IGD ≈ 0.005 — identical solution quality (platypus shows one poorly-converged run in this batch, inflating its mean/std; its median is ≈ 0.005). ZDT1 converges for any correct NSGA-II within 10,000 NFE.

**Why puggles is fastest (27 ms vs pymoo 215 ms — ~8×):** ZDT1 costs ~30–70 ns per evaluation, so the ~0.7 ms of actual objective math is <1% of runtime. Everything else is **algorithm overhead** — non-dominated sort, crowding distance, selection, variation, allocation — which compiled Rust does with far less per-item cost than pymoo's NumPy batch dispatch, and ~13–16× less than the pure-Python loops in platypus/DEAP.

**puggles (py) — 31.8 ms, ~7× faster than pymoo — despite a Python objective.** The bindings call a Python `lambda` per evaluation (FFI + GIL re-acquire each time), yet the whole GA loop stays in Rust, so it lands within ~1.2× of native puggles and still crushes the other Python libraries. This is the fair "use puggles from Python" number; a native Rust objective (no per-eval GIL) matches the native row.

**Batch objectives amortize the GIL.** For an *expensive* Python objective, pass
`batch_objective_function=f` where `f(pop) -> objectives` evaluates the whole population at once
(one GIL crossing per generation, vectorized in NumPy) instead of one call per solution. On a
moderately expensive objective (20-asset portfolio quadratic form) that was **~1.8× faster than the
per-solution path** (21.7 vs 38.8 ms). For a trivially cheap objective like ZDT1 it's a wash — the
list↔NumPy conversion cancels the savings — so reach for it only when the objective itself is costly.

**Why parallel ≈ sequential here:** Rayon's task spawn/join (~1–10 µs) dwarfs a 30 ns objective call, so threading only adds overhead. This is the **algorithm-dominated regime** — see §2 for the opposite.

---

## 2. Objective Cost — When Parallelism and the GPU Win

### 2a. Expensive objective on the CPU

An O(N²) coupling simulation (~300 µs/eval) puts the run in the **evaluation-dominated regime**, where Rayon pays off (same GA settings as §1, timing only):

| mode | ms / run | ±std |
| --- | --- | --- |
| puggles (sequential) | 130.1 | 0.1 |
| **puggles (parallel)** | **58.7** | 0.3 |

**2.2× on 8 cores.** Sub-linear because the serial algorithm overhead (§1) doesn't parallelize; net evaluation time alone scales ~3×. **Python cannot do this** — the GIL blocks threads and multiprocessing serialization dominates at this granularity (estimated ≥ 30× slower).

### 2b. CPU vs GPU across objective cost

Same objective on CPU (Rust) and GPU (generated WGSL compute shader), sweeping per-evaluation cost via dimension D and inner work W (pop=256, NFE=20,000). Objective: `f1 = Σᵢ Σ_{k<W} cos(xᵢ·(k+1))`, `f2 = Σᵢ (xᵢ−0.5)²`. Device auto-selected: **Apple M3 (Metal)**.

| config | dims · work | seq (ms) | par (ms) | gpu (ms) | par vs seq | gpu vs par |
| --- | --- | --- | --- | --- | --- | --- |
| cheap | D=20 · W=1 | 90 | 65 | 209 | 1.38× | 3.2× slower |
| light | D=50 · W=16 | 132 | 86 | 199 | 1.53× | 2.3× slower |
| medium | D=100 · W=128 | 1,045 | 336 | 226 | 3.11× | 1.5× faster |
| heavy | D=200 · W=512 | 7,241 | 1,735 | 599 | 4.17× | 2.9× faster |
| v.heavy | D=400 · W=2048 | 54,236 | 13,683 | 2,857 | 3.96× | 4.8× faster |

Two crossovers as the objective gets heavier: CPU **parallel** pulls further ahead of sequential (1.4× → 4.2× on 8 cores), and the **GPU** goes from losing (overhead-bound) to winning decisively — **up to 4.8× over the 8-core CPU** (≈19× over single-thread) at v.heavy. The crossover is around D=100 (`medium`).

(Re-measured after the §5 sort optimization. The lighter CPU paths shift the picture slightly vs the earlier report: at the cheap/light end the GPU looks relatively *worse* — the CPU got faster while GPU upload/dispatch/readback latency is fixed — but once evaluation dominates (medium and up) the GPU wins by a wider margin, since the run is now bounded by the objective, exactly what the GPU accelerates.)

**GPU + data-driven objectives:** `GpuEvaluator::new_blocking_with_data(...)` now uploads read-only data bound at `@group(0) @binding(3)`, so a data-driven objective (e.g. the §3 portfolio's 20×20 covariance) *can* run on the GPU — though for that tiny objective the CPU still wins (per §2b, GPU only pays off once per-evaluation compute is large). For objectives that **scan a large dataset**, use the map-reduce mode `GpuEvaluator::with_partials` (§8). It reads the data once per generation for all solutions and is 8.8× faster than pymoo at 1 GB.

**Threshold rule:** use `ExecutionMode::MultiThreaded` when evaluation exceeds ~100 µs; below that, Rayon overhead erases the benefit. Reach for GPU only when per-evaluation compute is large *and* readback is amortized.

---

## 3. Large Dataset Pipeline

**Problem:** portfolio optimization — minimize variance and maximize return over 20 assets, weights normalized to sum to 1 inside the objective. **Pipeline:** CSV load → 20×20 covariance → NSGA-II (pop=200, NFE=10,000).

Datasets are synthetic single-factor daily returns:

| label | rows | file size |
| --- | --- | --- |
| 10kb | 53 | 11 KB |
| 1mb | 5,500 | 1.1 MB |
| 10mb | 55,000 | 11 MB |
| 100mb | 549,000 | 105 MB |
| 1gb | 5,600,000 | 1.07 GB |

Generate: `head -n 54 data/returns_1mb.csv > data/returns_10kb.csv` (10kb), `scripts/gen_datasets.py` (1–100 MB), `scripts/gen_1gb.py` (1 GB). Memory figures are peak RSS sampled every 10 ms (sysinfo in Rust, psutil in Python).

### 3a. Preprocessing: CSV load + covariance

This is the only stage that scales with dataset size. Rust uses polars(Rust) + a serial covariance loop; Python uses polars(Python) + numpy BLAS `cov`.

| size | rows | Python load (ms) | Python cov (ms) | Rust load (ms) | Rust cov (ms) |
| --- | --- | --- | --- | --- | --- |
| 10kb | 53 | 16.7 | 49.4 | 4.9 | 0.1 |
| 1mb | 5,500 | 12.0 | 12.6 | 4.1 | 1.1 |
| 10mb | 55,000 | 16.9 | 12.7 | 25.9 | 10.4 |
| 100mb | 549,000 | 82.0 | 49.1 | 237.6 | 101.3 |
| 1gb | 5,600,000 | 622.9 | 1091.4 | 3546.8 | 1186.2 |

- Small-dataset Python numbers (10kb/1mb) are interpreter/numpy warm-up, not real work.
- At 1 GB, Python-polars `read_csv` (eager, multithreaded) loads faster than the Rust example's `LazyCsvReader().collect()` (which also reads the date column) — a reader-config artifact on the same polars core, not a fundamental gap. Covariance is comparable (Rust 1.14 s vs numpy 1.09 s). Parallelizing the Rust cov loop and skipping the date column would close both gaps.

**Pipeline memory scales with the dataset, not the optimizer.** Peak RSS (whole Rust process, sampled every 5 ms) at each stage:

| size | load (MB) | cov (MB) | opt stage (MB) |
| --- | --- | --- | --- |
| 10kb | 8 | 11 | 13 |
| 1mb | 13 | 17 | 18 |
| 10mb | 39 | 29 | 36 |
| 100mb | 259 | 243 | 243 |
| 1gb | 2105 | 1841 | 1789 |

The "opt stage" RSS retains the loaded returns matrix (the process doesn't free it), so it tracks
dataset size — but that memory is the *DataFrame*, not the optimizer: run in isolation the
optimizer needs only ~8 MB (see §3b). At 1 GB the process peaks around ~2 GB (the 1.07 GB CSV
expands in memory during parsing).

### 3b. Optimizer comparison (size-invariant)

The optimizer never touches raw returns — it only sees the **20×20 covariance and 20 means**, so optimization time is **independent of dataset size**: native sequential opt is flat at ~27 ms across 10kb → 1gb, parallel ~29 ms. (These are post-optimization — the pop=200 combined sort is N=400, right where Best-Order-Sort and the reduced clones pay off, so the portfolio dropped from ~47 ms; see §5.)

Head-to-head on the identical problem (pop 200, NFE 10,000). **Each optimizer runs in its own
process on a synthetic 20×20 covariance (no dataset load)**, so peak RSS is a clean
"runtime + optimizer working set" figure — not contaminated by a shared process that loaded a
big DataFrame. Drivers: [`bench_mem.rs`](examples/bench_mem.rs) (Rust) and
[`bench_opt_mem.py`](bench_opt_mem.py) (one Python process per library).

| optimizer | opt time (ms) | peak RSS (MB) | vs puggles (time) |
| --- | --- | --- | --- |
| **puggles (native, sequential)** | **27.2** | **8** | 1.0× |
| **puggles (native, parallel)** | **29.3** | **9** | 1.1× |
| puggles (py) | 73.9 | 36 | 2.7× slower |
| pymoo (NSGA2, vectorized numpy) | 217.4 | 72 | 8× slower |
| DEAP (NSGA-II) | 1681.2 | 42 | 62× slower |
| platypus (NSGA-II) | 1700.2 | 38 | 63× slower |

**puggles (native) is ~8× faster than pymoo and ~60× faster than the pure-Python libraries — at
~5–9× less memory** (8 MB vs 38–72 MB). The Python figures are dominated by the interpreter +
numpy baseline; pymoo's vectorized batch evaluation allocates the largest arrays (72 MB), while
the pure-Python loops in platypus/DEAP stay smaller (38–42 MB) but pay ~60× in time. As in §1,
sequential ≈ parallel — a 20-variable quadratic is far too cheap for threading to help.

**puggles (py) — 74 ms / 36 MB.** Still ~3× faster than pymoo from Python. Its 36 MB is the
numpy-backed objective's baseline (the portfolio objective calls numpy, so numpy is imported into
the process), *not* the optimizer: the optimizer working set is the same ~8 MB as native — the
extra memory is the shared numpy/interpreter cost every Python library here also pays.

---

## 4. Many-Objective: DTLZ2

**Problem:** DTLZ2 — a canonical *three-objective* benchmark. n=12 variables in [0,1]; the first
M−1 are angles, the remaining k=10 drive the distance term `g = Σ(xᵢ−0.5)²`. The true Pareto
front is the unit-sphere first octant (`Σ fᵢ² = 1`). Standard formulation used identically across
all libraries — native Rust ([`bench_dtlz.rs`](examples/bench_dtlz.rs)) and Python
([`bench_dtlz.py`](bench_dtlz.py)). (The library's built-in `dtlz2` couples its objective count to
n and is *not* used here; the benchmark uses the standard M=3 form so fronts are comparable.)

**Settings:** pop=100 · NFE=20,000 · 31 runs (native: 5 timed runs, one front scored) · puggles 0.4.0, Apple M3, 2026-12-30
**Metrics — computed uniformly for every library** with pymoo's indicators against the true front:
**HV** (hypervolume, ref point `[1.1,1.1,1.1]`, higher = better; the exact front scores 0.807) and
**IGD** (lower = better, against the 91 reference points both NSGA-III versions aim for). Means:

| library | algorithm | ms / run | ±std | HV ↑ | IGD ↓ |
| --- | --- | --- | --- | --- | --- |
| **puggles (native)** | NSGA-II | **47.3** | 1.3 | 0.704 | 0.069 |
| puggles (py) | NSGA-II | 79.2 | 1.1 | 0.701 | 0.072 |
| pymoo | NSGA-II | 399.3 | 8.0 | 0.702 | 0.073 |
| platypus | NSGA-II | 2153.6 | 31.3 | 0.700 | 0.073 |
| DEAP | NSGA-II | 1540.1 | 13.1 | 0.701 | 0.073 |
| puggles-III (py) | NSGA-III | 70.7 | 0.3 | 0.742 | 0.005 |
| pymoo-III | NSGA-III | 452.0 | 8.1 | **0.743** | **0.002** |

**Speed:** puggles is fastest with both algorithms. NSGA-II is ~8× faster than pymoo native and
~5× from Python; NSGA-III from Python is ~6× faster than pymoo's. The objective is a plain Python
function for puggles (py), platypus and DEAP, and vectorized NumPy for pymoo.

**Quality:** NSGA-II scores the same in every library. For three or more objectives use NSGA-III:
NSGA-II ranks by crowding distance, which spreads solutions poorly as objectives grow. pymoo's
NSGA-III is slightly better than puggles' (medians over 31 seeds: hypervolume 0.744 against 0.742,
IGD 0.002 against 0.004). puggles normalizes objectives with a simplified method (see the note in
[`nsga3.rs`](../src/nsga3.rs)), which may be the remaining difference; that is untested.

*Corrections:* an earlier version of this section compared puggles' NSGA-III only with other
libraries' NSGA-II and wrongly said it wins outright. Before 0.4.0 puggles also scored lower here
(NSGA-II 0.660, NSGA-III 0.729) because its default crossover changed every gene.

---

## 5. Single-Objective & Permutation — puggles vs genevo vs genetic_algorithm

Everything above is **multi-objective** (NSGA-II, Pareto fronts). Two popular Rust GA crates,
[**genevo**](https://docs.rs/genevo) 0.7 and
[**genetic_algorithm**](https://docs.rs/genetic_algorithm) 0.27, are **single-objective only** —
scalar fitness, no Pareto/NSGA machinery (genetic_algorithm's own docs say *"for multiple
objectives, combine them into a weighted sum"*). They therefore **cannot** run ZDT1/DTLZ2/the
portfolio front; comparing them there would be meaningless. So this section drops to level playing
fields both crates *can* run: a real-valued function (§5a) and, separately, a permutation-encoded
tour (§5b) — puggles runs its NSGA-II with a single objective in both.

### 5a. Rastrigin (real-valued)

Minimize the **Rastrigin** function (continuous, N=10, global minimum 0 at the origin).

**Apples-to-apples budget.** The fair budget for a GA comparison is a fixed number of *actual
objective-function evaluations* (NFE) — **not** generations, because `genetic_algorithm` caches
fitness (unchanged chromosomes aren't re-evaluated), so equal generations would let it do far fewer
real evaluations than the others. A shared atomic counter inside the objective enforces the budget:
puggles's `run(NFE)` counts its own evaluations, genevo is stepped manually until the counter hits
NFE, and `genetic_algorithm`'s generation count is calibrated to spend ≈ NFE. All three land within
±1% of the same 20,000 evaluations.

**Settings:** N=10 · pop=100 · **budget = 20,000 evaluations** · 15 runs (puggles &
genetic_algorithm seeded per run; genevo averaged over the 15) · 1 warm-up.
Driver: [`examples/bench_singleobj.rs`](examples/bench_singleobj.rs).

| library | ms / run | ±std | best f (→ 0) | µs / eval |
| --- | --- | --- | --- | --- |
| genetic_algorithm | **3.1** | 0.0 | 4.45 | **0.16** |
| genevo | 8.5 | 0.3 | 2.53 | 0.42 |
| puggles | 14.2 | 1.5 | **0.50** | 0.71 |

At an equal evaluation budget (all far from a random start ≈ 40), **puggles reaches the best solution
per evaluation** — best f ≈ 0.5 vs genevo 2.5 and genetic_algorithm 4.5. Its real-coded SBX +
polynomial operators and rank-based selection extract the most from each of the 20,000 evaluations;
genetic_algorithm's default uniform crossover + single-gene mutation explore the multi-modal landscape
most weakly. The trade-off is **wall-time per evaluation**: genetic_algorithm cheapest (0.16 µs),
genevo next (0.42 µs), puggles 0.71 µs — so puggles turns each evaluation into the best solution but
spends the most time doing so.

**puggles was ~3.7× slower per evaluation before an optimization pass** (2.75 → 0.75 µs/eval;
55 → 15 ms/run). NSGA-II had been running a naive O(MN²) non-dominated sort + crowding pass every
generation. Four changes fixed it:

- **Single-objective fast path** ([`src/dominance.rs`](../src/dominance.rs)): M=1 ranks by the one
  objective in O(N log N), skipping the Pareto machinery — the bulk of the single-objective win.
- **De-virtualized dominance**: the comparison had been dispatched through a `&dyn Dominance` trait
  object once per pair (~4M non-inlined calls/run); it is now generic and inlined.
- **ENS-SS non-dominated sort**: the classic O(MN²) all-pairs loop is replaced by Efficient
  Non-dominated Sort (sort once, then compare each solution only against already-placed ones) —
  identical fronts, fewer comparisons. This is what speeds the *multi-objective* runs.
- **Fewer clones**: crossover returns the operator's children directly for single-type problems
  (~2 `Solution` clones/pair instead of ~4), and `update_archive` clones only front-0 candidates
  (a feasible non-front-0 solution is always dominated by a feasible rank-0 one), not every feasible one.

Quality is unchanged everywhere — ZDT1 IGD 0.0053, DTLZ2 HV/IGD within run noise — while wall-time
dropped across the board: **single-objective 55 → 15 ms (~3.7×), ZDT1 27 → 20 ms, DTLZ2 71 → 56 ms**.
The multi-objective gains are smaller because ENS's edge grows with population size — at N ≈ 200 it is a
moderate constant-factor win. **Best-Order-Sort** was later added for larger populations: below
~N=200 ENS-SS is faster (BOS's per-objective sorted lists cost more than they save), so
`fast_non_dominated_sort` routes small sorts to ENS and only uses BOS above the threshold, where it
grows from ~1.4× (N=500) to ~2.3× (N=4000) faster. At the benchmarks' pop=100 the sort stays on ENS,
so these numbers are unchanged. (Deferred: SmallVec-lighten the `Solution` struct.)

So at equal evaluations it is no longer a lopsided gap: puggles is now within ~2× of genevo's
per-evaluation cost while matching its quality. genetic_algorithm stays cheapest per evaluation (its
aggressive fitness caching + light operators) but converts each evaluation into the poorest solution.

### 5b. Permutation encoding — travelling salesman

Rastrigin is real-valued; permutation encoding (`Problem::with_permutation_encoding()`, added
alongside this section) is a different representation entirely — genes are a permutation of
`0..N`, so whole-vector operators (order crossover, swap mutation) replace the per-gene ones.
Both Rust crates have their own permutation machinery, so the same three libraries can be raced
on it: minimize the length of a closed tour over N random cities.

**Each library's own permutation operators — not a shared one:**

- **puggles** — `Encoding::Permutation`: order crossover (OX1) + swap mutation
  ([`src/genetic_operators/{crossover,mutation}.rs`](../src/genetic_operators)).
- **genevo** — a custom `GenomeBuilder<Vec<usize>>` plus its built-in `OrderOneCrossover` (OX1)
  and `SwapOrderMutator` (`genevo::operator::prelude`) — the same OX1 family puggles uses.
- **genetic_algorithm** — `UniqueGenotype`. Its own docs say it *"does not support gene or point
  crossover"* for permutation genomes — only `CrossoverClone`/`CrossoverRejuvenate`, neither of
  which recombines genes at all. So this library's TSP search is swap-mutation + selection only;
  that is a real difference in what is being compared, not a missed tuning knob.

**Settings:** 30 cities · pop=60 · **budget = 60,000 evaluations** · 10 runs (puggles &
genetic_algorithm seeded per run) · 1 warm-up. Same equal-NFE approach as §5a (`genetic_algorithm`
caches fitness, so generation count isn't a fair unit). Driver:
[`examples/bench_tsp.rs`](examples/bench_tsp.rs).

| library | ms / run | ±std | evals | best tour (→ shorter) | µs / eval |
| --- | --- | --- | --- | --- | --- |
| genetic_algorithm | **26.1** | 0.1 | 56,899 | 621.77 | **0.46** |
| puggles | 33.8 | 0.3 | 60,000 | **540.47** | 0.56 |
| genevo | 35.0 | 0.7 | 60,048 | 543.03 | 0.58 |

**puggles and genevo land within 0.5% of each other** (540.47 vs 543.03) — unsurprising, since
both use the same OX1-crossover-plus-swap-mutation family. **genetic_algorithm's tour is 15%
longer** despite being the fastest per evaluation: without real recombination, swap mutation alone
can't propagate a good sub-tour from one individual to another, only wander the current one. This
is the mirror image of §5a's finding — there, genetic_algorithm's *cheap* operators cost it
quality on a multi-modal landscape; here, its *missing* operator (crossover) costs it quality on a
combinatorial one. In both cases the cheapest library per evaluation reaches the worst answer.

**Takeaway:** puggles is built for *multi-objective* work, where it dominates outright (§1–§4); on
*single-objective* problems (§5a) and *permutation* problems (§5b) its per-evaluation overhead is
modest, and on both it reaches the best solution per evaluation of the three. A dedicated
single-objective crate can still win wall-clock when the objective is cheap and evaluations are
plentiful; once evaluation cost or solution quality matters more than raw throughput, the choice
tilts back. (Not an algorithm-controlled comparison in either subsection: the *budget, population,
and problem* are identical, but each crate uses its own operator set — no two expose the same one.)

---

## 6. Bugs Fixed During Benchmarking

Two correctness bugs surfaced while building these benchmarks (both fixed; the fixes are in `NSGAII`).

### Bug 1 — Wrong default mutation operator

**Symptom:** IGD = **0.84** vs 0.005 for the other libraries on ZDT1 — 180× worse convergence.

**Root cause:** `MutationManager::new()` defaulted Real variables to `UniformMutation` with `probability = 1.0` — every gene replaced by a uniform-random value each generation, making the search completely non-local.

**Fix:** default to `PolynomialMutation(η=20, probability=1/N)`, the standard NSGA-II operator (Deb et al., 2002):

```rust
// src/genetic_algorithms_v2.rs — NSGAII::new()
let n = problem.solution_length;
let mut mutation_manager = MutationManager::new();
mutation_manager.set_default_real_mutation(Arc::new(PolynomialMutation::new(
    Some(1.0 / n as f64),  // per-variable mutation rate = 1/N
    Some(20.0),            // distribution index
)));
```

**Result:** IGD 0.84 → 0.005; runtime also improved (the algorithm now converges to a compact front).

### Bug 2 — Unbounded archive

**Symptom:** after fixing mutation, runtime jumped to **~1,764 ms** on ZDT1.

**Root cause:** `update_archive()` kept *all* non-dominated front-0 solutions. On a well-converged front every pair is mutually non-dominated, so the archive grew ~100/generation → ~9,900 solutions, and `fast_non_dominated_sort` is O(n²) — ~100 M comparisons/generation.

**Fix:** cap the archive at `population_size`, evicting the most crowded solutions (crowding distance) to preserve front diversity. Runtime returned to ~62 ms with IGD held at 0.005.

---

## 7. Summary and Guidance

### Optimizer ranking (portfolio, N=20, pop=200, NFE=10,000; isolated-process memory)

| rank | library | opt time | peak RSS | time relative |
| --- | --- | --- | --- | --- |
| 1 | puggles (native seq/par) | ~27 ms | **8 MB** | 1.0× |
| 2 | puggles (py) | ~74 ms | 36 MB | 2.7× |
| 3 | pymoo | ~217 ms | 72 MB | 8× |
| 4 | DEAP | ~1,681 ms | 42 MB | 62× |
| 5 | platypus | ~1,700 ms | 38 MB | 63× |

puggles is both the fastest and by far the leanest — native is **~8× faster than pymoo, ~60×
faster than the pure-Python libraries, at ~5–9× less memory** (after the §5 sort optimization, the
pop=200 portfolio dropped from ~47 to ~27 ms); even called from Python with a Python objective it
stays ~3× ahead of pymoo. Python footprints are dominated by the interpreter + numpy baseline. On
three-plus objectives NSGA-III (`puggles.NSGAIII`) beats every NSGA-II here, and pymoo's NSGA-III
finds a slightly better front (§4). (Full-pipeline RSS scales with dataset size, but that is the loaded
DataFrame, not the optimizer — see §3a/§3b.)

**Scope note — this is a multi-objective story.** All of the above compares puggles against other
*multi-objective* optimizers, its design point. For **single-objective** problems (§5), at an equal
20,000-evaluation budget all three reach comparable Rastrigin quality (best f ≈ 2–4); the spread is
wall-time per evaluation. A single-objective fast path (added in `src/dominance.rs`) cut puggles's
per-evaluation cost ~3× (2.75 → 0.90 µs) by skipping the O(N²) Pareto sort when there is one
objective, so it now sits within ~2× of genevo instead of ~6× behind; genetic_algorithm remains
cheapest per evaluation. On **permutation-encoded** problems (§5b, TSP) the same pattern holds
from the other direction: genetic_algorithm's `UniqueGenotype` has no real crossover, so it's
fastest per evaluation but finds tours 15% longer than puggles/genevo, which both use order
crossover (OX1). Pick the tool to the problem: puggles for Pareto/multi-objective (or
single-objective/permutation problems where each evaluation is expensive or solution quality
matters), a dedicated single-objective crate when evaluations are cheap and wall-clock throughput
is everything.

### Execution-mode guidance

| scenario | mode | reason |
| --- | --- | --- |
| eval < ~100 µs (e.g. ZDT1, 20-asset portfolio) | `Sequential` | Rayon/GPU overhead exceeds the work |
| eval > ~100 µs (expensive simulation) | `MultiThreaded` | ~2.2× on 8 cores here (up to ~4.5× for heavier evals); Python's GIL can't compete |
| eval very heavy *and* self-contained | `GPU` (`--features gpu`) | wins once compute amortizes per-generation readback |
| objective scans a large dataset (≳ 10 MB) | `GPU` + `GpuEvaluator::with_partials` (map-reduce) | reads the data once per generation for all solutions; 1.5 s vs pymoo's 13.5 s at 1 GB (§8) |
| Python objective that can be vectorized | `batch_objective_function` + `batch_numpy=True` (NumPy, Numba, PyTorch or JAX inside) | one call per generation; arrays instead of lists (§8) |
| Python per-solution objective that can't be batched | `objective_cfunc` (Numba `@cfunc`) + `"multithreaded"` | runs from Rust without the GIL on all cores, about native-Rust speed (§8) |

### Dataset size vs. work

Scaling the dataset 100× changes **preprocessing** time but leaves **optimization** time flat (±3%) — the optimizer only ever sees a 20×20 covariance. Investing in a faster optimizer (puggles over platypus: ~63×, §3b) pays off equally at every dataset size. That holds only for this covariance formulation. When the objective itself scans the data, evaluation cost grows with dataset size, and the evaluation path matters more than the optimizer (§8).

### Standard NSGA-II operator defaults (applied by `NSGAII::new()`)

| operator | parameter | value |
| --- | --- | --- |
| `PolynomialMutation` | probability / η | `1/N` / 20 |
| `SimulatedBinaryCrossover` | probability / η | 1.0 / 20 |
| Archive | max size | `population_size` |

---

## 8. Dataset Scaling and Faster Evaluation Paths (Nov 2026)

A second large-data benchmark, written up in full in [`benchmarks_datasets.md`](benchmarks_datasets.md). The changes behind it, and why they're faster, are in [`performance_changes.md`](performance_changes.md).

**What's different from §3:**
- **The objective reads the data.** Every evaluation scans every row of the returns matrix: minimize variance and maximize mean return (multi-objective), or maximize Sharpe (single-objective). Evaluation cost therefore grows with dataset size.
- **The data is real.** Daily returns for 20 US large caps, 1986–2026, from Yahoo Finance, block-bootstrapped up to 1 GB (5.6M rows).
- **Same budget for everyone.** Every library gets the same evaluation count. Each run is its own process, and memory is measured as peak footprint.
- **Hardware is the same as above:** Apple M3, 8 CPU cores, 10-core GPU, 16 GB.

**Fastest puggles mode against every other library.** Each "vs" column is how many times slower that library was than the puggles mode on the left. Below 1× means that library was faster.

| size | fastest puggles (multi) | vs pymoo | vs pymoo + Numba | vs platypus | vs DEAP | fastest puggles (single) | vs genevo | vs genetic_algorithm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 KB | sequential, 19 ms | 17.9× | 15.9× | 56.6× | 44.5× | sequential, 9 ms | 0.6× | 0.3× |
| 1 MB | Python + JAX, 48 ms | 7.9× | 7.2× | 30.8× | 25.3× | Python + JAX, 38 ms | 6.1× | 5.5× |
| 10 MB | GPU, 202 ms | 5.1× | 3.4× | 23.4× | 21.5× | GPU, 187 ms | 7.7× | 10.6× |
| 100 MB | CubeCL GPU, 146 ms | 10.5× | 5.7× | 65.5× | 64.5× | GPU, 128 ms | 24.7× | 31.9× |
| 1 GB | GPU, 1.52 s | 8.8× | 5.1× | 62.1× | 62.1× | GPU, 1.59 s | 22.0× | 27.8× |

**Takeaways:**
1. **puggles is the fastest library from 1 MB up**, in both modes. At 1 KB single-objective, genevo and genetic_algorithm are faster: with 5 rows evaluation is nearly free, and their single-objective loops are lighter than NSGA-II.
2. **On large data, the evaluation path decides the result.** The map-reduce GPU kernel went from 6.6 s to 1.5 s at 1 GB by reading the data once per generation instead of once per solution. Native 8-thread puggles (18.6 s) still loses to pymoo's vectorized batch (13.5 s), because per-solution evaluation is limited by memory bandwidth.
3. **Python users get most of this without writing Rust:**
   - batch objectives with NumPy arrays (`batch_numpy=True`): about 1.3× less overhead on small data,
   - Numba, PyTorch-on-MPS or JAX inside the batch objective: 1.8–3.2× faster than pymoo at 1 GB,
   - GIL-free Numba `@cfunc` per-solution objectives: within about 15% of native Rust threads.
4. **Quality is comparable.** No library has the best Pareto front at every size; pymoo and platypus lead at 1 GB (HV 0.702 vs puggles' 0.668, a single run). Single-objective Sharpe agrees within about 1%, except genevo, which is lowest.
5. **Memory.** Native puggles uses 5–36 MB up to 10 MB of data, against 53–141 MB for the Python libraries. At 1 GB the dataset dominates every library (2.7–2.9 GB). The GPU path adds about 1.8 GB for its device copy.
6. **Not yet measured:** the CUDA backend with Rust kernels ([`../puggles-cuda/`](../puggles-cuda/)) is written but not built. It needs Linux and an NVIDIA GPU.

## 8. Rerun after the clippy cleanup, with memory (2026-12-08)

**What was compared.** Baseline = commit `59f3d34`; current = the same tree plus the clippy/hygiene
changes (8 files in `src/`, no algorithm changes). Both built from the same sandbox, run interleaved
(base, current, base, current...), 5 runs of each benchmark, medians reported. Apple M3, 8 cores. The
machine was not fully idle (load average 3–5), so "spread" below is the max–min range over all 10 runs
and a delta inside it is noise. Memory is the **peak memory footprint** from `/usr/bin/time -l`
(not max RSS, which under-reports under swap pressure), except the `bench_large_data` stage columns,
which are the in-process RSS sampler.

**Verdict: no change.** Every timing delta is within run-to-run noise (|Δ| ≤ 3%, except two noisy
parallel rows), instructions retired match to ±0.4%, memory is identical, and a seeded run
(NSGA-II ZDT1, NSGA-II DTLZ2, NSGA-III DTLZ2) gives a byte-identical Pareto front on both builds.

### Native (Rust)

| benchmark | base | current | Δ | spread |
|---|---:|---:|---:|---:|
| ZDT1 NSGA-II, sequential (ms) | 16.7 | 16.9 | +1.2% | 6% |
| ZDT1 NSGA-II, parallel (ms) | 24.7 | 24.9 | +0.8% | 11% |
| Expensive objective, sequential (ms) | 114.8 | 115.9 | +1.0% | 2% |
| Expensive objective, parallel (ms) | 44.9 | 40.5 | −9.8% | 28% (noisy) |
| DTLZ2 NSGA-II, sequential (ms) | 47.6 | 47.8 | +0.4% | 2% |
| DTLZ2 NSGA-II, parallel (ms) | 64.3 | 64.1 | −0.3% | 2% |
| Rastrigin single-objective (ms) | 12.6 | 12.7 | +0.8% | 3% |
| Rastrigin best f | 0.4987 | 0.4987 | 0 | — |
| Portfolio 1 GB, optimisation stage seq / par (ms) | 17.6 / 21.6 | 17.6 / 21.5 | 0% / −0.5% | 3% / 6% |
| ZDT1 IGD (seq) | 0.0045 | 0.0044 | noise | 9% |

### Python (puggles wheel built from each commit)

| benchmark | base | current | Δ |
|---|---:|---:|---:|
| ZDT1, puggles (py) (ms) | 21.0 | 20.7 | −1.7% |
| ZDT1, puggles (py, batch) (ms) | 21.6 | 21.8 | +0.7% |
| DTLZ2, puggles (py) (ms) | 80.0 | 78.6 | −1.8% |
| DTLZ2, puggles-III (py) (ms) | 73.6 | 73.7 | +0.1% |
| DTLZ2, puggles-III (py) HV | 0.7337 | 0.7329 | −0.1% (unseeded runs) |

### Memory

| process | peak footprint, base | current |
|---|---:|---:|
| `bench_mem` (puggles native, portfolio) | 4.1 MB | 4.2 MB |
| `bench_zdt1` / `bench_dtlz` / `bench_singleobj` (whole process) | 3.5 / 2.9 / 3.1 MB | 3.3 / 3.0 / 3.0 MB |
| `bench_large_data`, 1 GB stage (RSS) | 1942 MB | 1942 MB |
| `bench_opt_mem.py puggles` | 21.6 MB | 21.4 MB |
| `bench_python.py` / `bench_dtlz.py` (all libraries in one process) | 53.4 / 57.4 MB | 53.6 / 57.5 MB |

One library per process, portfolio problem (20 assets, pop 200, NFE 10,000), current build:

| library | ms | peak RSS (MB) | peak footprint (MB) |
|---|---:|---:|---:|
| puggles (py) | 48 | 35 | 21 |
| pymoo | 196 | 71 | 52 |
| platypus | 1420 | 37 | 24 |
| DEAP | 1372 | 42 | 28 |

Native puggles: 7–8 MB RSS (`bench_mem`), 3–4 MB footprint for the whole benchmark process.

Note: the tiny native footprints (3–4 MB) are for the whole process including the Rust runtime;
the optimiser's own working set is far smaller. The per-stage RSS in `bench_large_data` includes
polars buffers, so it measures the dataset, not the optimiser.
