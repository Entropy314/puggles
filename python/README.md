# puggles

Fast evolutionary optimization for Python — **NSGA-II** and **NSGA-III** for several objectives,
**CMA-ES** for a single smooth one — with a Rust core. NSGA-II and NSGA-III take about **0.2 ms per
generation** at a population of 100, **13–20× less than pymoo**, with similar solution quality (see
Benchmarks below).

```bash
pip install puggles                  # the optimizers
pip install "puggles[dashboard]"     # ...plus the optional live browser dashboard
```

Prebuilt wheels for Linux, macOS, and Windows; Python 3.9+. No Rust toolchain needed. The core
wheel has no visual code; the dashboard is a separate wheel,
[`puggles-dashboard`](https://pypi.org/project/puggles-dashboard/), that the `[dashboard]` extra
installs at the matching version.

## Quick start

```python
import puggles as pg

# ZDT1: two conflicting objectives over 10 variables in [0, 1].
def zdt1(x):
    g = 1 + 9 * sum(x[1:]) / (len(x) - 1)
    return [x[0], g * (1 - (x[0] / g) ** 0.5)]

problem = pg.Problem(
    solution_length=10,
    number_of_objectives=2,
    solution_data_types=[pg.Real(0.0, 1.0)] * 10,
    objective_function=zdt1,     # must return a LIST, one entry per objective
    direction=[-1, -1],          # -1 = minimize, 1 = maximize
)

ga = pg.NSGAII(problem, population_size=100, seed=42)
ga.run(10_000)                   # budget in objective-function evaluations

front = ga.front()               # the Pareto front as NumPy arrays, one row per solution
print(front.X, front.F)          # variables, objectives (and front.G: constraint values)
```

`ga.get_archive()` returns the same solutions as a list of objects and doesn't need NumPy.

## Coming from pymoo

A pymoo problem runs as it is:

```python
import puggles as pg
from pymoo.problems import get_problem

ga = pg.NSGAII(pg.from_pymoo(get_problem("bnh")), population_size=100, seed=1)
ga.run(10_000)
front = ga.front()               # .X, .F and .G, as in pymoo's result
```

| pymoo | puggles |
| --- | --- |
| `NSGA2(pop_size=100)` | `pg.NSGAII(problem, population_size=100)` |
| `NSGA3(ref_dirs)` | `pg.NSGAIII(problem, divisions=12)` |
| `CMAES()` | `pg.CMAES(problem)` |
| `minimize(problem, algorithm, ("n_eval", 10_000), seed=1)` | `ga.run(10_000)`, with `seed=1` on the optimizer |
| `res.X`, `res.F`, `res.G` | `ga.front().X`, `.F`, `.G` |
| `sampling=X0` | `initial=X0` |
| `algorithm.ask()`, `.tell()` | `ga.ask()`, `ga.tell(F)` |

Your objective still runs in Python, one whole population per call. Problems with inequality
constraints and real, integer or binary variables work. Pass `permutation=True` for problems that
pymoo solves with permutation operators. Equality constraints and mixed variables given by `vars`
raise `ValueError`.

## Benchmarks

Milliseconds per generation spent outside your objective (puggles 0.5.0, Intel Xeon 8481C, median of 11
runs):

| library | ZDT1, NSGA-II, population 100 | population 1,000 | DTLZ2, NSGA-III, population 100 | population 1,000 |
| --- | --- | --- | --- | --- |
| **puggles** | **0.23** | **1.84** | **0.22** | **2.58** |
| pymoors | 0.48 | 26.5 | 0.60 | 50.2 |
| pygmo | 0.70 | 31.1 | no NSGA-III | |
| pymoo | 3.42 | 57.0 | 4.32 | 57.7 |
| DEAP | 15.1 | 1,106 | 4.96 | 147 |
| platypus | 21.0 | 1,043 | 42.0 | over 120 s per run |

This matters when your objective is cheap or your population is large. If one evaluation takes more
than about a millisecond, the objective decides the run time and puggles and pymoo take about as long.

**Solution quality** is close to pymoo's with the same operators and budget. In 62 comparisons over 31
seeds (40 problems with NSGA-II, 22 with NSGA-III), puggles' hypervolume is significantly better in 3,
worse in 4 and not significantly different in 55.
For 3 or more objectives use `NSGAIII`: on DTLZ2 its median hypervolume is 0.559, against 0.524 for
`NSGAII` (pymoo: 0.560 and 0.523). These numbers are for 0.5.0, whose fronts on portfolio problems were
also significantly worse than pymoo's at 3 of 5 data sizes. With the parent choice of 0.6.0 they are at
none (31 seeds).

**Where others do better:**

- pymoors, with its own operators, beats puggles' NSGA-II on 9 of 26 problems, among them ZDT1–3 and
  ZDT6. It is worse on 15.
- On an NVIDIA L4, EvoMO is about twice as fast with 3 objectives and a population of 10,000.

The [full report](https://github.com/Entropy314/puggles/blob/master/sandbox/benchmarks_suite.md)
has every problem, library and setting.

> **Upgrading from 0.1.0–0.3.0:** the default mutation in those releases could only *decrease* a
> value, which biased every search with real or integer variables toward the lower bounds. This is
> fixed since 0.3.1. Rerun anything whose optimum may not sit at the lower bounds.
>
> **Upgrading to 0.5:** `dtlz1`–`dtlz7` are now the published functions and return other values than
> before. The [changelog](https://github.com/Entropy314/puggles/blob/master/CHANGELOG.md) lists the
> other changes.

## Features

- **NSGA-II** and **NSGA-III** (reference-point based; prefer it for 3+ objectives)
- **CMA-ES** for one smooth objective ([see below](#one-smooth-objective))
- **Start from solutions you have** — `initial=X0` on every optimizer, such as the front of an
  earlier run; the rest of the starting population is random
- **Real, Integer, and Binary** decision variables, mixable in one problem
- **Constraints** — return them after the objectives, `g(x) <= 0`, and pass
  `number_of_constraints=`. This works with every kind of objective. Bounds on objective values
  (`objective_constraints` + `constraint_operands`) work too. Feasible solutions always beat
  infeasible ones.
- **Ask and tell** — `ga.ask()` returns the next solutions as an array and `ga.tell(F)` takes your
  results, for objectives that run on a cluster, in a lab or in another program
- **Big tables** — `ScanProblem` optimizes sums over the rows of a table at native speed, on all
  CPU cores or the GPU ([see below](#objectives-that-scan-a-large-dataset))
- **Batch objectives** — `batch_objective_function=f` evaluates a whole population per call,
  amortizing the GIL. ~1.8× on an expensive objective; a wash on a cheap one. Works with both
  `NSGAII` and `NSGAIII`.
- **Faster objectives that scan data** — two ways to skip per-call Python overhead:
  - `batch_numpy=True` passes the whole population to `batch_objective_function` as one
    `(P, n)` float64 array, so a vectorized numpy objective runs once per generation.
  - `objective_cfunc=puggles.jit(f)` compiles `f` with Numba (`pip install numba`) and calls it
    from every Rust thread with the GIL released. Pass read-only data with `cfunc_data=array`.
- **Permutation encoding** — `permutation=True` for ordering problems (TSP, scheduling); uses
  order crossover and swap mutation so solutions stay valid permutations.
- **Checkpoint & resume** — `ga.save_state()` returns JSON, `ga.load_state(s)` restores it, so
  long runs survive a restart.
- **Front-quality metrics** — `hypervolume` (any number of objectives), `igd`, `igd_plus`,
  `spacing`, and `run_until_hv_converged(...)` to stop when the front stops improving instead of at
  a fixed budget.
- **Island model** — `run_island_model(...)` runs independent populations in parallel and merges
  their fronts (native Rust objectives only; the GIL would serialize Python callables).
- **Reproducible runs** — `seed=42` fixes the initial population, crossover, mutation, and
  selection, so a run repeats exactly. Omit it for fresh randomness each time.
- **GPU evaluation** via `GpuProblem` and a WGSL compute shader (experimental). Included in the
  wheels; it needs a GPU with a Vulkan, Metal or DirectX 12 driver, and raises `RuntimeError`
  without one. `data=` binds an array to the shader;
  `partial_blocks=`, `partials_per_solution=` and `finish=` switch on map-reduce mode, which
  reads a large dataset once per generation instead of once per solution (see below)
- **Clear errors** — invalid bounds or configuration raise `ValueError`, and an exception in your
  objective reaches you unchanged.
- **Standard test problems** — `create_benchmark_problem("dtlz2", ...)` runs DTLZ1–7 and ZDT1–4 and
  6 in Rust, with the published definitions
- **Live dashboard** (optional add-on) — `callback=pg.Dashboard(ga)` shows the evolving front,
  variables, and convergence in the browser

### Permutation example

```python
import puggles as pg

POS = [0.0, 9.0, 3.0, 7.0, 1.0, 5.0, 8.0, 2.0]
tour = lambda x: [sum(abs(POS[int(a)] - POS[int(b)]) for a, b in zip(x, x[1:]))]

problem = pg.Problem(8, 1, [pg.Integer(0, 7)] * 8, tour, permutation=True)
ga = pg.NSGAII(problem, population_size=40, seed=5)
ga.run(6000)

best = min(ga.get_archive(), key=lambda s: s.objectives[0])
print(best.objectives[0], [int(v) for v in best.variables])
```

### Constraints and ask/tell example

```python
import numpy as np, puggles as pg

# Minimize x² + y² and (x - 2)² + y² subject to x + y >= 1. No objective: we evaluate ourselves.
lab = pg.Problem(2, 2, [pg.Real(-3.0, 3.0)] * 2, number_of_constraints=1)
ga = pg.NSGAII(lab, population_size=100, seed=1)
while ga.nfe < 10_000:
    x, y = ga.ask().T                                    # (P, 2) array of solutions
    ga.tell(np.column_stack([x**2 + y**2, (x - 2)**2 + y**2, 1 - x - y]))   # objectives, constraint

front = ga.get_archive()                                 # each has .objectives, .returned_constraints
```

## Reproducibility

A genetic algorithm is randomised: without a seed, two runs of identical code give different
answers (on ZDT1, roughly 10% apart in IGD). Pass a seed to make a run exactly repeatable —
essential for publishing a result, writing a regression test, or comparing two parameter
settings without measuring noise.

```python
a = pg.NSGAII(problem, seed=42); a.run(10_000)
b = pg.NSGAII(problem, seed=42); b.run(10_000)
# a and b produce identical fronts, down to the last bit
```

Seeding applies to `NSGAIII` and `CMAES` too. Use it with `execution_mode="sequential"`: multithreaded runs
interleave evaluations non-deterministically, so they are not reproducible even when seeded.

## Many objectives

```python
ga = pg.NSGAIII(problem, divisions=12, seed=42)   # population derived from the reference points
ga.run(20_000)
```

## One smooth objective

```python
import puggles as pg

rosenbrock = lambda X: (100 * (X[:, 1:] - X[:, :-1]**2)**2 + (1 - X[:, :-1])**2).sum(axis=1, keepdims=True)
problem = pg.Problem(10, 1, [pg.Real(-5.0, 5.0)] * 10, batch_objective_function=rosenbrock, batch_numpy=True)
es = pg.CMAES(problem, seed=1)
es.run(20_000)
print(es.front().X[0], es.front().F[0])      # the best solution
```

CMA-ES learns how the variables interact, so on smooth problems it is far more precise than a
genetic algorithm: with 10 variables and 10,000 evaluations it reaches an error of 1e-18 here, and
`NSGAII` 5 (medians of 15 seeds). With many local optima, or with integer, binary or permutation
variables, use `NSGAII`, which also takes a single objective.

## Dashboard (optional add-on)

`pip install "puggles[dashboard]"` adds a live browser view of a run. It shows the Pareto front
in 2-D, 3-D, parallel coordinates or a scatter matrix, plus the decision variables, convergence
and a sortable table of solutions. To use it, pass the dashboard as the callback:

```python
dash = pg.Dashboard(ga, objective_names=["cost", "risk"])   # opens a tab
ga.run(20_000, callback=dash)                              # live; the page's Stop button ends the run
dash.save("run.pgrun.json.gz")                              # replay: python -m puggles.dashboard run.pgrun.json.gz
dash.wait()                                                 # in a script: keep the page up until Ctrl+C
```

The add-on can also pause and steer a run, compare runs and seeds, show a known true front,
export standalone HTML, and work remotely or in Jupyter. Its
[README](https://github.com/Entropy314/puggles/tree/master/python-dashboard#readme) covers all of
this. It records natively, straight from the optimizer's Rust solutions, so with a built-in
objective the run keeps its full multithreaded speed while you watch it.

Without the add-on, `import puggles` never loads it. `pg.Dashboard`, `pg.show`, `pg.load` and
`pg.reference_front` then raise an `ImportError` that gives the install command. Any other
callable still works as `callback=`.

## Objectives that scan a large dataset

A Python objective that loops over millions of rows pays for it once per solution. These paths
don't; the first one that fits your objective is the fastest:

```python
import numpy as np, puggles as pg

returns = np.random.default_rng(0).normal(size=(1_000_000, 8))   # rows x assets

# 1. Sums of r = weights . row: "r", "r^2", "|r|", "min(r,0)^2". The table is read once per
#    generation in native code, on all cores or the GPU; `finish` runs once per generation.
def finish(s, n):                                # s: one row per sum, one column per solution
    mean = s[0] / n
    return [-mean, s[1] / n - mean**2]           # one array per objective

scan = pg.ScanProblem(returns, ["r", "r^2"], finish, number_of_objectives=2)

# 2. Vectorized per generation: one (P, n) array in, one (P, objectives) array out.
def batch(pop):                                  # pop: (P, 8) float64
    w = pop / pop.sum(axis=1, keepdims=True)
    r = returns @ w.T                            # (rows, P)
    return np.column_stack([-r.mean(axis=0), r.std(axis=0)])

problem = pg.Problem(8, 2, [pg.Real(0.0, 1.0)] * 8, batch_objective_function=batch,
                     batch_numpy=True, direction=[-1, -1])

# 3. Compiled, GIL-free, multithreaded: Numba machine code called from every Rust thread.
def sphere(x):                                   # Numba-compilable code only, no Python objects
    s = 0.0
    for v in x:
        s += v * v
    return (s, 1.0 - s)

fast = pg.Problem(4, 2, [pg.Real(0.0, 1.0)] * 4, objective_cfunc=pg.jit(sphere), direction=[-1, -1])
```

A 1 GB portfolio problem with 2,000 evaluations takes `ScanProblem` 5.0 s on 8 threads of an Intel
Xeon; pymoo with a hand-written Numba kernel takes 8.3 s. On an NVIDIA L4 `ScanProblem` takes 1.5 s.
At 1 MB a Numba or PyTorch batch objective is faster (0.07 s against 0.10 s). By default
(`device="auto"`) it starts on the CPU and moves to the GPU when the run is long enough to gain from
it. The GPU computes in float32 and the moment of the move depends on timing, so choose `"cpu"` or
`"gpu"` for repeatable runs.

## Tuning operators

```python
ga = pg.NSGAII(
    problem,
    population_size=100,
    crossover_config=pg.CrossoverConfig(real_crossover="sbx", sbx_distribution_index=20.0),
    mutation_config=pg.MutationConfig(real_mutation="polynomial"),  # probability=None -> 1/n
)
```

Leave `probability` at `None` unless you have a reason: it defaults to the conventional `1/n`
per-gene rate. A rate of `1.0` replaces the whole genome every generation, which is random
search, not evolution.

## Status

The NSGA-II and NSGA-III cores across all three encodings are well tested and benchmarked. CMA-ES is
new in 0.6; it needs about as many evaluations as the `cma` package on the functions we compared. The GPU evaluator is
experimental and untested in CI.

## Links

- Source, Rust API, and full guide: https://github.com/Entropy314/puggles
- Issues: https://github.com/Entropy314/puggles/issues

## License

MIT OR Apache-2.0
