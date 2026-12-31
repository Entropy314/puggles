#!/usr/bin/env python3
"""Benchmarks for public claims: solution quality, optimizer overhead, and large populations on a GPU.

  python bench_suite.py run quality  --seeds 31 --jobs 8 --out results_suite_x.json
  python bench_suite.py run overhead --seeds 31 --out results_suite_x.json      one run at a time
  python bench_suite.py run gpu      --seeds 31 --out results_suite_x.json      needs a GPU for EvoMO
  python bench_suite.py report results/results_{suite,large,ems}_{cpu,gpu}.json > benchmarks_suite.md
                                                                                tables from JSON alone

`run` skips what the --out file already has, so an interrupted run continues where it stopped.
Optional: --libs a,b  --cases zdt1,dtlz2  --timeout seconds. Large data has its own drivers
(bench_datasets.py and bench_ems.py).

Rules, the same for every library:
- Same algorithm, population, evaluations and operators: SBX (every pair, each variable with
  probability 0.5, eta 15 for NSGA-II and 30 for NSGA-III) and polynomial mutation (1/n, eta 20).
  Exceptions are listed in NOTES and printed in the report.
- Problems come from the installed pymoo and are scaled to the unit cube, so definitions are shared.
- The final population is scored, never an archive, with pymoo's hypervolume and IGD+, after
  scaling objectives by the true front. 0 hypervolume = no feasible solution near the front.
- Every run is its own process. Library order is shuffled, so drift hits all of them alike.
"""
import argparse
import collections
import concurrent.futures
import functools
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ETA = {"nsga2": 15.0, "nsga3": 30.0}
RUST = os.path.join(os.environ.get("CARGO_TARGET_DIR", os.path.join(HERE, "target")), "release/examples/bench_overhead")

NAMES = {
    "puggles": "puggles", "pymoo": "pymoo", "pymoors": "pymoors (as shipped)",
    "pymoors-std": "pymoors (standard operators)", "platypus": "platypus", "deap": "DEAP", "pygmo": "pygmo",
    "puggles-builtin": "puggles (Python, built-in objective)", "puggles-rust": "puggles (Rust)", "moors-rust": "moors (Rust)",
    "puggles-gpu": "puggles (objective on the GPU)", "puggles-cpu": "puggles (CPU, 1 thread)", "evomo": "EvoMO (GPU)",
}
# These describe puggles 0.5.0, which results/ was measured with. 0.6.0 picks parents and replaces duplicates
# as pymoo does, so a rerun needs "puggles", "pymoo" and "portfolio" rewritten.
NOTES = {
    "pymoors": "pymoors and moors have no polynomial mutation, and their SBX crosses every variable. *As shipped* "
               "uses that SBX with Gaussian mutation (1/n, sigma 0.1). *Standard operators* passes SBX and polynomial "
               "mutation in from Python, which is slower, so it appears only in the quality tables. Both evaluate the surviving parents again in every "
               "generation, so for the same number of new solutions they call the objective about twice as often. "
               "Infeasible solutions are dropped (their default), which stops with an error if the first population has "
               "no feasible one. Keeping them is no alternative, because survival then ignores constraints. So pymoors is "
               "absent from problems where random points are rarely or never feasible. In the ZDT1 overhead runs its own "
               "operators also reach a much better front than puggles for the same number of generations (0.684 against "
               "0.437 at population 10,000).",
    "puggles": "puggles' NSGA-III picks parents by rank and crowding, as NSGA-II does. The paper and pymoo "
               "pick them at random. In a separate test (31 seeds, 21 problems) this was significantly better "
               "on DTLZ1, C1-DTLZ1, WFG1 and WFG5 and worse on none.",
    "pymoo": "pymoo's NSGA-II differs from puggles in two places. Its tournament compares dominance before crowding, "
             "where puggles compares front rank, as in the paper. It also replaces duplicate children, which helps on "
             "problems with two or three variables (BNH, TNK, Truss2D). With both set the same, the two libraries "
             "were level on those three, and with only the tournament the same they were level on 36 of 40 (31 seeds).",
    "portfolio": "Portfolios: pymoo's median hypervolume is higher than puggles' at all five sizes on both machines. "
                 "With 11 runs no size is significant after Holm's correction, but in a separate test with 31 seeds "
                 "puggles was significantly worse at 1 KB, 10 MB and 1 GB. The cause is the tournament described above.",
    "ambulance": "Ambulance stations at 10 MB: nearly all the time is the NumPy objective, not the library. platypus and "
                 "DEAP score one plan at a time, which on this machine is faster than the batch version that puggles and "
                 "pymoo use. An evaluation also takes longer the more stations a plan opens, and puggles tried plans "
                 "with about 6% more of them than pymoo. That explains about half of its 11% longer time.",
    "deap": "DEAP's NSGA-II and NSGA-III have no constraint handling, so DEAP is absent from constrained problems.",
    "pygmo": "pygmo's NSGA-II does not accept constraints, it has no NSGA-III, and PyPI has it for Linux only. "
             "Its crossover probability must be below 1, so it is 0.999.",
    "puggles-builtin": "puggles with a built-in objective can't time that objective separately, so those rows include it.",
    "evomo": "EvoMO runs its objective inside its compiled generation, so the times for large populations include the "
             "objective for every library. They leave out EvoMO's first two generations, in which PyTorch compiles "
             "them: about 6 s per run on the L4.",
}

# ══ cases ══════════════════════════════════════════════════════════════════════


def quality_cases():
    """name -> (algorithm, pymoo problem, its arguments)."""
    three = lambda n: dict(n_var=n, n_obj=3)
    cases = {f"zdt{i}": ("nsga2", f"zdt{i}", {}) for i in (1, 2, 3, 4, 6)}
    for alg in ("nsga2", "nsga3"):
        cases |= {f"dtlz{i}-{alg}": (alg, f"dtlz{i}", three({1: 7, 7: 22}.get(i, 12))) for i in range(1, 8)}
    cases |= {f"wfg{i}-2": ("nsga2", f"wfg{i}", dict(n_var=24, n_obj=2, k=4)) for i in range(1, 10)}
    cases |= {f"wfg{i}-3": ("nsga3", f"wfg{i}", dict(n_var=24, n_obj=3, k=4)) for i in range(1, 10)}
    cases |= {f"mw{i}": ("nsga2", f"mw{i}", {}) for i in range(1, 15)}
    cases |= {name: ("nsga3", name, three(n)) for name, n in
              [("c1dtlz1", 7), ("c1dtlz3", 12), ("c2dtlz2", 12), ("c3dtlz1", 7), ("c3dtlz4", 7)]}
    cases |= {name: ("nsga2", name, {}) for name in ("bnh", "tnk", "osy", "welded_beam", "truss2d")}
    cases["carside"] = ("nsga3", "carside", {})
    return cases


QUALITY_LIBS = ["puggles", "pymoo", "pymoors", "pymoors-std", "platypus", "deap", "pygmo"]
OVERHEAD_LIBS = ["puggles", "puggles-builtin", "puggles-rust", "moors-rust", "pymoo", "pymoors", "platypus", "deap", "pygmo"]
GPU_LIBS = ["puggles-gpu", "puggles-cpu", "evomo"]
# population -> generations
OVERHEAD_SIZES = {100: 100, 1_000: 50, 10_000: 20}
GPU_SIZES = {1_000: 100, 10_000: 50}  # at 50,000 EvoMO runs out of the L4's 22 GB


def jobs_for(suite, seeds):
    jobs = []
    if suite == "quality":
        for case, (alg, name, kw) in quality_cases().items():
            pop, evals = (100, 25_000) if alg == "nsga2" and kw.get("n_obj", 2) == 2 else (92, 36_800)
            if name in ("dtlz3", "c1dtlz3"):
                evals = 92_000  # 1,000 generations, as in the NSGA-III paper; with 400 nobody gets near
            for lib in QUALITY_LIBS:
                jobs.append(dict(case=case, alg=alg, lib=lib, pop=pop, gens=evals // pop, problem=name, kw=kw))
    else:
        sizes, libs = (OVERHEAD_SIZES, OVERHEAD_LIBS) if suite == "overhead" else (GPU_SIZES, GPU_LIBS)
        for problem, alg in [("zdt1", "nsga2"), ("dtlz2", "nsga2"), ("dtlz2", "nsga3")]:
            for pop, gens in sizes.items():
                for lib in libs:
                    jobs.append(dict(case=f"{problem}-{alg}-{pop}", alg=alg, lib=lib, pop=pop, gens=gens, problem=problem, kw={}))
    jobs = [dict(j, suite=suite, seed=s) for s in range(1, seeds + 1) for j in jobs if supported(j)
            and (j["lib"] != "pygmo" or sys.platform == "linux")]
    random.Random(0).shuffle(jobs)
    return sorted(jobs, key=lambda j: j["seed"])  # finish one seed of everything before the next


# Constrained problems where 100 random points always include a feasible one. The others stop pymoors with an error.
FEASIBLE_START = ("bnh", "tnk", "osy", "welded_beam", "truss2d", "carside", "c1dtlz3", "c3dtlz1")


def supported(job):
    if job["lib"].startswith("pymoors"):
        return not constrained(job) or job["case"] in FEASIBLE_START
    if job["lib"] == "pygmo":
        return job["alg"] == "nsga2" and not constrained(job)
    return job["lib"] != "deap" or not constrained(job)


def constrained(job):
    return job["case"].startswith(("mw", "c1", "c2", "c3", "bnh", "tnk", "osy", "welded", "truss", "carside"))


# ══ problems ═══════════════════════════════════════════════════════════════════

class Problem:
    """A problem on the unit cube that counts its evaluations and the time they take."""

    def __init__(self, job):
        self.evals, self.seconds = 0, 0.0
        if job["suite"] == "quality":
            from pymoo.problems import get_problem
            p = get_problem(job["problem"], **job["kw"])
            assert p.n_eq_constr == 0
            self.n, self.m, self.k = p.n_var, p.n_obj, p.n_ieq_constr
            lo, span = np.asarray(p.xl, float), np.asarray(p.xu, float) - np.asarray(p.xl, float)

            def outputs(U):
                F, G = p.evaluate(lo + np.clip(U, 0.0, 1.0) * span, return_values_of=["F", "G"])
                return np.column_stack([F, G]) if self.k else F
            self.outputs, self.one = outputs, None
        elif job["problem"] == "zdt1":
            self.n, self.m, self.k, self.outputs, self.one = 30, 2, 0, zdt1, zdt1_one
        else:
            self.n, self.m, self.k, self.outputs, self.one = 12, 3, 0, dtlz2, dtlz2_one

    def batch(self, U):
        """(P, n) -> (P, objectives + constraints)."""
        t = time.perf_counter()
        out = self.outputs(np.asarray(U, float))
        self.seconds += time.perf_counter() - t
        self.evals += len(U)
        return out

    def single(self, u):
        if self.one is None:
            return self.batch(np.asarray(u, float)[None, :])[0].tolist()
        t = time.perf_counter()
        out = self.one(u)
        self.seconds += time.perf_counter() - t
        self.evals += 1
        return out


def zdt1(X):
    g = 1 + 9 * X[:, 1:].mean(axis=1)
    return np.column_stack([X[:, 0], g * (1 - np.sqrt(X[:, 0] / g))])


def zdt1_one(x):
    g = 1 + 9 * sum(x[1:]) / (len(x) - 1)
    return [x[0], g * (1 - math.sqrt(x[0] / g))]


def dtlz2(X):
    r = 1 + ((X[:, 2:] - 0.5) ** 2).sum(axis=1)
    a, b = X[:, 0] * (np.pi / 2), X[:, 1] * (np.pi / 2)
    return np.column_stack([r * np.cos(a) * np.cos(b), r * np.cos(a) * np.sin(b), r * np.sin(a)])


def dtlz2_one(x):
    r = 1 + sum((v - 0.5) ** 2 for v in x[2:])
    a, b = x[0] * (math.pi / 2), x[1] * (math.pi / 2)
    return [r * math.cos(a) * math.cos(b), r * math.cos(a) * math.sin(b), r * math.sin(a)]


def divisions(pop, m):
    """The densest Das-Dennis grid with at most `pop` points."""
    d = 1
    while math.comb(d + m, m - 1) <= pop:
        d += 1
    return d


# ══ libraries: each returns a function that gives the final population, so that converting it
# to an array isn't timed ═════════════════════════════════════════════════════════════════

def run_puggles(p, job, problem=None, mode="sequential"):
    import puggles as pg
    problem = problem or pg.Problem(p.n, p.m, [pg.Real(0.0, 1.0)] * p.n, batch_objective_function=p.batch,
                                    batch_numpy=True, number_of_constraints=p.k)
    operators = dict(
        crossover_config=pg.CrossoverConfig(sbx_probability=0.5, sbx_distribution_index=ETA[job["alg"]]),
        mutation_config=pg.MutationConfig(polynomial_distribution_index=20.0), seed=job["seed"], execution_mode=mode)
    if job["alg"] == "nsga2":
        ga = pg.NSGAII(problem, population_size=job["pop"], **operators)
    else:
        ga = pg.NSGAIII(problem, population_size=job["pop"], divisions=divisions(job["pop"], p.m), **operators)
    t = time.perf_counter()
    ga.run(job["pop"] * job["gens"])
    return time.perf_counter() - t, lambda: [s.variables for s in ga.get_population()]


def run_puggles_builtin(p, job):
    import puggles as pg
    builtin = pg.create_benchmark_problem(job["problem"], p.n, p.m, [(0.0, 1.0)] * p.n)
    p.evals = job["pop"] * job["gens"]
    return run_puggles(p, job, builtin)


DTLZ2_WGSL = """
struct Params { n: u32, m: u32, pop: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> f: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.pop) { return; }
    let o = id.x * p.n;
    var r = 1.0;
    for (var i = 2u; i < p.n; i++) { r += (x[o + i] - 0.5) * (x[o + i] - 0.5); }
    let a = x[o] * 1.5707963267948966;
    let b = x[o + 1u] * 1.5707963267948966;
    let w = id.x * p.m;
    f[w] = r * cos(a) * cos(b); f[w + 1u] = r * cos(a) * sin(b); f[w + 2u] = r * sin(a);
}"""
ZDT1_WGSL = DTLZ2_WGSL[:DTLZ2_WGSL.index("    var r")] + """    var s = 0.0;
    for (var i = 1u; i < p.n; i++) { s += x[o + i]; }
    let g = 1.0 + 9.0 * s / f32(p.n - 1u);
    f[id.x * 2u] = x[o]; f[id.x * 2u + 1u] = g * (1.0 - sqrt(x[o] / g));
}"""


def run_puggles_gpu(p, job):
    import puggles as pg
    shader = ZDT1_WGSL if job["problem"] == "zdt1" else DTLZ2_WGSL
    problem = pg.GpuProblem(p.n, p.m, [pg.Real(0.0, 1.0)] * p.n, shader)
    p.evals = job["pop"] * job["gens"]
    return run_puggles(p, job, problem, "gpu")


def run_pymoo(p, job):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.core.problem import Problem as Base
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize
    from pymoo.util.ref_dirs import get_reference_directions

    class Shared(Base):
        def __init__(self):
            super().__init__(n_var=p.n, n_obj=p.m, n_ieq_constr=p.k, xl=0.0, xu=1.0)

        def _evaluate(self, X, out, *a, **k):
            both = p.batch(X)
            out["F"] = both[:, :p.m]
            if p.k:
                out["G"] = both[:, p.m:]

    operators = dict(pop_size=job["pop"], crossover=SBX(prob=1.0, prob_var=0.5, eta=ETA[job["alg"]]),
                     mutation=PM(prob=1.0, prob_var=1.0 / p.n, eta=20))
    if job["alg"] == "nsga2":
        algorithm = NSGA2(**operators)
    else:
        algorithm = NSGA3(get_reference_directions("das-dennis", p.m, n_partitions=divisions(job["pop"], p.m)), **operators)
    t = time.perf_counter()
    result = minimize(Shared(), algorithm, ("n_eval", job["pop"] * job["gens"]), seed=job["seed"], verbose=False)
    return time.perf_counter() - t, lambda: result.pop.get("X")


class StandardSbx:
    """SBX for the unit cube as pymoo, DEAP and platypus define it."""

    def __init__(self, eta):
        self.eta = eta

    def operate(self, a, b, seed=None):
        rng = np.random.default_rng(seed)
        low, high = np.minimum(a, b), np.maximum(a, b)
        delta = np.maximum(high - low, 1e-14)
        u, power = rng.random(a.shape), 1.0 / (self.eta + 1.0)

        def spread(distance):
            alpha = 2.0 - (1.0 + 2.0 * distance / delta) ** -(self.eta + 1.0)
            return np.where(u <= 1.0 / alpha, (u * alpha) ** power, (1.0 / (2.0 - u * alpha)) ** power)
        c1 = np.clip(0.5 * (low + high - spread(low) * delta), 0.0, 1.0)
        c2 = np.clip(0.5 * (low + high + spread(1.0 - high) * delta), 0.0, 1.0)
        swap = rng.random(a.shape) < 0.5
        cross = (rng.random(a.shape) < 0.5) & (high - low > 1e-14)
        return np.vstack([np.where(cross, np.where(swap, c2, c1), a), np.where(cross, np.where(swap, c1, c2), b)])


class StandardPm:
    """Polynomial mutation for the unit cube, each variable with probability 1/n."""

    def __init__(self, rate, eta=20.0):
        self.rate, self.eta = rate, eta

    def operate(self, x, seed=None):
        rng = np.random.default_rng(seed)
        u, power = rng.random(x.shape), 1.0 / (self.eta + 1.0)
        x = np.clip(x, 0.0, 1.0)
        down = (2 * u + (1 - 2 * u) * (1 - x) ** (self.eta + 1)) ** power - 1
        up = 1 - (2 * (1 - u) + 2 * (u - 0.5) * x ** (self.eta + 1)) ** power
        return np.where(rng.random(x.shape) < self.rate, np.clip(x + np.where(u < 0.5, down, up), 0.0, 1.0), x)


def run_pymoors(p, job, standard=False):
    import pymoors
    from pymoors.constraints import Constraints
    cache = {}  # fitness_fn and constraints_fn get the same genes: evaluate them once

    def both(X):
        key = X.tobytes()
        if key not in cache:
            cache.clear()
            cache[key] = p.batch(X)
            p.evals -= max(0, len(X) - job["pop"])  # it evaluates the parents again with every generation
        return cache[key]
    bounds = dict(lower_bound=0.0, upper_bound=1.0)
    crossover = StandardSbx(ETA[job["alg"]]) if standard else pymoors.SimulatedBinaryCrossover(distribution_index=ETA[job["alg"]])
    mutation = StandardPm(1.0 / p.n) if standard else pymoors.GaussianMutation(gene_mutation_rate=1.0 / p.n, sigma=0.1)
    settings = dict(
        sampler=pymoors.RandomSamplingFloat(min=0.0, max=1.0), crossover=crossover, mutation=mutation,
        fitness_fn=lambda X: both(X)[:, :p.m], num_vars=p.n, population_size=job["pop"],
        num_offsprings=job["pop"],
        num_iterations=job["gens"] - 1, mutation_rate=1.0, crossover_rate=1.0,
        verbose=False, seed=job["seed"],
        constraints_fn=Constraints(ineq=[lambda X: both(X)[:, p.m:]], **bounds) if p.k else Constraints(**bounds))
    algorithm = pymoors.Nsga2
    if job["alg"] == "nsga3":
        points = pymoors.DanAndDenisReferencePoints(math.comb(divisions(job["pop"], p.m) + p.m - 1, p.m - 1), p.m)
        algorithm = functools.partial(pymoors.Nsga3, reference_points=points)
    t = time.perf_counter()
    ga = algorithm(keep_infeasible=False, **settings)  # the default; its survival step ignores constraints otherwise
    ga.run()
    return time.perf_counter() - t, lambda: ga.population.genes


def run_platypus(p, job):
    from platypus import NSGAII, NSGAIII, PM, SBX, GAOperator, Problem as Base, Real
    random.seed(job["seed"])
    problem = Base(p.n, p.m, p.k)
    problem.types[:] = Real(0.0, 1.0)
    if p.k:
        problem.constraints[:] = "<=0"

        def function(x):
            out = p.single(x)
            return out[:p.m], out[p.m:]
        problem.function = function
    else:
        problem.function = p.single
    variator = GAOperator(SBX(1.0, ETA[job["alg"]]), PM(1.0 / p.n, 20.0))
    if job["alg"] == "nsga2":
        algorithm = NSGAII(problem, population_size=job["pop"], variator=variator)
    else:
        algorithm = NSGAIII(problem, divisions_outer=divisions(job["pop"], p.m), variator=variator)
    t = time.perf_counter()
    algorithm.run(job["pop"] * job["gens"])
    return time.perf_counter() - t, lambda: [s.variables[:] for s in algorithm.result]


def run_deap(p, job):
    """DEAP's own NSGA-II and NSGA-III examples, with this suite's operators."""
    from deap import algorithms, base, creator, tools
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    creator.create("Fit", base.Fitness, weights=(-1.0,) * p.m)
    creator.create("Ind", list, fitness=creator.Fit)
    box = base.Toolbox()
    box.register("evaluate", p.single)
    box.register("mate", tools.cxSimulatedBinaryBounded, eta=ETA[job["alg"]], low=0.0, up=1.0)
    box.register("mutate", tools.mutPolynomialBounded, eta=20.0, low=0.0, up=1.0, indpb=1.0 / p.n)
    nsga2 = job["alg"] == "nsga2"
    if nsga2:
        box.register("select", tools.selNSGA2)
    else:
        box.register("select", tools.selNSGA3, ref_points=tools.uniform_reference_points(p.m, divisions(job["pop"], p.m)))

    def evaluate(individuals):
        for i in individuals:
            if not i.fitness.valid:
                i.fitness.values = box.evaluate(i)
    t = time.perf_counter()
    pop = [creator.Ind(random.random() for _ in range(p.n)) for _ in range(job["pop"])]
    evaluate(pop)
    if nsga2:
        pop = box.select(pop, len(pop))  # assigns the crowding distances
    for _ in range(job["gens"] - 1):
        if nsga2:
            offspring = [box.clone(i) for i in tools.selTournamentDCD(pop, len(pop))]
            offspring = algorithms.varAnd(offspring, box, 1.0, 1.0)
        else:
            offspring = algorithms.varAnd(pop, box, 1.0, 1.0)
        evaluate(offspring)
        pop = box.select(pop + offspring, job["pop"])
    return time.perf_counter() - t, lambda: [list(i) for i in pop]


def run_pygmo(p, job):
    import pygmo

    class Shared:
        def fitness(self, x):
            return p.single(x)

        def batch_fitness(self, xs):
            return p.batch(xs.reshape(-1, p.n)).ravel()

        def get_bounds(self):
            return [0.0] * p.n, [1.0] * p.n

        def get_nobj(self):
            return p.m
    udp = pygmo.problem(Shared())
    # pygmo copies the problem; share the counters by keeping them on `p`, which the class closes over.
    settings = pygmo.nsga2(gen=job["gens"] - 1, cr=0.999, eta_c=ETA["nsga2"], m=1.0 / p.n, eta_m=20.0, seed=job["seed"])
    settings.set_bfe(pygmo.bfe(pygmo.member_bfe()))
    t = time.perf_counter()
    pop = pygmo.population(udp, size=job["pop"], b=pygmo.bfe(pygmo.member_bfe()), seed=job["seed"])
    pop = pygmo.algorithm(settings).evolve(pop)
    return time.perf_counter() - t, lambda: pop.get_x()


def run_evomo(p, job):
    import torch
    from evomo.algorithms import NSGA2, NSGA3
    from evox.core import Problem as Base
    from evox.operators.crossover import simulated_binary
    from evox.operators.mutation import polynomial_mutation
    from evox.workflows import StdWorkflow
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    job["device"] = torch.cuda.get_device_name() if device.type == "cuda" else str(device)
    torch.manual_seed(job["seed"])
    torch.set_default_device(device)

    class Shared(Base):
        def evaluate(self, x):
            if job["problem"] == "zdt1":
                g = 1 + 9 * x[:, 1:].mean(dim=1)
                return torch.stack([x[:, 0], g * (1 - torch.sqrt(x[:, 0] / g))], dim=1)
            r = 1 + ((x[:, 2:] - 0.5) ** 2).sum(dim=1)
            a, b = x[:, 0] * (math.pi / 2), x[:, 1] * (math.pi / 2)
            return torch.stack([r * torch.cos(a) * torch.cos(b), r * torch.cos(a) * torch.sin(b), r * torch.sin(a)], dim=1)
    lo, hi = torch.zeros(p.n, device=device), torch.ones(p.n, device=device)
    algorithm = {"nsga2": NSGA2, "nsga3": NSGA3}[job["alg"]](
        job["pop"], p.m, lo, hi, device=device,
        crossover_op=functools.partial(simulated_binary, pro_c=1.0, dis_c=ETA[job["alg"]]),
        mutation_op=functools.partial(polynomial_mutation, pro_m=1.0, dis_m=20.0))
    workflow = StdWorkflow(algorithm, Shared())
    wait = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device.type, lambda: None)
    t = time.perf_counter()
    workflow.init_step()
    # Compile outside the generation time, but report it: a user pays it once per process.
    step = torch.compile(workflow.step) if device.type == "cuda" else workflow.step
    step()
    wait()
    job["warmup_s"] = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(job["gens"] - 2):
        step()
    wait()
    seconds = (time.perf_counter() - t) * job["gens"] / (job["gens"] - 2)
    p.evals = job["pop"] * job["gens"]
    return seconds, lambda: workflow.algorithm.pop.cpu().numpy().astype(float)


def run_rust(p, job):
    out = subprocess.run([RUST, job["lib"].removesuffix("-rust"), job["alg"], job["problem"], str(job["pop"]),
                          str(job["gens"]), str(job["seed"]), str(divisions(job["pop"], p.m))],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    seconds, p.seconds, p.evals = (float(v) for v in out[0].split("\t")[1:])
    return seconds, lambda: [[float(v) for v in line.split("\t")] for line in out[1:]]


RUNNERS = {
    "puggles": run_puggles, "puggles-builtin": run_puggles_builtin, "puggles-cpu": run_puggles_builtin,
    "puggles-gpu": run_puggles_gpu, "pymoo": run_pymoo, "pymoors": run_pymoors,
    "pymoors-std": functools.partial(run_pymoors, standard=True), "platypus": run_platypus, "deap": run_deap,
    "pygmo": run_pygmo, "evomo": run_evomo, "puggles-rust": run_rust, "moors-rust": run_rust,
}


# ══ one run ════════════════════════════════════════════════════════════════════

def true_front(job):
    from pymoo.problems import get_problem
    if job["suite"] == "quality":
        return np.asarray(get_problem(job["problem"], **job["kw"]).pareto_front())
    return np.asarray(get_problem(job["problem"], **({"n_obj": 3} if job["problem"] == "dtlz2" else {})).pareto_front())


def score(F, front):
    """Hypervolume (1.0 = the whole reference box) and IGD+ after scaling by the true front."""
    from pymoo.indicators.hv import HV
    from pymoo.indicators.igd_plus import IGDPlus
    low, span = front.min(axis=0), np.ptp(front, axis=0)
    span = np.where(span > 0, span, 1.0)
    if not len(F):
        return 0.0, None
    F = (F - low) / span
    m = front.shape[1]
    return float(HV(ref_point=np.full(m, 1.1))(F)) / 1.1 ** m, float(IGDPlus((front - low) / span)(F))


def worker(job):
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    p = Problem(job)
    before = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    seconds, population = RUNNERS[job["lib"]](p, job)
    after = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = sum(a.ru_utime + a.ru_stime - b.ru_utime - b.ru_stime for a, b in zip(after, before))
    evals, inside = p.evals, p.seconds
    X = np.asarray(population(), float)
    out = p.outputs(X)
    F, G = out[:, :p.m], out[:, p.m:]
    F = F[(G <= 1e-9).all(axis=1) & np.isfinite(F).all(axis=1)]
    if len(F):
        F = F[NonDominatedSorting().do(F, only_non_dominated_front=True)]
    hv, igdp = score(F, true_front(job))
    record = dict(status="ok", evals=int(evals), s=seconds, objective_s=inside, cpu_s=cpu, population=len(X),
                  front_size=len(F), hv=hv, igd_plus=igdp, **{k: job[k] for k in ("warmup_s", "device") if k in job})
    if job["suite"] == "quality":  # kept so that scores can be recomputed
        record["F"] = [[float(f"{v:.7g}") for v in row] for row in F]
    wanted = job["pop"] * job["gens"]
    # platypus does not re-evaluate a child equal to its parent: 6% of them with two variables.
    if abs(evals / wanted - 1) > 0.10:
        raise SystemExit(f"{job['lib']} used {evals} evaluations instead of {wanted}")
    print("RECORD" + json.dumps(record))


# ══ driver ═════════════════════════════════════════════════════════════════════

KEY = ("suite", "case", "lib", "seed")


def machine():
    from importlib import metadata
    versions = {}
    for package in ("puggles", "pymoo", "pymoors", "platypus-opt", "deap", "pygmo", "evomo", "evox", "torch", "numpy", "scipy", "moocore"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    sh = lambda command: subprocess.run(command, shell=True, capture_output=True, text=True).stdout.strip()
    if sys.platform == "linux":
        cpu = sh("lscpu | sed -n 's/^Model name: *//p'")
        gpu = sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")
    else:
        cpu = sh("sysctl -n machdep.cpu.brand_string")
        gpu = cpu + " (Metal)"
    return dict(cpu=cpu, threads=os.cpu_count(), gpu=gpu or "none", system=platform.platform(), python=platform.python_version(),
                rustc=sh("rustc --version"), commit=sh(f"git -C {HERE} rev-parse --short HEAD") or os.environ.get("BENCH_COMMIT", "?"),
                versions=versions)


def run_one(job, timeout):
    record = {k: job[k] for k in (*KEY, "alg", "pop", "gens")}
    record["load"] = round(os.getloadavg()[0], 2)
    started = time.perf_counter()
    try:
        done = subprocess.run([sys.executable, os.path.abspath(__file__), "worker", json.dumps(job)],
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(record, status="timeout", wall_s=timeout)
    record["wall_s"] = round(time.perf_counter() - started, 2)
    found = [line for line in done.stdout.splitlines() if line.startswith("RECORD")]
    if done.returncode or not found:
        return dict(record, status="error", error=(done.stderr or done.stdout)[-1500:])
    return record | json.loads(found[0][len("RECORD"):])


def save(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)  # never leave half a file behind


def drive(args):
    data = json.load(open(args.out)) if os.path.exists(args.out) else {"records": []}
    # Runs that failed are tried again; finished ones and timeouts are not.
    data["records"] = [r for r in data["records"] if r["status"] != "error"]
    done = {tuple(r[k] for k in KEY) for r in data["records"]}
    too_slow = {(r["suite"], r["case"], r["lib"]) for r in data["records"] if r["status"] == "timeout"}
    data.setdefault("machines", {})[args.suite] = machine()
    jobs = [j for j in jobs_for(args.suite, args.seeds) if tuple(j[k] for k in KEY) not in done
            and (not args.libs or j["lib"] in args.libs.split(",")) and (not args.cases or j["case"] in args.cases.split(","))]
    print(f"{len(jobs)} runs to do, {len(done)} already done", flush=True)
    started, saved = time.time(), time.time()

    def go(job):
        if (job["suite"], job["case"], job["lib"]) in too_slow:
            return None
        return run_one(job, args.timeout)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for i, record in enumerate(pool.map(go, jobs), 1):
            if record is None:
                continue
            data["records"].append(record)
            if record["status"] == "timeout":
                too_slow.add((record["suite"], record["case"], record["lib"]))
            if record["status"] != "ok" or i % 50 == 0 or args.jobs == 1:
                print(f"[{i}/{len(jobs)} {time.time() - started:.0f}s] {record['case']} {record['lib']} seed {record['seed']} "
                      f"{record['status']} {record.get('s', 0):.3f}s hv={record.get('hv', 0):.4f} {record.get('error', '')[-300:]}", flush=True)
            if time.time() - saved > 20:
                save(args.out, data)
                saved = time.time()
    data.setdefault("wall_s", {})
    data["wall_s"][args.suite] = data["wall_s"].get(args.suite, 0) + round(time.time() - started)
    save(args.out, data)
    failed = sum(r["status"] == "error" for r in data["records"])
    print(f"done in {time.time() - started:.0f}s, {failed} errors", flush=True)


# ══ report ═════════════════════════════════════════════════════════════════════

MIN_SEEDS = 10  # below this a rank-sum test can hardly reach significance, so none is made


def holm(ps):
    """Holm's correction: adjusted p-values in the order given."""
    adjusted, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = worst
    return adjusted


def a12(a, b):
    """The chance that a random value of `a` is larger than one of `b`; ties count half."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


def quality_report(records, out):
    values = collections.defaultdict(dict)
    for r in records:
        values[r["case"], r["alg"]].setdefault(r["lib"], []).append(r)
    rivals = [lib for lib in QUALITY_LIBS[1:] if any(lib in v for v in values.values())]
    for metric, better in (("hv", "higher"), ("igd_plus", "lower")):
        get = lambda runs: [r[metric] if r[metric] is not None else math.inf for r in runs]
        for alg, title in (("nsga2", "NSGA-II"), ("nsga3", "NSGA-III")):
            cases = [c for c in quality_cases() if (c, alg) in values and "puggles" in values[c, alg]]
            if not cases:
                continue
            present = [lib for lib in rivals if any(lib in values[c, alg] for c in cases)]
            verdict, summary = {}, []
            for lib in present:
                shared = [c for c in cases if lib in values[c, alg]]
                effects, ps = {}, []
                for c in shared:
                    ours, theirs = get(values[c, alg]["puggles"]), get(values[c, alg][lib])
                    effect = a12(ours, theirs)
                    effects[c] = effect if better == "higher" else 1 - effect
                    if min(len(ours), len(theirs)) >= MIN_SEEDS:
                        from scipy.stats import mannwhitneyu
                        ps.append(1.0 if len({*ours, *theirs}) == 1 else mannwhitneyu(ours, theirs, alternative="two-sided").pvalue)
                if len(ps) == len(shared):
                    for c, q in zip(shared, holm(ps)):
                        verdict[c, lib] = "" if q >= 0.05 else "▼" if effects[c] > 0.5 else "▲"
                    wins, losses = (sum(verdict[c, lib] == s for c in shared) for s in "▼▲")
                    summary.append(f"| {NAMES[lib]} | {len(shared)} | {wins} | {len(shared) - wins - losses} | {losses} "
                                   f"| {statistics.median(effects.values()):.2f} |")
                else:
                    median = lambda lib_: {c: statistics.median(get(values[c, alg][lib_])) for c in shared}
                    ours, theirs = median("puggles"), median(lib)
                    sign = 1 if better == "higher" else -1
                    wins = sum(sign * ours[c] > sign * theirs[c] for c in shared)
                    summary.append(f"| {NAMES[lib]} | {len(shared)} | {wins} | {sum(ours[c] == theirs[c] for c in shared)} "
                                   f"| {sum(sign * ours[c] < sign * theirs[c] for c in shared)} | {statistics.median(effects.values()):.2f} |")
            name = "Hypervolume" if metric == "hv" else "IGD+"
            tested = bool(verdict)
            out.append(f"\n### {title}: {name} ({better} is better)\n")
            out.append("| puggles against | problems | " + ("significantly better | no difference | significantly worse"
                       if tested else "better median | equal | worse median") + " | median A12 |\n|" + " --- |" * 6)
            out += summary
            out.append(f"\nMedian over seeds{' (▲ rival significantly better, ▼ significantly worse than puggles)' if tested else ''}:\n")
            out.append("| problem | puggles | " + " | ".join(NAMES[lib] for lib in present) + " |\n|" + " --- |" * (len(present) + 2))
            for c in cases:
                cells = []
                for lib in ["puggles", *present]:
                    runs = values[c, alg].get(lib)
                    cells.append(f"{statistics.median(get(runs)):.4f}{verdict.get((c, lib), '')}" if runs else "")
                out.append(f"| {c.removesuffix('-' + alg)} | " + " | ".join(cells) + " |")


def timing_report(records, libs, out):
    """Milliseconds per generation, without the objective where it could be timed: median [smallest, largest]."""
    timed = any(r.get("objective_s") for r in records)
    values = collections.defaultdict(list)
    for r in records:
        values[r["case"], r["lib"]].append(r)
    groups = dict.fromkeys(r["case"].rsplit("-", 1)[0] for r in sorted(records, key=lambda r: r["case"], reverse=True))
    for group in groups:
        pops = sorted({r["pop"] for r in records if r["case"].rsplit("-", 1)[0] == group})
        problem, alg = group.split("-")
        out.append(f"\n### {problem.upper()}, {'NSGA-II' if alg == 'nsga2' else 'NSGA-III'}: ms per generation, {'without' if timed else 'with'} the objective\n")
        out.append("| library | " + " | ".join(f"population {p:,}" for p in pops) + " | hypervolume | CPU s / wall s |\n|" + " --- |" * (len(pops) + 3))
        for lib in libs:
            cells, hvs, load = [], [], []
            for pop in pops:
                runs = values.get((f"{group}-{pop}", lib), [])
                ok = [r for r in runs if r["status"] == "ok"]
                if not ok:
                    cells.append(runs[0]["status"] if runs else "")
                    continue
                ms = [(r["s"] - r["objective_s"]) * 1000 / r["gens"] for r in ok]
                cells.append(f"{statistics.median(ms):,.2f} [{min(ms):,.2f}, {max(ms):,.2f}]")
                hvs.append(f"{statistics.median(r['hv'] for r in ok):.3f}")
                load.append(f"{statistics.median(r['cpu_s'] / r['s'] for r in ok):.1f}")
            if any(cells):
                out.append(f"| {NAMES[lib]} | " + " | ".join(cells) + f" | {' / '.join(hvs)} | {' / '.join(load)} |")


def large_data_report(data, out):
    """Tables for the files bench_datasets.py and bench_ems.py write."""
    records, m = data["records"], data["hardware"]
    module = __import__("bench_ems" if "greedy" in data else "bench_datasets")
    title = "Large data: ambulance stations" if "greedy" in data else "Large data: portfolios"
    seeds = max(r["seed"] for r in records)
    out.append(f"\n## {title} on {m.get('cpu', '?')}\n")
    out.append(", ".join(f"{k}: {v}" for k, v in m.items() if v) + ".")
    if seeds < MIN_SEEDS:
        out.append(f"\n**Pilot: {seeds} seeds. These numbers support no claim.**")
    sizes = [s for s, _, _ in module.SIZES if any(r["size"] == s for r in records)]
    budget = {r["size"]: r["nfe"] for r in records}
    for mode in sorted({r.get("mode", "multi") for r in records}):
        rows = [r for r in records if r.get("mode", "multi") == mode]
        key, quality = ("hv", "hypervolume") if mode == "multi" else ("sharpe", "Sharpe ratio")
        out.append(f"\n### {mode.capitalize()}-objective: seconds to optimize, without loading the file\n")
        out.append("| library | " + " | ".join(f"{s} ({budget[s]:,} evaluations)" for s in sizes)
                   + f" | {quality} | peak MB at {sizes[-1]} |\n|" + " --- |" * (len(sizes) + 3))
        for lib in module.RUST_LIBS + module.PY_LIBS:
            cells, scores, memory = [], [], ""
            for size in sizes:
                runs = [r for r in rows if r["lib"] == lib and r["size"] == size]
                ok = [r for r in runs if r["status"] == "ok"]
                if not ok:
                    cells.append(runs[0]["status"] if runs else "")
                    continue
                s = [r["opt_ms"] / 1000 for r in ok]
                cells.append(f"{statistics.median(s):,.3g} [{min(s):,.3g}, {max(s):,.3g}]")
                scores.append(f"{statistics.median(r[key] for r in ok):.3f}")
                memory = f"{statistics.median(r['peak_mb'] for r in ok):,.0f}" if size == sizes[-1] else ""
            if any(cells):
                out.append(f"| {module.NAMES[lib]} | " + " | ".join(cells) + f" | {' / '.join(scores)} | {memory} |")
    out.append("\nMedian [smallest, largest]. These two drivers score the front each library returns to its user, "
               "which for puggles is an archive of the whole run. See the notes for what the quality column shows.")


def report(paths):
    out = ["# puggles benchmark suite", "", "Generated by `bench_suite.py report` from " + ", ".join(f"`{os.path.basename(p)}`" for p in paths) + ". Don't edit by hand. "
           "The rules every library ran under are at the top of `bench_suite.py`; what differs is in the notes at the end."]
    for path in paths:
        data = json.load(open(path))
        if "hardware" in data:
            large_data_report(data, out)
            continue
        for suite, title in (("quality", "Solution quality"), ("overhead", "Optimizer overhead"), ("gpu", "Large populations")):
            records = [r for r in data["records"] if r["suite"] == suite and supported(r)]
            if not records:
                continue
            m, seeds = data["machines"][suite], len({r["seed"] for r in records})
            out.append(f"\n## {title} on {m['cpu']}\n")
            out.append(f"{seeds} seeds. GPU: {m['gpu']}. {m['threads']} threads, {m['system']}, Python {m['python']}, commit {m['commit']}.  \n"
                       + ", ".join(f"{k} {v}" for k, v in m["versions"].items()) + ".")
            if seeds < MIN_SEEDS:
                out.append(f"\n**Pilot: {seeds} seeds are too few for a significance test, so none is made and these numbers support no claim.**")
            if suite == "quality":
                quality_report([r for r in records if r["status"] == "ok"], out)
            else:
                timing_report(records, OVERHEAD_LIBS if suite == "overhead" else GPU_LIBS, out)
            bad = {(r["lib"], r["case"], f"over {r['wall_s']:.0f} s" if r["status"] == "timeout" else r["status"])
                   for r in records if r["status"] != "ok"}
            if bad:
                out.append("\nNot finished: " + ", ".join(f"{NAMES[lib]} on {case} ({status})" for (lib, case, status) in sorted(bad)) + ".")
    out.append("\n## Notes\n")
    out += [f"- {note}" for note in NOTES.values()]
    print("\n".join(out))


def self_check():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert a12([2, 3], [1, 2]) == 0.875 and a12([1], [1]) == 0.5
    assert divisions(100, 3) == 12 and divisions(92, 3) == 12 and divisions(1000, 3) == 43
    x = np.random.default_rng(0).random((400, 5))
    for problem, one, many in ((2, zdt1_one, zdt1), (3, dtlz2_one, dtlz2)):
        assert np.allclose([one(list(v)) for v in x], many(x)) and many(x).shape == (400, problem)
    children = StandardSbx(15.0).operate(x[:200], x[200:], 1)
    mutated = StandardPm(1.0).operate(x, 1)
    assert children.shape == x.shape and ((0 <= children) & (children <= 1)).all()
    assert ((0 <= mutated) & (mutated <= 1)).all() and abs((mutated - x).mean()) < 0.01  # not biased to one side


def main():
    if sys.argv[1:2] == ["worker"]:
        return worker(json.loads(sys.argv[2]))
    self_check()
    if sys.argv[1:2] == ["report"]:
        return report(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("suite", choices=["quality", "overhead", "gpu"])
    parser.add_argument("--seeds", type=int, default=31)
    parser.add_argument("--jobs", type=int, default=1, help="runs at the same time; only for quality, which reports no times")
    parser.add_argument("--out", default=os.path.join(HERE, "results_suite.json"))
    parser.add_argument("--libs")
    parser.add_argument("--cases")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if args.jobs > 1 and args.suite != "quality":
        parser.error("--jobs above 1 would distort the timings of this suite")
    drive(args)


if __name__ == "__main__":
    main()
