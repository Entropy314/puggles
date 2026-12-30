#!/usr/bin/env python3
"""Ambulance-station placement benchmark, 1 KB -> 1 GB of emergency-call history.

Choose which of 32 candidate sites get a station (gene >= 0.5 = open). The dataset is a call
history, one row per incident = (x, y, severity) on a 60 x 60 km city, and EVERY evaluation scans
EVERY row: each incident is served by its nearest open station. Objectives, all minimized:
  cost   build cost  max(sum of open sites' cost, 0.8)                     (no data needed)
  mean   severity-weighted mean distance to the nearest open station (km)
  late   fraction of incidents farther than 6 km from every open station
No station open puts every incident at 200 km, so that plan is dominated.
Same problem, population (100) and evaluation budget (NFE) for every library.

  python bench_ems.py                      driver: every (size, library, run) in its own process under
                                           /usr/bin/time -l (isolated peak footprint + CPU time);
                                           writes results_ems.json and prints markdown tables.
  python bench_ems.py parity [size]        one fixed plan through every evaluator; they must agree.
  python bench_ems.py worker <lib> <csv> <nfe> <seed>      one Python-library run (internal)
  python bench_ems.py greedy <csv>         the greedy-heuristic front (internal)

Driver flags: --sizes 1kb,1mb  --nfe 500  --runs 1  --libs pymoo,puggles-seq  --out f.json  --resume 1
Prereqs: python scripts/gen_ems_datasets.py
         cargo build --release --features gpu --example bench_ems
         (cd ../python && DEVELOPER_DIR=/Library/Developer/CommandLineTools ../sandbox/.venv/bin/maturin develop --release)
"""
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SITES = 32
NG, POP = SITES, 100
RADIUS = 6.0
CAP_D2 = 200.0 ** 2
MIN_COST = 0.8
CHUNK_SOLO = 1_000_000   # rows per block, one plan at a time
CHUNK_BATCH = 32_768     # rows per block, whole population (the row x site distance matrix is shared)

# (label, NFE, runs). The big files get a smaller budget and one run; a library that times out at one
# size is skipped at the larger ones. Quality (HV) is compared within a size only: every library gets
# the same NFE there.
SIZES = [("1kb", 10_000, 3), ("1mb", 10_000, 3), ("10mb", 10_000, 3),
         ("100mb", 2_000, 1), ("1gb", 1_000, 1)]
RUST_LIBS = ["puggles-seq", "puggles-par", "puggles-rowscan", "puggles-gpu"]
PY_LIBS = ["puggles-py", "puggles-py-batch", "pymoo", "platypus", "deap"]
NAMES = {
    "puggles-seq": "puggles (native, sequential)", "puggles-par": "puggles (native, 8 threads)",
    "puggles-rowscan": "puggles (native, CPU row scan)", "puggles-gpu": "puggles (native, GPU)",
    "puggles-py": "puggles (py)", "puggles-py-batch": "puggles (py, numpy batch)",
    "pymoo": "pymoo", "platypus": "platypus", "deap": "DEAP",
}
TIMEOUT_S = 1500
BINARY = os.path.join(HERE, "target/release/examples/bench_ems")


# ══ the problem (Python side) ══════════════════════════════════════════════════

X = Y = W = None   # incident coordinates and severity, float64
SX = SY = SC = None  # candidate sites: x, y, build cost
WSUM = 0.0
EVALS = 0          # real objective evaluations, counted the same way for every Python library


def load(path):
    import polars as pl
    global X, Y, W, SX, SY, SC, WSUM
    t0 = time.perf_counter()
    sites = pl.read_csv(os.path.join(os.path.dirname(path), "ems_sites.csv"))
    SX, SY, SC = (sites[c].to_numpy().astype(np.float64) for c in ("x", "y", "cost"))
    df = pl.read_csv(path)
    X, Y, W = (np.ascontiguousarray(df[c].to_numpy(), dtype=np.float64) for c in ("x", "y", "w"))
    WSUM = float(W.sum())
    return (time.perf_counter() - t0) * 1000


def opened(g):
    return np.flatnonzero(np.asarray(g) >= 0.5)


def cost_of(open_idx):
    return max(float(SC[open_idx].sum()), MIN_COST)


def stats(g):
    """[cost, mean distance, late share] of one plan: one pass over the incidents."""
    global EVALS
    EVALS += 1
    op = opened(g)
    sw, late = 0.0, 0
    for c in range(0, len(X), CHUNK_SOLO):
        x, y = X[c:c + CHUNK_SOLO], Y[c:c + CHUNK_SOLO]
        m = np.full(len(x), CAP_D2)
        for s in op:
            t = x - SX[s]
            t *= t
            u = y - SY[s]
            u *= u
            t += u
            np.minimum(m, t, out=m)
        d = np.sqrt(m)
        sw += float(W[c:c + CHUNK_SOLO] @ d)
        late += int((d > RADIUS).sum())
    return [cost_of(op), sw / WSUM, late / len(X)]


def batch_stats(G):
    """The same for a whole population. The row x site distance matrix is computed once per block
    of rows and shared by every plan, which then only takes a masked minimum."""
    global EVALS
    G = np.atleast_2d(np.asarray(G))
    EVALS += len(G)
    ops = [opened(g) for g in G]
    sw, late = np.zeros(len(G)), np.zeros(len(G))
    for c in range(0, len(X), CHUNK_BATCH):
        x, y, w = X[c:c + CHUNK_BATCH], Y[c:c + CHUNK_BATCH], W[c:c + CHUNK_BATCH]
        d2 = (x[:, None] - SX) ** 2 + (y[:, None] - SY) ** 2      # (rows, 32)
        for i, op in enumerate(ops):
            d = np.sqrt(d2[:, op].min(1)) if len(op) else np.full(len(x), 200.0)
            sw[i] += w @ d
            late[i] += (d > RADIUS).sum()
    return np.column_stack([[cost_of(op) for op in ops], sw / WSUM, late / len(X)])


# ══ python-library runners ═════════════════════════════════════════════════════

def run_puggles_py(nfe, seed, batch):
    import puggles as rp
    kw = ({"batch_objective_function": batch_stats, "batch_numpy": True} if batch
          else {"objective_function": stats})
    p = rp.Problem(solution_length=NG, number_of_objectives=3, solution_data_types=[rp.Real(0.0, 1.0)] * NG,
                   direction=[-1, -1, -1], **kw)
    ga = rp.NSGAII(p, population_size=POP, execution_mode="sequential", seed=seed)
    ga.run(nfe)
    return [list(s.objectives) for s in ga.get_archive()]


def run_pymoo(nfe, seed):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class P(Problem):
        def __init__(s):
            super().__init__(n_var=NG, n_obj=3, xl=0.0, xu=1.0)

        def _evaluate(s, x, out, *a, **k):
            out["F"] = batch_stats(x)

    res = minimize(P(), NSGA2(pop_size=POP), ("n_eval", nfe), seed=seed, verbose=False)
    return np.atleast_2d(res.F).tolist()


def run_platypus(nfe, seed):
    from platypus import NSGAII, Problem, Real, nondominated
    random.seed(seed)
    p = Problem(NG, 3)
    p.types[:] = Real(0.0, 1.0)
    p.function = stats
    alg = NSGAII(p, population_size=POP)
    alg.run(nfe)
    return [list(s.objectives) for s in nondominated(alg.result)]


def run_deap(nfe, seed):
    from deap import base, creator, tools
    random.seed(seed)
    creator.create("_F3", base.Fitness, weights=(-1.0,) * 3)
    creator.create("_I3", list, fitness=creator._F3)
    tb = base.Toolbox()
    tb.register("ind", tools.initRepeat, creator._I3, random.random, n=NG)
    tb.register("evaluate", lambda i: tuple(stats(i)))
    tb.register("mate", tools.cxSimulatedBinaryBounded, eta=20, low=0.0, up=1.0)
    tb.register("mutate", tools.mutPolynomialBounded, eta=20, low=0.0, up=1.0, indpb=1.0 / NG)
    pop = [tb.ind() for _ in range(POP)]
    for i in pop:
        i.fitness.values = tb.evaluate(i)
    pop = tools.selNSGA2(pop, POP)  # assigns crowding distance for selTournamentDCD
    for _ in range((nfe - POP) // POP):
        off = [tb.clone(i) for i in tools.selTournamentDCD(pop, POP)]
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < 0.9:
                tb.mate(a, b)
            tb.mutate(a)
            tb.mutate(b)
            del a.fitness.values, b.fitness.values
        for i in off:
            if not i.fitness.valid:
                i.fitness.values = tb.evaluate(i)
        pop = tools.selNSGA2(pop + off, POP)
    return [list(i.fitness.values) for i in tools.sortNondominated(pop, POP, first_front_only=True)[0]]


def worker(lib, path, nfe, seed):
    load_ms = load(path)
    runners = {
        "puggles-py": lambda: run_puggles_py(nfe, seed, batch=False),
        "puggles-py-batch": lambda: run_puggles_py(nfe, seed, batch=True),
        "pymoo": lambda: run_pymoo(nfe, seed),
        "platypus": lambda: run_platypus(nfe, seed),
        "deap": lambda: run_deap(nfe, seed),
    }
    # Import the library before the clock starts: a cold import isn't optimizer time.
    __import__({"pymoo": "pymoo.optimize", "platypus": "platypus", "deap": "deap.tools"}.get(lib, "puggles"))
    t0 = time.perf_counter()
    F = runners[lib]()
    opt_ms = (time.perf_counter() - t0) * 1000
    print(f"RESULT\t{load_ms:.1f}\t{opt_ms:.1f}\t{EVALS}")
    for f in F:
        print(f"FRONT\t{f[0]:e}\t{f[1]:e}\t{f[2]:e}")


def parity_worker(path):
    load(path)
    g = np.array([0.75 if (i * 5) % 7 < 3 else 0.25 for i in range(NG)])
    for name, f in [("py", stats(g)), ("py-batch", batch_stats(g[None])[0])]:
        print(f"PARITY\t{name}\t{f[0]:.9f}\t{f[1]:.9f}\t{f[2]:.9f}")


def greedy_worker(path):
    """Greedy forward selection: repeatedly open the site that lowers the severity-weighted mean distance
    the most (chosen on a ~1M-row subsample), giving one plan per station count. Each plan is then scored
    on the FULL dataset. This is the heuristic a planner would reach for first."""
    load(path)
    step = max(1, len(X) // 1_000_000)
    x, y, w = X[::step], Y[::step], W[::step]
    d2 = (x[:, None] - SX) ** 2 + (y[:, None] - SY) ** 2           # (rows, 32)
    cur = np.full(len(x), CAP_D2)
    chosen = []
    for _ in range(SITES):
        best = min((s for s in range(SITES) if s not in chosen),
                   key=lambda s: float(w @ np.sqrt(np.minimum(cur, d2[:, s]))))
        chosen.append(best)
        cur = np.minimum(cur, d2[:, best])
        g = np.zeros(SITES)
        g[chosen] = 0.75
        f = stats(g)
        print(f"BASE\t{f[0]:e}\t{f[1]:e}\t{f[2]:e}")


# ══ driver ═════════════════════════════════════════════════════════════════════

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "?"


def hardware():
    import importlib.metadata as md
    vers = {}
    for pkg in ["puggles", "pymoo", "platypus-opt", "deap", "numpy", "polars"]:
        try:
            vers[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            vers[pkg] = "?"
    gpu = re.search(r"Total Number of Cores: (\d+)", sh("system_profiler SPDisplaysDataType"))
    return {
        "cpu": sh("sysctl -n machdep.cpu.brand_string"), "cores": sh("sysctl -n hw.ncpu"),
        "gpu_cores": gpu.group(1) if gpu else "?", "ram_gb": round(int(sh("sysctl -n hw.memsize") or 0) / 2**30),
        "os": f"macOS {sh('sw_vers -productVersion')} ({sh('sw_vers -buildVersion')})",
        "rustc": sh("rustc --version"), "python": sys.version.split()[0], "versions": vers,
        "load_average": sh("sysctl -n vm.loadavg"),
    }


def timed(cmd):
    """Run under /usr/bin/time -l; returns (CompletedProcess, wall_s) or (None, TIMEOUT_S)."""
    t0 = time.perf_counter()
    try:
        p = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return None, TIMEOUT_S
    return p, time.perf_counter() - t0


def run_one(lib, size, nfe, seed):
    path = os.path.join(HERE, "data", f"ems_{size}.csv")
    if lib in PY_LIBS:
        cmd = [sys.executable, os.path.abspath(__file__), "worker", lib, path, str(nfe), str(seed)]
    else:
        cmd = [BINARY, path, lib, str(nfe), str(seed)]
    rec = {"lib": lib, "size": size, "nfe": nfe, "seed": seed}
    if lib not in PY_LIBS and not os.path.exists(BINARY):
        return {**rec, "status": "not built"}
    p, wall = timed(cmd)
    if p is None:
        return {**rec, "status": "timeout", "wall_s": wall}
    rec["wall_s"] = wall
    res = [l.split("\t") for l in p.stdout.splitlines() if l.startswith("RESULT")]
    if p.returncode == 3:  # the worker found no real GPU adapter (see bench_ems.rs)
        return {**rec, "status": "no GPU"}
    if p.returncode != 0 or not res:
        return {**rec, "status": "error", "err": re.split(r"\s+[\d.]+ real|\tCommand being timed", p.stderr)[0][-800:]}
    _, load_ms, opt_ms, evals = res[0]
    t = re.search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", p.stderr)
    # Peak footprint counts compressed/swapped pages too, so unlike max RSS it doesn't
    # under-report when macOS is under memory pressure.
    foot = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
    rec.update(status="ok", load_ms=float(load_ms), opt_ms=float(opt_ms), evals=int(evals),
               cpu_s=float(t.group(2)) + float(t.group(3)), peak_mb=int(foot.group(1)) / 2**20)
    rec["front"] = [[float(v) for v in l.split("\t")[1:]] for l in p.stdout.splitlines() if l.startswith("FRONT")]
    return rec


def run_greedy(size):
    """The greedy front (one point per station count) scored on the full dataset, or None."""
    p, _ = timed([sys.executable, os.path.abspath(__file__), "greedy", os.path.join(HERE, "data", f"ems_{size}.csv")])
    pts = [[float(v) for v in l.split("\t")[1:]] for l in (p.stdout.splitlines() if p else []) if l.startswith("BASE")]
    return pts or None


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def add_hypervolume(records, greedy):
    """3-D HV in (cost, mean distance, late share) space, normalized by the union of every library's fronts at
    that dataset size, reference point (1.1, 1.1, 1.1), divided by 1.1^3 so it lies in [0, 1].
    Higher is better; comparable within a size."""
    from pymoo.indicators.hv import HV
    for size in {r["size"] for r in records}:
        rs = [r for r in records if r["size"] == size and r.get("front")]
        if not rs:
            continue
        gp = greedy.get(size) or []
        allp = np.array([p for r in rs for p in r["front"]] + gp)
        lo, hi = allp.min(0), allp.max(0)
        span = np.where(hi - lo > 0, hi - lo, 1.0)
        hv = HV(ref_point=np.full(3, 1.1))
        for r in rs:
            r["hv"] = float(hv((np.array(r["front"]) - lo) / span)) / 1.1 ** 3
            r["front_size"] = len(r["front"])
        if gp:
            greedy[size + ":hv"] = float(hv((np.array(gp) - lo) / span)) / 1.1 ** 3


def fmt(x, nd=1):
    return "—" if x is None else f"{x:,.{nd}f}"


def tables(records, greedy):
    out = ["\n### Multi-objective (build cost, mean response distance, late calls)\n",
           "| size | library | load ms ↓ | opt ms ↓ | µs/eval ↓ | evals/s ↑ | CPU s ↓ | peak memory MB ↓ "
           "| HV ↑ | front size | vs pymoo (opt time) ↑ |", "|" + " --- |" * 11]
    for size, _, _ in SIZES:
        rows = [r for r in records if r["size"] == size]
        if not rows:
            continue
        ok = lambda lib: [r for r in rows if r["lib"] == lib and r["status"] == "ok"]
        mean = lambda lib, k: statistics.mean(r[k] for r in ok(lib)) if ok(lib) else None
        pymoo_ms = mean("pymoo", "opt_ms")
        for lib in RUST_LIBS + PY_LIBS:
            rs = [r for r in rows if r["lib"] == lib]
            if not rs:
                continue
            if not ok(lib):
                out.append(f"| {size} | {NAMES[lib]} | {rs[0]['status']} |" + " |" * 8)
                continue
            opt, evals = mean(lib, "opt_ms"), mean(lib, "evals")
            sd = statistics.stdev(r["opt_ms"] for r in ok(lib)) if len(ok(lib)) > 1 else None
            vs = f"{pymoo_ms / opt:.2f}×" if pymoo_ms else "—"
            out.append(f"| {size} | {NAMES[lib]} | {fmt(mean(lib, 'load_ms'))} | {fmt(opt)}{f' ±{sd:,.0f}' if sd is not None else ''} "
                       f"| {fmt(opt * 1000 / evals, 2)} | {fmt(evals / opt * 1000, 0)} | {fmt(mean(lib, 'cpu_s'), 2)} "
                       f"| {fmt(mean(lib, 'peak_mb'), 0)} | {fmt(mean(lib, 'hv'), 4)} | {fmt(mean(lib, 'front_size'), 0)} | {vs} |")
    out.append("\n### Greedy heuristic (open the site that cuts mean distance most, one plan per station count) vs the evolved fronts\n")
    out.append("| size | greedy HV ↑ | best evolved HV ↑ | greedy plans dominated by an evolved plan | evolved plans dominated by a greedy plan |")
    out.append("| --- | --- | --- | --- | --- |")
    for size, _, _ in SIZES:
        g = greedy.get(size)
        front = [f for r in records if r["size"] == size and r.get("front") for f in r["front"]]
        if not g or not front:
            continue
        best = max((r["hv"] for r in records if r["size"] == size and r.get("hv") is not None), default=None)
        gd = sum(any(dominates(f, p) for f in front) for p in g)
        ed = sum(any(dominates(p, f) for p in g) for f in front)
        out.append(f"| {size} | {fmt(greedy.get(size + ':hv'), 4)} | {fmt(best, 4)} | {gd} of {len(g)} | {ed} of {len(front)} |")
    return "\n".join(out)


def driver(args):
    opt = dict(zip(args[::2], args[1::2]))
    sizes = opt.get("--sizes", ",".join(s for s, _, _ in SIZES)).split(",")
    libs = opt.get("--libs", ",".join(RUST_LIBS + PY_LIBS)).split(",")
    out = opt.get("--out", os.path.join(HERE, "results_ems.json"))
    # --resume 1: keep finished runs from an earlier (e.g. interrupted) invocation with the same --out.
    records = json.load(open(out))["records"] if opt.get("--resume") and os.path.exists(out) else []
    finished = {(r["lib"], r["size"], r["seed"]) for r in records if r["status"] in ("ok", "not built", "no GPU")}
    too_slow = {r["lib"] for r in records if r["status"] == "timeout"}  # skipped at every larger size
    for size, nfe, runs in SIZES:
        if size not in sizes:
            continue
        nfe, runs = int(opt.get("--nfe", nfe)), int(opt.get("--runs", runs))
        for lib in too_slow & set(libs):
            records.append({"lib": lib, "size": size, "nfe": nfe, "seed": 1, "status": "skipped (timed out at a smaller size)"})
            print(f"{size:>6} {lib:<17} skipped (timed out at a smaller size)", flush=True)
        gave_up = set(too_slow)
        for run in range(runs):
            for lib in random.Random(run).sample(libs, len(libs)):  # drift hits every library alike
                if (lib, size, run + 1) in finished or lib in gave_up:
                    continue
                r = run_one(lib, size, nfe, seed=run + 1)
                records.append(r)
                print(f"{size:>6} {lib:<17} run{run} {r['status']:<7} opt={fmt(r.get('opt_ms'))}ms "
                      f"mem={fmt(r.get('peak_mb'), 0)}MB {r.get('err', '')[-200:]}", flush=True)
                if r["status"] in ("timeout", "not built", "no GPU"):
                    too_slow.add(r["lib"]) if r["status"] == "timeout" else None
                    gave_up.add(lib)
                json.dump({"records": records}, open(out, "w"))  # checkpoint
    greedy = {s: run_greedy(s) for s in sizes}
    add_hypervolume(records, greedy)
    hw = hardware()
    json.dump({"hardware": hw, "greedy": greedy, "records": records}, open(out, "w"), indent=1)
    print("\nHARDWARE", json.dumps(hw))
    print(tables(records, greedy))


def parity(args):
    """Every evaluator must give the same three numbers for one plan, or the benchmark is invalid."""
    size = args[0] if args else "1mb"
    path = os.path.join(HERE, "data", f"ems_{size}.csv")
    got = {}
    for cmd in ([BINARY, path, "parity"], [sys.executable, os.path.abspath(__file__), "parity-worker", path]):
        for l in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines():
            if l.startswith("PARITY"):
                _, name, *v = l.split("\t")
                got[name] = [float(x) for x in v]
    ref = got["seq"]
    ok = True
    for name, v in got.items():
        tol = 1e-5 if name == "gpu" else 1e-9  # the GPU sums in f32
        err = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(v, ref))
        ok &= err <= tol
        print(f"{name:<9} {v}  max rel err {err:.2e} {'ok' if err <= tol else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "worker":
        lib, path, nfe, seed = sys.argv[2:6]
        worker(lib, path, int(nfe), int(seed))
    elif mode == "greedy":
        greedy_worker(sys.argv[2])
    elif mode == "parity-worker":
        parity_worker(sys.argv[2])
    elif mode == "parity":
        parity(sys.argv[2:])
    else:
        driver(sys.argv[1:])
