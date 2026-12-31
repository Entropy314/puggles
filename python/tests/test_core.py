"""Core wheel tests that hold with or without the optional dashboard add-on."""

import ast
import pathlib
import subprocess
import sys

import pytest

import puggles as pg


def zdt1(x):
    g = 1 + 9 * sum(x[1:]) / (len(x) - 1)
    return [x[0], g * (1 - (x[0] / g) ** 0.5)]


@pytest.fixture
def problem():
    return pg.Problem(
        solution_length=6,
        number_of_objectives=2,
        solution_data_types=[pg.Real(0.0, 1.0)] * 6,
        objective_function=zdt1,
        direction=[-1, -1],
    )


def front(ga):
    return [tuple(s.objectives) for s in ga.get_archive()]


@pytest.mark.parametrize("algorithm", ["NSGAII", "NSGAIII"])
def test_seeded_runs_reproduce(problem, algorithm):
    kwargs = {"divisions": 6} if algorithm == "NSGAIII" else {}
    make = lambda seed: getattr(pg, algorithm)(problem, population_size=24, seed=seed, **kwargs)  # noqa: E731
    a, b, c = make(1), make(1), make(2)
    for ga in (a, b, c):
        ga.run(1_500)
    assert front(a) == front(b) and front(a) != front(c)
    assert a.nfe == 1_500


def test_a_plain_callback_sees_each_generation(problem):
    seen = []
    ga = pg.NSGAII(problem, population_size=20, seed=3)
    ga.run(10_000, callback=lambda archive, population, nfe: seen.append(nfe) or len(seen) < 5)
    assert len(seen) == 5 and seen == sorted(seen), "returning False must stop the run"


def test_problem_describes_itself(problem):
    assert problem.direction == [-1, -1]
    assert problem.variable_types[0] == ("real", 0.0, 1.0)


def test_an_objective_that_drops_a_problem_does_not_deadlock(problem):
    # Python objectives used to be called with the callable registry locked; a callable that
    # dropped a Problem (whose destructor takes that lock) then deadlocked the run.
    def objective(x):
        pg.Problem(1, 1, [pg.Real(0.0, 1.0)], objective_function=lambda y: [y[0]])  # dropped at once
        return zdt1(x)

    p = pg.Problem(6, 2, [pg.Real(0.0, 1.0)] * 6, objective_function=objective)
    ga = pg.NSGAII(p, population_size=10, seed=1)
    ga.run(200)
    assert ga.nfe == 200


def test_import_does_not_load_the_dashboard():
    code = "import sys, puggles; print('puggles_dashboard' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def has_dashboard():
    try:
        import puggles_dashboard  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(has_dashboard(), reason="the dashboard add-on is installed")
@pytest.mark.parametrize("name", ["Dashboard", "show", "load", "reference_front"])
def test_without_the_add_on_its_names_explain_how_to_get_it(name):
    with pytest.raises(ImportError, match=r'pip install "puggles\[dashboard\]"'):
        getattr(pg, name)
    with pytest.raises(AttributeError):
        pg.not_a_thing  # noqa: B018


@pytest.mark.skipif(has_dashboard(), reason="the dashboard add-on is installed")
def test_without_the_add_on_the_cli_explains_how_to_get_it():
    out = subprocess.run([sys.executable, "-m", "puggles.dashboard", "run.pgrun.json"], capture_output=True, text=True)
    assert out.returncode != 0 and 'pip install "puggles[dashboard]"' in out.stderr


# -- features from 0.2.0, kept through the 0.3.0 merge ----------------------------------------

def test_permutation_encoding_keeps_permutations():
    pos = [0.0, 9.0, 3.0, 7.0, 1.0, 5.0, 8.0, 2.0]

    def tour(x):
        return [sum(abs(pos[int(a)] - pos[int(b)]) for a, b in zip(x, x[1:]))]

    problem = pg.Problem(8, 1, [pg.Integer(0, 7)] * 8, tour, permutation=True)
    assert problem.permutation
    ga = pg.NSGAII(problem, population_size=40, seed=5)
    ga.run(6000)
    for s in ga.get_population():
        assert sorted(int(v) for v in s.variables) == list(range(8))


def test_checkpoint_resumes_where_it_left_off(problem):
    ga = pg.NSGAII(problem, population_size=20, seed=1)
    ga.run(1_000)
    state = ga.save_state()
    resumed = pg.NSGAII(problem, population_size=20, seed=1)
    resumed.load_state(state)
    resumed.run(2_000)
    assert resumed.nfe == 2_000


def test_metrics_and_hypervolume_stop(problem):
    ga = pg.NSGAII(problem, population_size=30, seed=2)
    generations = ga.run_until_hv_converged(20_000, (11.0, 11.0), patience=10)
    assert generations > 0 and ga.nfe <= 20_000
    front = [s.objectives for s in ga.get_archive()]
    assert ga.archive_hypervolume((11.0, 11.0)) == pytest.approx(pg.hypervolume_2d(front, (11.0, 11.0)))
    assert pg.spacing(front) >= 0 and pg.igd(front, front) == 0
    with pytest.raises(ValueError, match="one value per objective"):
        ga.archive_hypervolume((11.0, 11.0, 11.0))


def test_benchmarks_and_metrics_match_pymoo():
    np = pytest.importorskip("numpy")
    pytest.importorskip("pymoo")
    from pymoo.indicators.hv import HV
    from pymoo.indicators.igd_plus import IGDPlus
    from pymoo.problems import get_problem

    rng = np.random.default_rng(4)
    for name in ["zdt1", "zdt2", "zdt3", "zdt4", "zdt6"]:
        theirs = get_problem(name)
        X = theirs.xl + rng.random((50, theirs.n_var)) * (theirs.xu - theirs.xl)
        assert np.array([getattr(pg, name)(list(x)) for x in X]) == pytest.approx(theirs.evaluate(X), rel=1e-12)
    for number in range(1, 8):
        for m in (2, 3, 5):
            theirs = get_problem(f"dtlz{number}", n_var=m + 9, n_obj=m)
            X = rng.random((50, m + 9))
            ours = np.array([getattr(pg, f"dtlz{number}")(list(x), m) for x in X])
            assert ours == pytest.approx(theirs.evaluate(X), rel=1e-9, abs=1e-12), (number, m)
    for m in (3, 4, 5):
        front, target = rng.random((60, m)), 0.8 * rng.random((60, m))
        reference = np.full(m, 0.9)  # some points lie beyond it
        assert pg.hypervolume(front, reference) == pytest.approx(HV(ref_point=reference)(front), rel=1e-10)
        assert pg.igd_plus(front, target) == pytest.approx(IGDPlus(target)(front), rel=1e-12)


def test_benchmark_problems():
    for name in [f"dtlz{i}" for i in range(1, 8)]:
        ga = pg.NSGAIII(pg.create_benchmark_problem(name, 8, 4, [(0.0, 1.0)] * 8), divisions=4, seed=1)
        ga.run(500)
        assert len(ga.get_archive()[0].objectives) == 4
    assert pg.create_benchmark_problem("zdt4", 3, 2, [(0.0, 1.0)] + [(-5.0, 5.0)] * 2)
    for name, n, m in [("dtlz2", 3, 4), ("dtlz2", 3, 1), ("zdt1", 5, 3), ("zdt1", 1, 2), ("xyz_objective", 2, 2)]:
        with pytest.raises(ValueError, match=name):
            pg.create_benchmark_problem(name, n, m, [(0.0, 1.0)] * n)
    with pytest.raises(ValueError, match="at least 3 variables"):
        pg.dtlz1([0.5, 0.5])


def test_type_stubs_cover_the_module():
    stub = pathlib.Path(pg.__file__).with_name("_puggles.pyi").read_text()
    listed = {n.name: n for n in ast.parse(stub).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    for name, value in vars(pg._puggles).items():
        if name.startswith("_"):
            continue
        assert name in listed, f"{name} is missing from _puggles.pyi"
        members = {getattr(n, "name", None) or getattr(getattr(n, "target", None), "id", None)
                   for n in getattr(listed[name], "body", [])}
        missing = {m for m in vars(value) if not m.startswith("_")} - members if isinstance(value, type) else set()
        assert not missing, f"{name}: {missing} missing from _puggles.pyi"


def test_island_model_and_nsga3_batch_objective():
    problem = pg.create_benchmark_problem("dtlz2", 4, 3, [(0.0, 1.0)] * 4)
    front = pg.run_island_model(problem, islands=3, population_size=20, max_nfe_per_island=1_000, seed=0)
    assert front

    def batch(population):
        return [zdt1(x) for x in population]

    p = pg.Problem(6, 2, [pg.Real(0.0, 1.0)] * 6, batch_objective_function=batch)
    ga = pg.NSGAIII(p, divisions=6, seed=3)
    ga.run(600)
    assert ga.nfe == 600 and ga.get_archive()


# -- fast evaluation paths -------------------------------------------------------------------

def test_batch_numpy_matches_the_list_batch():
    np = pytest.importorskip("numpy")

    def as_lists(pop):
        return [zdt1(x) for x in pop]

    def as_array(pop):
        assert isinstance(pop, np.ndarray) and pop.shape[1] == 6
        g = 1 + 9 * pop[:, 1:].sum(1) / 5
        return np.column_stack([pop[:, 0], g * (1 - (pop[:, 0] / g) ** 0.5)])

    fronts = []
    for kw in ({"batch_objective_function": as_lists},
               {"batch_objective_function": as_array, "batch_numpy": True}):
        p = pg.Problem(6, 2, [pg.Real(0.0, 1.0)] * 6, direction=[-1, -1], **kw)
        ga = pg.NSGAII(p, population_size=24, seed=4)
        ga.run(1_500)
        fronts.append(sorted(tuple(round(v, 9) for v in s.objectives) for s in ga.get_archive()))
    assert fronts[0] == fronts[1]


def test_cfunc_objective_runs_gil_free_and_rejects_bad_signatures():
    nb = pytest.importorskip("numba")
    np = pytest.importorskip("numpy")
    weights = np.ascontiguousarray(np.arange(1.0, 7.0))

    @nb.cfunc("void(CPointer(float64), int64, CPointer(float64), int64, voidptr)")
    def weighted(x, n, out, m, data):
        w = nb.carray(data, (n,), dtype=np.float64)
        out[0] = 0.0
        for i in range(n):
            out[0] += w[i] * x[i]

    p = pg.Problem(6, 1, [pg.Real(0.0, 1.0)] * 6, objective_cfunc=weighted, cfunc_data=weights)
    ga = pg.NSGAII(p, population_size=30, execution_mode="multithreaded", seed=1)
    ga.run(3_000)
    best = min(ga.get_archive(), key=lambda s: s.objectives[0])
    assert best.objectives[0] == pytest.approx(float(weights @ np.array(best.variables)))
    assert best.objectives[0] < 0.5  # minimum is 0 at x = 0

    @nb.cfunc("void(CPointer(float32), int64, CPointer(float64), int64, voidptr)")
    def wrong(x, n, out, m, data):
        out[0] = x[0]

    with pytest.raises(TypeError):
        pg.Problem(6, 1, [pg.Real(0.0, 1.0)] * 6, objective_cfunc=wrong)


def test_jit_compiles_a_python_objective_gil_free():
    pytest.importorskip("numba")

    def zdt1(x):
        g = 1.0 + 9.0 / (len(x) - 1) * x[1:].sum()
        return x[0], g * (1.0 - (x[0] / g) ** 0.5)

    fronts = []
    for kw in ({"objective_function": lambda x: list(zdt1(__import__("numpy").array(x)))},
               {"objective_cfunc": pg.jit(zdt1)}):
        p = pg.Problem(6, 2, [pg.Real(0.0, 1.0)] * 6, direction=[-1, -1], **kw)
        ga = pg.NSGAII(p, population_size=24, seed=4)
        ga.run(1_500)
        fronts.append(sorted(tuple(round(v, 9) for v in s.objectives) for s in ga.get_archive()))
    assert fronts[0] == fronts[1]


_GPU_HEADER = """
@group(0) @binding(0) var<storage, read> solutions: array<f32>;
@group(0) @binding(1) var<storage, read_write> objectives: array<f32>;
struct Params { solution_length: u32, num_objectives: u32, pop_size: u32 }
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> data: array<f32>;
"""


def test_gpu_problem_map_reduce_over_numpy_data():
    np = pytest.importorskip("numpy")
    n, blocks = 300, 7
    data = (np.arange(n) % 7) * 0.25  # float64: converted to float32 on upload
    shader = _GPU_HEADER + """
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let n = params.solution_length;
    let lo = wid.x * n / 7u;
    let hi = (wid.x + 1u) * n / 7u;
    for (var p: u32 = lid; p < params.pop_size; p = p + 64u) {
        var f: f32 = 0.0;
        for (var i: u32 = lo; i < hi; i = i + 1u) { f = f + solutions[p * n + i] * data[i]; }
        objectives[wid.x * params.pop_size + p] = f;
    }
}"""
    try:
        p = pg.GpuProblem(n, 1, [pg.Real(0.0, 1.0)] * n, shader, direction=[-1],
                          data=data, partial_blocks=blocks, finish=lambda sums: [sums[0]])
    except RuntimeError as e:
        if "no GPU adapter" not in str(e):
            raise
        pytest.skip(str(e))
    ga = pg.NSGAII(p, population_size=40, execution_mode="gpu", seed=3)
    ga.run(400)
    for s in ga.get_archive():
        assert s.objectives[0] == pytest.approx(float(data @ np.array(s.variables)), abs=1e-2)


def test_gpu_problem_failure_is_a_runtime_error():
    # No GPU (CI), or a GPU that rejects the shader: either way an ordinary exception.
    with pytest.raises(RuntimeError, match="no GPU adapter|invalid GPU shader"):
        pg.GpuProblem(1, 1, [pg.Real(0.0, 1.0)], _GPU_HEADER + "not a shader")


def test_bad_problem_configuration_raises_instead_of_aborting():
    reals = [pg.Real(0.0, 1.0)] * 3
    kw = dict(number_of_objectives=2, objective_function=zdt1, direction=[-1, -1])
    # solution_length disagrees with the gene types
    with pytest.raises(ValueError):
        pg.Problem(solution_length=5, solution_data_types=reals, **kw)
    # bounds without operands (half a constraint configuration)
    with pytest.raises(ValueError):
        pg.Problem(solution_length=3, solution_data_types=reals, objective_constraints=[1.0, None], **kw)
    # constraint list the wrong length
    with pytest.raises(ValueError):
        pg.Problem(
            solution_length=3, solution_data_types=reals,
            objective_constraints=[1.0], constraint_operands=["<"], **kw,
        )


# -- 0.5.0: closures, returned constraints, ask/tell -----------------------------------------

REALS = [pg.Real(0.0, 1.0)] * 6
ALGORITHMS = [pg.NSGAII, pg.NSGAIII]


def everything(ga):
    return [(s.variables, s.objectives, s.returned_constraints, s.feasible) for s in ga.get_archive() + ga.get_population()]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("kind", ["objective_function", "batch_objective_function"])
def test_the_objectives_own_exception_is_raised(algorithm, kind):
    calls = []

    def fails(x):
        calls.append(1)
        if len(calls) > 3:
            raise ZeroDivisionError("from the objective")
        return zdt1(x) if kind == "objective_function" else [zdt1(v) for v in x]

    ga = algorithm(pg.Problem(6, 2, REALS, **{kind: fails}), population_size=20, seed=1)
    with pytest.raises(ZeroDivisionError, match="from the objective"):
        ga.run(1_000)
    assert ga.get_archive() == [] and ga.nfe == 0


def test_wrong_output_shapes_are_reported():
    for kw in ({"objective_function": lambda x: [x[0]]}, {"batch_objective_function": lambda X: [[1.0, 2.0]]}):
        with pytest.raises(ValueError, match="objective_function returned 1"):
            pg.NSGAII(pg.Problem(6, 2, REALS, **kw), population_size=20).run(100)
    with pytest.raises(TypeError, match="must return a list of floats"):
        pg.NSGAII(pg.Problem(6, 1, REALS, lambda x: "no"), population_size=20).run(100)


def test_different_problems_run_in_different_threads():
    # The objectives used to live in process-wide slots, so concurrent runs mixed them up.
    from concurrent.futures import ThreadPoolExecutor

    def best(target):
        p = pg.Problem(6, 1, REALS, lambda x: [sum((v - target) ** 2 for v in x)])
        ga = pg.NSGAII(p, population_size=30, seed=1)
        ga.run(6_000)
        return ga.get_archive()[0].variables

    targets = [0.1, 0.35, 0.6, 0.85]
    with ThreadPoolExecutor(4) as pool:
        for target, x in zip(targets, pool.map(best, targets)):
            assert x == pytest.approx([target] * 6, abs=0.05)


def constraint(x):
    return 0.3 - x[0]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_returned_constraints_agree_across_evaluation_paths(algorithm):
    np = pytest.importorskip("numpy")

    def by_numpy(X):
        return np.array([zdt1(list(x)) + [constraint(x)] for x in X])

    problems = [
        dict(objective_function=lambda x: zdt1(x) + [constraint(x)]),
        dict(batch_objective_function=lambda X: [zdt1(x) + [constraint(x)] for x in X]),
        dict(batch_objective_function=by_numpy, batch_numpy=True),
    ]
    results = []
    for kw in problems:
        p = pg.Problem(6, 2, REALS, number_of_constraints=1, **kw)
        assert p.number_of_constraints == 1
        ga = algorithm(p, population_size=24, seed=4)
        ga.run(1_510)
        results.append(everything(ga))
    assert results[0] == results[1] == results[2]
    for s in ga.get_archive():
        assert s.feasible and s.variables[0] >= 0.3 and s.returned_constraints == [constraint(s.variables)]


def test_returned_constraints_with_numba():
    pytest.importorskip("numba")
    np = pytest.importorskip("numpy")

    def f(x):
        return x[0], 1.0 - x[0] + x[1:].sum(), 0.3 - x[0]

    fronts = []
    for kw in (dict(objective_function=lambda x: [float(v) for v in f(np.array(x))]), dict(objective_cfunc=pg.jit(f))):
        ga = pg.NSGAII(pg.Problem(6, 2, REALS, number_of_constraints=1, **kw), population_size=24, seed=4)
        ga.run(1_500)
        assert min(s.variables[0] for s in ga.get_archive()) >= 0.3
        fronts.append(sorted(tuple(round(v, 9) for v in s.objectives) for s in ga.get_archive()))
    assert fronts[0] == fronts[1]


def test_returned_constraints_on_the_gpu():
    shader = _GPU_HEADER.replace("@group(0) @binding(3) var<storage, read> data: array<f32>;", "") + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.pop_size) { return; }
    let x = solutions[id.x * params.solution_length];
    objectives[id.x * params.num_objectives] = x;
    objectives[id.x * params.num_objectives + 1u] = 0.25 - x;
}"""
    try:
        p = pg.GpuProblem(6, 1, REALS, shader, number_of_constraints=1)
    except RuntimeError as e:
        if "no GPU adapter" not in str(e):
            raise
        pytest.skip(str(e))
    ga = pg.NSGAII(p, population_size=40, execution_mode="gpu", seed=3)
    ga.run(2_000)
    best = min(ga.get_archive(), key=lambda s: s.objectives[0])
    assert best.feasible and best.objectives[0] == pytest.approx(0.25, abs=5e-3)
    assert best.returned_constraints[0] == pytest.approx(0.25 - best.variables[0], abs=1e-6)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_ask_tell_matches_run(algorithm):
    np = pytest.importorskip("numpy")
    f = lambda x: zdt1(x) + [constraint(x)]  # noqa: E731
    ran = algorithm(pg.Problem(6, 2, REALS, f, number_of_constraints=1), population_size=24, seed=4)
    ran.run(1_510)

    told = algorithm(pg.Problem(6, 2, REALS, number_of_constraints=1), population_size=24, seed=4)
    while told.nfe < 1_510:
        X = told.ask(1_510 - told.nfe)
        assert X.shape[1] == 6 and X.dtype == np.float64 and (told.ask() == X).all()
        told.tell(np.array([f(x) for x in X.tolist()]))
    assert told.nfe == 1_510 and everything(told) == everything(ran)


def test_tell_checks_its_input_and_resumes_checkpoints():
    pytest.importorskip("numpy")
    problem = pg.Problem(6, 1, REALS)
    with pytest.raises(ValueError, match="no objective"):
        pg.NSGAII(problem, population_size=10).run(100)

    ga = pg.NSGAII(problem, population_size=10, seed=1)
    with pytest.raises(ValueError, match="without a pending ask"):
        ga.ask(), ga.tell([0.0] * 10), ga.tell([0.0] * 10)
    X = ga.ask()
    for wrong in ([0.0] * 9, [[0.0, 1.0]] * 10, 3.0):
        with pytest.raises(ValueError):
            ga.tell(wrong)
    ga.tell([float(x.sum()) for x in X])  # a flat list is fine for one output
    assert ga.nfe == 20

    resumed = pg.NSGAII(problem, population_size=10, seed=2)
    resumed.load_state(ga.save_state())
    resumed.tell(resumed.ask().sum(axis=1))
    assert resumed.nfe == 30


def test_nsga3_takes_operator_settings_and_modes_are_checked(problem):
    fronts = []
    for config in (None, pg.CrossoverConfig(real_crossover="blend")):
        ga = pg.NSGAIII(problem, population_size=24, seed=1, crossover_config=config,
                        mutation_config=pg.MutationConfig(real_mutation="gaussian"))
        ga.run(500)
        fronts.append(front(ga))
    assert fronts[0] != fronts[1]
    for algorithm in ALGORITHMS:
        with pytest.raises(ValueError, match="unknown execution_mode"):
            algorithm(problem, execution_mode="quantum")


# -- ScanProblem -----------------------------------------------------------------------------

def scan_table(np, rows=9_001, cols=6):
    return np.random.default_rng(3).normal(0.001, 0.02, (rows, cols))


def mean_variance(s, n):
    mean = s[0] / n
    return [-mean, s[1] / n - mean**2]


def test_scan_problem_matches_the_same_objective_in_numpy():
    np = pytest.importorskip("numpy")
    data = scan_table(np)
    p = pg.ScanProblem(data, ["r", "r^2", "|r|", "min(r,0)^2"], lambda s, n: list(s / n), number_of_objectives=4, device="cpu")
    ga = pg.NSGAII(p, population_size=30, seed=1)
    ga.run(90)
    assert p.device.startswith("CPU") and "9001" in repr(p)
    for s in ga.get_population():
        r = data @ (np.array(s.variables) / sum(s.variables))
        expected = [r.mean(), (r**2).mean(), abs(r).mean(), (np.minimum(r, 0) ** 2).mean()]
        assert s.objectives == pytest.approx(expected, rel=1e-11, abs=1e-15)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_scan_problem_constraints_and_seeds(algorithm):
    np = pytest.importorskip("numpy")
    data = scan_table(np)

    def finish(s, n):
        cost, variance = mean_variance(s, n)
        return [cost, variance, variance - 1e-4]  # g: variance at most 1e-4

    runs = []
    for table in (data, np.asfortranarray(data), data.tolist()):  # used in place, or converted
        p = pg.ScanProblem(table, ["r", "r^2"], finish, 2, number_of_constraints=1, device="cpu")
        ga = algorithm(p, population_size=24, seed=5)
        ga.run(1_000)
        runs.append(everything(ga))
        assert all(s.feasible and s.objectives[1] <= 1e-4 for s in ga.get_archive())
    assert runs[0] == runs[1] == runs[2]


def test_scan_problem_reports_mistakes():
    np = pytest.importorskip("numpy")
    data = scan_table(np, 50)
    make = lambda d=data, sums=("r", "r^2"), f=mean_variance, m=2, **kw: pg.ScanProblem(d, list(sums), f, m, **kw)  # noqa: E731
    for bad, match in [
        (lambda: make(sums=["r^3"]), "unknown sum"),
        (lambda: make(d=data[0]), "2-D"),
        (lambda: make(d=np.where(data == data[7, 2], np.nan, data)), "row 7, column 2"),
        (lambda: make(device="tpu"), "unknown device"),
        (lambda: pg.NSGAII(make(m=3), population_size=10).run(10), r"must return 3 array"),
        (lambda: pg.NSGAII(make(f=lambda s, n: s.T), population_size=10).run(10), r"got shape \[10, 2\]"),
    ]:
        with pytest.raises(ValueError, match=match):
            bad()
    with pytest.raises(KeyError):
        pg.NSGAII(make(f=lambda s, n: {}["missing"]), population_size=10).run(10)
    one = make(sums=["|r|"], f=lambda s, n: s[0] / n, m=1)  # one output may be a flat array
    pg.NSGAII(one, population_size=10).run(20)


def test_scan_problem_on_the_gpu_matches_the_cpu():
    np = pytest.importorskip("numpy")
    data = scan_table(np, 20_000)
    try:
        gpu = pg.ScanProblem(data, ["r", "r^2"], mean_variance, 2, device="gpu")
    except RuntimeError as e:
        if "no GPU adapter" not in str(e):
            raise
        pytest.skip(str(e))
    assert not gpu.device.startswith("CPU")
    ga = pg.NSGAII(gpu, population_size=30, seed=1)
    ga.run(300)
    for s in ga.get_archive():
        r = data @ (np.array(s.variables) / sum(s.variables))
        assert s.objectives == pytest.approx([-r.mean(), r.var()], abs=1e-7)


# -- starting solutions, fronts as arrays, CMA-ES and pymoo problems --------------------------

@pytest.mark.parametrize("algorithm", [pg.NSGAII, pg.NSGAIII, pg.CMAES])
def test_initial_solutions_and_front_arrays(algorithm):
    np = pytest.importorskip("numpy")
    m = 1 if algorithm is pg.CMAES else 2
    f = lambda x: zdt1(x)[-m:] + [constraint(x)]  # noqa: E731
    problem = pg.Problem(6, m, REALS, f, number_of_constraints=1)
    ga = algorithm(problem, population_size=24, seed=4)
    empty = ga.front()
    assert (empty.X.shape, empty.F.shape, empty.G.shape, len(empty)) == ((0, 6), (0, m), (0, 1), 0)
    ga.run(1_000)
    got, archive = ga.front(), ga.get_archive()
    assert len(got) == len(archive) > 0 and got.X.dtype == np.float64
    assert got.X.tolist() == [s.variables for s in archive]
    assert got.F.tolist() == [s.objectives for s in archive]
    assert got.G.tolist() == [s.returned_constraints for s in archive]

    given = got.X[:5]
    again = algorithm(problem, population_size=24, seed=4, initial=given)
    assert (again.ask()[: len(given)] == given).all()
    again.run(1_000)  # starts over, from the same solutions
    assert again.front().F.min(axis=0)[0] <= got.F[:5].min(axis=0)[0]
    assert algorithm(problem, seed=1, initial=given.tolist()).ask()[0].tolist() == given[0].tolist()

    for wrong in (given[:, :5], given + 5.0, given[0], given * np.nan):
        with pytest.raises(ValueError):
            algorithm(problem, population_size=24, initial=wrong)
    if algorithm is not pg.CMAES:
        with pytest.raises(ValueError, match="24"):
            algorithm(problem, population_size=24, initial=np.zeros((25, 6)))


def test_cma_es():
    np = pytest.importorskip("numpy")

    def rosenbrock(X):
        return (100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2).sum(axis=1, keepdims=True)

    problem = pg.Problem(6, 1, [pg.Real(-2.0, 2.0)] * 6, batch_objective_function=rosenbrock, batch_numpy=True)
    es = pg.CMAES(problem, seed=1)
    seen = []
    es.run(10_000, callback=lambda archive, population, nfe: seen.append((len(archive), nfe)))
    assert es.nfe == 10_000 and es.front().F[0, 0] < 1e-10
    np.testing.assert_allclose(es.front().X[0], 1.0, atol=1e-4)
    assert all(n == 1 for n, _ in seen) and [nfe for _, nfe in seen] == sorted({nfe for _, nfe in seen})

    told = pg.CMAES(problem, seed=1)
    while told.nfe < 10_000:
        told.tell(rosenbrock(told.ask(10_000 - told.nfe)))
    assert (told.front().X == es.front().X).all() and told.restarts == es.restarts

    es.run(10_000, callback=lambda *_: False)
    assert es.nfe < 20  # one generation

    with pytest.raises(ValueError, match="NSGA-II"):
        pg.CMAES(pg.Problem(2, 2, [pg.Real(0.0, 1.0)] * 2, zdt1))
    with pytest.raises(ValueError, match="NSGA-II"):
        pg.CMAES(pg.Problem(2, 1, [pg.Integer(0, 3)] * 2, sum))
    for wrong in ({"sigma": 0.0}, {"sigma": float("nan")}, {"population_size": 2}, {"execution_mode": "quantum"}):
        with pytest.raises(ValueError):
            pg.CMAES(problem, **wrong)


def test_from_pymoo():
    np = pytest.importorskip("numpy")
    pytest.importorskip("pymoo")
    from pymoo.core.problem import ElementwiseProblem, Problem
    from pymoo.core.variable import Real
    from pymoo.problems import get_problem

    class Knapsack(ElementwiseProblem):  # integers
        def __init__(self, **kw):
            super().__init__(n_var=4, n_obj=2, n_ieq_constr=1, xl=[0, 0, 1, 1], xu=5, vtype=int, **kw)

        def _evaluate(self, x, out, *args, **kwargs):
            assert x.dtype.kind == "i"
            out["F"], out["G"] = [-(x @ [3, 5, 2, 7]), x.sum()], [x @ [2, 3, 1, 4] - 20]

    class Picks(Problem):  # bits
        def __init__(self, **kw):
            super().__init__(n_var=8, n_obj=1, vtype=bool, **kw)

        def _evaluate(self, X, out, *args, **kwargs):
            assert X.dtype.kind == "b"
            out["F"] = (~X).sum(axis=1)

    for theirs in (get_problem("zdt1", n_var=8), get_problem("bnh"), get_problem("tnk"), Knapsack()):
        ours = pg.from_pymoo(theirs)
        assert (ours.solution_length, ours.number_of_objectives) == (theirs.n_var, theirs.n_obj)
        ga = pg.NSGAII(ours, population_size=40, seed=1)
        ga.run(2_000)
        got = ga.front()
        assert len(got) > 5 and (got.X >= theirs.xl).all() and (got.X <= theirs.xu).all()
        F, G = theirs.evaluate(got.X.astype(theirs.vtype or float), return_values_of=["F", "G"])
        assert (got.F == F).all() and got.G.shape == G.shape and (got.G == G).all() and (G <= 0).all()

    ga = pg.NSGAII(pg.from_pymoo(Picks()), population_size=20, seed=1)
    ga.run(1_000)
    assert ga.front().F.tolist() == [[0.0]]
    tour = pg.from_pymoo(get_problem("bnh"), permutation=True)
    assert tour.permutation and tour.variable_types[0] == ("integer", 0.0, 1.0)

    class Equal(Problem):
        def __init__(self, **kw):
            super().__init__(**{"n_var": 2, "n_obj": 1, **kw})

    for wrong, says in (
        ({"n_eq_constr": 1, "xl": 0, "xu": 1}, "equality"),
        ({}, "bounds"),
        ({"xl": -np.inf, "xu": np.inf}, "bounds"),
        ({"xl": 0, "xu": 1, "vtype": object}, "vtype"),
        ({"n_var": -1, "vars": {"a": Real(bounds=(0, 1))}}, "vars"),
    ):
        with pytest.raises(ValueError, match=says):
            pg.from_pymoo(Equal(**wrong))
