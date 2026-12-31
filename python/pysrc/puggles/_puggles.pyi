import os
import pathlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

__version__: str

class Real:
    lower_bound: float
    upper_bound: float
    def __init__(self, lower_bound: float, upper_bound: float) -> None: ...

class Integer:
    lower_bound: int
    upper_bound: int
    def __init__(self, lower_bound: int, upper_bound: int) -> None: ...

class BitBinary:
    def __init__(self) -> None: ...

class Solution:
    variables: List[float]
    objectives: List[float]
    constraints: List[float]
    """1.0 or 0.0 per bound in ``objective_constraints``: satisfied or not."""
    returned_constraints: List[float]
    """The ``number_of_constraints`` values the objective returned, feasible when <= 0."""
    evaluated: bool
    feasible: bool
    constraint_violation: int
    constraint_violation_magnitude: float

# callback(archive, population, nfe) -> False to stop early. A dashboard from the optional
# add-on (`pip install "puggles[dashboard]"`) works here too: it offers a native recorder through
# `__puggles_recorder__()`, which `run()` uses instead of calling it from Python each generation.
GenerationCallback = Callable[[List["Solution"], List["Solution"], int], Optional[bool]]

class Problem:
    solution_length: int
    number_of_objectives: int
    number_of_constraints: int
    """Constraint values the objective returns after its objectives, feasible when <= 0."""
    direction: List[int]
    """Per objective: -1 = minimize, 1 = maximize."""
    variable_types: List[Tuple[str, Optional[float], Optional[float]]]
    """Per variable: (kind, lower_bound, upper_bound); kind is "real", "integer" or "binary"."""
    permutation: bool
    """True when the problem uses permutation encoding (``permutation=True``)."""
    def __init__(
        self,
        solution_length: int,
        number_of_objectives: int,
        solution_data_types: List[Union[Real, Integer, BitBinary]],
        objective_function: Optional[Callable[[List[float]], List[float]]] = None,
        direction: Optional[List[int]] = None,
        objective_constraints: Optional[List[Optional[float]]] = None,
        constraint_operands: Optional[List[Optional[str]]] = None,
        batch_objective_function: Optional[
            Callable[[List[List[float]]], List[List[float]]]
        ] = None,
        permutation: bool = False,
        batch_numpy: bool = False,
        objective_cfunc: Optional[Any] = None,
        cfunc_data: Optional[Any] = None,
        number_of_constraints: int = 0,
    ) -> None:
        """Leave every objective out to evaluate solutions yourself with ``ask()`` and
        ``tell()``. With ``number_of_constraints=K`` the objective returns K extra values after
        its objectives, each feasible when <= 0. An exception raised by the objective stops the
        run and is re-raised from it."""

class GpuProblem:
    """
    Optimization problem whose objective function runs on the GPU via a WGSL compute shader.

    Needs a GPU with a Vulkan, Metal or DirectX 12 driver. Raises ``RuntimeError`` when there is
    none, or when the shader is invalid.

    The shader binds, in ``@group(0)``:
      @binding(0)  var<storage, read>        solutions  : array<f32>  # flat input
      @binding(1)  var<storage, read_write>  objectives : array<f32>  # flat output
      @binding(2)  var<uniform>              params     : Params       # { solution_length, num_objectives, pop_size }
      @binding(3)  var<storage, read>        data       : array<f32>  # optional data= array (float32)

    Each invocation (global_invocation_id.x) processes one solution.
    """
    solution_length: int
    number_of_objectives: int
    number_of_constraints: int
    direction: List[int]
    variable_types: List[Tuple[str, Optional[float], Optional[float]]]
    def __init__(
        self,
        solution_length: int,
        number_of_objectives: int,
        solution_data_types: List[Union[Real, Integer, BitBinary]],
        shader_wgsl: str,
        direction: Optional[List[int]] = None,
        data: Optional[Any] = None,
        partial_blocks: Optional[int] = None,
        partials_per_solution: int = 1,
        finish: Optional[Callable[[List[float]], List[float]]] = None,
        number_of_constraints: int = 0,
    ) -> None:
        """``data``: array bound at @binding(3). ``partial_blocks`` + ``finish`` switch on
        map-reduce mode: ``partial_blocks`` workgroups each scan a block of ``data`` and write
        ``partials_per_solution`` sums per solution at
        ``objectives[(block * pop + solution) * partials_per_solution + j]``; ``finish(sums)``
        turns one solution's summed partials into its objectives. The dataset is read once per
        generation instead of once per solution."""
        ...

class ScanProblem:
    """
    Objectives built from sums over the rows of a large table, with no Python in the loop.

    Each row gives a candidate one value, ``r = weights . row``. Pick the sums over all rows you
    need ("r", "r^2", "|r|", "min(r,0)^2") and turn them into objectives::

        def finish(s, n):               # s: one row per sum, one column per candidate
            mean = s[0] / n
            return [-mean, s[1] / n - mean**2]

        problem = puggles.ScanProblem(returns, ["r", "r^2"], finish, number_of_objectives=2)
    """
    solution_length: int
    number_of_objectives: int
    number_of_constraints: int
    direction: List[int]
    variable_types: List[Tuple[str, Optional[float], Optional[float]]]
    device: str
    """Where scans run right now, e.g. "CPU (8 threads)" or the GPU's name."""
    def __init__(
        self,
        data: Any,
        sums: List[str],
        finish: Callable[[Any, int], Any],
        number_of_objectives: int,
        direction: Optional[List[int]] = None,
        number_of_constraints: int = 0,
        normalize: bool = True,
        solution_data_types: Optional[List[Union[Real, Integer, BitBinary]]] = None,
        device: str = "auto",
    ) -> None:
        """``data``: 2-D, one column per variable; a C-ordered float64 array is not copied.
        ``finish(s, n)`` runs once per generation and returns one array per objective, then one
        per constraint. ``normalize`` divides each candidate's weights by their total.
        ``device``: "cpu", "gpu" (float32) or "auto", which moves to the GPU if the run is long
        enough to gain from it. Choose "cpu" or "gpu" for repeatable runs."""

AnyProblem = Union[Problem, GpuProblem, ScanProblem]

class Front:
    """A Pareto front as float64 NumPy arrays, one row per solution."""
    X: Any
    """Variables."""
    F: Any
    """Objectives, as the objective function returned them."""
    G: Any
    """The ``number_of_constraints`` values the objective returned, feasible when <= 0."""
    def __len__(self) -> int: ...

class NSGAII:
    nfe: int
    problem: AnyProblem
    def __init__(
        self,
        problem: AnyProblem,
        population_size: int = 100,
        execution_mode: str = "sequential",
        crossover_config: Optional["CrossoverConfig"] = None,
        mutation_config: Optional["MutationConfig"] = None,
        num_threads: Optional[int] = None,
        seed: Optional[int] = None,
        initial: Optional[Any] = None,
    ) -> None:
        """``initial``: solutions to start from, one row each, e.g. ``earlier.front().X``; the rest
        of the starting population is random."""
    def run(
        self,
        max_nfe: int,
        callback: Optional[GenerationCallback] = None,
    ) -> None:
        """Called as callback(archive, population, nfe) after each generation; return False to stop."""
    def ask(self, max_solutions: Optional[int] = None) -> Any:
        """The next solutions to evaluate yourself, as a ``(P, n)`` float64 array."""
    def tell(self, outputs: Any) -> None:
        """Report a ``(P, objectives + constraints)`` array for the solutions ``ask()`` returned."""
    def get_archive(self) -> List[Solution]: ...
    def front(self) -> Front:
        """The archive as NumPy arrays: ``front().X``, ``.F`` and ``.G``."""
    def get_population(self) -> List[Solution]: ...
    def archive_hypervolume(self, reference: Sequence[float]) -> float:
        """Hypervolume of the last run's archive against a nadir point (one value per objective).

        Computed in minimization space (maximized objectives are negated).
        """
        ...
    def save_state(self) -> str:
        """Serialize the last run (population, archive, nfe) to a JSON string.

        The objective function is not stored. To resume: rebuild the same Problem,
        call load_state(), then run() with the cumulative budget.
        Raises RuntimeError if called before the first run().
        """
        ...
    def load_state(self, state: str) -> None:
        """Restore a checkpoint from save_state(); applied on the next run()."""
        ...
    def run_until_hv_converged(
        self,
        max_nfe: int,
        reference: Sequence[float],
        patience: int = 20,
        epsilon: float = 1e-6,
    ) -> int:
        """Run until the budget is spent or archive hypervolume plateaus.

        Diversity-aware alternative to a fixed budget: hypervolume responds to the front
        filling in, not just extending. It is computed every generation, which gets slow from
        about 7 objectives. Returns the number of generations run.
        """
        ...

class NSGAIII:
    """Reference-point many-objective GA. Prefer over NSGAII for 3+ objectives.
    Takes every kind of problem."""
    nfe: int
    problem: AnyProblem
    def __init__(
        self,
        problem: AnyProblem,
        population_size: int = 0,
        divisions: int = 12,
        execution_mode: str = "sequential",
        seed: Optional[int] = None,
        crossover_config: Optional["CrossoverConfig"] = None,
        mutation_config: Optional["MutationConfig"] = None,
        initial: Optional[Any] = None,
    ) -> None:
        """``initial``: solutions to start from, one row each, e.g. ``earlier.front().X``; the rest
        of the starting population is random."""
    def run(self, max_nfe: int, callback: Optional[GenerationCallback] = None) -> None:
        """Called as callback(archive, population, nfe) after each generation; return False to stop."""
    def ask(self, max_solutions: Optional[int] = None) -> Any:
        """The next solutions to evaluate yourself, as a ``(P, n)`` float64 array."""
    def tell(self, outputs: Any) -> None:
        """Report a ``(P, objectives + constraints)`` array for the solutions ``ask()`` returned."""
    def get_archive(self) -> List[Solution]: ...
    def front(self) -> Front:
        """The archive as NumPy arrays: ``front().X``, ``.F`` and ``.G``."""
    def get_population(self) -> List[Solution]: ...

class CMAES:
    """CMA-ES, for one objective over Real variables. On smooth problems it is far more precise
    than a genetic algorithm. With many local optima, or with integer, binary or permutation
    variables, use NSGAII, which also takes a single objective."""
    nfe: int
    restarts: int
    """How often the search stalled and started again with a doubled population."""
    problem: AnyProblem
    def __init__(
        self,
        problem: AnyProblem,
        sigma: float = 0.3,
        population_size: Optional[int] = None,
        seed: Optional[int] = None,
        initial: Optional[Any] = None,
        execution_mode: str = "sequential",
    ) -> None:
        """``sigma``: initial step size as a fraction of each variable's range. ``initial``:
        solutions to evaluate first; the search starts at the best of them. Raises ValueError for
        a problem it can't solve."""
    def run(self, max_nfe: int, callback: Optional[GenerationCallback] = None) -> None:
        """Called as callback(archive, population, nfe) after each generation; return False to stop."""
    def ask(self, max_solutions: Optional[int] = None) -> Any:
        """The next solutions to evaluate yourself, as a ``(P, n)`` float64 array."""
    def tell(self, outputs: Any) -> None:
        """Report a ``(P, 1 + constraints)`` array for the solutions ``ask()`` returned."""
    def get_archive(self) -> List[Solution]:
        """The best feasible solution so far, or an empty list if there is none."""
    def front(self) -> Front:
        """The best feasible solution as NumPy arrays: ``front().X``, ``.F`` and ``.G``."""
    def get_population(self) -> List[Solution]: ...

class CrossoverConfig:
    real_crossover: str
    integer_crossover: str
    binary_crossover: str
    sbx_probability: float
    sbx_distribution_index: float
    de_probability: float
    de_scaling_factor: float
    blend_alpha: float
    uniform_probability: Optional[float]
    def __init__(
        self,
        real_crossover: str = "sbx",
        integer_crossover: str = "uniform",
        binary_crossover: str = "uniform",
        sbx_probability: Optional[float] = None,
        sbx_distribution_index: Optional[float] = None,
        de_probability: float = 0.9,
        de_scaling_factor: float = 0.8,
        blend_alpha: float = 0.5,
        uniform_probability: Optional[float] = None,
    ) -> None: ...

class MutationConfig:
    real_mutation: str
    integer_mutation: str
    binary_mutation: str
    probability: Optional[float]
    polynomial_distribution_index: float
    gaussian_std_dev: float
    def __init__(
        self,
        real_mutation: str = "polynomial",
        integer_mutation: str = "polynomial",
        binary_mutation: str = "bitflip",
        probability: Optional[float] = None,
        polynomial_distribution_index: float = 20.0,
        gaussian_std_dev: float = 0.1,
    ) -> None: ...

# Benchmark functions
def paraboloid_hyper_5(x: List[float]) -> List[float]: ...
def paraboloid_5(x: List[float]) -> List[float]: ...
def paraboloid_5_loc(x: List[float]) -> List[float]: ...
def simple_objective(x: List[float]) -> List[float]: ...
def xyz_objective(x: List[float]) -> List[float]: ...
def dtlz1(x: List[float], number_of_objectives: int = 3) -> List[float]: ...
def dtlz2(x: List[float], number_of_objectives: int = 3) -> List[float]: ...
def dtlz3(x: List[float], number_of_objectives: int = 3) -> List[float]: ...
def dtlz4(x: List[float], number_of_objectives: int = 3, alpha: float = 100.0) -> List[float]: ...
def dtlz5(x: List[float], number_of_objectives: int = 3) -> List[float]: ...
def dtlz6(x: List[float], number_of_objectives: int = 3) -> List[float]: ...
def dtlz7(x: List[float], number_of_objectives: int = 3) -> List[float]: ...
def zdt1(x: List[float]) -> List[float]: ...
def zdt2(x: List[float]) -> List[float]: ...
def zdt3(x: List[float]) -> List[float]: ...
def zdt4(x: List[float]) -> List[float]: ...
def zdt6(x: List[float]) -> List[float]: ...
def create_benchmark_problem(
    name: str,
    solution_length: int,
    number_of_objectives: int,
    bounds: List[tuple],
    direction: Optional[List[int]] = None,
) -> Problem:
    """A Problem whose objective runs in Rust: "dtlz1"-"dtlz7", "zdt1"-"zdt4", "zdt6",
    "paraboloid_5", "paraboloid_5_loc", "paraboloid_hyper_5", "simple_objective" or
    "xyz_objective". DTLZ and ZDT use bounds (0, 1), except that ZDT4 uses (-5, 5) for all but
    the first variable."""


# ---------------------------------------------------------------------------
# Front-quality metrics. All assume MINIMIZATION — negate maximized objectives.
# ---------------------------------------------------------------------------

def hypervolume(front: List[List[float]], reference: Sequence[float]) -> float:
    """Exact hypervolume for any number of objectives. 100 points take about 2 ms with 5
    objectives and 60 ms with 7."""
    ...

def hypervolume_2d(front: List[List[float]], reference: Tuple[float, float]) -> float:
    """Exact 2-objective hypervolume (dominated area) against a nadir reference point."""
    ...

def igd(front: List[List[float]], reference_set: List[List[float]]) -> float:
    """Inverted generational distance to a reference set. Lower is better."""
    ...

def igd_plus(front: List[List[float]], reference_set: List[List[float]]) -> float:
    """IGD+: like ``igd``, but only counts the objectives in which the front point is worse."""
    ...

def spacing(front: List[List[float]]) -> float:
    """Schott spacing: std-dev of nearest-neighbour distances. Lower is more uniform."""
    ...


# ---------------------------------------------------------------------------
# Island-model parallelism
# ---------------------------------------------------------------------------

def run_island_model(
    problem: Problem,
    islands: int = 4,
    population_size: int = 50,
    max_nfe_per_island: int = 10_000,
    seed: Optional[int] = None,
) -> List[Solution]:
    """Run independent populations in parallel; return the merged Pareto front.

    Requires a native Rust objective (create_benchmark_problem). A Python callable is
    rejected because the GIL would serialize the islands.
    """
    ...

def jit(objective: Callable[[Any], Any]) -> Any:
    """Compile ``objective(x: ndarray) -> tuple/array of floats`` with Numba into a GIL-free
    ``objective_cfunc`` (needs numba). Use as ``Problem(..., objective_cfunc=jit(f))``."""
    ...
