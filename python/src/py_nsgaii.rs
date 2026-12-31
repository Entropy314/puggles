use numpy::PyArray2;
use pyo3::prelude::*;
use puggles::genetic_algorithms_v2::{ExecutionMode, NSGAII};
use puggles::genetic_operators::crossover::{
    ArithmeticCrossover, BlendCrossover, Crossover, CrossoverManager,
    DifferentialEvolutionCrossover, ParentCentricCrossover, SimulatedBinaryCrossover,
    UnimodalDistributionCrossover, UniformCrossover,
};
use puggles::genetic_operators::mutation::{
    BitFlipMutation, GaussianMutation, Mutation, MutationManager, PolynomialMutation,
    UniformMutation,
};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::py_operators::{PyCrossoverConfig, PyMutationConfig};
use crate::py_problem::reraise;
use crate::py_run::{
    ask, config_error, extract_store, front, initial_solutions, parse_mode, run, solutions, tell, PyFront, StoreData,
};
use crate::py_solution::PySolution;

// ---------------------------------------------------------------------------
// PyNSGAII
// ---------------------------------------------------------------------------

#[pyclass(name = "NSGAII")]
pub struct PyNSGAII {
    /// A `Problem` or `GpuProblem`.
    problem: Py<PyAny>,
    population_size: usize,
    execution_mode: ExecutionMode,
    crossover_config: Option<Py<PyCrossoverConfig>>,
    mutation_config: Option<Py<PyMutationConfig>>,
    num_threads: Option<usize>,
    seed: Option<u64>,
    initial: Vec<Vec<f64>>,
    /// The optimizer of the last `run()`, or the one `ask()` and `tell()` are driving. The mutex
    /// is only there because a pyclass must be `Sync`; it is never contended.
    ga: Option<Mutex<NSGAII>>,
    /// Checkpoint for the next optimizer, set by `load_state()`.
    pending_state: Option<puggles::checkpoint::GaState>,
}

impl PyNSGAII {
    /// A fresh optimizer, resumed from the pending checkpoint if there is one.
    fn build(&self, py: Python<'_>, store: &StoreData) -> PyResult<NSGAII> {
        let mut ga = NSGAII::new(Arc::clone(&store.problem), self.population_size, store.mode(self.execution_mode));
        if let Some(seed) = self.seed {
            ga = ga.with_seed(seed);
        }
        ga = ga.with_initial_solutions(self.initial.clone()).map_err(config_error)?;
        if let Some(cfg) = &self.crossover_config {
            ga.crossover_manager = build_crossover_manager(&cfg.borrow(py));
        }
        if let Some(cfg) = &self.mutation_config {
            ga.mutation_manager = build_mutation_manager(&cfg.borrow(py), store.problem.solution_length);
        }
        if let Some(state) = &self.pending_state {
            ga.load_state(state.clone());
        }
        Ok(ga)
    }

    /// Keep `ga` as the current optimizer. Its checkpoint, if it had one, is now used up.
    fn keep(&mut self, ga: NSGAII) {
        self.ga = Some(Mutex::new(ga));
        self.pending_state = None;
    }

    /// Report a mistake in `initial` from the constructor instead of from the first run.
    fn check_initial(&self, py: Python<'_>) -> PyResult<()> {
        if !self.initial.is_empty() {
            self.build(py, &extract_store(py, &self.problem)?)?;
        }
        Ok(())
    }

    fn current(&self) -> Option<MutexGuard<'_, NSGAII>> {
        self.ga.as_ref().map(|ga| ga.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The optimizer that `ask()` and `tell()` drive, created on first use.
    fn live(&mut self, py: Python<'_>) -> PyResult<&mut NSGAII> {
        if self.ga.is_none() || self.pending_state.is_some() {
            let ga = self.build(py, &extract_store(py, &self.problem)?)?;
            self.keep(ga);
        }
        Ok(self.ga.as_mut().expect("just created").get_mut().unwrap_or_else(|e| e.into_inner()))
    }
}

#[pymethods]
impl PyNSGAII {
    /// Create a new NSGA-II optimizer.
    ///
    /// Args:
    ///     problem: The Problem or GpuProblem to optimize.
    ///     population_size: Number of individuals per generation (default 100).
    ///     execution_mode: "sequential", "multithreaded", "gpu", or "auto" (default "sequential").
    ///                     "auto" times a few evaluations and picks the fastest of the others.
    ///                     A Python-callable objective always runs Sequential (the GIL
    ///                     serialises evaluations; parallel would only deadlock).
    ///     crossover_config: Optional CrossoverConfig to customise crossover operators.
    ///     mutation_config: Optional MutationConfig to customise mutation operators.
    ///     num_threads: Optional Rayon thread count (default: all logical CPUs).
    ///     seed: Optional u64 seeding every source of randomness (initial population,
    ///           crossover, mutation, selection). The same seed reproduces a run exactly.
    ///           `None` draws fresh entropy, so runs differ. Note that `multithreaded`
    ///           mode is not deterministic even with a seed, because Rayon interleaves
    ///           evaluations non-deterministically — pair `seed` with "sequential".
    ///     initial: Optional solutions to start from, one row each, such as the front of an earlier
    ///              run. The rest of the starting population is random. Raises ValueError if there
    ///              are too many, or if one isn't valid for the problem.
    #[new]
    #[pyo3(signature = (
        problem,
        population_size = 100,
        execution_mode = "sequential",
        crossover_config = None,
        mutation_config = None,
        num_threads = None,
        seed = None,
        initial = None,
    ))]
    fn new(
        py: Python<'_>,
        problem: Py<PyAny>,
        population_size: usize,
        execution_mode: &str,
        crossover_config: Option<Py<PyCrossoverConfig>>,
        mutation_config: Option<Py<PyMutationConfig>>,
        num_threads: Option<usize>,
        seed: Option<u64>,
        initial: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ga = PyNSGAII {
            problem,
            population_size,
            execution_mode: parse_mode(execution_mode)?,
            crossover_config,
            mutation_config,
            num_threads,
            seed,
            initial: initial_solutions(initial)?,
            ga: None,
            pending_state: None,
        };
        ga.check_initial(py)?;
        Ok(ga)
    }

    /// Run the algorithm for up to `max_nfe` function evaluations.
    ///
    /// Args:
    ///     max_nfe: Maximum number of objective function evaluations.
    ///     callback: Optional callable invoked after each iteration.
    ///               Signature: `(archive, population, nfe) -> bool | None`
    ///               Return `False` to stop early. A `Dashboard` works here and is fastest.
    ///
    /// Every call starts over (from the checkpoint, after `load_state()`). An exception raised by
    /// the objective or the callback stops the run and is re-raised here.
    #[pyo3(signature = (max_nfe, callback = None))]
    fn run(&mut self, py: Python<'_>, max_nfe: usize, callback: Option<Py<PyAny>>) -> PyResult<()> {
        // Apply Rayon thread pool size (best-effort; ignored if already set)
        if let Some(n) = self.num_threads {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
        }

        let store = extract_store(py, &self.problem)?;
        let mut ga = self.build(py, &store)?;
        run(py, &mut ga, &store, max_nfe, callback)?;
        self.keep(ga);
        Ok(())
    }

    /// The next solutions to evaluate yourself, as a `(P, n)` float64 NumPy array: first the
    /// starting population, then each generation's offspring. Evaluate them any way you like,
    /// then pass the results to `tell()`. The `Problem` needs no objective for this.
    ///
    /// ```python
    /// while ga.nfe < 10_000:
    ///     X = ga.ask()
    ///     ga.tell(evaluate(X))
    /// front = ga.get_archive()
    /// ```
    ///
    /// Args:
    ///     max_solutions: At most this many offspring (default: a full population), e.g. to end
    ///                    exactly on a budget. The starting population always comes whole.
    ///
    /// Asking again before `tell()` returns the same solutions. After `run()`, continues from
    /// its result.
    #[pyo3(signature = (max_solutions = None))]
    fn ask<'py>(&mut self, py: Python<'py>, max_solutions: Option<usize>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        ask(py, self.live(py)?, max_solutions)
    }

    /// Report the results for the solutions `ask()` returned and complete the generation.
    ///
    /// Args:
    ///     outputs: One row per solution, in the same order: its objectives, then its
    ///              `number_of_constraints` constraint values. A flat list works for one output.
    ///
    /// Raises ValueError, storing nothing, if the shape is wrong.
    fn tell(&mut self, outputs: Bound<'_, PyAny>) -> PyResult<()> {
        let ga = self.live(outputs.py())?;
        let width = ga.problem.number_of_outputs();
        tell(ga, &outputs, width)
    }

    /// The Pareto-optimal archive, from the last `run()` or `tell()`.
    fn get_archive(&self) -> Vec<PySolution> {
        self.current().map_or(Vec::new(), |ga| solutions(ga.get_archive()))
    }

    /// The Pareto-optimal archive as NumPy arrays: `front().X` holds the variables, `.F` the
    /// objectives and `.G` the returned constraint values, one row per solution.
    fn front(&self, py: Python<'_>) -> PyResult<PyFront> {
        let store = extract_store(py, &self.problem)?;
        let ga = self.current();
        front(py, &store.problem, ga.as_ref().map_or(&[], |ga| ga.get_archive()))
    }

    /// The population, from the last `run()` or `tell()`.
    fn get_population(&self) -> Vec<PySolution> {
        self.current().map_or(Vec::new(), |ga| solutions(&ga.population))
    }

    /// Function evaluations spent by the last `run()`, or told so far.
    #[getter]
    fn nfe(&self) -> usize {
        self.current().map_or(0, |ga| ga.get_nfe())
    }

    /// The problem this optimizer was created with.
    #[getter]
    fn problem(&self, py: Python<'_>) -> Py<PyAny> {
        self.problem.clone_ref(py)
    }

    /// Hypervolume of the last run's archive against `reference`, a nadir point with one value
    /// per objective.
    ///
    /// Computed in minimization space: maximized objectives are negated first, so the value is
    /// comparable across runs regardless of `direction`.
    fn archive_hypervolume(&self, py: Python<'_>, reference: Vec<f64>) -> PyResult<f64> {
        check_reference(&extract_store(py, &self.problem)?, &reference)?;
        Ok(self.current().map_or(0.0, |ga| ga.archive_hypervolume(&reference)))
    }

    /// Serialize the current population, archive, and evaluation count to a JSON string.
    ///
    /// The objective function is *not* stored (it is a Python callable), so resume by building
    /// the same Problem, then calling `load_state()` before `run()`.
    ///
    /// Raises RuntimeError if called before the first `run()` or `ask()`.
    fn save_state(&self) -> PyResult<String> {
        let ga = self.current().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("no state to save — call run() first")
        })?;
        serde_json::to_string(&ga.save_state())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Restore a checkpoint produced by `save_state()`. The next `run(max_nfe)` resumes from
    /// the restored evaluation count, so pass the *cumulative* budget.
    fn load_state(&mut self, state: &str) -> PyResult<()> {
        let parsed: puggles::checkpoint::GaState = serde_json::from_str(state)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("invalid checkpoint: {e}")))?;
        self.pending_state = Some(parsed);
        Ok(())
    }

    /// Run until the evaluation budget is spent or the archive's hypervolume plateaus.
    ///
    /// Unlike a per-objective-best plateau, hypervolume also responds to the front filling in. It
    /// is computed every generation, which gets slow from about 7 objectives. Returns the
    /// generation count.
    ///
    /// Args:
    ///     max_nfe: Evaluation budget.
    ///     reference: Nadir point (one float per objective), worse than every expected front point.
    ///     patience: Generations without improvement before stopping.
    ///     epsilon: Minimum hypervolume gain that counts as improvement.
    #[pyo3(signature = (max_nfe, reference, patience = 20, epsilon = 1e-6))]
    fn run_until_hv_converged(
        &mut self,
        py: Python<'_>,
        max_nfe: usize,
        reference: Vec<f64>,
        patience: usize,
        epsilon: f64,
    ) -> PyResult<usize> {
        let store = extract_store(py, &self.problem)?;
        check_reference(&store, &reference)?;
        let mut ga = self.build(py, &store)?;
        let mut converge =
            || reraise(|| ga.run_until_hv_converged(max_nfe, patience, epsilon, &reference));
        let generations = if store.needs_gil { converge()? } else { py.detach(converge)? };
        self.keep(ga);
        Ok(generations)
    }

    fn __repr__(&self) -> String {
        format!(
            "NSGAII(population_size={}, execution_mode={:?}, nfe={})",
            self.population_size, self.execution_mode, self.nfe()
        )
    }
}

fn check_reference(store: &StoreData, reference: &[f64]) -> PyResult<()> {
    let m = store.problem.number_of_objectives;
    if reference.len() != m {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "reference needs one value per objective ({m}), got {}",
            reference.len()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Config → manager builder helpers
// ---------------------------------------------------------------------------

/// `uniform_probability` is the per-gene *swap* probability — 1.0 swaps every gene, which
/// merely exchanges the parents. Defaults to the textbook 0.5.
pub(crate) fn build_crossover_manager(cfg: &PyCrossoverConfig) -> CrossoverManager {
    let mut mgr = CrossoverManager::new();

    let real: Box<dyn Crossover + Send> = match cfg.real_crossover.as_str() {
        "de" => Box::new(DifferentialEvolutionCrossover::new(
            Some(cfg.de_probability),
            Some(cfg.de_scaling_factor),
        )),
        "blend" => Box::new(BlendCrossover {
            probability: cfg.sbx_probability,
            alpha: cfg.blend_alpha,
        }),
        "pcx" => Box::new(ParentCentricCrossover {
            nparents: 2,
            noffspring: 2,
            eta: 0.1,
            zeta: 0.1,
        }),
        "undx" => Box::new(UnimodalDistributionCrossover {
            probability: cfg.sbx_probability,
            distribution_index: cfg.sbx_distribution_index,
            nparents: 2,
            zeta: 0.5,
            eta: 0.35,
        }),
        _ => Box::new(SimulatedBinaryCrossover::new(
            Some(cfg.sbx_probability),
            Some(cfg.sbx_distribution_index),
        )),
    };

    let swap = cfg.uniform_probability.unwrap_or(0.5);
    let integer: Box<dyn Crossover + Send> = match cfg.integer_crossover.as_str() {
        "arithmetic" => Box::new(ArithmeticCrossover { probability: swap }),
        _ => Box::new(UniformCrossover { probability: swap }),
    };

    let binary: Box<dyn Crossover + Send> = Box::new(UniformCrossover { probability: swap });

    mgr.set_default_real_crossover(real);
    mgr.set_default_integer_crossover(integer);
    mgr.set_default_binary_crossover(binary);
    mgr
}

/// Build a manager from a Python config. Starts from `MutationManager::new(n)` (the correct
/// NSGA-II defaults) and overrides only what the config explicitly names — `probability = None`
/// keeps the conventional 1/n rate rather than mutating every gene.
pub(crate) fn build_mutation_manager(cfg: &PyMutationConfig, n: usize) -> MutationManager {
    let mut mgr = MutationManager::new(n);
    let rate = cfg.probability.unwrap_or(1.0 / n.max(1) as f64);

    let real: Arc<dyn Mutation> = match cfg.real_mutation.as_str() {
        "gaussian" => Arc::new(GaussianMutation::new(Some(rate), Some(cfg.gaussian_std_dev))),
        "uniform" => Arc::new(UniformMutation { probability: rate }),
        _ => Arc::new(PolynomialMutation::new(
            Some(rate),
            Some(cfg.polynomial_distribution_index),
        )),
    };

    let integer: Arc<dyn Mutation> = match cfg.integer_mutation.as_str() {
        "uniform" => Arc::new(UniformMutation { probability: rate }),
        _ => Arc::new(PolynomialMutation::new(
            Some(rate),
            Some(cfg.polynomial_distribution_index),
        )),
    };

    mgr.set_default_real_mutation(real);
    mgr.set_default_integer_mutation(integer);
    mgr.set_default_binary_mutation(Arc::new(BitFlipMutation { probability: rate }));
    mgr
}
