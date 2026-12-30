use numpy::PyArray2;
use pyo3::prelude::*;
use puggles::genetic_algorithms_v2::ExecutionMode;
use puggles::nsga3::NSGAIII;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::py_nsgaii::{build_crossover_manager, build_mutation_manager};
use crate::py_operators::{PyCrossoverConfig, PyMutationConfig};
use crate::py_run::{ask, extract_store, parse_mode, run, solutions, tell, StoreData};
use crate::py_solution::PySolution;

/// NSGA-III — reference-point many-objective GA. Preferred over NSGA-II for 3+ objectives,
/// where crowding distance diversifies poorly.
#[pyclass(name = "NSGAIII")]
pub struct PyNSGAIII {
    problem: Py<PyAny>,
    population_size: usize,
    divisions: usize,
    execution_mode: ExecutionMode,
    crossover_config: Option<Py<PyCrossoverConfig>>,
    mutation_config: Option<Py<PyMutationConfig>>,
    seed: Option<u64>,
    /// See `PyNSGAII::ga`.
    ga: Option<Mutex<NSGAIII>>,
}

impl PyNSGAIII {
    fn build(&self, py: Python<'_>, store: &StoreData) -> NSGAIII {
        let mode = store.mode(self.execution_mode);
        let mut ga = NSGAIII::new(Arc::clone(&store.problem), self.population_size, self.divisions, mode);
        if let Some(seed) = self.seed {
            ga = ga.with_seed(seed);
        }
        if let Some(cfg) = &self.crossover_config {
            ga.crossover_manager = build_crossover_manager(&cfg.borrow(py));
        }
        if let Some(cfg) = &self.mutation_config {
            ga.mutation_manager = build_mutation_manager(&cfg.borrow(py), store.problem.solution_length);
        }
        ga
    }

    fn current(&self) -> Option<MutexGuard<'_, NSGAIII>> {
        self.ga.as_ref().map(|ga| ga.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The optimizer that `ask()` and `tell()` drive, created on first use.
    fn live(&mut self, py: Python<'_>) -> PyResult<&mut NSGAIII> {
        if self.ga.is_none() {
            self.ga = Some(Mutex::new(self.build(py, &extract_store(py, &self.problem)?)));
        }
        Ok(self.ga.as_mut().expect("just created").get_mut().unwrap_or_else(|e| e.into_inner()))
    }
}

#[pymethods]
impl PyNSGAIII {
    /// Create an NSGA-III optimizer.
    ///
    /// Args:
    ///     problem: The Problem to optimize. Batch objectives are supported.
    ///     population_size: Individuals per generation. 0 derives it from the reference-point count.
    ///     divisions: Reference-point density (e.g. 12 for 3 objectives → 91 points).
    ///     execution_mode: "sequential", "multithreaded", or "gpu" (default "sequential"). A
    ///                     Python-callable objective always runs Sequential (GIL).
    ///     seed: Optional u64 seeding every source of randomness, so the same seed reproduces
    ///           a run exactly. `None` draws fresh entropy. Pair it with "sequential" —
    ///           "multithreaded" is not deterministic even when seeded.
    ///     crossover_config: Optional CrossoverConfig to customise crossover operators.
    ///     mutation_config: Optional MutationConfig to customise mutation operators.
    #[new]
    #[pyo3(signature = (
        problem,
        population_size = 0,
        divisions = 12,
        execution_mode = "sequential",
        seed = None,
        crossover_config = None,
        mutation_config = None,
    ))]
    fn new(
        problem: Py<PyAny>,
        population_size: usize,
        divisions: usize,
        execution_mode: &str,
        seed: Option<u64>,
        crossover_config: Option<Py<PyCrossoverConfig>>,
        mutation_config: Option<Py<PyMutationConfig>>,
    ) -> PyResult<Self> {
        let execution_mode = parse_mode(execution_mode)?;
        Ok(PyNSGAIII {
            problem,
            population_size,
            divisions,
            execution_mode,
            crossover_config,
            mutation_config,
            seed,
            ga: None,
        })
    }

    /// Run for up to `max_nfe` objective evaluations.
    ///
    /// Args:
    ///     max_nfe: Maximum number of objective function evaluations.
    ///     callback: Optional callable invoked after each generation.
    ///               Signature: `(archive, population, nfe) -> bool | None`
    ///               Return `False` to stop early. A `Dashboard` works here and is fastest.
    ///
    /// Every call starts over. An exception raised by the objective or the callback stops the run
    /// and is re-raised here.
    #[pyo3(signature = (max_nfe, callback = None))]
    fn run(&mut self, py: Python<'_>, max_nfe: usize, callback: Option<Py<PyAny>>) -> PyResult<()> {
        let store = extract_store(py, &self.problem)?;
        let mut ga = self.build(py, &store);
        run(py, &mut ga, &store, max_nfe, callback)?;
        self.ga = Some(Mutex::new(ga));
        Ok(())
    }

    /// The next solutions to evaluate yourself, as a `(P, n)` array. See `NSGAII.ask`.
    #[pyo3(signature = (max_solutions = None))]
    fn ask<'py>(&mut self, py: Python<'py>, max_solutions: Option<usize>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        ask(py, self.live(py)?, max_solutions)
    }

    /// Report the results for the solutions `ask()` returned. See `NSGAII.tell`.
    fn tell(&mut self, outputs: Bound<'_, PyAny>) -> PyResult<()> {
        let ga = self.live(outputs.py())?;
        let width = ga.problem.number_of_outputs();
        tell(ga, &outputs, width)
    }

    /// The Pareto-optimal archive, from the last `run()` or `tell()`.
    fn get_archive(&self) -> Vec<PySolution> {
        self.current().map_or(Vec::new(), |ga| solutions(ga.get_archive()))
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

    fn __repr__(&self) -> String {
        format!(
            "NSGAIII(population_size={}, divisions={}, nfe={})",
            self.population_size, self.divisions, self.nfe()
        )
    }
}
