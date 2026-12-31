use numpy::PyArray2;
use pyo3::prelude::*;
use puggles::cma_es::CmaEs;
use puggles::genetic_algorithms_v2::ExecutionMode;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::py_run::{
    ask, config_error, extract_store, front, initial_solutions, parse_mode, run, solutions, tell, PyFront, StoreData,
};
use crate::py_solution::PySolution;

/// CMA-ES, for one objective over real variables. On smooth problems it is far more precise than
/// a genetic algorithm. With many local optima, or with integer, binary or permutation variables,
/// use NSGAII, which also takes a single objective.
#[pyclass(name = "CMAES")]
pub struct PyCMAES {
    problem: Py<PyAny>,
    sigma: f64,
    population_size: Option<usize>,
    execution_mode: ExecutionMode,
    seed: Option<u64>,
    initial: Vec<Vec<f64>>,
    /// See `PyNSGAII::ga`.
    es: Option<Mutex<CmaEs>>,
}

impl PyCMAES {
    fn build(&self, store: &StoreData) -> PyResult<CmaEs> {
        let configure = || {
            let mut es = CmaEs::try_new(Arc::clone(&store.problem), store.mode(self.execution_mode))?
                .with_sigma(self.sigma)?
                .with_initial_solutions(self.initial.clone())?;
            if let Some(size) = self.population_size {
                es = es.with_population_size(size)?;
            }
            Ok(match self.seed {
                Some(seed) => es.with_seed(seed),
                None => es,
            })
        };
        configure().map_err(config_error)
    }

    fn current(&self) -> Option<MutexGuard<'_, CmaEs>> {
        self.es.as_ref().map(|es| es.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The optimizer that `ask()` and `tell()` drive, created on first use.
    fn live(&mut self, py: Python<'_>) -> PyResult<&mut CmaEs> {
        if self.es.is_none() {
            self.es = Some(Mutex::new(self.build(&extract_store(py, &self.problem)?)?));
        }
        Ok(self.es.as_mut().expect("just created").get_mut().unwrap_or_else(|e| e.into_inner()))
    }
}

#[pymethods]
impl PyCMAES {
    /// Create a CMA-ES optimizer.
    ///
    /// Args:
    ///     problem: A Problem, GpuProblem or ScanProblem with one objective and only Real
    ///              variables. Constraints are supported.
    ///     sigma: Initial step size as a fraction of each variable's range, above 0 and at most 1.
    ///            Use a smaller one, such as 0.05, to search near `initial`.
    ///     population_size: Solutions per generation, at least 4 (default `4 + 3 ln(n)`). It
    ///                      doubles whenever the search stalls and starts again elsewhere.
    ///     seed: Optional u64 that makes the run repeatable.
    ///     initial: Optional solutions, one row each, to evaluate first. The search starts at the
    ///              best of them.
    ///     execution_mode: "sequential", "multithreaded", "gpu" or "auto". A Python-callable
    ///                     objective always runs Sequential (GIL).
    ///
    /// Raises ValueError for any other kind of problem.
    #[new]
    #[pyo3(signature = (
        problem,
        sigma = 0.3,
        population_size = None,
        seed = None,
        initial = None,
        execution_mode = "sequential",
    ))]
    fn new(
        py: Python<'_>,
        problem: Py<PyAny>,
        sigma: f64,
        population_size: Option<usize>,
        seed: Option<u64>,
        initial: Option<Bound<'_, PyAny>>,
        execution_mode: &str,
    ) -> PyResult<Self> {
        let es = PyCMAES {
            problem,
            sigma,
            population_size,
            execution_mode: parse_mode(execution_mode)?,
            seed,
            initial: initial_solutions(initial)?,
            es: None,
        };
        es.build(&extract_store(py, &es.problem)?)?; // report mistakes here, not from the first run
        Ok(es)
    }

    /// Run for up to `max_nfe` objective evaluations. See `NSGAII.run`; `archive` in the callback
    /// holds the best feasible solution so far.
    #[pyo3(signature = (max_nfe, callback = None))]
    fn run(&mut self, py: Python<'_>, max_nfe: usize, callback: Option<Py<PyAny>>) -> PyResult<()> {
        let store = extract_store(py, &self.problem)?;
        let mut es = self.build(&store)?;
        run(py, &mut es, &store, max_nfe, callback)?;
        self.es = Some(Mutex::new(es));
        Ok(())
    }

    /// The next solutions to evaluate yourself, as a `(P, n)` array: at most `max_solutions` of
    /// the current generation. See `NSGAII.ask`.
    #[pyo3(signature = (max_solutions = None))]
    fn ask<'py>(&mut self, py: Python<'py>, max_solutions: Option<usize>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        ask(py, self.live(py)?, max_solutions)
    }

    /// Report the results for the solutions `ask()` returned. See `NSGAII.tell`.
    fn tell(&mut self, outputs: Bound<'_, PyAny>) -> PyResult<()> {
        let es = self.live(outputs.py())?;
        let width = es.problem.number_of_outputs();
        tell(es, &outputs, width)
    }

    /// A list with the best feasible solution so far, or an empty one if there is none.
    fn get_archive(&self) -> Vec<PySolution> {
        self.current().map_or(Vec::new(), |es| solutions(es.get_archive()))
    }

    /// The best feasible solution as NumPy arrays with one row (none if nothing was feasible):
    /// `front().X` holds the variables, `.F` the objective and `.G` the returned constraint values.
    fn front(&self, py: Python<'_>) -> PyResult<PyFront> {
        let store = extract_store(py, &self.problem)?;
        let es = self.current();
        front(py, &store.problem, es.as_ref().map_or(&[], |es| es.get_archive()))
    }

    /// The current generation, from the last `run()` or `tell()`.
    fn get_population(&self) -> Vec<PySolution> {
        self.current().map_or(Vec::new(), |es| solutions(es.population()))
    }

    /// Function evaluations spent by the last `run()`, or told so far.
    #[getter]
    fn nfe(&self) -> usize {
        self.current().map_or(0, |es| es.get_nfe())
    }

    /// How often the search stalled and started again with a doubled population.
    #[getter]
    fn restarts(&self) -> usize {
        self.current().map_or(0, |es| es.restarts())
    }

    /// The problem this optimizer was created with.
    #[getter]
    fn problem(&self, py: Python<'_>) -> Py<PyAny> {
        self.problem.clone_ref(py)
    }

    fn __repr__(&self) -> String {
        format!("CMAES(sigma={}, nfe={}, restarts={})", self.sigma, self.nfe(), self.restarts())
    }
}
