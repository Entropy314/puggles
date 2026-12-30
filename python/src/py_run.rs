//! What `NSGAII` and `NSGAIII` share: running with or without the GIL, callbacks and dashboards,
//! and ask/tell.

use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use puggles::core::{ConfigError, Problem, Solution};
use puggles::genetic_algorithms_v2::{ExecutionMode, NSGAII};
use puggles::nsga3::NSGAIII;
use puggles::recorder_abi::{RecorderHandle, Snapshot};
use std::sync::Arc;

#[cfg(feature = "gpu")]
use crate::py_gpu::PyGpuProblem;
use crate::py_problem::{reraise, PyProblem};
use crate::py_scan::PyScanProblem;
use crate::py_recorder::{gpu_snapshot, hold_with_gil, native_recorder, GpuEval};
use crate::py_solution::PySolution;

/// What a run needs from any of the problem classes.
pub(crate) struct StoreData {
    pub(crate) problem: Arc<Problem>,
    /// See [`crate::py_problem::ProblemStore::needs_gil`].
    pub(crate) needs_gil: bool,
    /// The GpuProblem's shader evaluator, if this is one.
    pub(crate) gpu: GpuEval,
}

impl StoreData {
    /// A Python callable is serialized by the GIL, and Rayon threads waiting for a GIL that this
    /// thread holds would deadlock, so it always runs on this thread.
    pub(crate) fn mode(&self, requested: ExecutionMode) -> ExecutionMode {
        if self.needs_gil { ExecutionMode::Sequential } else { requested }
    }
}

pub(crate) fn extract_store(py: Python<'_>, obj: &Py<PyAny>) -> PyResult<StoreData> {
    if let Ok(p) = obj.extract::<Py<PyProblem>>(py) {
        let store = &p.borrow(py).store;
        return Ok(StoreData { problem: Arc::clone(&store.problem), needs_gil: store.needs_gil, gpu: None });
    }
    if let Ok(p) = obj.extract::<Py<PyScanProblem>>(py) {
        let store = &p.borrow(py).store;
        return Ok(StoreData { problem: Arc::clone(&store.problem), needs_gil: store.needs_gil, gpu: None });
    }
    #[cfg(feature = "gpu")]
    if let Ok(p) = obj.extract::<Py<PyGpuProblem>>(py) {
        let p = p.borrow(py);
        return Ok(StoreData {
            problem: Arc::clone(&p.store.problem),
            needs_gil: p.store.needs_gil,
            gpu: Some(Arc::clone(&p.evaluator)),
        });
    }
    Err(PyTypeError::new_err("problem must be a Problem, GpuProblem or ScanProblem"))
}

pub(crate) fn parse_mode(name: &str) -> PyResult<ExecutionMode> {
    match name {
        "sequential" => Ok(ExecutionMode::Sequential),
        "multithreaded" => Ok(ExecutionMode::MultiThreaded),
        "gpu" => Ok(ExecutionMode::GPU),
        "auto" => Ok(ExecutionMode::Auto),
        _ => Err(PyValueError::new_err(format!(
            "unknown execution_mode {name:?}: use \"sequential\", \"multithreaded\", \"gpu\" or \"auto\""
        ))),
    }
}

/// The parts of the two optimizers the bindings use.
pub(crate) trait Optimizer: Send {
    fn run(&mut self, max_nfe: usize);
    fn run_with(&mut self, max_nfe: usize, on_generation: &mut dyn FnMut(&mut Self) -> bool);
    fn archive(&self) -> &[Solution];
    fn population(&self) -> &[Solution];
    fn nfe(&self) -> usize;
    fn ask(&mut self, max_solutions: usize) -> Vec<Vec<f64>>;
    fn tell(&mut self, outputs: Vec<Vec<f64>>) -> Result<(), ConfigError>;
    /// Record this generation, without waiting out a pause.
    fn record(&mut self, dash: &RecorderHandle, gpu: &GpuEval);
}

macro_rules! optimizer {
    ($ga:ty, |$self:ident, $dash:ident, $gpu:ident| $record:expr) => {
        impl Optimizer for $ga {
            fn run(&mut self, max_nfe: usize) {
                <$ga>::run(self, max_nfe)
            }
            fn run_with(&mut self, max_nfe: usize, on_generation: &mut dyn FnMut(&mut Self) -> bool) {
                <$ga>::run_with(self, max_nfe, on_generation)
            }
            fn archive(&self) -> &[Solution] {
                self.get_archive()
            }
            fn population(&self) -> &[Solution] {
                &self.population
            }
            fn nfe(&self) -> usize {
                self.get_nfe()
            }
            fn ask(&mut self, max_solutions: usize) -> Vec<Vec<f64>> {
                <$ga>::ask(self, max_solutions)
            }
            fn tell(&mut self, outputs: Vec<Vec<f64>>) -> Result<(), ConfigError> {
                <$ga>::tell(self, outputs)
            }
            fn record(&mut $self, $dash: &RecorderHandle, $gpu: &GpuEval) {
                $record
            }
        }
    };
}
optimizer!(NSGAII, |self, dash, gpu| dash.record(&gpu_snapshot(Snapshot::of_nsgaii(self), gpu)));
optimizer!(NSGAIII, |self, dash, gpu| {
    dash.apply_focus(self); // goals from the page steer NSGA-III
    dash.record(&gpu_snapshot(Snapshot::of_nsga3(self), gpu))
});

pub(crate) fn solutions(from: &[Solution]) -> Vec<PySolution> {
    from.iter().map(PySolution::from_core_solution).collect()
}

/// Run `ga`, calling `callback` (a dashboard or a plain callable) after every generation.
///
/// The GIL is released whenever neither the objective nor the callback is Python. An exception
/// from either stops the run and is returned; `ga` is then unusable.
pub(crate) fn run<G: Optimizer>(
    py: Python<'_>,
    ga: &mut G,
    store: &StoreData,
    max_nfe: usize,
    callback: Option<Py<PyAny>>,
) -> PyResult<()> {
    let gpu = &store.gpu;
    // A dashboard add-on's callback records straight from the Rust solutions and needs no GIL, so
    // a pure-Rust objective keeps full parallelism while it's being watched.
    if let Some(dash) = native_recorder(py, callback.as_ref())? {
        let mut stopped = Ok(true);
        let ran = if store.needs_gil {
            reraise(|| {
                ga.run_with(max_nfe, &mut |ga| {
                    ga.record(&dash, gpu);
                    stopped = hold_with_gil(py, &dash);
                    matches!(stopped, Ok(true))
                })
            })
        } else {
            py.detach(|| {
                reraise(|| {
                    ga.run_with(max_nfe, &mut |ga| {
                        ga.record(&dash, gpu);
                        dash.hold()
                    })
                })
            })
        };
        dash.finish();
        return ran.and(stopped.map(|_| ()));
    }
    if let Some(callback) = callback {
        let mut error = None;
        reraise(|| {
            ga.run_with(max_nfe, &mut |ga| {
                let args = (solutions(ga.archive()), solutions(ga.population()), ga.nfe());
                match callback.call1(py, args) {
                    Ok(result) => !matches!(result.extract::<bool>(py), Ok(false)),
                    Err(e) => {
                        error = Some(e);
                        false
                    }
                }
            })
        })?;
        return error.map_or(Ok(()), Err);
    }
    if store.needs_gil {
        reraise(|| ga.run(max_nfe))
    } else {
        py.detach(|| reraise(|| ga.run(max_nfe)))
    }
}

/// The solutions to evaluate next, as a `(P, n)` float64 array.
pub(crate) fn ask<'py, G: Optimizer>(
    py: Python<'py>,
    ga: &mut G,
    max_solutions: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    py.import("numpy")?; // an ImportError instead of a panic
    let asked = ga.ask(max_solutions.unwrap_or(usize::MAX));
    Ok(PyArray2::from_vec2(py, &asked).expect("solutions have equal length"))
}

/// Report the outputs of the asked solutions: anything NumPy reads as a `(P, outputs)` float
/// array, or `(P,)` when there is one output.
pub(crate) fn tell<G: Optimizer>(ga: &mut G, outputs: &Bound<'_, PyAny>, width: usize) -> PyResult<()> {
    let array = outputs.py().import("numpy")?.call_method1("asarray", (outputs, "float64"))?;
    let array = if width == 1 && array.getattr("ndim")?.extract::<usize>()? == 1 {
        array.call_method1("reshape", (-1, 1))?
    } else {
        array
    };
    let array: PyReadonlyArray2<'_, f64> = array
        .extract()
        .map_err(|_| PyValueError::new_err("tell() needs a 2-D array: one row per solution that ask() returned"))?;
    ga.tell(array.as_array().rows().into_iter().map(|r| r.to_vec()).collect())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}
