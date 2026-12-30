//! `ScanProblem`: objectives built from per-row sums over a large table (`puggles::scan`).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use puggles::gatypes::{Real, SolutionDataTypes};
use puggles::scan::{RowSum, Scan, ScanDevice};
use std::sync::Arc;

use crate::py_problem::{build_problem, direction_of, raise, variable_types_of, ProblemStore, VariableType};
use crate::py_types::parse_data_types;

/// A NumPy array read in place, so a table of many gigabytes isn't copied.
struct Table {
    address: usize,
    len: usize,
    _array: Py<PyArray2<f64>>,
}

impl AsRef<[f64]> for Table {
    fn as_ref(&self) -> &[f64] {
        // SAFETY: address and length come from an aligned, C-contiguous float64 array that
        // `_array` keeps alive. The docs say not to write to it while a problem uses it.
        unsafe { std::slice::from_raw_parts(self.address as *const f64, self.len) }
    }
}

const SUMS: [(&str, RowSum); 4] = [
    ("r", RowSum::Sum),
    ("r^2", RowSum::SumOfSquares),
    ("|r|", RowSum::SumOfAbsolutes),
    ("min(r,0)^2", RowSum::SumOfNegativeSquares),
];

fn parse_sum(name: &str) -> PyResult<RowSum> {
    SUMS.iter().find(|(n, _)| *n == name).map(|(_, sum)| *sum).ok_or_else(|| {
        PyValueError::new_err(format!("unknown sum {name:?}: use {}", SUMS.map(|(n, _)| format!("{n:?}")).join(", ")))
    })
}

/// A problem whose objectives are built from sums over the rows of a large table.
#[pyclass(name = "ScanProblem")]
pub struct PyScanProblem {
    pub(crate) store: ProblemStore,
    scan: Arc<Scan>,
}

#[pymethods]
impl PyScanProblem {
    /// Optimize weights over the columns of a large table. Each row gives a candidate one value,
    /// `r = weights · row`; pick the sums over all rows you need and turn them into objectives.
    /// The table is read once per generation for the whole population, on every CPU core or on
    /// the GPU, with no Python in the loop.
    ///
    /// ```python
    /// def finish(s, n):                # s: one row per sum, one column per candidate
    ///     mean = s[0] / n
    ///     variance = s[1] / n - mean**2
    ///     return [-mean, variance]     # one array per objective
    ///
    /// problem = puggles.ScanProblem(returns, ["r", "r^2"], finish, number_of_objectives=2)
    /// ```
    ///
    /// Args:
    ///     data: 2-D array, one column per variable. A C-ordered float64 NumPy array is used in
    ///           place (don't write to it while the problem is in use); anything else is converted.
    ///     sums: Which sums over the rows to compute: "r", "r^2", "|r|", "min(r,0)^2".
    ///     finish: `finish(s, n)` is called once per generation. `s` is a float64 array with one
    ///           row per sum, in the order given, and one column per candidate; `n` is the number
    ///           of rows in `data`. Return one array per objective, then one per constraint.
    ///     number_of_objectives: Number of objectives `finish` returns.
    ///     direction: Optional list of -1 (minimize) or 1 (maximize) per objective.
    ///     number_of_constraints: Constraint values `finish` returns after the objectives, feasible
    ///           when `<= 0`.
    ///     normalize: Divide each candidate's weights by their total, so they sum to 1 (default).
    ///           `solution.variables` holds the weights before this.
    ///     solution_data_types: Variable types and bounds (default: `Real(0, 1)` per column).
    ///     device: "cpu", "gpu", or "auto" (default), which starts on the CPU and moves to the GPU
    ///           if the run is long enough to gain from it. The GPU computes in float32, and when
    ///           "auto" moves depends on timing, so choose "cpu" or "gpu" for repeatable runs.
    ///
    /// Raises:
    ///     ValueError: The shape or a setting is wrong, or `data` has a NaN or infinite value.
    ///     RuntimeError: `device="gpu"` and there is no usable GPU.
    #[new]
    #[pyo3(signature = (
        data,
        sums,
        finish,
        number_of_objectives,
        direction = None,
        number_of_constraints = 0,
        normalize = true,
        solution_data_types = None,
        device = "auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        data: Bound<'_, PyAny>,
        sums: Vec<String>,
        finish: Py<PyAny>,
        number_of_objectives: usize,
        direction: Option<Vec<i8>>,
        number_of_constraints: usize,
        normalize: bool,
        solution_data_types: Option<Vec<Py<PyAny>>>,
        device: &str,
    ) -> PyResult<Self> {
        let array = py.import("numpy")?.call_method1("require", (data, "float64", ["C", "A"]))?;
        let array = array
            .cast_into::<PyArray2<f64>>()
            .map_err(|_| PyValueError::new_err("data must be a 2-D array: one row per observation, one column per variable"))?;
        let cols = array.shape()[1];
        let table = Table { address: array.data() as usize, len: array.len(), _array: array.unbind() };
        let sums = sums.iter().map(|name| parse_sum(name)).collect::<PyResult<Vec<_>>>()?;
        let (device, on_gpu) = match device {
            "auto" => (ScanDevice::Auto, false),
            "cpu" => (ScanDevice::Cpu, false),
            "gpu" => (ScanDevice::Gpu, true),
            _ => return Err(PyValueError::new_err(format!("unknown device {device:?}: use \"auto\", \"cpu\" or \"gpu\""))),
        };
        // Everything but starting a GPU is checked first, so what's left to fail there is the GPU.
        let scan = py
            .detach(|| Scan::try_new(table, cols, sums, normalize, device))
            .map_err(|e| {
                let gpu = on_gpu && e.message().contains("GPU");
                if gpu { PyRuntimeError::new_err(e.to_string()) } else { PyValueError::new_err(e.to_string()) }
            })?;
        let scan = Arc::new(scan);

        let outputs = number_of_objectives + number_of_constraints;
        let call = move |py: Python<'_>, s: &[Vec<f64>], rows: usize| -> PyResult<Vec<Vec<f64>>> {
            let pop = s[0].len();
            let sums = PyArray2::from_vec2(py, s).expect("one value per solution in every sum");
            let result = finish.call1(py, (sums, rows))?;
            let wrong = |got: String| {
                PyValueError::new_err(format!(
                    "finish(s, n) must return {outputs} array(s) (objectives, then constraints) of one value per \
                     candidate ({pop}); got {got}"
                ))
            };
            let array = py
                .import("numpy")?
                .call_method1("asarray", (result, "float64"))
                .map_err(|e| wrong(e.value(py).to_string()))?;
            if outputs == 1 {
                if let Ok(flat) = array.cast::<PyArray1<f64>>() {
                    if flat.len() == pop {
                        return Ok(vec![flat.to_vec()?]);
                    }
                }
            }
            let shape: Vec<usize> = array.getattr("shape")?.extract()?;
            if shape != [outputs, pop] {
                return Err(wrong(format!("shape {shape:?}")));
            }
            let array: PyReadonlyArray2<'_, f64> = array.extract()?;
            Ok(array.as_array().rows().into_iter().map(|r| r.to_vec()).collect())
        };
        let eval_fn = Arc::clone(&scan)
            .objective(move |s, rows| Python::attach(|py| call(py, s, rows)).unwrap_or_else(|e| raise(e)));

        let types = match solution_data_types {
            Some(types) => parse_data_types(py, types)?,
            None => vec![SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))); cols],
        };
        let problem =
            build_problem(cols, number_of_objectives, number_of_constraints, None, None, direction, types, eval_fn)?;
        // The scan needs no GIL and `finish` takes it itself.
        Ok(PyScanProblem { store: ProblemStore { problem: Arc::new(problem), needs_gil: false }, scan })
    }

    /// Where scans run right now, e.g. `"CPU (8 threads)"` or the GPU's name.
    #[getter]
    fn device(&self) -> String {
        self.scan.device_description()
    }

    #[getter]
    fn solution_length(&self) -> usize {
        self.store.problem.solution_length
    }

    #[getter]
    fn number_of_objectives(&self) -> usize {
        self.store.problem.number_of_objectives
    }

    #[getter]
    fn number_of_constraints(&self) -> usize {
        self.store.problem.number_of_constraints
    }

    /// Per-objective direction: -1 = minimize, 1 = maximize.
    #[getter]
    fn direction(&self) -> Vec<i8> {
        direction_of(&self.store.problem)
    }

    /// Per-variable `(kind, lower_bound, upper_bound)`, kind one of "real", "integer", "binary".
    #[getter]
    fn variable_types(&self) -> Vec<VariableType> {
        variable_types_of(&self.store.problem)
    }

    fn __repr__(&self) -> String {
        format!(
            "ScanProblem(rows={}, columns={}, number_of_objectives={}, device={:?})",
            self.scan.rows(),
            self.store.problem.solution_length,
            self.store.problem.number_of_objectives,
            self.device()
        )
    }
}
