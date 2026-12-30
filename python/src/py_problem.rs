use numpy::{PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use puggles::core::{EvalFn, Problem};
use puggles::gatypes::SolutionDataTypes;
use std::sync::Arc;

use crate::py_types::parse_data_types;

// ---------------------------------------------------------------------------
// Python objectives as core closures
// ---------------------------------------------------------------------------

/// Leave the optimizer with a Python exception. An objective can't return an error through the
/// core, so it unwinds with the exception as its payload (no panic message is printed) and
/// [`reraise`] picks it up at the binding's entry point.
pub(crate) fn raise(error: PyErr) -> ! {
    std::panic::resume_unwind(Box::new(error))
}

/// Call `f`; an exception that Python code raised inside it comes back as itself.
pub(crate) fn reraise<T>(f: impl FnOnce() -> T) -> PyResult<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| match payload.downcast::<PyErr>() {
        Ok(error) => *error,
        Err(bug) => std::panic::resume_unwind(bug),
    })
}

/// Every solution needs its objectives, then its returned constraints.
fn check_outputs(name: &str, row: &[f64], outputs: usize) -> PyResult<()> {
    if row.len() == outputs {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name} returned {} value(s) for a solution; this problem needs {outputs} (objectives, then constraints)",
        row.len()
    )))
}

/// `f(x: list[float]) -> list[float]`, called once per solution.
fn single_objective(callable: Py<PyAny>, outputs: usize) -> EvalFn {
    let call = move |py: Python<'_>, x: &Vec<f64>| -> PyResult<Vec<f64>> {
        let result = callable.call1(py, (PyList::new(py, x)?,))?;
        let row = result
            .extract::<Vec<f64>>(py)
            .map_err(|_| PyTypeError::new_err("objective_function must return a list of floats"))?;
        check_outputs("objective_function", &row, outputs)?;
        Ok(row)
    };
    EvalFn::single(move |x| Python::attach(|py| call(py, x)).unwrap_or_else(|e| raise(e)))
}

/// `f(population) -> outputs`, called once per generation. The population is a list of lists, or
/// one `(P, n)` float64 array with `as_numpy` (a single contiguous copy instead of P·n Python
/// floats). The result may be a list of lists or a 2-D float64 array.
fn batch_objective(callable: Py<PyAny>, as_numpy: bool, outputs: usize) -> EvalFn {
    let call = move |py: Python<'_>, population: &Vec<Vec<f64>>| -> PyResult<Vec<Vec<f64>>> {
        let argument = if as_numpy {
            PyArray2::from_vec2(py, population).expect("solutions have equal length").into_any()
        } else {
            let rows = population.iter().map(|x| PyList::new(py, x)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, rows)?.into_any()
        };
        let result = callable.bind(py).call1((argument,))?;
        // A list never needs numpy; anything else that is a float64 2-D array is read directly.
        let array = if result.is_instance_of::<PyList>() { None } else { result.cast::<PyArray2<f64>>().ok() };
        let rows: Vec<Vec<f64>> = match array {
            Some(array) => array.readonly().as_array().rows().into_iter().map(|r| r.to_vec()).collect(),
            None => result.extract().map_err(|_| {
                PyTypeError::new_err("batch_objective_function must return a list of lists or a 2-D float64 array")
            })?,
        };
        if rows.len() != population.len() {
            return Err(PyValueError::new_err(format!(
                "batch_objective_function returned {} row(s) for {} solutions; it must return one per solution, in order",
                rows.len(),
                population.len()
            )));
        }
        rows.iter().try_for_each(|row| check_outputs("batch_objective_function", row, outputs))?;
        Ok(rows)
    };
    EvalFn::batch(move |population| Python::attach(|py| call(py, population)).unwrap_or_else(|e| raise(e)))
}

type CObjective = unsafe extern "C" fn(*const f64, i64, *mut f64, i64, *mut std::ffi::c_void);

/// A Numba `@cfunc`, called directly: no GIL, no Python objects, so every Rayon thread can run it.
///
/// Validates the signature at this trust boundary: calling a pointer with the wrong signature
/// would crash the process instead of raising.
fn cfunc_objective(py: Python<'_>, cf: Py<PyAny>, data: Option<Py<PyAny>>, outputs: usize) -> PyResult<EvalFn> {
    let ct = py.import("ctypes")?;
    let dbl = ct.getattr("POINTER")?.call1((ct.getattr("c_double")?,))?;
    let i64t = ct.getattr("c_int64")?;
    let expected = pyo3::types::PyTuple::new(py, [&dbl, &i64t, &dbl, &i64t, &ct.getattr("c_void_p")?])?;
    let sig = cf
        .bind(py)
        .getattr("ctypes")
        .map_err(|_| PyTypeError::new_err("objective_cfunc must be a numba @cfunc"))?;
    let args = pyo3::types::PyTuple::new(py, sig.getattr("argtypes")?.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
    if !args.eq(&expected)? || !sig.getattr("restype")?.is_none() {
        return Err(PyTypeError::new_err(
            "objective_cfunc must have the C signature \
             void(CPointer(float64), int64, CPointer(float64), int64, voidptr)",
        ));
    }
    let data_address = match &data {
        None => 0,
        Some(arr) => {
            let arr = arr.bind(py);
            if !arr.getattr("flags")?.get_item("C_CONTIGUOUS")?.extract::<bool>()? {
                return Err(PyValueError::new_err(
                    "cfunc_data must be a C-contiguous NumPy array (np.ascontiguousarray)",
                ));
            }
            arr.getattr("ctypes")?.getattr("data")?.extract::<usize>()?
        }
    };
    let address = cf.getattr(py, "address")?.extract::<usize>(py)?;
    // The closure owns the cfunc and its data, so both addresses stay valid while it can run.
    let keep = (cf, data);
    Ok(EvalFn::single(move |x| {
        let _ = &keep;
        let mut out = vec![0.0; outputs];
        // SAFETY: `address` came from a numba cfunc whose signature was checked above against
        // `CObjective`, and `keep` keeps it and its data alive.
        unsafe {
            let f: CObjective = std::mem::transmute(address);
            f(x.as_ptr(), x.len() as i64, out.as_mut_ptr(), outputs as i64, data_address as *mut std::ffi::c_void);
        }
        out
    }))
}

/// A core problem and how it may be run.
pub struct ProblemStore {
    pub problem: Arc<Problem>,
    /// The objective is a Python callable: run it on one thread, holding the GIL.
    pub needs_gil: bool,
}

/// The core problem for these arguments. Its objective is filled in by the caller.
pub(crate) fn build_problem(
    solution_length: usize,
    number_of_objectives: usize,
    number_of_constraints: usize,
    objective_constraints: Option<Vec<Option<f64>>>,
    constraint_operands: Option<Vec<Option<String>>>,
    direction: Option<Vec<i8>>,
    data_types: Vec<SolutionDataTypes>,
    eval_fn: EvalFn,
) -> PyResult<Problem> {
    let mut problem = Problem::try_new(
        solution_length,
        number_of_objectives,
        objective_constraints,
        constraint_operands,
        direction,
        data_types,
        |_| unreachable!("replaced below"),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    problem.eval_fn = eval_fn;
    Ok(problem.with_constraints(number_of_constraints))
}

// ---------------------------------------------------------------------------
// PyProblem
// ---------------------------------------------------------------------------

#[pyclass(name = "Problem")]
pub struct PyProblem {
    pub(crate) store: ProblemStore,
}

#[pymethods]
impl PyProblem {
    /// Create a new optimization Problem.
    ///
    /// Args:
    ///     solution_length: Number of decision variables.
    ///     number_of_objectives: Number of objective functions.
    ///     solution_data_types: List of Real(...), Integer(...), or BitBinary() per variable.
    ///     objective_function: A callable `f(x: list[float]) -> list[float]`. Leave every
    ///                         objective out to evaluate solutions yourself with the optimizer's
    ///                         `ask()` and `tell()`.
    ///     direction: Optional list of -1 (minimize) or 1 (maximize) per objective.
    ///     objective_constraints: Optional constraint bounds (None where unconstrained).
    ///     constraint_operands: Optional comparison operators ("<", ">", "<=", ">=", "==", "!=").
    ///     batch_objective_function: Optional batch callable
    ///                               `f(pop: list[list[float]]) -> list[list[float]]`.
    ///                               When provided, the GA calls this once per generation instead of
    ///                               `objective_function` per solution. Use Python multiprocessing
    ///                               (e.g. ProcessPoolExecutor) inside this function for parallelism.
    ///     permutation: Encode solutions as permutations of 0..solution_length.
    ///     batch_numpy: Pass the population to `batch_objective_function` as one `(P, n)` float64
    ///                  NumPy array instead of a list of lists (needs numpy). Returning a 2-D
    ///                  float64 array is always accepted.
    ///     objective_cfunc: A Numba `@cfunc("void(CPointer(float64), int64, CPointer(float64),
    ///                      int64, voidptr)")` computing `out[0..m]` from `x[0..n]`. puggles calls
    ///                      it directly from Rust without the GIL, so `execution_mode=
    ///                      "multithreaded"` runs it on every core.
    ///     cfunc_data: Optional C-contiguous NumPy array passed to `objective_cfunc` as its
    ///                 `voidptr` argument (e.g. a dataset). Kept alive by the Problem.
    ///     number_of_constraints: How many constraint values `g(x)` the objective returns after its
    ///                 objectives, feasible when `<= 0`. Works with every kind of objective.
    ///
    /// An exception raised by the objective stops the run and is re-raised from it.
    #[new]
    #[pyo3(signature = (
        solution_length,
        number_of_objectives,
        solution_data_types,
        objective_function = None,
        direction = None,
        objective_constraints = None,
        constraint_operands = None,
        batch_objective_function = None,
        permutation = false,
        batch_numpy = false,
        objective_cfunc = None,
        cfunc_data = None,
        number_of_constraints = 0,
    ))]
    fn new(
        py: Python<'_>,
        solution_length: usize,
        number_of_objectives: usize,
        solution_data_types: Vec<Py<PyAny>>,
        objective_function: Option<Py<PyAny>>,
        direction: Option<Vec<i8>>,
        objective_constraints: Option<Vec<Option<f64>>>,
        constraint_operands: Option<Vec<Option<String>>>,
        batch_objective_function: Option<Py<PyAny>>,
        permutation: bool,
        batch_numpy: bool,
        objective_cfunc: Option<Py<PyAny>>,
        cfunc_data: Option<Py<PyAny>>,
        number_of_constraints: usize,
    ) -> PyResult<Self> {
        let outputs = number_of_objectives + number_of_constraints;
        let needs_gil = objective_cfunc.is_none();
        let eval_fn = if let Some(cf) = objective_cfunc {
            cfunc_objective(py, cf, cfunc_data, outputs)?
        } else if let Some(f) = batch_objective_function {
            batch_objective(f, batch_numpy, outputs)
        } else if let Some(f) = objective_function {
            single_objective(f, outputs)
        } else {
            EvalFn::single(|_| {
                raise(PyValueError::new_err(
                    "this Problem has no objective: give it one, or evaluate solutions yourself with ask() and tell()",
                ))
            })
        };
        let mut problem = build_problem(
            solution_length,
            number_of_objectives,
            number_of_constraints,
            objective_constraints,
            constraint_operands,
            direction,
            parse_data_types(py, solution_data_types)?,
            eval_fn,
        )?;
        if permutation {
            problem = problem.with_permutation_encoding();
        }
        Ok(PyProblem { store: ProblemStore { problem: Arc::new(problem), needs_gil } })
    }

    #[getter]
    fn solution_length(&self) -> usize {
        self.store.problem.solution_length
    }

    #[getter]
    fn number_of_objectives(&self) -> usize {
        self.store.problem.number_of_objectives
    }

    /// Constraint values the objective returns after its objectives.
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

    /// True when this problem uses permutation encoding.
    #[getter]
    fn permutation(&self) -> bool {
        self.store.problem.encoding == puggles::core::Encoding::Permutation
    }

    fn __repr__(&self) -> String {
        format!(
            "Problem(solution_length={}, number_of_objectives={})",
            self.store.problem.solution_length, self.store.problem.number_of_objectives
        )
    }
}

/// A variable's `(kind, lower_bound, upper_bound)`.
pub(crate) type VariableType = (&'static str, Option<f64>, Option<f64>);

pub(crate) fn direction_of(p: &Problem) -> Vec<i8> {
    p.direction.clone().unwrap_or_else(|| vec![-1; p.number_of_objectives])
}

pub(crate) fn variable_types_of(p: &Problem) -> Vec<VariableType> {
    p.solution_data_types
        .iter()
        .map(|t| match t {
            SolutionDataTypes::Real(r) => ("real", r.lower_bound, r.upper_bound),
            SolutionDataTypes::Integer(i) => ("integer", i.lower_bound.map(|v| v as f64), i.upper_bound.map(|v| v as f64)),
            SolutionDataTypes::BitBinary(_) => ("binary", Some(0.0), Some(1.0)),
        })
        .collect()
}
