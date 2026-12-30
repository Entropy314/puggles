use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use puggles::benchmark_objective_functions;
use puggles::core::Problem;
use puggles::gatypes::{Real, SolutionDataTypes};
use std::sync::Arc;

use crate::py_problem::{PyProblem, ProblemStore};

#[pyfunction]
pub fn paraboloid_hyper_5(x: Vec<f64>) -> Vec<f64> {
    benchmark_objective_functions::parabloid_hyper_5(&x)
}

#[pyfunction]
pub fn paraboloid_5(x: Vec<f64>) -> Vec<f64> {
    benchmark_objective_functions::parabloid_5(&x)
}

#[pyfunction]
pub fn paraboloid_5_loc(x: Vec<f64>) -> Vec<f64> {
    benchmark_objective_functions::parabloid_5_loc(&x)
}

#[pyfunction]
pub fn simple_objective(x: Vec<f64>) -> Vec<f64> {
    benchmark_objective_functions::simple_objective(&x)
}

#[pyfunction]
pub fn xyz_objective(x: Vec<f64>) -> Vec<f64> {
    benchmark_objective_functions::xyz_objective(&x)
}

/// The core functions panic on sizes they can't work with; this makes them a ValueError.
fn check_sizes(name: &str, variables: usize, number_of_objectives: usize) -> PyResult<()> {
    let dtlz = name.starts_with("dtlz");
    if dtlz && number_of_objectives < 2 {
        return Err(PyValueError::new_err(format!("{name} needs at least 2 objectives")));
    }
    let needed = match name {
        _ if dtlz => number_of_objectives,
        "zdt1" | "zdt2" | "zdt3" | "zdt4" | "zdt6" => 2,
        "xyz_objective" => 3,
        _ => 1,
    };
    if variables < needed {
        return Err(PyValueError::new_err(format!("{name} needs at least {needed} variables, got {variables}")));
    }
    Ok(())
}

macro_rules! dtlz {
    ($($name:ident)*) => {$(
        #[pyfunction]
        #[pyo3(signature = (x, number_of_objectives = 3))]
        pub fn $name(x: Vec<f64>, number_of_objectives: usize) -> PyResult<Vec<f64>> {
            check_sizes(stringify!($name), x.len(), number_of_objectives)?;
            Ok(benchmark_objective_functions::$name(&x, number_of_objectives))
        }
    )*};
}
dtlz!(dtlz1 dtlz2 dtlz3 dtlz5 dtlz6 dtlz7);

#[pyfunction]
#[pyo3(signature = (x, number_of_objectives = 3, alpha = 100.0))]
pub fn dtlz4(x: Vec<f64>, number_of_objectives: usize, alpha: f64) -> PyResult<Vec<f64>> {
    check_sizes("dtlz4", x.len(), number_of_objectives)?;
    Ok(benchmark_objective_functions::dtlz4(&x, number_of_objectives, alpha))
}

macro_rules! zdt {
    ($($name:ident)*) => {$(
        #[pyfunction]
        pub fn $name(x: Vec<f64>) -> PyResult<Vec<f64>> {
            check_sizes(stringify!($name), x.len(), 2)?;
            Ok(benchmark_objective_functions::$name(&x))
        }
    )*};
}
zdt!(zdt1 zdt2 zdt3 zdt4 zdt6);

/// Create a Problem pre-configured with a built-in benchmark function.
///
/// This bypasses the Python callable overhead — the objective function runs entirely in Rust,
/// enabling true multi-threaded parallelism.
///
/// Args:
///     name: "dtlz1"-"dtlz7" (any number of objectives; "dtlz4" uses alpha = 100), "zdt1"-"zdt4",
///           "zdt6", "paraboloid_5", "paraboloid_5_loc", "paraboloid_hyper_5",
///           "simple_objective" or "xyz_objective".
///     solution_length: Number of decision variables.
///     number_of_objectives: Number of objectives.
///     bounds: List of (lower, upper) tuples for each variable. All treated as Real. DTLZ and ZDT
///         use (0, 1), except that ZDT4 uses (-5, 5) for all but the first variable.
///     direction: Optional list of -1/1 per objective (default: all -1 for minimize).
#[pyfunction]
#[pyo3(signature = (name, solution_length, number_of_objectives, bounds, direction=None))]
pub fn create_benchmark_problem(
    name: &str,
    solution_length: usize,
    number_of_objectives: usize,
    bounds: Vec<(f64, f64)>,
    direction: Option<Vec<i8>>,
) -> PyResult<PyProblem> {
    use benchmark_objective_functions as b;
    if bounds.len() != solution_length {
        return Err(PyValueError::new_err("bounds length must match solution_length"));
    }

    let m = number_of_objectives;
    let objective: Box<dyn Fn(&Vec<f64>) -> Vec<f64> + Send + Sync> = match name {
        "dtlz1" => Box::new(move |x| b::dtlz1(x, m)),
        "dtlz2" => Box::new(move |x| b::dtlz2(x, m)),
        "dtlz3" => Box::new(move |x| b::dtlz3(x, m)),
        "dtlz4" => Box::new(move |x| b::dtlz4(x, m, 100.0)),
        "dtlz5" => Box::new(move |x| b::dtlz5(x, m)),
        "dtlz6" => Box::new(move |x| b::dtlz6(x, m)),
        "dtlz7" => Box::new(move |x| b::dtlz7(x, m)),
        "zdt1" => Box::new(|x| b::zdt1(x)),
        "zdt2" => Box::new(|x| b::zdt2(x)),
        "zdt3" => Box::new(|x| b::zdt3(x)),
        "zdt4" => Box::new(|x| b::zdt4(x)),
        "zdt6" => Box::new(|x| b::zdt6(x)),
        "paraboloid_5" => Box::new(b::parabloid_5),
        "paraboloid_5_loc" => Box::new(b::parabloid_5_loc),
        "paraboloid_hyper_5" => Box::new(b::parabloid_hyper_5),
        "simple_objective" => Box::new(b::simple_objective),
        "xyz_objective" => Box::new(b::xyz_objective),
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown benchmark '{name}'. Available: dtlz1-dtlz7, zdt1-zdt4, zdt6, paraboloid_5, \
                 paraboloid_5_loc, paraboloid_hyper_5, simple_objective, xyz_objective"
            )))
        }
    };
    check_sizes(name, solution_length, m)?;

    // Evaluate it once, so a wrong `number_of_objectives` is an error here and not mid-run.
    let probe: Vec<f64> = bounds.iter().map(|&(lo, hi)| 0.5 * (lo + hi)).collect();
    let produced = objective(&probe).len();
    if produced != m {
        return Err(PyValueError::new_err(format!(
            "benchmark '{name}' returns {produced} objective(s) with {solution_length} variables, but \
             number_of_objectives={m} was requested"
        )));
    }

    let data_types: Vec<SolutionDataTypes> = bounds
        .iter()
        .map(|&(lo, hi)| SolutionDataTypes::Real(Real::new(Some(lo), Some(hi))))
        .collect();

    let problem = Problem::try_new(solution_length, m, None, None, direction, data_types, objective)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyProblem { store: ProblemStore { problem: Arc::new(problem), needs_gil: false } })
}
