use pyo3::prelude::*;
use puggles::core::Solution;

/// Owned solution exposed to Python. No lifetime parameters.
#[pyclass(name = "Solution", skip_from_py_object)]
#[derive(Clone, Debug)]
pub struct PySolution {
    #[pyo3(get)]
    pub variables: Vec<f64>,
    #[pyo3(get)]
    pub objectives: Vec<f64>,
    /// 1.0 or 0.0 per bound in `objective_constraints`: satisfied or not.
    #[pyo3(get)]
    pub constraints: Vec<f64>,
    /// The `number_of_constraints` values the objective returned, feasible when `<= 0`.
    #[pyo3(get)]
    pub returned_constraints: Vec<f64>,
    #[pyo3(get)]
    pub evaluated: bool,
    #[pyo3(get)]
    pub feasible: bool,
    #[pyo3(get)]
    pub constraint_violation: usize,
    /// Total magnitude of constraint violation (0.0 when feasible).
    #[pyo3(get)]
    pub constraint_violation_magnitude: f64,
}

#[pymethods]
impl PySolution {
    fn __repr__(&self) -> String {
        format!(
            "Solution(variables={:?}, objectives={:?}, feasible={})",
            self.variables, self.objectives, self.feasible
        )
    }
}

impl PySolution {
    pub fn from_core_solution(sol: &Solution) -> Self {
        PySolution {
            variables: sol.solution.clone(),
            objectives: sol.objective_fitness_values.to_vec(),
            constraints: sol.constraint_values.to_vec(),
            returned_constraints: sol.returned_constraints.to_vec(),
            evaluated: sol.evaluated,
            feasible: sol.feasible,
            constraint_violation: sol.constraint_violation,
            constraint_violation_magnitude: sol.constraint_violation_magnitude,
        }
    }
}
