//! Checkpoint / resume for a running optimization.
//!
//! A `Problem` holds a function or closure (the objective), which can't be serialized, so a
//! checkpoint stores only the evolved **data** — decision variables and evaluation results.
//! On resume you supply the same `Problem`; [`GaState`] rehydrates against it.
//!
//! [`GaState`] derives `serde::{Serialize, Deserialize}`, so pick any format:
//!
//! ```ignore
//! let json = serde_json::to_string(&ga.save_state())?;
//! // ... later ...
//! ga.load_state(serde_json::from_str(&json)?);
//! ```

use crate::core::{Problem, Solution};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// One solution's evolved data, without its `Problem`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SolutionRecord {
    pub solution: Vec<f64>,
    pub objective_fitness_values: Vec<f64>,
    pub constraint_values: Vec<f64>,
    /// Empty when absent, so checkpoints written before 0.5.0 still load.
    #[serde(default)]
    pub returned_constraints: Vec<f64>,
    pub constraint_violation: usize,
    /// Total magnitude of constraint violation (0.0 when feasible). Defaults to 0.0 when
    /// absent, so checkpoints written before this field existed still load.
    #[serde(default)]
    pub constraint_violation_magnitude: f64,
    pub feasible: bool,
    pub evaluated: bool,
}

impl SolutionRecord {
    pub fn from_solution(s: &Solution) -> Self {
        SolutionRecord {
            solution: s.solution.clone(),
            objective_fitness_values: s.objective_fitness_values.to_vec(),
            constraint_values: s.constraint_values.to_vec(),
            returned_constraints: s.returned_constraints.to_vec(),
            constraint_violation: s.constraint_violation,
            constraint_violation_magnitude: s.constraint_violation_magnitude,
            feasible: s.feasible,
            evaluated: s.evaluated,
        }
    }

    pub fn into_solution(self, problem: Arc<Problem>) -> Solution {
        Solution {
            problem,
            solution: self.solution,
            objective_fitness_values: self.objective_fitness_values.into(),
            constraint_values: self.constraint_values.into(),
            returned_constraints: self.returned_constraints.into(),
            constraint_violation: self.constraint_violation,
            constraint_violation_magnitude: self.constraint_violation_magnitude,
            feasible: self.feasible,
            evaluated: self.evaluated,
        }
    }
}

/// Serializable snapshot of a run: population, archive, and evaluations spent.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GaState {
    pub population: Vec<SolutionRecord>,
    pub archive: Vec<SolutionRecord>,
    pub nfe: usize,
}
