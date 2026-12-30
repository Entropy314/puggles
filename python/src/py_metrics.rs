//! Pareto-front quality metrics, exposed so Python callers can score a run without
//! reimplementing them (or pulling in pymoo just for indicators).
//!
//! All of these assume **minimization**. Negate any maximized objective before calling.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use puggles::metrics;

/// Exact hypervolume for any number of objectives: the volume the front dominates, up to
/// `reference`. The cost grows quickly with the number of objectives.
///
/// Args:
///     front: List of objective vectors (minimization space).
///     reference: One value per objective, worse than every point on the front. Points beyond it
///         are ignored.
#[pyfunction]
pub fn hypervolume(py: Python<'_>, front: Vec<Vec<f64>>, reference: Vec<f64>) -> PyResult<f64> {
    if front.iter().any(|p| p.len() != reference.len()) {
        return Err(PyValueError::new_err("every point in front needs as many values as reference"));
    }
    Ok(py.detach(|| metrics::hypervolume(&front, &reference)))
}

/// Exact 2-objective hypervolume (dominated area) relative to a reference (nadir) point.
///
/// Args:
///     front: List of [f1, f2] objective vectors (minimization space).
///     reference: Nadir point [r1, r2]; must be worse than every point on the front.
///
/// Returns the dominated area. Points not dominated by the reference are ignored.
#[pyfunction]
pub fn hypervolume_2d(front: Vec<Vec<f64>>, reference: (f64, f64)) -> f64 {
    metrics::hypervolume_2d(&front, [reference.0, reference.1])
}

/// Inverted Generational Distance: mean distance from each reference-set point to the nearest
/// point on `front`. Lower is better; 0 means the front covers the reference set.
#[pyfunction]
pub fn igd(front: Vec<Vec<f64>>, reference_set: Vec<Vec<f64>>) -> f64 {
    metrics::igd(&front, &reference_set)
}

/// IGD+: like `igd`, but only counts the objectives in which the front point is worse than the
/// reference point. It never prefers a dominated front, so use it when the reference set is only
/// an approximation of the true front.
#[pyfunction]
pub fn igd_plus(front: Vec<Vec<f64>>, reference_set: Vec<Vec<f64>>) -> f64 {
    metrics::igd_plus(&front, &reference_set)
}

/// Schott spacing: standard deviation of each point's nearest-neighbour distance. Lower means
/// a more uniform spread. Needs at least 2 points, otherwise returns 0.
#[pyfunction]
pub fn spacing(front: Vec<Vec<f64>>) -> f64 {
    metrics::spacing(&front)
}
