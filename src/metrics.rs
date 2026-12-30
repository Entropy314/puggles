//! Pareto-front quality metrics.
//!
//! All functions take objective vectors (`&[Vec<f64>]`) and **assume minimization** —
//! negate any maximized objective before calling. Extract objective vectors from a
//! population/archive with [`objective_vectors`].

use crate::core::Solution;

/// Collect the objective vectors of a slice of solutions.
pub fn objective_vectors(solutions: &[Solution]) -> Vec<Vec<f64>> {
    solutions.iter().map(|s| s.objective_fitness_values.to_vec()).collect()
}

/// Exact 2-objective hypervolume (dominated area) relative to a reference (nadir) point,
/// for a **minimization** front. `reference` must be worse (larger) than every point on
/// each axis; points not dominated by the reference are ignored. For any number of objectives,
/// see [`hypervolume`].
pub fn hypervolume_2d(front: &[Vec<f64>], reference: [f64; 2]) -> f64 {
    let mut pts: Vec<[f64; 2]> = front
        .iter()
        .filter(|p| p.len() >= 2 && p[0] <= reference[0] && p[1] <= reference[1])
        .map(|p| [p[0], p[1]])
        .collect();
    if pts.is_empty() {
        return 0.0;
    }
    // Sort by f0 ascending; on a non-dominated set f1 then decreases.
    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));

    let mut hv = 0.0;
    let mut prev_f1 = reference[1];
    for p in pts {
        if p[1] < prev_f1 {
            hv += (reference[0] - p[0]) * (prev_f1 - p[1]);
            prev_f1 = p[1];
        }
    }
    hv
}

/// Exact hypervolume for any number of objectives: the volume that a **minimization** front
/// dominates, up to `reference`. Points that don't dominate the reference are ignored.
///
/// The cost grows quickly with the number of objectives: 100 points take about 0.2 ms with 3
/// objectives, 2 ms with 5 and 60 ms with 7 (Apple M3).
///
/// Uses the WFG algorithm (While, Bradstreet and Barone, 2012): each point adds its own box minus
/// the part that later points already cover, and that part is a hypervolume in one dimension less.
///
/// # Panics
/// If a point and `reference` have different lengths.
pub fn hypervolume(front: &[Vec<f64>], reference: &[f64]) -> f64 {
    assert!(
        front.iter().all(|p| p.len() == reference.len()),
        "hypervolume: every point needs {} values, like the reference point",
        reference.len()
    );
    let inside = |p: &&Vec<f64>| p.iter().zip(reference).all(|(v, r)| v <= r);
    wfg(front.iter().filter(inside).cloned().collect(), reference)
}

/// Hypervolume of points that are all at or below `reference`.
fn wfg(mut points: Vec<Vec<f64>>, reference: &[f64]) -> f64 {
    let (&last_reference, rest) = match reference {
        [] => return 0.0,
        [r] => return points.iter().map(|p| r - p[0]).fold(0.0, f64::max),
        [r0, r1] => return hypervolume_2d(&points, [*r0, *r1]),
        [rest @ .., last] => (last, rest),
    };
    let m = rest.len();
    // Worst last objective first, so every later point covers a point's whole last dimension.
    points.sort_by(|a, b| b[m].total_cmp(&a[m]));
    let mut total = 0.0;
    for (i, p) in points.iter().enumerate() {
        let covered = points[i + 1..]
            .iter()
            .map(|q| q[..m].iter().zip(p).map(|(a, b)| a.max(*b)).collect())
            .collect();
        let own: f64 = rest.iter().zip(p).map(|(r, v)| r - v).product();
        total += (last_reference - p[m]) * (own - wfg(without_dominated(covered), rest));
    }
    total
}

/// The points that no other point is at least as good as everywhere; one copy of duplicates.
fn without_dominated(points: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut kept: Vec<Vec<f64>> = Vec::new();
    let covers = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x <= y);
    for p in points {
        if !kept.iter().any(|k| covers(k, &p)) {
            kept.retain(|k| !covers(&p, k));
            kept.push(p);
        }
    }
    kept
}

/// Inverted Generational Distance: mean distance from each reference-set point to the
/// nearest point in `front`. Lower is better; 0 means the front covers the reference set.
pub fn igd(front: &[Vec<f64>], reference_set: &[Vec<f64>]) -> f64 {
    mean_nearest(front, reference_set, euclidean)
}

/// IGD+ (Ishibuchi et al., 2015): like [`igd`], but only counts the objectives in which the front
/// point is worse than the reference point. Unlike IGD, it never prefers a dominated front, so use
/// it when the reference set is only an approximation of the true front.
pub fn igd_plus(front: &[Vec<f64>], reference_set: &[Vec<f64>]) -> f64 {
    mean_nearest(front, reference_set, |p, r| {
        p.iter().zip(r).map(|(x, y)| (x - y).max(0.0).powi(2)).sum::<f64>().sqrt()
    })
}

/// Mean over `reference_set` of the smallest `distance(front point, reference point)`.
fn mean_nearest(front: &[Vec<f64>], reference_set: &[Vec<f64>], distance: impl Fn(&[f64], &[f64]) -> f64) -> f64 {
    if front.is_empty() || reference_set.is_empty() {
        return f64::INFINITY;
    }
    let nearest = |r: &Vec<f64>| front.iter().map(|p| distance(p, r)).fold(f64::INFINITY, f64::min);
    reference_set.iter().map(nearest).sum::<f64>() / reference_set.len() as f64
}

/// Spacing metric (Schott): standard deviation of each point's distance to its nearest
/// neighbour in the front. Lower means more uniform spread. Needs at least 2 points.
pub fn spacing(front: &[Vec<f64>]) -> f64 {
    let n = front.len();
    if n < 2 {
        return 0.0;
    }
    let d: Vec<f64> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| j != i)
                .map(|j| euclidean(&front[i], &front[j]))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let mean = d.iter().sum::<f64>() / n as f64;
    let var = d.iter().map(|di| (di - mean).powi(2)).sum::<f64>() / n as f64;
    var.sqrt()
}

fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hypervolume_2d() {
        // Two non-dominated points, reference (5,5): union area = 7 (worked by hand).
        let front = vec![vec![1.0, 4.0], vec![2.0, 3.0]];
        assert!((hypervolume_2d(&front, [5.0, 5.0]) - 7.0).abs() < 1e-9);
        // Single point rectangle.
        assert!((hypervolume_2d(&[vec![1.0, 1.0]], [3.0, 3.0]) - 4.0).abs() < 1e-9);
        // Empty / all-dominated-by-reference front → 0.
        assert_eq!(hypervolume_2d(&[], [5.0, 5.0]), 0.0);
        assert_eq!(hypervolume_2d(&[vec![9.0, 9.0]], [5.0, 5.0]), 0.0);
    }

    #[test]
    fn test_igd() {
        // Front sitting exactly on the reference set → IGD 0.
        let refset = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        assert!(igd(&refset, &refset) < 1e-12);
        // One reference point at distance 1 from the nearest front point.
        let front = vec![vec![0.0, 0.0]];
        let refs = vec![vec![0.0, 1.0]];
        assert!((igd(&front, &refs) - 1.0).abs() < 1e-9);
        assert_eq!(igd(&[], &refs), f64::INFINITY);
    }

    #[test]
    fn test_spacing() {
        // Evenly spaced collinear points → zero spacing variance.
        let front = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![2.0, 0.0]];
        assert!(spacing(&front) < 1e-9);
        assert_eq!(spacing(&[vec![0.0, 0.0]]), 0.0);
    }

    /// With reference point (1.1, 1.1) the whole ZDT1 front has hypervolume 1.21 - 1/3 and ZDT2
    /// 1.21 - 2/3 (the reference box minus the area under the curve). A finite front approaches
    /// that from below and never exceeds it.
    #[test]
    fn hypervolume_matches_the_exact_integral() {
        type Curve = fn(f64) -> f64;
        let curves: [(Curve, f64); 2] =
            [(|f| 1.0 - f.sqrt(), 1.21 - 1.0 / 3.0), (|f| 1.0 - f * f, 1.21 - 2.0 / 3.0)];
        for (f2, exact) in curves {
            let mut previous = 0.0;
            for n in [10, 100, 10_000] {
                let front: Vec<Vec<f64>> =
                    (0..=n).map(|i| i as f64 / n as f64).map(|f1| vec![f1, f2(f1)]).collect();
                let hv = hypervolume_2d(&front, [1.1, 1.1]);
                assert!(hv > previous && hv < exact, "{n} points: {hv} (exact {exact})");
                previous = hv;
            }
            assert!(exact - previous < 1e-3, "10,000 points still {} short", exact - previous);
        }
    }

    /// Fronts with known volumes: with reference 1.1, DTLZ2's sphere octant has 1.331 - pi/6 and
    /// DTLZ1's simplex 1.331 - 0.5³/6. A finite front approaches them from below.
    #[test]
    fn hypervolume_in_three_dimensions_matches_the_exact_integral() {
        let sphere = |p: &Vec<f64>| {
            let norm = p.iter().map(|v| v * v).sum::<f64>().sqrt();
            p.iter().map(|v| v / norm).collect::<Vec<f64>>()
        };
        let simplex = |p: &Vec<f64>| p.iter().map(|v| v / 2.0).collect::<Vec<f64>>();
        for (exact, sampled) in [
            (1.331 - std::f64::consts::PI / 6.0, &sphere as &dyn Fn(&Vec<f64>) -> Vec<f64>),
            (1.331 - 0.125 / 6.0, &simplex),
        ] {
            let mut previous = 0.0;
            for divisions in [4, 12, 40] {
                let front: Vec<Vec<f64>> =
                    crate::nsga3::das_dennis(3, divisions).iter().map(sampled).collect();
                let hv = hypervolume(&front, &[1.1; 3]);
                assert!(hv > previous && hv < exact, "{divisions} divisions: {hv} (exact {exact})");
                previous = hv;
            }
            assert!(exact - previous < 0.03, "still {} short", exact - previous);
        }
    }

    /// Integer points in a small box: the hypervolume is the number of dominated unit cells.
    #[test]
    fn hypervolume_counts_unit_cells() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::SmallRng::seed_from_u64(5);
        for case in 0..200 {
            let m = 1 + case % 5;
            // Values up to 5 with reference 4, so some points lie outside and many repeat.
            let front: Vec<Vec<f64>> = (0..rng.gen_range(0..12))
                .map(|_| (0..m).map(|_| rng.gen_range(0..=5) as f64).collect())
                .collect();
            let cells = (0..4usize.pow(m as u32))
                .filter(|cell| {
                    let corner = |i: usize| (cell / 4usize.pow(i as u32) % 4) as f64;
                    front.iter().any(|p| (0..m).all(|i| p[i] <= corner(i)))
                })
                .count();
            assert_eq!(hypervolume(&front, &vec![4.0; m]), cells as f64, "{front:?}");
        }
    }

    #[test]
    fn igd_plus_ignores_objectives_that_are_better() {
        let reference = vec![vec![1.0, 1.0]];
        assert_eq!(igd_plus(&[vec![0.0, 0.5]], &reference), 0.0);
        assert_eq!(igd_plus(&[vec![0.0, 3.0]], &reference), 2.0);
        assert_eq!(igd_plus(&[], &reference), f64::INFINITY);
    }
}
