//! Benchmark objective functions, all for minimization.
//!
//! [`dtlz1`] to [`dtlz7`] and [`zdt1`] to [`zdt6`] follow the published definitions, and match
//! pymoo's. The DTLZ functions work for any number of objectives, so pass it in a closure:
//! `|x| dtlz2(x, 3)`. (There is no `zdt5`: it is defined on bit strings.)

use std::f64::consts::PI;

pub fn parabloid_hyper_5(input: &Vec<f64>) -> Vec<f64> {
    let offset = vec![1.0, 2.0, 3.0, 4.0, 1234.0];
    input.iter().zip(offset)
        .map(|(a, b)| (a - b) * (a - b))
        .collect()
}



pub fn parabloid_5(input: &Vec<f64>) -> Vec<f64> {
    let offset = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let result = input.iter().zip(offset)
            .map(|(a, b)| a * a - b)
            .sum(); 
    vec![result]
    
}

pub fn parabloid_5_loc(input: &Vec<f64>) -> Vec<f64> {
    let offset = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let result = input.iter().zip(offset)
            .map(|(a, b)| (a - b) * (a - b))
            .sum(); 
    vec![result]
    
}

pub fn simple_objective(input: &Vec<f64>) -> Vec<f64> {
    // sum of squares
    let result1 = input.iter().map(|x| x * x).sum::<f64>();
    let result2 = input.iter().map(|x| x * x - x ).sum::<f64>();

    vec![result1, result2]
}

pub fn xyz_objective(input: &Vec<f64>) -> Vec<f64> {
    let x = input[0];
    let y = input[1];
    let z = input[2];
    
    let x_squared = x * x;
    let y_squared = y * y; 
    let z_squared: f64 = z * z;
    let v1 = x_squared + y_squared;
    let v2: f64 = x_squared - y_squared - z_squared;
    let result = vec![v1, v2];
    result 
}

/// `x` split into the `M - 1` position variables and the distance variables.
fn split(x: &[f64], number_of_objectives: usize) -> (&[f64], &[f64]) {
    assert!(
        number_of_objectives >= 2 && x.len() >= number_of_objectives,
        "DTLZ needs at least 2 objectives and at least as many variables as objectives \
         (got {number_of_objectives} objectives, {} variables)",
        x.len()
    );
    x.split_at(number_of_objectives - 1)
}

/// The multimodal distance function of DTLZ1 and DTLZ3.
fn rastrigin_distance(x: &[f64]) -> f64 {
    100.0 * x.iter().map(|x| 1.0 + (x - 0.5).powi(2) - (20.0 * PI * (x - 0.5)).cos()).sum::<f64>()
}

fn sphere_distance(x: &[f64]) -> f64 {
    x.iter().map(|x| (x - 0.5).powi(2)).sum()
}

/// A point on the sphere of radius `1 + g`, from angles given as fractions of a right angle.
fn on_sphere(g: f64, angles: impl ExactSizeIterator<Item = f64>) -> Vec<f64> {
    let m = angles.len() + 1;
    let mut f = vec![1.0 + g; m];
    for (i, angle) in angles.enumerate() {
        let (sin, cos) = (angle * PI / 2.0).sin_cos();
        f[..m - 1 - i].iter_mut().for_each(|f| *f *= cos);
        f[m - 1 - i] *= sin;
    }
    f
}

/// DTLZ1 (Deb et al.): `x` in `[0, 1]`, usually `n = M + 4`. The front is `sum(f) = 0.5`.
pub fn dtlz1(x: &[f64], number_of_objectives: usize) -> Vec<f64> {
    let m = number_of_objectives;
    let (position, distance) = split(x, m);
    let mut f = vec![0.5 * (1.0 + rastrigin_distance(distance)); m];
    for (i, x) in position.iter().enumerate() {
        f[..m - 1 - i].iter_mut().for_each(|f| *f *= x);
        f[m - 1 - i] *= 1.0 - x;
    }
    f
}

/// DTLZ2: `x` in `[0, 1]`, usually `n = M + 9`. The front is the unit sphere, `sum(f²) = 1`.
pub fn dtlz2(x: &[f64], number_of_objectives: usize) -> Vec<f64> {
    dtlz4(x, number_of_objectives, 1.0)
}

/// DTLZ3: DTLZ2's front with DTLZ1's many local fronts. `x` in `[0, 1]`, usually `n = M + 9`.
pub fn dtlz3(x: &[f64], number_of_objectives: usize) -> Vec<f64> {
    let (position, distance) = split(x, number_of_objectives);
    on_sphere(rastrigin_distance(distance), position.iter().copied())
}

/// DTLZ4: DTLZ2 with points crowded toward the edges by `x^alpha` (100 in the paper).
pub fn dtlz4(x: &[f64], number_of_objectives: usize, alpha: f64) -> Vec<f64> {
    let (position, distance) = split(x, number_of_objectives);
    on_sphere(sphere_distance(distance), position.iter().map(|x| x.powf(alpha)))
}

/// DTLZ5: the front is a curve. `x` in `[0, 1]`, usually `n = M + 9`.
pub fn dtlz5(x: &[f64], number_of_objectives: usize) -> Vec<f64> {
    let (position, distance) = split(x, number_of_objectives);
    on_curve(sphere_distance(distance), position)
}

/// DTLZ6: DTLZ5 with a distance function that is harder to converge on, zero at `x = 0`.
pub fn dtlz6(x: &[f64], number_of_objectives: usize) -> Vec<f64> {
    let (position, distance) = split(x, number_of_objectives);
    on_curve(distance.iter().map(|x| x.powf(0.1)).sum(), position)
}

fn on_curve(g: f64, position: &[f64]) -> Vec<f64> {
    let bend = |(i, &x): (usize, &f64)| if i == 0 { x } else { (1.0 + 2.0 * g * x) / (2.0 * (1.0 + g)) };
    on_sphere(g, position.iter().enumerate().map(bend))
}

/// DTLZ7: a front in `2^(M-1)` separate pieces. `x` in `[0, 1]`, usually `n = M + 19`.
pub fn dtlz7(x: &[f64], number_of_objectives: usize) -> Vec<f64> {
    let (position, distance) = split(x, number_of_objectives);
    let g = 1.0 + 9.0 * distance.iter().sum::<f64>() / distance.len() as f64;
    let h = number_of_objectives as f64
        - position.iter().map(|x| x / (1.0 + g) * (1.0 + (3.0 * PI * x).sin())).sum::<f64>();
    let mut f = position.to_vec();
    f.push((1.0 + g) * h);
    f
}

/// The first variable and `sum(rest) / (n - 1)`.
fn zdt_split(x: &[f64]) -> (f64, f64) {
    assert!(x.len() >= 2, "ZDT needs at least 2 variables, got {}", x.len());
    (x[0], x[1..].iter().sum::<f64>() / (x.len() - 1) as f64)
}

/// ZDT1 (Zitzler, Deb and Thiele): `x` in `[0, 1]`, usually `n = 30`. Convex front.
pub fn zdt1(x: &[f64]) -> Vec<f64> {
    let (f1, mean) = zdt_split(x);
    let g = 1.0 + 9.0 * mean;
    vec![f1, g * (1.0 - (f1 / g).sqrt())]
}

/// ZDT2: `x` in `[0, 1]`, usually `n = 30`. Concave front.
pub fn zdt2(x: &[f64]) -> Vec<f64> {
    let (f1, mean) = zdt_split(x);
    let g = 1.0 + 9.0 * mean;
    vec![f1, g * (1.0 - (f1 / g).powi(2))]
}

/// ZDT3: `x` in `[0, 1]`, usually `n = 30`. Front in five separate pieces.
pub fn zdt3(x: &[f64]) -> Vec<f64> {
    let (f1, mean) = zdt_split(x);
    let g = 1.0 + 9.0 * mean;
    vec![f1, g * (1.0 - (f1 / g).sqrt() - f1 / g * (10.0 * PI * f1).sin())]
}

/// ZDT4: many local fronts. `x[0]` in `[0, 1]` and **the others in `[-5, 5]`**, usually `n = 10`.
pub fn zdt4(x: &[f64]) -> Vec<f64> {
    let (f1, _) = zdt_split(x);
    let g = 1.0 + x[1..].iter().map(|x| 10.0 + x * x - 10.0 * (4.0 * PI * x).cos()).sum::<f64>();
    vec![f1, g * (1.0 - (f1 / g).sqrt())]
}

/// ZDT6: a concave front with unevenly spread points. `x` in `[0, 1]`, usually `n = 10`.
pub fn zdt6(x: &[f64]) -> Vec<f64> {
    let (x0, mean) = zdt_split(x);
    let f1 = 1.0 - (-4.0 * x0).exp() * (6.0 * PI * x0).sin().powi(6);
    let g = 1.0 + 9.0 * mean.powf(0.25);
    vec![f1, g * (1.0 - (f1 / g).powi(2))]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` variables on a grid that touches 0, 0.5 and 1.
    fn inputs(n: usize) -> impl Iterator<Item = Vec<f64>> {
        (0..50).map(move |k| (0..n).map(|i| ((k * 7 + i * 11) % 21) as f64 / 20.0).collect())
    }

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
    }

    /// Identities that hold at every point, not just on the front.
    #[test]
    fn dtlz_objectives_lie_on_their_surfaces() {
        for m in 2..=6 {
            for x in inputs(m + 5) {
                let distance = &x[m - 1..];
                let norm = |f: Vec<f64>| f.iter().map(|f| f * f).sum::<f64>().sqrt();
                let f = dtlz1(&x, m);
                assert_eq!(f.len(), m);
                close(f.iter().sum(), 0.5 * (1.0 + rastrigin_distance(distance)));
                close(norm(dtlz2(&x, m)), 1.0 + sphere_distance(distance));
                close(norm(dtlz3(&x, m)), 1.0 + rastrigin_distance(distance));
                close(norm(dtlz4(&x, m, 100.0)), 1.0 + sphere_distance(distance));
                close(norm(dtlz5(&x, m)), 1.0 + sphere_distance(distance));
                close(norm(dtlz6(&x, m)), 1.0 + distance.iter().map(|x| x.powf(0.1)).sum::<f64>());
                assert_eq!(dtlz7(&x, m)[..m - 1], x[..m - 1]);
            }
        }
    }

    /// Optimal distance variables put the point on the published front.
    #[test]
    fn optimal_points_are_on_the_published_fronts() {
        for f1 in [0.0, 0.1, 0.25, 0.5, 1.0] {
            let x = [f1, 0.0, 0.0, 0.0];
            close(zdt1(&x)[1], 1.0 - f1.sqrt());
            close(zdt2(&x)[1], 1.0 - f1 * f1);
            close(zdt3(&x)[1], 1.0 - f1.sqrt() - f1 * (10.0 * PI * f1).sin());
            close(zdt4(&x)[1], 1.0 - f1.sqrt());
            let f = zdt6(&x);
            close(f[1], 1.0 - f[0] * f[0]);

            let half = [f1, 0.3, 0.5, 0.5, 0.5];
            close(dtlz1(&half, 3).iter().sum(), 0.5);
            close(dtlz3(&half, 3).iter().map(|f| f * f).sum(), 1.0);
            // DTLZ5's front is the curve where all but the last objective are proportional.
            let f = dtlz5(&half, 3);
            close(f[0], f[1]);
        }
    }

    #[test]
    #[should_panic(expected = "at least as many variables as objectives")]
    fn dtlz_with_too_few_variables_says_so() {
        dtlz2(&[0.5, 0.5], 3);
    }

    #[test]
    fn test_parabloid() { 
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        // let offset = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = parabloid_5(&input);
        println!("RESULT: {:?}",result);
        assert_eq!(result, vec![40.0])

        // Add specific checks based on expected results
    }

    #[test]
    fn test_hyper_parabloid() { 
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        // let offset = vec![1.0, 2.0, 3.0, 4.0, 1000.0];
        let result = parabloid_hyper_5(&input);
        println!("RESULT: {:?}",result);
        assert_eq!(result, vec![0.0, 0.0, 0.0, 0.0, 1510441.0])

        // Add specific checks based on expected results
    }

    #[test]
    fn test_hyper_parabloid_5_loc() { 
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        // let offset = vec![1.0, 2.0, 3.0, 4.0, 1000.0];
        let result = parabloid_5_loc(&input);
        println!("RESULTRR: {:?}",result);
        // assert_eq!(result, vec![0.0, 2.0, 6.0, 12.0, -975.0])

        // Add specific checks based on expected results
    }
}


