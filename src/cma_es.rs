//! CMA-ES, for one objective over real variables.
//!
//! It learns how the variables interact and at what scale, so it converges on smooth problems far
//! more precisely than a genetic algorithm. With many local optima, or with integer, binary or
//! permutation variables, use [`NSGAII`](crate::genetic_algorithms_v2::NSGAII), which also takes a
//! single objective.
//!
//! ```
//! use puggles::{cma_es::CmaEs, core::*, gatypes::*, genetic_algorithms_v2::ExecutionMode};
//! use std::sync::Arc;
//!
//! let rosenbrock = |x: &Vec<f64>| {
//!     vec![x.windows(2).map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2)).sum()]
//! };
//! let types = vec![SolutionDataTypes::Real(Real::new(Some(-2.0), Some(2.0))); 5];
//! let problem = Problem::new(5, 1, None, None, None, types, rosenbrock);
//! let mut es = CmaEs::try_new(Arc::new(problem), ExecutionMode::Sequential).unwrap().with_seed(1);
//! es.run(10_000);
//! assert!(es.get_archive()[0].objective_fitness_values[0] < 1e-10);
//! ```
//!
//! The update is Hansen's (<https://arxiv.org/abs/1604.00772>), including the negative weights for
//! the worst solutions, with a Cholesky factor of the covariance matrix in place of its
//! eigenvectors, as in Krause, Arbonès and Igel (NeurIPS 2016).
//! When the search stalls it restarts elsewhere with twice the population (Auger and Hansen, 2005).
//! Memory and time per solution grow with the square of the number of variables, and each
//! generation adds a cubic step: comfortable for hundreds of variables, not for thousands.

use crate::core::{initial_population, BatchEvaluator, ConfigError, Problem, Solution};
use crate::gatypes::SolutionDataTypes;
use crate::genetic_algorithms_v2::{
    describe_execution, evaluate_routed, store_told, unevaluated_solutions, ExecutionInfo, ExecutionMode,
    GenerationTimes,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// Variables are searched on a line that folds onto their range (scaled to 0..1) with this much
/// rounding at both ends, so that a bound is reached smoothly instead of by clipping.
const MARGIN: f64 = 0.05;

/// The point of 0..1 that `t`, anywhere on the line, stands for. The identity away from the ends.
fn fold(t: f64) -> f64 {
    let width = 1.0 + 2.0 * MARGIN;
    let t = (t + MARGIN).rem_euclid(2.0 * width);
    let t = if t > width { 2.0 * width - t } else { t } - MARGIN;
    let end = |d: f64| (d + MARGIN).powi(2) / (4.0 * MARGIN);
    let folded = if t < MARGIN {
        end(t)
    } else if t > 1.0 - MARGIN {
        1.0 - end(1.0 - t)
    } else {
        t
    };
    folded.clamp(0.0, 1.0)
}

/// The `t` closest to the middle with `fold(t) == x`.
fn unfold(x: f64) -> f64 {
    let end = |d: f64| 2.0 * (MARGIN * d).sqrt() - MARGIN;
    if x < MARGIN {
        end(x)
    } else if x > 1.0 - MARGIN {
        1.0 - end(1.0 - x)
    } else {
        x
    }
}

/// Lower-triangular `a` with `a aᵀ = c` (row-major, `n` by `n`), or `None` when `c` is no longer
/// safely positive definite.
fn cholesky(c: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = a[i * n..i * n + j].iter().zip(&a[j * n..j * n + j]).map(|(x, y)| x * y).sum();
            let rest = c[i * n + j] - dot;
            if i == j {
                // Written so that NaN fails too.
                if rest.is_nan() || rest <= 1e-14 * c[i * n + i] {
                    return None;
                }
                a[i * n + i] = rest.sqrt();
            } else {
                a[i * n + j] = rest / a[j * n + j];
            }
        }
    }
    Some(a)
}

/// Constants that follow from the number of variables and the population size.
struct Rates {
    /// Weight of each solution, best first. The better half adds up to 1 and moves the mean; the
    /// worse half is negative and only shrinks the covariance in its directions ("active" CMA-ES).
    weights: Vec<f64>,
    mu_eff: f64,
    c_sigma: f64,
    d_sigma: f64,
    c_c: f64,
    c_1: f64,
    c_mu: f64,
    /// Expected length of a standard normal vector.
    chi: f64,
}

impl Rates {
    fn new(n: usize, population: usize) -> Self {
        let raw = (1..=population).map(|i| ((population as f64 + 1.0) / 2.0).ln() - (i as f64).ln());
        let mut weights: Vec<f64> = raw.collect();
        let (good, bad) = weights.split_at_mut(population / 2);
        let sums = |w: &[f64]| (w.iter().sum::<f64>().abs(), w.iter().map(|w| w * w).sum::<f64>());
        let ((good_sum, good_squares), (bad_sum, bad_squares)) = (sums(good), sums(bad));
        let mu_eff = good_sum * good_sum / good_squares;
        let n = n as f64;
        let c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0);
        let c_1 = 2.0 / ((n + 1.3).powi(2) + mu_eff);
        let c_mu = (1.0 - c_1).min(2.0 * (0.25 + mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0).powi(2) + mu_eff));
        // The most the negative weights may add up to with the covariance still positive definite.
        let bad_total = (1.0 + c_1 / c_mu)
            .min(1.0 + 2.0 * (bad_sum * bad_sum / bad_squares) / (mu_eff + 2.0))
            .min((1.0 - c_1 - c_mu) / (n * c_mu));
        good.iter_mut().for_each(|w| *w /= good_sum);
        bad.iter_mut().for_each(|w| *w *= bad_total / bad_sum);
        Rates {
            weights,
            mu_eff,
            c_sigma,
            d_sigma: 1.0 + 2.0 * (((mu_eff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma,
            c_c: (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n),
            c_1,
            c_mu,
            chi: n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)),
        }
    }
}

/// The normal distribution solutions are drawn from, and what it needs to adapt.
struct Distribution {
    mean: Vec<f64>,
    sigma: f64,
    covariance: Vec<f64>,
    /// Cholesky factor of `covariance`.
    factor: Vec<f64>,
    path_sigma: Vec<f64>,
    path_c: Vec<f64>,
    generations: usize,
    /// The best value of every generation since the last restart.
    best: Vec<f64>,
    /// Spread of the values in the first generation, the scale for "no longer improving".
    first_spread: f64,
}

impl Distribution {
    fn new(mean: Vec<f64>, sigma: f64) -> Self {
        let n = mean.len();
        let identity: Vec<f64> = (0..n * n).map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 }).collect();
        Distribution {
            mean,
            sigma,
            covariance: identity.clone(),
            factor: identity,
            path_sigma: vec![0.0; n],
            path_c: vec![0.0; n],
            generations: 0,
            best: Vec::new(),
            first_spread: 0.0,
        }
    }

    /// `factor * z`: a step with the learned covariance.
    fn step(&self, z: &[f64]) -> Vec<f64> {
        let n = z.len();
        (0..n).map(|i| self.factor[i * n..=i * n + i].iter().zip(z).map(|(a, z)| a * z).sum()).collect()
    }

    /// Move toward the best solutions of a generation, given as the normal vectors they were all
    /// drawn from, best first. Returns false when the covariance has degenerated.
    fn learn(&mut self, ranked: &[&Vec<f64>], r: &Rates) -> bool {
        let n = self.mean.len();
        let steps: Vec<Vec<f64>> = ranked.iter().map(|z| self.step(z)).collect();
        let average = |vectors: &mut dyn Iterator<Item = &Vec<f64>>| {
            let mut sum = vec![0.0; n];
            for (v, w) in vectors.zip(&r.weights[..r.weights.len() / 2]) {
                sum.iter_mut().zip(v).for_each(|(s, x)| *s += w * x);
            }
            sum
        };
        let z_mean = average(&mut ranked.iter().copied());
        let y_mean = average(&mut steps.iter());

        self.generations += 1;
        self.mean.iter_mut().zip(&y_mean).for_each(|(m, y)| *m += self.sigma * y);

        let gain = (r.c_sigma * (2.0 - r.c_sigma) * r.mu_eff).sqrt();
        self.path_sigma.iter_mut().zip(&z_mean).for_each(|(p, z)| *p = (1.0 - r.c_sigma) * *p + gain * z);
        let length = self.path_sigma.iter().map(|p| p * p).sum::<f64>().sqrt();
        // Don't stretch the covariance while sigma still has to grow.
        let settled = (1.0 - (1.0 - r.c_sigma).powi(2 * self.generations.min(1 << 20) as i32)).sqrt();
        let steady = length / settled < (1.4 + 2.0 / (n as f64 + 1.0)) * r.chi;

        let gain = if steady { (r.c_c * (2.0 - r.c_c) * r.mu_eff).sqrt() } else { 0.0 };
        self.path_c.iter_mut().zip(&y_mean).for_each(|(p, y)| *p = (1.0 - r.c_c) * *p + gain * y);
        let total: f64 = r.weights.iter().sum();
        let keep = 1.0 - r.c_1 - r.c_mu * total + if steady { 0.0 } else { r.c_1 * r.c_c * (2.0 - r.c_c) };
        // Bad steps count by direction only, however long they were.
        let weigh = |(w, z): (&f64, &&Vec<f64>)| {
            if *w < 0.0 { w * n as f64 / z.iter().map(|z| z * z).sum::<f64>().max(1e-300) } else { *w }
        };
        let weights: Vec<f64> = r.weights.iter().zip(ranked).map(weigh).collect();
        for i in 0..n {
            for j in 0..=i {
                let spread: f64 = steps.iter().zip(&weights).map(|(y, w)| w * y[i] * y[j]).sum();
                let c = &mut self.covariance[i * n + j];
                *c = keep * *c + r.c_1 * self.path_c[i] * self.path_c[j] + r.c_mu * spread;
            }
        }
        self.sigma *= ((r.c_sigma / r.d_sigma) * (length / r.chi - 1.0)).exp();
        match cholesky(&self.covariance, n) {
            Some(factor) => {
                self.factor = factor;
                true
            }
            None => false,
        }
    }

    /// Whether more generations from here are pointless. `values`: this generation's best half,
    /// best first.
    fn stalled(&mut self, values: &[f64], population: usize) -> bool {
        let n = self.mean.len();
        let (low, high) = (values[0], values[values.len() - 1]);
        if self.generations == 1 {
            self.first_spread = if (high - low).is_finite() { high - low } else { 0.0 };
        }
        self.best.push(low);
        let window = 10 + (30 * n).div_ceil(population);
        let flat = self.best.len() > window && {
            let recent = self.best[self.best.len() - window..].iter();
            let (low, high) = recent.fold((low, high), |(l, h), &v| (l.min(v), h.max(v)));
            let spread = high - low; // NaN when every value is infinite
            spread.is_nan() || spread <= (1e-13 * low.abs()).max(1e-20 * self.first_spread)
        };
        let widest = (0..n).map(|i| self.covariance[i * n + i]).fold(0.0, f64::max).sqrt();
        let too_long = 100 + 150 * (n + 3) * (n + 3) / (population as f64).sqrt() as usize;
        let step = self.sigma * widest;
        flat || step.is_nan() || step <= 1e-13 || self.generations > too_long
    }
}

/// CMA-ES with restarts. See the [module docs](self).
pub struct CmaEs {
    pub problem: Arc<Problem>,
    execution_mode: ExecutionMode,
    batch_evaluator: Option<Box<dyn BatchEvaluator>>,
    auto_mode: OnceLock<(ExecutionMode, String)>,
    rng: SmallRng,
    sigma: f64,
    population_size: usize,
    rates: Rates,
    distribution: Distribution,
    restarts: usize,
    /// Solutions to evaluate before the first generation, which then starts at the best of them.
    initial: Vec<Vec<f64>>,
    /// The current generation, of which the first `done` are evaluated.
    generation: Vec<Solution>,
    done: usize,
    /// The normal vector behind each solution; empty for `initial`.
    normals: Vec<Vec<f64>>,
    /// Solutions returned by [`ask`](Self::ask) and not yet told.
    asked: Vec<Solution>,
    /// The best feasible solution so far, if any.
    archive: Vec<Solution>,
    nfe: usize,
    times: GenerationTimes,
}

impl CmaEs {
    /// Fails unless the problem has one objective and only real variables.
    pub fn try_new(problem: Arc<Problem>, execution_mode: ExecutionMode) -> Result<Self, ConfigError> {
        if problem.number_of_objectives != 1 {
            return Err(ConfigError::new(format!(
                "CMA-ES takes one objective, and this problem has {}; use NSGA-II or NSGA-III",
                problem.number_of_objectives
            )));
        }
        let real = |t: &SolutionDataTypes| matches!(t, SolutionDataTypes::Real(_));
        if problem.solution_length == 0
            || problem.encoding != crate::core::Encoding::PerGene
            || !problem.solution_data_types.iter().all(real)
        {
            return Err(ConfigError::new(
                "CMA-ES takes only real variables; use NSGA-II for integer, binary or permutation variables",
            ));
        }
        let n = problem.solution_length;
        let population_size = 4 + (3.0 * (n as f64).ln()) as usize;
        let mut es = CmaEs {
            problem,
            execution_mode,
            batch_evaluator: None,
            auto_mode: OnceLock::new(),
            rng: SmallRng::from_entropy(),
            sigma: 0.3,
            population_size,
            rates: Rates::new(n, population_size),
            distribution: Distribution::new(vec![0.5; n], 0.3),
            restarts: 0,
            initial: Vec::new(),
            generation: Vec::new(),
            done: 0,
            normals: Vec::new(),
            asked: Vec::new(),
            archive: Vec::new(),
            nfe: 0,
            times: GenerationTimes::default(),
        };
        es.start_anywhere();
        Ok(es)
    }

    /// Seed every source of randomness, so that the run can be repeated.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = SmallRng::seed_from_u64(seed);
        self.start_anywhere();
        self
    }

    /// The initial step size, as a fraction of each variable's range (default 0.3). Use a smaller
    /// one to search near [`with_initial_solutions`](Self::with_initial_solutions).
    pub fn with_sigma(mut self, sigma: f64) -> Result<Self, ConfigError> {
        if !(sigma > 0.0 && sigma <= 1.0) {
            return Err(ConfigError::new(format!("sigma must be above 0 and at most 1, got {sigma}")));
        }
        self.sigma = sigma;
        self.distribution.sigma = sigma;
        Ok(self)
    }

    /// Solutions per generation until the first restart (default `4 + 3 ln(n)`). A larger population
    /// copes better with local optima and noise, and gives more solutions to evaluate in parallel.
    pub fn with_population_size(mut self, size: usize) -> Result<Self, ConfigError> {
        if size < 4 {
            return Err(ConfigError::new(format!("CMA-ES needs a population of at least 4, got {size}")));
        }
        self.population_size = size;
        self.rates = Rates::new(self.problem.solution_length, size);
        Ok(self)
    }

    /// Evaluate these solutions first and start the search at the best of them.
    pub fn with_initial_solutions(mut self, solutions: Vec<Vec<f64>>) -> Result<Self, ConfigError> {
        solutions.iter().try_for_each(|x| self.problem.check_solution(x))?;
        self.initial = solutions;
        Ok(self)
    }

    /// Evaluate each generation as one batch on a device; needs [`ExecutionMode::GPU`] or
    /// [`ExecutionMode::Auto`]. Takes a `GpuEvaluator`, a `RowScanEvaluator` or your own.
    pub fn with_batch_evaluator(mut self, evaluator: impl BatchEvaluator + 'static) -> Self {
        self.batch_evaluator = Some(Box::new(evaluator));
        self
    }

    /// The best feasible solution so far, or nothing if there is none.
    pub fn get_archive(&self) -> &[Solution] {
        &self.archive
    }

    /// The evaluated solutions of the current generation.
    pub fn population(&self) -> &[Solution] {
        &self.generation[..self.done]
    }

    pub fn get_nfe(&self) -> usize {
        self.nfe
    }

    /// How often the search stalled and started again with a doubled population.
    pub fn restarts(&self) -> usize {
        self.restarts
    }

    /// Where evaluations run, and the reason for any fallback.
    pub fn execution_info(&self) -> ExecutionInfo {
        describe_execution(&self.problem, self.execution_mode, self.batch_evaluator.as_deref(), &self.auto_mode)
    }

    /// Solutions evaluated on the GPU so far, when a batch evaluator is attached.
    pub fn gpu_evaluations(&self) -> Option<usize> {
        self.batch_evaluator.as_ref().map(|gpu| gpu.evaluated_count())
    }

    /// Time spent in each phase of the most recent generation.
    pub fn last_generation_times(&self) -> GenerationTimes {
        self.times
    }

    /// Run until `max_nfe` evaluations are spent. Continues where the last call stopped.
    pub fn run(&mut self, max_nfe: usize) {
        self.run_with(max_nfe, |_| true);
    }

    /// [`run`](Self::run), calling `on_generation` after every generation. Return `false` from it
    /// to stop early.
    pub fn run_with(&mut self, max_nfe: usize, mut on_generation: impl FnMut(&mut Self) -> bool) {
        self.asked.clear();
        while self.nfe < max_nfe {
            let mut batch = self.next_batch(max_nfe - self.nfe);
            let started = Instant::now();
            let device = self.batch_evaluator.as_deref();
            evaluate_routed(&mut batch, &self.problem, self.execution_mode, device, &self.auto_mode);
            self.times.evaluation = started.elapsed().as_secs_f64();
            if self.absorb(batch) && !on_generation(self) {
                break;
            }
        }
    }

    /// The next solutions to evaluate yourself: at most `max_solutions` of the current generation.
    /// See [`NSGAII::ask`](crate::genetic_algorithms_v2::NSGAII::ask).
    pub fn ask(&mut self, max_solutions: usize) -> Vec<Vec<f64>> {
        self.asked = self.next_batch(max_solutions);
        unevaluated_solutions(&self.asked)
    }

    /// Report the outputs of the solutions [`ask`](Self::ask) returned.
    /// See [`NSGAII::tell`](crate::genetic_algorithms_v2::NSGAII::tell).
    pub fn tell(&mut self, outputs: Vec<Vec<f64>>) -> Result<(), ConfigError> {
        store_told(&mut self.asked, outputs)?;
        let batch = std::mem::take(&mut self.asked);
        self.absorb(batch);
        Ok(())
    }

    /// Search from a random point.
    fn start_anywhere(&mut self) {
        let mean = (0..self.problem.solution_length).map(|_| self.rng.gen()).collect();
        self.distribution = Distribution::new(mean, self.sigma);
    }

    /// Copies of the next unevaluated solutions, from a new generation if this one is finished.
    fn next_batch(&mut self, max: usize) -> Vec<Solution> {
        if self.done == self.generation.len() {
            let started = Instant::now();
            self.done = 0;
            if self.initial.is_empty() {
                self.sample();
            } else {
                let given = std::mem::take(&mut self.initial);
                self.normals.clear();
                self.generation = initial_population(&self.problem, given.len(), &given, &mut self.rng);
            }
            self.times.variation = started.elapsed().as_secs_f64();
        }
        self.generation[self.done..].iter().take(max).cloned().collect()
    }

    /// Draw a generation from the distribution.
    fn sample(&mut self) {
        let n = self.problem.solution_length;
        self.normals = (0..self.population_size)
            .map(|_| (0..n).map(|_| standard_normal(&mut self.rng)).collect())
            .collect();
        let points: Vec<Vec<f64>> = self
            .normals
            .iter()
            .map(|z| {
                let step = self.distribution.step(z);
                let line = self.distribution.mean.iter().zip(&step).map(|(m, y)| m + self.distribution.sigma * y);
                line.zip(&self.problem.solution_data_types)
                    .map(|(t, kind)| {
                        let (low, high) = bounds(kind);
                        (low + fold(t) * (high - low)).clamp(low, high)
                    })
                    .collect()
            })
            .collect();
        self.generation = initial_population(&self.problem, points.len(), &points, &mut self.rng);
    }

    /// Take back an evaluated batch. Returns whether it completed the generation.
    fn absorb(&mut self, batch: Vec<Solution>) -> bool {
        self.nfe += batch.len();
        for solution in batch {
            if solution.feasible && !value(&solution).is_nan() {
                let better = self.archive.first().is_none_or(|best| value(&solution) < value(best));
                if better {
                    self.archive = vec![solution.clone()];
                }
            }
            self.generation[self.done] = solution;
            self.done += 1;
        }
        if self.done < self.generation.len() {
            return false;
        }
        let started = Instant::now();
        let mut order: Vec<usize> = (0..self.generation.len()).collect();
        order.sort_by(|&a, &b| rank_key(&self.generation[a]).partial_cmp(&rank_key(&self.generation[b])).expect("no NaN"));
        if self.normals.is_empty() {
            // These were given: start at the best.
            let scaled = self.generation[order[0]].solution.iter().zip(&self.problem.solution_data_types);
            let mean = scaled.map(|(x, kind)| {
                let (low, high) = bounds(kind);
                if high > low { unfold((x - low) / (high - low)) } else { 0.5 }
            });
            self.distribution = Distribution::new(mean.collect(), self.sigma);
        } else {
            let ranked: Vec<&Vec<f64>> = order.iter().map(|&i| &self.normals[i]).collect();
            let sound = self.distribution.learn(&ranked, &self.rates);
            // Total violation while nothing is feasible, and the objective after that.
            let values: Vec<f64> = order[..order.len() / 2]
                .iter()
                .map(|&i| rank_key(&self.generation[i]))
                .map(|(violation, value)| if violation > 0.0 { violation } else { value })
                .collect();
            if self.distribution.stalled(&values, self.population_size) || !sound {
                self.restarts += 1;
                self.population_size *= 2;
                self.rates = Rates::new(self.problem.solution_length, self.population_size);
                self.start_anywhere();
            }
        }
        self.times.selection = started.elapsed().as_secs_f64();
        true
    }
}

fn bounds(kind: &SolutionDataTypes) -> (f64, f64) {
    match kind {
        SolutionDataTypes::Real(r) => (r.lower_bound.expect("checked"), r.upper_bound.expect("checked")),
        _ => unreachable!("only real variables are accepted"),
    }
}

/// The objective, negated if it is maximized.
fn value(solution: &Solution) -> f64 {
    let maximize = solution.problem.direction.as_ref().is_some_and(|d| d[0] == 1);
    let value = solution.objective_fitness_values[0];
    if maximize { -value } else { value }
}

/// Smaller is better: total constraint violation, then the objective. NaN is worst of all.
fn rank_key(solution: &Solution) -> (f64, f64) {
    let worst = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
    let value = value(solution);
    if value.is_nan() {
        return (f64::INFINITY, f64::INFINITY);
    }
    (if solution.feasible { 0.0 } else { worst(solution.constraint_violation_magnitude).max(f64::MIN_POSITIVE) }, value)
}

/// One draw from the standard normal distribution (Box–Muller).
fn standard_normal(rng: &mut SmallRng) -> f64 {
    let (u, v): (f64, f64) = (rng.gen(), rng.gen());
    (-2.0 * (1.0 - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gatypes::{Integer, Real};

    fn es(n: usize, low: f64, high: f64, f: impl Fn(&Vec<f64>) -> f64 + Send + Sync + 'static) -> CmaEs {
        let types = vec![SolutionDataTypes::Real(Real::new(Some(low), Some(high))); n];
        let problem = Problem::new(n, 1, None, None, None, types, move |x| vec![f(x)]);
        CmaEs::try_new(Arc::new(problem), ExecutionMode::Sequential).unwrap()
    }

    fn best(es: &CmaEs) -> f64 {
        es.get_archive()[0].objective_fitness_values[0]
    }

    #[test]
    fn fold_stays_inside_and_unfold_inverts_it() {
        for i in -3_000..=3_000 {
            let t = f64::from(i) / 1_000.0;
            let x = fold(t);
            assert!((0.0..=1.0).contains(&x));
            assert!((fold(unfold(x)) - x).abs() < 1e-12, "{t}");
            assert!((fold(t + 1e-6) - x).abs() < 1.1e-6, "a jump at {t}");
            if (MARGIN..=1.0 - MARGIN).contains(&t) {
                assert!((x - t).abs() < 1e-12);
            }
        }
        assert_eq!((fold(-MARGIN), fold(1.0 + MARGIN)), (0.0, 1.0));
    }

    #[test]
    fn cholesky_factors_or_refuses() {
        let a = cholesky(&[4.0, 2.0, 2.0, 5.0], 2).unwrap();
        assert_eq!(a, [2.0, 0.0, 1.0, 2.0]);
        assert!(cholesky(&[1.0, 1.0, 1.0, 1.0], 2).is_none());
        assert!(cholesky(&[f64::NAN], 1).is_none());
    }

    #[test]
    fn solves_smooth_problems_precisely() {
        for seed in 0..5 {
            // Ill-conditioned, and rotated by neighbouring sums so that no variable stands alone.
            let ellipsoid = |x: &Vec<f64>| {
                (0..10).map(|i| 10f64.powf(4.0 * i as f64 / 9.0) * (x[i] + x[(i + 1) % 10] * 0.5 - 0.3).powi(2)).sum()
            };
            let rosenbrock =
                |x: &Vec<f64>| x.windows(2).map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2)).sum();
            let mut a = es(10, -1.0, 1.0, ellipsoid).with_seed(seed);
            a.run(10_000);
            assert!(best(&a) < 1e-10, "ellipsoid, seed {seed}: {}", best(&a));
            let mut b = es(5, -2.0, 2.0, rosenbrock).with_seed(seed);
            b.run(20_000);
            assert!(best(&b) < 1e-10, "rosenbrock, seed {seed}: {}", best(&b));
            assert_eq!(b.get_nfe(), 20_000);
        }
    }

    #[test]
    fn reaches_an_optimum_on_the_bounds_and_maximizes() {
        let mut a = es(4, 0.0, 3.0, |x| x.iter().sum()).with_seed(1);
        a.run(4_000);
        assert!(best(&a) < 1e-9, "{}", best(&a));
        let types = vec![SolutionDataTypes::Real(Real::new(Some(-1.0), Some(2.0))); 3];
        let p = Problem::new(3, 1, None, None, Some(vec![1]), types, |x| vec![x.iter().sum()]);
        let mut b = CmaEs::try_new(Arc::new(p), ExecutionMode::Sequential).unwrap().with_seed(1);
        b.run(4_000);
        assert!((best(&b) - 6.0).abs() < 1e-9, "{}", best(&b));
    }

    #[test]
    fn respects_constraints() {
        // Minimize x² + y² with x + y >= 1: the optimum is 0.5, on the constraint.
        let types = vec![SolutionDataTypes::Real(Real::new(Some(-3.0), Some(3.0))); 2];
        let p = Problem::new(2, 1, None, None, None, types, |x| vec![x[0] * x[0] + x[1] * x[1], 1.0 - x[0] - x[1]])
            .with_constraints(1);
        let mut a = CmaEs::try_new(Arc::new(p), ExecutionMode::Sequential).unwrap().with_seed(2);
        a.run(6_000);
        assert!(a.get_archive()[0].feasible && best(&a) - 0.5 < 1e-3, "{}", best(&a));
        // Nothing feasible: no result, no crash.
        let types = vec![SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))); 2];
        let p = Problem::new(2, 1, None, None, None, types, |x| vec![x[0], 1.0 + x[1]]).with_constraints(1);
        let mut b = CmaEs::try_new(Arc::new(p), ExecutionMode::Sequential).unwrap().with_seed(2);
        b.run(1_000);
        assert!(b.get_archive().is_empty() && b.get_nfe() == 1_000);
    }

    #[test]
    fn restarts_escape_local_optima_and_survive_odd_objectives() {
        let rastrigin = |x: &Vec<f64>| {
            x.iter().map(|v| v * v - 10.0 * (std::f64::consts::TAU * v).cos() + 10.0).sum::<f64>()
        };
        let mut a = es(3, -5.12, 5.12, rastrigin).with_seed(1);
        a.run(30_000);
        assert!(a.restarts() > 0 && best(&a) < 1e-8, "{} after {} restarts", best(&a), a.restarts());
        for f in [|_: &Vec<f64>| 1.0, |_: &Vec<f64>| f64::NAN, |x: &Vec<f64>| if x[0] < 0.5 { f64::INFINITY } else { x[0] }] {
            let mut b = es(2, 0.0, 1.0, f).with_seed(1);
            b.run(3_000);
            assert_eq!(b.get_nfe(), 3_000);
        }
    }

    #[test]
    fn seeds_ask_and_tell_and_initial_solutions() {
        let sphere = |x: &Vec<f64>| x.iter().map(|v| (v - 0.2).powi(2)).sum::<f64>();
        let make = || es(4, -1.0, 1.0, sphere).with_seed(7);
        let (mut a, mut b, mut c) = (make(), make(), make());
        a.run(1_003);
        b.run(1_003);
        // Batches of any size give the same run.
        while c.get_nfe() < 1_003 {
            let asked = c.ask((1_003 - c.get_nfe()).min(3));
            assert_eq!(asked, c.ask(3)[..asked.len()], "asking again returns the same");
            let asked = c.ask(asked.len());
            c.tell(asked.iter().map(|x| vec![sphere(x)]).collect()).unwrap();
        }
        assert_eq!(a.get_archive()[0].solution, b.get_archive()[0].solution);
        assert_eq!(a.get_archive()[0].solution, c.get_archive()[0].solution);
        assert!(c.tell(vec![]).is_err(), "nothing was asked");

        let given = vec![vec![0.9, 0.9, 0.9, 0.9], vec![0.2, 0.2, 0.2, 0.21]];
        let mut d = make().with_initial_solutions(given.clone()).unwrap().with_sigma(0.01).unwrap();
        assert_eq!(d.ask(usize::MAX), given);
        d.run(100);
        assert!(best(&d) <= sphere(&given[1]));
        assert!(make().with_initial_solutions(vec![vec![2.0; 4]]).is_err());
    }

    #[test]
    fn refuses_what_it_cannot_solve() {
        let try_new = |m, kind| {
            let p = Problem::new(1, m, None, None, None, vec![kind], |x| vec![x[0]]);
            CmaEs::try_new(Arc::new(p), ExecutionMode::Sequential).err().map(|e| e.to_string())
        };
        let real = SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0)));
        assert!(try_new(2, real.clone()).unwrap().contains("NSGA-II"));
        assert!(try_new(1, SolutionDataTypes::Integer(Integer::new(Some(0), Some(3)))).unwrap().contains("NSGA-II"));
        assert!(try_new(1, real).is_none());
        assert!(es(2, 0.0, 1.0, |x| x[0]).with_sigma(0.0).is_err());
        assert!(es(2, 0.0, 1.0, |x| x[0]).with_population_size(3).is_err());
    }
}
