use crate::core::{Encoding, Solution};
use crate::gatypes::SolutionDataTypes;
use rand::Rng;
use rand::rngs::SmallRng;

/// Trait for crossover operations. `rng` is threaded through so a seeded run is reproducible.
pub trait Crossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, rng: &mut SmallRng) -> (Solution, Solution);
}

/// Simulated Binary Crossover (SBX) operator
pub struct SimulatedBinaryCrossover {
    /// Probability that each gene is crossed; the others are copied from the parents.
    pub probability: f64,
    pub distribution_index: f64,
}

impl SimulatedBinaryCrossover {
    /// Defaults: each gene is crossed with probability 0.5, distribution index 15 (as in pymoo).
    pub fn new(probability: Option<f64>, distribution_index: Option<f64>) -> Self {
        Self {
            probability: probability.unwrap_or(0.5),
            distribution_index: distribution_index.unwrap_or(15.0),
        }
    }

    fn sbx_crossover(&self, x1: f64, x2: f64, lower: f64, upper: f64, rng: &mut SmallRng) -> (f64, f64) {
        if (x2 - x1).abs() > f64::EPSILON {
            let (mut c1, mut c2) = sbx_children(x1, x2, lower, upper, self.distribution_index, rng.gen());

            if rng.gen::<bool>() {
                std::mem::swap(&mut c1, &mut c2);
            }

            (c1.clamp(lower, upper), c2.clamp(lower, upper))
        } else {
            (x1, x2)
        }
    }
}

/// Bounded SBX (Deb & Agrawal) for one gene: the (lower, upper) child of two distinct parents,
/// given a uniform draw `u` in `[0, 1)`.
fn sbx_children(x1: f64, x2: f64, lower: f64, upper: f64, eta: f64, u: f64) -> (f64, f64) {
    let (y1, y2) = (x1.min(x2), x1.max(x2));
    let gap = y2 - y1;
    // Spread factor for a child with `room` between its parent and the bound on its side.
    let spread = |room: f64| {
        let alpha = 2.0 - (1.0 + 2.0 * room / gap).powf(-(eta + 1.0));
        let t = u * alpha;
        (if t <= 1.0 { t } else { 1.0 / (2.0 - t) }).powf(1.0 / (eta + 1.0))
    };
    let (down, up) = (spread(y1 - lower), spread(upper - y2));
    (0.5 * ((y1 + y2) - down * gap), 0.5 * ((y1 + y2) + up * gap))
}

impl Crossover for SimulatedBinaryCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();
        for (i, solution_type) in parent1.problem.solution_data_types.iter().enumerate() {
            let random_number: f64 = rng.gen();
            if let SolutionDataTypes::Real(real) = solution_type {
            if random_number < self.probability {
                let lower_bound = real.lower_bound.unwrap_or(f64::MIN);
                let upper_bound = real.upper_bound.unwrap_or(f64::MAX);
                let (c1, c2) = self.sbx_crossover(child1.solution[i], child2.solution[i], lower_bound, upper_bound, rng);
                child1.solution[i] = c1;
                child2.solution[i] = c2;
                }
            }
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;
        (child1, child2)
    }
}

pub struct DifferentialEvolutionCrossover {
    pub probability: f64,
    pub scaling_factor: f64,
}

impl DifferentialEvolutionCrossover {
    pub fn new(probability: Option<f64>, scaling_factor: Option<f64>) -> Self {
        Self {
            probability: probability.unwrap_or(0.9),
            scaling_factor: scaling_factor.unwrap_or(0.8),
        }
    }
}

impl Crossover for DifferentialEvolutionCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();

        for (i, solution_type) in parent1.problem.solution_data_types.iter().enumerate() {
            if let SolutionDataTypes::Real(real) = solution_type {
                if rng.gen::<f64>() < self.probability {
                    let lower = real.lower_bound.unwrap_or(f64::MIN);
                    let upper = real.upper_bound.unwrap_or(f64::MAX);
                    let mut c1 = parent1.solution[i] + self.scaling_factor * (parent2.solution[i] - parent1.solution[i]);
                    let mut c2 = parent2.solution[i] + self.scaling_factor * (parent1.solution[i] - parent2.solution[i]);

                    c1 = c1.clamp(lower, upper);
                    c2 = c2.clamp(lower, upper);

                    child1.solution[i] = c1;
                    child2.solution[i] = c2;
                }
            }
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;

        (child1, child2)
    }
}

/// Parent-Centric Crossover operator
pub struct ParentCentricCrossover {
    pub nparents: usize,
    pub noffspring: usize,
    pub eta: f64,
    pub zeta: f64
}

impl Crossover for ParentCentricCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, _rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();

        for (i, solution_type) in parent1.problem.solution_data_types.iter().enumerate() {
            match solution_type {
                SolutionDataTypes::Real(real) => {
                    let lower = real.lower_bound.unwrap_or(f64::MIN);
                    let upper = real.upper_bound.unwrap_or(f64::MAX);
                    let avg = 0.5 * (parent1.solution[i] + parent2.solution[i]);
                    let mut c1 = parent1.solution[i] + self.eta * (avg - parent1.solution[i]);
                    let mut c2 = parent2.solution[i] + self.eta * (avg - parent2.solution[i]);

                    c1 = c1.clamp(lower, upper);
                    c2 = c2.clamp(lower, upper);

                    child1.solution[i] = c1;
                    child2.solution[i] = c2;
                }
                SolutionDataTypes::Integer(integer) => {
                    let lower = integer.lower_bound.unwrap_or(i64::MIN) as f64;
                    let upper = integer.upper_bound.unwrap_or(i64::MAX) as f64;
                    let avg = 0.5 * (parent1.solution[i] + parent2.solution[i]);
                    let mut c1 = parent1.solution[i] + self.eta * (avg - parent1.solution[i]);
                    let mut c2 = parent2.solution[i] + self.eta * (avg - parent2.solution[i]);

                    c1 = c1.round().clamp(lower, upper);
                    c2 = c2.round().clamp(lower, upper);

                    child1.solution[i] = c1;
                    child2.solution[i] = c2;
                }
                _ => {}
            }
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;

        (child1, child2)
    }
}

// Unimodal Distribution Crossover (UDX) operator
pub struct UnimodalDistributionCrossover {
    pub probability: f64,
    pub distribution_index: f64,
    pub nparents: usize,
    pub zeta: f64,
    pub eta: f64

}

impl Crossover for UnimodalDistributionCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, _rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();
        for (i, solution_type) in parent1.problem.solution_data_types.iter().enumerate() {
            if let SolutionDataTypes::Real(real) = solution_type {
                let lower = real.lower_bound.unwrap_or(f64::MIN);
                let upper = real.upper_bound.unwrap_or(f64::MAX);
                let avg = 0.5 * (parent1.solution[i] + parent2.solution[i]);
                let mut c1 = parent1.solution[i] + self.eta * (avg - parent1.solution[i]);
                let mut c2 = parent2.solution[i] + self.eta * (avg - parent2.solution[i]);

                c1 = c1.clamp(lower, upper);
                c2 = c2.clamp(lower, upper);

                child1.solution[i] = c1;
                child2.solution[i] = c2;
            }
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;
        (child1, child2)
    }
}

// Blend Crossover (BLX) operator
pub struct BlendCrossover {
    pub probability: f64,
    pub alpha: f64,
}

impl Crossover for BlendCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, _rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();
        for (i, solution_type) in parent1.problem.solution_data_types.iter().enumerate() {
            if let SolutionDataTypes::Real(real) = solution_type {
                let lower = real.lower_bound.unwrap_or(f64::MIN);
                let upper = real.upper_bound.unwrap_or(f64::MAX);
                let mut c1 = 0.5 * (1.0 + self.alpha) * parent1.solution[i] + 0.5 * (1.0 - self.alpha) * parent2.solution[i];
                let mut c2 = 0.5 * (1.0 + self.alpha) * parent2.solution[i] + 0.5 * (1.0 - self.alpha) * parent1.solution[i];

                c1 = c1.clamp(lower, upper);
                c2 = c2.clamp(lower, upper);

                child1.solution[i] = c1;
                child2.solution[i] = c2;
            }
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;
        (child1, child2)
    }
}

/// Uniform crossover for Integer and BitBinary genes: each gene is independently swapped
/// between the two children with probability `probability` (0.5 = textbook uniform).
/// Real genes are left to the real-valued operator.
pub struct UniformCrossover {
    /// Per-gene swap probability. 1.0 swaps every gene, which just exchanges the parents —
    /// keep it at 0.5 unless you know why you want otherwise.
    pub probability: f64,
}

impl Crossover for UniformCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();

        for (i, solution_type) in parent1.problem.solution_data_types.iter().enumerate() {
            if matches!(solution_type, SolutionDataTypes::Real(_)) {
                continue;
            }
            if rng.gen::<f64>() < self.probability {
                child1.solution[i] = parent2.solution[i];
                child2.solution[i] = parent1.solution[i];
            }
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;
        (child1, child2)
    }
}

/// Arithmetic (whole) crossover: `c1 = a*p1 + (1-a)*p2`, `c2 = (1-a)*p1 + a*p2` with a random
/// weight `a`. The two children are complements of each other, so the pair carries the parents'
/// full range — a fixed midpoint would give both children the same genes and collapse diversity.
pub struct ArithmeticCrossover {
    pub probability: f64,
}

impl Crossover for ArithmeticCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();
        for (i, solution_type) in parent1.problem.solution_data_types.iter().enumerate() {
            if rng.gen::<f64>() >= self.probability {
                continue;
            }
            let a: f64 = rng.gen();
            let (x1, x2) = (parent1.solution[i], parent2.solution[i]);
            let (mut c1, mut c2) = (a * x1 + (1.0 - a) * x2, (1.0 - a) * x1 + a * x2);
            match solution_type {
                SolutionDataTypes::Integer(integer) => {
                    let lower = integer.lower_bound.unwrap_or(i64::MIN) as f64;
                    let upper = integer.upper_bound.unwrap_or(i64::MAX) as f64;
                    // Round: a blended integer gene must stay an integer.
                    c1 = c1.round().clamp(lower, upper);
                    c2 = c2.round().clamp(lower, upper);
                }
                SolutionDataTypes::Real(real) => {
                    let lower = real.lower_bound.unwrap_or(f64::MIN);
                    let upper = real.upper_bound.unwrap_or(f64::MAX);
                    c1 = c1.clamp(lower, upper);
                    c2 = c2.clamp(lower, upper);
                }
                // A blend of two bits is not a bit — leave binary genes to uniform crossover.
                SolutionDataTypes::BitBinary(_) => continue,
            }
            child1.solution[i] = c1;
            child2.solution[i] = c2;
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;
        (child1, child2)
    }
}



/// Order crossover (OX1) for [`Encoding::Permutation`] problems.
///
/// Copies a random contiguous segment from one parent, then fills the remaining positions with
/// the other parent's genes in their relative order, skipping ones already taken. Both children
/// are valid permutations, which the per-gene operators cannot guarantee — blending or swapping
/// individual genes duplicates some cities and drops others.
pub struct OrderCrossover {
    /// Probability that a pair is recombined at all. Otherwise the children are parent copies.
    pub probability: f64,
}

impl Default for OrderCrossover {
    fn default() -> Self {
        Self { probability: 0.9 }
    }
}

/// One direction of OX1: `segment_donor` supplies the copied slice, `order_donor` the rest.
fn ox1(segment_donor: &[f64], order_donor: &[f64], cut1: usize, cut2: usize) -> Vec<f64> {
    let n = segment_donor.len();
    let mut child = vec![f64::NAN; n];
    // `taken` is indexed by gene value, valid because a permutation holds exactly 0..n.
    let mut taken = vec![false; n];

    for i in cut1..cut2 {
        child[i] = segment_donor[i];
        let v = segment_donor[i] as usize;
        if v < n {
            taken[v] = true;
        }
    }

    // Walk the order donor from cut2 (wrapping), filling the holes from cut2 (wrapping).
    let mut write = cut2 % n;
    for k in 0..n {
        let read = (cut2 + k) % n;
        let gene = order_donor[read];
        let v = gene as usize;
        if v < n && taken[v] {
            continue;
        }
        while !child[write].is_nan() {
            write = (write + 1) % n;
        }
        child[write] = gene;
        if v < n {
            taken[v] = true;
        }
    }
    child
}

impl Crossover for OrderCrossover {
    fn crossover(&self, parent1: &Solution, parent2: &Solution, rng: &mut SmallRng) -> (Solution, Solution) {
        let mut child1 = parent1.clone();
        let mut child2 = parent2.clone();
        let n = parent1.solution.len();

        if n >= 2 && rng.gen::<f64>() < self.probability {
            let a = rng.gen_range(0..n);
            let b = rng.gen_range(0..n);
            let (cut1, cut2) = if a <= b { (a, b) } else { (b, a) };
            // An empty or full segment makes OX1 a straight parent copy; nudge to a real slice.
            let (cut1, cut2) = if cut1 == cut2 { (cut1, (cut2 + 1).min(n)) } else { (cut1, cut2) };
            child1.solution = ox1(&parent1.solution, &parent2.solution, cut1, cut2);
            child2.solution = ox1(&parent2.solution, &parent1.solution, cut1, cut2);
        }

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;
        (child1, child2)
    }
}

/// CrossoverManager to manage and apply different crossover operations
pub struct CrossoverManager {
    default_real_crossover: Box<dyn Crossover + Send>,
    default_integer_crossover: Box<dyn Crossover + Send>,
    default_binary_crossover: Box<dyn Crossover + Send>,
    /// Used instead of the per-type operators when the problem uses permutation encoding.
    permutation_crossover: Box<dyn Crossover + Send>,
}

impl Default for CrossoverManager {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossoverManager {
    /// Creates a new `CrossoverManager` with default crossovers
    pub fn new() -> Self {
        Self {
            default_real_crossover: Box::new(SimulatedBinaryCrossover::new(None, None)),
            default_integer_crossover: Box::new(UniformCrossover { probability: 0.5 }),
            default_binary_crossover: Box::new(UniformCrossover { probability: 0.5 }),
            permutation_crossover: Box::new(OrderCrossover::default()),
        }
    }

    /// Sets the crossover used for permutation-encoded problems. Must preserve permutations.
    pub fn set_permutation_crossover(&mut self, crossover: Box<dyn Crossover + Send>) {
        self.permutation_crossover = crossover;
    }

    /// Sets the default crossover for Real types
    pub fn set_default_real_crossover(&mut self, crossover: Box<dyn Crossover + Send>) {
        self.default_real_crossover = crossover;
    }

    /// Sets the default crossover for Integer types
    pub fn set_default_integer_crossover(&mut self, crossover: Box<dyn Crossover + Send>) {
        self.default_integer_crossover = crossover;
    }

    /// Sets the default crossover for BitBinary types
    pub fn set_default_binary_crossover(&mut self, crossover: Box<dyn Crossover + Send>) {
        self.default_binary_crossover = crossover;
    }

    /// Performs crossover on the given parents and returns the children
    pub fn perform_crossover(
        &self,
        parent1: &Solution,
        parent2: &Solution,
        rng: &mut SmallRng,
    ) -> Vec<Solution> {
        let (child1, child2) = self.perform_crossover_pair(parent1, parent2, rng);
        vec![child1, child2]
    }

    /// [`perform_crossover`](Self::perform_crossover) without the `Vec` allocation per pair.
    pub fn perform_crossover_pair(
        &self,
        parent1: &Solution,
        parent2: &Solution,
        rng: &mut SmallRng,
    ) -> (Solution, Solution) {
        // Permutation encoding: genes are not independent, so the per-type merge below would
        // produce invalid permutations. One whole-vector operator owns the pair instead.
        if parent1.problem.encoding == Encoding::Permutation {
            return self.permutation_crossover.crossover(parent1, parent2, rng);
        }

        let types = &parent1.problem.solution_data_types;

        // Each operator only touches genes of its own type (others pass through unchanged),
        // so call each *once* on the whole pair and take each gene from the operator that
        // owns its type. Previously this ran a full crossover per gene — O(D²) work and ~2D
        // full-solution clones per pair; now it is O(D) with at most 3 operator calls.
        let need = |f: fn(&SolutionDataTypes) -> bool| types.iter().any(f);
        let real = if need(|t| matches!(t, SolutionDataTypes::Real(_))) {
            Some(self.default_real_crossover.crossover(parent1, parent2, rng))
        } else { None };
        let integer = if need(|t| matches!(t, SolutionDataTypes::Integer(_))) {
            Some(self.default_integer_crossover.crossover(parent1, parent2, rng))
        } else { None };
        let binary = if need(|t| matches!(t, SolutionDataTypes::BitBinary(_))) {
            Some(self.default_binary_crossover.crossover(parent1, parent2, rng))
        } else { None };

        // Single gene type (the common case — all-Real/Integer/Binary problems): the operator
        // already produced the two children as parent clones with its own genes crossed, so return
        // them directly — no second parent-clone pair + per-gene merge. RNG use is unchanged, so
        // this is bit-identical to the merge path (~2 Solution clones/pair instead of ~4).
        let present = real.is_some() as u8 + integer.is_some() as u8 + binary.is_some() as u8;
        let (mut child1, mut child2) = if present == 1 {
            real.or(integer).or(binary).expect("one gene type present")
        } else {
            // Mixed types (rare): merge each operator's own-typed genes into a parent-clone base.
            let mut c1 = parent1.clone();
            let mut c2 = parent2.clone();
            for (i, solution_type) in types.iter().enumerate() {
                let res = match solution_type {
                    SolutionDataTypes::Real(_) => real.as_ref(),
                    SolutionDataTypes::Integer(_) => integer.as_ref(),
                    SolutionDataTypes::BitBinary(_) => binary.as_ref(),
                };
                if let Some((rc1, rc2)) = res {
                    c1.solution[i] = rc1.solution[i];
                    c2.solution[i] = rc2.solution[i];
                }
            }
            (c1, c2)
        };

        child1.evaluated = false;
        child1.feasible = false;
        child2.evaluated = false;
        child2.feasible = false;

        (child1, child2)
    }
}


// Unit tests for SimulatedBinaryCrossover
#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use std::sync::Arc;

    fn test_rng() -> SmallRng {
        SmallRng::seed_from_u64(0)
    }
    use crate::core::{EvalFn, Problem, Solution};
    use crate::gatypes::{SolutionDataTypes, Real, BitBinary, Integer};

    fn setup_problem() -> Problem {
        Problem {
            solution_length: 5,
            number_of_objectives: 1,
            objective_constraint: Some(vec![Some(10.0)]),
            objective_constraint_operands: Some(vec![Some("<".to_string())]),
            direction: Some(vec![1]),
            solution_data_types: vec![
                SolutionDataTypes::BitBinary(BitBinary::new()),
                SolutionDataTypes::Integer(Integer::new(Some(10), Some(2000))),
                SolutionDataTypes::Real(Real::new(Some(10.0), Some(1000.0))),
                SolutionDataTypes::Real(Real::new(Some(10.0), Some(1000.0))),
                SolutionDataTypes::Real(Real::new(Some(10.0), Some(1000.0))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(|x| vec![x.iter().sum()]),
        }
    }
    // Create solutions
    fn setup_solutions(problem: Arc<Problem>) -> Vec<Solution> {
        vec![
            Solution {
                problem: Arc::clone(&problem),
                solution: vec![1.0, 10.0, 10.0, 10.0, 10.0],
                objective_fitness_values: Default::default(),
                constraint_values: Default::default(), returned_constraints: Default::default(),
                constraint_violation: 0,
                constraint_violation_magnitude: 0.0,
                feasible: false,
                evaluated: false,
            },
            Solution {
                problem: Arc::clone(&problem),
                solution: vec![1.0, 20.0, 20.0, 20.0, 20.0],
                objective_fitness_values: Default::default(),
                constraint_values: Default::default(), returned_constraints: Default::default(),
                constraint_violation: 0,
                constraint_violation_magnitude: 0.0,
                feasible: false,
                evaluated: false,
            },
            Solution {
                problem: Arc::clone(&problem),
                solution: vec![0.0, 15.0, 15.0, 15.0, 15.0],
                objective_fitness_values: Default::default(),
                constraint_values: Default::default(), returned_constraints: Default::default(),
                constraint_violation: 0,
                constraint_violation_magnitude: 0.0,
                feasible: false,
                evaluated: false,
            },
        ]
    }

    #[test]
    fn test_sbx_crossover() {
        let problem = Arc::new(setup_problem());
        let solutions = setup_solutions(Arc::clone(&problem));
        let sbx = SimulatedBinaryCrossover::new(None, None);
        let (_child1, _child2) = sbx.crossover(&solutions[0], &solutions[2], &mut test_rng());
    }

    #[test]
    fn test_sbx_crossover_same_values() {
        let sbx = SimulatedBinaryCrossover::new(None, None);
        let (c1, c2) = sbx.sbx_crossover(10.0, 10.0, 0.0, 30.0, &mut test_rng());
        assert_eq!(c1, 10.0);
        assert_eq!(c2, 10.0);
    }

    #[test]
    fn test_sbx_crossover_same_values_with_bounds() {
        let sbx = SimulatedBinaryCrossover::new(None, None);
        let (c1, c2) = sbx.sbx_crossover(10.0, 10.0, 10.0, 10.0, &mut test_rng());
        assert_eq!(c1, 10.0);
        assert_eq!(c2, 10.0);
    }

    #[test]
    fn test_uniform_crossover_with_bitbinary_and_integer() {
        let problem = Arc::new(setup_problem());
        let parent1 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![1.0, 10.0, 10.0, 10.0, 10.0],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let parent2 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![0.0, 20.0, 20.0, 20.0, 20.0],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let uc = UniformCrossover { probability: 1.0 };
        let (child1, child2) = uc.crossover(&parent1, &parent2, &mut test_rng());
        assert_ne!(child1.solution, parent1.solution);
        assert_ne!(child2.solution, parent2.solution);
    }

    #[test]
    fn test_parent_centric_crossover() {
        let problem = Arc::new(setup_problem());
        let parent1 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![1.0, 10.0, 20.0, 30.0, 40.0],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let parent2 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![0.0, 60.0, 70.5, 80.2, 90.3],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let pcc = ParentCentricCrossover { nparents: 2, noffspring: 2, eta: 0.5, zeta: 0.5 };
        let (child1, child2) = pcc.crossover(&parent1, &parent2, &mut test_rng());
        assert_ne!(child1.solution, parent1.solution);
        assert_ne!(child2.solution, parent2.solution);
    }

    #[test]
    fn test_unimodal_distribution_crossover() {
        let problem = Arc::new(setup_problem());
        let parent1 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![1.0, 10.0, 20.0, 30.0, 40.0],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let parent2 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![0.0, 60.0, 70.5, 80.2, 90.3],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let udc = UnimodalDistributionCrossover { probability: 1.0, distribution_index: 20.0, nparents: 2, zeta: 0.5, eta: 0.5 };
        let (child1, child2) = udc.crossover(&parent1, &parent2, &mut test_rng());
        assert_ne!(child1.solution, parent1.solution);
        assert_ne!(child2.solution, parent2.solution);
    }

    #[test]
    fn test_default_crossover_manager() {
        let problem = Arc::new(setup_problem());
        let parent1 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![1.0, 10.0, 20.0, 30.0, 40.0],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let parent2 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![0.0, 60.0, 70.5, 80.2, 90.3],
            objective_fitness_values: Default::default(),
            constraint_values: Default::default(), returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let cm = CrossoverManager::new();
        let children = cm.perform_crossover(&parent1, &parent2, &mut test_rng());
        assert_ne!(children[0].solution, parent1.solution);
        assert_ne!(children[1].solution, parent2.solution);
    }

    /// Reflecting both parents across the middle of the range must reflect the children. Any
    /// real-valued operator that fails this pulls the search toward one end of the range.
    #[test]
    fn real_crossovers_are_mirror_symmetric() {
        let (lo, hi, n) = (-1.0, 3.0, 8);
        let problem = Arc::new(Problem::new(
            n, 1, None, None, None,
            vec![SolutionDataTypes::Real(Real::new(Some(lo), Some(hi))); n],
            |x| vec![x[0]],
        ));
        let operators: Vec<(&str, Box<dyn Crossover>)> = vec![
            ("sbx", Box::new(SimulatedBinaryCrossover::new(None, None))),
            ("sbx eta=2", Box::new(SimulatedBinaryCrossover::new(None, Some(2.0)))),
            ("de", Box::new(DifferentialEvolutionCrossover::new(None, None))),
            ("blend", Box::new(BlendCrossover { probability: 1.0, alpha: 0.5 })),
            ("arithmetic", Box::new(ArithmeticCrossover { probability: 1.0 })),
            ("pcx", Box::new(ParentCentricCrossover { nparents: 2, noffspring: 2, eta: 0.1, zeta: 0.1 })),
            ("undx", Box::new(UnimodalDistributionCrossover {
                probability: 1.0, distribution_index: 20.0, nparents: 2, zeta: 0.5, eta: 0.35,
            })),
        ];
        let parent = |genes: Vec<f64>| {
            let mut s = Solution::new(Arc::clone(&problem));
            s.solution = genes;
            s
        };
        let mut failed = Vec::new();
        for (name, op) in &operators {
            let mut rng = test_rng();
            let worst = (0..200u64)
                .map(|seed| {
                    let a: Vec<f64> = (0..n).map(|_| rng.gen_range(lo..=hi)).collect();
                    let b: Vec<f64> = (0..n).map(|_| rng.gen_range(lo..=hi)).collect();
                    let flip = |g: &[f64]| g.iter().map(|x| lo + hi - x).collect::<Vec<f64>>();
                    let cross = |a: Vec<f64>, b: Vec<f64>| {
                        op.crossover(&parent(a), &parent(b), &mut SmallRng::seed_from_u64(seed))
                    };
                    let (m1, m2) = cross(flip(&a), flip(&b));
                    let (c1, c2) = cross(a, b);
                    (0..n)
                        .map(|i| {
                            // Which child is which may swap, so compare the pair, not the order.
                            let (p, q) = (c1.solution[i], c2.solution[i]);
                            let (r, s) = (lo + hi - m1.solution[i], lo + hi - m2.solution[i]);
                            (p.min(q) - r.min(s)).abs().max((p.max(q) - r.max(s)).abs())
                        })
                        .fold(0.0, f64::max)
                })
                .fold(0.0, f64::max);
            if worst > 1e-9 {
                failed.push(format!("{name}: off by up to {worst:.3}"));
            }
        }
        assert!(failed.is_empty(), "not mirror-symmetric: {failed:?}");
    }

    /// Bounded SBX keeps both children inside the range by itself, with no clamping needed.
    #[test]
    fn sbx_children_stay_in_bounds() {
        let mut rng = test_rng();
        for _ in 0..20_000 {
            let (a, b, u) = (rng.gen::<f64>(), rng.gen::<f64>(), rng.gen::<f64>());
            let (c1, c2) = sbx_children(a, b, 0.0, 1.0, 20.0, u);
            assert!(c1 >= -1e-12 && c2 <= 1.0 + 1e-12, "parents {a}, {b}, u={u} -> {c1}, {c2}");
        }
    }
}
