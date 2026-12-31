use crate::gatypes::SolutionDataTypes;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use smallvec::SmallVec;
use std::sync::Arc;

/// Objective/constraint value vectors — inline for the small objective counts (≤ 4) typical of
/// multi-objective work, so a `Solution` clone allocates nothing for them (genes stay a `Vec`).
pub type ObjVec = SmallVec<[f64; 4]>;

/// The function type inside a [`VariableConstraint`].
pub type ConstraintFn = dyn Fn(&Vec<f64>) -> f64 + Send + Sync;

/// A decision-variable constraint `g(x) <= 0`; see [`Problem::variable_constraints`].
#[derive(Clone)]
pub struct VariableConstraint(pub Arc<ConstraintFn>);

impl std::fmt::Debug for VariableConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("VariableConstraint(..)")
    }
}

/// How far a constraint value `g` is from feasible: 0.0 when `g <= 0`. NaN is a violation with no
/// distance, so it counts as 1.0.
fn violation(g: f64) -> f64 {
    if g.is_nan() { 1.0 } else { g.max(0.0) }
}

/// An invalid-configuration error from a `try_new` constructor.
///
/// The panicking `new` constructors are thin wrappers over these, so Rust callers can keep the
/// terse form while the Python bindings turn the same failure into a clean `ValueError` instead
/// of surfacing a Rust panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(String);

impl ConfigError {
    pub fn new(message: impl Into<String>) -> Self {
        ConfigError(message.into())
    }
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// How a solution vector is structured, which decides how it is generated and varied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Encoding {
    /// Each gene is independent and typed by its `SolutionDataTypes` entry. Crossover and
    /// mutation act gene by gene. The default.
    #[default]
    PerGene,
    /// The solution is a permutation of `0..solution_length`. Genes are not independent — the
    /// whole vector must stay a permutation — so variation uses order crossover and swap
    /// mutation instead of the per-gene operators.
    Permutation,
}

/// A device that evaluates a whole population per call (wgpu, CUDA, ...). Attach one with
/// `NSGAII::with_batch_evaluator` / `NSGAIII::with_batch_evaluator` and run in `ExecutionMode::GPU`.
pub trait BatchEvaluator: Send + Sync {
    /// One objective vector per input solution, in order.
    fn evaluate_batch(&self, solutions: &[Vec<f64>]) -> Vec<Vec<f64>>;
    /// e.g. `"Apple M3 (IntegratedGpu, Metal)"`.
    fn device_description(&self) -> String;
    /// Solutions evaluated so far.
    fn evaluated_count(&self) -> usize;
}

/// Finish a map-reduce ("partials") evaluation. `raw[(b * pop + p) * k + j]` is partial sum `j`
/// of solution `p` over data block `b`; blocks are summed in f64, then `finish` turns each
/// solution's `k` sums into its objectives. Shared by the device backends (f32 or f64 partials).
pub fn reduce_partials<T: Copy + Into<f64>>(
    raw: &[T],
    blocks: usize,
    pop: usize,
    k: usize,
    finish: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<Vec<f64>> {
    assert_eq!(raw.len(), blocks * pop * k, "partials buffer must be blocks × pop × k");
    let mut sums = vec![0.0f64; pop * k];
    for block in raw.chunks_exact(pop * k) {
        for (s, &v) in sums.iter_mut().zip(block) {
            *s += v.into();
        }
    }
    sums.chunks_exact(k).map(finish).collect()
}

/// An objective for one solution: returns its objectives, then its constraint values
/// (see [`Problem::number_of_constraints`]).
pub type SingleFn = dyn Fn(&Vec<f64>) -> Vec<f64> + Send + Sync;
/// An objective for a whole population: one output row per solution, in order.
pub type BatchFn = dyn Fn(&Vec<Vec<f64>>) -> Vec<Vec<f64>> + Send + Sync;

/// The objective: called per solution, or once per generation with every unevaluated solution.
/// Build one from a function or a closure (which may own data) with [`EvalFn::single`] or
/// [`EvalFn::batch`].
#[derive(Clone)]
pub enum EvalFn {
    Single(Arc<SingleFn>),
    Batch(Arc<BatchFn>),
}

impl EvalFn {
    pub fn single(f: impl Fn(&Vec<f64>) -> Vec<f64> + Send + Sync + 'static) -> Self {
        EvalFn::Single(Arc::new(f))
    }
    pub fn batch(f: impl Fn(&Vec<Vec<f64>>) -> Vec<Vec<f64>> + Send + Sync + 'static) -> Self {
        EvalFn::Batch(Arc::new(f))
    }
}

impl std::fmt::Debug for EvalFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EvalFn::Single(_) => "Single(..)",
            EvalFn::Batch(_) => "Batch(..)",
        })
    }
}

#[derive(Debug, Clone)]
pub struct Problem {
    pub solution_length: usize,
    pub number_of_objectives: usize,
    /// How many constraint values `g(x)` the objective returns after its objectives (feasible when
    /// every one is `<= 0`). They cost no extra pass over the data, unlike `variable_constraints`.
    pub number_of_constraints: usize,
    pub objective_constraint: Option<Vec<Option<f64>>>, // Upper or Lower bound for the objective function eg. [10, 20]
    pub objective_constraint_operands: Option<Vec<Option<String>>>, // Operands for Greater than or less than the objective constraint eg. ["<", ">"]
    pub direction: Option<Vec<i8>>, // Defaults vector to -1 with length of number_of_objectives eg. [-1, -1]
    pub solution_data_types: Vec<SolutionDataTypes>,     // solution type is a vector of the solution types eg. [BitBinary, Integer(lower_bound:Some(10), upper_bound:Some(20)), Real(lower_bound:Some(1.0), upper_bound:Some(20.0))]
    pub eval_fn: EvalFn,
    /// Decision-variable constraints `g(x) <= 0` (feasible when `<= 0`). Each violated
    /// `g` adds one to `constraint_violation`, so feasible solutions dominate infeasible
    /// ones just like the objective-bound constraints. `None` = unconstrained.
    pub variable_constraints: Option<Vec<VariableConstraint>>,
    /// How the solution vector is structured. Defaults to [`Encoding::PerGene`]; set
    /// [`Encoding::Permutation`] via [`Problem::with_permutation_encoding`] for ordering
    /// problems (TSP, scheduling).
    pub encoding: Encoding,
}

impl Problem {
    /// Fallible constructor. Returns [`ConfigError`] instead of panicking, so callers that
    /// build a `Problem` from untrusted input (notably the Python bindings) can report a clean
    /// error rather than unwinding a panic across the FFI boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        solution_length: usize,
        number_of_objectives: usize,
        objective_constraint: Option<Vec<Option<f64>>>, //number_of_objectives
        objective_constraint_operands: Option<Vec<Option<String>>>, //number_of_objectives
        direction: Option<Vec<i8>>,
        solution_data_types: Vec<SolutionDataTypes>,// Vec of Binary or Integer or Real
        objective_function: impl Fn(&Vec<f64>) -> Vec<f64> + Send + Sync + 'static,
    ) -> Result<Self, ConfigError> {
        if solution_length != solution_data_types.len() {
            return Err(ConfigError::new("solution_length does not match solution_data_types length"));
        }

        // Check if lengths match number_of_objectives
        if let Some(ref constraints) = objective_constraint {
            if constraints.len() != number_of_objectives {
                return Err(ConfigError::new("objective_constraint length does not match number_of_objectives"));
            }
        }

        if let Some(ref operands) = objective_constraint_operands {
            if operands.len() != number_of_objectives {
                return Err(ConfigError::new("objective_constraint_operands length does not match number_of_objectives"));
            }
        }

        // Bounds and operands are only meaningful together — reject half a configuration at
        // construction rather than at the first evaluation.
        match (&objective_constraint, &objective_constraint_operands) {
            (Some(_), None) => {
                return Err(ConfigError::new(
                    "objective_constraint is set but objective_constraint_operands is None — supply both or neither",
                ))
            }
            (None, Some(_)) => {
                return Err(ConfigError::new(
                    "objective_constraint_operands is set but objective_constraint is None — supply both or neither",
                ))
            }
            _ => {}
        }

        if let Some(ref operands) = objective_constraint_operands {
            for op in operands.iter().flatten() {
                if !matches!(op.as_str(), "<" | ">" | "<=" | ">=" | "==" | "!=") {
                    return Err(ConfigError::new(format!(
                        "Invalid operand: {op} (expected one of <, >, <=, >=, ==, !=)"
                    )));
                }
            }
        }

        let direction: Option<Vec<i8>> = direction.or_else(|| Some(vec![-1; number_of_objectives]));

        if let Some(ref dirs) = direction {
            if dirs.len() != number_of_objectives {
                return Err(ConfigError::new("direction length does not match number_of_objectives"));
            }
            if let Some(bad) = dirs.iter().find(|d| **d != 1 && **d != -1) {
                return Err(ConfigError::new(format!(
                    "direction entries must be 1 (maximize) or -1 (minimize), got {bad}"
                )));
            }
        }

        Ok(Problem {
            solution_length,
            number_of_objectives,
            number_of_constraints: 0,
            objective_constraint,
            objective_constraint_operands,
            direction,
            solution_data_types,
            variable_constraints: None,
            eval_fn: EvalFn::single(objective_function),
            encoding: Encoding::PerGene,
        })
    }

    /// Panicking constructor. Use [`Problem::try_new`] to handle invalid configuration as an error.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        solution_length: usize,
        number_of_objectives: usize,
        objective_constraint: Option<Vec<Option<f64>>>, //number_of_objectives
        objective_constraint_operands: Option<Vec<Option<String>>>, //number_of_objectives
        direction: Option<Vec<i8>>,
        solution_data_types: Vec<SolutionDataTypes>,// Vec of Binary or Integer or Real
        objective_function: impl Fn(&Vec<f64>) -> Vec<f64> + Send + Sync + 'static,
    ) -> Self {
        Self::try_new(
            solution_length,
            number_of_objectives,
            objective_constraint,
            objective_constraint_operands,
            direction,
            solution_data_types,
            objective_function,
        )
        .unwrap_or_else(|e| panic!("{}", e))
    }

    /// Switch this problem to permutation encoding: every solution is a permutation of
    /// `0..solution_length`. Builder-style.
    ///
    /// The `solution_data_types` entries are ignored for generation under this encoding (the
    /// value space is fixed by the permutation itself), and variation switches to order
    /// crossover + swap mutation so offspring stay valid permutations.
    pub fn with_permutation_encoding(mut self) -> Self {
        self.encoding = Encoding::Permutation;
        self
    }

    pub fn generate_solution(&self, rng: &mut SmallRng) -> Vec<f64> {
        if self.encoding == Encoding::Permutation {
            let mut perm: Vec<f64> = (0..self.solution_length).map(|i| i as f64).collect();
            perm.shuffle(rng);
            return perm;
        }
        let mut solution: Vec<f64> = Vec::new();
        for solution_type in &self.solution_data_types {
            match solution_type {
                SolutionDataTypes::BitBinary(binary) => {
                    solution.push(binary.generate_value(rng).unwrap() as f64);
                }
                SolutionDataTypes::Integer(integer) => {
                    solution.push(integer.generate_value(rng).unwrap() as f64);
                }
                SolutionDataTypes::Real(real) => {
                    solution.push(real.generate_value(rng).unwrap());
                }
            }
        }
        solution
    }

    /// Whether `x` is a solution [`generate_solution`](Self::generate_solution) could return: the
    /// right length, every value inside its bounds and of its type, or a permutation if the problem
    /// asks for one.
    pub fn check_solution(&self, x: &[f64]) -> Result<(), ConfigError> {
        let n = self.solution_length;
        if x.len() != n {
            return Err(ConfigError::new(format!("a solution has {} value(s) instead of {n}", x.len())));
        }
        if self.encoding == Encoding::Permutation {
            let mut seen = vec![false; n];
            let valid = x.iter().all(|&v| {
                v.fract() == 0.0 && v >= 0.0 && v < n as f64 && !std::mem::replace(&mut seen[v as usize], true)
            });
            return if valid { Ok(()) } else { Err(ConfigError::new(format!("a solution is not a permutation of 0..{n}"))) };
        }
        for (i, (&v, kind)) in x.iter().zip(&self.solution_data_types).enumerate() {
            let (valid, wanted) = match kind {
                SolutionDataTypes::BitBinary(_) => (v == 0.0 || v == 1.0, "0 or 1".to_string()),
                SolutionDataTypes::Integer(t) => {
                    let (low, high) = (t.lower_bound.unwrap_or(i64::MIN), t.upper_bound.unwrap_or(i64::MAX));
                    let valid = v.fract() == 0.0 && v >= low as f64 && v <= high as f64;
                    (valid, format!("a whole number from {low} to {high}"))
                }
                SolutionDataTypes::Real(t) => {
                    let (low, high) = (t.lower_bound.unwrap_or(f64::MIN), t.upper_bound.unwrap_or(f64::MAX));
                    (v >= low && v <= high, format!("from {low} to {high}"))
                }
            };
            if !valid {
                return Err(ConfigError::new(format!("variable {i} of a solution is {v}; it must be {wanted}")));
            }
        }
        Ok(())
    }

    /// Attach decision-variable constraints `g(x) <= 0` (feasible when `<= 0`). Builder-style.
    ///
    /// Takes functions or closures of one type; box them to mix closures that capture different
    /// things: `vec![Box::new(a) as Box<dyn Fn(&Vec<f64>) -> f64 + Send + Sync>, Box::new(b)]`.
    pub fn with_variable_constraints<G>(mut self, constraints: Vec<G>) -> Self
    where
        G: Fn(&Vec<f64>) -> f64 + Send + Sync + 'static,
    {
        self.variable_constraints = Some(constraints.into_iter().map(|g| VariableConstraint(Arc::new(g))).collect());
        self
    }

    /// The objective returns `count` constraint values `g(x)` after its objectives, feasible when
    /// `<= 0`. Builder-style; see [`Problem::number_of_constraints`].
    pub fn with_constraints(mut self, count: usize) -> Self {
        self.number_of_constraints = count;
        self
    }

    /// Values the objective returns per solution: objectives, then constraints.
    pub fn number_of_outputs(&self) -> usize {
        self.number_of_objectives + self.number_of_constraints
    }

    /// Whether *any* constraint source is configured — returned constraint values, objective
    /// bounds or decision-variable `g(x) <= 0`. The single place that answers this: dominance and every non-dominated sort
    /// gate constraint handling on it, so a problem with only `variable_constraints` is still
    /// sorted feasibility-first.
    pub fn has_constraints(&self) -> bool {
        self.number_of_constraints > 0
            || self.objective_constraint.as_ref().is_some_and(|c| !c.is_empty())
            || self.variable_constraints.as_ref().is_some_and(|g| !g.is_empty())
    }
}

/// Exact identity of a genome, for de-duplicating: compares and hashes bit patterns (so
/// `-0.0 != 0.0` and NaN equals itself) in place, without allocating a key per solution.
#[derive(Clone, Copy, Debug)]
pub struct GenomeKey<'a>(pub &'a [f64]);

impl PartialEq for GenomeKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().zip(other.0).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for GenomeKey<'_> {}

impl std::hash::Hash for GenomeKey<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.len());
        for v in self.0 {
            state.write_u64(v.to_bits());
        }
    }
}

/// Indices (in order) whose genomes haven't appeared earlier in `order`.
pub(crate) fn first_of_each_genome(pop: &[Solution], order: &[usize]) -> Vec<usize> {
    let mut seen = GenomeSet::with_capacity_and_hasher(order.len(), Default::default());
    order.iter().copied().filter(|&i| seen.insert(GenomeKey(&pop[i].solution))).collect()
}

/// `size` unevaluated solutions: the `given` ones, then random ones.
pub(crate) fn initial_population(
    problem: &Arc<Problem>,
    size: usize,
    given: &[Vec<f64>],
    rng: &mut SmallRng,
) -> Vec<Solution> {
    let given = given.iter().map(|x| Solution::unevaluated(Arc::clone(problem), x.clone()));
    let mut population: Vec<Solution> = given.take(size).collect();
    population.resize_with(size, || Solution::random(Arc::clone(problem), rng));
    population
}

/// Checks solutions a population of `size` is to start with.
pub(crate) fn check_initial(problem: &Problem, size: usize, given: &[Vec<f64>]) -> Result<(), ConfigError> {
    if given.len() > size {
        return Err(ConfigError::new(format!("{} initial solutions don't fit a population of {size}", given.len())));
    }
    given.iter().try_for_each(|x| problem.check_solution(x))
}

/// Hashes genomes several times faster than the standard hasher, which guards against hostile keys.
/// It has no random state, so seeded runs repeat.
#[derive(Default)]
struct GenomeHasher(u64);

impl std::hash::Hasher for GenomeHasher {
    fn write_u64(&mut self, gene: u64) {
        self.0 = (self.0.rotate_left(26) ^ gene).wrapping_mul(0xf135_7aea_2e62_a9c5);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(b.into()));
    }
    fn finish(&self) -> u64 {
        // Multiplying leaves the low bits weak, and those pick the slot in the table.
        let mixed = (self.0 ^ (self.0 >> 32)).wrapping_mul(0xf135_7aea_2e62_a9c5);
        mixed ^ (mixed >> 32)
    }
}

type GenomeSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<GenomeHasher>>;

/// Keeps children that repeat an existing genome from being evaluated.
///
/// Remembers hashes, not genomes: a collision only costs one discarded child.
pub(crate) struct NewGenomes {
    seen: GenomeSet<u64>,
    /// How many more children may be turned away.
    patience: usize,
}

impl NewGenomes {
    /// `children` is the number wanted. After turning away ten times as many, repeats are accepted:
    /// a small discrete problem can run out of new genomes.
    pub(crate) fn new(population: &[Solution], children: usize) -> Self {
        let mut seen = GenomeSet::with_capacity_and_hasher(population.len() + children, Default::default());
        seen.extend(population.iter().map(Self::hash));
        NewGenomes { seen, patience: 10 * children }
    }

    fn hash(solution: &Solution) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = GenomeHasher::default();
        GenomeKey(&solution.solution).hash(&mut hasher);
        hasher.finish()
    }

    /// Whether to keep this child.
    pub(crate) fn accept(&mut self, child: &Solution) -> bool {
        if self.patience == 0 || self.seen.insert(Self::hash(child)) {
            return true;
        }
        self.patience -= 1;
        false
    }
}

#[derive(Debug, Clone)]
pub struct Solution {
    pub problem: Arc<Problem>,
    pub solution: Vec<f64>, // Derived from Problem.solution_data_types
    pub objective_fitness_values: ObjVec,
    /// 1.0 or 0.0 per objective bound (`objective_constraint`): satisfied or not.
    pub constraint_values: ObjVec,
    /// The `g(x)` values the objective returned after its objectives, feasible when `<= 0`.
    /// A `Vec` (free to clone while empty) because most problems have none.
    pub returned_constraints: Vec<f64>,
    pub evaluated: bool, // default false
    pub constraint_violation: usize, // default 0
    /// Total magnitude of constraint violation — how *far* outside the feasible region this
    /// solution sits, summed over every violated constraint (0.0 when feasible).
    ///
    /// `constraint_violation` counts how many constraints are broken; this measures by how
    /// much. Deb's constrained-domination breaks a tie between two infeasible solutions on
    /// total violation, which a bare count cannot do.
    pub constraint_violation_magnitude: f64, // default 0.0
    pub feasible: bool
}


impl Solution {
    pub fn new(problem: Arc<Problem>) -> Self {
        // Convenience constructor: non-deterministic. For reproducible runs the GA
        // generates the initial population from its own seeded RNG (see NSGAII).
        Self::random(problem, &mut SmallRng::from_entropy())
    }

    /// A random, unevaluated solution drawn from `rng`.
    pub fn random(problem: Arc<Problem>, rng: &mut SmallRng) -> Self {
        let solution = problem.generate_solution(rng);
        Self::unevaluated(problem, solution)
    }

    /// The solution with these variables, not yet evaluated.
    pub(crate) fn unevaluated(problem: Arc<Problem>, solution: Vec<f64>) -> Self {
        Solution {
            solution,
            problem,
            objective_fitness_values: ObjVec::new(),
            constraint_values: ObjVec::new(),
            returned_constraints: Vec::new(),
            evaluated: false,
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
        }
    }

    pub fn evaluate_constraints(&mut self) -> Vec<f64> {
        let mut constraint_values: Vec<f64> = Vec::new();
        // Bounds and operands are only meaningful together. Half a configuration used to be
        // skipped silently, dropping every constraint without a word — refuse it instead.
        // `Problem::try_new` rejects this up front; a hand-built struct literal can still
        // reach here, so the guard stays.
        match (&self.problem.objective_constraint, &self.problem.objective_constraint_operands) {
            (Some(_), None) => panic!(
                "objective_constraint is set but objective_constraint_operands is None — \
                 supply both (e.g. Some(vec![Some(\"<\".into())])) or neither"
            ),
            (None, Some(_)) => panic!(
                "objective_constraint_operands is set but objective_constraint is None — \
                 supply both or neither"
            ),
            _ => {}
        }
        if let (Some(constraints), Some(operands)) =
            (&self.problem.objective_constraint, &self.problem.objective_constraint_operands)
        {
            for i in 0..constraints.len() {
                // A `None` bound or operand means "no constraint on this objective" — the
                // whole point of the `Option` elements. Treat it as satisfied.
                let (Some(bound), Some(op)) = (constraints[i], operands[i].as_deref()) else {
                    constraint_values.push(1.0);
                    continue;
                };
                let obj = self.objective_fitness_values[i];
                let satisfied = match op {
                    "<" => obj < bound,
                    ">" => obj > bound,
                    "<=" => obj <= bound,
                    ">=" => obj >= bound,
                    "==" => obj == bound,
                    "!=" => obj != bound,
                    other => panic!("Invalid operand: {}", other),
                };
                constraint_values.push(satisfied as i8 as f64);
            }
        }
        constraint_values
    }

    pub fn calculate_constraint_violation(&mut self) -> usize {
        let mut constraint_violation = 0;
        for constraint_value in &self.constraint_values {
            if *constraint_value == 0.0 {
                constraint_violation += 1;
            }
        }
        // Constraints g(x) <= 0, returned by the objective or computed from the variables: each
        // violated g adds one. Folded here so all evaluation paths (sequential, batch, GPU) count it.
        constraint_violation += self.returned_constraints.iter().filter(|&&g| violation(g) > 0.0).count();
        if let Some(gs) = &self.problem.variable_constraints {
            constraint_violation += gs.iter().filter(|g| violation((g.0)(&self.solution)) > 0.0).count();
        }
        constraint_violation
    }

    /// Total magnitude of constraint violation: how far outside the feasible region this
    /// solution sits, summed over every violated constraint. 0.0 when feasible.
    ///
    /// Objective bounds contribute their overshoot (`obj - bound` for `<`/`<=`, `bound - obj`
    /// for `>`/`>=`, `|obj - bound|` for `==`). A violated `!=` has no natural distance — the
    /// objective *equals* a value it must not — so it contributes a flat 1.0.
    /// Returned and decision-variable constraints contribute `max(0, g(x))`, or a flat 1.0 when
    /// `g(x)` is NaN.
    pub fn calculate_constraint_violation_magnitude(&self) -> f64 {
        let mut total = 0.0;

        if let (Some(constraints), Some(operands)) =
            (&self.problem.objective_constraint, &self.problem.objective_constraint_operands)
        {
            for i in 0..constraints.len() {
                let (Some(bound), Some(op)) = (constraints[i], operands[i].as_deref()) else {
                    continue;
                };
                let obj = self.objective_fitness_values[i];
                total += match op {
                    "<" | "<=" => (obj - bound).max(0.0),
                    ">" | ">=" => (bound - obj).max(0.0),
                    "==" => (obj - bound).abs(),
                    // Equality when inequality was required: no distance exists, count it once.
                    "!=" => if obj == bound { 1.0 } else { 0.0 },
                    other => panic!("Invalid operand: {}", other),
                };
            }
        }

        total += self.returned_constraints.iter().map(|&g| violation(g)).sum::<f64>();
        if let Some(gs) = &self.problem.variable_constraints {
            total += gs.iter().map(|g| violation((g.0)(&self.solution))).sum::<f64>();
        }

        total
    }

    pub fn is_feasible(&self) -> bool {
        self.constraint_violation == 0
    }

    pub fn evaluate(&mut self) {
        let outputs = match &self.problem.eval_fn {
            EvalFn::Single(f) => f(&self.solution),
            EvalFn::Batch(_) => panic!(
                "Solution::evaluate() called on a batch-mode Problem. \
                 Use the GA's population evaluation instead \
                 (NSGAII::evaluate_population / NSGAIII::run)."
            ),
        };
        self.set_outputs(outputs);
    }

    /// Store what the objective returned for this solution (its objectives, then its constraint
    /// values) and refresh feasibility. Every evaluation path ends here.
    ///
    /// # Panics
    /// If `outputs` isn't [`Problem::number_of_outputs`] long.
    pub fn set_outputs(&mut self, mut outputs: Vec<f64>) {
        let (m, k) = (self.problem.number_of_objectives, self.problem.number_of_constraints);
        assert!(
            outputs.len() == m + k,
            "the objective returned {} values, but the problem has {m} objective(s) and {k} returned constraint(s)",
            outputs.len()
        );
        self.returned_constraints = outputs.split_off(m);
        self.objective_fitness_values = outputs.into();
        self.evaluated = true;
        self.constraint_values = self.evaluate_constraints().into();
        self.constraint_violation = self.calculate_constraint_violation();
        self.constraint_violation_magnitude = self.calculate_constraint_violation_magnitude();
        self.feasible = self.is_feasible();
    }

}



// Write Unit Tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gatypes::{BitBinary, Integer, Real};
    use crate::benchmark_objective_functions::parabloid_5_loc;

    #[test]
    fn genome_hashes_tell_similar_genomes_apart() {
        let distinct = |genomes: &[Vec<f64>]| {
            let hash = |x: &Vec<f64>| std::hash::BuildHasher::hash_one(
                &std::hash::BuildHasherDefault::<GenomeHasher>::default(), GenomeKey(x));
            let hashes: Vec<u64> = genomes.iter().map(hash).collect();
            let all: std::collections::HashSet<u64> = hashes.iter().copied().collect();
            // A table of twice this size picks its slots from the low bits.
            let mask = (2 * genomes.len()).next_power_of_two() as u64 - 1;
            let slots: std::collections::HashSet<u64> = hashes.iter().map(|h| h & mask).collect();
            assert_eq!(all.len(), genomes.len(), "two genomes share a hash");
            // Random hashes fill 63 to 79% as many slots as there are genomes.
            assert!(slots.len() * 100 > genomes.len() * 60, "{} slots for {}", slots.len(), genomes.len());
        };
        distinct(&(0..1 << 16).map(|i| (0..16).map(|b| f64::from(i >> b & 1)).collect()).collect::<Vec<_>>());
        distinct(&(0..40_000).map(|i| vec![f64::from(i % 200), f64::from(i / 200) * 0.25]).collect::<Vec<_>>());
        let mut orders = vec![vec![]];
        for item in 0..8 {
            orders = orders.iter().flat_map(|o: &Vec<f64>| (0..=o.len()).map(move |at| {
                let mut longer = o.clone();
                longer.insert(at, f64::from(item));
                longer
            })).collect();
        }
        assert_eq!(orders.len(), 40_320);
        distinct(&orders);
    }

    #[test]
    fn test_bit_binary() {
        let mut rng = SmallRng::seed_from_u64(0);
        let bit_binary = BitBinary::new();
        let value = bit_binary.generate_value(&mut rng).unwrap();
        assert!(value == 0 || value == 1);
    }

    #[test]
    fn test_integer() {
        let mut rng = SmallRng::seed_from_u64(0);
        let integer = Integer::new(Some(10), Some(20));
        let value = integer.generate_value(&mut rng).unwrap();
        assert!((10..=20).contains(&value)); // bounds are closed on both ends
    }

    #[test]
    fn test_real() {
        let mut rng = SmallRng::seed_from_u64(0);
        let real = Real::new(Some(10.0), Some(20.0));
        let value = real.generate_value(&mut rng).unwrap();
        assert!((10.0..=20.0).contains(&value)); // bounds are closed on both ends
    }

    #[test]
    fn test_problem_initialization() {
        let solution_data_types = vec![
            SolutionDataTypes::BitBinary(BitBinary::new()),
            SolutionDataTypes::Integer(Integer::new(Some(10), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(10.0), Some(20.0))),
            SolutionDataTypes::Integer(Integer::new(Some(10), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(10.0), Some(20.0))),
        ];

        let problem = Problem::new(
            5,
            1,
            None,
            None,
            None,
            solution_data_types,
            parabloid_5_loc,
        );


        assert_eq!(problem.solution_length, 5);
        assert_eq!(problem.number_of_objectives, 1);


    }

    #[test]
    fn test_generate_solution() {
        let solution_data_types = vec![
            SolutionDataTypes::BitBinary(BitBinary::new()),
            SolutionDataTypes::Integer(Integer::new(Some(10), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(10.0), Some(20.0))),
            SolutionDataTypes::Integer(Integer::new(Some(-100), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(-10.0), Some(20.0))),
        ];

        let problem = Problem::new(
            5,
            1,
            None,
            None,
            None,
            solution_data_types,
            parabloid_5_loc,
        );

        let mut rng = SmallRng::seed_from_u64(0);
        let solution: Vec<f64> = problem.generate_solution(&mut rng);
        println!("{:?}", solution);
        assert_eq!(solution.len(), 5);

    }

    #[test]
    fn test_solution_evaluation() {
        let solution_data_types = vec![
            SolutionDataTypes::BitBinary(BitBinary::new()),
            SolutionDataTypes::Integer(Integer::new(Some(10), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(10.0), Some(20.0))),
            SolutionDataTypes::Integer(Integer::new(Some(-100), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(-10.0), Some(20.0))),
        ];

        let problem = Arc::new(Problem::new(
            5,
            1,
            None,
            None,
            None,
            solution_data_types,
            parabloid_5_loc,
        ));

        let mut solution = Solution::new(Arc::clone(&problem));
        solution.evaluate();

        assert!(solution.evaluated);
        assert_eq!(solution.objective_fitness_values.len(), 1);
    }

    #[test]
    fn test_solution_feasibility() {
        let solution_data_types = vec![
            SolutionDataTypes::BitBinary(BitBinary::new()),
            SolutionDataTypes::Integer(Integer::new(Some(10), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(10.0), Some(20.0))),
            SolutionDataTypes::Integer(Integer::new(Some(-100), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(-10.0), Some(20.0))),
        ];

        let problem = Arc::new(Problem::new(
            5,
            1,
            None,
            None,
            None,
            solution_data_types,
            parabloid_5_loc,
        ));

        let mut solution = Solution::new(Arc::clone(&problem));
        solution.evaluate();

        assert!(solution.is_feasible());
    }

    #[test]
    fn test_solution_constraint_violation() {
        // parabloid_5_loc([1,2,3,4,5]) = 0  → satisfies < 15 → violation count 0
        // parabloid_5_loc([10,10,10,10,10]) = 285 → violates < 15 → violation count 1
        let solution_data_types = vec![
            SolutionDataTypes::Real(Real::new(Some(0.0), Some(20.0))),
            SolutionDataTypes::Real(Real::new(Some(0.0), Some(20.0))),
            SolutionDataTypes::Real(Real::new(Some(0.0), Some(20.0))),
            SolutionDataTypes::Real(Real::new(Some(0.0), Some(20.0))),
            SolutionDataTypes::Real(Real::new(Some(0.0), Some(20.0))),
        ];

        let problem = Arc::new(Problem::new(
            5,
            1,
            Some(vec![Some(15.0)]),
            Some(vec![Some("<".to_string())]),
            None,
            solution_data_types,
            parabloid_5_loc,
        ));

        // Solution at the optimum — objective = 0, satisfies < 15
        let mut feasible = Solution::new(Arc::clone(&problem));
        feasible.solution = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        feasible.evaluate();
        assert_eq!(feasible.constraint_violation, 0, "solution at optimum should have no violations");

        // Solution far from optimum — objective = 285, violates < 15
        let mut infeasible = Solution::new(Arc::clone(&problem));
        infeasible.solution = vec![10.0, 10.0, 10.0, 10.0, 10.0];
        infeasible.evaluate();
        assert_eq!(infeasible.constraint_violation, 1, "solution with objective 285 should violate < 15");
        assert!(!infeasible.feasible);
    }


    #[test]
    fn test_variable_constraints() {
        fn sphere(x: &Vec<f64>) -> Vec<f64> { vec![x.iter().map(|v| v * v).sum()] }
        // g(x) = sum(x) - 5 <= 0  → feasible when the weights sum to at most 5.
        let problem = Arc::new(
            Problem::new(
                2, 1, None, None, Some(vec![-1]),
                vec![
                    SolutionDataTypes::Real(Real::new(Some(0.0), Some(10.0))),
                    SolutionDataTypes::Real(Real::new(Some(0.0), Some(10.0))),
                ],
                sphere,
            )
            .with_variable_constraints(vec![|x: &Vec<f64>| x.iter().sum::<f64>() - 5.0]),
        );

        let mut feasible = Solution::new(Arc::clone(&problem));
        feasible.solution = vec![1.0, 1.0]; // sum 2 <= 5
        feasible.evaluate();
        assert_eq!(feasible.constraint_violation, 0);
        assert!(feasible.feasible);

        let mut infeasible = Solution::new(Arc::clone(&problem));
        infeasible.solution = vec![4.0, 4.0]; // sum 8 > 5
        infeasible.evaluate();
        assert_eq!(infeasible.constraint_violation, 1);
        assert!(!infeasible.feasible);
    }

    #[test]
    fn test_problem_with_constraints() {
        let solution_data_types = vec![
            SolutionDataTypes::BitBinary(BitBinary::new()),
            SolutionDataTypes::Integer(Integer::new(Some(10), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(10.0), Some(20.0))),
            SolutionDataTypes::Integer(Integer::new(Some(-100), Some(20))),
            SolutionDataTypes::Real(Real::new(Some(-10.0), Some(20.0))),
        ];

        let problem = Problem::new(
            5,
            1,
            Some(vec![Some(15.0)]),
            Some(vec![Some("<".to_string())]),
            None,
            solution_data_types,
            parabloid_5_loc,
        );

        assert_eq!(problem.solution_length, 5);
        assert_eq!(problem.number_of_objectives, 1);
        assert_eq!(problem.objective_constraint.as_ref().unwrap().len(), 1);
        assert_eq!(problem.objective_constraint_operands.as_ref().unwrap().len(), 1);
    }
}
