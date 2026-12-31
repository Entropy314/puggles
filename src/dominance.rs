use crate::core::{Problem, Solution};
use std::collections::BTreeMap;

pub trait Dominance: Send + Sync {
    fn compare_solutions(&self, solution_1: &Solution, solution_2: &Solution) -> i32;

    /// [`compare_solutions`](Self::compare_solutions) for two solutions known to have no NaN
    /// objective: the sorts' inner loop, which can skip that check.
    #[inline]
    fn compare_without_nan(&self, solution_1: &Solution, solution_2: &Solution) -> i32 {
        self.compare_solutions(solution_1, solution_2)
    }

    /// Whether this is exactly [`ParetoDominance`], which has a much faster sort than any other
    /// comparison.
    fn is_pareto(&self) -> bool {
        false
    }
}

#[derive(Debug)]
pub struct ParetoDominance;

#[inline]
fn has_nan(solution: &Solution) -> bool {
    solution.objective_fitness_values.iter().any(|v| v.is_nan())
}

impl Dominance for ParetoDominance {
    fn is_pareto(&self) -> bool {
        true
    }

    /// Returns -1 if solution_1 dominates, 1 if solution_2 dominates, 0 if non-dominated.
    /// A solution with a NaN objective loses to every solution without one.
    #[inline]
    fn compare_solutions(&self, solution_1: &Solution, solution_2: &Solution) -> i32 {
        // NaN compares false with everything, which would read as a tie: an invalid solution
        // could then dominate valid ones, and dominance would stop being transitive.
        match (has_nan(solution_1), has_nan(solution_2)) {
            (false, false) => self.compare_without_nan(solution_1, solution_2),
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => -1,
        }
    }

    #[inline]
    fn compare_without_nan(&self, solution_1: &Solution, solution_2: &Solution) -> i32 {
        let problem: &Problem = &solution_1.problem;
        let n_objectives = problem.number_of_objectives;

        // Constraint-based dominance (Deb 2002 constrained-domination). Gated on
        // `has_constraints()` so decision-variable constraints count too — they feed the same
        // `constraint_violation`.
        //
        //   1. feasible beats infeasible;
        //   2. both infeasible → the smaller *total violation magnitude* wins, however many
        //      constraints it is spread over;
        //   3. otherwise → ordinary Pareto comparison on the objectives.
        if problem.has_constraints() {
            let (infeasible_1, infeasible_2) = (solution_1.constraint_violation > 0, solution_2.constraint_violation > 0);
            if infeasible_1 != infeasible_2 {
                return if infeasible_2 { -1 } else { 1 };
            }
            if infeasible_1 {
                let (m1, m2) = (
                    solution_1.constraint_violation_magnitude,
                    solution_2.constraint_violation_magnitude,
                );
                // Strict comparison only; equal magnitudes fall through to the objectives.
                if m1 < m2 {
                    return -1;
                }
                if m2 < m1 {
                    return 1;
                }
            }
        }

        let mut is_solution_1_better = false;
        let mut is_solution_2_better = false;

        for i in 0..n_objectives {
            let mut obj_1 = solution_1.objective_fitness_values[i];
            let mut obj_2 = solution_2.objective_fitness_values[i];

            if let Some(direction) = &problem.direction {
                // For minimization (direction == -1), negate so "lower is better" becomes "higher is better"
                if direction[i] == -1 {
                    obj_1 = -obj_1;
                    obj_2 = -obj_2;
                }
            }

            if obj_1 < obj_2 {
                is_solution_2_better = true;
                if is_solution_1_better {
                    return 0; // non-dominated
                }
            } else if obj_1 > obj_2 {
                is_solution_1_better = true;
                if is_solution_2_better {
                    return 0; // non-dominated
                }
            }
        }

        if is_solution_1_better == is_solution_2_better {
            0 // equal on all objectives
        } else if is_solution_1_better {
            -1
        } else {
            1
        }
    }
}

/// Non-dominated sorting: the fronts of Deb et al. (2002), found without comparing all pairs when
/// `dominance` is [`ParetoDominance`].
/// Returns a vector of fronts, where each front is a vector of indices into `population`.
/// Front 0 is the Pareto-optimal set.
pub fn fast_non_dominated_sort<D: Dominance + ?Sized>(
    population: &[Solution],
    dominance: &D,
) -> Vec<Vec<usize>> {
    let fronts = if population.iter().any(has_nan) {
        // The sorts below need totally ordered objectives, so set NaN solutions aside: they are
        // dominated by all the others and tie with each other, i.e. they are the last front.
        let (nan, valid): (Vec<usize>, Vec<usize>) =
            (0..population.len()).partition(|&i| has_nan(&population[i]));
        let ranked: Vec<Solution> = valid.iter().map(|&i| population[i].clone()).collect();
        let mut fronts = sort_ordered(&ranked, dominance);
        fronts.iter_mut().flatten().for_each(|i| *i = valid[*i]);
        fronts.push(nan);
        fronts
    } else {
        sort_ordered(population, dominance)
    };
    // Every sort in every unit test is checked. Not a debug_assert: it is O(N²), and would slow
    // down the debug builds of programs that use the crate.
    #[cfg(test)]
    tests::assert_valid_fronts(population, dominance, &fronts);
    fronts
}

/// [`fast_non_dominated_sort`] for a population without NaN objectives.
fn sort_ordered<D: Dominance + ?Sized>(population: &[Solution], dominance: &D) -> Vec<Vec<usize>> {
    if population.is_empty() {
        return Vec::new();
    }
    if dominance.is_pareto() {
        pareto_fronts(population)
    } else {
        ens_ss_fronts(population, dominance)
    }
}

/// Efficient Non-dominated Sort, sequential search: the sort for comparisons other than
/// [`ParetoDominance`]. A solution is only compared with those already placed, but one front of N
/// solutions still takes O(N²) comparisons.
fn ens_ss_fronts<D: Dominance + ?Sized>(population: &[Solution], dominance: &D) -> Vec<Vec<usize>> {
    let n = population.len();
    let problem = &population[0].problem;
    let use_constraints = problem.has_constraints();
    let n_obj = problem.number_of_objectives;
    let signs: Vec<f64> = (0..n_obj)
        .map(|m| match &problem.direction {
            Some(d) if d[m] == -1 => -1.0,
            _ => 1.0,
        })
        .collect();
    let infeasible = |i: usize| use_constraints && population[i].constraint_violation > 0;
    // Violation magnitude, which only separates solutions that are both infeasible.
    let magnitude = |i: usize| if infeasible(i) { population[i].constraint_violation_magnitude } else { 0.0 };

    // Best-first order: feasible, then smaller violation magnitude, then
    // adjusted objectives descending (lexicographic), then index. Guarantees a solution can
    // only be dominated by one sorted before it — the invariant ENS relies on.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        infeasible(a)
            .cmp(&infeasible(b))
            .then_with(|| magnitude(a).partial_cmp(&magnitude(b)).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| {
                for m in 0..n_obj {
                    let aa = population[a].objective_fitness_values[m] * signs[m];
                    let ab = population[b].objective_fitness_values[m] * signs[m];
                    match ab.partial_cmp(&aa).unwrap_or(std::cmp::Ordering::Equal) {
                        std::cmp::Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                std::cmp::Ordering::Equal
            })
            .then(a.cmp(&b))
    });

    let mut fronts: Vec<Vec<usize>> = Vec::new();
    for &p in &order {
        let mut target = 0usize;
        for k in (0..fronts.len()).rev() {
            if fronts[k]
                .iter()
                .any(|&q| dominance.compare_without_nan(&population[q], &population[p]) == -1)
            {
                target = k + 1;
                break;
            }
        }
        if target == fronts.len() {
            fronts.push(vec![p]);
        } else {
            fronts[target].push(p);
        }
    }
    fronts
}

/// An integer that orders like `v`, with -0.0 equal to 0.0. `v` must not be NaN.
#[inline]
fn order_key(v: f64) -> i64 {
    let bits = (v + 0.0).to_bits() as i64;
    bits ^ (((bits >> 63) as u64) >> 1) as i64
}

/// The fronts under [`ParetoDominance`], for objectives without NaN.
///
/// Solutions are placed from best to worst (violation, then objectives in turn), so a solution can
/// only be dominated by one placed before it, and its front is one after the last front that holds
/// such a solution. If front `k` holds one, so does every front before `k` (dominance is
/// transitive), which allows a binary search. Any solution beats those with a larger violation, so
/// each violation starts after the last front of the one before.
///
/// The first objective of earlier solutions is never worse, which leaves the others to compare:
/// two objectives take O(N log N), three O(N log² N), and more search a tree.
fn pareto_fronts(population: &[Solution]) -> Vec<Vec<usize>> {
    let n = population.len();
    let problem = &population[0].problem;
    let m = problem.number_of_objectives;
    let constrained = problem.has_constraints();

    // One row per solution, smaller is better: violation, then the objectives.
    let width = m + 1;
    let mut rows: Vec<i64> = Vec::with_capacity(n * width);
    for s in population {
        let infeasible = constrained && s.constraint_violation > 0;
        rows.push(if infeasible { order_key(s.constraint_violation_magnitude) } else { i64::MIN });
        rows.extend((0..m).map(|k| {
            let v = s.objective_fitness_values[k];
            order_key(if problem.direction.as_ref().is_some_and(|d| d[k] == -1) { v } else { -v })
        }));
    }
    let row = |i: usize| &rows[i * width..][..width];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| row(a).cmp(row(b)).then(a.cmp(&b)));

    let mut rank = vec![0usize; n];
    let mut fronts = 0;
    for group in order.chunk_by(|&a, &b| row(a)[0] == row(b)[0]) {
        // Equal solutions share a front, so only the first of them is placed.
        let distinct = || group.chunk_by(|&a, &b| row(a) == row(b));
        let mut last = 0;
        let mut place = |equal: &[usize], front: usize| {
            equal.iter().for_each(|&i| rank[i] = fronts + front);
            last = last.max(front);
        };
        match m {
            1 => distinct().enumerate().for_each(|(front, equal)| place(equal, front)),
            2 => {
                // The smallest second objective in each front.
                let mut smallest: Vec<i64> = Vec::new();
                for equal in distinct() {
                    let y = row(equal[0])[2];
                    let front = smallest.partition_point(|&other| other <= y);
                    if front == smallest.len() {
                        smallest.push(y);
                    } else {
                        smallest[front] = y;
                    }
                    place(equal, front);
                }
            }
            3 => {
                // Each front's (second, third) objectives that no other pair in it dominates: as
                // the second grows, the third shrinks.
                let mut stairs: Vec<BTreeMap<i64, i64>> = Vec::new();
                for equal in distinct() {
                    let (y, z) = (row(equal[0])[2], row(equal[0])[3]);
                    let front =
                        stairs.partition_point(|s| s.range(..=y).next_back().is_some_and(|(_, &other)| other <= z));
                    if front == stairs.len() {
                        stairs.push(BTreeMap::new());
                    }
                    let stair = &mut stairs[front];
                    while let Some((&worse, _)) = stair.range(y..).next().filter(|(_, &other)| other >= z) {
                        stair.remove(&worse);
                    }
                    stair.insert(y, z);
                    place(equal, front);
                }
            }
            _ => {
                let first: Vec<usize> = distinct().map(|equal| equal[0]).collect();
                let mut tree = RankTree::new(&first, m - 1, |i| &row(i)[2..]);
                for (at, equal) in distinct().enumerate() {
                    let front = (tree.highest_dominator(1, &row(equal[0])[2..], -1) + 1) as usize;
                    tree.insert(at, front as i32);
                    place(equal, front);
                }
            }
        }
        fronts += last + 1;
    }

    let mut out: Vec<Vec<usize>> = vec![Vec::new(); fronts];
    // The order within a front breaks ties in crowding distance, so changing it changes seeded runs.
    if constrained || m == 1 || n < 200 {
        order.into_iter().for_each(|i| out[rank[i]].push(i));
    } else {
        (0..n).for_each(|i| out[rank[i]].push(i));
    }
    out
}

/// A balanced k-d tree over points that are given their ranks one by one, for finding the highest
/// rank among the points that are nowhere larger than a given one.
struct RankTree {
    width: usize,
    leaves: usize,
    /// Position in the tree of each point, in the order given to [`new`](Self::new).
    position: Vec<usize>,
    /// By position: coordinates, and rank (-1 until inserted).
    points: Vec<i64>,
    ranks: Vec<i32>,
    /// By node (1 is the root, `i`'s children are `2i` and `2i + 1`), over its inserted points:
    /// the smallest and largest coordinates, and the highest rank.
    low: Vec<i64>,
    high: Vec<i64>,
    top: Vec<i32>,
}

impl RankTree {
    fn new<'a>(ids: &[usize], width: usize, point: impl Fn(usize) -> &'a [i64]) -> Self {
        let n = ids.len();
        let leaves = (n / 8).next_power_of_two();
        let mut by_position: Vec<usize> = (0..n).collect();
        let mut nodes = 1;
        let mut coordinate = 0;
        while nodes < leaves {
            for node in 0..nodes {
                let part = &mut by_position[n * node / nodes..n * (node + 1) / nodes];
                let middle = n * (2 * node + 1) / (2 * nodes) - n * node / nodes;
                part.select_nth_unstable_by_key(middle, |&at| point(ids[at])[coordinate]);
            }
            nodes *= 2;
            coordinate = (coordinate + 1) % width;
        }
        let mut position = vec![0; n];
        by_position.iter().enumerate().for_each(|(p, &at)| position[at] = p);
        RankTree {
            width,
            leaves,
            position,
            points: by_position.iter().flat_map(|&at| point(ids[at])).copied().collect(),
            ranks: vec![-1; n],
            low: vec![i64::MAX; 2 * leaves * width],
            high: vec![i64::MIN; 2 * leaves * width],
            top: vec![-1; 2 * leaves],
        }
    }

    fn insert(&mut self, at: usize, rank: i32) {
        let (w, p) = (self.width, self.position[at]);
        self.ranks[p] = rank;
        let point = &self.points[p * w..][..w];
        // The leaf whose range `n * leaf / leaves ..` holds `p`.
        let mut node = self.leaves + ((p + 1) * self.leaves - 1) / self.ranks.len();
        while node > 0 {
            self.top[node] = self.top[node].max(rank);
            for (k, &v) in point.iter().enumerate() {
                let (low, high) = (&mut self.low[node * w + k], &mut self.high[node * w + k]);
                *low = v.min(*low);
                *high = v.max(*high);
            }
            node /= 2;
        }
    }

    /// The highest rank below `node` among the points `<= point` in every coordinate, or `best`
    /// if none is higher.
    fn highest_dominator(&self, node: usize, point: &[i64], best: i32) -> i32 {
        let w = self.width;
        let covers = |other: &[i64]| other.iter().zip(point).all(|(a, b)| a <= b);
        if self.top[node] <= best || !covers(&self.low[node * w..][..w]) {
            return best;
        }
        if covers(&self.high[node * w..][..w]) {
            return self.top[node];
        }
        if node >= self.leaves {
            let (n, leaf) = (self.ranks.len(), node - self.leaves);
            return (n * leaf / self.leaves..n * (leaf + 1) / self.leaves)
                .filter(|&p| self.ranks[p] > best && covers(&self.points[p * w..][..w]))
                .map(|p| self.ranks[p])
                .fold(best, i32::max);
        }
        let (left, right) = (2 * node, 2 * node + 1);
        let (a, b) = if self.top[left] >= self.top[right] { (left, right) } else { (right, left) };
        self.highest_dominator(b, point, self.highest_dominator(a, point, best))
    }
}

/// Crowding distance assignment for a single front.
/// Returns a vector of crowding distances indexed by position in `front_indices`.
pub fn crowding_distance(population: &[Solution], front_indices: &[usize]) -> Vec<f64> {
    let n = front_indices.len();
    if n <= 2 {
        return vec![f64::INFINITY; n];
    }

    let mut distances = vec![0.0f64; n];
    let n_objectives = population[front_indices[0]].problem.number_of_objectives;

    for m in 0..n_objectives {
        // The front by objective m, equal values in the order given. NaN goes to the ends.
        let mut sorted: Vec<(f64, usize)> = front_indices
            .iter()
            .enumerate()
            .map(|(local, &i)| (population[i].objective_fitness_values[m] + 0.0, local)) // -0.0 is 0.0
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        let (first, last) = (sorted[0], sorted[n - 1]);
        // Boundary solutions get infinite distance
        distances[first.1] = f64::INFINITY;
        distances[last.1] = f64::INFINITY;

        let range = last.0 - first.0;
        if range > f64::EPSILON {
            for three in sorted.windows(3) {
                distances[three[1].1] += (three[2].0 - three[0].0) / range;
            }
        }
    }

    distances
}


#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;
    use std::sync::Arc;
    use crate::core::{EvalFn, Problem, Solution};
    use crate::gatypes::{SolutionDataTypes, Real};
    use crate::benchmark_objective_functions::parabloid_5;

    #[test]
    fn test_pareto_dominance_sol1_dominates() {
        let problem = Arc::new(Problem {
            solution_length: 5,
            number_of_objectives: 1,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![1]), // maximize
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(parabloid_5),
        });

        let mut sol1 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![10.0, 10.0, 10.0, 10.0, 10.0],
            objective_fitness_values: smallvec![],
            constraint_values: smallvec![], returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let mut sol2 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![1.0, 1.0, 1.0, 1.0, 1.0],
            objective_fitness_values: smallvec![],
            constraint_values: smallvec![], returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };

        sol1.evaluate();
        sol2.evaluate();

        let result = ParetoDominance.compare_solutions(&sol1, &sol2);
        assert_eq!(result, -1); // sol1 has higher value, maximizing => sol1 dominates
    }

    #[test]
    fn test_pareto_dominance_sol2_dominates() {
        let problem = Arc::new(Problem {
            solution_length: 5,
            number_of_objectives: 1,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1]), // minimize
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(parabloid_5),
        });

        let mut sol1 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![10.0, 10.0, 10.0, 10.0, 10.0],
            objective_fitness_values: smallvec![],
            constraint_values: smallvec![], returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };
        let mut sol2 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![1.0, 1.0, 1.0, 1.0, 1.0],
            objective_fitness_values: smallvec![],
            constraint_values: smallvec![], returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: false,
            evaluated: false,
        };

        sol1.evaluate();
        sol2.evaluate();

        let result = ParetoDominance.compare_solutions(&sol1, &sol2);
        assert_eq!(result, 1); // sol2 has lower value, minimizing => sol2 dominates
    }

    #[test]
    fn test_pareto_dominance_non_dominated() {
        let problem = Arc::new(Problem {
            solution_length: 2,
            number_of_objectives: 2,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1, -1]), // minimize both
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(|x| vec![x[0], x[1]]),
        });

        // sol1 is better on obj0, sol2 is better on obj1 => non-dominated
        let sol1 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![1.0, 10.0],
            objective_fitness_values: smallvec![1.0, 10.0],
            constraint_values: smallvec![], returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: true,
            evaluated: true,
        };
        let sol2 = Solution {
            problem: Arc::clone(&problem),
            solution: vec![10.0, 1.0],
            objective_fitness_values: smallvec![10.0, 1.0],
            constraint_values: smallvec![], returned_constraints: Default::default(),
            constraint_violation: 0,
            constraint_violation_magnitude: 0.0,
            feasible: true,
            evaluated: true,
        };

        let result = ParetoDominance.compare_solutions(&sol1, &sol2);
        assert_eq!(result, 0);
    }

    #[test]
    fn test_fast_non_dominated_sort() {
        let problem = Arc::new(Problem {
            solution_length: 2,
            number_of_objectives: 2,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1, -1]),
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(|x| vec![x[0], x[1]]),
        });

        let population = vec![
            // Front 0: Pareto-optimal
            Solution { problem: Arc::clone(&problem), solution: vec![1.0, 5.0], objective_fitness_values: smallvec![1.0, 5.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
            Solution { problem: Arc::clone(&problem), solution: vec![5.0, 1.0], objective_fitness_values: smallvec![5.0, 1.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
            // Front 1: dominated by front 0
            Solution { problem: Arc::clone(&problem), solution: vec![3.0, 6.0], objective_fitness_values: smallvec![3.0, 6.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
            // Front 1: dominated by front 0
            Solution { problem: Arc::clone(&problem), solution: vec![6.0, 3.0], objective_fitness_values: smallvec![6.0, 3.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
            // Front 2: dominated by front 1
            Solution { problem: Arc::clone(&problem), solution: vec![10.0, 10.0], objective_fitness_values: smallvec![10.0, 10.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
        ];

        let fronts = fast_non_dominated_sort(&population, &ParetoDominance);

        assert_eq!(fronts.len(), 3);
        assert_eq!(fronts[0].len(), 2); // front 0: indices 0,1
        assert_eq!(fronts[1].len(), 2); // front 1: indices 2,3
        assert_eq!(fronts[2].len(), 1); // front 2: index 4
    }

    #[test]
    fn test_crowding_distance_boundary() {
        let problem = Arc::new(Problem {
            solution_length: 2,
            number_of_objectives: 2,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1, -1]),
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
                SolutionDataTypes::Real(Real::new(Some(0.), Some(100.))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(|x| vec![x[0], x[1]]),
        });

        let population = vec![
            Solution { problem: Arc::clone(&problem), solution: vec![1.0, 5.0], objective_fitness_values: smallvec![1.0, 5.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
            Solution { problem: Arc::clone(&problem), solution: vec![3.0, 3.0], objective_fitness_values: smallvec![3.0, 3.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
            Solution { problem: Arc::clone(&problem), solution: vec![5.0, 1.0], objective_fitness_values: smallvec![5.0, 1.0], constraint_values: smallvec![], returned_constraints: Default::default(), constraint_violation: 0, constraint_violation_magnitude: 0.0, feasible: true, evaluated: true },
        ];

        let front = vec![0, 1, 2];
        let distances = crowding_distance(&population, &front);

        // boundary solutions should have infinite distance
        assert_eq!(distances[0], f64::INFINITY);
        assert_eq!(distances[2], f64::INFINITY);
        // middle solution should have finite distance
        assert!(distances[1].is_finite());
        assert!(distances[1] > 0.0);
    }

    // Reference O(N³) non-dominated sort by repeated peeling — obviously correct, used to
    // cross-validate Best-Order-Sort.
    fn naive_reference_fronts(pop: &[Solution], dom: &ParetoDominance) -> Vec<usize> {
        let n = pop.len();
        let mut rank = vec![usize::MAX; n];
        let mut assigned = 0;
        let mut f = 0;
        while assigned < n {
            let mut this = Vec::new();
            for s in 0..n {
                if rank[s] != usize::MAX {
                    continue;
                }
                let dominated = (0..n).any(|t| {
                    t != s && rank[t] == usize::MAX && dom.compare_solutions(&pop[t], &pop[s]) == -1
                });
                if !dominated {
                    this.push(s);
                }
            }
            for &s in &this {
                rank[s] = f;
                assigned += 1;
            }
            f += 1;
        }
        rank
    }

    fn fronts_to_rank(fronts: &[Vec<usize>], n: usize) -> Vec<usize> {
        let mut r = vec![usize::MAX; n];
        for (f, front) in fronts.iter().enumerate() {
            for &s in front {
                r[s] = f;
            }
        }
        r
    }

    /// The Pareto sort gives the fronts of the definition, and so does the sort for other
    /// comparisons. Few distinct values, so there are many ties, equal solutions and fronts.
    #[test]
    fn sorts_match_the_definition() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(42);
        for (n, m) in [(1, 2), (9, 4), (40, 1), (60, 2), (60, 3), (60, 4), (120, 5), (250, 2), (250, 3), (250, 4), (250, 6)] {
            for constrained in [false, true] {
                let problem = problem(m, constrained);
                let pop: Vec<Solution> = (0..n)
                    .map(|_| {
                        let objs: Vec<f64> = (0..m).map(|_| [-1.5, -0.0, 0.0, 1.0, 2.0, f64::INFINITY][rng.gen_range(0..6)]).collect();
                        let v = if constrained { rng.gen_range(0..3) } else { 0 };
                        evaluated(&problem, &objs, v, if v > 0 { rng.gen_range(1..4) as f64 } else { 0.0 })
                    })
                    .collect();
                let expected = naive_reference_fronts(&pop, &ParetoDominance);
                assert_eq!(fronts_to_rank(&pareto_fronts(&pop), n), expected, "n={n} m={m} constrained={constrained}");
                assert_eq!(fronts_to_rank(&ens_ss_fronts(&pop, &ParetoDominance), n), expected);
            }
        }
    }

    /// Timing only: `cargo test --release bench_sort -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_sort() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        for m in [2, 3, 4, 6, 10] {
            for n in [50, 200, 2_000, 20_000] {
                let mut rng = SmallRng::seed_from_u64(7);
                let problem = problem(m, false);
                let mut time = |spread: f64, sort: &dyn Fn(&[Solution]) -> Vec<Vec<usize>>| {
                    // `spread` 1: uniform points, many fronts. Near 0: nearly all in one front.
                    let pop: Vec<Solution> = (0..n)
                        .map(|_| {
                            let x: Vec<f64> = (0..m).map(|_| rng.gen::<f64>()).collect();
                            let length = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                            let objs: Vec<f64> = x.iter().map(|v| spread * v + (1.0 - spread) * v / length).collect();
                            evaluated(&problem, &objs, 0, 0.0)
                        })
                        .collect();
                    let started = std::time::Instant::now();
                    let mut runs = 0;
                    while runs == 0 || started.elapsed().as_secs_f64() < 0.05 {
                        std::hint::black_box(sort(&pop));
                        runs += 1;
                    }
                    started.elapsed().as_secs_f64() * 1e3 / runs as f64
                };
                let mut line = format!("{m:>2} objectives, {n:>6} solutions:");
                for (name, spread) in [("many fronts", 1.0), ("one front", 0.001)] {
                    let (fast, simple) = (time(spread, &pareto_fronts), time(spread, &|p| ens_ss_fronts(p, &ParetoDominance)));
                    line += &format!("  {name} {fast:>8.3} ms (simple sort {simple:>8.3})");
                }
                println!("{line}");
            }
        }
    }

    /// Fronts are right exactly when (a) nobody dominates a member of their own front and
    /// (b) everyone after front 0 is dominated by someone in the front before.
    ///
    /// Why that is enough: by (b) a member of front k ends a chain of k dominators, so its true
    /// rank is at least k. If some y in front j >= k dominated an x in front k, following (b)
    /// down from y reaches a z in front k that also dominates x (dominance is transitive),
    /// which (a) forbids. So its true rank is also at most k.
    pub(super) fn assert_valid_fronts<D: Dominance + ?Sized>(pop: &[Solution], dom: &D, fronts: &[Vec<usize>]) {
        let mut members: Vec<usize> = fronts.concat();
        members.sort_unstable();
        assert!(members.iter().copied().eq(0..pop.len()), "every solution belongs to exactly one front");
        let beaten_by = |front: &[usize], x: usize| {
            front.iter().any(|&y| y != x && dom.compare_solutions(&pop[y], &pop[x]) == -1)
        };
        for (k, front) in fronts.iter().enumerate() {
            assert!(!front.is_empty(), "front {k} is empty");
            for &x in front {
                assert!(!beaten_by(front, x), "front {k} contains {x} and a solution that dominates it");
                assert!(k == 0 || beaten_by(&fronts[k - 1], x), "{x} belongs before front {k}");
            }
        }
    }

    fn problem(m: usize, constrained: bool) -> Arc<Problem> {
        let p = Problem::new(1, m, None, None, None,
            vec![SolutionDataTypes::Real(Real::new(Some(0.), Some(1.)))], |x| x.clone());
        Arc::new(if constrained { p.with_variable_constraints(vec![|_: &Vec<f64>| 0.0]) } else { p })
    }

    fn evaluated(problem: &Arc<Problem>, objectives: &[f64], violation: usize, magnitude: f64) -> Solution {
        Solution {
            problem: Arc::clone(problem),
            solution: vec![0.0],
            objective_fitness_values: objectives.into(),
            constraint_values: smallvec![], returned_constraints: Default::default(),
            evaluated: true,
            constraint_violation: violation,
            constraint_violation_magnitude: magnitude,
            feasible: violation == 0,
        }
    }

    /// Every sort relies on dominance being a strict partial order. Checked on every triple of a
    /// grid that includes ties, infinity and NaN, with and without constraints.
    #[test]
    fn dominance_is_a_strict_partial_order() {
        for (m, constrained) in [(1, false), (2, false), (3, false), (1, true), (2, true)] {
            let problem = problem(m, constrained);
            let values = [0.0, 1.0, f64::INFINITY, f64::NAN];
            let states: &[(usize, f64)] = if constrained { &[(0, 0.0), (1, 0.5), (1, 1.0), (2, 0.5)] } else { &[(0, 0.0)] };
            let mut pop = Vec::new();
            for code in 0..values.len().pow(m as u32) {
                let objs: Vec<f64> = (0..m).map(|k| values[code / values.len().pow(k as u32) % values.len()]).collect();
                pop.extend(states.iter().map(|&(v, mag)| evaluated(&problem, &objs, v, mag)));
            }
            let n = pop.len();
            let show = |i: usize| format!("{:?}/{}", pop[i].objective_fitness_values, pop[i].constraint_violation);
            let cmp: Vec<Vec<i32>> =
                (0..n).map(|a| (0..n).map(|b| ParetoDominance.compare_solutions(&pop[a], &pop[b])).collect()).collect();
            for a in 0..n {
                assert_eq!(cmp[a][a], 0, "{} dominates itself", show(a));
                for b in 0..n {
                    assert_eq!(cmp[a][b], -cmp[b][a], "{} vs {} depends on the order", show(a), show(b));
                    let nan = |i: usize| pop[i].objective_fitness_values.iter().any(|v| v.is_nan());
                    assert!(!(nan(a) && !nan(b)) || cmp[a][b] == 1, "{} is not beaten by {}", show(a), show(b));
                    for c in 0..n {
                        assert!(cmp[a][b] != -1 || cmp[b][c] != -1 || cmp[a][c] == -1,
                            "{} beats {} beats {}, but not transitively", show(a), show(b), show(c));
                    }
                }
            }
        }
    }

    /// Certifies the sort on random, tie-heavy populations.
    #[test]
    fn sorts_give_valid_fronts() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(11);
        for n in [1, 2, 7, 60, 199, 200, 320] {
            for m in 1..=4 {
                for (constrained, nan_share) in [(false, 0.0), (true, 0.0), (false, 0.2), (true, 0.2), (false, 1.0)] {
                    let problem = problem(m, constrained);
                    let pop: Vec<Solution> = (0..n)
                        .map(|_| {
                            let mut objs: Vec<f64> = (0..m).map(|_| rng.gen_range(0..6) as f64).collect();
                            if rng.gen::<f64>() < nan_share {
                                objs[rng.gen_range(0..m)] = f64::NAN;
                            }
                            let v = if constrained { rng.gen_range(0..3) } else { 0 };
                            evaluated(&problem, &objs, v, if v > 0 { rng.gen_range(1..4) as f64 } else { 0.0 })
                        })
                        .collect();
                    fast_non_dominated_sort(&pop, &ParetoDominance); // certifies its own result
                }
            }
        }
    }
}
