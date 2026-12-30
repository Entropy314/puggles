use crate::core::{Problem, Solution};


pub trait Dominance: Send + Sync {
    fn compare_solutions(&self, solution_1: &Solution, solution_2: &Solution) -> i32;

    /// [`compare_solutions`](Self::compare_solutions) for two solutions known to have no NaN
    /// objective: the sorts' inner loop, which can skip that check.
    #[inline]
    fn compare_without_nan(&self, solution_1: &Solution, solution_2: &Solution) -> i32 {
        self.compare_solutions(solution_1, solution_2)
    }
}

#[derive(Debug)]
pub struct ParetoDominance;

#[inline]
fn has_nan(solution: &Solution) -> bool {
    solution.objective_fitness_values.iter().any(|v| v.is_nan())
}

impl Dominance for ParetoDominance {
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
        //   1. fewer violated constraints wins (feasible therefore beats infeasible);
        //   2. equally infeasible → the smaller *total violation magnitude* wins. A bare count
        //      cannot separate "1 metre outside" from "1000 metres outside", and falling
        //      through to objective comparison here ranks infeasible solutions on objectives
        //      that are not yet meaningful;
        //   3. otherwise → ordinary Pareto comparison on the objectives.
        if problem.has_constraints() {
            if solution_1.constraint_violation != solution_2.constraint_violation {
                return if solution_1.constraint_violation < solution_2.constraint_violation { -1 } else { 1 };
            }
            if solution_1.constraint_violation > 0 {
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

/// Single-objective specialization of [`fast_non_dominated_sort`] (O(N log N) instead of O(N²)).
/// Reproduces `ParetoDominance`'s M=1 ordering: constraint violations first (only when
/// `objective_constraint` is present and non-empty), then the direction-adjusted objective.
// ponytail: assumes Pareto-style dominance, the only `Dominance` impl. If a non-Pareto
// `Dominance` is ever added, guard the M=1 branch in `fast_non_dominated_sort` on it.
fn single_objective_fronts(population: &[Solution]) -> Vec<Vec<usize>> {
    let problem = &population[0].problem;
    let use_constraints = problem.has_constraints();
    // ParetoDominance only negates the objective when direction[0] == -1 (minimize); when
    // direction is None it does not negate (treats it as maximize). Mirror that exactly.
    let minimize = problem.direction.as_ref().is_some_and(|d| d[0] == -1);

    // Sort key: smaller `primary` (fewer violations) is better, then smaller violation
    // magnitude among equally-infeasible solutions, then higher `adj`. Mirrors the three
    // tiers of `ParetoDominance` exactly so this fast path yields identical fronts.
    let key = |i: usize| -> (usize, f64, f64) {
        let primary = if use_constraints { population[i].constraint_violation } else { 0 };
        // Magnitude only separates solutions that are both infeasible.
        let magnitude = if use_constraints && primary > 0 {
            population[i].constraint_violation_magnitude
        } else {
            0.0
        };
        let obj = population[i].objective_fitness_values[0];
        (primary, magnitude, if minimize { -obj } else { obj })
    };

    let mut order: Vec<usize> = (0..population.len()).collect();
    order.sort_by(|&a, &b| {
        let (pa, ma, aa) = key(a);
        let (pb, mb, ab) = key(b);
        pa.cmp(&pb)
            .then(ma.partial_cmp(&mb).unwrap_or(std::cmp::Ordering::Equal)) // magnitude ascending
            .then(ab.partial_cmp(&aa).unwrap_or(std::cmp::Ordering::Equal)) // adj descending
            .then(a.cmp(&b)) // deterministic tie-break by index
    });

    // Consecutive equal keys are mutually non-dominated → same front; a strictly better key
    // dominates → an earlier front. Same exact-f64 tie handling as the general path.
    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut prev: Option<(usize, f64, f64)> = None;
    for &i in &order {
        let k = key(i);
        if prev == Some(k) {
            current.push(i);
        } else {
            if !current.is_empty() {
                fronts.push(std::mem::take(&mut current));
            }
            current.push(i);
            prev = Some(k);
        }
    }
    if !current.is_empty() {
        fronts.push(current);
    }
    fronts
}

/// Fast non-dominated sorting (Deb et al., 2002).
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
    // Single-objective fast path: O(N log N), skipping the pairwise machinery entirely.
    if population[0].problem.number_of_objectives == 1 {
        return single_objective_fronts(population);
    }
    // Constraint dominance (feasibility beats objectives) breaks Best-Order-Sort's
    // objective-sorted invariant, so constrained problems use ENS-SS (which folds constraint
    // violations into its sort key). The common unconstrained case uses Best-Order-Sort.
    let use_constraints = population[0].problem.has_constraints();
    // Best-Order-Sort only pays off once the population is large enough — below ~N=200 its
    // per-objective sorted-list overhead makes ENS-SS faster (it's ~0.8× at N=100), while it
    // grows to ~1.4× at N=500 and ~2.3× at N=4000. Route small sorts to ENS so there is never a
    // regression. // ponytail: threshold from the `bench_sort_bos_vs_ens` micro-benchmark (Apple M3);
    // re-run it (`cargo test --release -- --ignored bench_sort_bos_vs_ens`) if the sort or hardware changes.
    if use_constraints || population.len() < 200 {
        ens_ss_fronts(population, dominance)
    } else {
        best_order_sort(population, dominance)
    }
}

/// Efficient Non-dominated Sort, sequential search. Exact fronts; handles constraint dominance.
/// Replaces the classic O(MN²) all-pairs Deb-2002 loop — a solution is only compared against
/// already-placed ones, no O(N)-Vec-per-item domination bookkeeping.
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
    let primary = |i: usize| -> usize {
        if use_constraints {
            population[i].constraint_violation
        } else {
            0
        }
    };
    // Violation magnitude, which only separates solutions that are both infeasible.
    let magnitude = |i: usize| -> f64 {
        if use_constraints && population[i].constraint_violation > 0 {
            population[i].constraint_violation_magnitude
        } else {
            0.0
        }
    };

    // Best-first order: fewer constraint violations, then smaller violation magnitude, then
    // adjusted objectives descending (lexicographic), then index. Guarantees a solution can
    // only be dominated by one sorted before it — the invariant ENS relies on.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        primary(a)
            .cmp(&primary(b))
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

/// Best-Order-Sort (Roy, Islam, Deb 2016) for unconstrained problems. Same exact fronts as ENS,
/// but each solution is only compared within per-objective sorted lists, so the comparison count
/// grows more slowly with population size. Unconstrained only: the objective-sorted
/// invariant doesn't hold under constraint dominance; `fast_non_dominated_sort` routes constrained
/// problems to `ens_ss_fronts`.
#[allow(clippy::needless_range_loop)] // the scan indexes q[k][i] and comp[k][f] in lock-step
fn best_order_sort<D: Dominance + ?Sized>(population: &[Solution], dominance: &D) -> Vec<Vec<usize>> {
    let n = population.len();
    let problem = &population[0].problem;
    let m = problem.number_of_objectives;
    // Adjusted objective with "smaller = better" so each list sorts ascending (best first).
    let signs: Vec<f64> = (0..m)
        .map(|k| match &problem.direction {
            Some(d) if d[k] == -1 => 1.0, // minimize: smaller objective is better
            _ => -1.0,                    // maximize: negate so smaller adjusted is better
        })
        .collect();
    let adj = |s: usize, k: usize| population[s].objective_fitness_values[k] * signs[k];

    // One sorted list per objective (ascending adjusted; lexicographic + index tie-break → a
    // deterministic total order).
    let q: Vec<Vec<usize>> = (0..m)
        .map(|k| {
            let mut v: Vec<usize> = (0..n).collect();
            v.sort_by(|&a, &b| {
                adj(a, k)
                    .partial_cmp(&adj(b, k))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        for kk in 0..m {
                            match adj(a, kk).partial_cmp(&adj(b, kk)).unwrap_or(std::cmp::Ordering::Equal) {
                                std::cmp::Ordering::Equal => continue,
                                o => return o,
                            }
                        }
                        std::cmp::Ordering::Equal
                    })
                    .then(a.cmp(&b))
            });
            v
        })
        .collect();

    let mut rank = vec![usize::MAX; n];
    let mut is_ranked = vec![false; n];
    // comp[k][f] = solutions already ranked into front f that have appeared in objective k so far.
    let mut comp: Vec<Vec<Vec<usize>>> = vec![Vec::new(); m];
    let mut ranked_count = 0usize;

    'scan: for i in 0..n {
        for k in 0..m {
            let s = q[k][i];
            if is_ranked[s] {
                let r = rank[s];
                if comp[k].len() <= r {
                    comp[k].resize(r + 1, Vec::new());
                }
                comp[k][r].push(s);
                continue;
            }
            // Lowest front in objective k's comparison sets with no solution dominating s.
            let mut target = None;
            for f in 0..comp[k].len() {
                let dominated = comp[k][f]
                    .iter()
                    .any(|&t| dominance.compare_without_nan(&population[t], &population[s]) == -1);
                if !dominated {
                    target = Some(f);
                    break;
                }
            }
            let f = match target {
                Some(f) => f,
                None => {
                    comp[k].push(Vec::new());
                    comp[k].len() - 1
                }
            };
            rank[s] = f;
            is_ranked[s] = true;
            comp[k][f].push(s);
            ranked_count += 1;
            if ranked_count == n {
                break 'scan;
            }
        }
    }

    let max_rank = rank.iter().copied().filter(|&r| r != usize::MAX).max().unwrap_or(0);
    let mut fronts: Vec<Vec<usize>> = vec![Vec::new(); max_rank + 1];
    for s in 0..n {
        fronts[rank[s]].push(s);
    }
    fronts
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
        // Sort front by objective m
        let mut sorted_local: Vec<usize> = (0..n).collect();
        sorted_local.sort_by(|&a, &b| {
            let va = population[front_indices[a]].objective_fitness_values[m];
            let vb = population[front_indices[b]].objective_fitness_values[m];
            va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
        });

        let f_min = population[front_indices[sorted_local[0]]].objective_fitness_values[m];
        let f_max = population[front_indices[sorted_local[n - 1]]].objective_fitness_values[m];
        let range = f_max - f_min;

        // Boundary solutions get infinite distance
        distances[sorted_local[0]] = f64::INFINITY;
        distances[sorted_local[n - 1]] = f64::INFINITY;

        if range > f64::EPSILON {
            for i in 1..(n - 1) {
                let prev = population[front_indices[sorted_local[i - 1]]].objective_fitness_values[m];
                let next = population[front_indices[sorted_local[i + 1]]].objective_fitness_values[m];
                distances[sorted_local[i]] += (next - prev) / range;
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

    #[test]
    fn test_best_order_sort_matches_naive() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(42);
        // Small objective range → lots of ties and multiple fronts, the stressful case.
        for &(n, m) in &[(20usize, 2usize), (30, 3), (50, 3), (40, 4), (60, 2)] {
            let problem = Arc::new(Problem {
                solution_length: 1,
                number_of_objectives: m,
                objective_constraint: None,
                objective_constraint_operands: None,
                direction: Some(vec![-1; m]),
                solution_data_types: vec![SolutionDataTypes::Real(Real::new(Some(0.), Some(1.)))],
                variable_constraints: None,
                number_of_constraints: 0,
                encoding: crate::core::Encoding::PerGene,
                eval_fn: EvalFn::single(|x| x.clone()),
            });
            let pop: Vec<Solution> = (0..n)
                .map(|_| {
                    let objs: Vec<f64> = (0..m).map(|_| (rng.gen::<u32>() % 5) as f64).collect();
                    Solution {
                        problem: Arc::clone(&problem),
                        solution: vec![0.0],
                        objective_fitness_values: objs.into(),
                        constraint_values: smallvec![], returned_constraints: Default::default(),
                        evaluated: true,
                        constraint_violation: 0,
                        constraint_violation_magnitude: 0.0,
                        feasible: true,
                    }
                })
                .collect();

            let bos = fronts_to_rank(&best_order_sort(&pop, &ParetoDominance), n);
            let naive = naive_reference_fronts(&pop, &ParetoDominance);
            assert_eq!(bos, naive, "Best-Order-Sort ranks differ from naive for n={n} m={m}");
        }
    }

    // Timing only: `cargo test bench_sort -- --ignored --nocapture`. Compares Best-Order-Sort
    // vs ENS-SS on random M=3 populations across sizes, to see where BOS's edge appears.
    #[test]
    #[ignore]
    fn bench_sort_bos_vs_ens() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        use std::time::Instant;
        let m = 3;
        for &n in &[100usize, 200, 500, 1000, 2000, 4000] {
            let mut rng = SmallRng::seed_from_u64(7);
            let problem = Arc::new(Problem {
                solution_length: 1,
                number_of_objectives: m,
                objective_constraint: None,
                objective_constraint_operands: None,
                direction: Some(vec![-1; m]),
                solution_data_types: vec![SolutionDataTypes::Real(Real::new(Some(0.), Some(1.)))],
                variable_constraints: None,
                number_of_constraints: 0,
                encoding: crate::core::Encoding::PerGene,
                eval_fn: EvalFn::single(|x| x.clone()),
            });
            let pop: Vec<Solution> = (0..n)
                .map(|_| Solution {
                    problem: Arc::clone(&problem),
                    solution: vec![0.0],
                    objective_fitness_values: (0..m).map(|_| rng.gen::<f64>()).collect(),
                    constraint_values: smallvec![], returned_constraints: Default::default(),
                    evaluated: true,
                    constraint_violation: 0,
                    constraint_violation_magnitude: 0.0,
                    feasible: true,
                })
                .collect();
            let reps = 50;
            let t = Instant::now();
            for _ in 0..reps {
                std::hint::black_box(best_order_sort(&pop, &ParetoDominance));
            }
            let bos_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                std::hint::black_box(ens_ss_fronts(&pop, &ParetoDominance));
            }
            let ens_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            println!(
                "N={n:>5}  BOS {bos_us:>9.1} µs   ENS {ens_us:>9.1} µs   speedup {:.2}×",
                ens_us / bos_us
            );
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

    /// Certifies both sorts (ENS below 200 solutions or with constraints, Best-Order-Sort above)
    /// and the single-objective path on random, tie-heavy populations.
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
