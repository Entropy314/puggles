//! 0.5.0: closure objectives, constraint values returned with the objectives, and ask/tell. Each
//! is compared with a path that already existed.

#![allow(clippy::ptr_arg)] // objectives take `&Vec<f64>`, as in the library

use puggles::checkpoint::GaState;
use puggles::core::{EvalFn, Problem, Solution};
use puggles::gatypes::{Real, SolutionDataTypes};
use puggles::genetic_algorithms_v2::{ExecutionMode, NSGAII};
use puggles::nsga3::NSGAIII;
use std::sync::Arc;

const N: usize = 5;

fn zdt1(x: &Vec<f64>) -> Vec<f64> {
    let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / (x.len() - 1) as f64;
    vec![x[0], g * (1.0 - (x[0] / g).sqrt())]
}

/// Feasible when x0 >= 0.3 and x1 <= 0.8.
fn g(x: &[f64]) -> [f64; 2] {
    [0.3 - x[0], x[1] - 0.8]
}

fn with_g(x: &Vec<f64>) -> Vec<f64> {
    [zdt1(x), g(x).to_vec()].concat()
}

fn problem(f: impl Fn(&Vec<f64>) -> Vec<f64> + Send + Sync + 'static) -> Problem {
    Problem::new(N, 2, None, None, None, vec![SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))); N], f)
}

fn data(solutions: &[Solution]) -> Vec<(Vec<f64>, Vec<f64>, usize, f64)> {
    solutions
        .iter()
        .map(|s| {
            (s.solution.clone(), s.objective_fitness_values.to_vec(), s.constraint_violation, s.constraint_violation_magnitude)
        })
        .collect()
}

fn run2(p: Problem) -> NSGAII {
    let mut ga = NSGAII::new(Arc::new(p), 40, ExecutionMode::Sequential).with_seed(9);
    ga.run(1_230); // not a multiple of the population: the last generation is partial
    ga
}

#[test]
fn a_closure_can_own_its_data() {
    let table: Vec<f64> = (0..N).map(|i| i as f64 / 10.0).collect();
    let mut p = problem(|_| unreachable!());
    p.eval_fn = EvalFn::batch(move |pop| {
        pop.iter().map(|x| x.iter().zip(&table).map(|(a, t)| (a - t).powi(2)).collect::<Vec<_>>()).map(|v| vec![v[..2].iter().sum(), v[2..].iter().sum()]).collect()
    });
    let ga = run2(p);
    let best = ga.get_archive().iter().map(|s| s.objective_fitness_values.iter().sum::<f64>()).fold(f64::MAX, f64::min);
    assert!(best < 1e-3, "{best}");
}

/// Constraints returned with the objectives act exactly like the same ones computed from the
/// variables, through the single and the batch path and through both optimizers.
#[test]
fn returned_constraints_match_variable_constraints() {
    let by_variables = || problem(zdt1).with_variable_constraints(vec![|x: &Vec<f64>| g(x)[0], |x: &Vec<f64>| g(x)[1]]);
    let returned = || problem(with_g).with_constraints(2);
    let batched = || {
        let mut p = problem(|_| unreachable!()).with_constraints(2);
        p.eval_fn = EvalFn::batch(|pop| pop.iter().map(with_g).collect());
        p
    };
    let expected = run2(by_variables());
    assert!(expected.population.iter().any(|s| s.feasible));
    for p in [returned(), batched()] {
        let ga = run2(p);
        assert_eq!(data(&ga.population), data(&expected.population));
        assert_eq!(data(ga.get_archive()), data(expected.get_archive()));
        for s in ga.get_archive() {
            assert_eq!(s.returned_constraints, g(&s.solution));
            assert!(s.feasible && s.solution[0] >= 0.3 && s.solution[1] <= 0.8);
        }
    }

    let run3 = |p: Problem| {
        let mut ga = NSGAIII::new(Arc::new(p), 40, 20, ExecutionMode::MultiThreaded).with_seed(9);
        ga.run(1_230);
        data(ga.get_archive())
    };
    assert_eq!(run3(returned()), run3(by_variables()));
}

#[test]
fn a_nan_constraint_value_is_a_violation() {
    let mut s = Solution::new(Arc::new(problem(zdt1).with_constraints(3)));
    s.set_outputs(vec![1.0, 2.0, f64::NAN, 0.5, 0.0]);
    assert_eq!((s.constraint_violation, s.constraint_violation_magnitude, s.feasible), (2, 1.5, false));
}

#[test]
#[should_panic(expected = "returned 2 values, but the problem has 2 objective(s) and 1 returned constraint(s)")]
fn an_objective_that_forgets_its_constraints_is_reported() {
    Solution::new(Arc::new(problem(zdt1).with_constraints(1))).evaluate();
}

/// Driving the optimizer from outside gives the same result as `run` with the same seed.
#[test]
fn ask_tell_matches_run() {
    macro_rules! check {
        ($make:expr, $budget:expr) => {{
            let mut ran = $make(problem(with_g).with_constraints(2));
            ran.run($budget);
            let mut told = $make(problem(|_| unreachable!("ask/tell never calls the objective")).with_constraints(2));
            while told.get_nfe() < $budget {
                let xs = told.ask($budget - told.get_nfe());
                assert_eq!(xs, told.ask(1), "asking again must not move on");
                told.tell(xs.iter().map(with_g).collect()).unwrap();
            }
            assert_eq!(told.get_nfe(), $budget);
            assert_eq!(data(&told.population), data(&ran.population));
            assert_eq!(data(told.get_archive()), data(ran.get_archive()));
        }};
    }
    check!(|p| NSGAII::new(Arc::new(p), 40, ExecutionMode::Sequential).with_seed(4), 1_230);
    check!(|p| NSGAIII::new(Arc::new(p), 40, 20, ExecutionMode::Sequential).with_seed(4), 1_230);
}

#[test]
fn tell_rejects_bad_input_and_can_be_retried() {
    let mut ga = NSGAII::new(Arc::new(problem(zdt1)), 10, ExecutionMode::Sequential).with_seed(1);
    let xs = ga.ask(usize::MAX);
    let good: Vec<Vec<f64>> = xs.iter().map(zdt1).collect();
    assert!(ga.tell(good[1..].to_vec()).is_err(), "a row is missing");
    let mut short = good.clone();
    short[3].pop();
    assert!(ga.tell(short).is_err(), "a value is missing");
    assert_eq!(ga.get_nfe(), 0);
    ga.tell(good.clone()).unwrap();
    assert!(ga.tell(good).is_err(), "nothing was asked");
    assert_eq!(ga.ask(usize::MAX).len(), 10, "never more than a population");
}

/// A checkpoint continues through ask/tell, and one written before 0.5.0 still loads.
#[test]
fn checkpoints_carry_returned_constraints() {
    let ga = run2(problem(with_g).with_constraints(2));
    let json = serde_json::to_string(&ga.save_state()).unwrap();
    let mut resumed = NSGAII::new(Arc::clone(&ga.problem), 40, ExecutionMode::Sequential).with_seed(2);
    resumed.load_state(serde_json::from_str(&json).unwrap());
    assert_eq!(resumed.population[0].returned_constraints, ga.population[0].returned_constraints);
    let xs = resumed.ask(usize::MAX);
    assert_eq!(xs.len(), 40, "a finished population goes straight to offspring");
    resumed.tell(xs.iter().map(with_g).collect()).unwrap();
    assert_eq!(resumed.get_nfe(), 1_270);

    let mut old: serde_json::Value = serde_json::from_str(&json).unwrap();
    old["population"][0].as_object_mut().unwrap().remove("returned_constraints");
    let state: GaState = serde_json::from_value(old).unwrap();
    assert!(state.population[0].returned_constraints.is_empty());
}
