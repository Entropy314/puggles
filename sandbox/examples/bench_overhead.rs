//! One NSGA-II or NSGA-III run in puggles or moors, for `bench_suite.py`.
//!
//! Usage: bench_overhead <puggles|moors> <nsga2|nsga3> <zdt1|dtlz2> <population> <generations> <seed> <divisions>
//!
//! Both libraries get the same objective, called once per generation. The first output line is
//! `RESULT <seconds> <seconds in the objective> <evaluations>`; one line of variables per member of
//! the final population follows. moors has no polynomial mutation and its SBX crosses every
//! variable, so it runs with its own SBX and Gaussian mutation.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;

static NANOS: AtomicU64 = AtomicU64::new(0);
static EVALS: AtomicUsize = AtomicUsize::new(0);

fn zdt1(x: &[f64]) -> Vec<f64> {
    let g = 1.0 + 9.0 * x[1..].iter().sum::<f64>() / (x.len() - 1) as f64;
    vec![x[0], g * (1.0 - (x[0] / g).sqrt())]
}

fn dtlz2(x: &[f64]) -> Vec<f64> {
    let r = 1.0 + x[2..].iter().map(|v| (v - 0.5).powi(2)).sum::<f64>();
    let ((sa, ca), (sb, cb)) = ((x[0] * PI / 2.0).sin_cos(), (x[1] * PI / 2.0).sin_cos());
    vec![r * ca * cb, r * ca * sb, r * sa]
}

fn timed<T>(evaluations: usize, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    NANOS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    EVALS.fetch_add(evaluations, Relaxed);
    out
}

struct Args {
    nsga2: bool,
    objective: fn(&[f64]) -> Vec<f64>,
    n: usize,
    m: usize,
    pop: usize,
    gens: usize,
    seed: u64,
    divisions: usize,
}

fn run_puggles(a: &Args) -> (f64, Vec<Vec<f64>>) {
    use puggles::core::{EvalFn, Problem};
    use puggles::gatypes::{Real, SolutionDataTypes};
    use puggles::genetic_algorithms_v2::{ExecutionMode, NSGAII};
    use puggles::genetic_operators::crossover::SimulatedBinaryCrossover;
    use puggles::nsga3::NSGAIII;

    let types = vec![SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))); a.n];
    let mut problem = Problem::new(a.n, a.m, None, None, None, types, |_| unreachable!("batch below"));
    let objective = a.objective;
    problem.eval_fn = EvalFn::batch(move |xs| timed(xs.len(), || xs.iter().map(|x| objective(x)).collect()));
    let problem = Arc::new(problem);
    let budget = a.pop * a.gens;
    let sbx = |eta| Box::new(SimulatedBinaryCrossover::new(Some(0.5), Some(eta)));
    if a.nsga2 {
        let mut ga = NSGAII::new(problem, a.pop, ExecutionMode::Sequential).with_seed(a.seed);
        ga.crossover_manager.set_default_real_crossover(sbx(15.0));
        let start = Instant::now();
        ga.run(budget);
        (start.elapsed().as_secs_f64(), ga.population.iter().map(|s| s.solution.clone()).collect())
    } else {
        let mut ga = NSGAIII::new(problem, a.pop, a.divisions, ExecutionMode::Sequential).with_seed(a.seed);
        ga.crossover_manager.set_default_real_crossover(sbx(30.0));
        let start = Instant::now();
        ga.run(budget);
        (start.elapsed().as_secs_f64(), ga.population.iter().map(|s| s.solution.clone()).collect())
    }
}

moors::impl_constraints_fn!(UnitCube, lower_bound = 0.0, upper_bound = 1.0);

fn run_moors(a: &Args) -> (f64, Vec<Vec<f64>>) {
    use moors::{
        DanAndDenisReferencePoints, GaussianMutation, NoDuplicatesCleaner, Nsga2Builder, Nsga3Builder,
        RandomSamplingFloat, SimulatedBinaryCrossover, StructuredReferencePoints,
    };
    use ndarray::Array2;

    let (objective, m, pop) = (a.objective, a.m, a.pop);
    let fitness = move |genes: &Array2<f64>| {
        // Only the new solutions count: moors evaluates the parents again with every generation.
        timed(genes.nrows().min(pop), || {
            let flat = genes.rows().into_iter().flat_map(|x| objective(&x.to_vec())).collect();
            Array2::from_shape_vec((genes.nrows(), m), flat).expect("m values per solution")
        })
    };
    // Same settings for both builders, which are different types.
    macro_rules! run {
        ($builder:expr, $eta:expr) => {{
            let mut ga = $builder
                .sampler(RandomSamplingFloat::new(0.0, 1.0))
                .crossover(SimulatedBinaryCrossover::new($eta))
                .mutation(GaussianMutation::new(1.0 / a.n as f64, 0.1))
                .duplicates_cleaner(NoDuplicatesCleaner)
                .fitness_fn(fitness)
                .constraints_fn(UnitCube)
                .num_vars(a.n)
                .population_size(a.pop)
                .num_offsprings(a.pop)
                .num_iterations(a.gens - 1)
                .mutation_rate(1.0)
                .crossover_rate(1.0)
                .keep_infeasible(false)
                .verbose(false)
                .seed(a.seed)
                .build()
                .expect("valid settings");
            let start = Instant::now();
            ga.run().expect("run");
            let seconds = start.elapsed().as_secs_f64();
            (seconds, ga.population.expect("a population").genes.rows().into_iter().map(|x| x.to_vec()).collect())
        }};
    }
    if a.nsga2 {
        run!(Nsga2Builder::default(), 15.0)
    } else {
        let points = (a.divisions + 1) * (a.divisions + 2) / 2; // three objectives
        run!(
            Nsga3Builder::default()
                .reference_points(DanAndDenisReferencePoints::new(points, a.m).generate())
                .are_aspirational(false),
            30.0
        )
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let number = |i: usize| args[i].parse::<usize>().expect("a number");
    let zdt = args[3] == "zdt1";
    let a = Args {
        nsga2: args[2] == "nsga2",
        objective: if zdt { zdt1 } else { dtlz2 },
        n: if zdt { 30 } else { 12 },
        m: if zdt { 2 } else { 3 },
        pop: number(4),
        gens: number(5),
        seed: number(6) as u64,
        divisions: number(7),
    };
    let (seconds, population) = if args[1] == "moors" { run_moors(&a) } else { run_puggles(&a) };
    println!("RESULT\t{seconds}\t{}\t{}", NANOS.load(Relaxed) as f64 / 1e9, EVALS.load(Relaxed));
    for x in population {
        println!("{}", x.iter().map(f64::to_string).collect::<Vec<_>>().join("\t"));
    }
}
