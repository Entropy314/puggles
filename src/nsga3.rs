//! NSGA-III — reference-point-based many-objective optimizer (Deb & Jain, 2014).
//!
//! Same variation machinery as [`crate::genetic_algorithms_v2::NSGAII`], but survival
//! selection replaces crowding distance with **structured reference points**: solutions
//! are associated to reference directions and the least-represented directions are
//! preferred. This keeps diversity in problems with >3 objectives, where crowding
//! distance loses discriminating power.
//!
//! Survival follows the paper: objectives are scaled by the best values seen so far and the
//! intercepts of the hyperplane through the extreme points, and ties between equally crowded
//! reference directions are broken at random. Parents differ: the paper picks them at random, this
//! uses NSGA-II's rank and crowding tournament. Over 31 seeds on 21 test problems that was
//! significantly better on four (DTLZ1, C1-DTLZ1, WFG1, WFG5) and worse on none.

use crate::core::{check_initial, initial_population, ConfigError, EvalFn, NewGenomes, Problem, Solution};
use crate::dominance::{crowding_distance, fast_non_dominated_sort, ParetoDominance};
use crate::genetic_algorithms_v2::{
    evaluate_routed, store_told, unevaluated_solutions, ExecutionInfo, ExecutionMode, GenerationTimes,
};
use crate::genetic_operators::crossover::CrossoverManager;
use crate::genetic_operators::mutation::MutationManager;
use crate::genetic_operators::selectors::{crowding_compare, CrowdingTournamentSelector};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Structured reference points on the unit simplex (Das & Dennis): every point has
/// non-negative coordinates summing to 1, on a grid of `divisions` steps. For `m`
/// objectives the count is C(m + divisions - 1, divisions).
pub fn das_dennis(m: usize, divisions: usize) -> Vec<Vec<f64>> {
    fn rec(m: usize, idx: usize, left: usize, point: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if idx == m - 1 {
            point[idx] = left;
            out.push(point.clone());
            return;
        }
        for i in 0..=left {
            point[idx] = i;
            rec(m, idx + 1, left - i, point, out);
        }
    }
    let mut out = Vec::new();
    let mut point = vec![0usize; m];
    rec(m, 0, divisions, &mut point, &mut out);
    out.into_iter()
        .map(|p| p.iter().map(|&v| v as f64 / divisions as f64).collect())
        .collect()
}

pub struct NSGAIII {
    pub problem: Arc<Problem>,
    pub population_size: usize,
    pub population: Vec<Solution>,
    pub archive: Vec<Solution>,
    nfe: AtomicUsize,
    execution_mode: ExecutionMode,
    selector: CrowdingTournamentSelector,
    dominance: ParetoDominance,
    pub mutation_manager: MutationManager,
    pub crossover_manager: CrossoverManager,
    rng: SmallRng,
    reference_points: Vec<Vec<f64>>,
    /// The uniform Das–Dennis grid, kept so a focus can be cleared.
    base_reference_points: Vec<Vec<f64>>,
    ranks: Vec<usize>,
    crowding: Vec<f64>,
    /// Each population member's front, as survival found it — exact for the population, since
    /// it is whole fronts 0..k-1 plus part of front k — so the next generation's parent
    /// selection and the archive need no second sort. `None` once the population may have been
    /// changed from outside (an observer's `&mut Self`, a new `run`).
    survivor_ranks: Option<Vec<usize>>,
    normalizer: Normalizer,
    generation_times: GenerationTimes,
    /// Solutions the starting population begins with.
    initial: Vec<Vec<f64>>,
    /// Offspring returned by [`ask`](Self::ask) and not yet told.
    offspring: Vec<Solution>,
    /// Optional GPU evaluator. When set and execution_mode == GPU, population evaluation is
    /// offloaded to the GPU, matching NSGA-II. Without one, GPU downgrades to multi-threaded
    /// with a warning instead of silently running on the CPU.
    #[cfg(feature = "gpu")]
    pub gpu_evaluator: Option<crate::gpu_evaluator::GpuEvaluator>,
    /// Any other device evaluator (CUDA, CubeCL, ...), attached via `with_batch_evaluator()`.
    /// Takes precedence over `gpu_evaluator`.
    pub batch_evaluator: Option<Box<dyn crate::core::BatchEvaluator>>,
    /// The mode `ExecutionMode::Auto` resolved to, and why (set on the first evaluation).
    auto_mode: std::sync::OnceLock<(ExecutionMode, String)>,
}

impl NSGAIII {
    /// `divisions` controls reference-point density (e.g. 12 for 3 objectives → 91 points).
    /// The population size is taken as the reference-point count rounded up to a multiple
    /// of 4 if you pass 0, otherwise your value is used as-is.
    pub fn new(problem: Arc<Problem>, population_size: usize, divisions: usize, execution_mode: ExecutionMode) -> Self {
        let n = problem.solution_length;
        let m = problem.number_of_objectives;
        let mutation_manager = MutationManager::new(n);
        let reference_points = das_dennis(m, divisions);
        let population_size = if population_size == 0 {
            reference_points.len().div_ceil(4) * 4
        } else {
            population_size
        };
        assert!(
            population_size > 0,
            "population_size must be > 0 (a zero population produces no offspring, so a run \
             can never spend its evaluation budget)"
        );
        Self {
            problem,
            population_size,
            population: Vec::with_capacity(population_size),
            archive: Vec::new(),
            nfe: AtomicUsize::new(0),
            execution_mode,
            selector: CrowdingTournamentSelector::new(2, None),
            dominance: ParetoDominance,
            mutation_manager,
            crossover_manager: CrossoverManager::new(),
            rng: SmallRng::from_entropy(),
            base_reference_points: reference_points.clone(),
            reference_points,
            ranks: Vec::new(),
            crowding: Vec::new(),
            survivor_ranks: None,
            normalizer: Normalizer::default(),
            generation_times: GenerationTimes::default(),
            initial: Vec::new(),
            offspring: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu_evaluator: None,
            batch_evaluator: None,
            auto_mode: std::sync::OnceLock::new(),
        }
    }

    /// Attach a GPU evaluator for use when `execution_mode == GPU`.
    /// Builder method — call before `run()`.
    #[cfg(feature = "gpu")]
    pub fn with_gpu_evaluator(mut self, evaluator: crate::gpu_evaluator::GpuEvaluator) -> Self {
        self.gpu_evaluator = Some(evaluator);
        self
    }

    /// Attach any device evaluator (e.g. a CUDA or CubeCL backend from another crate) for use
    /// when `execution_mode == GPU`. Builder method; takes precedence over `with_gpu_evaluator`.
    pub fn with_batch_evaluator(mut self, evaluator: impl crate::core::BatchEvaluator + 'static) -> Self {
        self.batch_evaluator = Some(Box::new(evaluator));
        self
    }

    /// The attached device evaluator: `batch_evaluator`, else the wgpu `gpu_evaluator`.
    fn device_evaluator(&self) -> Option<&dyn crate::core::BatchEvaluator> {
        if let Some(e) = &self.batch_evaluator {
            return Some(e.as_ref());
        }
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu_evaluator {
            return Some(g);
        }
        None
    }

    /// Seed all randomness for a reproducible run. Builder-style; call before `run`.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = SmallRng::seed_from_u64(seed);
        self.selector = CrowdingTournamentSelector::new(2, Some(seed));
        self
    }

    /// Start from these solutions; the rest of the starting population is random. Builder method.
    /// Fails if there are more than the population holds, or if one isn't valid for the problem.
    pub fn with_initial_solutions(mut self, solutions: Vec<Vec<f64>>) -> Result<Self, ConfigError> {
        check_initial(&self.problem, self.population_size, &solutions)?;
        self.initial = solutions;
        Ok(self)
    }

    /// Move the archive out (leaving it empty), e.g. when the optimizer is about to be dropped.
    pub fn take_archive(&mut self) -> Vec<Solution> {
        std::mem::take(&mut self.archive)
    }

    pub fn get_archive(&self) -> &[Solution] {
        &self.archive
    }
    pub fn get_nfe(&self) -> usize {
        self.nfe.load(Ordering::Relaxed)
    }
    pub fn reference_points(&self) -> &[Vec<f64>] {
        &self.reference_points
    }

    /// Concentrate the search near `aspiration` (one target value per objective, in objective
    /// space; `NaN` = no preference, use the best value found). The reference grid is shrunk
    /// around the aspiration's direction from the current ideal point (as in R-NSGA-III);
    /// `spread` in (0, 1] sets how tightly (1 = the full front). Takes effect from the next
    /// generation; safe to call mid-run from `run_with`.
    pub fn focus_on(&mut self, aspiration: &[f64], spread: f64) {
        let m = self.problem.number_of_objectives;
        if self.population.is_empty() || aspiration.len() != m {
            return;
        }
        let dirs = self.problem.direction.clone().unwrap_or_else(|| vec![-1; m]);
        let idx: Vec<usize> = (0..self.population.len()).collect();
        let val = |i: usize, o: usize| {
            let v = self.population[i].objective_fitness_values[o];
            if dirs[o] == 1 { -v } else { v }
        };
        let (mut ideal, mut nadir) = (vec![f64::INFINITY; m], vec![f64::NEG_INFINITY; m]);
        for &i in &idx {
            for o in 0..m {
                ideal[o] = ideal[o].min(val(i, o));
                nadir[o] = nadir[o].max(val(i, o));
            }
        }
        // The aspiration in the same normalized minimization space the niching uses.
        let mut d: Vec<f64> = (0..m)
            .map(|o| {
                let z = aspiration[o];
                if !z.is_finite() {
                    return 0.0;
                }
                let z = if dirs[o] == 1 { -z } else { z };
                let range = nadir[o] - ideal[o];
                if range > f64::EPSILON { ((z - ideal[o]) / range).max(0.0) } else { 0.0 }
            })
            .collect();
        let sum: f64 = d.iter().sum();
        if sum > f64::EPSILON {
            d.iter_mut().for_each(|v| *v /= sum);
        } else {
            d = vec![1.0 / m as f64; m];
        }
        let spread = spread.clamp(0.01, 1.0);
        let centroid = 1.0 / m as f64;
        self.reference_points = self
            .base_reference_points
            .iter()
            .map(|p| {
                let mut q: Vec<f64> = p.iter().zip(&d).map(|(pi, di)| (di + spread * (pi - centroid)).max(0.0)).collect();
                let s: f64 = q.iter().sum();
                if s > f64::EPSILON {
                    q.iter_mut().for_each(|v| *v /= s);
                }
                q
            })
            .collect();
    }

    /// Back to the uniform reference grid (the whole front).
    pub fn clear_focus(&mut self) {
        self.reference_points = self.base_reference_points.clone();
    }

    /// Where evaluations run. NSGA-III has no GPU path: `GPU` runs on CPU threads.
    pub fn execution_info(&self) -> ExecutionInfo {
        let effective = self.effective_mode();
        if effective == ExecutionMode::GPU {
            let gpu = self.device_evaluator().expect("effective GPU implies an evaluator");
            return ExecutionInfo {
                requested: self.execution_mode,
                effective,
                cpu_threads: None,
                device: Some(gpu.device_description()),
                note: self.auto_note(),
            };
        }
        let note = if matches!(self.problem.eval_fn, EvalFn::Batch(_)) {
            Some("batch objective: called once per generation on the calling thread".to_string())
        } else if self.execution_mode == ExecutionMode::GPU {
            Some(if cfg!(feature = "gpu") {
                "GPU requested but no GpuEvaluator attached; evaluating on CPU threads".to_string()
            } else {
                "GPU requested but puggles was built without the `gpu` feature; evaluating on CPU threads".to_string()
            })
        } else {
            None
        };
        ExecutionInfo::cpu(self.execution_mode, effective, self.auto_note().or(note))
    }

    /// The path evaluation will actually take: a batch objective runs once per generation on
    /// the calling thread, and `GPU` needs an attached evaluator (see `NSGAII::effective_mode`).
    pub fn effective_mode(&self) -> ExecutionMode {
        if matches!(self.problem.eval_fn, EvalFn::Batch(_)) {
            return ExecutionMode::Sequential;
        }
        let requested = match self.execution_mode {
            ExecutionMode::Auto => self.auto_mode.get().map_or(ExecutionMode::Sequential, |(m, _)| *m),
            m => m,
        };
        if requested == ExecutionMode::GPU {
            let gpu_ready = self.device_evaluator().is_some();
            return if gpu_ready { ExecutionMode::GPU } else { ExecutionMode::MultiThreaded };
        }
        requested
    }

    /// What `Auto` chose and why, or that it hasn't run yet; `None` for an explicit mode.
    fn auto_note(&self) -> Option<String> {
        (self.execution_mode == ExecutionMode::Auto).then(|| {
            self.auto_mode
                .get()
                .map_or("auto: resolves on the first evaluation".to_string(), |(_, note)| note.clone())
        })
    }

    /// Solutions evaluated on the GPU so far, when a GPU evaluator is attached.
    pub fn gpu_evaluations(&self) -> Option<usize> {
        self.device_evaluator().map(|gpu| gpu.evaluated_count())
    }

    fn initialize(&mut self) {
        self.population = initial_population(&self.problem, self.population_size, &self.initial, &mut self.rng);
    }

    /// Evaluate via the shared routine, so NSGA-III gets the same batch-objective and GPU
    /// support as NSGA-II rather than silently running everything on the CPU.
    fn evaluate(&self, population: &mut Vec<Solution>) -> usize {
        let n = evaluate_routed(population, &self.problem, self.execution_mode, self.device_evaluator(), &self.auto_mode);
        self.nfe.fetch_add(n, Ordering::Relaxed);
        n
    }

    /// Run until the NFE budget is spent. Auto-initializes.
    pub fn run(&mut self, max_nfe: usize) {
        self.run_inner(max_nfe, false, |_| true);
    }

    /// `run`, calling `on_generation` after every generation with the archive refreshed to the
    /// current non-dominated front. Return `false` from it to stop early. Used for live
    /// progress / dashboards.
    ///
    /// The closure gets `&mut Self`, so it can steer between generations (e.g. [`focus_on`](Self::focus_on)).
    pub fn run_with(&mut self, max_nfe: usize, on_generation: impl FnMut(&mut Self) -> bool) {
        self.run_inner(max_nfe, true, on_generation);
    }

    /// `run` skips the per-generation archive refresh (a full non-dominated sort) that only
    /// an observer needs, so plain runs cost exactly what they did before `run_with` existed.
    fn run_inner(&mut self, max_nfe: usize, refresh_archive: bool, mut on_generation: impl FnMut(&mut Self) -> bool) {
        self.survivor_ranks = None;
        self.offspring.clear(); // asked for but never told
        if self.population.is_empty() {
            self.initialize();
        }
        let mut pop = std::mem::take(&mut self.population);
        self.evaluate(&mut pop);
        self.population = pop;

        self.archive = self.nondominated(&self.population);
        while self.nfe.load(Ordering::Relaxed) < max_nfe {
            let remaining = max_nfe - self.nfe.load(Ordering::Relaxed);
            self.iterate_n(remaining.min(self.population_size));
            if refresh_archive {
                let started = Instant::now();
                self.archive = self.population_front0();
                self.generation_times.archive = started.elapsed().as_secs_f64();
            }
            if !on_generation(self) {
                break;
            }
            if refresh_archive {
                // An observer gets `&mut Self` and may have changed the population.
                self.survivor_ranks = None;
            }
        }
        self.archive = self.population_front0();
    }

    /// Run one generation, creating at most `max_offspring` new solutions, so `run` can honour
    /// its NFE budget exactly instead of overshooting by up to a full population.
    fn iterate_n(&mut self, max_offspring: usize) {
        let mut offspring = self.vary(max_offspring);
        let started = Instant::now();
        self.evaluate(&mut offspring);
        self.generation_times.evaluation = started.elapsed().as_secs_f64();
        self.survive(offspring);
    }

    /// The next solutions to evaluate yourself: the starting population, then each generation's
    /// offspring. See [`NSGAII::ask`](crate::genetic_algorithms_v2::NSGAII::ask).
    pub fn ask(&mut self, max_solutions: usize) -> Vec<Vec<f64>> {
        if self.population.is_empty() {
            self.initialize();
        }
        let waiting = unevaluated_solutions(&self.population);
        if !waiting.is_empty() {
            return waiting;
        }
        if self.offspring.is_empty() {
            self.offspring = self.vary(max_solutions.min(self.population_size));
        }
        unevaluated_solutions(&self.offspring)
    }

    /// Report the outputs of the solutions [`ask`](Self::ask) returned and complete the
    /// generation. See [`NSGAII::tell`](crate::genetic_algorithms_v2::NSGAII::tell).
    pub fn tell(&mut self, outputs: Vec<Vec<f64>>) -> Result<(), ConfigError> {
        let told = if self.offspring.is_empty() {
            self.survivor_ranks = None;
            store_told(&mut self.population, outputs)?
        } else {
            let told = store_told(&mut self.offspring, outputs)?;
            let offspring = std::mem::take(&mut self.offspring);
            self.survive(offspring);
            told
        };
        self.nfe.fetch_add(told, Ordering::Relaxed);
        self.archive = self.population_front0();
        Ok(())
    }

    /// Select parents and create `max_offspring` unevaluated children.
    fn vary(&mut self, max_offspring: usize) -> Vec<Solution> {
        let started = Instant::now();
        // Parent selection by rank + crowding tournament (see the module notes).
        self.assign_fitness();
        let (ranks, crowding) = (&self.ranks, &self.crowding);
        let parent_indices = self.selector.select_indices(self.population_size, self.population.len(), |a, b| {
            crowding_compare(ranks[a], crowding[a], ranks[b], crowding[b])
        });
        // Index parents directly instead of cloning them all into a scratch Vec.
        let np = parent_indices.len();
        let mut offspring: Vec<Solution> = Vec::with_capacity(max_offspring);
        let mut fresh = NewGenomes::new(&self.population, max_offspring);
        let mut i = 0;
        while offspring.len() < max_offspring {
            let p1 = &self.population[parent_indices[i % np]];
            let p2 = &self.population[parent_indices[(i + 1) % np]];
            i += 2;
            let (c1, c2) = self.crossover_manager.perform_crossover_pair(p1, p2, &mut self.rng);
            for child in [c1, c2] {
                if offspring.len() < max_offspring {
                    let mutated = self.mutation_manager.mutate_owned(child, &mut self.rng);
                    if fresh.accept(&mutated) {
                        offspring.push(mutated);
                    }
                }
            }
        }
        self.generation_times.variation = started.elapsed().as_secs_f64();
        offspring
    }

    /// Keep the best `population_size` of the population and its evaluated `offspring`.
    fn survive(&mut self, offspring: Vec<Solution>) {
        let started = Instant::now();
        let mut combined = std::mem::take(&mut self.population);
        combined.extend(offspring);
        let (survivors, ranks) = self.environmental_selection(combined);
        self.population = survivors;
        self.survivor_ranks = Some(ranks);
        self.generation_times.selection = started.elapsed().as_secs_f64();
    }

    /// Time spent in each phase of the most recent generation. `archive` is only measured
    /// under `run_with` (plain `run` skips the per-generation archive refresh).
    pub fn last_generation_times(&self) -> GenerationTimes {
        self.generation_times
    }

    fn assign_fitness(&mut self) {
        let n = self.population.len();
        self.ranks.resize(n, 0);
        self.crowding.resize(n, 0.0);
        let fronts = match self.survivor_ranks.take() {
            Some(ranks) if ranks.len() == n => fronts_from_ranks(&ranks),
            _ => fast_non_dominated_sort(&self.population, &self.dominance),
        };
        for (rank, front) in fronts.iter().enumerate() {
            let cd = crowding_by_index(&self.population, front);
            for (local, &global) in front.iter().enumerate() {
                self.ranks[global] = rank;
                self.crowding[global] = cd[local];
            }
        }
    }

    /// The population's first front, from the survival ranks when they're current.
    fn population_front0(&self) -> Vec<Solution> {
        match &self.survivor_ranks {
            Some(ranks) if ranks.len() == self.population.len() => {
                let front0: Vec<usize> = (0..ranks.len()).filter(|&i| ranks[i] == 0).collect();
                let pop = &self.population;
                crate::core::first_of_each_genome(pop, &front0).into_iter().map(|i| pop[i].clone()).collect()
            }
            _ => self.nondominated(&self.population),
        }
    }

    /// The first front, without repeated genomes (identical copies never dominate each other).
    fn nondominated(&self, pop: &[Solution]) -> Vec<Solution> {
        let fronts = fast_non_dominated_sort(pop, &self.dominance);
        match fronts.into_iter().next() {
            Some(mut f) => {
                f.sort_unstable(); // population order, as `population_front0` gives it
                crate::core::first_of_each_genome(pop, &f).into_iter().map(|i| pop[i].clone()).collect()
            }
            None => Vec::new(),
        }
    }

    /// NSGA-III survival: fill by front, then niche the splitting front against reference points.
    /// Returns the survivors and each one's front.
    fn environmental_selection(&mut self, combined: Vec<Solution>) -> (Vec<Solution>, Vec<usize>) {
        let target = self.population_size;
        let fronts = fast_non_dominated_sort(&combined, &self.dominance);

        let mut selected: Vec<usize> = Vec::new();
        let mut ranks: Vec<usize> = Vec::with_capacity(target);
        let mut splitting: Vec<usize> = Vec::new();
        for (rank, front) in fronts.iter().enumerate() {
            if selected.len() + front.len() <= target {
                selected.extend(front.iter().copied());
                ranks.resize(selected.len(), rank);
            } else {
                splitting = front.clone();
                break;
            }
        }
        if selected.len() == target || splitting.is_empty() {
            return (take_in_order(combined, &selected), ranks);
        }
        let splitting_rank = ranks.last().map_or(0, |r| r + 1);

        // Normalize objectives (minimization space) over selected ∪ splitting.
        let m = self.problem.number_of_objectives;
        let dirs = self.problem.direction.clone().unwrap_or_else(|| vec![-1; m]);
        let mut pool: Vec<usize> = selected.clone();
        pool.extend(splitting.iter().copied());
        let points: Vec<Vec<f64>> = pool
            .iter()
            .map(|&i| {
                let f = &combined[i].objective_fitness_values;
                (0..m).map(|o| if dirs[o] == 1 { -f[o] } else { f[o] }).collect()
            })
            .collect();
        let norm = self.normalizer.normalize(points, fronts[0].len(), combined[fronts[0][0]].feasible);

        // Associate each pool member with its nearest reference point (perpendicular distance).
        let directions = Directions::new(&self.reference_points);
        let (assoc, dist): (Vec<usize>, Vec<f64>) = norm.iter().map(|p| directions.nearest(p)).unzip();

        // Niche counts from the already-selected members (pool[0..selected.len()]).
        let mut niche = vec![0usize; self.reference_points.len()];
        for k in 0..selected.len() {
            niche[assoc[k]] += 1;
        }

        // Fill the least crowded reference directions first, taking equally crowded ones in random
        // order: a direction's first member is its closest candidate, later ones are random.
        let mut candidates: Vec<Vec<usize>> = vec![Vec::new(); self.reference_points.len()];
        for k in selected.len()..pool.len() {
            candidates[assoc[k]].push(k);
        }
        let mut open: Vec<usize> = (0..candidates.len()).filter(|&j| !candidates[j].is_empty()).collect();
        let need = target - selected.len();
        let mut chosen: Vec<usize> = Vec::with_capacity(need);
        while chosen.len() < need {
            let least = open.iter().map(|&j| niche[j]).min().expect("candidates left");
            let mut round: Vec<usize> = open.iter().copied().filter(|&j| niche[j] == least).collect();
            round.shuffle(&mut self.rng);
            for &j in round.iter().take(need - chosen.len()) {
                let from = &mut candidates[j];
                let pick = if least == 0 {
                    (0..from.len()).min_by(|&a, &b| dist[from[a]].total_cmp(&dist[from[b]])).expect("not empty")
                } else {
                    self.rng.gen_range(0..from.len())
                };
                chosen.push(pool[from.swap_remove(pick)]);
                niche[j] += 1;
            }
            open.retain(|&j| !candidates[j].is_empty());
        }

        ranks.resize(selected.len() + chosen.len(), splitting_rank);
        selected.extend(chosen);
        (take_in_order(combined, &selected), ranks)
    }
}

/// Crowding distance with ties broken by population index, so it doesn't depend on the order of
/// `front` — a front from survival ranks and one from a fresh sort give the same values, which
/// keeps `run_with` (which must re-sort after its observer) identical to `run`.
fn crowding_by_index(pop: &[Solution], front: &[usize]) -> Vec<f64> {
    let mut sorted = front.to_vec();
    sorted.sort_unstable();
    let by_index = crowding_distance(pop, &sorted);
    front.iter().map(|i| by_index[sorted.binary_search(i).expect("member of front")]).collect()
}

/// Fronts (lists of indices, in order) from each member's front number.
fn fronts_from_ranks(ranks: &[usize]) -> Vec<Vec<usize>> {
    let mut fronts: Vec<Vec<usize>> = vec![Vec::new(); ranks.iter().max().map_or(0, |r| r + 1)];
    for (i, &r) in ranks.iter().enumerate() {
        fronts[r].push(i);
    }
    fronts
}

/// Move `pop[i]` for each (distinct) `i` in `idx` out of `pop`, in that order — no clones.
fn take_in_order(pop: Vec<Solution>, idx: &[usize]) -> Vec<Solution> {
    let mut slots: Vec<Option<Solution>> = pop.into_iter().map(Some).collect();
    idx.iter().map(|&i| slots[i].take().expect("distinct survivor indices")).collect()
}

/// NSGA-III's scaling (Deb & Jain 2014, section IV-C), carried from generation to generation.
/// Everything is in minimization space.
#[derive(Default)]
struct Normalizer {
    /// The best value of each objective seen so far.
    ideal: Vec<f64>,
    /// For each objective, the point closest to its axis seen so far.
    extremes: Vec<Vec<f64>>,
    /// The worst value of each objective seen so far, which no intercept may exceed.
    worst: Vec<f64>,
}

impl Normalizer {
    /// Scale `points`, whose first `front` members are the first front, so that the ideal point is
    /// 0 and the intercepts are 1. Only feasible fronts update what is remembered.
    fn normalize(&mut self, mut points: Vec<Vec<f64>>, front: usize, feasible: bool) -> Vec<Vec<f64>> {
        let m = points[0].len();
        let best = |points: &[Vec<f64>], o: usize| points.iter().map(|p| p[o]).fold(f64::INFINITY, f64::min);
        let worst = |points: &[Vec<f64>], o: usize| points.iter().map(|p| p[o]).fold(f64::NEG_INFINITY, f64::max);
        let (ideal, intercepts) = if feasible {
            self.ideal.resize(m, f64::INFINITY);
            for (o, ideal) in self.ideal.iter_mut().enumerate() {
                *ideal = ideal.min(best(&points[..front], o));
            }
            self.worst.resize(m, f64::NEG_INFINITY);
            for (o, w) in self.worst.iter_mut().enumerate() {
                *w = w.max(worst(&points, o));
            }
            let ideal = &self.ideal;
            // How far a point is from axis `o`: its largest coordinate, the others weighted up.
            let off_axis = |p: &[f64], o: usize| {
                (0..m).map(|k| (p[k] - ideal[k]) * if k == o { 1.0 } else { 1e6 }).fold(f64::NEG_INFINITY, f64::max)
            };
            let extremes: Vec<Vec<f64>> = (0..m)
                .map(|o| {
                    let candidates = self.extremes.iter().chain(&points[..front]);
                    candidates.min_by(|a, b| off_axis(a, o).total_cmp(&off_axis(b, o))).expect("front is not empty").clone()
                })
                .collect();
            let rows = extremes.iter().map(|p| (0..m).map(|k| p[k] - ideal[k]).collect()).collect();
            self.extremes = extremes;
            (self.ideal.clone(), intercepts(rows))
        } else {
            ((0..m).map(|o| best(&points, o)).collect(), None)
        };
        // No usable hyperplane (yet): fall back to the first front's range, then to everyone's.
        let scale: Vec<f64> = (0..m)
            .map(|o| {
                let range = |n: usize| worst(&points[..n], o) - ideal[o];
                let all = range(points.len());
                let s = intercepts.as_ref().map_or(range(front), |i| i[o].min(self.worst[o] - ideal[o]));
                if s > 1e-6 && s.is_finite() { s } else if all > 1e-12 { all } else { 1.0 }
            })
            .collect();
        for p in &mut points {
            for o in 0..m {
                p[o] = (p[o] - ideal[o]) / scale[o];
            }
        }
        points
    }
}

/// Where the hyperplane through the rows of `a` crosses each axis: 1/x for `a x = 1`, by Gaussian
/// elimination. `None` if the rows are dependent or an intercept isn't positive.
fn intercepts(mut a: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let m = a.len();
    let size = a.iter().flatten().fold(0.0f64, |s, v| s.max(v.abs()));
    a.iter_mut().for_each(|row| row.push(1.0));
    for c in 0..m {
        let pivot = (c..m).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        a.swap(c, pivot);
        if a[c][c].abs().partial_cmp(&(1e-12 * size)) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        for i in 0..m {
            if i != c {
                let factor = a[i][c] / a[c][c];
                for k in c..=m {
                    a[i][k] -= factor * a[c][k];
                }
            }
        }
    }
    (0..m).map(|i| Some(a[i][i] / a[i][m]).filter(|v| *v > 0.0 && v.is_finite())).collect()
}

/// The reference points as lines through the origin, sorted for finding the line nearest to a point.
struct Directions<'a> {
    points: &'a [Vec<f64>],
    /// |first coordinate| at length 1, ascending; index in `points`; squared length.
    sorted: Vec<(f64, usize, f64)>,
}

impl<'a> Directions<'a> {
    fn new(points: &'a [Vec<f64>]) -> Self {
        let mut sorted: Vec<(f64, usize, f64)> = points
            .iter()
            .enumerate()
            .map(|(j, r)| (j, r.iter().map(|x| x * x).sum::<f64>()))
            .filter(|&(_, squared)| squared >= f64::EPSILON)
            .map(|(j, squared)| (points[j][0].abs() / squared.sqrt(), j, squared))
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        Directions { points, sorted }
    }

    /// The nearest line (the first one if several are equally near) and its distance.
    ///
    /// Scaled to length 1, the point and a line's nearer end are at least as far apart as their
    /// |first coordinates|. So the search starts at the point's own and goes outwards until that
    /// gap alone exceeds the best distance found.
    fn nearest(&self, point: &[f64]) -> (usize, f64) {
        let length = point.iter().map(|x| x * x).sum::<f64>().sqrt();
        // Zero, infinite or NaN: nothing to go by, so every line is checked.
        let at = if length.is_normal() { point[0].abs() / length } else { f64::NAN };
        let mut above = self.sorted.partition_point(|line| line.0 < at);
        let mut below = above;
        let mut best = (0, f64::INFINITY);
        let mut reach = f64::INFINITY; // squared
        loop {
            let down = below.checked_sub(1).map(|i| at - self.sorted[i].0);
            let up = self.sorted.get(above).map(|line| line.0 - at);
            let (gap, i) = match (down, up) {
                (None, None) => break,
                (Some(d), u) if u.is_none_or(|u| d < u) => {
                    below -= 1;
                    (d, below)
                }
                (_, u) => {
                    above += 1;
                    (u.unwrap_or(f64::NAN), above - 1)
                }
            };
            if gap * gap > reach {
                break;
            }
            let (_, j, squared) = self.sorted[i];
            let line = &self.points[j];
            let t = point.iter().zip(line).map(|(p, x)| p * x).sum::<f64>() / squared;
            let distance = point.iter().zip(line).map(|(p, x)| (p - t * x).powi(2)).sum::<f64>().sqrt();
            if distance < best.1 || (distance == best.1 && j < best.0) {
                best = (j, distance);
                // Between the two unit vectors, from the sine of their angle; a little more, so
                // that rounding can't hide a tie.
                let sine2 = (distance / length).powi(2).min(1.0);
                reach = 2.0 * sine2 / (1.0 + (1.0 - sine2).sqrt()) * (1.0 + 1e-9) + 1e-15;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{EvalFn, Problem};
    use crate::gatypes::{Real, SolutionDataTypes};

    fn dtlz_like() -> Problem {
        // 3-objective, 6-variable toy problem, minimize all.
        Problem {
            solution_length: 6,
            number_of_objectives: 3,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1, -1, -1]),
            solution_data_types: (0..6).map(|_| SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0)))).collect(),
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(|x| {
                let g: f64 = x[2..].iter().map(|v| (v - 0.5).powi(2)).sum();
                vec![(1.0 + g) * x[0], (1.0 + g) * (1.0 - x[0]) * x[1], (1.0 + g) * (1.0 - x[0]) * (1.0 - x[1])]
            }),
        }
    }

    #[test]
    fn test_das_dennis_count() {
        // 3 objectives, 4 divisions → C(3+4-1, 4) = C(6,4) = 15 points, all summing to 1.
        let pts = das_dennis(3, 4);
        assert_eq!(pts.len(), 15);
        for p in &pts {
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }

    /// The search near a point finds exactly what checking every line finds, including which of
    /// several equally near lines comes first.
    #[test]
    fn nearest_direction_matches_checking_all() {
        let mut rng = SmallRng::seed_from_u64(5);
        for (m, divisions) in [(1, 3), (2, 30), (3, 12), (3, 40), (4, 7), (6, 4)] {
            let mut lines = das_dennis(m, divisions);
            lines.extend((0..20).map(|_| (0..m).map(|_| rng.gen::<f64>()).collect()));
            lines.push(vec![0.0; m]); // no direction: never the nearest
            lines.push(lines[1].clone());
            let directions = Directions::new(&lines);
            for case in 0..600 {
                let point: Vec<f64> = (0..m)
                    .map(|k| match case % 6 {
                        0 => rng.gen_range(0..4) as f64, // often on a line, or as near to several
                        1 => rng.gen_range(-1.0..1.0),
                        2 => lines[case % lines.len()][k] * 3.0,
                        3 => rng.gen::<f64>() * 1e-9,
                        4 => if k == case / 6 % m { [f64::INFINITY, 1e200, 1.0][case / 12 % 3] } else { 0.0 },
                        _ => rng.gen(),
                    })
                    .collect();
                let mut expected = (0, f64::INFINITY);
                for (j, line) in lines.iter().enumerate() {
                    let squared: f64 = line.iter().map(|x| x * x).sum();
                    let t = point.iter().zip(line).map(|(p, x)| p * x).sum::<f64>() / squared;
                    let distance = point.iter().zip(line).map(|(p, x)| (p - t * x).powi(2)).sum::<f64>().sqrt();
                    if distance < expected.1 {
                        expected = (j, distance);
                    }
                }
                assert_eq!(directions.nearest(&point), expected, "{m} objectives, {point:?}");
            }
        }
    }

    #[test]
    fn test_nsga3_runs_and_keeps_size() {
        let problem = Arc::new(dtlz_like());
        let mut ga = NSGAIII::new(Arc::clone(&problem), 24, 4, ExecutionMode::Sequential).with_seed(1);
        ga.run(2_000);
        assert!(ga.get_nfe() >= 2_000);
        assert_eq!(ga.population.len(), 24);
        assert!(!ga.get_archive().is_empty());
        for s in ga.get_archive() {
            assert!(s.evaluated);
        }
    }

    #[test]
    fn test_nsga3_reproducible() {
        let problem = Arc::new(dtlz_like());
        let run = || {
            let mut ga = NSGAIII::new(Arc::clone(&problem), 24, 4, ExecutionMode::Sequential).with_seed(42);
            ga.run(1_200);
            ga.get_archive().iter().map(|s| s.objective_fitness_values.clone()).collect::<Vec<_>>()
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn test_nsga3_run_with_matches_run_and_stops_early() {
        let problem = Arc::new(dtlz_like());
        let front = |ga: &NSGAIII| {
            ga.get_archive().iter().map(|s| s.objective_fitness_values.clone()).collect::<Vec<_>>()
        };
        let mut plain = NSGAIII::new(Arc::clone(&problem), 24, 4, ExecutionMode::Sequential).with_seed(3);
        plain.run(1_200);
        let mut observed = NSGAIII::new(Arc::clone(&problem), 24, 4, ExecutionMode::Sequential).with_seed(3);
        observed.run_with(1_200, |ga| {
            assert!(!ga.get_archive().is_empty(), "archive must be current during the run");
            true
        });
        assert_eq!(front(&plain), front(&observed), "observing a run must not change it");

        let mut stopped = NSGAIII::new(Arc::clone(&problem), 24, 4, ExecutionMode::Sequential);
        stopped.run_with(1_000_000, |ga| ga.get_nfe() < 200);
        assert!(stopped.get_nfe() < 1_000, "returning false must stop the run");
    }

    #[test]
    fn test_nsga3_execution_info_reports_the_gpu_fallback() {
        let problem = Arc::new(dtlz_like());
        let info = NSGAIII::new(problem, 24, 4, ExecutionMode::GPU).execution_info();
        assert_eq!(info.effective, ExecutionMode::MultiThreaded, "no evaluator attached");
        assert!(info.note.unwrap().contains("GPU requested"));
    }

    #[test]
    fn test_focus_concentrates_the_front_near_the_aspiration() {
        let problem = Arc::new(dtlz_like());
        let spread_of = |focus: bool| {
            let mut ga = NSGAIII::new(Arc::clone(&problem), 48, 6, ExecutionMode::Sequential).with_seed(5);
            ga.run_with(6_000, |ga| {
                if focus && ga.get_nfe() == 48 * 2 {
                    ga.focus_on(&[0.1, 0.1, 0.8], 0.15);
                }
                true
            });
            // Mean distance of the front from the aspiration (in objective space).
            let f = ga.get_archive();
            f.iter().map(|s| {
                let v = &s.objective_fitness_values;
                ((v[0] - 0.1).powi(2) + (v[1] - 0.1).powi(2) + (v[2] - 0.8).powi(2)).sqrt()
            }).sum::<f64>() / f.len() as f64
        };
        let (uniform, focused) = (spread_of(false), spread_of(true));
        assert!(focused < uniform * 0.7, "focused front should crowd the aspiration: {focused} vs {uniform}");
    }

    #[test]
    fn test_archive_has_no_repeated_genomes() {
        let problem = Arc::new(dtlz_like());
        let mut ga = NSGAIII::new(Arc::clone(&problem), 24, 4, ExecutionMode::Sequential).with_seed(2);
        ga.run(2_000);
        let keys: std::collections::HashSet<_> = ga.get_archive().iter().map(|s| crate::core::GenomeKey(&s.solution)).collect();
        assert_eq!(keys.len(), ga.get_archive().len());
    }

    #[test]
    fn test_intercepts_of_a_known_plane() {
        // x/2 + y/3 + z/5 = 1 through three points that aren't on the axes.
        let on_plane = |x: f64, y: f64| vec![x, y, 5.0 * (1.0 - x / 2.0 - y / 3.0)];
        let found = intercepts(vec![on_plane(1.5, 0.3), on_plane(0.2, 2.0), on_plane(0.1, 0.4)]).unwrap();
        for (got, want) in found.iter().zip([2.0, 3.0, 5.0]) {
            assert!((got - want).abs() < 1e-9, "{found:?}");
        }
        assert_eq!(intercepts(vec![vec![1.0, 2.0], vec![2.0, 4.0]]), None, "dependent rows");
        assert_eq!(intercepts(vec![vec![1.0, 0.0], vec![3.0, 1.0]]), None, "a negative intercept");
        assert_eq!(intercepts(vec![vec![0.0; 2]; 2]), None);
    }

    /// A flat front lands on the reference points' own plane (coordinates summing to 1) whatever
    /// its scale and offset, and a far-away dominated point doesn't change that.
    #[test]
    fn test_normalization_maps_a_flat_front_onto_the_reference_plane() {
        let (size, offset) = ([2.0, 30.0, 0.5], [-7.0, 100.0, 3.0]);
        let mut points: Vec<Vec<f64>> =
            das_dennis(3, 4).iter().map(|r| (0..3).map(|o| offset[o] + size[o] * r[o]).collect()).collect();
        let front = points.len();
        points.push((0..3).map(|o| offset[o] + 50.0 * size[o]).collect());
        let mut normalizer = Normalizer::default();
        let scaled = normalizer.normalize(points, front, true);
        for (p, r) in scaled.iter().zip(das_dennis(3, 4)) {
            assert!(p.iter().zip(&r).all(|(a, b)| (a - b).abs() < 1e-9), "{p:?} is not {r:?}");
        }
        assert!(scaled[front].iter().all(|v| (v - 50.0).abs() < 1e-9));
        // The scale is remembered: a later front covering one corner is placed on the same plane.
        let corner = vec![(0..3).map(|o| offset[o] + size[o] * [0.8, 0.1, 0.1][o]).collect()];
        let p = normalizer.normalize(corner, 1, true).remove(0);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9 && (p[0] - 0.8).abs() < 1e-9, "{p:?}");
    }

    #[test]
    fn test_intercepts_never_exceed_the_worst_value_seen() {
        // The plane through the first three points meets the axes at 2; nothing is worse than 1.
        let front = [[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0], [0.0, 0.6, 0.6], [0.6, 0.0, 0.6], [0.6, 0.6, 0.0]];
        let points: Vec<Vec<f64>> = front.iter().map(|p| p.to_vec()).collect();
        let far = intercepts(points[..3].to_vec()).unwrap();
        assert!(far.iter().all(|v| (v - 2.0).abs() < 1e-9), "{far:?}");
        assert_eq!(Normalizer::default().normalize(points.clone(), 6, true), points);
    }

    /// With more reference directions than places, every direction must get its turn.
    #[test]
    fn test_equally_crowded_directions_are_chosen_at_random() {
        let mut problem = dtlz_like();
        problem.number_of_objectives = 2;
        problem.direction = Some(vec![-1; 2]);
        problem.eval_fn = EvalFn::single(|x| vec![x[0], 1.0 - x[0]]);
        let problem = Arc::new(problem);
        let mut ga = NSGAIII::new(Arc::clone(&problem), 4, 10, ExecutionMode::Sequential).with_seed(1);
        let mut kept = [0; 11];
        for _ in 0..200 {
            let line = (0..=10).map(|i| {
                let mut s = Solution::new(Arc::clone(&problem));
                s.solution = vec![i as f64 / 10.0; problem.solution_length];
                s.evaluate();
                s
            });
            for s in ga.environmental_selection(line.collect()).0 {
                kept[(s.solution[0] * 10.0).round() as usize] += 1;
            }
        }
        // 200 * 4 / 11 = 73 expected each, standard deviation 6.8.
        assert!(kept.iter().all(|&k| (45..=101).contains(&k)), "{kept:?}");
    }
}
