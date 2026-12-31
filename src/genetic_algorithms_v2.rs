use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use crate::core::{check_initial, initial_population, ConfigError, EvalFn, NewGenomes, Problem, Solution};
use crate::genetic_operators::mutation::MutationManager;
use crate::genetic_operators::crossover::CrossoverManager;
use crate::genetic_operators::selectors::CrowdingTournamentSelector;
use crate::dominance::{crowding_distance, fast_non_dominated_sort, Dominance, ParetoDominance};
use rand::rngs::SmallRng;
use rand::SeedableRng;

/// Controls how fitness evaluations and population operations are parallelized.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[derive(Default)]
pub enum ExecutionMode {
    /// Single-threaded execution. Best for cheap objective functions or small populations.
    Sequential,
    /// Multi-threaded via rayon. Automatically scales to available CPU cores.
    /// Good default for most workloads.
    #[default]
    MultiThreaded,
    /// GPU-accelerated evaluation (requires objective function compiled to GPU kernel).
    /// Falls back to MultiThreaded if GPU is unavailable. More generally: evaluate through the
    /// attached device/batch evaluator (`with_gpu_evaluator` / `with_batch_evaluator`).
    GPU,
    /// Pick the fastest of the above on the first evaluation: a few real evaluations are timed
    /// sequentially (and the attached device evaluator once, if any) and the cheapest projected
    /// per-generation cost wins. The choice is reported by `execution_info()`.
    Auto,
}


/// Wall-clock seconds the last generation spent in each phase — where the time goes.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GenerationTimes {
    /// Parent selection, crossover and mutation (plus any re-ranking they need).
    pub variation: f64,
    /// Objective evaluation (CPU threads, GPU, or a batch objective).
    pub evaluation: f64,
    /// Survival: non-dominated sorting and crowding / niching.
    pub selection: f64,
    /// Updating the archive of non-dominated solutions.
    pub archive: f64,
}

/// Where an optimizer's evaluations actually run, and why that may differ from what was asked.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExecutionInfo {
    pub requested: ExecutionMode,
    pub effective: ExecutionMode,
    /// CPU threads evaluating solutions (`None` when evaluation runs on the GPU).
    pub cpu_threads: Option<usize>,
    /// The GPU adapter, e.g. `"NVIDIA GeForce GTX 1080 Ti (DiscreteGpu, Vulkan)"`.
    pub device: Option<String>,
    /// Why `effective` differs from `requested`, or other caveats.
    pub note: Option<String>,
}

impl ExecutionInfo {
    pub(crate) fn cpu(requested: ExecutionMode, effective: ExecutionMode, note: Option<String>) -> Self {
        let cpu_threads = Some(if effective == ExecutionMode::Sequential { 1 } else { rayon::current_num_threads() });
        ExecutionInfo { requested, effective, cpu_threads, device: None, note }
    }
}

/// Indices of solutions that still need evaluating.
fn unevaluated_indices(population: &[Solution]) -> Vec<usize> {
    population
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.evaluated)
        .map(|(i, _)| i)
        .collect()
}

/// Write batch results back onto the solutions they came from, refreshing constraint state.
/// Shared by the batch-objective and GPU paths, which otherwise differ only in who computes
/// `outputs`.
fn apply_batch_outputs(population: &mut [Solution], idx: &[usize], outputs: Vec<Vec<f64>>) {
    assert_eq!(
        outputs.len(),
        idx.len(),
        "batch objective returned {} rows for {} solutions — it must return one row per input, in order",
        outputs.len(),
        idx.len()
    );
    for (&i, row) in idx.iter().zip(outputs) {
        population[i].set_outputs(row);
    }
}

/// `ask`'s answer: the variables of the solutions waiting to be evaluated.
pub(crate) fn unevaluated_solutions(population: &[Solution]) -> Vec<Vec<f64>> {
    population.iter().filter(|s| !s.evaluated).map(|s| s.solution.clone()).collect()
}

/// `tell`'s input, checked before anything is stored: one row per solution that `ask` returned,
/// each with the problem's objectives and constraints. Returns how many were stored.
pub(crate) fn store_told(population: &mut [Solution], outputs: Vec<Vec<f64>>) -> Result<usize, ConfigError> {
    let idx = unevaluated_indices(population);
    let Some(&first) = idx.first() else {
        return Err(ConfigError::new("tell() without a pending ask()"));
    };
    let width = population[first].problem.number_of_outputs();
    if outputs.len() != idx.len() || outputs.iter().any(|row| row.len() != width) {
        return Err(ConfigError::new(format!(
            "tell() needs one row of {width} value(s) (objectives, then constraints) for each of the {} \
             solutions that ask() returned, in the same order",
            idx.len()
        )));
    }
    let told = idx.len();
    apply_batch_outputs(population, &idx, outputs);
    Ok(told)
}

/// Rayon's per-generation fork/join cost, used by `Auto` to discount the threaded projection.
// ponytail: a fixed constant measured on an M3; calibrate per machine if Auto picks threads too eagerly.
type GpuBatchFn<'a> = dyn Fn(&Vec<Vec<f64>>) -> Vec<Vec<f64>> + 'a;
const PAR_OVERHEAD_S: f64 = 50e-6;

/// The `Auto` probe: evaluate up to 8 unevaluated solutions sequentially to time the CPU
/// objective, and (if a device evaluator is attached) run it on the rest, timing its second call
/// so one-time warm-up isn't charged to it. Returns the chosen mode, the evaluations spent, and a
/// note for `execution_info()`; `None` when there's nothing to evaluate yet.
fn probe_auto(
    population: &mut [Solution],
    problem: &Problem,
    device: Option<&dyn crate::core::BatchEvaluator>,
) -> Option<(ExecutionMode, usize, String)> {
    if matches!(problem.eval_fn, EvalFn::Batch(_)) {
        return Some((ExecutionMode::Sequential, 0, "auto: batch objective, called once per generation".into()));
    }
    let idx = unevaluated_indices(population);
    if idx.is_empty() {
        return None;
    }
    let (pop, k) = (idx.len(), idx.len().min(8));
    let t0 = Instant::now();
    for &i in &idx[..k] {
        population[i].evaluate();
    }
    let per_eval = t0.elapsed().as_secs_f64() / k as f64;
    let threads = rayon::current_num_threads() as f64;
    let seq = per_eval * pop as f64;
    let par = seq / threads + PAR_OVERHEAD_S;
    let mut best = if threads > 1.0 && par < seq {
        (ExecutionMode::MultiThreaded, par)
    } else {
        (ExecutionMode::Sequential, seq)
    };
    let mut spent = k;
    let mut device_note = String::new();
    if let (Some(dev), true) = (device, pop > k) {
        let rest = &idx[k..];
        let inputs: Vec<Vec<f64>> = rest.iter().map(|&i| population[i].solution.clone()).collect();
        let out = dev.evaluate_batch(&inputs);
        let t1 = Instant::now();
        let _ = dev.evaluate_batch(&inputs); // timed second call: excludes first-dispatch warm-up
        let t_dev = t1.elapsed().as_secs_f64();
        apply_batch_outputs(population, rest, out);
        spent += rest.len();
        device_note = format!(", {:.2} ms per batch on {}", t_dev * 1e3, dev.device_description());
        if t_dev < best.1 {
            best = (ExecutionMode::GPU, t_dev);
        }
    }
    let note = format!("auto: {:.1} µs/eval on the CPU{device_note} -> {:?}", per_eval * 1e6, best.0);
    Some((best.0, spent, note))
}

/// Resolve `Auto` (once per algorithm instance) and evaluate. Shared by NSGA-II and NSGA-III.
pub(crate) fn evaluate_routed(
    population: &mut Vec<Solution>,
    problem: &Problem,
    requested: ExecutionMode,
    device: Option<&dyn crate::core::BatchEvaluator>,
    auto: &std::sync::OnceLock<(ExecutionMode, String)>,
) -> usize {
    let mut spent = 0;
    let mode = match (requested, auto.get()) {
        (ExecutionMode::Auto, Some((m, _))) => *m,
        (ExecutionMode::Auto, None) => match probe_auto(population, problem, device) {
            Some((m, n, note)) => {
                spent = n;
                let _ = auto.set((m, note));
                m
            }
            None => ExecutionMode::Sequential,
        },
        (m, _) => m,
    };
    spent + match device {
        Some(dev) => {
            let run = |inputs: &Vec<Vec<f64>>| dev.evaluate_batch(inputs);
            evaluate_population_shared(population, problem, mode, Some(&run))
        }
        None => evaluate_population_shared(population, problem, mode, None),
    }
}

/// Population evaluation shared by NSGA-II and NSGA-III.
///
/// Routes to the batch objective, the GPU, or per-solution evaluation (sequential or Rayon),
/// and returns how many new evaluations were spent. `gpu_batch` is passed as a closure so this
/// stays free of `#[cfg(feature = "gpu")]` in its signature; `None` means no evaluator is
/// attached, which downgrades `GPU` to multi-threaded with a one-time warning.
pub(crate) fn evaluate_population_shared(
    population: &mut Vec<Solution>,
    problem: &Problem,
    execution_mode: ExecutionMode,
    gpu_batch: Option<&GpuBatchFn<'_>>,
) -> usize {
    // Batch path: call the batch objective once with all unevaluated solutions.
    if let EvalFn::Batch(batch_fn) = &problem.eval_fn {
        let idx = unevaluated_indices(population);
        if idx.is_empty() {
            return 0;
        }
        let inputs: Vec<Vec<f64>> = idx.iter().map(|&i| population[i].solution.clone()).collect();
        let outputs = batch_fn(&inputs);
        apply_batch_outputs(population, &idx, outputs);
        return idx.len();
    }

    // GPU path: batch-evaluate via wgpu compute shader.
    if execution_mode == ExecutionMode::GPU {
        if let Some(gpu) = gpu_batch {
            let idx = unevaluated_indices(population);
            if idx.is_empty() {
                return 0;
            }
            let inputs: Vec<Vec<f64>> = idx.iter().map(|&i| population[i].solution.clone()).collect();
            let outputs = gpu(&inputs);
            apply_batch_outputs(population, &idx, outputs);
            return idx.len();
        }
        // Warn once per process, not once per generation.
        static GPU_FALLBACK_WARNING: std::sync::Once = std::sync::Once::new();
        GPU_FALLBACK_WARNING.call_once(|| {
            eprintln!(
                "puggles warning: ExecutionMode::GPU selected but no GpuEvaluator attached. \
                 Falling back to MultiThreaded. Build with --features gpu and attach one via \
                 with_gpu_evaluator() to enable GPU."
            );
        });
    }

    // Single-evaluation path (Sequential or Rayon-parallel).
    match execution_mode {
        // Auto is resolved by `evaluate_routed` before it reaches here.
        ExecutionMode::Sequential | ExecutionMode::Auto => population
            .iter_mut()
            .filter(|s| !s.evaluated)
            .map(|s| {
                s.evaluate();
                1
            })
            .sum(),
        ExecutionMode::MultiThreaded | ExecutionMode::GPU => population
            .par_iter_mut()
            .filter(|s| !s.evaluated)
            .map(|s| {
                s.evaluate();
                1
            })
            .sum(),
    }
}

pub struct NSGAII {
    pub problem: Arc<Problem>,
    pub population_size: usize,
    pub population: Vec<Solution>,
    pub nfe: AtomicUsize,
    pub execution_mode: ExecutionMode,
    pub selector: CrowdingTournamentSelector,
    pub dominance: ParetoDominance,
    pub mutation_manager: MutationManager,
    pub crossover_manager: CrossoverManager,
    pub archive: Vec<Solution>,
    /// Master RNG for initial-population generation and the (sequential) variation loop.
    /// Seed it with [`with_seed`](NSGAII::with_seed) for reproducible runs.
    rng: SmallRng,
    // Per-individual rank and crowding distance (updated each iteration)
    ranks: Vec<usize>,
    crowding_distances: Vec<f64>,
    generation_times: GenerationTimes,
    /// Solutions the starting population begins with.
    initial: Vec<Vec<f64>>,
    /// Offspring returned by [`ask`](Self::ask) and not yet told.
    offspring: Vec<Solution>,
    /// Optional GPU evaluator. When set and execution_mode == GPU, population evaluation
    /// is offloaded to the GPU via wgpu compute shaders.
    #[cfg(feature = "gpu")]
    pub gpu_evaluator: Option<crate::gpu_evaluator::GpuEvaluator>,
    /// Any other device evaluator (CUDA, CubeCL, ...), attached via `with_batch_evaluator()`.
    /// Takes precedence over `gpu_evaluator`.
    pub batch_evaluator: Option<Box<dyn crate::core::BatchEvaluator>>,
    /// The mode `ExecutionMode::Auto` resolved to, and why (set on the first evaluation).
    auto_mode: std::sync::OnceLock<(ExecutionMode, String)>,
}

impl NSGAII {
    pub fn new(
        problem: Arc<Problem>,
        population_size: usize,
        execution_mode: ExecutionMode,
    ) -> Self {
        assert!(
            population_size > 0,
            "population_size must be > 0 (a zero population produces no offspring, so a run \
             can never spend its evaluation budget)"
        );
        let n = problem.solution_length;
        let mutation_manager = MutationManager::new(n);
        Self {
            problem,
            population_size,
            population: Vec::with_capacity(population_size),
            nfe: AtomicUsize::new(0),
            execution_mode,
            selector: CrowdingTournamentSelector::new(2, None),
            dominance: ParetoDominance,
            mutation_manager,
            crossover_manager: CrossoverManager::new(),
            archive: Vec::new(),
            rng: SmallRng::from_entropy(),
            ranks: Vec::new(),
            crowding_distances: Vec::new(),
            generation_times: GenerationTimes::default(),
            initial: Vec::new(),
            offspring: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu_evaluator: None,
            batch_evaluator: None,
            auto_mode: std::sync::OnceLock::new(),
        }
    }

    /// Seed every source of randomness (initial population, crossover, mutation, and
    /// tournament selection) so the run is reproducible. Builder method — call before
    /// `initialize()`/`run()`.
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

    /// Attach a GPU evaluator for use when `execution_mode == GPU`.
    /// Builder method — call before `initialize()`.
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

    /// Assign ranks and crowding distances for the current population.
    fn assign_fitness(&mut self) {
        let n = self.population.len();
        self.ranks.resize(n, 0);
        self.crowding_distances.resize(n, 0.0);

        let fronts = fast_non_dominated_sort(&self.population, &self.dominance);

        for (rank, front) in fronts.iter().enumerate() {
            let cd = crowding_distance(&self.population, front);
            for (local_idx, &global_idx) in front.iter().enumerate() {
                self.ranks[global_idx] = rank;
                self.crowding_distances[global_idx] = cd[local_idx];
            }
        }
    }

    /// NSGA-II environmental selection: from a combined population of size 2N, select the best
    /// N by front rank then crowding distance. Takes `combined` by value and **moves** the
    /// survivors out (no cloning), and records their rank + crowding distance (from the combined
    /// sort) into `self.ranks`/`self.crowding_distances` so the next generation's parent
    /// selection needs no extra non-dominated sort.
    fn environmental_selection(&mut self, combined: Vec<Solution>, target_size: usize) -> Vec<Solution> {
        let fronts = fast_non_dominated_sort(&combined, &self.dominance);
        let n = combined.len();
        let mut keep = vec![false; n];
        let mut rank_of = vec![0usize; n];
        let mut crowd_of = vec![0.0f64; n];
        let mut count = 0;

        for (rank, front) in fronts.iter().enumerate() {
            if count + front.len() <= target_size {
                // Entire front fits.
                let cd = crowding_distance(&combined, front);
                for (local_idx, &global_idx) in front.iter().enumerate() {
                    keep[global_idx] = true;
                    rank_of[global_idx] = rank;
                    crowd_of[global_idx] = cd[local_idx];
                }
                count += front.len();
            } else {
                // Partial front: pick the least-crowded (highest crowding distance).
                let remaining = target_size - count;
                let cd = crowding_distance(&combined, front);
                let mut indexed_cd: Vec<(usize, f64)> = cd.into_iter().enumerate().collect();
                indexed_cd.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                for &(local_idx, cdist) in indexed_cd.iter().take(remaining) {
                    let global_idx = front[local_idx];
                    keep[global_idx] = true;
                    rank_of[global_idx] = rank;
                    crowd_of[global_idx] = cdist;
                }
                break;
            }
        }

        // Move survivors out (no clone) and record their rank/crowding aligned to the result order.
        self.ranks.clear();
        self.crowding_distances.clear();
        let mut selected: Vec<Solution> = Vec::with_capacity(target_size);
        for (i, sol) in combined.into_iter().enumerate() {
            if keep[i] {
                self.ranks.push(rank_of[i]);
                self.crowding_distances.push(crowd_of[i]);
                selected.push(sol);
            }
        }
        selected
    }

    /// Archive non-dominated feasible solutions, capped at population_size.
    /// When the non-dominated set exceeds the cap, prune by crowding distance
    /// (drop the most crowded solutions) to keep diversity.
    pub fn update_archive(&mut self) {
        let started = Instant::now();
        self.update_archive_untimed();
        self.generation_times.archive = started.elapsed().as_secs_f64();
    }

    fn update_archive_untimed(&mut self) {
        // Only population front-0 can enter the archive: any feasible non-front-0 solution is
        // dominated by a feasible rank-0 one (a feasible solution always dominates an infeasible
        // one on constraints), so nondominated(archive ∪ feasible) == nondominated(archive ∪
        // front0-feasible). Exact — same archive — but clones only the candidates, not every
        // feasible member. Falls back to all-feasible if ranks are stale (called outside the loop).
        let ranks_valid = self.ranks.len() == self.population.len();
        let ranks = &self.ranks;
        let feasible: Vec<Solution> = self
            .population
            .iter()
            .enumerate()
            .filter(|(i, s)| s.feasible && s.evaluated && (!ranks_valid || ranks[*i] == 0))
            .map(|(_, s)| s.clone())
            .collect();

        if feasible.is_empty() {
            return;
        }

        let mut combined = std::mem::take(&mut self.archive);
        combined.extend(feasible);

        let fronts = fast_non_dominated_sort(&combined, &self.dominance);
        // Identical genomes never dominate each other, so without this the archive collects copies.
        let front0 = match fronts.first() {
            Some(f) => crate::core::first_of_each_genome(&combined, f),
            None => Vec::new(),
        };
        // Which of `front0` to keep, in order: all of them, or the least crowded population_size.
        let keep: Vec<usize> = if front0.len() <= self.population_size {
            front0
        } else {
            // Trim to population_size by dropping the most crowded solutions.
            let cd = crowding_distance(&combined, &front0);
            let mut indexed: Vec<(usize, f64)> = front0.iter().copied().zip(cd).collect();
            // Sort descending by crowding distance (most spread-out first).
            indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            indexed.truncate(self.population_size);
            indexed.into_iter().map(|(i, _)| i).collect()
        };
        // Move the survivors out of `combined` (which we own) instead of cloning them.
        let mut slots: Vec<Option<Solution>> = combined.into_iter().map(Some).collect();
        self.archive = keep.into_iter().map(|i| slots[i].take().expect("unique index")).collect();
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

    /// Snapshot population, archive, and NFE for checkpointing (see [`crate::checkpoint`]).
    pub fn save_state(&self) -> crate::checkpoint::GaState {
        use crate::checkpoint::{GaState, SolutionRecord};
        GaState {
            population: self.population.iter().map(SolutionRecord::from_solution).collect(),
            archive: self.archive.iter().map(SolutionRecord::from_solution).collect(),
            nfe: self.get_nfe(),
        }
    }

    /// Restore a checkpoint, rehydrating each solution against this GA's problem.
    /// `run()` afterwards resumes from the restored NFE (already-evaluated solutions are skipped).
    pub fn load_state(&mut self, state: crate::checkpoint::GaState) {
        let problem = &self.problem;
        self.population = state.population.into_iter().map(|r| r.into_solution(Arc::clone(problem))).collect();
        self.archive = state.archive.into_iter().map(|r| r.into_solution(Arc::clone(problem))).collect();
        self.nfe = AtomicUsize::new(state.nfe);
        self.ranks.clear(); // they described the previous population
        self.offspring.clear();
    }

    /// The execution path population evaluation will *actually* take, which can
    /// differ from `execution_mode`:
    /// - A batch objective (`EvalFn::Batch`) bypasses per-solution parallelism —
    ///   the batch fn is called once on the calling thread, reported as `Sequential`.
    /// - `GPU` downgrades to `MultiThreaded` unless built with `--features gpu`
    ///   *and* a `GpuEvaluator` is attached via `with_gpu_evaluator()`.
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

    /// [`effective_mode`](Self::effective_mode) plus the details: CPU threads, the GPU adapter,
    /// and the reason for any fallback.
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

    /// Solutions evaluated on the GPU so far, when a GPU evaluator is attached.
    pub fn gpu_evaluations(&self) -> Option<usize> {
        self.device_evaluator().map(|gpu| gpu.evaluated_count())
    }

    /// Run one generation, creating at most `max_offspring` new solutions.
    /// Passing `self.population_size` is equivalent to a full iteration.
    /// Used by `run()` to honour the NFE budget without overshoot.
    pub fn iterate_n(&mut self, max_offspring: usize) {
        let mut offspring = self.vary(max_offspring);
        let started = Instant::now();
        self.evaluate_population(&mut offspring);
        self.generation_times.evaluation = started.elapsed().as_secs_f64();
        self.survive(offspring);
    }

    /// The next solutions to evaluate yourself, instead of handing the objective to `run`: first
    /// the starting population, then each generation's offspring (at most `max_solutions`, and
    /// never more than the population size). Report their values with [`tell`](Self::tell).
    ///
    /// Asking again before telling returns the same solutions. The problem's own objective is
    /// never called.
    ///
    /// ```
    /// use puggles::{core::*, gatypes::*, genetic_algorithms_v2::*};
    /// use std::sync::Arc;
    ///
    /// let types = vec![SolutionDataTypes::Real(Real::new(Some(-1.0), Some(1.0))); 3];
    /// let problem = Problem::new(3, 1, None, None, None, types, |_| unreachable!("evaluated outside"));
    /// let mut ga = NSGAII::new(Arc::new(problem), 20, ExecutionMode::Sequential).with_seed(1);
    /// while ga.get_nfe() < 2_000 {
    ///     let solutions = ga.ask(2_000 - ga.get_nfe());
    ///     let outputs = solutions.iter().map(|x| vec![x.iter().map(|v| v * v).sum()]).collect();
    ///     ga.tell(outputs).unwrap();
    /// }
    /// assert!(ga.get_archive()[0].objective_fitness_values[0] < 1e-2);
    /// ```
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

    /// Report the outputs (objectives, then constraints) of the solutions [`ask`](Self::ask)
    /// returned, in the same order, and complete the generation. On an error nothing is stored,
    /// so the call can be repeated.
    pub fn tell(&mut self, outputs: Vec<Vec<f64>>) -> Result<(), ConfigError> {
        let told = if self.offspring.is_empty() {
            let told = store_told(&mut self.population, outputs)?;
            self.assign_fitness();
            told
        } else {
            let told = store_told(&mut self.offspring, outputs)?;
            let offspring = std::mem::take(&mut self.offspring);
            self.survive(offspring);
            told
        };
        self.nfe.fetch_add(told, Ordering::Relaxed);
        self.update_archive();
        Ok(())
    }

    /// Select parents and create `max_offspring` unevaluated children.
    fn vary(&mut self, max_offspring: usize) -> Vec<Solution> {
        let started = Instant::now();
        // Ranks/crowding are refreshed by environmental_selection each generation (standard
        // NSGA-II: parent selection reuses the combined-sort ranks). Only sort here when
        // they're stale — i.e. the first iteration after initialize/load.
        if self.ranks.len() != self.population.len() {
            self.assign_fitness();
        }

        // Dominance first, then crowding, as in pymoo. The NSGA-II paper compares front ranks
        // instead; that gave worse fronts on portfolios and, over 40 test problems, no better ones.
        let (population, dominance, crowding) = (&self.population, &self.dominance, &self.crowding_distances);
        let parent_indices = self.selector.select_indices(self.population_size, population.len(), |a, b| {
            match dominance.compare_solutions(&population[a], &population[b]) {
                0 => crowding[a] > crowding[b],
                winner => winner < 0,
            }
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

            // Both children are mutated even when only one fits, so the RNG stream (and a seeded
            // run) doesn't depend on where the budget ends.
            let (c1, c2) = self.crossover_manager.perform_crossover_pair(p1, p2, &mut self.rng);
            for child in [c1, c2] {
                let mutated = self.mutation_manager.mutate_owned(child, &mut self.rng);
                if offspring.len() < max_offspring && fresh.accept(&mutated) {
                    offspring.push(mutated);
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
        self.population = self.environmental_selection(combined, self.population_size);
        self.generation_times.selection = started.elapsed().as_secs_f64();
    }

    /// Time spent in each phase of the most recent generation.
    pub fn last_generation_times(&self) -> GenerationTimes {
        self.generation_times
    }

    /// Initialize (if needed), evaluate the starting population, and archive it. Shared by
    /// `run`, `run_timed`, and `run_until_converged` — archiving here is what makes a budget
    /// smaller than the population still return results instead of an empty archive.
    fn prime(&mut self) {
        self.offspring.clear(); // asked for but never told
        if self.population.is_empty() {
            self.initialize();
        }
        let mut pop = std::mem::take(&mut self.population);
        self.evaluate_population(&mut pop);
        self.population = pop;
        self.assign_fitness();
        self.update_archive();
    }

    /// Run for at most `max_nfe` evaluations OR until `time_limit` elapses, whichever comes first.
    pub fn run_timed(&mut self, max_nfe: usize, time_limit: std::time::Duration) {
        self.prime();
        let start = std::time::Instant::now();
        while self.nfe.load(Ordering::Relaxed) < max_nfe && start.elapsed() < time_limit {
            let remaining = max_nfe - self.nfe.load(Ordering::Relaxed);
            self.iterate_n(remaining.min(self.population_size));
            self.update_archive();
        }
    }

    /// Objective vectors of the current archive (or population, if the archive is empty),
    /// mapped into minimization space so the `metrics` functions apply directly.
    fn front_in_minimization_space(&self) -> Vec<Vec<f64>> {
        let n_obj = self.problem.number_of_objectives;
        let dirs = self.problem.direction.clone().unwrap_or_else(|| vec![-1; n_obj]);
        let src = if self.archive.is_empty() { &self.population } else { &self.archive };
        src.iter()
            .map(|s| {
                (0..n_obj)
                    .map(|i| {
                        let v = s.objective_fitness_values[i];
                        if dirs[i] == 1 { -v } else { v }
                    })
                    .collect()
            })
            .collect()
    }

    /// Hypervolume of the current archive against `reference`, in minimization space.
    /// `reference` has one value per objective. See [`crate::metrics::hypervolume`] for the cost
    /// with many objectives.
    ///
    /// # Panics
    /// If `reference` has the wrong length.
    pub fn archive_hypervolume(&self, reference: impl AsRef<[f64]>) -> f64 {
        crate::metrics::hypervolume(&self.front_in_minimization_space(), reference.as_ref())
    }

    /// Run until the NFE budget is spent OR the archive's **hypervolume** plateaus.
    ///
    /// Diversity-aware alternative to [`run_until_converged`](NSGAII::run_until_converged):
    /// hypervolume responds both to the front pushing outward and to it filling in, so a run
    /// that has stopped extending but is still spreading is not called converged. Stops once
    /// hypervolume fails to improve by more than `epsilon` for `patience` consecutive
    /// generations. Returns the number of generations run.
    ///
    /// `reference` is the nadir point and must be worse (larger, in minimization space) than
    /// every point you expect on the front; points beyond it contribute nothing. The hypervolume
    /// is computed every generation, which gets slow from about 7 objectives.
    ///
    /// # Panics
    /// If `reference` doesn't have one value per objective.
    pub fn run_until_hv_converged(
        &mut self,
        max_nfe: usize,
        patience: usize,
        epsilon: f64,
        reference: impl AsRef<[f64]>,
    ) -> usize {
        let reference = reference.as_ref();
        assert_eq!(
            reference.len(),
            self.problem.number_of_objectives,
            "run_until_hv_converged: the reference point needs one value per objective"
        );
        self.prime();

        let mut best_hv = f64::NEG_INFINITY;
        let mut stale = 0usize;
        let mut gens = 0usize;

        while self.nfe.load(Ordering::Relaxed) < max_nfe {
            let remaining = max_nfe - self.nfe.load(Ordering::Relaxed);
            self.iterate_n(remaining.min(self.population_size));
            self.update_archive();
            gens += 1;

            let hv = self.archive_hypervolume(reference);
            if hv > best_hv + epsilon {
                best_hv = hv;
                stale = 0;
            } else {
                stale += 1;
                if stale >= patience {
                    break;
                }
            }
        }
        gens
    }

    /// Run until the NFE budget is spent OR the archive stops improving.
    /// Convergence signal: the best value of each objective (respecting `direction`)
    /// hasn't improved by more than `epsilon` for `patience` consecutive generations.
    /// Returns the number of generations run.
    ///
    /// This tracks front *extent*, not spread. For a diversity-aware stop, use
    /// [`run_until_hv_converged`](NSGAII::run_until_hv_converged).
    pub fn run_until_converged(&mut self, max_nfe: usize, patience: usize, epsilon: f64) -> usize {
        self.prime();

        let n_obj = self.problem.number_of_objectives;
        let dirs = self.problem.direction.clone().unwrap_or_else(|| vec![-1; n_obj]);
        let mut best = vec![f64::INFINITY; n_obj]; // in "lower is better" space
        let mut stale = 0usize;
        let mut gens = 0usize;

        while self.nfe.load(Ordering::Relaxed) < max_nfe {
            let remaining = max_nfe - self.nfe.load(Ordering::Relaxed);
            self.iterate_n(remaining.min(self.population_size));
            self.update_archive();
            gens += 1;

            let src = if self.archive.is_empty() { &self.population } else { &self.archive };
            let mut improved = false;
            for (i, d) in dirs.iter().enumerate() {
                // Map to "lower is better": negate maximized objectives.
                let cur = src
                    .iter()
                    .map(|s| if *d == 1 { -s.objective_fitness_values[i] } else { s.objective_fitness_values[i] })
                    .fold(f64::INFINITY, f64::min);
                if cur < best[i] - epsilon {
                    best[i] = cur;
                    improved = true;
                }
            }
            if improved {
                stale = 0;
            } else {
                stale += 1;
                if stale >= patience {
                    break;
                }
            }
        }
        gens
    }
}

impl NSGAII {
    /// Generate the initial population from the master RNG. Kept sequential so the
    /// initial population is deterministic under a fixed seed (generation is cheap —
    /// a few hundred random vectors — so parallelizing it wasn't buying anything).
    pub fn initialize(&mut self) {
        self.population = initial_population(&self.problem, self.population_size, &self.initial, &mut self.rng);
    }

    pub fn evaluate_population(&mut self, population: &mut Vec<Solution>) {
        let n = evaluate_routed(population, &self.problem, self.execution_mode, self.device_evaluator(), &self.auto_mode);
        self.nfe.fetch_add(n, Ordering::Relaxed);
    }

    pub fn iterate(&mut self) {
        self.iterate_n(self.population_size);
    }

    pub fn run(&mut self, max_nfe: usize) {
        self.run_with(max_nfe, |_| true);
    }

    /// `run`, calling `on_generation` after every generation (population and archive are
    /// current). Return `false` from it to stop early. Used for live progress / dashboards.
    /// The closure gets `&mut Self`, so it can also adjust the optimizer between generations.
    pub fn run_with(&mut self, max_nfe: usize, mut on_generation: impl FnMut(&mut Self) -> bool) {
        self.prime();
        while self.nfe.load(Ordering::Relaxed) < max_nfe {
            let remaining = max_nfe - self.nfe.load(Ordering::Relaxed);
            self.iterate_n(remaining.min(self.population_size));
            self.update_archive();
            if !on_generation(self) {
                break;
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{EvalFn, Problem};
    use crate::gatypes::SolutionDataTypes;
    use crate::gatypes::{BitBinary, Integer, Real};
    use crate::benchmark_objective_functions::parabloid_5_loc;
    use std::collections::HashSet;
    use std::sync::{LazyLock, Mutex};
    use std::thread::{self, ThreadId};
    use std::time::Duration;

    static EVALUATION_THREADS: LazyLock<Mutex<HashSet<ThreadId>>> =
        LazyLock::new(|| Mutex::new(HashSet::new()));

    fn record_evaluation_thread(x: &Vec<f64>) -> Vec<f64> {
        EVALUATION_THREADS
            .lock()
            .expect("evaluation thread recorder was poisoned")
            .insert(thread::current().id());
        // Keep jobs in flight long enough for both Rayon workers to receive work.
        thread::sleep(Duration::from_millis(2));
        vec![x.iter().sum()]
    }

    fn setup_thread_recording_problem() -> Problem {
        Problem {
            solution_length: 1,
            number_of_objectives: 1,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1]),
            solution_data_types: vec![SolutionDataTypes::Real(Real::new(Some(-1.0), Some(1.0)))],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(record_evaluation_thread),
        }
    }

    fn clear_evaluation_threads() {
        EVALUATION_THREADS
            .lock()
            .expect("evaluation thread recorder was poisoned")
            .clear();
    }

    fn recorded_thread_count() -> usize {
        EVALUATION_THREADS
            .lock()
            .expect("evaluation thread recorder was poisoned")
            .len()
    }

    fn setup_single_objective_problem() -> Problem {
        Problem {
            solution_length: 5,
            number_of_objectives: 1,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1]), // minimize
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(-10.0), Some(10.0))),
                SolutionDataTypes::Real(Real::new(Some(-10.0), Some(10.0))),
                SolutionDataTypes::Real(Real::new(Some(-10.0), Some(10.0))),
                SolutionDataTypes::Real(Real::new(Some(-10.0), Some(10.0))),
                SolutionDataTypes::Real(Real::new(Some(-10.0), Some(10.0))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(parabloid_5_loc),
        }
    }

    fn setup_multi_objective_problem() -> Problem {
        Problem {
            solution_length: 3,
            number_of_objectives: 2,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1, -1]),
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(-10.0), Some(10.0))),
                SolutionDataTypes::Integer(Integer::new(Some(-10), Some(10))),
                SolutionDataTypes::BitBinary(BitBinary::new()),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::single(|x| vec![
                x[0] * x[0] + x[1],
                (x[0] - 2.0).powi(2) + x[2],
            ]),
        }
    }

    fn setup_mixed_type_problem() -> Problem {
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

    #[test]
    fn test_nsgaii_initialize_sequential() {
        let problem = Arc::new(setup_single_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        ga.initialize();
        assert_eq!(ga.population.len(), 20);
    }

    #[test]
    fn test_nsgaii_initialize_multithreaded() {
        let problem = Arc::new(setup_single_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 50, ExecutionMode::MultiThreaded);
        ga.initialize();
        assert_eq!(ga.population.len(), 50);
    }

    #[test]
    fn test_execution_modes_use_expected_evaluation_threads() {
        let problem = Arc::new(setup_thread_recording_problem());

        clear_evaluation_threads();
        let mut sequential = NSGAII::new(Arc::clone(&problem), 64, ExecutionMode::Sequential);
        sequential.run(64);
        assert_eq!(
            recorded_thread_count(),
            1,
            "sequential mode must use one evaluation thread"
        );

        clear_evaluation_threads();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut parallel = NSGAII::new(problem, 64, ExecutionMode::MultiThreaded);
        pool.install(|| parallel.run(64));
        assert_eq!(
            recorded_thread_count(),
            2,
            "parallel mode must use both Rayon workers"
        );
    }

    #[test]
    fn test_nsgaii_single_objective_run() {
        let problem = Arc::new(setup_single_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 30, ExecutionMode::MultiThreaded);
        ga.initialize();
        ga.run(500);

        assert!(ga.get_nfe() >= 500);
        assert_eq!(ga.population.len(), 30);

        // All solutions should be evaluated
        for sol in &ga.population {
            assert!(sol.evaluated);
        }
    }

    #[test]
    fn test_nsgaii_multi_objective_run() {
        let problem = Arc::new(setup_multi_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 40, ExecutionMode::MultiThreaded);
        ga.initialize();
        ga.run(1000);

        assert!(ga.get_nfe() >= 1000);
        assert_eq!(ga.population.len(), 40);

        // Check archive has non-dominated solutions
        for sol in &ga.archive {
            assert!(sol.evaluated);
        }
    }

    #[test]
    fn test_nsgaii_mixed_types() {
        let problem = Arc::new(setup_mixed_type_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        ga.initialize();
        ga.run(200);

        assert!(ga.get_nfe() >= 200);
        assert_eq!(ga.population.len(), 20);
    }

    #[test]
    fn test_nsgaii_iterate_preserves_population_size() {
        let problem = Arc::new(setup_multi_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        // run() auto-initializes and evaluates; then check iterate keeps size constant
        ga.run(20); // evaluate one generation worth
        for _ in 0..5 {
            ga.iterate();
            assert_eq!(ga.population.len(), 20, "Population size must stay constant across iterations");
        }
    }

    #[test]
    fn test_execution_mode_default() {
        assert_eq!(ExecutionMode::default(), ExecutionMode::MultiThreaded);
    }

    #[test]
    fn test_effective_mode() {
        let problem = Arc::new(setup_single_objective_problem());

        // Sequential / MultiThreaded pass through unchanged.
        let ga = NSGAII::new(Arc::clone(&problem), 10, ExecutionMode::Sequential);
        assert_eq!(ga.effective_mode(), ExecutionMode::Sequential);

        // GPU requested with no evaluator attached (and no `gpu` feature) → CPU fallback.
        let ga = NSGAII::new(Arc::clone(&problem), 10, ExecutionMode::GPU);
        assert_eq!(ga.effective_mode(), ExecutionMode::MultiThreaded);

        // A batch objective bypasses per-solution parallelism regardless of mode.
        let batch_problem = Arc::new(Problem {
            solution_length: 3,
            number_of_objectives: 1,
            objective_constraint: None,
            objective_constraint_operands: None,
            direction: Some(vec![-1]),
            solution_data_types: vec![
                SolutionDataTypes::Real(Real::new(Some(-1.0), Some(1.0))),
                SolutionDataTypes::Real(Real::new(Some(-1.0), Some(1.0))),
                SolutionDataTypes::Real(Real::new(Some(-1.0), Some(1.0))),
            ],
            variable_constraints: None,
            number_of_constraints: 0,
            encoding: crate::core::Encoding::PerGene,
            eval_fn: EvalFn::batch(|batch| batch.iter().map(|x| vec![x.iter().sum::<f64>()]).collect()),
        });
        let ga = NSGAII::new(batch_problem, 10, ExecutionMode::MultiThreaded);
        assert_eq!(ga.effective_mode(), ExecutionMode::Sequential);
    }

    #[test]
    fn test_nsgaii_gpu_fallback_to_multithreaded() {
        // No GpuEvaluator attached — should fall back to MultiThreaded silently.
        let problem = Arc::new(setup_multi_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 40, ExecutionMode::GPU);
        ga.initialize();
        ga.run(1000);

        assert!(ga.get_nfe() >= 1000);
        assert_eq!(ga.population.len(), 40);
        for sol in &ga.population {
            assert!(sol.evaluated);
        }
    }

    #[test]
    fn test_nsgaii_routes_gpu_mode_to_an_attached_batch_evaluator() {
        // A CPU stand-in for a device backend: evaluates with the problem's own objective.
        struct Mock(Arc<Problem>, AtomicUsize);
        impl crate::core::BatchEvaluator for Mock {
            fn evaluate_batch(&self, solutions: &[Vec<f64>]) -> Vec<Vec<f64>> {
                self.1.fetch_add(solutions.len(), Ordering::Relaxed);
                let EvalFn::Single(f) = &self.0.eval_fn else { unreachable!() };
                solutions.iter().map(|x| f(x)).collect()
            }
            fn device_description(&self) -> String {
                "mock".into()
            }
            fn evaluated_count(&self) -> usize {
                self.1.load(Ordering::Relaxed)
            }
        }
        let problem = Arc::new(setup_multi_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 40, ExecutionMode::GPU)
            .with_batch_evaluator(Mock(Arc::clone(&problem), AtomicUsize::new(0)));
        assert_eq!(ga.effective_mode(), ExecutionMode::GPU);
        assert_eq!(ga.execution_info().device.as_deref(), Some("mock"));
        ga.run(1000);
        assert_eq!(ga.gpu_evaluations(), Some(ga.get_nfe()), "every evaluation went through the evaluator");
        assert!(!ga.archive.is_empty());
    }

    #[test]
    fn test_auto_mode_picks_the_cheapest_path() {
        // Cheap objective: thread fork/join costs more than the work → Sequential.
        let mut cheap = NSGAII::new(Arc::new(setup_multi_objective_problem()), 16, ExecutionMode::Auto);
        assert!(cheap.execution_info().note.unwrap().contains("first evaluation"));
        cheap.run(200);
        assert_eq!(cheap.effective_mode(), ExecutionMode::Sequential);
        assert_eq!(cheap.get_nfe(), 200, "the probe's evaluations count toward the budget");

        // Expensive objective (~0.1-1 ms/eval): threads win when there is more than one core.
        let mut slow_problem = setup_multi_objective_problem();
        slow_problem.eval_fn = EvalFn::single(|x| {
            let mut a = 0.0f64;
            for i in 0..200_000 {
                a += (x[0].abs() + i as f64).sqrt();
            }
            vec![a, -a]
        });
        let slow_problem = Arc::new(slow_problem);
        let mut slow = NSGAII::new(Arc::clone(&slow_problem), 16, ExecutionMode::Auto);
        slow.run(32);
        if rayon::current_num_threads() > 1 {
            assert_eq!(slow.effective_mode(), ExecutionMode::MultiThreaded);
        }

        // A device evaluator that is far cheaper than the CPU objective wins.
        struct Instant0(AtomicUsize);
        impl crate::core::BatchEvaluator for Instant0 {
            fn evaluate_batch(&self, solutions: &[Vec<f64>]) -> Vec<Vec<f64>> {
                self.0.fetch_add(solutions.len(), Ordering::Relaxed);
                vec![vec![0.0, 0.0]; solutions.len()]
            }
            fn device_description(&self) -> String {
                "instant".into()
            }
            fn evaluated_count(&self) -> usize {
                self.0.load(Ordering::Relaxed)
            }
        }
        let mut dev = NSGAII::new(slow_problem, 16, ExecutionMode::Auto)
            .with_batch_evaluator(Instant0(AtomicUsize::new(0)));
        dev.run(32);
        assert_eq!(dev.effective_mode(), ExecutionMode::GPU);
        assert!(dev.execution_info().note.unwrap().contains("instant"));
    }

    #[test]
    fn test_nsgaii_multithreaded_archive_nonempty() {
        let problem = Arc::new(setup_multi_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 40, ExecutionMode::MultiThreaded);
        ga.initialize();
        ga.run(1000);

        assert!(ga.get_nfe() >= 1000);
        assert_eq!(ga.population.len(), 40);
        assert!(!ga.archive.is_empty(), "archive should contain non-dominated solutions");
        for sol in &ga.population {
            assert!(sol.evaluated);
        }
    }

    #[test]
    fn test_nsgaii_auto_initialize_on_run() {
        // Issue 6: run() should auto-initialize if population is empty
        let problem = Arc::new(setup_single_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        // Do NOT call ga.initialize() — run() should do it automatically
        ga.run(100);
        assert!(ga.get_nfe() >= 100);
        assert_eq!(ga.population.len(), 20);
    }

    #[test]
    fn test_checkpoint_roundtrip() {
        let problem = Arc::new(setup_multi_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential).with_seed(7);
        ga.run(400);
        let nfe = ga.get_nfe();
        let before: Vec<_> = ga.get_archive().iter().map(|s| s.objective_fitness_values.clone()).collect();

        let state = ga.save_state();
        let mut ga2 = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        ga2.load_state(state);

        assert_eq!(ga2.get_nfe(), nfe);
        let after: Vec<_> = ga2.get_archive().iter().map(|s| s.objective_fitness_values.clone()).collect();
        assert_eq!(before, after, "restored archive must match");
        // Resume continues from the restored NFE.
        ga2.run(800);
        assert!(ga2.get_nfe() >= 800);
    }

    #[test]
    fn test_seeded_runs_are_reproducible() {
        let problem = Arc::new(setup_multi_objective_problem());
        let run = || {
            let mut ga = NSGAII::new(Arc::clone(&problem), 30, ExecutionMode::Sequential).with_seed(123);
            ga.run(600);
            ga.get_archive()
                .iter()
                .map(|s| s.objective_fitness_values.clone())
                .collect::<Vec<_>>()
        };
        let a = run();
        let b = run();
        assert!(!a.is_empty());
        assert_eq!(a, b, "same seed must produce an identical archive");
    }

    #[test]
    fn test_run_until_converged_stops_early() {
        // Sphere converges fast; with a big NFE budget and small patience the
        // plateau check should stop well before exhausting the budget.
        let problem = Arc::new(setup_single_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        let gens = ga.run_until_converged(1_000_000, 10, 1e-6);
        assert!(ga.get_nfe() < 1_000_000, "should stop on plateau, not exhaust NFE");
        assert!(gens > 0);
        assert_eq!(ga.population.len(), 20);
    }

    #[test]
    fn test_nsgaii_run_timed() {
        let problem = Arc::new(setup_multi_objective_problem());
        let mut ga = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        // run_timed with a generous time limit — should complete by NFE
        ga.run_timed(200, std::time::Duration::from_secs(60));
        assert!(ga.get_nfe() >= 200);
        assert_eq!(ga.population.len(), 20);
    }

    #[test]
    fn test_run_with_matches_run_and_stops_early() {
        let problem = Arc::new(setup_multi_objective_problem());
        let front = |ga: &NSGAII| {
            ga.get_archive().iter().map(|s| s.objective_fitness_values.clone()).collect::<Vec<_>>()
        };
        let mut plain = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential).with_seed(7);
        plain.run(600);
        let mut observed = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential).with_seed(7);
        let mut generations = 0;
        observed.run_with(600, |_| {
            generations += 1;
            true
        });
        assert_eq!(front(&plain), front(&observed), "observing a run must not change it");
        assert!(generations > 0);

        let mut stopped = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential);
        stopped.run_with(1_000_000, |ga| ga.get_nfe() < 200);
        assert!(stopped.get_nfe() < 1_000, "returning false must stop the run");
    }

    #[test]
    fn test_execution_info_reports_fallback() {
        let problem = Arc::new(setup_multi_objective_problem());
        let seq = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::Sequential).execution_info();
        assert_eq!((seq.effective, seq.cpu_threads, seq.note.is_none()), (ExecutionMode::Sequential, Some(1), true));

        // GPU without an evaluator (or without the `gpu` feature) runs on CPU threads — and says why.
        let gpu = NSGAII::new(Arc::clone(&problem), 20, ExecutionMode::GPU);
        let info = gpu.execution_info();
        assert_eq!(info.requested, ExecutionMode::GPU);
        assert_eq!(info.effective, ExecutionMode::MultiThreaded);
        assert!(info.device.is_none() && info.cpu_threads.is_some());
        assert!(info.note.unwrap().contains("GPU requested"));
        assert_eq!(gpu.gpu_evaluations(), None);
    }

    #[test]
    fn children_are_new_until_the_space_runs_out() {
        use crate::core::GenomeKey;
        // With two variables SBX often returns the parents unchanged and mutation skips both genes.
        let real = vec![SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))); 2];
        let p = Problem::new(2, 2, None, None, None, real, |x| vec![x[0], 1.0 - x[0] + x[1]]);
        let mut ga = NSGAII::new(Arc::new(p), 40, ExecutionMode::Sequential).with_seed(1);
        while ga.get_nfe() < 2_000 {
            let known: Vec<Vec<f64>> = ga.population.iter().map(|s| s.solution.clone()).collect();
            let asked = ga.ask(usize::MAX);
            let distinct: HashSet<GenomeKey> = known.iter().chain(&asked).map(|x| GenomeKey(x)).collect();
            assert_eq!(distinct.len(), known.len() + asked.len(), "a child repeats a genome");
            ga.tell(asked.iter().map(|x| vec![x[0], 1.0 - x[0] + x[1]]).collect()).unwrap();
        }
        // Three bits have 8 genomes: the run must still spend its budget.
        let bits = vec![SolutionDataTypes::BitBinary(BitBinary::new()); 3];
        let p = Problem::new(3, 1, None, None, None, bits, |x| vec![x.iter().sum()]);
        let mut ga = NSGAII::new(Arc::new(p), 20, ExecutionMode::Sequential).with_seed(1);
        ga.run(500);
        assert_eq!(ga.get_nfe(), 500);
    }

    #[test]
    fn initial_solutions_start_the_population() {
        use crate::nsga3::NSGAIII;
        let types = vec![
            SolutionDataTypes::Real(Real::new(Some(0.0), Some(1.0))),
            SolutionDataTypes::Integer(Integer::new(Some(1), Some(5))),
            SolutionDataTypes::BitBinary(BitBinary::new()),
        ];
        let problem = Arc::new(Problem::new(3, 2, None, None, None, types, |x| vec![x[0], x[1] - x[2]]));
        let given = vec![vec![0.25, 3.0, 1.0], vec![1.0, 5.0, 0.0]];
        let make = || NSGAII::new(Arc::clone(&problem), 10, ExecutionMode::Sequential).with_seed(3);
        let asked = make().with_initial_solutions(given.clone()).unwrap().ask(usize::MAX);
        assert_eq!((&asked[..2], asked.len()), (&given[..], 10));
        let n3 = NSGAIII::new(Arc::clone(&problem), 10, 4, ExecutionMode::Sequential);
        assert_eq!(n3.with_initial_solutions(given.clone()).unwrap().ask(usize::MAX)[..2], given[..]);

        for bad in [
            vec![0.5, 3.0],           // too short
            vec![1.5, 3.0, 1.0],      // out of bounds
            vec![0.5, 2.5, 1.0],      // not whole
            vec![0.5, 3.0, 0.5],      // not a bit
            vec![f64::NAN, 3.0, 1.0],
        ] {
            assert!(make().with_initial_solutions(vec![bad]).is_err());
        }
        assert!(make().with_initial_solutions(vec![given[0].clone(); 11]).is_err(), "more than fit");

        let order = Problem::new(3, 1, None, None, None, problem.solution_data_types.clone(), |x| vec![x[0]])
            .with_permutation_encoding();
        assert!(order.check_solution(&[2.0, 0.0, 1.0]).is_ok());
        for bad in [[0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [0.5, 1.0, 2.0], [-1.0, 0.0, 1.0], [f64::NAN, 0.0, 1.0]] {
            assert!(order.check_solution(&bad).is_err());
        }
    }

    #[test]
    fn test_archive_has_no_repeated_genomes() {
        // Binary genomes make exact copies common (crossover of similar parents, no bit flipped).
        use crate::gatypes::BitBinary;
        fn obj(x: &Vec<f64>) -> Vec<f64> {
            let ones: f64 = x.iter().sum();
            vec![ones, x.len() as f64 - ones + x[0]]
        }
        let problem = Arc::new(Problem::new(12, 2, None, None, Some(vec![-1, -1]),
            vec![SolutionDataTypes::BitBinary(BitBinary::new()); 12], obj));
        let mut ga = NSGAII::new(problem, 40, ExecutionMode::Sequential).with_seed(3);
        ga.run(4_000);
        let keys: HashSet<_> = ga.get_archive().iter().map(|s| crate::core::GenomeKey(&s.solution)).collect();
        assert_eq!(keys.len(), ga.get_archive().len(), "archive must not repeat a genome");
    }
}
