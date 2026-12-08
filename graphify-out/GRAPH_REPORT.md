# Graph Report - .  (2026-12-07)

## Corpus Check
- 67 files · ~85,587 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 1431 nodes · 3341 edges · 56 communities (53 shown, 3 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 103 edges (avg confidence: 0.8)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_NSGA-II Engine|NSGA-II Engine]]
- [[_COMMUNITY_Crossover Operators|Crossover Operators]]
- [[_COMMUNITY_Mutation Operators|Mutation Operators]]
- [[_COMMUNITY_NSGA-III Many-Objective|NSGA-III Many-Objective]]
- [[_COMMUNITY_Problem & Solution Core|Problem & Solution Core]]
- [[_COMMUNITY_Benchmark Objectives|Benchmark Objectives]]
- [[_COMMUNITY_Solution Data Types|Solution Data Types]]
- [[_COMMUNITY_GPU Evaluator|GPU Evaluator]]
- [[_COMMUNITY_Pareto Dominance & Sorting|Pareto Dominance & Sorting]]
- [[_COMMUNITY_Crowding Tournament Selector|Crowding Tournament Selector]]
- [[_COMMUNITY_Quality Metrics|Quality Metrics]]
- [[_COMMUNITY_Checkpoint Serialization|Checkpoint Serialization]]
- [[_COMMUNITY_Operators Module|Operators Module]]
- [[_COMMUNITY_Crate Root|Crate Root]]
- [[_COMMUNITY_Community 14|Community 14]]
- [[_COMMUNITY_Community 15|Community 15]]
- [[_COMMUNITY_Community 16|Community 16]]
- [[_COMMUNITY_Community 17|Community 17]]
- [[_COMMUNITY_Community 18|Community 18]]
- [[_COMMUNITY_Community 19|Community 19]]
- [[_COMMUNITY_Community 20|Community 20]]
- [[_COMMUNITY_Community 21|Community 21]]
- [[_COMMUNITY_Community 22|Community 22]]
- [[_COMMUNITY_Community 23|Community 23]]
- [[_COMMUNITY_Community 24|Community 24]]
- [[_COMMUNITY_Community 25|Community 25]]
- [[_COMMUNITY_Community 26|Community 26]]
- [[_COMMUNITY_Community 27|Community 27]]
- [[_COMMUNITY_Community 28|Community 28]]
- [[_COMMUNITY_Community 29|Community 29]]
- [[_COMMUNITY_Community 30|Community 30]]
- [[_COMMUNITY_Community 31|Community 31]]
- [[_COMMUNITY_Community 32|Community 32]]
- [[_COMMUNITY_Community 33|Community 33]]
- [[_COMMUNITY_Community 34|Community 34]]
- [[_COMMUNITY_Community 35|Community 35]]
- [[_COMMUNITY_Community 36|Community 36]]
- [[_COMMUNITY_Community 37|Community 37]]
- [[_COMMUNITY_Community 38|Community 38]]
- [[_COMMUNITY_Community 39|Community 39]]
- [[_COMMUNITY_Community 40|Community 40]]
- [[_COMMUNITY_Community 41|Community 41]]
- [[_COMMUNITY_Community 42|Community 42]]
- [[_COMMUNITY_Community 43|Community 43]]
- [[_COMMUNITY_Community 44|Community 44]]
- [[_COMMUNITY_Community 45|Community 45]]
- [[_COMMUNITY_Community 46|Community 46]]
- [[_COMMUNITY_Community 47|Community 47]]
- [[_COMMUNITY_Community 48|Community 48]]
- [[_COMMUNITY_Community 49|Community 49]]
- [[_COMMUNITY_Community 51|Community 51]]

## God Nodes (most connected - your core abstractions)
1. `NSGAII` - 65 edges
2. `NSGAIII` - 58 edges
3. `Dashboard` - 52 edges
4. `Plot` - 40 edges
5. `Self` - 34 edges
6. `PyDashboard` - 30 edges
7. `Shared` - 28 edges
8. `GpuEvaluator` - 26 edges
9. `RunHistory` - 26 edges
10. `Solution` - 23 edges

## Surprising Connections (you probably didn't know these)
- `Constraint-based Pareto dominance` --conceptually_related_to--> `ParetoDominance`  [INFERRED]
  GUIDE.md → src/dominance.rs
- `NSGA-II algorithm` --references--> `NSGAII`  [INFERRED]
  GUIDE.md → src/genetic_algorithms_v2.rs
- `Default operators adapt per variable type` --rationale_for--> `CrossoverManager`  [INFERRED]
  GUIDE.md → src/genetic_operators/crossover.rs
- `Default operators adapt per variable type` --rationale_for--> `MutationManager`  [INFERRED]
  GUIDE.md → src/genetic_operators/mutation.rs
- `Batch evaluation (EvalFn::Batch bypasses per-solution parallelism)` --conceptually_related_to--> `GpuEvaluator`  [INFERRED]
  GUIDE.md → src/gpu_evaluator.rs

## Import Cycles
- 1-file cycle: `src/checkpoint.rs -> src/checkpoint.rs`
- 1-file cycle: `src/core.rs -> src/core.rs`
- 1-file cycle: `src/genetic_operators/crossover.rs -> src/genetic_operators/crossover.rs`
- 1-file cycle: `src/genetic_operators/mutation.rs -> src/genetic_operators/mutation.rs`
- 1-file cycle: `src/plot/history.rs -> src/plot/history.rs`
- 1-file cycle: `src/genetic_algorithms_v2.rs -> src/genetic_algorithms_v2.rs`
- 1-file cycle: `src/gatypes.rs -> src/gatypes.rs`
- 1-file cycle: `python/src/py_problem.rs -> python/src/py_problem.rs`
- 1-file cycle: `tests/fixes_and_features.rs -> tests/fixes_and_features.rs`
- 1-file cycle: `examples/plot_pareto.rs -> examples/plot_pareto.rs`
- 1-file cycle: `python/src/py_recorder.rs -> python/src/py_recorder.rs`
- 1-file cycle: `src/genetic_operators/selectors.rs -> src/genetic_operators/selectors.rs`
- 1-file cycle: `src/metrics.rs -> src/metrics.rs`
- 1-file cycle: `src/nsga3.rs -> src/nsga3.rs`
- 1-file cycle: `puggles-cuda/src/lib.rs -> puggles-cuda/src/lib.rs`
- 1-file cycle: `python/src/py_gpu.rs -> python/src/py_gpu.rs`
- 1-file cycle: `python/src/py_solution.rs -> python/src/py_solution.rs`
- 1-file cycle: `python/src/py_nsga3.rs -> python/src/py_nsga3.rs`
- 1-file cycle: `python/src/py_nsgaii.rs -> python/src/py_nsgaii.rs`
- 1-file cycle: `src/islands.rs -> src/islands.rs`

## Hyperedges (group relationships)
- **puggles user documentation** — readme, guide, changelog, python_readme [INFERRED 0.75]
- **CI and release pipeline** — ci_workflow, release_workflow [INFERRED 0.75]

## Communities (56 total, 3 thin omitted)

### Community 0 - "NSGA-II Engine"
Cohesion: 0.08
Nodes (44): IntoIterator, Ok, Params, Aes, Field, front(), Geom, ggplot() (+36 more)

### Community 1 - "Crossover Operators"
Cohesion: 0.08
Nodes (54): ExecutionMode, GaState, crowding_distance(), apply_batch_outputs(), clear_evaluation_threads(), evaluate_routed(), NSGAII, probe_auto() (+46 more)

### Community 2 - "Mutation Operators"
Cohesion: 0.05
Nodes (58): ConfigError, Eq, G, H, Hash, ObjVec, PartialEq, SolutionDataTypes (+50 more)

### Community 3 - "NSGA-III Many-Objective"
Cohesion: 0.05
Nodes (59): CFunc, HashSet, ProblemStore, Arc, Bound, GpuEvaluator, Mutex, Option (+51 more)

### Community 4 - "Problem & Solution Core"
Cohesion: 0.07
Nodes (57): Box, ArithmeticCrossover, BlendCrossover, CrossoverManager, DifferentialEvolutionCrossover, OrderCrossover, ox1(), ParentCentricCrossover (+49 more)

### Community 5 - "Benchmark Objectives"
Cohesion: 0.08
Nodes (38): NamedRun, a_new_run_resets_the_history(), de_matrix(), Frame, json_round_trip_keeps_frames_and_non_finite_values(), NamedRun<'a>, NSGAII, NSGAIII (+30 more)

### Community 6 - "Solution Data Types"
Cohesion: 0.08
Nodes (45): by_name(), by_name_sizes_the_grid(), divisions_for(), dtlz1(), dtlz2(), fronts_lie_on_their_surfaces(), line(), zdt1() (+37 more)

### Community 7 - "GPU Evaluator"
Cohesion: 0.07
Nodes (56): c_void, Debug, a_foreign_recording_matches_a_native_one(), a_mismatched_vtable_is_refused(), Buffers, clone_ctx(), copy(), dash() (+48 more)

### Community 8 - "Pareto Dominance & Sorting"
Cohesion: 0.09
Nodes (25): PyDict, Bound, Dashboard, Option, Path, PathBuf, Py, PyAny (+17 more)

### Community 9 - "Crowding Tournament Selector"
Cohesion: 0.07
Nodes (46): Option, Py, PyAny, PyResult, Python, Vec, Self, Solution (+38 more)

### Community 10 - "Quality Metrics"
Cohesion: 0.07
Nodes (31): crowding_compare(), CrowdingTournamentSelector, PyProblem, Option, PyResult, Vec, NSGA-II algorithm, dtlz1() (+23 more)

### Community 11 - "Checkpoint Serialization"
Cohesion: 0.09
Nodes (35): Duration, PyCapsule, ExecutionMode, GpuEval, NSGAIII, Option, Py, PyAny (+27 more)

### Community 12 - "Operators Module"
Cohesion: 0.08
Nodes (22): F, K, P, matches_a_per_solution_scan(), RowScanEvaluator, Arc, AtomicUsize, BatchEvaluator (+14 more)

### Community 13 - "Crate Root"
Cohesion: 0.14
Nodes (23): PyCrossoverConfig, PyMutationConfig, Arc, CrossoverManager, ExecutionMode, GaState, GpuEval, MutationManager (+15 more)

### Community 14 - "Community 14"
Cohesion: 0.09
Nodes (24): AdapterInfo, BindGroupLayout, Buffer, ComputePipeline, Device, GpuEvaluator, Queue, Batch evaluation (EvalFn::Batch bypasses per-solution parallelism) (+16 more)

### Community 15 - "Community 15"
Cohesion: 0.13
Nodes (30): dot(), dtlz2(), dtlz2_3(), dtlz2_5(), gpu_nsgaii(), Knapsack, knapsack2(), knapsack3() (+22 more)

### Community 16 - "Community 16"
Cohesion: 0.10
Nodes (18): get_json(), post(), Dashboard add-on tests: drive the native server over real HTTP. Run with `pytest, A callback that forwards the native recorder (or doesn't) and counts Python call, Spy, test_an_unusable_recorder_falls_back_to_the_callback(), test_generic_callback_thins_the_population(), test_goals_steer_a_python_nsga3_run() (+10 more)

### Community 17 - "Community 17"
Cohesion: 0.09
Nodes (14): compact(), erf(), evalRate(), hv2(), hv3(), hvMonteCarlo(), mannWhitneyP(), mcSamples() (+6 more)

### Community 18 - "Community 18"
Cohesion: 0.19
Nodes (25): AtomicBool, AtomicU64, ColumnFn, Columns, accept_loop(), allowed(), cookie_name(), events() (+17 more)

### Community 19 - "Community 19"
Cohesion: 0.12
Nodes (21): batch_problem(), checkpoint_roundtrip_preserves_violation_magnitude(), constrained_problem(), equally_infeasible_solutions_rank_by_violation_magnitude(), feasible_still_beats_infeasible(), hv_convergence_stops_early_and_reports_hypervolume(), islands_produce_a_valid_front(), nsga3_gpu_mode_falls_back_and_still_runs() (+13 more)

### Community 20 - "Community 20"
Cohesion: 0.14
Nodes (9): Dashboard, keep_finished_run(), pause_holds_the_run_until_resume(), serves_the_page_api_and_stop(), Duration, ExecutionInfo, Frame, R (+1 more)

### Community 21 - "Community 21"
Cohesion: 0.16
Nodes (18): Any, bool, python -m puggles.dashboard RUN_FILE [MORE_RUNS...] — the add-on's CLI (see pugg, _interactive(), load(), _maybe_block(), Interactive browser dashboard for puggles runs — live while a GA runs, or replay, Open a finished optimizer's Pareto front and final population in the dashboard. (+10 more)

### Community 22 - "Community 22"
Cohesion: 0.16
Nodes (10): MutexGuard, columns_thinning_and_groups(), keep_runs_turns_earlier_runs_into_comparisons(), toy_problem(), Fn, Into, Problem, Send (+2 more)

### Community 23 - "Community 23"
Cohesion: 0.10
Nodes (5): front(), Core wheel tests that hold with or without the optional dashboard add-on., test_jit_compiles_a_python_objective_gil_free(), test_seeded_runs_reproduce(), zdt1()

### Community 24 - "Community 24"
Cohesion: 0.13
Nodes (15): Context, DeviceBuffer, Module, AtomicUsize, BatchEvaluator, Box, Error, Mutex (+7 more)

### Community 25 - "Community 25"
Cohesion: 0.13
Nodes (19): addFrame(), afterPinChange(), gapCacheBust(), goalsChanged(), markDirty(), metricsFor(), objViewsFor(), refreshObjControls() (+11 more)

### Community 26 - "Community 26"
Cohesion: 0.16
Nodes (19): bounds(), clearFilters(), drawDrivers(), drawHeatmap(), drawHistogram(), drawMatrix(), drawObjParallel(), drawParallel() (+11 more)

### Community 27 - "Community 27"
Cohesion: 0.14
Nodes (18): Changelog, CI workflow, BatchEvaluator trait, gpu feature (wgpu WGSL evaluation), Island model and checkpoints, NSGA-II, NSGA-III (reference-point), plot feature (dashboard) (+10 more)

### Community 28 - "Community 28"
Cohesion: 0.24
Nodes (14): axis(), categoryGroups(), colorbar(), colorscale(), isNumeric(), layout(), mode(), parcoords() (+6 more)

### Community 29 - "Community 29"
Cohesion: 0.17
Nodes (9): The live browser dashboard — an optional add-on: ``pip install "puggles[dashboar, ImportError, __getattr__(), jit(), Fast multi-objective evolutionary optimization (NSGA-II / NSGA-III) with a Rust, Compile ``objective(x: ndarray) -> sequence of floats`` into a GIL-free ``object, missing_dashboard(), The error raised when the optional dashboard add-on is used but not installed. (+1 more)

### Community 30 - "Community 30"
Cohesion: 0.17
Nodes (8): Inner, JoinHandle, get(), streams_frames_over_sse(), token_is_required_when_set(), SocketAddr, Mutex, Option

### Community 31 - "Community 31"
Cohesion: 0.22
Nodes (8): PlotError, Display, Error, Formatter, From, Option, Result, Self

### Community 32 - "Community 32"
Cohesion: 0.29
Nodes (7): euclidean(), hypervolume_2d(), igd(), objective_vectors(), Solution, Vec, spacing()

### Community 33 - "Community 33"
Cohesion: 0.18
Nodes (11): colorValues(), download(), exportCsv(), exportRows(), goalGaps(), highlightLine(), inRange(), listed() (+3 more)

### Community 34 - "Community 34"
Cohesion: 0.22
Nodes (11): computeResults(), higherBetter(), hvBox(), maybeNotify(), minSpace(), notifyOnce(), plateauStart(), quantile() (+3 more)

### Community 35 - "Community 35"
Cohesion: 0.36
Nodes (9): finish_multi(), finish_single(), load(), main(), port_stats(), rows(), unused_objective(), Instant (+1 more)

### Community 36 - "Community 36"
Cohesion: 0.31
Nodes (5): is_loopback(), new_token(), RunHistory, RunMeta, Self

### Community 37 - "Community 37"
Cohesion: 0.28
Nodes (4): FocusRequest, goals_reach_meta_and_steer_nsga3(), post_json(), NSGAIII

### Community 38 - "Community 38"
Cohesion: 0.22
Nodes (9): boot(), getJSON(), readHash(), render(), renderPins(), renderResults(), renderSide(), start() (+1 more)

### Community 39 - "Community 39"
Cohesion: 0.46
Nodes (5): Option, Self, String, PyCrossoverConfig, PyMutationConfig

### Community 40 - "Community 40"
Cohesion: 0.36
Nodes (6): GaState, Arc, Problem, Solution, Vec, SolutionRecord

### Community 41 - "Community 41"
Cohesion: 0.38
Nodes (5): dtlz2(), main(), paced(), Watch puggles optimize in the browser.      python dashboard_demo.py, Slow a cheap objective down so the evolution is visible.

### Community 42 - "Community 42"
Cohesion: 0.33
Nodes (3): open_in_browser(), machine_name(), Result

### Community 43 - "Community 43"
Cohesion: 0.53
Nodes (4): AsRef, Path, PathBuf, PlotError

### Community 44 - "Community 44"
Cohesion: 0.40
Nodes (4): Bound, PyModule, PyResult, _puggles()

### Community 45 - "Community 45"
Cohesion: 0.60
Nodes (4): Vec, hypervolume_2d(), igd(), spacing()

### Community 46 - "Community 46"
Cohesion: 0.67
Nodes (3): dtlz2(), main(), Compare optimizers on one dashboard: every finished run stays overlaid on the ne

### Community 48 - "Community 48"
Cohesion: 0.67
Nodes (3): Best-Order-Sort / ENS-SS non-dominated sorting, ObjVec SmallVec, NSGA-II Optimization Roadmap

## Knowledge Gaps
- **172 isolated node(s):** `Self`, `Problem`, `Send`, `Sync`, `AtomicUsize` (+167 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `NSGAII` connect `Crossover Operators` to `Community 32`, `Mutation Operators`, `Problem & Solution Core`, `Solution Data Types`, `GPU Evaluator`, `Community 40`, `Crowding Tournament Selector`, `Quality Metrics`, `Crate Root`, `Community 14`?**
  _High betweenness centrality (0.194) - this node is a cross-community bridge._
- **Why does `fast_non_dominated_sort()` connect `Crowding Tournament Selector` to `NSGA-II Engine`, `Crossover Operators`, `Mutation Operators`, `Solution Data Types`, `Community 19`?**
  _High betweenness centrality (0.111) - this node is a cross-community bridge._
- **Why does `sampleIndices()` connect `Benchmark Objectives` to `Community 17`?**
  _High betweenness centrality (0.109) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `NSGAII` (e.g. with `NSGA-II algorithm` and `ExecutionMode`) actually correct?**
  _`NSGAII` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `NSGAIII` (e.g. with `ExecutionMode` and `ParetoDominance`) actually correct?**
  _`NSGAIII` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Self`, `Problem`, `Send` to the rest of the system?**
  _189 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `NSGA-II Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.07810867293625914 - nodes in this community are weakly interconnected._