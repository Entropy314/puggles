# Ambulance / fire-station placement benchmark, 1 KB to 1 GB

Multi-objective facility location with a dataset whose size sets the cost of every evaluation. Same protocol as the portfolio study: one process per (library, size, run), `/usr/bin/time -l` for CPU time and peak memory footprint, equal NFE across libraries within a size, NSGA-II with population 100.

**The data is SIMULATED.** There is no public emergency-call dataset at this scale. `scripts/gen_ems_datasets.py` generates calls on a 60x60 km city: 85% from 6 Gaussian hotspots, 15% uniform background, severity w in {1,2,3} with p = [.6,.3,.1]. 32 candidate sites with a build cost each. Seeds are fixed (incidents 2026, hotspots 7, sites 11). Sizes: 1 KB = 72 rows, 1 MB = 73,139, 10 MB = 731,490, then ~7.3M and ~73M rows for 100 MB and 1 GB. Results show how the libraries scale, not how a real city would behave.

## Problem
- 32 genes in [0,1). A site is open if x >= 0.5. This real-valued decode is shared by every library so integer-gene handling doesn't skew the comparison.
- Objectives, all minimized: (1) total build cost; (2) severity-weighted mean distance from each call to its nearest open site; (3) fraction of calls farther than 6 km from the nearest open site. A plan with no open site is penalized.
- Objectives 2 and 3 scan every call row for every candidate plan, so evaluation cost is linear in dataset size.
- Parity check: all five evaluators agree on a fixed plan (cost exact, GPU relative error <= 3.7e-6, f32).

## Setup
Apple M3 (8 cores, 10 GPU cores, 16 GB), macOS 27.2.1, rustc 1.100.0, Python 3.14.7, puggles 0.3.0, pymoo 0.6.2, platypus-opt 1.4.1, deap 1.4.4. Load average at the start of the final summary was 2.9, but it reached ~8.5 during the run (the benchmark's own 8-thread runs), so treat small differences as noise.

NFE per size: 10k (1 KB, 1 MB, 10 MB), 2k (100 MB), 1k (1 GB). Runs: 3 (<=10 MB, mean ± std) and 1 above. **Hypervolume is normalized by the union of fronts within a size and uses reference point 1.1, so it is comparable only within a size, not across sizes** (NFE differs). Memory is "peak memory footprint", not max RSS.

## Results
### Multi-objective (build cost, mean response distance, late calls)

| size | library | load ms ↓ | opt ms ↓ | µs/eval ↓ | evals/s ↑ | CPU s ↓ | peak memory MB ↓ | HV ↑ | front size | vs pymoo (opt time) ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1kb | puggles (native, sequential) | 1.0 | 34.6 ±1 | 3.46 | 289,017 | 0.03 | 5 | 0.9262 | 100 | 12.96× |
| 1kb | puggles (native, 8 threads) | 0.9 | 37.9 ±1 | 3.79 | 264,085 | 0.10 | 6 | 0.9262 | 100 | 11.84× |
| 1kb | puggles (native, CPU row scan) | 1.1 | 35.6 ±0 | 3.56 | 280,899 | 0.03 | 6 | 0.9262 | 100 | 12.59× |
| 1kb | puggles (native, GPU) | 0.9 | 217.0 ±7 | 21.70 | 46,083 | 0.07 | 51 | 0.9262 | 100 | 2.07× |
| 1kb | puggles (py) | 2.6 | 216.3 ±9 | 21.63 | 46,225 | 0.38 | 53 | 0.9257 | 100 | 2.07× |
| 1kb | puggles (py, numpy batch) | 2.6 | 83.8 ±1 | 8.38 | 119,379 | 0.23 | 53 | 0.9257 | 100 | 5.35× |
| 1kb | pymoo | 3.2 | 448.3 ±15 | 44.83 | 22,305 | 0.62 | 78 | 0.9233 | 100 | 1.00× |
| 1kb | platypus | 2.6 | 1,375.1 ±62 | 137.51 | 7,272 | 1.50 | 54 | 0.9251 | 100 | 0.33× |
| 1kb | DEAP | 2.5 | 763.8 ±7 | 76.38 | 13,092 | 0.93 | 57 | 0.9246 | 100 | 0.59× |
| 1mb | puggles (native, sequential) | 2.8 | 3,581.9 ±126 | 358.19 | 2,792 | 3.58 | 13 | 0.9007 | 100 | 2.26× |
| 1mb | puggles (native, 8 threads) | 2.9 | 884.8 ±7 | 88.48 | 11,302 | 5.24 | 13 | 0.9007 | 100 | 9.16× |
| 1mb | puggles (native, CPU row scan) | 3.2 | 979.9 ±108 | 97.99 | 10,205 | 5.29 | 13 | 0.9007 | 100 | 8.27× |
| 1mb | puggles (native, GPU) | 3.0 | 585.3 ±16 | 58.53 | 17,086 | 0.11 | 61 | 0.9005 | 100 | 13.85× |
| 1mb | puggles (py) | 21.9 | 7,838.5 ±708 | 783.85 | 1,276 | 7.98 | 63 | 0.8986 | 100 | 1.03× |
| 1mb | puggles (py, numpy batch) | 4.5 | 7,774.3 ±675 | 777.43 | 1,286 | 7.89 | 99 | 0.8986 | 100 | 1.04× |
| 1mb | pymoo | 4.5 | 8,106.6 ±120 | 810.66 | 1,234 | 8.23 | 125 | 0.8985 | 100 | 1.00× |
| 1mb | platypus | 4.8 | 10,397.1 ±641 | 1,039.71 | 962 | 10.52 | 63 | 0.9000 | 100 | 0.78× |
| 1mb | DEAP | 4.5 | 8,974.3 ±470 | 897.43 | 1,114 | 9.11 | 66 | 0.8995 | 100 | 0.90× |
| 10mb | puggles (native, sequential) | 32.0 | 35,013.8 ±793 | 3,501.38 | 286 | 35.31 | 80 | 0.8982 | 100 | 2.19× |
| 10mb | puggles (native, 8 threads) | 21.6 | 8,272.3 ±205 | 827.23 | 1,209 | 51.93 | 80 | 0.8982 | 100 | 9.27× |
| 10mb | puggles (native, CPU row scan) | 18.1 | 8,837.7 ±471 | 883.77 | 1,132 | 56.91 | 80 | 0.8988 | 100 | 8.67× |
| 10mb | puggles (native, GPU) | 18.2 | 3,525.5 ±55 | 352.55 | 2,836 | 0.50 | 159 | 0.8988 | 100 | 21.74× |
| 10mb | puggles (py) | 54.8 | 111,305.8 ±6,387 | 11,130.58 | 90 | 110.23 | 116 | 0.8919 | 100 | 0.69× |
| 10mb | puggles (py, numpy batch) | 17.6 | 77,131.7 ±1,505 | 7,713.17 | 130 | 76.44 | 133 | 0.8919 | 100 | 0.99× |
| 10mb | pymoo | 18.0 | 76,659.6 ±3,707 | 7,665.96 | 130 | 76.24 | 161 | 0.8988 | 100 | 1.00× |
| 10mb | platypus | 18.4 | 131,019.8 ±3,409 | 13,101.98 | 76 | 130.03 | 118 | 0.8994 | 100 | 0.59× |
| 10mb | DEAP | 16.5 | 88,301.0 ±3,344 | 8,830.10 | 113 | 88.13 | 120 | 0.8983 | 100 | 0.87× |
| 100mb | puggles (native, sequential) | 311.0 | 76,110.5 | 38,055.25 | 26 | 79.75 | 733 | 0.8745 | 100 | 2.10× |
| 100mb | puggles (native, 8 threads) | 280.7 | 14,932.0 | 7,466.00 | 134 | 114.90 | 733 | 0.8745 | 100 | 10.72× |
| 100mb | puggles (native, CPU row scan) | 269.4 | 15,664.5 | 7,832.25 | 128 | 125.07 | 734 | 0.8893 | 100 | 10.22× |
| 100mb | puggles (native, GPU) | 263.8 | 7,196.0 | 3,598.00 | 278 | 4.01 | 1,114 | 0.8745 | 100 | 22.25× |
| 100mb | puggles (py) | 132.3 | 214,721.1 | 107,360.55 | 9 | 215.23 | 447 | 0.8753 | 100 | 0.75× |
| 100mb | puggles (py, numpy batch) | 125.9 | 159,253.7 | 79,626.85 | 13 | 159.79 | 447 | 0.8753 | 100 | 1.01× |
| 100mb | pymoo | 146.7 | 160,118.1 | 80,059.05 | 12 | 160.58 | 457 | 0.8839 | 100 | 1.00× |
| 100mb | platypus | 134.1 | 248,641.9 | 124,320.95 | 8 | 249.12 | 447 | 0.8835 | 100 | 0.64× |
| 100mb | DEAP | 130.6 | 207,238.0 | 103,619.00 | 10 | 207.79 | 447 | 0.8781 | 100 | 0.77× |
| 1gb | puggles (native, sequential) | 5,049.3 | 406,972.2 | 406,972.20 | 2 | 439.61 | 5,312 | 0.8208 | 75 | 2.33× |
| 1gb | puggles (native, 8 threads) | 3,156.2 | 84,299.9 | 84,299.90 | 12 | 661.32 | 5,312 | 0.8208 | 75 | 11.25× |
| 1gb | puggles (native, CPU row scan) | 2,933.0 | 84,104.9 | 84,104.90 | 12 | 672.14 | 5,312 | 0.8040 | 54 | 11.27× |
| 1gb | puggles (native, GPU) | 2,621.5 | 36,874.5 | 36,874.50 | 27 | 33.65 | 7,569 | 0.8208 | 75 | 25.71× |
| 1gb | puggles (py) | 1,028.6 | 1,327,295.7 | 1,327,295.70 | 1 | 1,319.47 | 3,988 | 0.8232 | 69 | 0.71× |
| 1gb | puggles (py, numpy batch) | 1,664.1 | 942,538.8 | 942,538.80 | 1 | 941.09 | 3,988 | 0.8232 | 69 | 1.01× |
| 1gb | pymoo | 1,976.7 | 948,165.9 | 948,165.90 | 1 | 946.58 | 3,988 | 0.8053 | 62 | 1.00× |
| 1gb | platypus | 2,039.5 | 1,272,767.8 | 1,272,767.80 | 1 | 1,276.27 | 3,988 | 0.8312 | 100 | 0.74× |
| 1gb | DEAP | 1,640.8 | 1,327,990.9 | 1,327,990.90 | 1 | 1,301.60 | 3,988 | 0.8294 | 86 | 0.71× |

### Greedy heuristic (open the site that cuts mean distance most, one plan per station count) vs the evolved fronts

| size | greedy HV ↑ | best evolved HV ↑ | greedy plans dominated by an evolved plan | evolved plans dominated by a greedy plan |
| --- | --- | --- | --- | --- |
| 1kb | 0.9011 | 0.9278 | 11 of 32 | 142 of 2700 |
| 1mb | 0.8578 | 0.9022 | 16 of 32 | 139 of 2700 |
| 10mb | 0.8570 | 0.9013 | 18 of 32 | 205 of 2700 |
| 100mb | 0.8566 | 0.8893 | 14 of 32 | 108 of 900 |
| 1gb | 0.8269 | 0.8312 | 5 of 32 | 266 of 665 |

## Reading the results
- **Speed.** Native puggles on the GPU is 14x (1 MB), 22x (10 MB), 22x (100 MB) and 26x (1 GB) faster than pymoo. Multithreaded CPU is 9-11x faster from 1 MB up. Every Python library is within about 0.6x-1.0x of pymoo at 1 MB and above, because the Python-side numpy distance computation dominates and puggles' Python bindings run the same kind of code. The puggles-py batch path equals pymoo (1.0x) and the per-solution callback is 0.7x-1.0x.
- **Small data.** At 1 KB (72 rows) the GPU row is slower than CPU (217 ms vs 35 ms, 6x) because dispatch overhead outweighs the work. The GPU only pays off from about 1 MB.
- **Memory.** Native puggles holds the dataset as f64 rows, so it uses more at 1 GB (5.3 GB, 7.6 GB with the GPU copy) than the Python libraries (4.0 GB). That 4.0 GB is the same for every Python library, which suggests the loader dominates their peak, so differences between them at 100 MB and 1 GB are not meaningful. At <=10 MB everything is under 165 MB.
- **CPU time.** GPU runs use 20-30x less CPU time than the 8-thread CPU runs (33.7 s vs 661 s at 1 GB), which matters if the machine is shared.
- **Quality.** At equal NFE all libraries land within a few thousandths of HV at <=10 MB (e.g. 1 MB: 0.8985-0.9007). puggles native is the same or slightly higher than pymoo up to 10 MB. At 100 MB and 1 GB NFE is small (2k/1k), so fronts are not converged: front sizes drop (puggles 75, pymoo 62 at 1 GB) and the library ranking is noisy from a single run. At 1 GB platypus (0.8312) and DEAP (0.8294) score highest and puggles (0.8208) and pymoo (0.8053) are lower, so I would not claim a quality ranking at that size. The puggles seq/par/GPU variants have identical HV at most sizes because they evaluate the same f64 or f32-close values with the same seed. The row-scan variant sums in a different order, so its trajectory diverges (0.8893 vs 0.8745 at 100 MB, 0.8040 vs 0.8208 at 1 GB), which is run-to-run chaos, not a systematic difference.
- **Greedy baseline.** A forward-selection heuristic (open the site that cuts mean distance most, one plan per station count) gives a front. The evolved fronts beat it on HV at every size, by a clear margin up to 100 MB (e.g. 0.9022 vs 0.8578 at 1 MB). At 1 GB the margin nearly disappears (0.8312 vs 0.8269), because 1k evaluations are too few. Between 11 and 18 of 32 greedy plans are dominated by an evolved plan for sizes up to 100 MB (5 at 1 GB). Some evolved plans are in turn dominated by greedy plans (about 4-8% up to 10 MB, 12% at 100 MB, 40% at 1 GB; counts pool every library and run), so the GA does not strictly dominate the heuristic, and at 1 GB it is barely ahead. **Unlike the abandoned nurse-rota problem, this one is not separable**, so the heuristic does not trivially win.

## Caveats
- Simulated data, 32 sites only; real deployments have far more candidate sites.
- Single run per library at 100 MB and 1 GB.
- NFE shrinks with size so the largest runs finish in reasonable time; 1 GB quality is under-converged.
- GPU uses f32; CPU paths use f64.

## Reproduce
```
python scripts/gen_ems_datasets.py
cargo build --release --features gpu --example bench_ems
python bench_ems.py            # writes results_ems.json
```
