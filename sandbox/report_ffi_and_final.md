# puggles: Python↔Rust FFI, and a final comparison against every library (Apple M3)

Written for: people deciding whether puggles beats pymoo, platypus, DEAP, genevo and genetic_algorithm, and how to run it fast from Python.
Raw data: `results_datasets_ffi_rerun.json` (full rerun on the Apple M3, 8 cores, 16 GB, Metal GPU; same real-price datasets and equal-NFE method as [`benchmarks_datasets.md`](benchmarks_datasets.md)). Earlier baseline: `results_datasets_m3.json`.

## 1. Is FFI a bottleneck? Not any more

Only the Python bindings use FFI; native Rust has none. Measured on ZDT1, 10,000 evaluations, population 100, median of 5 runs (↓ lower is better):

| objective style | n=10 variables | n=1000 variables |
| --- | --- | --- |
| plain Python callable (per solution) | 20.6 ms | 405 ms |
| batch, Python lists | 22.2 ms | 562 ms |
| batch, NumPy (`batch_numpy=True`) | 17.7 ms | 292 ms |
| Numba `@cfunc`, GIL-free | 16.9 ms | 291 ms |

- **`batch_numpy` is already at the floor.** It is within 1 ms of the compiled objective at n=10 and equal at n=1000, so the remaining time is the GA itself.
- **Per-generation callbacks and results are cheap:** an empty callback adds about 1 ms per 100 generations; `get_archive()` takes about 7 µs.
- **The plain callable's extra cost is the Python objective's own compute, not the crossing.** The gap between a callable and a compiled objective is mostly Python running the arithmetic.
- **So I did not rewrite the core API** (flat buffers, closure `EvalFn`): it could not win anything measurable, and it would break the public Rust type.

**What reduces cost, in order of benefit:**
1. Use a batch objective with `batch_numpy=True` for NumPy/JAX/PyTorch code, one call per generation.
2. For a pure-Python objective, `Problem(..., objective_cfunc=puggles.jit(f))` (new) compiles it with Numba and runs it GIL-free on all threads.
3. For data-scanning objectives, `GpuProblem(data=..., partial_blocks=..., finish=...)` (new) keeps the work on the GPU; Python is called only once per solution per generation, for `finish`.

## 2. Final comparison (opt time, best puggles path vs each library; ↑ = how many times faster puggles is)

Best puggles path at each size, then the speed-up against each library's own time. Medians of 3 runs up to 10 MB; single runs at 100 MB and 1 GB.

| size | objective | best puggles path | time | vs pymoo | vs pymoo + Numba | vs platypus | vs DEAP | vs genevo | vs genetic_algorithm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 KB | single | native sequential | 9 ms | 48× | 35× | 83× | 17× | **0.5× (slower)** | **0.3× (slower)** |
| 1 KB | multi | native row scan | 20 ms | 18× | 14× | 52× | 42× | n/a | n/a |
| 1 MB | single | Python + JAX | 38 ms | 11× | 9.4× | 23× | 14× | 3.8× | 5.3× |
| 1 MB | multi | Python + JAX | 52 ms | 8.9× | 6.8× | 28× | 24× | n/a | n/a |
| 10 MB | single | Python GPU | 189 ms | 5.7× | 4.0× | 23× | 20× | 9.7× | 12× |
| 10 MB | multi | Python GPU | 225 ms | 8.3× | 3.0× | 29× | 25× | n/a | n/a |
| 100 MB | single | native GPU | 146 ms | 13× | 6.1× | 74× | 72× | 29× | 32× |
| 100 MB | multi | native GPU | 125 ms | 17× | 8.6× | 93× | 117× | n/a | n/a |
| 1 GB | single | Python GPU | 1.14 s | 14× | 6.2× | 101× | 93× | 37× | 42× |
| 1 GB | multi | Python GPU | 1.80 s | 9.5× | 4.0× | 63× | 62× | n/a | n/a |

genevo and genetic_algorithm are single-objective only. The new Python GPU path (`puggles-py-gpu`) matches native GPU puggles within noise (1.8 s vs 2.3 s at 1 GB multi-objective; 1.1 s at single).

### Solution quality at 1 GB (higher is better)
- **Multi-objective hypervolume** (normalized within the 1 GB result file): puggles 0.751, pymoo 0.730, DEAP 0.729, platypus 0.715. puggles ranks first on this run; the row-scan path (0.745) is slightly lower. This is **one seed**, so I treat it as "no worse", not as a win.
- **Single-objective Sharpe:** puggles 0.06800, pymoo 0.06796, genetic_algorithm 0.06770, platypus 0.06767, DEAP 0.06735, genevo 0.06643. All within 2.5%.

## 3. Where puggles wins, and where it doesn't

**Wins**
- **Every size, against pymoo, platypus and DEAP.** At least 3× and usually 8–100×. The gap is widest where puggles can use the GPU or a compiled objective.
- **Large data:** on the GPU path, 1 GB takes about 1–2 s, against 17 s for pymoo and 113 s for platypus and DEAP.
- **Against the Rust GA crates** at 1 MB and above: 4–42× faster than genevo and genetic_algorithm.
- **Memory** (from the earlier run): native puggles needs 5–12 MB at 1 KB, against 57–153 MB for pymoo and DEAP.

**Does not win**
- **Tiny single-objective problems:** at 1 KB genevo and genetic_algorithm are 2–3× faster than native puggles (puggles 8.8 ms vs genevo 4.5 ms and genetic_algorithm 2.4 ms). Their per-evaluation cost is lower.
- **Against pymoo + Numba on CPU-only machines at 1 GB:** only about 1.2× (GCP c3 result, see [`report_cuda_and_cloud.md`](report_cuda_and_cloud.md)). Here pymoo with a compiled objective is nearly as fast as anything puggles does without a GPU.
- **Plain Python callables at large data:** `puggles-py` at 1 GB takes 114 s, **slower** than pymoo (17 s) and equal to platypus and DEAP, because every evaluation scans 1 GB inside Python. Use a batch or compiled objective.
- **GPU paths have a fixed start-up of about 150–200 ms**, so below about 1 MB the CPU paths win.
- **On an NVIDIA GPU, PyTorch f32 beat Rust-CUDA f64** at 1 GB (1.5 s vs 2.6 s, L4 result from the cloud report).

## 4. Caveats
- **This rerun is noisy on this laptop.** Several 10 MB and 1 GB rows moved by up to 2× against the baseline (e.g. 10 MB row scan 0.57 s → 3.6 s; pymoo at 1 GB 13.5 → 17.1 s; `puggles-py-cfunc` at 1 GB 19.6 → 25.2 s). Treat differences under about 2× as noise, and the "best path" at 10 MB as approximate. I did not re-run to smooth them, so the table uses this run's numbers as measured.
- **100 MB and 1 GB are single runs; hypervolume is a single seed.**
- **GCP machines were not rerun**; their numbers are the earlier baseline.
- **Rust-CUDA** was not rebuilt on this Mac (no NVIDIA GPU), so those rows read "not built".

## 5. What changed in this round
- `puggles.jit(f)`: Numba-compiled GIL-free objective (test: identical front to the plain callable).
- `GpuProblem(data=, partial_blocks=, partials_per_solution=, finish=)`: Python access to the map-reduce GPU kernel (test: matches NumPy).
- `GpuEvaluator::with_partials` takes a closure.
- New benchmark row `puggles-py-gpu`.
- Not changed, on purpose: the core evaluation API (see section 1).

## Quiet-machine rerun (`results_datasets_ffi_rerun2.json`)

Same driver, same M3, with other programs closed. 180 size/mode/lib medians match the first rerun; 25 differ by more than 1.5×, and the quiet run is usually faster. The verdict doesn't change. Best puggles path vs the best other library (median optimise time):

| size | obj | best puggles | best other | other ÷ puggles |
|---|---|---|---|---|
| 1 KB | single | seq 9 ms | genetic_algorithm 2 ms | 0.3× (loss) |
| 1 KB | multi | rowscan 19 ms | pymoo+Numba 305 ms | 15.8× |
| 1 MB | single | py-jax 40 ms | genevo 151 ms | 3.8× |
| 1 MB | multi | py-jax 51 ms | pymoo+Numba 359 ms | 7.0× |
| 10 MB | single | py-jax 265 ms | pymoo+Numba 725 ms | 2.7× |
| 10 MB | multi | gpu 230 ms | pymoo+Numba 702 ms | 3.1× |
| 100 MB | single | gpu 130 ms | pymoo+Numba 843 ms | 6.5× |
| 100 MB | multi | py-gpu 144 ms | pymoo+Numba 868 ms | 6.0× |
| 1 GB | single | py-gpu 808 ms | pymoo+Numba 6.3 s | 7.8× |
| 1 GB | multi | py-gpu 812 ms | pymoo+Numba 6.4 s | 7.8× |

Against plain pymoo the margin is 13.0 s vs 0.8 s at 1 GB (about 16×). The 1 GB CPU-only puggles-par run is 16.5 s, so it is slower than pymoo+Numba (6.3 s) on this machine. Treat the first rerun's 10 MB outliers (e.g. rowscan 3.6 s) as noise. Small GPU rows (10–100 MB) still vary by about 1.5–2× between runs.

## GPU on GCP: wgpu on an NVIDIA L4 via Vulkan (`results_datasets_gcp_l4_vulkan.json`)

The earlier L4 run could not use wgpu: the Deep Learning VM image's server driver does not expose NVIDIA's Vulkan driver, so wgpu fell back to the `llvmpipe` software renderer. This run used plain Ubuntu 24.04 with `apt install nvidia-driver-580-open` (setup: `scripts/gcp/run_vulkan.sh`), where `vulkaninfo` lists the L4 and wgpu uses it. Machine: `g2-standard-8` Spot, 8 vCPU Xeon, L4 23 GB, us-east4-c. Same driver, sizes, NFE and seeds as the M3 runs; 132 records, all `ok`. Opt time, median, lower is better.

**Multi-objective (single-objective is within about 10%, see the JSON)**

| path | machine | 1 KB | 1 MB | 10 MB | 100 MB | 1 GB |
|---|---|---|---|---|---|---|
| puggles py-GPU | L4 | 575 ms | 573 ms | 619 ms | 466 ms | 1.5 s |
| puggles py-GPU | M3 | 189 ms | 209 ms | 233 ms | 144 ms | 812 ms |
| puggles native GPU | L4 | 612 ms | 613 ms | 626 ms | 534 ms | 1.6 s |
| puggles native GPU | M3 | 180 ms | 192 ms | 230 ms | 290 ms | 1.5 s |
| puggles 8 threads | L4 | 62 ms | 226 ms | 1.6 s | 3.7 s | 36.7 s |
| pymoo + Numba | L4 | 967 ms | 1.0 s | 1.5 s | 1.4 s | 10.5 s |
| pymoo + Numba | M3 | 305 ms | 359 ms | 702 ms | 868 ms | 6.4 s |
| pymoo | L4 | 994 ms | 1.5 s | 3.0 s | 3.5 s | 31.3 s |
| pymoo | M3 | 353 ms | 401 ms | 1.1 s | 1.7 s | 13.1 s |

- **Where puggles wins on the L4:** from 10 MB up, the GPU path beats pymoo+Numba by 2.4× at 10 MB, 2.9× at 100 MB and 6.9× at 1 GB (1.5 s vs 10.5 s). Against plain pymoo at 1 GB it is 21× faster.
- **Against the other GPU paths on the L4 (November):** it ties PyTorch CUDA (1.5 s at 1 GB) and beats Rust-CUDA (2.6 s). The wgpu kernel is f32; Rust-CUDA is f64.
- **Where it loses:** at 1 KB and 1 MB, 8 CPU threads are faster (62 ms vs 575 ms at 1 KB). The GPU path has about 0.5 s of fixed start-up cost (device, shader, data upload) that the M3 mostly avoids (about 0.15 s).
- **Same code, different GPU:** the L4 is about 1.9× slower than the M3 at 1 GB and 3× slower on small data. The L4 VM's CPU is also slower, so pymoo is 2.4× slower there. The relative lead over pymoo+Numba at 1 GB is smaller on the L4 (6.9×) than on the M3 (7.9×).
- **Quality:** Sharpe at 1 GB is 0.0680 on the GPU paths, the same as pymoo (0.0680); hypervolume matches across libraries at every size.
- **Caveats:** 100 MB and 1 GB are single runs. One Spot VM, one zone. Hypervolume is normalized per result file, so compare within a file only.

## GPU on GCP: CUDA, PyTorch and CPU rows on the L4 VM, rerun (`results_datasets_gcp_g2_rerun.json`)

The full suite on the Deep Learning image `g2-standard-8` (L4, Spot, us-east4-c), 406 records: 374 `ok`, 10 `no GPU`, 22 `error`. The VM was deleted afterwards. Opt time, median, lower is better; multi-objective (single-objective within about 5%).

| path | 1 KB | 1 MB | 10 MB | 100 MB | 1 GB |
|---|---|---|---|---|---|
| puggles Rust-CUDA (f64) | 1.76 s | 1.92 s | 1.95 s | 1.97 s | 4.2 s |
| puggles Python + PyTorch CUDA (f32) | 2.0 s | 1.9 s | 2.0 s | 2.0 s | 3.1 s |
| puggles Python + JAX (CPU) | 87 ms | 166 ms | 567 ms | 937 ms | 9.2 s |
| puggles Python + Numba batch (CPU) | 84 ms | 168 ms | 586 ms | 993 ms | 10.8 s |
| puggles 8 threads | 58 ms | 231 ms | 1.6 s | 3.5 s | 35.3 s |
| pymoo + Numba | 947 ms | 1.0 s | 1.5 s | 1.3 s | 10.7 s |
| pymoo | 990 ms | 1.5 s | 3.0 s | 3.6 s | 31.4 s |
| platypus / DEAP | 2.3–2.7 s | 2.7–3.3 s | 6.4–7.0 s | 5.7–5.8 s | 67 s |

- **The CUDA rows are slower than in November.** Rust-CUDA took 216 ms at 1 KB and 2.6 s at 1 GB; PyTorch took 571 ms and 1.5 s. Now both have a flat floor of about 1.8–2.0 s at every size and reach 4.2 s and 3.1 s at 1 GB. I have not found why. The driver and the VM image changed between runs (the VM was reset to load a matching NVIDIA kernel module), so the table above is not comparable with November's CUDA numbers. The Vulkan-VM table above, from a clean Ubuntu install, is the better L4 reference for the wgpu path.
- **On this VM the CPU-side Python paths (JAX, Numba) are faster than the CUDA paths at 1 GB** (9.2 s and 10.8 s are slower than 3.1–4.2 s, but within 2–3×), and below 100 MB they are far faster (87 ms vs about 2 s at 1 KB).
- **puggles-gpu is `no GPU` (10 rows) and puggles-py-gpu is `error` (22 rows):** on this image wgpu sees only `llvmpipe`, and the Python build here was compiled without the `gpu` feature. Both are covered by the clean-Ubuntu Vulkan run above.
- **`puggles-cubecl` is not a GPU result.** It reports 1.4 s at 1 GB, but this VM only exposes the `llvmpipe` software renderer to wgpu, and unlike puggles' own wgpu path, CubeCL does not detect that. Treat it as CPU emulation, as in November. I have not verified this on the VM.
- **Quality and the CPU comparison are unchanged:** pymoo + Numba beats 8-thread puggles at 1 GB (10.7 s vs 35.3 s) on this slower CPU, and JAX/Numba puggles beat pymoo + Numba only at 10 MB and below.

**Overall on a GCP L4:** puggles' best GPU result is wgpu on clean Ubuntu (1.5 s at 1 GB, about 7× faster than pymoo + Numba). The Deep Learning image rows measure CUDA through a driver stack I changed during the session, so don't quote them as the CUDA path's speed. The M3 and clean-Vulkan comparison earlier in this report is the one to rely on.
