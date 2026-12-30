# TODO (benchmarks and GPU paths)

## Fix
- [ ] `scripts/gcp/run_gpu.sh`: stop using the Deep Learning image for wgpu rows; its server driver exposes no NVIDIA Vulkan ICD (only `llvmpipe`). Use plain Ubuntu 24.04 + `nvidia-driver-580-open` as in `run_vulkan.sh`, and build `puggles-cuda` there (or keep the DLVM only for CUDA rows).
- [ ] Never `apt install libnvidia-gl-*-server` on a DLVM image: it pulled NVML 580.196 against the loaded 580.178 module and broke `nvidia-smi` until the VM was reset.
- [ ] CubeCL does not detect the `llvmpipe` software renderer (puggles' own wgpu path does). Add the same check to `examples/bench_cubecl.rs` so its rows read "no GPU" instead of a fake 1.4 s at 1 GB.
- [ ] Rerun the Deep Learning image CUDA/PyTorch rows (`results_datasets_gcp_g2_rerun.json`): Rust-CUDA and PyTorch now show a flat ~2 s floor at every size and 4.2 s / 3.1 s at 1 GB, against 216 ms / 2.6 s and 571 ms / 1.5 s in November. Find out why (suspects: fresh VM reset, PTX JIT or lazy module load, driver 580.196) before quoting any CUDA number. Until then `puggles-cuda` is not in the public suite.
- [ ] Report: fix `benchmarks_datasets.md` summary tables to include the M3 quiet rerun and the L4 Vulkan run (only `report_ffi_and_final.md` has them).

## Measure
- [ ] Full run of the public suite (`scripts/gcp/run_suite.sh`, 31 seeds for quality, 11 runs for timings). The 3-seed pilot of 2026-12-30 ran end to end on both VMs; its problems are fixed.
- [ ] Reduce the ~0.5 s fixed GPU start-up on the L4 (device, shader, data upload); it makes 8 CPU threads win up to ~1 MB.

## Improve
- [ ] Large populations: non-dominated sorting runs on one CPU thread and takes nearly all the time. At 10,000 solutions on the L4 machine, EvoMO needs 21 ms per generation on DTLZ2 and puggles 2,213 ms (NSGA-II). Sort on several threads or on the GPU, or point people with cheap objectives and populations of 10,000 or more to EvoMO.
- [ ] Replace duplicate children, as pymoo does. It accounts for the only NSGA-II problems where puggles is behind pymoo with the same tournament (BNH, TNK, Truss2D: 2 or 3 variables, less than 0.001 hypervolume).
- [ ] Portfolios of 1 KB and 1 MB: pymoo's fronts are better (31+ seeds). The whole difference is its tournament, which compares dominance before crowding instead of front rank. On the 40 suite problems neither rule wins overall.
- [ ] GPU buffer reuse in `GpuEvaluator::evaluate_batch`.
- [ ] Faster CPU row scan (dedicated dot-product kernel), and let `Auto` consider row scan and CUDA.
- [ ] f32 mode for the Rust-CUDA kernel, to test whether f64 explains PyTorch's win.
- [ ] CPU-only 1 GB: puggles 8 threads is slower than pymoo + Numba (35 s vs 11 s on the L4 VM; 16.5 s vs 6.3 s on the M3). Route large CPU runs through a row-scan or batch path by default.
- [ ] Tiny single-objective (1 KB): genetic_algorithm is ~3× faster than puggles. Look at per-run fixed cost.
