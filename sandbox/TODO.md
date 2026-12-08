# TODO (benchmarks and GPU paths)

## Fix
- [ ] `scripts/gcp/run_gpu.sh`: build the Python bindings with `--features gpu` (the L4 rerun had 22 `puggles-py-gpu` errors because it was built without it).
- [ ] `scripts/gcp/run_gpu.sh`: stop using the Deep Learning image for wgpu rows; its server driver exposes no NVIDIA Vulkan ICD (only `llvmpipe`). Use plain Ubuntu 24.04 + `nvidia-driver-580-open` as in `run_vulkan.sh`, and build `puggles-cuda` there (or keep the DLVM only for CUDA rows).
- [ ] Never `apt install libnvidia-gl-*-server` on a DLVM image: it pulled NVML 580.196 against the loaded 580.178 module and broke `nvidia-smi` until the VM was reset.
- [ ] CubeCL does not detect the `llvmpipe` software renderer (puggles' own wgpu path does). Add the same check to `examples/bench_cubecl.rs` so its rows read "no GPU" instead of a fake 1.4 s at 1 GB.
- [ ] Rerun the Deep Learning image CUDA/PyTorch rows (`results_datasets_gcp_g2_rerun.json`): Rust-CUDA and PyTorch now show a flat ~2 s floor at every size and 4.2 s / 3.1 s at 1 GB, against 216 ms / 2.6 s and 571 ms / 1.5 s in November. Find out why (suspects: fresh VM reset, PTX JIT or lazy module load, driver 580.196) before quoting any CUDA number.
- [ ] Report: fix `benchmarks_datasets.md` summary tables to include the M3 quiet rerun and the L4 Vulkan run (only `report_ffi_and_final.md` has them).

## Measure
- [ ] Multi-seed quality study (hypervolume and Sharpe are single-seed; 100 MB and 1 GB timings are single runs).
- [ ] Reduce the ~0.5 s fixed GPU start-up on the L4 (device, shader, data upload); it makes 8 CPU threads win up to ~1 MB.
- [ ] Rerun the c3 (CPU) machine with the FFI changes.

## Improve
- [ ] GPU buffer reuse in `GpuEvaluator::evaluate_batch`.
- [ ] Faster CPU row scan (dedicated dot-product kernel), and let `Auto` consider row scan and CUDA.
- [ ] f32 mode for the Rust-CUDA kernel, to test whether f64 explains PyTorch's win.
- [ ] CPU-only 1 GB: puggles 8 threads is slower than pymoo + Numba (35 s vs 11 s on the L4 VM; 16.5 s vs 6.3 s on the M3). Route large CPU runs through a row-scan or batch path by default.
- [ ] Tiny single-objective (1 KB): genetic_algorithm is ~3× faster than puggles. Look at per-run fixed cost.

## Housekeeping
- [ ] Open the PR for `fast-eval-paths` (local commits only, nothing pushed).
