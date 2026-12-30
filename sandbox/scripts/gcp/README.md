# Running the benchmark on GCP

## The public suite (`run_suite.sh`)

One command on a fresh, plain Ubuntu 24.04 VM sets everything up, runs the tests, then the benchmarks: quality, overhead and large data on the CPU machine; large populations and large data on the L4. From the repository root:

```bash
# Tracked files plus the price history that all portfolio files are rebuilt from
git archive --format=tar --prefix=puggles/sandbox/data/ --add-file=sandbox/data/real_prices.csv --prefix=puggles/ HEAD | gzip > puggles.tgz
# Both machines switch themselves off after the given number of minutes, so a forgotten one can't run up a bill
COMMON=(--image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-type pd-balanced --no-service-account --no-scopes
        --metadata startup-script='#!/bin/bash
shutdown -h +300')
gcloud compute instances create puggles-bench-c3 --zone us-central1-a --machine-type c3-standard-8 --boot-disk-size 60GB "${COMMON[@]}"
gcloud compute instances create puggles-bench-l4 --zone us-west1-a --machine-type g2-standard-8 --boot-disk-size 100GB "${COMMON[@]}" \
  --maintenance-policy TERMINATE --provisioning-model SPOT --instance-termination-action STOP
gcloud compute scp puggles.tgz sandbox/scripts/gcp/run_suite.sh VM:~ --zone ZONE
gcloud compute ssh VM --zone ZONE --command 'nohup bash ~/run_suite.sh cpu 31 > /dev/null 2>&1 &'      # or: gpu 31
gcloud compute scp 'VM:~/results_*.json' sandbox/ --zone ZONE                                          # when ~/DONE exists
gcloud compute instances delete VM --zone ZONE
```

- Raise the shutdown limit for a full 31-seed run. If Spot L4s are sold out in one zone, try another.
- After a Spot preemption, start the VM again (`gcloud compute instances start`): the script resumes by itself.
- The tables come from the JSON files alone: `python sandbox/bench_suite.py report sandbox/results_*_{cpu,gpu}.json`.

## The older scripts

`run_cpu.sh` and `run_gpu.sh` set up a fresh Ubuntu 24.04 VM (toolchains, Python env, bindings, datasets) and run the suite. Upload the repo as `~/puggles.tgz` (excluding `target/`, `.venv`, `.git`, and `sandbox/data/real_returns_*`; keep `sandbox/data/real_prices.csv`, which regenerates byte-identical datasets) next to the script.

```bash
# CPU machine
gcloud compute instances create puggles-bench-c3 --zone us-central1-a --machine-type c3-standard-8 \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud --boot-disk-size 60GB
# GPU machine (Deep Learning image has the NVIDIA driver; Spot is much cheaper but can be preempted)
gcloud compute instances create puggles-bench-gpu --zone us-central1-a --machine-type g2-standard-8 \
  --accelerator type=nvidia-l4,count=1 --maintenance-policy TERMINATE --provisioning-model=SPOT \
  --image-family common-cu129-ubuntu-2404-nvidia-580 --image-project deeplearning-platform-release \
  --boot-disk-size 150GB --metadata install-nvidia-driver=True
gcloud compute scp puggles.tgz run_gpu.sh VM:~ && gcloud compute ssh VM --command 'nohup bash ~/run_gpu.sh &'
```

Notes from the November 2026 runs:
- The GPU scripts are resumable: rerun after a Spot preemption and the driver continues from `--resume 1`.
- `run_gpu.sh` builds `puggles-cuda` inside Rust-CUDA's `ghcr.io/rust-gpu/rust-cuda-ubuntu24-cuda12` image.
- On that image the NVIDIA Vulkan driver would not initialize (even with `libnvidia-gl-580-server`), so wgpu saw only `llvmpipe`. The benchmark now reports "no GPU" in that case; CUDA and PyTorch are unaffected.
- Delete the VMs when done: `gcloud compute instances delete NAME --zone ZONE`.
