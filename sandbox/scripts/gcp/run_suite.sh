#!/usr/bin/env bash
# The public benchmark suite on a fresh, plain Ubuntu 24.04 VM: bash ~/run_suite.sh cpu|gpu [seeds, default 31] [timing runs, default 11]
# Quality needs 31 seeds for its significance tests. Times get no test and vary by a few percent, so 11 runs do.
# Needs ~/puggles.tgz (see README.md). Safe to rerun: finished steps and runs are skipped, and it starts
# itself again after a reboot or a Spot preemption. Logs: ~/setup.log, ~/tests.log, ~/bench.log.
# Results: ~/results_*.json and ~/report.md. Ends with ~/DONE or ~/FAILED.
set -euo pipefail
kind=$1 seeds=${2:-31}
runs=${3:-$((seeds < 11 ? seeds : 11))}
exec 9>~/lock; flock -n 9 || { echo "already running"; exit 0; }
exec > >(tee -a ~/setup.log) 2>&1
rm -f ~/DONE ~/FAILED
trap '[ -e ~/DONE ] || touch ~/FAILED' EXIT
set -x
echo "@reboot bash $HOME/run_suite.sh $kind $seeds $runs" | crontab -
step() { [ -e ~/."step_$1" ] || { "${@:2}"; touch ~/."step_$1"; }; }

# Background updates would disturb the timings.
sudo systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer || true
apt() { sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 "$@"; }
step update apt update -q
step tools apt install -yq build-essential pkg-config libssl-dev time curl git
if [ "$kind" = gpu ]; then
  # This package brings NVIDIA's Vulkan driver, which the Deep Learning image lacked.
  step driver apt install -yq "linux-headers-$(uname -r)" nvidia-driver-580-open vulkan-tools
  [ -e ~/.rebooted ] || { touch ~/.rebooted; trap - EXIT; sudo reboot; exit 0; }
  nvidia-smi
  vulkaninfo --summary | grep deviceName
fi
[ -e ~/.cargo/env ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.94.0 --profile minimal
. ~/.cargo/env
[ -e ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

step unpack tar xzf ~/puggles.tgz -C ~
BENCH_COMMIT=$(gunzip -c ~/puggles.tgz | git get-tar-commit-id | cut -c1-7) || true
export BENCH_COMMIT
cd ~/puggles/sandbox
export VIRTUAL_ENV=$PWD/.venv
python=$PWD/.venv/bin/python
gpu_packages=(); [ "$kind" = cpu ] || gpu_packages=(evomo==0.3.1 evox==1.4.1)
step venv uv venv .venv --python 3.13 --allow-existing   # pymoors has no wheel for 3.14
step packages uv pip install --torch-backend "$([ "$kind" = cpu ] && echo cpu || echo auto)" \
  pymoo==0.6.2.1 pymoors==0.2.6 pygmo platypus-opt==1.5.1 deap==1.4.4 torch==2.16.0 numpy==2.5.5 \
  scipy numba jax polars psutil maturin pytest "${gpu_packages[@]}"
step bindings env -C ../python "$VIRTUAL_ENV/bin/maturin" develop --release --uv
step examples cargo build --release --features gpu --example bench_datasets --example bench_overhead --example bench_ems
step portfolio "$python" -I scripts/build_real_datasets.py data/real_prices.csv
step ems "$python" -I scripts/gen_ems_datasets.py 1kb 1mb 10mb

# The code paths of this CPU (AVX-512) and GPU have to be right before they are timed.
tests() {
  ( cd .. && cargo test --release --features gpu && { [ "$kind" = cpu ] || cargo test --release --features gpu -- --ignored gpu; } ) &&
    "$python" -m pytest -q ../python/tests
}
step tests eval 'tests > ~/tests.log 2>&1'

suite() { "$python" bench_suite.py run "$@" >> ~/bench.log 2>&1; }
large() { "$python" bench_datasets.py --out ~/results_large_"$kind".json --resume 1 "$@" >> ~/bench.log 2>&1; }
if [ "$kind" = cpu ]; then
  suite quality --seeds "$seeds" --jobs "$(nproc)" --out ~/results_suite_cpu.json
  suite overhead --seeds "$runs" --timeout 120 --out ~/results_suite_cpu.json
  fast=puggles-py-scan,puggles-par,puggles-py-batch,puggles-py-numba,puggles-py-torch,puggles-py-jax,pymoo,pymoo-numba
  large --sizes 1kb,1mb,10mb,100mb --runs "$runs" --libs $fast,platypus,deap
  large --sizes 1gb --runs "$runs" --libs $fast
  large --sizes 1gb --runs $((runs < 5 ? runs : 5)) --libs platypus,deap
  ems() { "$python" bench_ems.py --out ~/results_ems_cpu.json --resume 1 --runs "$runs" \
    --libs puggles-par,puggles-rowscan,puggles-py-batch,pymoo,platypus,deap "$@" >> ~/bench.log 2>&1; }
  ems --sizes 1kb,1mb
  ems --sizes 10mb --nfe 2000  # 10,000 take the NumPy libraries 6 minutes a run
else
  suite gpu --seeds "$runs" --out ~/results_suite_gpu.json
  large --runs "$runs" --libs puggles-py-scan-gpu,puggles-gpu,puggles-py-torch,puggles-py-scan,pymoo-numba
fi
"$python" bench_suite.py report ~/results_*.json > ~/report.md
crontab -r
# A failed run doesn't stop the others, but it must not pass for a finished benchmark either.
"$python" - ~/results_*.json <<'EOF'
import json, sys
bad = [(path, r["lib"], r.get("err") or r.get("error")) for path in sys.argv[1:]
       for r in json.load(open(path))["records"] if r["status"] == "error"]
sys.exit(f"{len(bad)} runs failed, the first: {bad[0]}" if bad else 0)
EOF
touch ~/DONE
