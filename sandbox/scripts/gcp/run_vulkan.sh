#!/usr/bin/env bash
# Plain Ubuntu 24.04 + NVIDIA L4 with `apt install nvidia-driver-580-open` (this driver ships the Vulkan ICD,
# which the Deep Learning VM image's server driver did not). Runs only the wgpu rows plus CPU references.
set -euxo pipefail
exec > >(tee -a ~/setup.log) 2>&1
vulkaninfo --summary | grep deviceName
sudo DEBIAN_FRONTEND=noninteractive apt-get install -yq build-essential pkg-config libssl-dev time curl
curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.94.0 --profile minimal
. "$HOME/.cargo/env"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d ~/puggles ] || tar xzf ~/puggles.tgz -C ~
cd ~/puggles/sandbox
uv venv .venv --python 3.14 --allow-existing
uv pip install --python .venv/bin/python pymoo numpy polars psutil maturin numba pytest
( cd ../python && VIRTUAL_ENV="$HOME/puggles/sandbox/.venv" ../sandbox/.venv/bin/maturin develop --release --uv --features gpu )
.venv/bin/python -I scripts/build_real_datasets.py data/real_prices.csv
md5sum data/real_returns_*.csv
cargo build --release --features gpu --example bench_datasets
.venv/bin/python bench_datasets.py --libs puggles-gpu,puggles-py-gpu,puggles-auto,puggles-par,pymoo,pymoo-numba \
  --out ~/results_gcp_l4_vulkan.json --resume 1 >> ~/bench.log 2>&1
touch ~/DONE
