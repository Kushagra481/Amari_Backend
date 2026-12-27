#!/usr/bin/env bash
# Builds an isolated MonoGS environment without a system-wide CUDA toolkit.
#
# Everything lands in $AMARI_MONOGS_HOME (default ~/amari-monogs). MonoGS and its rasterizer are
# cloned at the commits Amari was developed against and are not modified.
set -euo pipefail

ROOT="${AMARI_MONOGS_HOME:-$HOME/amari-monogs}"
MONOGS_COMMIT=6c9254c319d8bff5caeef65259e6bb0941a9b9f6
RASTERIZER_COMMIT=43e21bff91cd24986ee3dd52fe0bb06952e50ec7
export PATH="$HOME/.local/bin:$PATH"

mkdir -p "$ROOT" && cd "$ROOT"
[ -d venv ] || uv venv --python 3.10 venv
export VIRTUAL_ENV="$ROOT/venv"

uv pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install "numpy<2" setuptools wheel ninja plyfile tqdm opencv-python-headless munch trimesh \
  evo open3d torchmetrics lpips rich matplotlib pyyaml scipy pytest maturin

[ -d MonoGS ] || git clone -q https://github.com/muskie82/MonoGS.git
git -C MonoGS checkout -q "$MONOGS_COMMIT"
[ -d dgr ] || git clone -q https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose.git dgr
git -C dgr checkout -q "$RASTERIZER_COMMIT"
git -C dgr submodule update -q --init --depth 1

# nvcc comes from conda-forge (NVIDIA's PyPI wheels contain only ptxas). It lives in its own prefix,
# so neither the system nor torch's bundled CUDA libraries change.
if [ ! -x bin/micromamba ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
fi
if [ ! -x cuda/bin/nvcc ]; then
  MAMBA_ROOT_PREFIX="$ROOT/mamba" bin/micromamba create -y -q -p "$ROOT/cuda" -c conda-forge --override-channels \
    "cuda-version=12.4" cuda-nvcc-tools cuda-nvcc-dev_linux-64 cuda-cudart-dev cuda-cccl_linux-64
fi

if ! "$ROOT/venv/bin/python" -c "import torch, diff_gaussian_rasterization" 2>/dev/null; then
  CUDA_HOME="$ROOT/cuda" PATH="$ROOT/cuda/bin:$ROOT/venv/bin:$PATH" \
    uv pip install --no-build-isolation ./dgr
fi
"$ROOT/venv/bin/python" -c "import torch, diff_gaussian_rasterization; print('rasterizer ready, cuda', torch.cuda.is_available())"
