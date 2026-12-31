#!/usr/bin/env bash
# Reproducible setup script for the 3D Gaussian Splatting workspace (Ubuntu / NVIDIA CUDA).
#
# Usage:
#   bash scripts/setup_env.sh
#
# Environment overrides:
#   PYTHON_BIN=python3.10     Python interpreter to use for .venv
#   TORCH_INDEX_URL=...       Custom PyTorch wheel index (default: PyPI CUDA 13.0;
#                             use https://download.pytorch.org/whl/cu126 for CUDA 12.6)
#   MAX_JOBS=4                Parallel nvcc compilation jobs (lower if <=16 GB RAM)
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
VENV_DIR="${REPO_ROOT}/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MAX_JOBS="${MAX_JOBS:-4}"

echo "[setup] Workspace root: ${REPO_ROOT}"

# Verify system prerequisites
for tool in ffmpeg ffprobe git gcc g++ cmake ninja; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[ERROR] Missing required system tool: ${tool}" >&2
        exit 1
    fi
done

mkdir -p "${REPO_ROOT}"/{inputs,datasets,outputs,third_party}

# 1. Create isolated Python virtual environment
if [[ ! -d "${VENV_DIR}" ]]; then
    echo "[setup] Creating virtual environment at ${VENV_DIR}..."
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

PIP="${VENV_DIR}/bin/pip"
PY="${VENV_DIR}/bin/python"

"${PIP}" install --upgrade pip setuptools wheel ninja

# 2. Install PyTorch + Torchvision
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    echo "[setup] Installing PyTorch from ${TORCH_INDEX_URL}..."
    "${PIP}" install torch torchvision --index-url "${TORCH_INDEX_URL}"
else
    echo "[setup] Installing PyTorch + Torchvision..."
    "${PIP}" install torch torchvision
fi

# Detect PyTorch CUDA version and GPU compute capability
TORCH_CUDA="$("${PY}" -c 'import torch; print(torch.version.cuda or "")')"
CUDA_ARCH="$("${PY}" -c 'import torch; major, minor = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8, 6); print(f"{major}.{minor}")')"
echo "[setup] Detected PyTorch CUDA=${TORCH_CUDA}, GPU arch=sm_${CUDA_ARCH//./}"

# 3. Ensure a matching nvcc toolchain exists (use pip cuda-toolkit for CUDA 13.x if system nvcc differs)
CUDA_HOME_BUILD="${CUDA_HOME:-/usr/local/cuda}"
EXTRA_CPLUS_INC=""
if [[ "${TORCH_CUDA}" == 13.* ]]; then
    "${PIP}" install "cuda-toolkit[nvcc,cccl,crt]==13.0.3.0"
    CU13="$("${PY}" -c 'import os, nvidia; print(os.path.join(nvidia.__path__[0], "cu13"))')"
    ln -sfn "${CU13}/lib" "${CU13}/lib64"
    ln -sfn libcudart.so.13 "${CU13}/lib/libcudart.so"
    ln -sfn libcublas.so.13 "${CU13}/lib/libcublas.so"
    ln -sfn libcurand.so.10 "${CU13}/lib/libcurand.so"
    ln -sfn libcusolver.so.12 "${CU13}/lib/libcusolver.so"
    CUDA_HOME_BUILD="${CU13}"
    EXTRA_CPLUS_INC="${CU13}/include/cccl"
fi

# 4. Install GPU-accelerated pycolmap + runtime/viewer dependencies
echo "[setup] Installing pycolmap-cuda12 and Python dependencies..."
if [[ "${TORCH_CUDA}" == 13.* ]]; then
    # Avoid replacing cuda-toolkit==13.x metadata; uses system /usr/local/cuda-12.x runtime libs
    "${PIP}" install --no-deps pycolmap-cuda12
else
    "${PIP}" install pycolmap-cuda12
fi
"${PIP}" install -r "${REPO_ROOT}/requirements.txt"

# 5. Clone & compile gsplat (3DGS + 2DGS + MCMC + Adam, skipping heavy AV/LiDAR 3DGUT kernels)
GSPLAT_DIR="${REPO_ROOT}/third_party/gsplat"
if [[ ! -d "${GSPLAT_DIR}/.git" ]]; then
    echo "[setup] Cloning nerfstudio-project/gsplat..."
    git clone --depth 1 --recursive --shallow-submodules \
        https://github.com/nerfstudio-project/gsplat.git "${GSPLAT_DIR}"
fi

echo "[setup] Compiling gsplat CUDA kernels for arch ${CUDA_ARCH} (MAX_JOBS=${MAX_JOBS})..."
CUDA_HOME="${CUDA_HOME_BUILD}" \
PATH="${CUDA_HOME_BUILD}/bin:${PATH}" \
CPLUS_INCLUDE_PATH="${EXTRA_CPLUS_INC}${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}" \
TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}" \
BUILD_3DGUT=0 \
BUILD_EXPERIMENTAL=0 \
MAX_JOBS="${MAX_JOBS}" \
    "${PIP}" install --no-build-isolation --no-deps -e "${GSPLAT_DIR}"

# 6. Compile fused-ssim CUDA loss extension
echo "[setup] Compiling fused-ssim CUDA kernel for arch ${CUDA_ARCH}..."
CUDA_HOME="${CUDA_HOME_BUILD}" \
PATH="${CUDA_HOME_BUILD}/bin:${PATH}" \
CPLUS_INCLUDE_PATH="${EXTRA_CPLUS_INC}${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}" \
TORCH_CUDA_ARCH_LIST="${CUDA_ARCH}" \
    "${PIP}" install --no-build-isolation --no-deps \
    "git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"

echo "[setup] Verifying installation..."
"${PY}" -c "
import torch, pycolmap, gsplat, gsplat.csrc, fused_ssim
print('PyTorch :', torch.__version__, '| CUDA available:', torch.cuda.is_available())
print('pycolmap:', pycolmap.__version__, '| has_cuda:', getattr(pycolmap, 'has_cuda', False))
print('gsplat  :', gsplat.__version__, '| csrc:', gsplat.csrc.__file__)
print('All core CUDA modules verified!')
"
