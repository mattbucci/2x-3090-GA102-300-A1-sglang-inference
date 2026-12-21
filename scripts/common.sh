#!/bin/bash
# Common configuration for 2x RTX 3090 SGLang inference
#
# SGLang v0.5.11 + local patches (see patches/README.md). NCCL for
# multi-GPU communication.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

# --- Conda ---
if [ -z "${CONDA_BASE:-}" ]; then
    if [ -n "${CONDA_EXE:-}" ]; then
        CONDA_BASE="$(dirname "$(dirname "$CONDA_EXE")")"
    elif [ -d "$HOME/miniforge3" ]; then
        CONDA_BASE="$HOME/miniforge3"
    elif [ -d "$HOME/mambaforge" ]; then
        CONDA_BASE="$HOME/mambaforge"
    elif [ -d "$HOME/miniconda3" ]; then
        CONDA_BASE="$HOME/miniconda3"
    elif [ -d "$HOME/anaconda3" ]; then
        CONDA_BASE="$HOME/anaconda3"
    elif command -v conda &>/dev/null; then
        CONDA_BASE="$(conda info --base 2>/dev/null)"
    else
        echo "ERROR: Cannot find conda. Set CONDA_BASE=/path/to/conda"
        exit 1
    fi
fi
export CONDA_BASE

# Default stack flipped to v1.0.1 (2026-12-21; v1.0.0 on 2026-12-05, v0.5.23 on 2026-11-09). The prior v1.0.0
# (/home/letsrtfm/sglang-rebase-v100, env `sglang-v100`),
# v0.5.23 (/data/sglang-rebase-v0523, env `sglang-v0523`), v0.5.22
# (/data/sglang-rebase-v0520, env `sglang-v0520`), v0.5.18 (/data/sglang-rebase-v0518,
# env `sglang-v0518`) and older trees (v0.5.17/v0.5.16/v0.5.15, same naming) are
# retained untouched for one-revert rollback — revert this commit to fall back. Override
# ENV_NAME/SGLANG_DIR to run an older stack.
ENV_NAME="${ENV_NAME:-sglang-v101}"
SGLANG_DIR="${SGLANG_DIR:-/home/letsrtfm/sglang-rebase-v101}"
MODELS_DIR="${MODELS_DIR:-$HOME/AI/models}"
PORT="${PORT:-23334}"
BASE_URL="http://localhost:${PORT}"

init_conda() {
    eval "$($CONDA_BASE/bin/conda shell.bash hook)"
}

activate_conda() {
    init_conda
    conda activate "$ENV_NAME"
    # Serving env must not resolve anything from ~/.local (user site): pip
    # treats a user-site package as "already satisfied" at env-build time, so the
    # env silently leans on it — and a later pip run from ANOTHER env can
    # uninstall it there (2026-10-19: building sglang-v0522 removed the user-site
    # tokenizers 0.22.2 that sglang-v0520 had been importing). Both serving envs
    # are verified importable under `python -s`; keep them that way. Scoped to
    # the serving env only — `quant` still needs user-site awq / auto_round.
    export PYTHONNOUSERSITE=1
}

# NVIDIA environment setup
setup_nvidia_env() {
    # GPU selection (both 3090s)
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

    # NCCL P2P over PCIe
    export NCCL_P2P_DISABLE=0
    export NCCL_SHM_DISABLE=0

    # NCCL debug — INFO so we can see transport selection
    export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
    export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,P2P}

    # PyTorch memory
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    export TOKENIZERS_PARALLELISM=false
    export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
    export PYTHONWARNINGS="ignore::UserWarning"

    # Force tvm_ffi's JIT compiler to target CUDA. If /opt/rocm exists or
    # ROCM_PATH/ROCM_HOME is set (R9700 sister-stack leftovers on a swapped
    # motherboard, or a partial ROCm install for other reasons), tvm_ffi
    # auto-detects "hip" and crashes the awq_marlin_repack JIT with
    # `Could not detect ROCm GPU architecture automatically`.
    export TVM_FFI_GPU_BACKEND=cuda
}
