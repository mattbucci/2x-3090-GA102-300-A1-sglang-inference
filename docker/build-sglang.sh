#!/usr/bin/env bash
# Builder-only setup for the 2x3090 CUDA SGLang image. The build is GPU-free:
# every CUDA component arrives as a pinned pip wheel (torch cu13, flashinfer,
# sglang-kernel, nvidia-*), and the driver is injected at `docker run` by the
# NVIDIA container toolkit. Unlike the R9700 donor image there is no Rust
# toolchain: setup.sh installs with upstream's SGLANG_BUILD_RUST_EXTS=none
# opt-out (v0.5.17 setup.py auto-discovery; replaced retired patch 037), so
# `pip install -e .` needs neither cargo nor protoc.
# Adapted from the R9700 sister repo's docker/build-sglang.sh.
set -euo pipefail

# A truncated fetch makes apt report every repository as badly signed, which is
# indistinguishable from a real signing failure and kills the whole build. Retry
# network steps so one bad fetch does not fail CI.
retry() {
    local attempt
    for attempt in 1 2 3 4 5; do
        if "$@"; then
            return 0
        fi
        echo "retry: '$1' failed (attempt ${attempt}/5); retrying in $((attempt * 10))s" >&2
        sleep $((attempt * 10))
    done
    echo "retry: '$1' failed after 5 attempts" >&2
    return 1
}

download_verified() {
    local url=$1 output=$2 expected_sha256=$3
    if [[ ! "$expected_sha256" =~ ^[0-9a-f]{64}$ ]]; then
        echo "download_verified: invalid SHA-256 for $url" >&2
        return 2
    fi
    retry curl --proto '=https' --proto-redir '=https' --tlsv1.2 \
        --location --fail --silent --show-error "$url" -o "$output"
    printf '%s  %s\n' "$expected_sha256" "$output" | sha256sum --check --strict -
}

# archive.ubuntu.com and security.ubuntu.com time out from the hosted runners now and then (2 of the 3 failed
# image builds on 2026-11-29/30). Three things make that survivable:
#  * Error-Mode=any turns an index that failed to download into an error. By default `apt-get update` only warns
#    and exits 0, the install then dies with "Unable to locate package", and retrying the install cannot help.
#  * update + install retry as one unit, with short fetch timeouts so a dead mirror fails an attempt in about a
#    minute and a longer back-off between attempts (7 minutes of waits in all instead of 2.5).
#  * from the second attempt the Ubuntu pockets come from azure.archive.ubuntu.com, the mirror the runners' own
#    images use. Packages stay signature-checked against the image's Ubuntu keys whichever mirror serves them.
APT_OPTS=(-o Acquire::Retries=1 -o Acquire::http::Timeout=15 -o Acquire::https::Timeout=15)

apt_update() {
    rm -rf /var/lib/apt/lists/*
    apt-get "${APT_OPTS[@]}" -o APT::Update::Error-Mode=any update
}

apt_use_fallback_mirror() {
    local f
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.sources /etc/apt/sources.list.d/*.list; do
        [[ -f "$f" ]] || continue
        sed -i -E 's#https?://(archive|security)\.ubuntu\.com/ubuntu#http://azure.archive.ubuntu.com/ubuntu#g' "$f"
    done
    echo "apt: switched the Ubuntu pockets to azure.archive.ubuntu.com" >&2
}

apt_install() {
    local attempt
    for attempt in 1 2 3 4 5 6; do
        if (( attempt == 2 )); then
            apt_use_fallback_mirror
        fi
        if apt_update && apt-get "${APT_OPTS[@]}" install -y --no-install-recommends "$@"; then
            rm -rf /var/lib/apt/lists/*
            return 0
        fi
        echo "apt_install: attempt ${attempt}/6 failed; retrying in $((attempt * 20))s" >&2
        sleep $((attempt * 20))
    done
    echo "apt_install: failed after 6 attempts" >&2
    return 1
}

install_toolchain() {
    : "${MINIFORGE_VERSION:?MINIFORGE_VERSION is required}"
    : "${MINIFORGE_SHA256:?MINIFORGE_SHA256 is required}"

    apt_install git curl ca-certificates build-essential

    download_verified \
        "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
        /tmp/miniforge.sh "$MINIFORGE_SHA256"
    bash /tmp/miniforge.sh -b -p "${CONDA_BASE}"
    rm /tmp/miniforge.sh
}

build_sglang() {
    # GPU_FREE_SETUP skips the nvidia-smi guard; STRICT_PATCHES turns any
    # patch skip into a hard failure (a fresh clone can only skip on a broken
    # chain); SGLANG_COMMIT pins the tag to an exact commit.
    GPU_FREE_SETUP=1 STRICT_PATCHES=1 \
        SGLANG_TAG="${SGLANG_TAG:?SGLANG_TAG is required}" \
        SGLANG_COMMIT="${SGLANG_COMMIT:?SGLANG_COMMIT is required}" \
        ./scripts/setup.sh
    # Compile-check every file the patch chain touches on the serving hot
    # path — a mis-applied hunk that still passed `git apply` dies here, not at
    # first boot.
    "${CONDA_BASE}/bin/conda" run -n "${ENV_NAME}" python -m py_compile \
        "${SGLANG_DIR}/python/sglang/kernels/ops/mamba/causal_conv1d_triton.py" \
        "${SGLANG_DIR}/python/sglang/kernels/ops/attention/fla/fused_recurrent.py" \
        "${SGLANG_DIR}/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py" \
        "${SGLANG_DIR}/python/sglang/kernels/ops/attention/decode_attention.py" \
        "${SGLANG_DIR}/python/sglang/kernels/ops/attention/extend_attention.py" \
        "${SGLANG_DIR}/python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py" \
        "${SGLANG_DIR}/python/sglang/srt/layers/moe/moe_runner/marlin.py" \
        "${SGLANG_DIR}/python/sglang/srt/configs/model_config.py" \
        "${SGLANG_DIR}/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py" \
        "${SGLANG_DIR}/python/sglang/srt/managers/mm_utils.py" \
        "${SGLANG_DIR}/python/sglang/srt/utils/hf_transformers/tokenizer.py" \
        "${SGLANG_DIR}/python/sglang/srt/utils/hf_transformers/common.py" \
        "${SGLANG_DIR}/python/sglang/srt/function_call/mistral_detector.py" \
        "${SGLANG_DIR}/python/sglang/srt/layers/attention/triton_backend.py" \
        "${SGLANG_DIR}/python/sglang/srt/server_args.py" \
        "${SGLANG_DIR}/python/sglang/srt/multimodal/processors/nano_nemotron_vl.py" \
        "${SGLANG_DIR}/python/sglang/srt/multimodal/processors/gemma4.py"
    # Patch-060 marker: the gemma4_unified config alias must be guarded on the
    # native transformers class or every gemma4_unified checkpoint crashes at
    # boot (v0.5.16-net-new).
    grep -q '\[3090 060\]' \
        "${SGLANG_DIR}/python/sglang/srt/utils/hf_transformers/common.py"
    # No Rust ext may have been BUILT (SGLANG_BUILD_RUST_EXTS=none in setup.sh;
    # the image ships no cargo/protoc, and none are needed on the HTTP path).
    if find "${SGLANG_DIR}/python/sglang" -name '_core*.so' | grep -q .; then
        echo "ERROR: a Rust extension module was built despite the opt-out" >&2
        exit 1
    fi
    "${CONDA_BASE}/bin/conda" run -n "${ENV_NAME}" python -c "import sglang; print(sglang.__version__)"
    "${CONDA_BASE}/bin/conda" clean -afy
    rm -rf "${SGLANG_DIR}/.git" "${REPO_DIR}/build"
    find "${REPO_DIR}" -type d -name __pycache__ -prune -exec rm -rf {} +
}

case "${1:-}" in
    install-toolchain)
        install_toolchain
        ;;
    build-sglang)
        build_sglang
        ;;
    install-runtime-packages)
        # the runtime stage's own apt step (bind-mounted there, not copied into the image)
        shift
        apt_install "$@"
        ;;
    *)
        echo "Usage: $0 {install-toolchain|build-sglang|install-runtime-packages <pkg>...}" >&2
        exit 64
        ;;
esac
