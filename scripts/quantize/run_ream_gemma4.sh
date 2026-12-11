#!/bin/bash
# REAM merge wrapper for Gemma 4 MoE models (gemma-4-26B-A4B: 30 layers, 128 experts, top-8).
#
# REAM merges experts (Samsung SAIL); REAP prunes them. See scripts/quantize/REAM.md.
#
# Upstream REAM knows the Qwen and GLM layouts only. ream-patches/002-gemma4-arch.patch adds
# ream/gemma4.py, an adapter for Gemma 4, where the MoE sits next to a dense MLP in every decoder
# layer:
#   layers.N.experts.gate_up_proj   [E, 2*I, H]   fused, like Qwen3.5
#   layers.N.experts.down_proj      [E, H, I]
#   layers.N.router.proj.weight     [E, H]        plus router.scale [H] and router.per_expert_scale [E]
#   layers.N.mlp.*                                the dense MLP, not an expert
#
# Differences from run_ream_qwen3moe.sh:
#   - No unfused-experts monkey-patch: the checkpoint keys already match the transformers class.
#   - No merge_vision_weights.py step afterwards: AutoModelForCausalLM loads model_type gemma4 as
#     Gemma4ForConditionalGeneration, so the vision tower is loaded and saved with the merged model.
#   - REAM ships no calibration batches for the Gemma tokenizer; `prepare-calibration` makes them.
#   - Checks before the model is loaded: calibration batches present, output paths absolute, room on
#     disk for what the merge writes.
#
# Usage:
#   # 1. Calibration batches, once per --calibration_data_size (CPU, about a minute):
#   ./scripts/quantize/run_ream_gemma4.sh prepare-calibration \
#       --model /data/models/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
#       --source-tokenizer <dir or hub id of a Qwen3 tokenizer> \
#       --calibration_data_size 1024
#   # 2. The merge. REAM computes on the first visible GPU and keeps the model in CPU RAM, so
#   #    Rule 1 applies (nothing else on that GPU). <out> needs room for the merged model (about
#   #    40 GB at 96 experts), <ckpt> for up to three checkpoints of the source size.
#   CUDA_VISIBLE_DEVICES=0 ./scripts/quantize/run_ream_gemma4.sh \
#       --model /data/models/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
#       --merge_size 96 --calibration_data_size 1024 \
#       --save_path <out>/gemma-4-26B-A4B-REAM-96-BF16 \
#       --checkpoint_dir <ckpt> --checkpoint_every 5
#   Other merge.py options (--group_size, --merging, --batch_size, --resume_from, ...) pass through.
#
#   GPU memory grows with --calibration_data_size N: the Merger holds three copies of the hidden
#   states (N x 512 x hidden_size) while it updates them, 8.3 GiB at N=1024 for the 26B model.
#   scripts/quantize/check_ream_gemma4_layout.py prints these sizes from the checkpoint headers.
#
# Env:
#   REAM_REPO   clone of https://github.com/SamsungSAILMontreal/ream at 84a3030 (default /tmp/ream_repo)
#   REAM_ENV    conda env with torch, transformers >= 5.5 (Gemma 4), scipy, datasets, psutil
#               (default ream-gemma4). The env the tests ran in:
#                 conda create -n ream-gemma4 python=3.12
#                 pip install torch==2.11.0 transformers==5.5.4 scipy==1.17.1 numpy==2.2.6 \
#                     datasets==4.6.0 safetensors==0.7.0 accelerate==1.13.0 psutil==7.2.2 tqdm==4.67.3
#   REAM_GEMMA4_FOLD_SCALE=0   average raw down_proj instead of per_expert_scale * down_proj
#   REAM_SKIP_DISK_CHECK=1     do not check free space at --save_path / --checkpoint_dir
#
# CPU-only test of this whole path: scripts/quantize/test_ream_gemma4_miniature.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REAM_REPO="${REAM_REPO:-/tmp/ream_repo}"
# scripts/common.sh (sourced below) sets SCRIPT_DIR to its own directory
CALIBRATION_HELPER="$SCRIPT_DIR/prepare_ream_gemma4_calibration.py"

if [[ ! -f "$REAM_REPO/merge.py" ]]; then
    echo "ERROR: REAM repo not found at $REAM_REPO" >&2
    echo "Override with REAM_REPO=<path> or clone first:" >&2
    echo "  git clone https://github.com/SamsungSAILMontreal/ream.git $REAM_REPO" >&2
    echo "  git -C $REAM_REPO checkout 84a3030" >&2
    exit 1
fi

# Apply REAM merger patches to the cloned repo (same loop as run_ream_qwen3moe.sh). Idempotent:
# a patch that is already applied is skipped. See ream-patches/README.md for the patch index.
if [[ -d "$REPO_DIR/ream-patches" ]] && ls "$REPO_DIR/ream-patches/"*.patch >/dev/null 2>&1; then
    pushd "$REAM_REPO" >/dev/null
    for _patch in "$REPO_DIR/ream-patches/"*.patch; do
        if git apply --check "$_patch" >/dev/null 2>&1; then
            git apply "$_patch" && echo "  [run_ream_gemma4] applied $(basename "$_patch")"
        else
            # --reverse --check passes iff the patch is already applied
            if git apply --reverse --check "$_patch" >/dev/null 2>&1; then
                echo "  [run_ream_gemma4] $(basename "$_patch") already applied (skipping)"
            else
                echo "  [run_ream_gemma4] WARN: $(basename "$_patch") fails to apply AND isn't already applied" >&2
            fi
        fi
    done
    popd >/dev/null
fi

# Unlike the Qwen path, nothing works here without patch 002, and a clone that was patched with an
# older version of it would run the old adapter: stop unless the tree holds exactly this repo's 002.
GEMMA4_PATCH="$REPO_DIR/ream-patches/002-gemma4-arch.patch"
if [[ ! -f "$REAM_REPO/ream/gemma4.py" ]] \
        || ! git -C "$REAM_REPO" apply --reverse --check "$GEMMA4_PATCH" >/dev/null 2>&1; then
    echo "ERROR: $REAM_REPO does not hold $GEMMA4_PATCH as it is now" >&2
    echo "(not applied, or the clone was patched with another version of it)." >&2
    echo "The patches apply to upstream commit 84a3030. Reset the clone and run again:" >&2
    echo "  git -C $REAM_REPO checkout 84a3030 -- . && rm -f $REAM_REPO/ream/gemma4.py" >&2
    exit 1
fi

# setup_nvidia_env is not called: it turns an empty CUDA_VISIBLE_DEVICES (a CPU-only run) into 0,1.
source "$REPO_DIR/scripts/common.sh"
activate_conda
REAM_ENV="${REAM_ENV:-ream-gemma4}"
conda activate "$REAM_ENV"
# the hidden states are concatenated into one large block per layer; same allocator setting as serving
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ "${1:-}" == "prepare-calibration" ]]; then
    shift
    exec python "$CALIBRATION_HELPER" --ream-repo "$REAM_REPO" "$@"
fi

# merge.py runs from the REAM repo (it loads data/*.pt by relative path). The bootstrap only
#   1. stubs vllm + lm_eval, which REAM's config.py imports for their version strings,
#   2. stops before the model is loaded if the merge could not finish: calibration batches for the
#      Gemma tokenizer missing, a relative output path (it would land inside the REAM clone), or
#      no room at --save_path / --checkpoint_dir (merge.py saves only after the last layer),
#   3. prints the device REAM will use.
cd "$REAM_REPO"
exec python - "$@" <<'PY'
import glob
import json
import os
import re
import shutil
import struct
import sys
import types

for _mod_name in ('vllm', 'lm_eval'):
    if _mod_name not in sys.modules:
        _mod = types.ModuleType(_mod_name)
        _mod.__version__ = 'stub-not-installed'
        sys.modules[_mod_name] = _mod


def _arg(name, default=None):
    for _i, _a in enumerate(sys.argv):
        if _a == name and _i + 1 < len(sys.argv):
            return sys.argv[_i + 1]
        if _a.startswith(name + '='):
            return _a.split('=', 1)[1]
    return default


def _checkpoint_bytes(model_dir, merge_size):
    """(size of the checkpoint, its size with merge_size experts per layer), from the safetensors headers."""
    total = merged = 0
    for path in glob.glob(os.path.join(model_dir, '*.safetensors')):
        with open(path, 'rb') as f:
            header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
        for key, entry in header.items():
            if key == '__metadata__':
                continue
            size = entry['data_offsets'][1] - entry['data_offsets'][0]
            total += size
            if re.search(r'\.(experts\.(gate_up_proj|down_proj)|router\.(proj\.weight|per_expert_scale))$', key):
                size = size * min(merge_size, entry['shape'][0]) // entry['shape'][0]
            merged += size
    return total, merged


def _preflight():
    problems = []
    size = _arg('--calibration_data_size', '3072')
    missing = [f for f in (f'data/{d}_b{size}_seq512_gemma4_seed42.pt'
                           for d in _arg('--dataset', 'c4+math+code').split('+')) if not os.path.exists(f)]
    if missing:
        problems.append(f'calibration batches missing in {os.getcwd()}: {missing}\n'
                        f'  create them with: run_ream_gemma4.sh prepare-calibration --model <gemma dir> '
                        f'--source-tokenizer <qwen3 tokenizer> --calibration_data_size {size}')
    relative = [f'{name} {_arg(name)}' for name in ('--save_path', '--checkpoint_dir', '--resume_from')
                if _arg(name) and not os.path.isabs(_arg(name))]
    if relative:
        problems.append(f'give absolute paths (merge.py runs inside {os.getcwd()}): {", ".join(relative)}')

    model, merge_size = _arg('--model'), _arg('--merge_size')
    if relative or os.environ.get('REAM_SKIP_DISK_CHECK') == '1' or not (
            model and merge_size and merge_size.isdigit() and os.path.isdir(model)):
        return problems
    total, merged = _checkpoint_bytes(model, int(merge_size))
    # The Merger keeps the last two checkpoints and writes the next one beside them; each is a whole
    # model, between the merged and the source size.
    wanted = {}  # filesystem -> [bytes, descriptions, existing directory on it]
    for path, need, what in ((_arg('--save_path'), merged, 'the merged model'),
                             (_arg('--checkpoint_dir'), 3 * total, 'three checkpoints')):
        if not path:
            continue
        while not os.path.exists(path):
            path = os.path.dirname(path)
        entry = wanted.setdefault(os.stat(path).st_dev, [0, [], path])
        entry[0] += need
        entry[1].append(f'{what} ({need / 1e9:.1f} GB)')
    for need, what, path in wanted.values():
        free = shutil.disk_usage(path).free
        line = f'{path}: {free / 1e9:.1f} GB free, up to {need / 1e9:.1f} GB needed for {" + ".join(what)}'
        print(f'[run_ream_gemma4] disk: {line}', flush=True)
        if free < 1.02 * need:
            problems.append(f'not enough room at {line} (REAM_SKIP_DISK_CHECK=1 skips this check)')
    return problems


if not {'-h', '--help'} & set(sys.argv):
    _problems = _preflight()
    if _problems:
        sys.exit('\n'.join(f'[run_ream_gemma4] ERROR: {p}' for p in _problems))

import torch

if torch.cuda.is_available():
    print(f'[run_ream_gemma4] REAM device: cuda:0 = {torch.cuda.get_device_name(0)} '
          f'({torch.cuda.device_count()} visible, CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}); '
          f'model device_map: {os.environ.get("REAM_DEVICE_MAP", "cpu")}', flush=True)
else:
    print('[run_ream_gemma4] REAM device: cpu (no CUDA device visible)', flush=True)

exec(compile(open('merge.py').read(), 'merge.py', 'exec'))
PY
