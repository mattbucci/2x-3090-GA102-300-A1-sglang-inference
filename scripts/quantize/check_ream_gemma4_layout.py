#!/usr/bin/env python3
"""Header-only check: does a Gemma 4 MoE checkpoint have the layout the REAM port assumes?

Reads config.json, the tokenizer files and the JSON header of every *.safetensors file (first 8
bytes: little-endian u64 header length, then that many bytes of JSON). No tensor data is read, so it
is safe on a host that is serving: about 1.2 GB of RAM (torch + transformers + the tokenizer), no GPU.

Checks, against ream-patches/002-gemma4-arch.patch (ream/gemma4.py):
  - the config fields the adapter reads, and the configurations it refuses;
  - per layer: fused experts [E, 2I, H] / [E, H, I], router.proj [E, H] without bias,
    router.scale [H], router.per_expert_scale [E], the dense MLP and the MoE norms;
  - nothing else is per-expert, one dtype throughout, no MTP head, vision tower present;
  - with transformers (Gemma 4) + accelerate importable: the stock class that
    AutoModelForCausalLM picks, built on the meta device from the real config (no memory), expects
    exactly the keys and shapes in the files, and the adapter taken from the patch accepts it;
  - config.json and generation_config.json come back from a load + save in this env with nothing
    changed but transformers_version (the env that merges may be older than the one that wrote the
    checkpoint), and every tokenizer / template / processor file is one the adapter carries over.

Also prints what a merge needs to plan for: the size of the merged checkpoint and an estimate of the
memory the Merger allocates on its device and in CPU RAM (--merge-size, --calibration-rows,
--batch-size).

    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" ~/miniforge3/envs/ream-gemma4/bin/python \\
        scripts/quantize/check_ream_gemma4_layout.py --merge-size 96 --calibration-rows 1024

Exit 0 = all checks pass.
"""

import argparse
import filecmp
import importlib.util
import json
import os
import re
import resource
import struct
import subprocess
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('HF_HUB_OFFLINE', '1')  # everything read here is a local directory

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATCH = os.path.join(REPO, 'ream-patches', '002-gemma4-arch.patch')
DEFAULT_MODEL = '/data/models/gemma-4-26B-A4B-it-qat-q4_0-unquantized'
DTYPE_BYTES = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8, 'I64': 8, 'I32': 4, 'U8': 1, 'BOOL': 1}

failures = []
counter = [0]


def check(name, ok, detail=''):
    counter[0] += 1
    print(f"[{counter[0]}] {'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        failures.append(f'[{counter[0]}] {name}')
    return ok


def read_headers(model_dir):
    """{tensor name: (shape, dtype, file)} from the safetensors headers, and the file sizes."""
    tensors, files = {}, {}
    for fname in sorted(os.listdir(model_dir)):
        if not fname.endswith('.safetensors'):
            continue
        path = os.path.join(model_dir, fname)
        with open(path, 'rb') as f:
            header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
        header.pop('__metadata__', None)
        files[fname] = (os.path.getsize(path), len(header))
        for name, entry in header.items():
            tensors[name] = (tuple(entry['shape']), entry['dtype'], fname)
    return tensors, files


def nbytes(tensors, pred):
    total = 0
    for name, (shape, dtype, _) in tensors.items():
        if pred(name):
            n = DTYPE_BYTES[dtype]
            for dim in shape:
                n *= dim
            total += n
    return total


def gib(n):
    return f'{n / 2 ** 30:.2f} GiB'


def json_diff(a, b, path=''):
    """Paths at which two parsed JSON documents differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            sub = f'{path}.{key}' if path else key
            out += json_diff(a[key], b[key], sub) if key in a and key in b else [sub]
        return out
    return [] if a == b else [path]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--merge-size', type=int, default=96, help='expert count to size a merge for')
    parser.add_argument('--calibration-rows', type=int, default=1024,
                        help="the merge's --calibration_data_size, for the memory estimate")
    parser.add_argument('--batch-size', type=int, default=8, help="the merge's --batch_size, for the memory estimate")
    args = parser.parse_args()

    with open(os.path.join(args.model, 'config.json')) as f:
        config = json.load(f)
    text = config.get('text_config', config)
    tensors, files = read_headers(args.model)
    print(f'{args.model}')
    for fname, (size, count) in files.items():
        print(f'  {fname}: {size:,} bytes, {count} tensors')

    E, K, I, H, L = (text['num_experts'], text['top_k_experts'], text['moe_intermediate_size'],
                     text['hidden_size'], text['num_hidden_layers'])
    D = text['intermediate_size']
    prefix = 'model.language_model.layers.' if 'text_config' in config else 'model.layers.'

    check('config: a Gemma 4 MoE model the adapter accepts',
          config.get('model_type') in ('gemma4', 'gemma4_text') and text.get('enable_moe_block') is True
          and not text.get('hidden_size_per_layer_input') and not text.get('num_kv_shared_layers')
          and len(text['layer_types']) == L and args.merge_size >= K,
          f"model_type {config.get('model_type')}, architectures {config.get('architectures')}, "
          f"enable_moe_block {text.get('enable_moe_block')}, hidden_size_per_layer_input "
          f"{text.get('hidden_size_per_layer_input')}, num_kv_shared_layers {text.get('num_kv_shared_layers')}")
    print(f"    layers {L}, num_experts {E}, top_k_experts {K}, moe_intermediate_size {I}, hidden_size {H}, "
          f"dense intermediate_size {D}, hidden_activation {text.get('hidden_activation')}, "
          f"sliding_window {text.get('sliding_window')}, layer types "
          f"{ {t: text['layer_types'].count(t) for t in sorted(set(text['layer_types']))} }")

    per_expert = {'experts.gate_up_proj': (E, 2 * I, H), 'experts.down_proj': (E, H, I),
                  'router.proj.weight': (E, H), 'router.per_expert_scale': (E,)}
    fixed = {'router.scale': (H,), 'mlp.gate_proj.weight': (D, H), 'mlp.up_proj.weight': (D, H),
             'mlp.down_proj.weight': (H, D), 'pre_feedforward_layernorm_2.weight': (H,),
             'post_feedforward_layernorm_1.weight': (H,), 'post_feedforward_layernorm_2.weight': (H,),
             'pre_feedforward_layernorm.weight': (H,), 'post_feedforward_layernorm.weight': (H,),
             'layer_scalar': (1,)}
    for label, want in (('fused experts, router.proj, router.per_expert_scale', per_expert),
                        ('router.scale, dense MLP, MoE norms, layer_scalar', fixed)):
        bad = [(f'{prefix}{i}.{name}', tensors.get(f'{prefix}{i}.{name}', (None,))[0])
               for i in range(L) for name, shape in want.items()
               if tensors.get(f'{prefix}{i}.{name}', (None,))[0] != shape]
        check(f'all {L} layers: {label}', not bad,
              ', '.join(f'{n} {list(s)}' for n, s in want.items()) + (f' BAD: {bad[:4]}' if bad else ''))

    layer_keys = [k for k in tensors if k.startswith(prefix)]
    expected_per_expert = {f'{prefix}{i}.{name}' for i in range(L) for name in per_expert}
    stray = [k for k in layer_keys if k not in expected_per_expert
             and (re.search(r'\.(experts|router)\.', k) and not k.endswith('router.scale')
                  or re.search(r'\.mlp\.(experts|gate)\.', k))]
    layer_idx = {int(k[len(prefix):].split('.')[0]) for k in layer_keys}
    check('no other router/experts tensor: no per-expert (unfused) keys, no router bias, no Qwen-style mlp.experts',
          not stray and layer_idx == set(range(L)), f'{len(layer_keys)} tensors in {len(layer_idx)} layers'
          + (f' STRAY: {stray[:4]}' if stray else ''))

    dtypes = sorted({dtype for _, dtype, _ in tensors.values()})
    check("one dtype throughout (merge.py loads with torch_dtype='auto' and saves in that dtype)",
          len(dtypes) == 1, f"{dtypes}, config dtype {config.get('dtype', text.get('dtype'))}")

    vision = [k for k in tensors if k.startswith('model.vision_tower.')]
    audio = [k for k in tensors if 'audio' in k]
    mtp = [k for k in tensors if 'mtp' in k.lower()]
    check('no MTP head, lm_head tied (not stored), vision tower and projector present',
          not mtp and 'lm_head.weight' not in tensors and len(vision) > 0
          and 'model.embed_vision.embedding_projection.weight' in tensors
          and (len(audio) > 0) == (config.get('audio_config') is not None),
          f"{len(vision)} vision tower tensors, embed_vision.embedding_projection "
          f"{list(tensors.get('model.embed_vision.embedding_projection.weight', (None,))[0] or [])}, "
          f"{len(audio)} audio tensors (audio_config {'set' if config.get('audio_config') else 'null'}), "
          f'{len(mtp)} mtp tensors')

    # ---- the stock class and the adapter from the patch, without loading anything -----------------
    try:
        import torch
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
        import transformers.models.gemma4  # noqa: F401
        have_tx = True
    except Exception as exc:  # plain python, or a transformers without Gemma 4
        have_tx = False
        print(f'[-] SKIP  stock-class and adapter checks: {type(exc).__name__}: {exc}')
    if have_tx:
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(args.model))
        expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        tied = [k for k in getattr(model, '_tied_weights_keys', None) or {} if k not in tensors]
        for key in tied:
            expected.pop(key, None)
        on_disk = {k: shape for k, (shape, _, _) in tensors.items()}
        missing, extra = sorted(set(expected) - set(on_disk)), sorted(set(on_disk) - set(expected))
        wrong = sorted(k for k in set(expected) & set(on_disk) if expected[k] != on_disk[k])
        check(f'{type(model).__name__} (what AutoModelForCausalLM builds) expects exactly the keys and shapes on disk',
              not (missing or extra or wrong) and all(p.device.type == 'meta' for p in model.parameters()),
              f'{len(on_disk)} tensors, tied and not stored: {tied}'
              + (f' MISSING {missing[:3]} EXTRA {extra[:3]} WRONG SHAPE {wrong[:3]}' if missing or extra or wrong else ''))

        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(['git', 'apply', '--include=ream/gemma4.py', PATCH], cwd=tmp, check=True)
            spec = importlib.util.spec_from_file_location('ream_gemma4_from_patch', os.path.join(tmp, 'ream', 'gemma4.py'))
            ream_gemma4 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ream_gemma4)
        adapter = ream_gemma4.Gemma4MergeModel(model, merge_size=args.merge_size)
        text_model = ream_gemma4.text_model(model)
        layers_name = next(n for n, m in model.named_modules() if m is text_model.layers)
        resume_keys = [f'{layers_name}.{i}.{mod}.{name}' for i in range(L) for mod, name in ream_gemma4.EXPERT_TENSORS]
        views = [layer.mlp for layer in adapter.model.layers]
        ok = (ream_gemma4.is_gemma4(model) and len(views) == L and adapter.config.num_experts == E
              and adapter.config.num_experts_per_tok == K
              and all(v.top_k == K and v.num_experts == E and tuple(v.gate.weight.shape) == (E, H)
                      and v.gate.bias is None and tuple(v.experts.gate_up_proj.shape) == (E, 2 * I, H)
                      and tuple(v.experts.down_proj.shape) == (E, H, I) and v.experts.intermediate_dim == I
                      for v in views)
              and all(k in tensors for k in resume_keys))
        check('adapter from ream-patches/002 accepts this architecture: gate / experts / top-k views per layer, '
              'and the tensor names it reads back on resume exist on disk', ok,
              f'{L} layers, gate {tuple(views[0].gate.weight.shape)}, experts.gate_up_proj '
              f'{tuple(views[0].experts.gate_up_proj.shape)}, down_proj {tuple(views[0].experts.down_proj.shape)}, '
              f'act_fn {type(views[0].experts.act_fn).__name__}, {len(resume_keys)} names under {layers_name}')

        # ---- the files next to the weights: what this env's transformers writes back ---------------
        import transformers
        from transformers import AutoTokenizer, GenerationConfig
        rewritten = ('config.json', 'generation_config.json')
        with tempfile.TemporaryDirectory() as tmp:
            AutoConfig.from_pretrained(args.model).save_pretrained(tmp)
            if os.path.isfile(os.path.join(args.model, 'generation_config.json')):
                GenerationConfig.from_pretrained(args.model).save_pretrained(tmp)
            changed = {}
            for name in rewritten:
                if os.path.isfile(os.path.join(tmp, name)):
                    with open(os.path.join(args.model, name)) as f1, open(os.path.join(tmp, name)) as f2:
                        changed[name] = json_diff(json.load(f1), json.load(f2))
            AutoTokenizer.from_pretrained(args.model).save_pretrained(tmp)
            carried = [n for n in ream_gemma4.SIDECAR_FILES if os.path.isfile(os.path.join(args.model, n))]
            reserialised = [n for n in carried if os.path.isfile(os.path.join(tmp, n))
                            and not filecmp.cmp(os.path.join(args.model, n), os.path.join(tmp, n), shallow=False)]
        handled = set(ream_gemma4.SIDECAR_FILES) | set(rewritten) | {'model.safetensors.index.json'}
        left_behind = sorted(n for n in os.listdir(args.model) if os.path.isfile(os.path.join(args.model, n))
                             and n.rsplit('.', 1)[-1] in ('json', 'jinja', 'model', 'txt') and n not in handled)
        check(f'config.json and generation_config.json: a load + save with transformers {transformers.__version__} '
              'changes nothing but transformers_version; no tokenizer / template / processor file is left behind',
              all(set(paths) <= {'transformers_version'} for paths in changed.values()) and not left_behind,
              f'changed {changed}; the adapter takes from the source: {carried}'
              + (f' LEFT BEHIND: {left_behind}' if left_behind else ''))
        print(f'    tokenizer.save_pretrained alone would have changed: {reserialised or "nothing"}')

    # ---- sizes ------------------------------------------------------------------------------------
    total = nbytes(tensors, lambda k: True)
    experts = nbytes(tensors, lambda k: k in expected_per_expert)
    one_layer_experts = experts // L
    vision_bytes = nbytes(tensors, lambda k: 'vision' in k)
    bpe = DTYPE_BYTES[dtypes[0]]
    merged_total = total - experts + experts * args.merge_size // E
    print('\nSizes (from the headers):')
    print(f'  checkpoint                       {gib(total)}  ({len(tensors)} tensors)')
    print(f'  router + experts, all layers     {gib(experts)}  ({gib(one_layer_experts)} per layer, {E} experts)')
    print(f"  everything else                  {gib(total - experts)}  (embeddings "
          f"{gib(nbytes(tensors, lambda k: 'embed_tokens' in k))}, vision {gib(vision_bytes)}, "
          f"dense MLP + attention + norms "
          f"{gib(nbytes(tensors, lambda k: k.startswith(prefix) and k not in expected_per_expert))})")
    print(f'  merged to {args.merge_size} experts             {gib(merged_total)}  '
          f'({100 * (1 - merged_total / total):.1f} % smaller)')

    # ---- what a merge allocates: read off the Merger's code (84a3030 + patch 001), not measured ----
    layer = nbytes(tensors, lambda k: k.startswith(prefix + '0.'))
    merged_layer = layer - one_layer_experts + one_layer_experts * args.merge_size // E

    def device_peaks(rows):
        hidden = rows * 512 * H * bpe  # the hidden states of every calibration token stay on the device
        return (hidden,
                hidden + layer + E * args.batch_size * 512 * H * bpe,  # every expert's output for one chunk
                hidden + 4 * one_layer_experts + E * H * I * bpe,      # live experts, the Merger's working copy,
                                                                       # two deep copies in _merge, raw down_proj
                3 * hidden + merged_layer)                             # old, new chunks, concatenated

    hidden, stats, merge, update = device_peaks(args.calibration_rows)
    samples = E * 1024 * 32 * I * bpe                   # sampled expert activations, kept as a list and concatenated
    align = 2 * samples + samples * 4 // bpe            # ... plus a float32 copy while a group is aligned
    pca = 2 * samples + 4 * E * I * 3 * H * 4           # ... or four float32 copies of the expert weight matrix
    print(f'\nMemory of a merge to {args.merge_size} experts with --calibration_data_size {args.calibration_rows} '
          f'--batch_size {args.batch_size} (estimated from the Merger\'s code, not measured):')
    print(f'  REAM device (first visible GPU)')
    print(f'    hidden states, one copy        {gib(hidden)}')
    print(f'    statistics pass                {gib(stats)}  hidden states + the layer + all expert outputs of a chunk')
    print(f'    merging a layer                {gib(merge)}  hidden states + four copies of the layer\'s experts')
    print(f'    updating the hidden states     {gib(update)}  three copies of the hidden states + the merged layer')
    print('    largest of these for other sizes: '
          + ', '.join(f'{n} rows {gib(max(device_peaks(n)))}' for n in (1024, 1536, 2048, 3072)))
    print(f'  CPU RAM')
    print(f'    REAM buffers                   {gib(max(align, pca))}  sampled activations twice, plus a float32 copy '
          f'({gib(align)}) or the weight PCA ({gib(pca)})')
    print(f'    merged layers and embeddings   {gib(merged_total - vision_bytes)}  by the last layer; they come back '
          f'from the device as anonymous memory')
    print(f'    source checkpoint              {gib(total)}  file-mapped by the loader (page cache, can be evicted)')

    print(f'\n{counter[0]} checks, {len(failures)} failed; peak RSS '
          f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB (headers, config and tokenizer only)')
    if failures:
        print('FAILED: ' + '; '.join(failures))
        sys.exit(1)
    print('ALL PASS: checkpoint layout matches what the Gemma 4 REAM port assumes')


if __name__ == '__main__':
    main()
