#!/usr/bin/env python3
"""Miniature end-to-end test of the Gemma 4 REAM port (ream-patches/002-gemma4-arch.patch).

CPU only (every process it starts gets CUDA_VISIBLE_DEVICES=""), about a minute, 1.5 GB of RAM.

  1. Builds a tiny random Gemma 4 MoE model (4 layers, 8 experts, top-2, vision tower) from the real
     gemma-4-26B-A4B config, with non-trivial router.scale / per_expert_scale / layer_scalar.
  2. Clones REAM at the pinned commit and merges 8 -> 6 experts per layer with
     scripts/quantize/run_ream_gemma4.sh, which applies ream-patches/*.patch to the clone.
  3. Checks the merged checkpoint against the source tensors and the merge report, the adapter
     against the stock forward pass, groups of more than two experts (two merges in this process
     that record the Merger's permutations), resume from a mid-merge checkpoint, the
     REAM_GEMMA4_FOLD_SCALE=0 mode, the wrapper's pre-load checks and its prepare-calibration
     step, and that a tiny Qwen3 MoE merge is bit-identical with and without patch 002.

Run it with the python of the REAM env (it imports the patched REAM code in-process):
    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \\
        ~/miniforge3/envs/ream-gemma4/bin/python scripts/quantize/test_ream_gemma4_miniature.py

Exit 0 = all checks pass.
"""

import argparse
import copy
import filecmp
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # before torch: this test never touches a GPU

import numpy as np
import torch
from safetensors.torch import load_file

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WRAPPER = os.path.join(REPO, 'scripts', 'quantize', 'run_ream_gemma4.sh')
PATCHES = sorted(os.path.join(REPO, 'ream-patches', f) for f in os.listdir(os.path.join(REPO, 'ream-patches'))
                 if f.endswith('.patch'))
REAM_COMMIT = '84a3030'
REAL_MODEL = '/data/models/gemma-4-26B-A4B-it-qat-q4_0-unquantized'
MARKER = '.ream-gemma4-miniature'

LAYERS, EXPERTS, MERGE_SIZE, TOP_K, HIDDEN, MOE_DIM, VOCAB = 4, 8, 6, 2, 64, 16, 512
MULTI_MERGE_SIZE = 4  # the in-process merges that make groups of more than two experts
CAL_ROWS, SEQ_LEN = 16, 512  # the Merger's sequence length is fixed at 512
EXPERT_TENSORS = ('experts.gate_up_proj', 'experts.down_proj', 'router.proj.weight', 'router.per_expert_scale')
LAYER_PREFIX = 'model.language_model.layers.'
MERGE_ARGS = ['--merge_size', str(MERGE_SIZE), '--group_size', '2', '--batch_size', '4',
              '--calibration_data_size', str(CAL_ROWS)]
QWEN_BOOTSTRAP = """
import sys, types
#PRELUDE
for name in ('vllm', 'lm_eval'):
    mod = types.ModuleType(name)
    mod.__version__ = 'stub'
    sys.modules[name] = mod
exec(compile(open('merge.py').read(), 'merge.py', 'exec'))
"""

failures = []
counter = [0]


def check(name, ok, detail=''):
    counter[0] += 1
    print(f"[{counter[0]}] {'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        failures.append(f'[{counter[0]}] {name}')
    return ok


def child_env(**extra):
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false')
    env.setdefault('OMP_NUM_THREADS', '4')
    env.pop('REAM_GEMMA4_FOLD_SCALE', None)
    env.update(extra)
    return env


def run(cmd, log, cwd=None, env=None):
    """Runs a command, keeps its output in `log`, and stops the test if it fails."""
    proc = subprocess.run(cmd, cwd=cwd, env=env or child_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)
    with open(log, 'w') as f:
        f.write(proc.stdout)
    if proc.returncode != 0:
        print(proc.stdout[-6000:])
        sys.exit(f'FAIL: {" ".join(cmd[:3])} ... exited {proc.returncode} (log: {log})')
    return proc.stdout


def clone_ream(src, dst, patches):
    run(['git', 'clone', '-q', src, dst], dst + '.clone.log')
    run(['git', '-C', dst, 'checkout', '-q', REAM_COMMIT], dst + '.checkout.log')
    for patch in patches:
        run(['git', '-C', dst, 'apply', patch], dst + '.apply.log')


def write_calibration(clone, sfx, seed):
    """Random token sequences in the files the Merger loads; the first rows are padded on the right."""
    gen = torch.Generator().manual_seed(seed)
    for n, dataset in enumerate(('c4', 'math', 'code')):
        ids = torch.randint(3, VOCAB, (CAL_ROWS, SEQ_LEN), generator=gen)
        ids[:, 0] = 2  # <bos>
        mask = torch.ones_like(ids)
        for row in range(CAL_ROWS // 2):
            length = SEQ_LEN - 1 - 7 * row - n
            ids[row, length:] = 0
            mask[row, length:] = 0
        torch.save({'input_ids': ids, 'attention_mask': mask},
                   os.path.join(clone, 'data', f'{dataset}_b{CAL_ROWS}_seq{SEQ_LEN}_{sfx}_seed42.pt'))


def build_tiny_gemma4(real_dir, out_dir):
    """The real 26B config shrunk to 4 layers / 8 experts; same module tree and tensor names."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    with open(os.path.join(real_dir, 'config.json')) as f:
        cfg = json.load(f)
    cfg['text_config'].update(
        hidden_size=HIDDEN, intermediate_size=48, moe_intermediate_size=MOE_DIM, num_experts=EXPERTS,
        top_k_experts=TOP_K, num_hidden_layers=LAYERS,
        layer_types=['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'],
        num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16,
        global_head_dim=32, vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB, sliding_window=16,
        max_position_embeddings=1024)
    cfg['vision_config'].update(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, head_dim=8, global_head_dim=8, position_embedding_size=64, patch_size=4)
    config = Gemma4Config(**{k: v for k, v in cfg.items()
                             if k not in ('architectures', 'model_type', 'transformers_version')})
    torch.manual_seed(0)
    # all bf16 like the real checkpoint (a fresh model has an fp32 vision projector; merge.py loads
    # with torch_dtype='auto' and would save it as bf16)
    model = Gemma4ForConditionalGeneration(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        for layer in model.model.language_model.layers:
            # random init leaves these at 1, which would hide mistakes in how they are handled
            layer.router.per_expert_scale.uniform_(0.5, 2.0)
            layer.router.scale.uniform_(0.5, 1.5)
            layer.layer_scalar.uniform_(0.8, 1.2)
            layer.router.proj.weight.mul_(40.0)  # routing that actually prefers some experts
            layer.experts.down_proj.mul_(4.0)
        model.model.language_model.layers[1].router.per_expert_scale[3] = -0.75  # a negative scale is legal
    model.save_pretrained(out_dir, safe_serialization=True)
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'processor_config.json'):
        shutil.copy2(os.path.join(real_dir, name), os.path.join(out_dir, name))
    return config


def build_tiny_qwen3(tokenizer_dir, out_dir):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    config = Qwen3MoeConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=1024, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
        moe_intermediate_size=MOE_DIM, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True,
        pad_token_id=0, bos_token_id=2, eos_token_id=1)
    torch.manual_seed(1)
    model = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate.weight.normal_(0.0, 0.5)
    model.save_pretrained(out_dir, safe_serialization=True)
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        shutil.copy2(os.path.join(tokenizer_dir, name), os.path.join(out_dir, name))


def load_dir(path):
    tensors = {}
    for name in sorted(os.listdir(path)):
        if name.endswith('.safetensors'):
            tensors.update(load_file(os.path.join(path, name)))
    return tensors


def load_stock(path):
    from transformers import AutoModelForCausalLM
    model, info = AutoModelForCausalLM.from_pretrained(path, dtype='auto', device_map='cpu',
                                                       output_loading_info=True)
    problems = {k: sorted(v) if not isinstance(v, dict) else v for k, v in info.items() if v}
    return model.eval(), problems


def check_expert_rows(src, mrg, report, fold, perms=None):
    """
    Compares every router/experts tensor of a merged checkpoint with what REAM defines, replaying the
    Merger's arithmetic on the source tensors: kept router rows and scales are the source rows,
    experts kept alone are the source experts, and a merged group is
    w0 * dominant + w1 * other1[perm1] + ... (rounded to the model dtype after every term) with
    w = saliency / sum and ONE hidden-neuron permutation per member for gate rows, up rows and down
    columns (on per_expert_scale * down_proj when `fold`).
    `perms`: the permutations the Merger computed, in the order it computed them. Without them only
    pairs can be replayed (the permutation of a pair is recovered from the merged gate rows).
    """
    out = {'router': True, 'scale': True, 'unmerged': True, 'merged': True, 'pairs': 0, 'singles': 0,
           'sizes': {}, 'top_saliency': True, 'max_err': 0.0}
    perms = None if perms is None else list(perms)
    for rec in report['layers']:
        p = f"{LAYER_PREFIX}{rec['layer']}."
        keep, sal = rec['experts_to_keep'], np.asarray(rec['saliency'], dtype=np.float32)
        gu, down = src[p + 'experts.gate_up_proj'], src[p + 'experts.down_proj']
        scale, dtype = src[p + 'router.per_expert_scale'], down.dtype
        m_gu, m_down = mrg[p + 'experts.gate_up_proj'], mrg[p + 'experts.down_proj']
        out['top_saliency'] &= keep == sorted(np.argsort(sal)[::-1][:len(keep)].tolist())
        out['router'] &= torch.equal(mrg[p + 'router.proj.weight'], src[p + 'router.proj.weight'][keep])
        out['scale'] &= torch.equal(mrg[p + 'router.per_expert_scale'], scale[keep])
        base_down = (down.float() * scale.float().view(-1, 1, 1)).to(dtype) if fold else down

        for group in rec['groups']:
            row, c = keep.index(group[0]), group[0]
            if len(group) == 1:
                out['singles'] += 1
                out['unmerged'] &= torch.equal(m_gu[row], gu[c]) and torch.equal(m_down[row], down[c])
                continue
            w = sal[group] / sal[group].sum()
            want_gu = (gu[c].float() * float(w[0])).to(dtype)  # Merger._merge
            want_down = (base_down[c].float() * float(w[0])).to(dtype)
            if perms is None:
                assert len(group) == 2, f'without recorded permutations the test merges pairs, got group {group}'
                rest = (m_gu[row][:MOE_DIM].float() - want_gu[:MOE_DIM].float()) / float(w[1])
                group_perms = [torch.cdist(rest, gu[group[1]][:MOE_DIM].float()).argmin(dim=1)]
            else:
                group_perms, perms = perms[:len(group) - 1], perms[len(group) - 1:]
            if len(group_perms) != len(group) - 1 or any(sorted(perm.tolist()) != list(range(MOE_DIM))
                                                         for perm in group_perms):
                out['merged'] = False
                continue
            for n, (j, perm) in enumerate(zip(group[1:], group_perms)):
                aligned_gu = torch.cat([gu[j][:MOE_DIM][perm], gu[j][MOE_DIM:][perm]])
                want_gu = (want_gu.float() + float(w[n + 1]) * aligned_gu.float()).to(dtype)
                want_down = (want_down.float() + float(w[n + 1]) * base_down[j][:, perm].float()).to(dtype)
            if fold:
                want_down = (want_down.float() / scale[c].float()).to(dtype)
            out['pairs'] += len(group) == 2
            out['sizes'][len(group)] = out['sizes'].get(len(group), 0) + 1
            out['merged'] &= torch.equal(m_gu[row], want_gu) and torch.equal(m_down[row], want_down)
            out['max_err'] = max(out['max_err'], (m_gu[row].float() - want_gu.float()).abs().max().item(),
                                 (m_down[row].float() - want_down.float()).abs().max().item())
    out['merged'] &= not perms  # every recorded permutation was used
    return out


def merge_in_process(clone, model, merge_size, group_size):
    """
    Runs the patched Merger on `model` in this process (cwd = the clone, for its data/ files) and
    records the permutation of every expert it aligns.
    :return: (merged model, merge report, permutations in the order they were computed, log)
    """
    import contextlib
    import io

    import ream.gemma4 as ream_gemma4
    import ream.merger as ream_merger

    perms, solver, cwd, log = [], ream_merger.linear_sum_assignment, os.getcwd(), io.StringIO()

    def recording_solver(cost):
        rows, cols = solver(cost)
        perms.append(torch.as_tensor(cols))
        return rows, cols

    ream_merger.linear_sum_assignment = recording_solver
    os.chdir(clone)
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            adapter = ream_gemma4.Gemma4MergeModel(model, merge_size=merge_size)
            ream_merger.Merger(adapter, merge_size=merge_size, group_size=group_size, batch_size=4,
                               tokenizer_name=ream_gemma4.TOKENIZER_NAME, calibration_data_size=CAL_ROWS,
                               verbose=False).fit()
            merged = adapter.unwrap()
    except Exception:
        print(log.getvalue()[-6000:])
        raise
    finally:
        os.chdir(cwd)
        ream_merger.linear_sum_assignment = solver
    return merged, adapter.report, perms, log.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workdir', help='scratch directory (default: a temp dir, removed afterwards)')
    parser.add_argument('--keep', action='store_true', help='keep the scratch directory')
    parser.add_argument('--real-config', default=REAL_MODEL,
                        help='Gemma 4 26B directory: config.json, tokenizer and processor files are read, no weights')
    parser.add_argument('--ream-src', default='/data/ream-repo' if os.path.isdir('/data/ream-repo')
                        else 'https://github.com/SamsungSAILMontreal/ream.git')
    parser.add_argument('--qwen-tokenizer', default='/data/models/Qwen3-30B-Instruct-2507-REAM-AWQ',
                        help='directory with a Qwen3 tokenizer, for the prepare-calibration check (skipped if absent)')
    parser.add_argument('--skip-qwen-regression', action='store_true')
    args = parser.parse_args()
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))

    if args.workdir:
        work = os.path.abspath(args.workdir)
        if os.path.isdir(work) and os.listdir(work):
            if not os.path.exists(os.path.join(work, MARKER)):
                sys.exit(f'{work} is not empty and was not created by this test')
            shutil.rmtree(work)
        os.makedirs(work, exist_ok=True)
    else:
        work = tempfile.mkdtemp(prefix='ream-gemma4-miniature-')
    open(os.path.join(work, MARKER), 'w').close()
    print(f'workdir {work}; REAM {args.ream_src} @ {REAM_COMMIT}; torch {torch.__version__}', flush=True)

    # ---- tiny source model, REAM clone, calibration batches -------------------------------------
    src_dir, clone = os.path.join(work, 'tiny-gemma4'), os.path.join(work, 'ream')
    config = build_tiny_gemma4(args.real_config, src_dir)
    src = load_dir(src_dir)
    clone_ream(args.ream_src, clone, [])  # the wrapper applies the patches
    write_calibration(clone, 'gemma4', seed=0)

    # ---- the merge, through the wrapper ---------------------------------------------------------
    merged_dir, ckpt_dir = os.path.join(work, 'merged'), os.path.join(work, 'ckpt')
    log = run(['bash', WRAPPER, '--model', src_dir, '--save_path', merged_dir, '--checkpoint_dir', ckpt_dir,
               '--checkpoint_every', '1'] + MERGE_ARGS, os.path.join(work, 'merge.log'),
              env=child_env(REAM_REPO=clone))
    applied = [os.path.basename(p) for p in PATCHES if f'applied {os.path.basename(p)}' in log]
    check('wrapper applied every patch to a fresh clone and the merge ran',
          len(applied) == len(PATCHES) and 'WARN' not in log and 'REAM device: cpu' in log
          and os.access(WRAPPER, os.X_OK), f'{applied}')

    # what the wrapper must stop on before the model is loaded (merge.py would fail after the merge, or late)
    proc = subprocess.run(['bash', WRAPPER, '--model', src_dir, '--save_path', 'merged-relative', '--merge_size',
                           str(MERGE_SIZE), '--calibration_data_size', '999'], env=child_env(REAM_REPO=clone),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stopped = [what for what, text in (('calibration batches missing', 'calibration batches missing'),
                                       ('relative --save_path', 'give absolute paths')) if text in proc.stdout]
    adapter_file = os.path.join(clone, 'ream', 'gemma4.py')
    with open(adapter_file) as f:
        adapter_source = f.read()
    with open(adapter_file, 'a') as f:
        f.write('# a clone patched with another version of 002\n')
    stale = subprocess.run(['bash', WRAPPER, '--model', src_dir, '--save_path', os.path.join(work, 'merged-stale')]
                           + MERGE_ARGS, env=child_env(REAM_REPO=clone), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    with open(adapter_file, 'w') as f:
        f.write(adapter_source)
    if stale.returncode != 0 and 'does not hold' in stale.stdout:
        stopped.append('clone patched with another version of 002')
    check('wrapper stops before loading the model', proc.returncode != 0 and len(stopped) == 3
          and 'Number of parameters' not in proc.stdout + stale.stdout
          and not os.path.exists(os.path.join(clone, 'merged-relative'))
          and not os.path.exists(os.path.join(work, 'merged-stale')), f'{stopped}')

    # calibration batches for the Gemma tokenizer, made from the Qwen3 batches REAM ships
    if not os.path.isdir(args.qwen_tokenizer):
        print(f'[-] SKIP  prepare-calibration: no Qwen3 tokenizer at {args.qwen_tokenizer} (--qwen-tokenizer)')
    else:
        from transformers import AutoTokenizer
        rows = 24
        run(['bash', WRAPPER, 'prepare-calibration', '--model', src_dir, '--source-tokenizer', args.qwen_tokenizer,
             '--calibration_data_size', str(rows), '--datasets', 'math'], os.path.join(work, 'calibration.log'),
            env=child_env(REAM_REPO=clone))
        gemma_tok, qwen_tok = AutoTokenizer.from_pretrained(src_dir), AutoTokenizer.from_pretrained(args.qwen_tokenizer)
        batch = torch.load(os.path.join(clone, 'data', f'math_b{rows}_seq{SEQ_LEN}_gemma4_seed42.pt'))
        shipped = torch.load(os.path.join(clone, 'data', f'math_b3072_seq{SEQ_LEN}_qwen3_seed42.pt'))
        cal_ids, cal_mask = batch['input_ids'], batch['attention_mask']
        real = cal_mask.sum(1)
        texts = qwen_tok.batch_decode([shipped['input_ids'][r][shipped['attention_mask'][r].bool()].tolist()
                                       for r in range(256)], skip_special_tokens=True)
        decoded = gemma_tok.batch_decode([cal_ids[r][1:real[r]].tolist() for r in range(cal_ids.shape[0])])
        same_text = sum(any(text.startswith(d) for text in texts) for d in decoded)
        check("prepare-calibration: the Gemma batches hold the text of REAM's Qwen3 batches, <bos> first, padded on "
              'the right', tuple(cal_ids.shape) == (rows, SEQ_LEN) and cal_ids.dtype == torch.long
              and bool((cal_ids[:, 0] == gemma_tok.bos_token_id).all())
              and torch.equal(cal_mask, (torch.arange(SEQ_LEN)[None] < real[:, None]).long())
              and bool((cal_ids[cal_mask == 0] == gemma_tok.pad_token_id).all())
              and int(real.min()) >= int(0.9 * SEQ_LEN) and int((real < SEQ_LEN).sum()) > 0 and same_text == rows,
              f'{tuple(cal_ids.shape)}, {int(real.min())}..{int(real.max())} real tokens per row, '
              f'{int((real < SEQ_LEN).sum())} rows padded, {same_text} rows decode to the start of a shipped row')

    with open(os.path.join(merged_dir, 'ream_merge_report.json')) as f:
        report = json.load(f)
    mrg = load_dir(merged_dir)

    model, problems = load_stock(merged_dir)
    text_cfg = model.config.text_config
    check('merged checkpoint loads with the stock class, nothing missing / unexpected / mismatched',
          type(model).__name__ == 'Gemma4ForConditionalGeneration' and not problems,
          f'{type(model).__name__} {problems or ""}')
    check('config reports the new expert count',
          text_cfg.num_experts == MERGE_SIZE and text_cfg.top_k_experts == TOP_K
          and model.config.merge_args['merge_size'] == MERGE_SIZE,
          f'text_config.num_experts {config.text_config.num_experts} -> {text_cfg.num_experts}, '
          f'top_k_experts {text_cfg.top_k_experts}')

    gen = torch.Generator().manual_seed(7)
    ids = torch.randint(3, VOCAB, (4, 96), generator=gen)
    ids[:, 0] = 2
    mask = torch.ones_like(ids)
    ids[2, 80:], mask[2, 80:], ids[3, 50:], mask[3, 50:] = 0, 0, 0, 0
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
    check('forward pass of the merged model is finite', bool(torch.isfinite(logits).all()),
          f'logits {tuple(logits.shape)} {logits.dtype}')

    expert_keys = {f'{LAYER_PREFIX}{i}.{name}' for i in range(LAYERS) for name in EXPERT_TENSORS}
    other = sorted(set(src) - expert_keys)
    differing = [k for k in other if k not in mrg or mrg[k].dtype != src[k].dtype or not torch.equal(mrg[k], src[k])]
    groups = {'vision tower + projector': sum('vision' in k for k in other),
              'dense mlp': sum('.mlp.' in k for k in other), 'attention': sum('self_attn' in k for k in other),
              'router.scale': sum(k.endswith('router.scale') for k in other),
              'embeddings': sum('embed_tokens' in k for k in other)}
    check('key set unchanged and every non-MoE tensor is bit-identical to the source',
          set(mrg) == set(src) and not differing and groups['vision tower + projector'] > 0,
          f'{len(other)} tensors, of which {groups}{" DIFFER: " + str(differing[:5]) if differing else ""}')

    want = {'experts.gate_up_proj': (MERGE_SIZE, 2 * MOE_DIM, HIDDEN), 'experts.down_proj': (MERGE_SIZE, HIDDEN, MOE_DIM),
            'router.proj.weight': (MERGE_SIZE, HIDDEN), 'router.per_expert_scale': (MERGE_SIZE,)}
    bad = [k for i in range(LAYERS) for name, shape in want.items()
           for k in [f'{LAYER_PREFIX}{i}.{name}'] if tuple(mrg[k].shape) != shape or mrg[k].dtype != src[k].dtype]
    check('merged router/experts tensors have the expected shapes in every layer', not bad,
          f'{ {k: v for k, v in want.items()} }{" BAD: " + str(bad) if bad else ""}')

    rows = check_expert_rows(src, mrg, report, fold=True)
    check('report covers every layer; kept experts are the most salient ones',
          [r['layer'] for r in report['layers']] == list(range(LAYERS)) and rows['top_saliency']
          and report['fold_per_expert_scale'] and report['num_experts_after'] == MERGE_SIZE,
          f"kept per layer {[r['experts_to_keep'] for r in report['layers']]}")
    check('router: kept experts keep their router.proj row bit for bit, rows of merged-away experts are dropped',
          rows['router'])
    check('router.per_expert_scale: kept experts keep their scale', rows['scale'])
    check('experts kept without merging are bit-identical to the source experts', rows['unmerged'] and rows['singles'] > 0,
          f"{rows['singles']} experts")
    check('merged experts = saliency-weighted average of permutation-aligned (per_expert_scale * down_proj, '
          'gate_up_proj) of their group, bit-exact replay', rows['merged'] and rows['pairs'] == 2 * LAYERS,
          f"{rows['pairs']} merged pairs, max |diff| {rows['max_err']:.3g}")

    present = sorted(os.listdir(merged_dir))
    needed = ['config.json', 'generation_config.json', 'ream_merge_report.json']
    carried = ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'processor_config.json']
    identical = [n for n in carried if n in present
                 and filecmp.cmp(os.path.join(merged_dir, n), os.path.join(src_dir, n), shallow=False)]
    check("tokenizer, chat template and processor config in the output are the source model's files, byte for byte",
          set(needed) <= set(present) and identical == carried, f'{identical}')

    # ---- the adapter against the stock forward pass ---------------------------------------------
    sys.path.insert(0, clone)
    import ream.gemma4 as ream_gemma4
    from ream.moe_utils import get_moe_input, moe_forward, run_all_experts
    from transformers import AutoModelForCausalLM

    source = AutoModelForCausalLM.from_pretrained(src_dir, dtype='auto', device_map='cpu').eval()
    for name, as_float in (('model dtype, whole batch', False), ('float32, in chunks of 2', True)):
        stock = copy.deepcopy(source).float() if as_float else source
        layers = stock.model.language_model.layers
        outputs = []
        handles = [layer.register_forward_hook(lambda m, a, o: outputs.append(o.clone())) for layer in layers]
        with torch.no_grad():
            stock(input_ids=ids, attention_mask=mask)
        for handle in handles:
            handle.remove()
        adapter = ream_gemma4.Gemma4MergeModel(stock, merge_size=MERGE_SIZE)
        with torch.no_grad():
            states = get_moe_input(adapter, 'cpu', ids, mask)
            worst = 0.0
            for i in range(LAYERS):
                if as_float:
                    out = torch.cat([moe_forward(adapter.model.layers[i], states, i=c, chunk_size=2, device='cpu')
                                     for c in (0, 2)])
                else:
                    out = moe_forward(adapter.model.layers[i], states, device='cpu')
                worst = max(worst, (out.float() - outputs[i].float()).abs().max().item())
                states['hidden_states'] = out
        scale = outputs[-1].float().abs().max().item()
        check(f'adapter forward (get_moe_input + moe_forward) equals the stock model layer by layer, {name}',
              worst <= (1e-5 * scale if as_float else 0.0),
              f'max |diff| {worst:.3g} over {LAYERS} layers (outputs up to {scale:.3g}); sliding and full '
              f'attention, 2 padded rows')

    stock = copy.deepcopy(source).float()
    adapter = ream_gemma4.Gemma4MergeModel(stock, merge_size=MERGE_SIZE)
    worst, seen = 0.0, {}

    def hook(module, inputs, output):
        gate, final, act = run_all_experts(module, inputs[0], final_reduce=False, act_samples=0, gated_sim=False)
        seen.update(gate=gate, final=final, act=act, stock=output)

    with torch.no_grad():
        states = get_moe_input(adapter, 'cpu', ids, mask)
        for i in range(LAYERS):
            handle = adapter.model.layers[i].mlp.register_forward_hook(hook)
            out = moe_forward(adapter.model.layers[i], states, device='cpu')
            handle.remove()
            # rebuild the MoE output from what run_all_experts returned, the way the stock router mixes experts
            probs = torch.softmax(seen['gate'].view(-1, EXPERTS), dim=-1)
            weights, index = probs.topk(TOP_K, dim=-1)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            tokens = torch.arange(probs.shape[0])
            rebuilt = sum(weights[:, k, None] * seen['final'][index[:, k], tokens] for k in range(TOP_K))
            worst = max(worst, (rebuilt - seen['stock']).abs().max().item())
            states['hidden_states'] = out
    scale = seen['stock'].abs().max().item()
    check('run_all_experts on the adapter reproduces the stock router + experts (router scores, per_expert_scale)',
          worst <= 1e-5 * max(scale, 1.0) and tuple(seen['act'].shape) == (EXPERTS, ids.numel(), MOE_DIM),
          f'max |diff| {worst:.3g} (outputs up to {scale:.3g})')

    refused = []
    for label, call in (
            ('left padding', lambda: get_moe_input(adapter, 'cpu', ids, mask.flip(1))),
            ('merge_size below top-k', lambda: ream_gemma4.Gemma4MergeModel(stock, merge_size=TOP_K - 1))):
        try:
            call()
        except ValueError:
            refused.append(label)
    check('adapter refuses what it cannot handle', len(refused) == 2, f'{refused}')

    # ---- groups of more than two experts, which a merge with REAM's default --group_size 16 has -------
    sizes, worst, ok = {}, 0.0, True
    for group_size in (3, 16):
        merged_model, group_report, perms, _ = merge_in_process(clone, copy.deepcopy(source), MULTI_MERGE_SIZE,
                                                                group_size)
        rows = check_expert_rows(src, merged_model.state_dict(), group_report, fold=True, perms=perms)
        with torch.no_grad():
            finite = bool(torch.isfinite(merged_model(input_ids=ids, attention_mask=mask).logits).all())
        ok &= (all(rows[k] for k in ('router', 'scale', 'unmerged', 'merged', 'top_saliency')) and finite
               and len(perms) == LAYERS * (EXPERTS - MULTI_MERGE_SIZE)
               and group_report['num_experts_after'] == MULTI_MERGE_SIZE)
        sizes[group_size] = dict(sorted(rows['sizes'].items()))
        worst = max(worst, rows['max_err'])
    check(f"groups of three and more experts ({EXPERTS} -> {MULTI_MERGE_SIZE}, --group_size 3 and REAM's default 16): "
          'merged experts replay bit-exactly with the permutations the Merger computed',
          ok and all(max(by_size) > 2 for by_size in sizes.values()),
          f'merged groups by size, per --group_size: {sizes}, max |diff| {worst:.3g}')

    # ---- resume from a mid-merge checkpoint (also: second wrapper run on an already patched clone) ----
    resume_from = os.path.join(ckpt_dir, f'layer_{LAYERS - 2:03d}')
    resumed_dir = os.path.join(work, 'merged-resumed')
    log = run(['bash', WRAPPER, '--model', src_dir, '--save_path', resumed_dir, '--resume_from', resume_from]
              + MERGE_ARGS, os.path.join(work, 'resume.log'), env=child_env(REAM_REPO=clone))
    skipped = [os.path.basename(p) for p in PATCHES if f'{os.path.basename(p)} already applied' in log]
    check('second wrapper run: every patch is reported as already applied, no warning',
          len(skipped) == len(PATCHES) and 'WARN' not in log, f'{skipped}')
    ckpt, res = load_dir(resume_from), load_dir(resumed_dir)
    with open(os.path.join(resume_from, 'merge_progress.json')) as f:
        progress = json.load(f)
    carried = [k for k in sorted(expert_keys) if int(k[len(LAYER_PREFIX):].split('.')[0]) <= progress['last_completed_layer']]
    last = f'{LAYER_PREFIX}{LAYERS - 1}.experts.gate_up_proj'
    _, problems = load_stock(resumed_dir)
    with open(os.path.join(resumed_dir, 'ream_merge_report.json')) as f:
        resumed_report = json.load(f)
    check('resume: layers merged before the checkpoint are carried over bit for bit, the rest is merged',
          progress['last_completed_layer'] == LAYERS - 2 and len(carried) == 4 * (LAYERS - 1)
          and all(torch.equal(res[k], ckpt[k]) for k in carried) and ckpt[last].shape[0] == EXPERTS
          and res[last].shape[0] == MERGE_SIZE and not problems
          and [r['layer'] for r in resumed_report['layers']] == list(range(LAYERS))
          and f'RESUME: skipping layer {LAYERS - 2}' in log,
          f"resumed after layer {progress['last_completed_layer']}: {len(carried)} tensors identical to the "
          f'checkpoint, last layer {ckpt[last].shape[0]} -> {res[last].shape[0]} experts {problems or ""}')

    # ---- REAM_GEMMA4_FOLD_SCALE=0 ---------------------------------------------------------------------
    raw_dir = os.path.join(work, 'merged-raw')
    run(['bash', WRAPPER, '--model', src_dir, '--save_path', raw_dir] + MERGE_ARGS, os.path.join(work, 'raw.log'),
        env=child_env(REAM_REPO=clone, REAM_GEMMA4_FOLD_SCALE='0'))
    with open(os.path.join(raw_dir, 'ream_merge_report.json')) as f:
        raw_report = json.load(f)
    rows = check_expert_rows(src, load_dir(raw_dir), raw_report, fold=False)
    check('REAM_GEMMA4_FOLD_SCALE=0: raw down_proj is averaged, kept experts keep row and scale',
          not raw_report['fold_per_expert_scale'] and all(rows[k] for k in ('router', 'scale', 'unmerged', 'merged'))
          and rows['pairs'] == 2 * LAYERS, f"{rows['pairs']} merged pairs, max |diff| {rows['max_err']:.3g}")

    # ---- the Qwen path is unchanged by patch 002 ------------------------------------------------------
    if args.skip_qwen_regression:
        print('[-] SKIP  Qwen regression (--skip-qwen-regression)')
    else:
        qwen_dir = os.path.join(work, 'tiny-qwen3-moe')
        build_tiny_qwen3(src_dir, qwen_dir)
        clones = {}
        for label, patches in (('without-002', PATCHES[:1]), ('with-002', PATCHES)):
            clones[label] = os.path.join(work, f'ream-qwen-{label}')
            clone_ream(args.ream_src, clones[label], patches)
            write_calibration(clones[label], 'qwen3', seed=1)
        # REAM has two expert layouts: fused 3-D tensors (stock transformers 5) and a ModuleList of
        # per-expert MLPs, which is what run_ream_qwen3moe.sh gets from its unfused-experts monkey-patch
        unfuse_dir = os.path.join(REPO, 'patches')
        variants = [('fused experts (stock transformers)', '', 'Qwen3MoeExperts'),
                    ('unfused experts (the run_ream_qwen3moe.sh path)',
                     f'sys.path.insert(0, {unfuse_dir!r}); import qwen3moe_unfused_experts', 'Qwen3MoeExpertsUnfused')]
        for n, (variant, prelude, experts_class) in enumerate(variants):
            outs, logs = {}, {}
            for label, qclone in clones.items():
                outs[label] = os.path.join(work, f'qwen-merged-{n}-{label}')
                logs[label] = run([sys.executable, '-c', QWEN_BOOTSTRAP.replace('#PRELUDE', prelude), '--model', qwen_dir,
                                   '--save_path', outs[label]] + MERGE_ARGS,
                                  os.path.join(work, f'qwen-{n}-{label}.log'), cwd=qclone)
            a, b = load_dir(outs['without-002']), load_dir(outs['with-002'])
            configs = []
            for label in ('without-002', 'with-002'):
                with open(os.path.join(outs[label], 'config.json')) as f:
                    cfg = json.load(f)
                cfg['merge_args'].pop('save_path')
                configs.append(cfg)
            n_experts = a['model.layers.0.mlp.gate.weight'].shape[0]
            check(f'Qwen3 MoE merge, {variant}: bit-identical with and without patch 002',
                  os.path.basename(PATCHES[0]).startswith('001') and set(a) == set(b) and n_experts == MERGE_SIZE
                  and all(torch.equal(a[k], b[k]) for k in a) and configs[0] == configs[1]
                  and all(f'(experts): {experts_class}(' in log for log in logs.values()),
                  f'{len(a)} tensors, {EXPERTS} -> {n_experts} experts, config.json equal')

    peak = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    print(f'\n{counter[0]} checks, {len(failures)} failed, {time.time() - t0:.0f} s, '
          f'peak RSS of the largest process {peak / 1024:.0f} MB')
    if failures:
        print('FAILED: ' + '; '.join(failures))
        print(f'scratch directory kept: {work}')
        sys.exit(1)
    if not args.keep and not args.workdir:
        shutil.rmtree(work)
    print('ALL PASS: Gemma 4 REAM port validated in miniature')


if __name__ == '__main__':
    main()
