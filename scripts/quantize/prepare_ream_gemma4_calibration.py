#!/usr/bin/env python3
"""Calibration batches for REAM on Gemma 4 (CPU, tokenizers only, about a minute).

REAM ships its calibration data pre-tokenised for Qwen3 and GLM only
(`data/{c4,math,code}_b3072_seq512_qwen3_seed42.pt`), and its own builder needs a local C4 copy
plus Hub datasets. This re-tokenises the shipped Qwen3 batches for the Gemma tokenizer, so a Gemma
merge is calibrated on the same text as the Qwen REAM builds:

  - decode each row with the Qwen3 tokenizer (padding dropped),
  - encode the text with the Gemma tokenizer and put <bos> in front (Gemma's tokenizer does not add
    it, the chat template does),
  - cut to the sequence length and pad on the RIGHT (ream/gemma4.py refuses left padding, the
    Gemma tokenizer's default: the first positions of a left-padded row have nothing to attend to),
  - drop rows left with fewer than 90 % real tokens, as REAM's builder does.

It is plain text, like REAM's own batches: no chat template, no images. Experts that mostly serve
image tokens are therefore measured on text only.

Output: <ream-repo>/data/{dataset}_b{N}_seq{L}_gemma4_seed{S}.pt, the files the patched merge.py
loads for a Gemma 4 model with `--calibration_data_size N`.

Usually run through the wrapper, which sets --ream-repo and the conda env:
    scripts/quantize/run_ream_gemma4.sh prepare-calibration \\
        --model /data/models/gemma-4-26B-A4B-it-qat-q4_0-unquantized \\
        --source-tokenizer /path/to/a/Qwen3/checkpoint --calibration_data_size 1024
"""

import argparse
import os
import sys

import torch
from transformers import AutoTokenizer


def retokenize(batch, source_tok, target_tok, size, seq_len):
    ids, mask = batch['input_ids'], batch['attention_mask']
    min_real = int(0.9 * seq_len)
    rows, lengths, dropped = [], [], 0
    for start in range(0, ids.shape[0], 256):
        texts = source_tok.batch_decode(
            [ids[r][mask[r].bool()].tolist() for r in range(start, min(start + 256, ids.shape[0]))],
            skip_special_tokens=True)
        for enc in target_tok(texts, add_special_tokens=False)['input_ids']:
            enc = ([target_tok.bos_token_id] + enc)[:seq_len]
            if len(enc) < min_real:
                dropped += 1
                continue
            lengths.append(len(enc))
            rows.append(enc + [target_tok.pad_token_id] * (seq_len - len(enc)))
        if len(rows) >= size:
            break
    rows, lengths = rows[:size], lengths[:size]
    input_ids = torch.tensor(rows, dtype=torch.long)
    attention_mask = (torch.arange(seq_len)[None, :] < torch.tensor(lengths)[:, None]).long()
    return {'input_ids': input_ids, 'attention_mask': attention_mask}, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ream-repo', required=True, help='REAM clone; reads and writes its data/ directory')
    parser.add_argument('--model', required=True, help='Gemma 4 model directory or hub id (tokenizer only)')
    parser.add_argument('--source-tokenizer', required=True,
                        help='directory or hub id of the tokenizer the shipped batches were made with (Qwen3)')
    parser.add_argument('--calibration_data_size', type=int, default=3072,
                        help='rows per dataset; pass the same value to the merge (default 3072)')
    parser.add_argument('--datasets', default='c4,math,code')
    parser.add_argument('--source-sfx', default='qwen3')
    parser.add_argument('--source-size', type=int, default=3072)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--force', action='store_true', help='overwrite existing output files')
    args = parser.parse_args()

    data_dir = os.path.join(args.ream_repo, 'data')
    source_tok = AutoTokenizer.from_pretrained(args.source_tokenizer)
    target_tok = AutoTokenizer.from_pretrained(args.model)
    if target_tok.bos_token_id is None or target_tok.pad_token_id is None:
        sys.exit(f'{args.model}: tokenizer has no bos or pad token')
    special = set(target_tok.all_special_ids) - {target_tok.bos_token_id, target_tok.pad_token_id}
    print(f'target tokenizer {type(target_tok).__name__}: bos {target_tok.bos_token_id} '
          f'pad {target_tok.pad_token_id}; source tokenizer {type(source_tok).__name__}')

    for dataset in args.datasets.split(','):
        src = os.path.join(data_dir, f'{dataset}_b{args.source_size}_seq{args.seq_len}_{args.source_sfx}_seed{args.seed}.pt')
        dst = os.path.join(data_dir, f'{dataset}_b{args.calibration_data_size}_seq{args.seq_len}_gemma4_seed{args.seed}.pt')
        if os.path.exists(dst) and not args.force:
            print(f'{dst} exists, skipping (--force to overwrite)')
            continue
        if not os.path.exists(src):
            sys.exit(f'{src} not found: --ream-repo must be a REAM clone with its shipped batches')
        batch, dropped = retokenize(torch.load(src), source_tok, target_tok, args.calibration_data_size, args.seq_len)
        ids, mask = batch['input_ids'], batch['attention_mask']
        real = mask.sum(1)
        n_special = sum(int((ids == tok_id).sum()) for tok_id in special)
        torch.save(batch, dst)
        print(f'{dst}: {tuple(ids.shape)}, real tokens per row min {real.min().item()} '
              f'mean {real.float().mean().item():.1f}, {int((real < args.seq_len).sum())} rows padded, '
              f'{dropped} short rows dropped, {n_special} special tokens other than bos/pad')
        if ids.shape[0] < args.calibration_data_size:
            print(f'  NOTE: only {ids.shape[0]} of {args.calibration_data_size} rows; the Merger samples '
                  f'int(size * mix ratio) rows per dataset and takes what is there')


if __name__ == '__main__':
    main()
