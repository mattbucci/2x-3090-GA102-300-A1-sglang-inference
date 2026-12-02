# Prefill NaN guard on the v0.5.23 production tree (issue #38)

Port of R9700 patch 151 (our `patches/inkling2-main/006`) to `/data/sglang-rebase-v0523`: a prefill whose sampled row
holds NaN is ended with a 500 ("Prefill returned non-finite logits; retry the request") and is not inserted into the
prefix cache. `SGLANG_RDNA4_PREFILL_NAN_GUARD=0` restores upstream, `SGLANG_RDNA4_PREFILL_NAN_INJECT=N` poisons the
Nth prefill sample once (gate hook).

**Verdict: every gate passed on gemma4-31b (Triton, MTP draft), qwen38 (flashinfer, MTP head) and gemma4-31b plain.
The tree is left with the patch applied, guard on by default.** Not committed; not yet in `patches/` or the serving
image.

## The port

`prefill-nan-guard.diff` (against `tree-backups/`, `patch -p1` from the tree root). R9700's three files exist at the
same paths here; only the `import os` hunk of `model_runner.py` needed re-anchoring (this tree has `import gc` in the
context). Logic is unchanged from 151. Import test of the three modules passes; `SamplingPrewarmResult` keeps its
`@dataclass(frozen=True)`.

## Gates

Each cell is its own boot of `scripts/launch.sh <preset> --port 23334`. The probe boots add
`EXTRA_ARGS=--enable-cache-report` (the presets do not report `cached_tokens` in usage, so the stock probe cannot see
hits without it; argv otherwise identical). Text and bench boots are exactly as shipped.

| Gate | gemma4-31b (MTP) | qwen38 (MTP head) | gemma4-31b `SPEC_DECODE=0` |
|---|---|---|---|
| 1 injected NaN, guard on | pass: request 7 of 10 gets the 500, its repeat runs cold (10 of 965 cached = shared template prefix) and succeeds, the other nine repeats hit (901-964 cached) | pass on four prompts: request 3 gets the 500, its repeat runs cold (0 of 1001) and succeeds, the other three hit (896-1024) | pass: request 7 gets the 500, repeat cold (11 of 965), nine hit |
| 1 control, guard off | pass: nothing fails, all ten hit | pass on four prompts: nothing fails, all four hit | pass |
| 1 server after the abort | `/health` 200, later requests served | same | same |
| 2 greedy texts, 8 prompts x 160 tokens, vs pre-patch tree | 8/8 identical (guard on) and 8/8 (guard off) | 8/8 and 8/8 | 8/8 and 8/8 |
| 3 decode tok/s at 1K / 32K (two runs each) | on 167.5, 167.5 / 167.5, 167.5; off 165.7, 165.0 / 165.5, 165.4; pre-patch 165.4, 164.9 / 165.0, 164.9 | on 168.4, 168.9 / 119.2, 119.1; off 167.0, 166.2 / 118.3, 118.2; pre-patch 167.2, 167.1 / 118.0, 118.0 | on 71.4, 71.1 / 65.6, 65.5; off 71.4, 71.0 / 65.6, 65.5; pre-patch 71.4, 71.1 / 65.5, 65.4 |

The guard costs no decode: guard-on is never slower than guard-off or the pre-patch tree. On the two draft arms it
reads 0.7-1.5 % *faster*, which is one boot per arm and is taken as boot-to-boot spread, not a gain (the plain arm is
identical to 0.1 tok/s). Cold TTFT at 32K spreads under 1.5 % across all boots, with no ordering by arm (gemma 12.59-12.73 s, qwen38 8.23-8.35 s).

## Things the gate turned up

- **The stock probe reads "fail" on qwen38 for a reason unrelated to the guard.** With ten distinct prompts between a
  request and its repeat, qwen38 never hits its cache, guard on or off, short or 8.8K-token prompts
  (`q38-{inject,control}*-probe.json`, all 0 cached). Back-to-back repeats and up to four interleaved prompts do hit
  (960 of 999), so the qwen38 row was run with `prefill_nan_guard_probe_variant.py` (the stock probe plus
  `PROBE_TOPICS=4`; `INJECT=5`). Likely the 8-slot recurrent-state cache (`--max-mamba-cache-size 8`, four slots held
  by the running request under the draft); not investigated further. The abort itself worked in every qwen38 run.
- Chunked prefill: in the 8.8K-token qwen38 run (8192 + ~600 chunks) the injected NaN landed on the final chunk and
  the request was aborted. The guard only acts on the committing chunk; a NaN row in a middle chunk is ignored by
  design (those logits are never sampled).
- The first gemma4-31b run (`g31-inject-probe-nocachereport.json`) is the probe without cache reporting: the abort
  and the server-side cache lines were already correct, only the usage field was missing.
- gemma4-31b logs four tracebacks at every boot (the post-warmup `/freeze_gc` call gets connection refused), on the
  pre-patch tree too. Not from this patch.

## Not verified

- The control arm does not exercise a poisoned prefill: the inject hook sits inside the guard, so with the guard off
  nothing is poisoned. "Upstream caches the broken state" is therefore not reproduced here.
- The probe records status, finish reason and token counts, not text: the repeat of the poisoned request returned
  200 with 8 tokens, its content was not inspected.
- Decode speed was measured at 1K and 32K only (as specified), one boot per arm; nothing at 256K.
- A real (non-injected) NaN, a NaN in a batch of more than one request, the grammar / delayed-sample path, and the
  docker serving image were not exercised.

## Files

`gate.log` (one line per step); `<arm>-inject-probe.json`, `<arm>-control-probe.json` (probe output; qwen38's
verdict pair is `q38-*-4topics-*`, the others are the failed instruments described above);
`<arm>-{on,off,pre}-texts.json`; `<arm>-{on,off,pre}-bench-{1,2}.json`; `<arm>-*-server-prefill-lines.txt`
(the server's prefill-batch and abort lines per boot); `tree-backups/` (pre-patch files). Arms: `g31`, `q38`,
`g31plain`; `on` = guard default, `off` = `SGLANG_RDNA4_PREFILL_NAN_GUARD=0`, `pre` = pre-patch tree. Server logs
are in `/var/tmp/nan-guard-1202/`.
