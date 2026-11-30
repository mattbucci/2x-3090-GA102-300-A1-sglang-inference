from types import SimpleNamespace as NS
import torch
import sglang.srt.speculative.dspark_components.dspark_worker_v2 as W
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams as P
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
W.get_parallel = lambda: NS(attn_dp_enabled=False)   # no runtime context on CPU
C = W.DSparkWorkerV2
def worker(cfg, widths):
    p = P(initial_steps=7, cfg_path=cfg); p.set_cuda_graph_bs([1, 2, 4, 8, 16, 24, 32])
    return NS(_adaptive=p, gamma=7, _width_states={w: None for w in widths})
def batch(n, **kw):
    si = kw.pop("si", "default")
    if si == "default":
        si = NS(watermark=None, step_penalties=None, logit_bias=None, has_custom_logit_processor=False,
                need_top_k_sampling=False, need_top_p_sampling=False, need_min_p_sampling=False,
                sampling_mask_batch_indices=None)
        for k in list(kw):
            if hasattr(si, k): setattr(si, k, kw.pop(k))
    d = dict(forward_mode=NS(is_idle=lambda: False), seq_lens=torch.zeros(n), sampling_info=si,
             has_grammar=False, return_logprob=False); d.update(kw)
    return NS(**d)
aw = lambda w, b: C._adaptive_width(w, b)
# env unset
assert aw(NS(_adaptive=None), batch(1)) is None
# 146-style == 005's _nodraft_step_eligible
w = worker('{"1":{"candidate_steps":[7]},"24":{"candidate_steps":[0]}}', [1])
assert [aw(w, batch(n)) for n in (1, 8, 16, 17, 24, 32)] == [None, None, None, 1, 1, 1]
for kw in (dict(has_grammar=True), dict(return_logprob=True), dict(need_min_p_sampling=True),
           dict(logit_bias=object()), dict(step_penalties=object()), dict(watermark=object()),
           dict(has_custom_logit_processor=True)):
    assert aw(w, batch(24, **kw)) is None, kw
assert aw(w, batch(24, si=None)) == 1
assert aw(w, batch(24, sampling_mask_batch_indices=torch.zeros(1))) == 1      # width 1 as 005
assert aw(w, batch(24, forward_mode=NS(is_idle=lambda: True))) is None
# fixed narrower widths
w = worker('{"1":{"candidate_steps":[3]},"8":{"candidate_steps":[1]},"24":{"candidate_steps":[0]}}', [4, 2, 1])
assert [aw(w, batch(n)) for n in (1, 4, 8, 16, 24)] == [4, 4, 2, 2, 1]
assert aw(w, batch(1, logit_bias=object())) is None and aw(w, batch(1, has_grammar=True)) is None
assert aw(w, batch(1, sampling_mask_batch_indices=torch.zeros(1))) is None    # narrow: full width
assert aw(w, batch(1, need_top_k_sampling=True)) == 4
print("width routing OK")
