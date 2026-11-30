import json, logging
import sglang.srt.speculative.adaptive_spec_params as A
import sglang.srt.speculative.dspark_components.dspark_worker_v2 as W
from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams as P, AdaptiveStepSlot, CostAwareStepSlot)
print("imports ok; worker has:", [n for n in ("_init_nodraft_tier","_adaptive_width","_forward_decode_narrow","_forward_decode_nodraft","_target_width_state","on_verify_complete_cpu") if n in vars(W.DSparkWorkerV2)])
assert W.DSparkWorkerV2._adaptive is None
G = 7
BS = [1, 2, 4, 8, 16, 24, 32]

# (a) 146-style
p = P(initial_steps=G, cfg_path='{"1":{"candidate_steps":[7]},"24":{"candidate_steps":[0]}}')
p.set_cuda_graph_bs(BS)
assert p.candidate_steps == [0, 7]
assert [p.get_steps_for_batch(b) for b in (1, 5, 16, 17, 24, 32, 40)] == [7, 7, 7, 0, 0, 0, 0], [p.get_steps_for_batch(b) for b in (1, 5, 16, 17, 24, 32, 40)]
assert p.cuda_graph_bs_for_step(0) == [24, 32] and p.cuda_graph_bs_for_step(7) == [1, 2, 4, 8, 16]
assert all(type(s) is AdaptiveStepSlot for s in p._slots.values())
# feeding the controller never moves a single-candidate slot
for _ in range(200):
    assert p.on_verify_complete([0, 0, 0], batch_size=3) is None
    assert p.on_verify_complete([0] * 24, batch_size=24) is None
assert [p.get_steps_for_batch(b) for b in (1, 24)] == [7, 0]
print("146-style ok: steps by bs", {b: p.get_steps_for_batch(b) for b in BS}, "width-1 graphs", p.cuda_graph_bs_for_step(0))

# (b) width list, upstream threshold controller
p = P(initial_steps=G, cfg_path='{"1":{"candidate_steps":[7,3,1,0]},"8":{"candidate_steps":[3]}}')
p.set_cuda_graph_bs(BS)
assert p.candidate_steps == [0, 1, 3, 7]
print("width list:", {s: p.cuda_graph_bs_for_step(s) for s in p.candidate_steps})
assert p.cuda_graph_bs_for_step(3) == BS and p.cuda_graph_bs_for_step(1) == [1, 2, 4]
trace = []
for i in range(60):
    r = p.on_verify_complete([0], batch_size=1)
    if r is not None: trace.append((i, r))
print("  low acceptance moves bs=1 slot:", trace[:4])
assert p.get_steps_for_batch(1) < 7 and p.get_steps_for_batch(8) == 3

# fixed width 3 everywhere
p = P(initial_steps=G, cfg_path='{"1":{"candidate_steps":[3]}}')
assert p.get_steps_for_batch(1) == 3

# bad configs
for bad in ('{"1":{"candidate_steps":[-1]}}', '{"x":{}}'):
    try: P(initial_steps=G, cfg_path=bad); raise SystemExit("accepted " + bad)
    except ValueError as e: pass

# (c) cost policy
cfg = {"policy": "cost", "row_cost": 0.05, "ema_alpha": 0.05, "switch_margin": 0.05,
       "1": {"candidate_steps": [3, 5, 7]}, "24": {"candidate_steps": [0], "policy": "threshold"}}
p = P(initial_steps=G, cfg_path=json.dumps(cfg))
assert type(p._slots[1]) is CostAwareStepSlot and type(p._slots[24]) is AdaptiveStepSlot
s = p._slots[1]
assert s.current_steps == 7 and s.row_cost == 0.05 and s.switch_margin == 0.05

def slot(**kw):
    c = {"candidate_steps": [1, 3, 5, 7], "warmup_batches": 0, "update_interval": 1, "ema_alpha": 1.0}
    c.update(kw)
    return CostAwareStepSlot(G, c)

# prior: p=0.6 everywhere -> score table by hand
s = slot()
for k in (1, 3, 5, 7):
    exp = 1 + sum(0.6 ** i for i in range(1, k + 1))
    assert abs(s.expected_tokens(k) - exp) < 1e-12
    assert abs(s.score(k) - exp / (1 + 0.05 * (k + 1))) < 1e-12
print("prior scores:", {k: round(s.score(k), 4) for k in s.candidate_steps})

# all drafts accepted -> p_i = 1, score(k) = (k+1)/(1+.05(k+1)) increasing -> stays 7
s = slot(); s.update([7, 7, 7, 7])
assert s._tested[1:] == [1.0] * 7 and s._accepted[1:] == [1.0] * 7
assert s.current_steps == 7
# every request rejects the first draft: only position 1 tested, p_1 = 0 -> narrowest
s = slot(); changed = s.update([0, 0, 0, 0])
assert s._tested[1] == 1.0 and s._accepted[1] == 0.0 and s._tested[2] == 1.0 and s._accepted[2] == 0.6  # untested keep the prior
assert changed and s.current_steps == 1, s.current_steps
# from width 1 (steps=1) a rising stream extrapolates the deepest tested rate and widens again
s.update([1, 1, 1, 1])
assert s._accepted[1] == 1.0 and s.current_steps == 7, s.current_steps
# hand-made: a = [2,2,0,3] at steps 7: tested = [4,3,3,1,0..], accepted = [3,3,1,0,...]
s = slot(update_interval=1000); s.update([2, 2, 0, 3])
assert [round(x, 4) for x in s._tested[1:5]] == [1.0, 0.75, 0.75, 0.25], s._tested
assert [round(x, 4) for x in s._accepted[1:5]] == [0.75, 0.75, 0.25, 0.0], s._accepted
assert s._tested[5] == 1.0 and s._accepted[5] == 0.6
p1, p2, p3 = 0.75, 1.0, 1 / 3
assert abs(s.expected_tokens(3) - (1 + p1 + p1 * p2 + p1 * p2 * p3)) < 1e-12
assert abs(s.ema_accept_len - 7 / 4) < 1e-12
# acceptance that dies after 2 drafts: p = 1,1,0 -> 3 beats 7 (same tokens, fewer rows)
s = slot(); s.update([2, 2, 2, 2])
print("accept-2 scores:", {k: round(s.score(k), 4) for k in s.candidate_steps}, "->", s.current_steps)
assert s.current_steps == 3
# switch margin: near-tie holds the current width
s = slot(candidate_steps=[5, 7], switch_margin=0.5); s.update([2, 2])
assert s.score(5) > s.score(7) and s.current_steps == 7
s = slot(candidate_steps=[5, 7], switch_margin=0.0); s.update([2, 2])
assert s.current_steps == 5
# clamps counts above the current width (a full-width fallback step feeding a narrow slot)
s = slot(candidate_steps=[3]); s.update([7, 7]); assert s._tested[1:] == [1.0] * 3 and s.current_steps == 3
# warmup / interval gating, empty input
s = slot(warmup_batches=2, update_interval=2)
assert [s.update([0]) for _ in range(4)] == [False, False, False, True] and s.update([]) is False
# cost slot with candidate 0: leaves 0 by score, without the margin
s = slot(candidate_steps=[0, 3]); s.update([0] * 4)
assert s.current_steps == 0, s.current_steps
s.update([0]); print("from 0:", s.current_steps, {k: round(s.score(k), 4) for k in s.candidate_steps})
print("ALL OK")
