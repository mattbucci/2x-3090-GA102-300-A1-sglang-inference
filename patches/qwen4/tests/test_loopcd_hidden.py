"""[3090 qwen4-loop] LoopCD-Hidden of patches/qwen4/005 (LoopAdapter.cd) against the reference engine's math:
loopedqwen vllm_looped_qwen38/loop_guards.py outlier_guarded_loopcd_hidden (outlier guard off, every token; it
rescales per token) and layers.py rms_match_per_stream (the per-stream mode of the adapter's loop_config). The
reference functions are transcribed below; with LOOPEDQWEN_REF=<loopedqwen checkout> the originals are loaded too.

  python test_loopcd_hidden.py [path/to/qwen4_loop.py]   (default: the installed sglang tree)
"""
import importlib.util
import os
import sys

import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up while the class body runs
    spec.loader.exec_module(mod)
    return mod


if len(sys.argv) > 1:
    ql = load("qwen4_loop", sys.argv[1])
else:
    from sglang.srt.models import qwen4_loop as ql


def ref_rms_match(src, ref, eps=1e-6):  # loop_guards.py rms_match_fp32
    s = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + eps)
    r = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + eps)
    return src * (r / s)


def ref_rms_match_per_stream(src, ref, hc, eps=1e-6):  # layers.py rms_match_per_stream
    d = src.shape[-1] // hc
    sg, rg = src.reshape(*src.shape[:-1], hc, d), ref.reshape(*ref.shape[:-1], hc, d)
    return ref_rms_match(sg, rg, eps).reshape(src.shape)


def ref_cd(m, m_ref, omega, per_stream):
    mf, rf = m.float(), m_ref.float()
    h = mf + omega * (mf - rf)
    h = ref_rms_match_per_stream(h, mf, ql.HC) if per_stream else ref_rms_match(h, mf)
    return h.to(m.dtype)


originals = None
if os.environ.get("LOOPEDQWEN_REF"):
    d = os.path.join(os.environ["LOOPEDQWEN_REF"], "vllm_looped_qwen38", "vllm_looped_qwen38")
    originals = load("loop_guards", os.path.join(d, "loop_guards.py"))

worst = 0.0
g = torch.Generator().manual_seed(0)
for n, omega, per_stream, dtype in [
    (1, 0.15, True, torch.bfloat16), (7, 0.15, True, torch.bfloat16), (7, 0.15, False, torch.bfloat16),
    (3, 0.20, True, torch.float32), (5, 0.15, False, torch.float32), (2, -0.1, True, torch.float32),
]:
    width = ql.HC * ql.HIDDEN
    # streams of unequal scale, so per-stream and per-token matching differ
    scale = torch.tensor([1.0, 3.0, 0.5, 8.0]).repeat_interleave(ql.HIDDEN)
    m0 = (torch.randn(n, width, generator=g) * scale).to(dtype)
    m = (m0.float() + 0.3 * torch.randn(n, width, generator=g) * scale).to(dtype)
    a = ql.LoopAdapter.__new__(ql.LoopAdapter)
    a.cd_omega, a.cd_per_stream, a.cd_rms = omega, per_stream, True
    got = a.cd(m, m0).float()
    want = ref_cd(m, m0, omega, per_stream).float()
    if originals is not None and not per_stream:
        orig, _ = originals.outlier_guarded_loopcd_hidden(
            m, m0, omega=omega, rms_match_enabled=True, outlier_rms_thresh=0.0, thinking=True, return_stats=False
        )
        assert torch.equal(orig.float(), want), "transcription differs from loop_guards.py"
    err = ((got - want).abs().max() / want.abs().max()).item()
    worst = max(worst, err)
    tol = 1e-6 if dtype == torch.float32 else 1e-2
    assert err <= tol, (n, omega, per_stream, dtype, err)
    if per_stream:  # every stream keeps its own RMS
        r_in = m.float().view(n, ql.HC, -1).pow(2).mean(-1).sqrt()
        r_out = got.view(n, ql.HC, -1).pow(2).mean(-1).sqrt()
        assert torch.allclose(r_in, r_out, rtol=1e-2), (r_in, r_out)
print(f"PASS LoopCD-Hidden: worst relative error {worst:.2e}" + (" (+ loop_guards.py original)" if originals else ""))
