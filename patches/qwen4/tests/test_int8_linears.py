"""[3090 qwen4-int8] Load-time INT8 for Qwen4's BF16 linears (patch 006): Marlin W8A16 through
models/qwen4_int8.Int8MarlinLinearMethod and the int8 hyper-connection mix kernel, against the dense BF16 paths
they replace, at the served TP=2 shard shapes.

    python patches/qwen4/tests/test_int8_linears.py            # CPU checks, then the GPU checks if CUDA is visible
    python patches/qwen4/tests/test_int8_linears.py --ckpt $MODELS_DIR/Qwen4-35B-A3B-W4A16   # real weights
    CUDA_VISIBLE_DEVICES="" python patches/qwen4/tests/test_int8_linears.py                   # CPU checks only

GPU part, per shape: (a) kernel correctness, Marlin vs an fp32 matmul over the dequantized weights (what the
kernel is asked to compute) at 1 / 4 / 4096 rows; (b) quantization error vs the dense BF16 linear; (c) a
microbenchmark at 1 and 4 rows inside a CUDA graph replay over several distinct weight copies (a decode step
reads every layer's weights cold), dense F.linear vs INT8. Needs ~6 GB free on one GPU (--no-head: ~2 GB).
"""
import argparse
import json
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

from sglang.srt.layers.quantization.marlin_utils import check_marlin_supports_shape
from sglang.srt.models import qwen4_int8 as qi

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="", help="checkpoint dir: use real layer weights instead of random ones")
ap.add_argument("--layer", type=int, default=5, help="GDN layer whose weights --ckpt reads (attention: the next full-attention layer)")
ap.add_argument("--copies", type=int, default=8, help="distinct weight copies per shape in the microbenchmark")
ap.add_argument("--replays", type=int, default=300)
ap.add_argument("--no-head", action="store_true")
ap.add_argument("--no-hc", action="store_true")
args = ap.parse_args()

HID, VOCAB, HC, LOWRANK = 2048, 248320, 4, 256
# name -> (rows, cols) of the full matrix, rows / cols per rank at TP=2, whether TP shards the input
SHAPES = {
    "gdn in_proj_qkvz": dict(full=(12288, HID), tp2=(6144, HID)),
    "gdn out_proj": dict(full=(HID, 4096), tp2=(HID, 2048)),
    "attn qkv_proj": dict(full=(9216, HID), tp2=(4608, HID)),
    "attn o_proj": dict(full=(HID, 4096), tp2=(HID, 2048)),
    "lm_head": dict(full=(VOCAB, HID), tp2=(VOCAB // 2, HID)),
}
failures = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


# ----------------------------------------------------------------------------------------------------------------
# CPU checks
# ----------------------------------------------------------------------------------------------------------------
print("== CPU: Marlin shape support (n % 64, k % 128) ==")
for name, s in SHAPES.items():
    for tp, (n, k) in (("TP=1", s["full"]), ("TP=2", s["tp2"])):
        for g in (-1, 128):
            ok, why = check_marlin_supports_shape(n, k, k, g)
            check(ok, f"{name:18s} {tp} [{n}, {k}] group {g}" + ("" if ok else f": {why}"))
ok, _ = check_marlin_supports_shape(6144 + 32, HID, HID, -1)
check(not ok, "gdn fused qkvz+ba [6176, 2048] is NOT a Marlin shape (why in_proj_ba stays a separate BF16 gemv)")

print("== CPU: quantize / dequantize / GPTQ pack round trip ==")
torch.manual_seed(0)
for dt in (torch.bfloat16, torch.float32):
    for g in (-1, 128):
        w = (torch.randn(192, HID) * 0.02).to(torch.bfloat16)
        w[5] = 0
        q, s = qi.quantize_rows_int8(w, g, dt)
        d = qi.dequantize_rows(q, s, torch.float32)
        step = s.float().repeat_interleave(HID // s.shape[1], dim=1)
        over = ((d - w.float()).abs() > step * 0.51 + 1e-12).sum().item()  # only a clamped group maximum may exceed
        rel = ((d - w.float()).norm() / w.float().norm()).item()
        check(
            int(q.abs().max()) <= 127 and over <= s.numel() and int(q[5].abs().max()) == 0
            and torch.equal(qi.unpack_gptq_u8(qi.pack_gptq_u8(q)), q) and rel < 0.012,
            f"scale {str(dt)[6:]:8s} group {g:4d}: weight rel err {rel:.3%}, {over} elements past half a step, pack round trip",
        )
q = torch.randint(-127, 128, (64, 128), dtype=torch.int8)
p = qi.pack_gptq_u8(q)
word = sum((int(q[13, 28 + j]) + 128) << (8 * j) for j in range(4))
check(p.shape == (32, 64) and (int(p[7, 13]) & 0xFFFFFFFF) == word, "GPTQ layout: word [k // 4, n], low byte = lowest input column, +128 bias")

print("== CPU: env parsing and module selection ==")
saved = {k: os.environ.get(k) for k in (qi.ENV_LINEARS, qi.ENV_HC, qi.ENV_GROUP)}
for k in saved:
    os.environ.pop(k, None)
check(qi.linear_spec() == {} and not qi.hc_enabled(), "unset: nothing selected")
os.environ[qi.ENV_LINEARS] = "all"
spec = qi.linear_spec()
want = {
    "model.layers.3.linear_attn.in_proj_qkvz": "gdn", "model.layers.3.linear_attn.out_proj": "gdn",
    "model.layers.3.linear_attn.in_proj_ba": None, "model.layers.7.qkv_proj": "attn", "model.layers.47.o_proj": "attn",
    "lm_head": "head", "visual.blocks.1.attn.qkv_proj": None, "model.layers.3.mlp.shared_expert.down_proj": None,
    "model.layers.3.mlp.gate": None, "model.shared_head.head": None,
}
check(all(qi._match(n, spec) == t for n, t in want.items()), "all: gdn / attn / head names match, vision / MoE / in_proj_ba do not")
os.environ[qi.ENV_LINEARS] = "head,in_proj_z"
spec = qi.linear_spec()
check(
    qi._match("model.layers.3.linear_attn.in_proj_qkvz", spec) == "in_proj_qkvz" and qi._match("model.layers.7.qkv_proj", spec) is None,
    "suffix tokens: checkpoint name in_proj_z selects the merged in_proj_qkvz",
)
for k, v in saved.items():
    os.environ.pop(k, None)
    if v is not None:
        os.environ[k] = v

print("== CPU: the wrapper leaves a layer it cannot convert on the dense method ==")


class FakeLayer(torch.nn.Module):
    def __init__(self, w, shard=None):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        if shard is not None:
            self.shard_indices = shard


class DenseBase:
    """Stands in for UnquantizedLinearMethod / UnquantizedEmbeddingMethod on this device."""

    def process_weights_after_loading(self, layer):
        pass

    def apply(self, layer, x, bias=None):
        return F.linear(x, layer.weight, bias)


layer = FakeLayer((torch.randn(128, 256) * 0.02).to(torch.bfloat16))
method = qi.Int8MarlinLinearMethod(DenseBase(), "t", "cpu-layer")
method.process_weights_after_loading(layer)
x = torch.randn(3, 256).to(torch.bfloat16)
check(not method.active and torch.equal(method.apply(layer, x), F.linear(x, layer.weight)), "CPU weight: not converted, base.apply output")

print("== CPU: GatedResidual.mix over int8 weights (above-16-rows / non-CUDA route: dequantized compiled chain) ==")
try:
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    from sglang.kernels.ops.gemm.hc_mix_int8 import dequant_hc_weight

    # hidden 128: two w_down scale groups of 256 columns a row
    cfg = HyperConnectionConfig(hc_count=HC, hidden_size=128, hc_lowrank=16, hc_per_branch_norm=True, params_dtype=torch.float32)
    gr = GatedResidual(cfg, use_mix=True, use_combine=False)
    with torch.no_grad():
        for lin in (gr.input_mix_weight_down, gr.input_mix_weight_up):
            lin.weight.normal_(0, 0.3)
        gr.hc_norm.weight.normal_(0, 0.1)
    xin = torch.randn(5, HC * 128)
    with torch.no_grad():
        ref = gr.mix(xin)[0]
        down, up = gr.input_mix_weight_down, gr.input_mix_weight_up
        qd, sd, qu, su = qi.quantize_hc_pair(down.weight.data, up.weight.data)
        for lin, qq, ss in ((down, qd, sd), (up, qu, su)):
            lin.int8_weight = torch.nn.Parameter(qq, requires_grad=False)
            lin.int8_scale = torch.nn.Parameter(ss, requires_grad=False)
            # the same math over the dequantized pair, still through the stock route
            lin.weight.data.copy_(dequant_hc_weight(qq, ss, torch.float32))
        ref_q = gr.mix(xin)[0]
        for nm in ("input_mix_weight_down", "input_mix_weight_up"):
            lin = getattr(gr, nm)
            lin.weight = torch.nn.Parameter(torch.empty(0, lin.weight.shape[1]), requires_grad=False)
        gr._mix_int8 = True
        out = gr.mix(xin)[0]
    e_q = ((out - ref_q).norm() / ref_q.norm()).item()
    e_d = ((out - ref).norm() / ref.norm()).item()
    check(
        sd.shape == (16, 2) and e_q < 1e-5 and e_d < 0.02,
        f"int8 route == stock route over the dequantized pair ({e_q:.1e}); vs dense {e_d:.3%}",
    )
except Exception as e:  # torch.compile needs a host compiler; report, do not hide
    check(False, f"GatedResidual CPU route raised {type(e).__name__}: {e}")

if not torch.cuda.is_available():
    print("\nno CUDA device visible: GPU checks skipped")
    print("FAILED: " + "; ".join(failures) if failures else "CPU checks passed")
    sys.exit(1 if failures else 0)

# ----------------------------------------------------------------------------------------------------------------
# GPU checks
# ----------------------------------------------------------------------------------------------------------------
dev = torch.device("cuda")
cap = torch.cuda.get_device_capability()
print(f"\n== GPU: {torch.cuda.get_device_name()} sm_{cap[0]}{cap[1]} ==")
gen = torch.Generator(device="cuda").manual_seed(0)


def randw(n, k, std=0.02):
    return (torch.randn(n, k, device=dev, generator=gen) * std).to(torch.bfloat16)


def randx(m, k):
    return torch.randn(m, k, device=dev, generator=gen).to(torch.bfloat16)


real = {}
if args.ckpt:
    from safetensors import safe_open

    index = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
    text = json.load(open(os.path.join(args.ckpt, "config.json")))["text_config"]
    interval = text.get("full_attention_interval", 4)
    attn_layer = next(i for i in range(args.layer, 40) if (i + 1) % interval == 0)

    def load(key):
        with safe_open(os.path.join(args.ckpt, index[key]), "pt") as f:
            return f.get_tensor(key).to(dev, torch.bfloat16)

    L, A = f"model.language_model.layers.{args.layer}.", f"model.language_model.layers.{attn_layer}."
    # rank-0 shards as the TP=2 loaders cut them: output halves of each sub-projection, input halves for the row-parallel ones
    half = lambda t: t[: t.shape[0] // 2]
    qkv = load(L + "linear_attn.in_proj_qkv.weight")
    real["gdn in_proj_qkvz"] = torch.cat([half(c) for c in qkv.split([2048, 2048, 4096])] + [half(load(L + "linear_attn.in_proj_z.weight"))])
    real["gdn out_proj"] = load(L + "linear_attn.out_proj.weight")[:, :2048].contiguous()
    real["attn qkv_proj"] = torch.cat([half(load(A + f"self_attn.{p}_proj.weight")) for p in "qkv"])
    real["attn o_proj"] = load(A + "self_attn.o_proj.weight")[:, :2048].contiguous()
    if not args.no_head:
        real["lm_head"] = load("lm_head.weight")[VOCAB // 2 :].contiguous()  # rank 1: the special-token rows live here
    real["hc_down"] = load(L + "attn_hyper_connection.input_mix_weight_down.weight")
    real["hc_up"] = load(L + "attn_hyper_connection.input_mix_weight_up.weight")
    print(f"real weights: GDN layer {args.layer}, attention layer {attn_layer}, rank-0 shards (lm_head: rank 1)")


def convert(w, tag, group=-1, exact_from=None, shard=None):
    layer = FakeLayer(w.clone(), shard)
    m = qi.Int8MarlinLinearMethod(DenseBase(), tag, tag, group, exact_from)
    m.process_weights_after_loading(layer)
    return layer, m


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


print("== GPU: Marlin W8A16 vs dense, TP=2 shard shapes ==")
EXACT_FROM = 248044
for name, s in SHAPES.items():
    if name == "lm_head" and args.no_head:
        continue
    n, k = s["tp2"]
    w = real.get(name) if name in real else randw(n, k)
    assert tuple(w.shape) == (n, k), (name, w.shape)
    is_head = name == "lm_head"
    shard = types.SimpleNamespace(org_vocab_start_index=VOCAB // 2, num_org_elements=n) if is_head else None
    for group in ((-1,) if is_head else (-1, 128)):
        layer, m = convert(w, name, group, EXACT_FROM if is_head else None, shard)
        check(m.active and layer.weight.numel() == 0, f"{name} [{n}, {k}] group {group}: converted, dense dropped ({m.dense_bytes / 2**20:.1f} -> {m.packed_bytes / 2**20:.1f} MB)")
        qq, ss = qi.quantize_rows_int8(w, group)
        for rows in (1, 4, 256 if is_head else 4096):
            x = randx(rows, k)
            out = m.apply(layer, x)
            dense = F.linear(x, w)
            e_dense = rel(out, dense)
            # fp32 reference over the dequantized weights, chunked over output rows
            e_num = e_den = 0.0
            for r0 in range(0, n, 16384):
                ref = x.float() @ qi.dequantize_rows(qq[r0 : r0 + 16384], ss[r0 : r0 + 16384], torch.float32).t()
                sl = out[:, r0 : r0 + 16384].float()
                if is_head and layer.int8_exact is not None:
                    lo, hi = layer.int8_exact
                    a, b = max(lo - r0, 0), min(hi - r0, sl.shape[1])
                    if a < b:
                        ref[:, a:b] = sl[:, a:b]  # exact rows are checked separately
                e_num += (sl - ref).pow(2).sum().item()
                e_den += ref.pow(2).sum().item()
            e_kernel = (e_num / max(e_den, 1e-30)) ** 0.5
            bound_q = 0.03 if name not in real else 0.15
            check(
                out.shape == dense.shape and out.dtype == dense.dtype and e_kernel < 0.01 and e_dense < bound_q,
                f"  {rows:5d} rows: kernel vs dequantized fp32 {e_kernel:.3%} (< 1 %), vs dense bf16 {e_dense:.3%} (< {bound_q:.0%})",
            )
        if is_head:
            lo, hi = layer.int8_exact
            x = randx(4, k)
            check(
                hi - lo == VOCAB - EXACT_FROM and torch.equal(m.apply(layer, x)[:, lo:hi], F.linear(x, w[lo:hi])),
                f"  special-token rows {lo}..{hi - 1} of the shard are the exact BF16 logits",
            )
        del layer, m, qq, ss
    torch.cuda.empty_cache()

# bias (RowParallelLinear passes it on rank 0 only; the wrapper adds what it is given) and a 3-D input
w, b = randw(2048, 2048), randw(1, 2048)[0]
layer, m = convert(w, "bias")
x = randx(4, 2048)
check(rel(m.apply(layer, x, b), F.linear(x, w, b)) < 0.03 and m.apply(layer, x.view(2, 2, -1)).shape == (2, 2, 2048), "bias added, leading dims kept")
out = torch.empty(4, 2048, device=dev, dtype=torch.bfloat16)
check(m.apply_into(layer, x, out) is out and torch.equal(out, m.apply(layer, x)), "apply_into writes the caller's tensor")
del layer, m


def bench_graph(fns, replays):
    """us per call: one CUDA graph holding every fn once, replayed."""
    for f in fns:  # warm up (JIT, cuBLAS handles) outside the capture
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    keep = []
    with torch.cuda.graph(g):
        for f in fns:
            keep.append(f())
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(replays):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / replays / len(fns) * 1e6


print(f"== GPU: us per call inside a CUDA graph replay ({args.copies} distinct weight copies per shape) ==")
print(f"{'shape':34s} {'rows':>4s} {'dense':>9s} {'int8':>9s} {'ratio':>6s}   MB read dense -> int8")
total = {1: [0.0, 0.0], 4: [0.0, 0.0]}
PER_STEP = {"gdn in_proj_qkvz": 30, "gdn out_proj": 30, "attn qkv_proj": 10, "attn o_proj": 10, "lm_head": 1}
for name, s in SHAPES.items():
    if name == "lm_head" and args.no_head:
        continue
    n, k = s["tp2"]
    copies = 1 if name == "lm_head" else args.copies
    dense_w, extra_w, layers = [], [], []
    for _ in range(copies):
        w = randw(n, k)
        if name == "gdn in_proj_qkvz":
            # served dense path: ONE gemm over the packed [qkvz ; ba] rows; INT8 path: Marlin + the 32-row ba gemv
            ba = randw(32, k)
            dense_w.append(torch.cat([w, ba]).contiguous())
            extra_w.append(ba)
        else:
            dense_w.append(w)
        layers.append(convert(w, name, -1, EXACT_FROM if name == "lm_head" else None,
                              types.SimpleNamespace(org_vocab_start_index=VOCAB // 2, num_org_elements=n) if name == "lm_head" else None))
        del w
    for rows in (1, 4):
        x = randx(rows, k)
        reps = max(1, (8 if name == "lm_head" else 1))
        t_dense = bench_graph([(lambda w=w: F.linear(x, w)) for w in dense_w] * reps, args.replays)
        if extra_w:
            fns = [(lambda l=l, m=m, ba=ba: (m.apply(l, x), F.linear(x, ba))) for (l, m), ba in zip(layers, extra_w)]
        else:
            fns = [(lambda l=l, m=m: m.apply(l, x)) for l, m in layers]
        t_int8 = bench_graph(fns * reps, args.replays)
        label = name + (" (+ba gemv)" if extra_w else "") + (" (+exact rows)" if name == "lm_head" else "")
        mb = dense_w[0].numel() * 2 / 2**20
        print(f"{label:34s} {rows:4d} {t_dense:8.1f}u {t_int8:8.1f}u {t_dense / t_int8:5.2f}x   {mb:6.1f} -> {layers[0][1].packed_bytes / 2**20:6.1f}")
        total[rows][0] += t_dense * PER_STEP[name]
        total[rows][1] += t_int8 * PER_STEP[name]
    del dense_w, extra_w, layers
    torch.cuda.empty_cache()
for rows in (1, 4):
    d, i = total[rows]
    print(f"per decode step and rank, {rows} row(s) (30 GDN + 10 attention layers + head): dense {d / 1000:.2f} ms -> int8 {i / 1000:.2f} ms")

if not args.no_hc:
    from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported
    from sglang.kernels.ops.gemm.hc_mix_int8 import dequant_hc_weight, fused_hc_mix_int8, fused_hc_mix_int8_supported

    print("== GPU: int8 hyper-connection mix kernel vs the BF16 one ==")
    K = HC * HID

    def hc_ref(x, wd, wu):
        """GatedResidual._mix_compute in fp32."""
        xf = x.float()
        t = F.silu(F.linear(xf, wd.float()) / HC)
        gate = torch.sigmoid(F.linear(t, wu.float())).unflatten(-1, (HC, HID))
        return (gate * xf.unflatten(-1, (HC, HID))).mean(dim=-2)

    def hc_pair():
        if "hc_down" in real:
            return real["hc_down"], real["hc_up"]
        return randw(LOWRANK, K, 0.02), randw(K, LOWRANK, 0.05)

    wd, wu = hc_pair()
    qd, sd, qu, su = qi.quantize_hc_pair(wd, wu)
    dd, du = dequant_hc_weight(qd, sd, torch.float32), dequant_hc_weight(qu, su, torch.float32)
    for rows in (1, 4, 16):
        x = randx(rows, K)
        check(fused_hc_mix_int8_supported(x) and fused_hc_mix_supported(x, wd, wu), f"  {rows} rows: both fused kernels accept the input")
        out = fused_hc_mix_int8(x, qd, sd, qu, su, HC, HID)
        stock = fused_hc_mix(x, wd, wu, HC, HID)
        e_kernel, e_stock_kernel = rel(out, hc_ref(x, dd, du)), rel(stock, hc_ref(x, wd, wu))
        e_dense = rel(out, stock)
        check(
            out.shape == stock.shape and e_kernel < max(2 * e_stock_kernel, 5e-3) and e_dense < 0.02,
            f"  {rows:2d} rows: int8 kernel vs fp32 over the dequantized pair {e_kernel:.3%} (stock kernel vs its fp32: {e_stock_kernel:.3%}); vs BF16 kernel {e_dense:.3%} (< 2 %)",
        )
    # counters back at zero => a captured graph replays from the initial barrier state
    from sglang.kernels.ops.gemm.hc_mix import _get_counters

    torch.cuda.synchronize()
    check(int(_get_counters(dev).abs().sum()) == 0, "  grid-barrier counters reset after the int8 kernel")
    pairs = [hc_pair() if "hc_down" not in real else (real["hc_down"].clone(), real["hc_up"].clone()) for _ in range(args.copies)]
    packed = [qi.quantize_hc_pair(a, b) for a, b in pairs]
    for rows in (1, 4):
        x = randx(rows, K)
        t_dense = bench_graph([(lambda a=a, b=b: fused_hc_mix(x, a, b, HC, HID)) for a, b in pairs], args.replays)
        t_int8 = bench_graph([(lambda p=p: fused_hc_mix_int8(x, *p, HC, HID)) for p in packed], args.replays)
        print(f"{'hc mix [256, 8192] + [8192, 256]':34s} {rows:4d} {t_dense:8.1f}u {t_int8:8.1f}u {t_dense / t_int8:5.2f}x   {8.0:6.1f} -> {4.0:6.1f}"
              f"   (x81 per step: {t_dense * 81 / 1000:.2f} -> {t_int8 * 81 / 1000:.2f} ms)")

print("\nFAILED: " + "; ".join(failures) if failures else "\nall checks passed")
sys.exit(1 if failures else 0)
