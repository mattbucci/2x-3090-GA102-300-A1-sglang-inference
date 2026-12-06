"""[3090 105] Looped Qwen3.8 (patches/105, models/qwen3_5_loop.py) against the reference engine's own torch code.

The reference is loopedqwen's vLLM plugin (github.com/jasontitus/loopedqwen, MIT): vllm_looped_qwen38/layers.py
(PreFoldedWorkspaceEntry, PreFoldedCrossPassMixer, fold_lora_pair, SlicedLoRALinear) and loop_guards.py
(outlier_guarded_loopcd_hidden), loaded from a checkout by file so the plugin's vLLM imports never run. Its
modeling file cannot be imported without vLLM; the two things taken from it are transcribed here and marked:
the slice layout of _plan_layer_loras and the pass order of LoopedQwen3_5Model.forward.

Everything runs on CPU in fp32 with the real v3.1 adapter:

  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONPATH=<tree>/python python test_qwen38_loop.py
  LOOPEDQWEN_REF=<checkout>            default /var/tmp/qwen38-loop/ref
  SGLANG_QWEN38_LOOP_CKPT=<adapter>    default ~/models-ext/loops/loopedqwen-qwen38/v3.1/ckpt_200.safetensors
"""
import importlib
import os
import sys
import tempfile
import types
from types import SimpleNamespace as NS

import torch

REF = os.environ.get("LOOPEDQWEN_REF", "/var/tmp/qwen38-loop/ref")
CKPT = os.environ.get(
    "SGLANG_QWEN38_LOOP_CKPT",
    os.path.expanduser("~/models-ext/loops/loopedqwen-qwen38/v3.1/ckpt_200.safetensors"),
)
for k in [k for k in os.environ if k.startswith("SGLANG_QWEN38_LOOP_")]:
    del os.environ[k]

from safetensors.torch import load_file, save_file  # noqa: E402

from sglang.srt.models import qwen3_5_loop as ql  # noqa: E402

# The reference package without its __init__ (which registers the vLLM plugin).
pkg = types.ModuleType("loopedqwen_ref")
pkg.__path__ = [os.path.join(REF, "vllm_looped_qwen38", "vllm_looped_qwen38")]
sys.modules["loopedqwen_ref"] = pkg
ref_layers = importlib.import_module("loopedqwen_ref.layers")
ref_guards = importlib.import_module("loopedqwen_ref.loop_guards")

torch.manual_seed(0)
T_ALL = load_file(CKPT, device="cpu")
CFG = ql.LoopAdapters.read_config(CKPT)
MAX_SLOT = CFG["max_slot"]
ALPHA = float(CFG.get("lora_alpha", 32.0))
H = ql.HIDDEN
results = []


def check(name, worst, tol):
    ok = worst <= tol
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: max |diff| {worst:.3e} (tol {tol:.0e})")


def rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def adapters(T, **env):
    for k, v in env.items():
        os.environ[ql.ENV + k] = str(v)
    ad = ql.LoopAdapters(T - 1, H)
    for k in env:
        del os.environ[ql.ENV + k]
    ad.load_tensors(T_ALL, CFG, "cpu")
    ad.loaded = True
    return ad


def ref_entry(T, p):
    m = ref_layers.PreFoldedWorkspaceEntry(H, T_ALL["workspace_entry.entry_a"].shape[0])
    m.load_from_ckpt(T_ALL, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True, max_slot=MAX_SLOT)
    return m


def ref_mixer(T, p, i):
    m = ref_layers.PreFoldedCrossPassMixer(H, T_ALL[f"core_steps.{i}.mixer.mix_a"].shape[0])
    m.load_from_ckpt(T_ALL, step_idx=i, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True, max_slot=MAX_SLOT)
    return m


def hidden(rows, dtype=torch.float32):
    # Outlier channels and unequal row scales, as residual streams have.
    x = torch.randn(rows, H) * (1.0 + 3.0 * torch.rand(rows, 1))
    x[:, :8] *= 40.0
    return x.to(dtype)


# ---------------------------------------------------------------- 1. workspace entry and cross-pass mixers
print(f"adapter {CKPT}\nloop_config max_slot {MAX_SLOT} (T_max {MAX_SLOT + 2 if MAX_SLOT is not None else None}), "
      f"alpha {ALPHA}, {len(T_ALL)} tensors; reference {REF}")
worst_e = worst_m = 0.0
with torch.no_grad():
    for T in (2, 3, 4, 6):  # 6 > T_max: the slot clamp
        ad = adapters(T)
        for p in range(1, T):
            a, s = hidden(5), hidden(5)
            worst_e = max(worst_e, rel(ad.enter(p, a, s), ref_entry(T, p)(a, s)))
            for i in range(ql.CORE):
                x, m = hidden(3), hidden(3)
                worst_m = max(worst_m, rel(ad.mix(p, i, x, m), ref_mixer(T, p, i)(x, m)))
    check("enter, T 2/3/4/6, every pass", worst_e, 1e-5)
    check("mix, T 2/3/4/6, every pass x 16 core steps", worst_m, 1e-5)

    # Row-chunked path (a prefill chunk) and the served half-precision dtypes.
    ad = adapters(3)
    rows = ql.ROW_CHUNK + 300
    a, s = hidden(rows), hidden(rows)
    w = rel(ad.enter(2, a, s), ref_entry(3, 2)(a, s))
    w = max(w, rel(ad.mix(1, 7, a, s), ref_mixer(3, 1, 7)(a, s)))
    check(f"enter / mix over {rows} rows (row-chunked)", w, 1e-5)
    w = 0.0
    for dt in (torch.bfloat16, torch.float16):
        a, s = hidden(4, dt), hidden(4, dt)
        o, r = ad.enter(1, a, s), ref_entry(3, 1)(a, s)
        assert o.dtype == dt
        w = max(w, rel(o, r))
        o, r = ad.mix(2, 3, a, s), ref_mixer(3, 2, 3)(a, s)
        assert o.dtype == dt
        w = max(w, rel(o, r))
    check("enter / mix on bf16 and fp16 streams (fp32 math, cast back)", w, 1e-5)

# ---------------------------------------------------------------- 2. LoopCD-Hidden
with torch.no_grad():
    w = 0.0
    for omega, rms in ((0.15, True), (0.15, False), (0.3, True), (-0.1, True)):
        ad = adapters(3, CD=omega, CD_RMS=int(rms))
        m, r = hidden(6), hidden(6)
        want, _ = ref_guards.outlier_guarded_loopcd_hidden(
            m, r, omega=omega, rms_match_enabled=rms, outlier_rms_thresh=0.0, thinking=True
        )
        w = max(w, rel(ad.contrast(m, r), want))
    ad = adapters(3)
    m = hidden(2)
    assert ad.contrast(m, hidden(2)) is m  # off: the stream is untouched
    check("contrast (LoopCD-Hidden, outlier guard off, every row)", w, 1e-6)

# ---------------------------------------------------------------- 3. LoRA fold, slices, TP shards
KEY, VAL, NV = 2048, 6144, 48  # GDN: 16 key heads x 128, 48 value heads x 128
HEADS, KVH, HD, INTER = 24, 4, 256, 17408
Q_FULL = HEADS * HD * 2  # q and its output gate


class ZeroBase(torch.nn.Module):
    """A stock projection that returns zeros: what is left is the reference's delta."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.in_features, self.out_features = n_in, n_out

    def forward(self, x):
        return torch.zeros(x.shape[0], self.out_features), None


def ref_fold(prefix, p_idx, rem_idx):
    return ref_layers.fold_lora_pair(
        T_ALL, prefix, lora_alpha=ALPHA, p_idx=p_idx, rem_idx=rem_idx, per_pass=True,
        dtype=torch.float32, max_slot=MAX_SLOT,
    )


def ref_projection_deltas(prefix, is_attn, p_idx, rem_idx, xs):
    """Full-width deltas of every LoRA-carrying projection of one layer through the reference's
    SlicedLoRALinear. The (start, end) slices are transcribed from modeling_looped_qwen3_5._plan_layer_loras."""
    plan = {}
    if not is_attn:
        qkv_dim = 2 * KEY + VAL
        plan["in_proj_qkvz"] = (H, qkv_dim + VAL, [((0, qkv_dim), "linear_attn.in_proj_qkv")])
        plan["in_proj_ba"] = (H, 2 * NV, [((0, NV), "linear_attn.in_proj_b"), ((NV, 2 * NV), "linear_attn.in_proj_a")])
        plan["out_proj"] = (VAL, H, [((0, H), "linear_attn.out_proj")])
    else:
        kv = KVH * HD
        plan["qkv_proj"] = (H, Q_FULL + 2 * kv, [
            ((0, Q_FULL), "self_attn.q_proj"), ((Q_FULL, Q_FULL + kv), "self_attn.k_proj"),
            ((Q_FULL + kv, Q_FULL + 2 * kv), "self_attn.v_proj"),
        ])
        plan["o_proj"] = (HEADS * HD, H, [((0, H), "self_attn.o_proj")])
    plan["gate_up_proj"] = (H, 2 * INTER, [((INTER, 2 * INTER), "mlp.up_proj")])
    plan["down_proj"] = (INTER, H, [((0, H), "mlp.down_proj")])
    out = {}
    for name, (n_in, n_out, items) in plan.items():
        slices = []
        for (s, e), key in items:
            a_t, b_t = ref_fold(f"{prefix}.{key}", p_idx, rem_idx)
            slices.append((s, e, a_t, b_t))
        mod = ref_layers.SlicedLoRALinear(ZeroBase(n_in, n_out), slices, fp32_eval=True)
        out[name] = mod(xs[n_in])[0]
    return out


# Logical output blocks of the merged column-parallel projections, each sharded on its own (the weight loaders'
# rule, linear.py / parameter.py: rank * block / size .. (rank + 1) * block / size).
BLOCKS = {
    "in_proj_qkvz": [KEY, KEY, VAL, VAL],
    "in_proj_ba": [NV, NV],
    "qkv_proj": [Q_FULL, KVH * HD, KVH * HD],
    "gate_up_proj": [INTER, INTER],
}
ROW_IN = {"out_proj": VAL, "o_proj": HEADS * HD, "down_proj": INTER}


def local_columns(name, full, r, s):
    parts, at = [], 0
    for n in BLOCKS[name]:
        parts.append(full[:, at + r * n // s : at + (r + 1) * n // s])
        at += n
    return torch.cat(parts, dim=1)


def fake_layer(is_attn, r, s):
    mlp = NS()
    cfg = NS(intermediate_size=INTER)
    if is_attn:
        return NS(
            mlp=mlp, config=cfg, attn_tp_rank=r, attn_tp_size=s, kv_tp_rank=r, kv_tp_size=s,
            total_num_heads=HEADS, head_dim=HD, attn_output_gate=True, total_num_kv_heads=KVH,
            kv_size=KVH * HD // s,
        )
    la = NS(attn_tp_rank=r, attn_tp_size=s, key_dim=KEY, value_dim=VAL, num_v_heads=NV)
    return NS(mlp=mlp, config=cfg, linear_attn=la)


with torch.no_grad():
    T = 3
    worst = {1: 0.0, 2: 0.0}
    pairs = set()
    cases = [(f"core_steps.{i}.layer", ql.CORE_START + i, p - 1, T - 1 - p) for p in range(1, T) for i in range(ql.CORE)]
    cases += [(f"coda.{j}", ql.CORE_END + j, None, None) for j in range(12)]
    cases += [("core_steps.5.layer", ql.CORE_START + 5, 4, 0), ("core_steps.3.layer", ql.CORE_START + 3, 0, 4)]  # clamp
    for prefix, lid, p_idx, rem_idx in cases:
        is_attn = (lid + 1) % 4 == 0  # full_attention_interval 4
        assert is_attn == (f"{prefix}.self_attn.q_proj.lora_a" in T_ALL), prefix
        xs = {n: torch.randn(3, n) for n in (H, VAL, HEADS * HD, INTER)}
        want = ref_projection_deltas(prefix, is_attn, p_idx, rem_idx, xs)
        for s in (1, 2):
            row_sum = {name: torch.zeros(3, H) for name in ROW_IN if name in want}
            for r in range(s):
                layer = fake_layer(is_attn, r, s)
                lo, n = ql.build_layer_lora(
                    layer, T_ALL, prefix, ALPHA, p_idx, rem_idx, "cpu", torch.float32, (r, s), MAX_SLOT
                )
                pairs.add(n)
                assert layer.mlp._loop_lora is lo and layer._loop_lora is lo
                assert is_attn or layer.linear_attn._loop_lora is lo
                for name, full in want.items():
                    if name in BLOCKS:
                        exp = local_columns(name, full, r, s)
                        got = lo.add_col(name, torch.zeros_like(exp), xs[H])
                        worst[s] = max(worst[s], rel(got, exp))
                    else:
                        n_in = ROW_IN[name]
                        x_loc = xs[n_in][:, r * n_in // s : (r + 1) * n_in // s]
                        row_sum[name] += lo.add_row(name, torch.zeros(3, H), x_loc)
            for name, got in row_sum.items():
                worst[s] = max(worst[s], rel(got, want[name]))
    check(f"LoRA deltas, TP=1, {len(cases)} layers (2 passes x 16 core, 12 coda, 2 clamped slots)", worst[1], 1e-5)
    check("LoRA deltas, TP=2: column shards per logical block, row shards summed over ranks", worst[2], 1e-5)
    assert pairs == {6}, pairs  # GDN: qkv, b, a, out, up, down; attention: q, k, v, o, up, down
    # The gates are real: the unclamped slot 4 differs from the clamped one, and from no gate at all.
    k = "core_steps.5.layer.mlp.up_proj"
    b_clamped = ref_fold(k, 4, 0)[1]
    b_free = ref_layers.fold_lora_pair(T_ALL, k, lora_alpha=ALPHA, p_idx=4, rem_idx=0, per_pass=True, dtype=torch.float32)[1]
    b_none = ref_layers.fold_lora_pair(T_ALL, k, lora_alpha=ALPHA, p_idx=None, rem_idx=None, per_pass=True, dtype=torch.float32)[1]
    print(f"      pass-gate sanity on {k}: |clamped - unclamped| {rel(b_clamped, b_free):.2e}, |gated - ungated| "
          f"{rel(ref_fold(k, 0, 1)[1], b_none):.2e}")

# ---------------------------------------------------------------- 4. the driver against the reference pass order
class ToyLayer:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.scale = 1.0 + 0.05 * torch.randn(H, generator=g)
        self.shift = 0.1 * torch.randn(H, generator=g)
        self.calls = 0

    def __call__(self, positions, hidden_states, forward_batch, captured_last_layer_outputs=None):
        self.calls += 1
        out = torch.tanh(hidden_states * self.scale) * 3.0 + hidden_states + self.shift
        if captured_last_layer_outputs is not None:
            captured_last_layer_outputs.append(out)
        return out


class ToyResidual:  # layers above return complete values: nothing to fold
    @staticmethod
    def fold(h, fb):
        return h

    @staticmethod
    def set_written(h, fb):
        return h

    @staticmethod
    def add_to_output(h, fb, extra):
        return h + extra


def toy_model(T, **env):
    layers = [ToyLayer(ql.source_layer(i)) for i in range(ql.BASE_LAYERS + ql.CORE * (T - 1))]
    return NS(layers=layers, loop=adapters(T, **env), hidden_size=H)


def ref_forward(model, T, h, omega, cd_ref, deepstack=None):
    """Transcribed from LoopedQwen3_5Model.forward (prelude, pass 0, extra passes, LoopCD, coda)."""
    L = model.layers
    for lid in range(ql.CORE_START):
        h = L[lid](None, h, None)
        if deepstack is not None and lid < 3:
            h = h + deepstack[:, H * lid : H * (lid + 1)]
    anchor = h
    for lid in range(ql.CORE_START, ql.CORE_END):
        h = L[lid](None, h, None)
    m0 = m_prev = m_penult = h
    for p in range(1, T):
        m_penult = m_prev
        x = ref_entry(T, p)(anchor, m_prev)
        for i in range(ql.CORE):
            x = ref_mixer(T, p, i)(x, m_prev)
            x = L[ql.virtual_id(p, i)](None, x, None)
        m_prev = x
    m_ref = m0 if cd_ref == "first" else m_penult
    m_prev, _ = ref_guards.outlier_guarded_loopcd_hidden(
        m_prev, m_ref, omega=omega, rms_match_enabled=True, outlier_rms_thresh=0.0, thinking=True
    )
    for lid in range(ql.CORE_END, ql.BASE_LAYERS):
        h = L[lid](None, m_prev if lid == ql.CORE_END else h, None)
    return h


with torch.no_grad():
    w = 0.0
    for T, omega, cd_ref in ((2, 0.0, "prev"), (2, 0.15, "prev"), (3, 0.0, "prev"), (3, 0.15, "prev"),
                             (3, 0.15, "first"), (4, 0.15, "prev")):
        env = dict(CD=omega, CD_REF=cd_ref) if omega else {}
        model = toy_model(T, **env)
        h0 = hidden(4) * 0.05
        got = ql.run(model, h0.clone(), None, None, ToyResidual)
        assert all(l.calls == 1 for l in model.layers), "every layer id runs exactly once per forward"
        w = max(w, rel(got, ref_forward(model, T, h0.clone(), omega, cd_ref)))
    check("run(): pass order, anchor, penultimate / first LoopCD reference, T 2/3/4", w, 1e-5)

    model = toy_model(3)
    model.layers[5]._is_layer_to_capture = True
    h0, ds, aux = hidden(4) * 0.05, torch.randn(4, 3 * H) * 0.01, []
    got = ql.run(model, h0.clone(), None, None, ToyResidual, aux_hidden_states=aux, input_deepstack_embeds=ds)
    assert len(aux) == 1
    check("run(): deepstack rows on layers 0..2, hidden-state capture", rel(got, ref_forward(model, 3, h0.clone(), 0.0, "prev", ds)), 1e-5)

    model = toy_model(3, DEBUG="skip_passes")
    h0 = hidden(4) * 0.05
    got = ql.run(model, h0.clone(), None, None, ToyResidual)
    plain = h0.clone()
    for lid in range(ql.BASE_LAYERS):
        plain = ToyLayer(lid)(None, plain, None)
    assert all(l.calls == 0 for l in model.layers[ql.BASE_LAYERS :])
    check("run(): DEBUG=skip_passes is the stock 64-layer stack", rel(got, plain), 0.0)

# ---------------------------------------------------------------- 5. weight expansion, sharing, shard check
names = [f"model.language_model.layers.{i}.mlp.down_proj.qweight" for i in (0, 23, 24, 39, 40)]
names += ["model.visual.blocks.24.attn.qkv.weight", "mtp.layers.0.mlp.down_proj.weight", "lm_head.weight"]
got = [n for n, _ in ql.expand_weights(((n, None) for n in names), 2)]
want = list(names[:2]) + [names[2], names[2].replace(".24.", ".64."), names[2].replace(".24.", ".80."),
                          names[3], names[3].replace(".39.", ".79."), names[3].replace(".39.", ".95.")] + names[4:]
assert got == want, got
assert [ql.source_layer(i) for i in (0, 63, 64, 79, 80, 95)] == [0, 63, 24, 39, 24, 39]
assert [ql.lora_layer(i) for i in (23, 24, 39, 40, 51, 52, 63, 64, 95)] == [False, False, False, True, True, False, False, True, True]
print("PASS  expand_weights / source_layer / lora_layer")


class ToyProj(torch.nn.Module):  # an AWQ-Marlin linear after process_weights_after_loading, in miniature
    def __init__(self, seed, big=ql.SHARE_MIN_NUMEL):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.qweight = torch.nn.Parameter(torch.randint(-2**31, 2**31 - 1, (big,), generator=g, dtype=torch.int32), requires_grad=False)
        self.scales = torch.nn.Parameter(torch.randn(big, generator=g).half(), requires_grad=False)
        self.w4a8_zeros = torch.nn.Parameter(torch.randint(0, 16, (big,), generator=g, dtype=torch.uint8), requires_grad=False)
        self.small = torch.nn.Parameter(torch.randn(64, generator=g), requires_grad=False)
        self.register_buffer("table", torch.randn(big, generator=g).to(torch.bfloat16))
        self.awq_dequant_weight = torch.randn(big, generator=g).half()  # a plain attribute (patch 092)
        self.workspace = torch.zeros(big, dtype=torch.int32)  # per-layer scratch: never shared


class ToyBlock(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = ToyProj(seed)


def toy_stack(T):
    return NS(layers=torch.nn.ModuleList(ToyBlock(ql.source_layer(i)) for i in range(ql.BASE_LAYERS + ql.CORE * (T - 1))))


m = toy_stack(3)
ql.share_core_weights(m, 2)
for p in (1, 2):
    for i in (0, 7, 15):
        v, s = m.layers[ql.virtual_id(p, i)].mlp.down_proj, m.layers[ql.CORE_START + i].mlp.down_proj
        assert v.qweight is s.qweight and v.scales is s.scales and v.w4a8_zeros is s.w4a8_zeros
        assert v.table is s.table and v.awq_dequant_weight is s.awq_dequant_weight
        assert v.small is not s.small and v.workspace is not s.workspace
m = toy_stack(2)
m.layers[ql.virtual_id(1, 3)].mlp.down_proj.qweight.data[17] ^= 1
try:
    ql.share_core_weights(m, 1)
    raise SystemExit("FAIL  share_core_weights accepted a tensor that differs from its source")
except RuntimeError as e:
    assert "differs from its source" in str(e)
print("PASS  share_core_weights: parameters, buffers and plain tensors shared; small / workspace kept; a flipped bit refused")

# Shard check on INT4 projections: the logical scale tables kept by the W4A8 prep against the checkpoint's.
GROUP = 128
with tempfile.TemporaryDirectory() as d:
    ck = {}
    for src in (ql.CORE_START + 3, ql.CORE_END):  # one attention core layer, one GDN coda layer
        pre = f"model.language_model.layers.{src}."
        if (src + 1) % 4 == 0:
            for key, n in (("self_attn.q_proj", Q_FULL), ("self_attn.k_proj", KVH * HD), ("self_attn.v_proj", KVH * HD)):
                ck[pre + key + ".scales"] = torch.randn(H // GROUP, n).half()
            ck[pre + "self_attn.o_proj.scales"] = torch.randn(HEADS * HD // GROUP, H).half()
        else:
            ck[pre + "linear_attn.in_proj_qkv.scales"] = torch.randn(H // GROUP, 2 * KEY + VAL).half()
            ck[pre + "linear_attn.in_proj_b.weight"] = torch.randn(NV, H).to(torch.bfloat16)
            ck[pre + "linear_attn.in_proj_a.weight"] = torch.randn(NV, H).to(torch.bfloat16)
            ck[pre + "linear_attn.out_proj.scales"] = torch.randn(VAL // GROUP, H).half()
        ck[pre + "mlp.up_proj.scales"] = torch.randn(H // GROUP, INTER).half()
        ck[pre + "mlp.gate_proj.scales"] = torch.randn(H // GROUP, INTER).half()
        ck[pre + "mlp.down_proj.scales"] = torch.randn(INTER // GROUP, H).half()
    save_file(ck, os.path.join(d, "model.safetensors"))

    def quant(scales):
        mod = torch.nn.Module()
        mod.quant_method = NS()
        mod.w4a8_scales = torch.nn.Parameter(scales.contiguous(), requires_grad=False)
        mod.w4a8_group = GROUP
        return mod

    def plain(weight):
        mod = torch.nn.Module()
        mod.quant_method = type("UnquantizedLinearMethod", (), {})()
        mod.weight = torch.nn.Parameter(weight.half().contiguous(), requires_grad=False)  # served in fp16
        return mod

    def served_layer(lid, r, s, wrong_rank=None):
        """The projections of one layer as rank r of s holds them, cut from the fake checkpoint by the loaders' rule."""
        src = ql.source_layer(lid)
        pre = f"model.language_model.layers.{src}."
        rr = r if wrong_rank is None else wrong_rank
        cols = lambda t, n: t[:, rr * n // s : (rr + 1) * n // s]
        is_attn = (src + 1) % 4 == 0
        layer = fake_layer(is_attn, r, s)
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_up_proj = quant(torch.cat([cols(ck[pre + "mlp.gate_proj.scales"], INTER), cols(ck[pre + "mlp.up_proj.scales"], INTER)], 1))
        g = INTER // GROUP
        layer.mlp.down_proj = quant(ck[pre + "mlp.down_proj.scales"][rr * g // s : (rr + 1) * g // s])
        if is_attn:
            layer.qkv_proj = quant(torch.cat([cols(ck[pre + f"self_attn.{k}_proj.scales"], n) for k, n in (("q", Q_FULL), ("k", KVH * HD), ("v", KVH * HD))], 1))
            g = HEADS * HD // GROUP
            layer.o_proj = quant(ck[pre + "self_attn.o_proj.scales"][rr * g // s : (rr + 1) * g // s])
        else:
            la = layer.linear_attn
            qkv = ck[pre + "linear_attn.in_proj_qkv.scales"]
            z = torch.randn(H // GROUP, VAL // s).half()
            la.in_proj_qkvz = quant(torch.cat([cols(qkv[:, :KEY], KEY), cols(qkv[:, KEY : 2 * KEY], KEY), cols(qkv[:, 2 * KEY :], VAL), z], 1))
            b, a = ck[pre + "linear_attn.in_proj_b.weight"], ck[pre + "linear_attn.in_proj_a.weight"]
            la.in_proj_ba = plain(torch.cat([b[rr * NV // s : (rr + 1) * NV // s], a[rr * NV // s : (rr + 1) * NV // s]], 0))
            g = VAL // GROUP
            la.out_proj = quant(ck[pre + "linear_attn.out_proj.scales"][rr * g // s : (rr + 1) * g // s])
        prefix = f"core_steps.{src - ql.CORE_START}.layer" if lid >= ql.BASE_LAYERS else f"coda.{src - ql.CORE_END}"
        mlp, la = layer.mlp, getattr(layer, "linear_attn", None)
        ql.build_layer_lora(layer, T_ALL, prefix, ALPHA, None, None, "cpu", torch.float32, (r, s), MAX_SLOT)
        assert layer.mlp is mlp and getattr(layer, "linear_attn", None) is la
        return layer

    ids = [ql.virtual_id(1, 3), ql.CORE_END]
    for r, s in ((0, 1), (0, 2), (1, 2)):
        layers = {lid: served_layer(lid, r, s) for lid in ids}
        ql._verify_shards(NS(layers=layers), ids, d)  # raises on a mismatch
    layers = {lid: served_layer(lid, 1, 2, wrong_rank=0) for lid in ids}
    print("      (the 'shard check: ... differs' error lines that follow are this negative case)", flush=True)
    try:
        ql._verify_shards(NS(layers=layers), ids, d)
        raise SystemExit("FAIL  _verify_shards accepted rank 0's weights under rank 1's LoRA slices")
    except RuntimeError as e:
        assert "does not match" in str(e)
    # Without the W4A8 prep there is nothing comparable on an INT4 projection: skipped, not failed.
    layers = {lid: served_layer(lid, 1, 2) for lid in ids}
    for layer in layers.values():
        for mod in [layer.mlp.gate_up_proj, layer.mlp.down_proj] + [getattr(layer, n) for n in ("qkv_proj", "o_proj") if hasattr(layer, n)]:
            del mod.w4a8_scales
    ql._verify_shards(NS(layers=layers), ids, d)
print("PASS  _verify_shards: INT4 scale tables and unquantized weights per rank; wrong rank refused; no table -> skipped")

print("\n%d / %d numeric checks passed" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
