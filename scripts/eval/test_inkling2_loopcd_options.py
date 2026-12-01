#!/usr/bin/env python3
"""CPU unit test of the [3090] port of R9700 patch 153 (LoopCD-Hidden, fixed strength,
plausibility cutoff, per-request strength).

GuideTest / GuideOptionsTest / ContrastHiddenTest are R9700's
scripts/test/test_inkling2_loopcd.py classes verbatim (the pure functions kept their
signatures). The classes below them are this port's: bit-parity of the default guide with
the pre-port module, the disagreement gate with the new options, and the model / config /
sampling-info plumbing on stubs.

    PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=<overlay> python test_p153_port.py
    ORIG_LOOPCD=<pre-port inkling2_loopcd.py>
"""
import importlib.util
import os
import pathlib
import sys
import types
import unittest

import torch

import sglang

PATH = pathlib.Path(sglang.__file__).parent / "srt/models/inkling_common/inkling2_loopcd.py"
DEVICE = "cpu"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cd = load(PATH, "inkling2_loopcd")
orig = load(os.environ["ORIG_LOOPCD"], "inkling2_loopcd_orig")

FIRST, THINK, CLOSE = cd.FIRST_CONTROL_TOKEN, cd.THINKING_TOKEN, 200_004
VOCAB = 200_058


def logits(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return (30.0 * torch.tanh(torch.randn(rows, VOCAB, generator=g) * 0.4)).to(DEVICE)



class GuideTest(unittest.TestCase):
    def reference_guide(self, final, ref, strength):
        p = torch.softmax(final.double(), -1).topk(2, -1).values
        w = strength * (1.0 - (p[:, :1] - p[:, 1:]))
        return final.double() + w * (final.double() - ref.double()), w

    def test_guide_every_token_matches_the_formula(self):
        final, ref = logits(5, 1), logits(5, 2)
        want, w = self.reference_guide(final, ref, 0.5)
        self.assertTrue(bool((w > 0.05).all()))
        got = cd.guide_(final.clone(), ref.clone(), None, strength=0.5)
        self.assertLess((got.double() - want).abs().max().item(), 1e-4)

    def test_confident_rows_are_guided_less(self):
        final, ref = logits(2, 3), logits(2, 4)
        final[0, 17] = 60.0  # one token holds the whole probability
        got = cd.guide_(final.clone(), ref.clone(), None, strength=0.5)
        self.assertLess((got[0] - final[0]).abs().max().item(), 1e-3)
        self.assertGreater((got[1] - final[1]).abs().max().item(), 1.0)

    def test_thinking_rows_and_control_tokens_keep_the_final_logits(self):
        final, ref = logits(6, 5), logits(6, 6)
        thinking = torch.tensor([True, False, True, False, False, True], device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.5)
        self.assertTrue(torch.equal(got[thinking], final[thinking]))
        self.assertTrue(torch.equal(got[:, FIRST:], final[:, FIRST:]))
        self.assertFalse(torch.equal(got[~thinking][:, :FIRST], final[~thinking][:, :FIRST]))

    def test_ordinary_tokens_keep_their_mass_and_the_guided_shape(self):
        final, ref = logits(4, 7), logits(4, 8)
        # control tokens that matter: the renormalisation must leave their probabilities alone
        final[:, FIRST + 6] = 25.0
        thinking = torch.zeros(4, dtype=torch.bool, device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.5)
        want, _ = self.reference_guide(final, ref, 0.5)
        mass = lambda x: torch.logsumexp(x[:, :FIRST].double(), -1)
        self.assertLess((mass(got) - mass(final)).abs().max().item(), 1e-4)
        shift = got[:, :FIRST].double() - want[:, :FIRST]
        self.assertLess((shift - shift[:, :1]).abs().max().item(), 1e-4)
        p_got, p_final = torch.softmax(got.double(), -1), torch.softmax(final.double(), -1)
        self.assertLess((p_got[:, FIRST:] - p_final[:, FIRST:]).abs().max().item(), 1e-7)

    def test_strength_zero_is_the_final_logits_bit_for_bit(self):
        for thinking in (None, torch.zeros(3, dtype=torch.bool, device=DEVICE)):
            final, ref = logits(3, 9), logits(3, 10)
            got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.0)
            self.assertTrue(torch.equal(got, final))

    def test_guide_is_in_place(self):
        final, ref = logits(2, 11), logits(2, 12)
        self.assertIs(cd.guide_(final, ref, torch.zeros(2, dtype=torch.bool, device=DEVICE)), final)


class GuideOptionsTest(unittest.TestCase):
    """Fixed strength, per-row strength and the plausibility cutoff (patch 153)."""

    def test_fixed_strength_ignores_the_margin(self):
        final, ref = logits(3, 11), logits(3, 12)
        final[0, 17] = 60.0  # a confident row is pushed as hard as the others
        got = cd.guide_(final.clone(), ref.clone(), None, strength=0.3, adaptive=False, alpha=0.0)
        want = final.double() + 0.3 * (final.double() - ref.double())
        self.assertLess((got.double() - want).abs().max().item(), 1e-4)

    def test_one_strength_per_row(self):
        final, ref = logits(3, 13), logits(3, 14)
        strength = torch.tensor([[0.0], [0.25], [1.0]], device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), None, strength=strength, adaptive=True, alpha=0.0)
        self.assertTrue(torch.equal(got[0], final[0]))
        for row, value in ((1, 0.25), (2, 1.0)):
            want = cd.guide_(final[row : row + 1].clone(), ref[row : row + 1].clone(), None, strength=value, adaptive=True, alpha=0.0)
            self.assertLess((got[row] - want[0]).abs().max().item(), 1e-5)
        thinking = torch.zeros(3, dtype=torch.bool, device=DEVICE)
        kept = cd.guide_(final.clone(), ref.clone(), thinking, strength=strength, adaptive=True, alpha=0.0)
        self.assertLess((kept[0] - final[0]).abs().max().item(), 1e-4)

    def test_cutoff_masks_what_the_final_pass_finds_implausible(self):
        final, ref = logits(4, 15), logits(4, 16)
        final[:, 5] = 60.0  # two leaders per row; every other token is implausible
        final[:, 9] = 59.0
        ref[:, 123] -= 500.0  # the reference would push an implausible token to the top
        plausible = final >= final.max(-1, keepdim=True).values + torch.log(torch.tensor(0.1))
        self.assertTrue(bool(plausible[:, 9].all()) and not bool(plausible[:, 123].any()))
        loose = cd.guide_(final.clone(), ref.clone(), None, strength=1.0, adaptive=False, alpha=0.0)
        self.assertTrue(bool((loose.argmax(-1) == 123).all()))
        got = cd.guide_(final.clone(), ref.clone(), None, strength=1.0, adaptive=False, alpha=0.1)
        self.assertTrue(bool(torch.isinf(got[~plausible]).all()) and bool(torch.isfinite(got[plausible]).all()))
        self.assertLess((got[plausible] - loose[plausible]).abs().max().item(), 1e-5)

    def test_cutoff_keeps_control_tokens_and_the_ordinary_mass(self):
        final, ref = logits(3, 17), logits(3, 18)
        final[0, 5] += 40.0
        final[1, FIRST + 3] += 60.0  # only a control token is plausible: nothing to guide
        final[2, 7] += 40.0
        thinking = torch.tensor([False, False, True], device=DEVICE)
        got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.5, adaptive=True, alpha=0.1)
        self.assertTrue(torch.equal(got[:, FIRST:], final[:, FIRST:]))
        self.assertTrue(torch.equal(got[1], final[1]) and torch.equal(got[2], final[2]))
        self.assertTrue(bool(torch.isfinite(got).any(-1).all()) and not bool(torch.isnan(got).any()))
        self.assertTrue(bool(torch.isinf(got[0, :FIRST]).any()))
        mass = lambda x: torch.logsumexp(x[:, :FIRST].double(), -1)
        self.assertLess((mass(got) - mass(final)).abs().max().item(), 1e-4)


class ContrastHiddenTest(unittest.TestCase):
    """LoopCD-Hidden: the loop's states pushed away from the first pass's (patch 153)."""

    def states(self, seed, rows=5, hidden=64, n=4, dtype=torch.bfloat16):
        g = torch.Generator().manual_seed(seed)
        return [torch.randn(rows, hidden, generator=g).to(dtype).to(DEVICE) for _ in range(n)]

    def test_formula_per_row_and_shared_states_untouched(self):
        shared = self.states(1, n=2)
        last, first = self.states(2), self.states(3)
        weight = torch.tensor([0.0, 0.25, 0.25, 1.0, 0.0], device=DEVICE)
        hidden, blocks = cd.contrast_hidden(last[0], [*shared, *last[1:]], first[0], [*shared, *first[1:]], weight)
        self.assertIs(blocks[0], shared[0])
        self.assertIs(blocks[1], shared[1])
        for got, a, b in zip([hidden, *blocks[2:]], last, first):
            self.assertEqual(got.dtype, a.dtype)
            want = (a.float() + weight[:, None] * (a.float() - b.float())).to(a.dtype)
            self.assertTrue(torch.equal(got, want))
            self.assertTrue(torch.equal(got[0], a[0]) and torch.equal(got[4], a[4]))  # weight 0: bit for bit
            self.assertFalse(torch.equal(got[1], a[1]))

    def test_block_lists_must_line_up(self):
        last, first = self.states(4), self.states(5)
        with self.assertRaises(ValueError):
            cd.contrast_hidden(last[0], last[1:], first[0], first[2:], torch.zeros(5, device=DEVICE))


# ----------------------------------------------------------------------------------------
# [3090] port-specific tests


class OrigParityTest(unittest.TestCase):
    """With no new option set, the ported guide is the pre-port guide bit for bit."""

    def both(self, thinking, gate, **kw):
        final, ref = logits(6, 21), logits(6, 22)
        final[1] = ref[1]  # a row where the passes agree
        final[2, ref[2].argmax()] = 60.0  # and one where only the top tokens agree
        cd.GATE = orig.GATE = gate
        try:
            want = orig.guide_(final.clone(), ref.clone(), thinking)
            got = cd.guide_(final.clone(), ref.clone(), thinking, **kw)
        finally:
            cd.GATE = orig.GATE = ""
        self.assertFalse(bool(torch.isnan(got).any()))
        self.assertTrue(torch.equal(got, want))

    def test_defaults(self):
        self.assertEqual((cd.MODE, cd.STRENGTH, cd.ADAPTIVE, cd.ALPHA), ("logits", orig.STRENGTH, True, 0.0))
        thinking = torch.tensor([True, False, False, True, False, False])
        for t in (None, thinking):
            for gate in ("", "disagree"):
                self.both(t, gate)

    def test_strength_table_rows_at_the_default(self):
        # what models/inkling2.py passes: one float32 entry per row, [rows, 1]
        table = torch.full((4096,), cd.STRENGTH, dtype=torch.float32)
        strength = table[torch.tensor([3, 3, 9, 0, 4095, 7])][:, None]
        thinking = torch.tensor([True, False, False, True, False, False])
        for t in (None, thinking):
            for gate in ("", "disagree"):
                self.both(t, gate, strength=strength)


class GateWithOptionsTest(unittest.TestCase):
    """SGLANG_RDNA4_INKLING_LOOPCD_GATE=disagree together with patch 153's options."""

    def setUp(self):
        cd.GATE = "disagree"

    def tearDown(self):
        cd.GATE = ""

    def test_agreeing_rows_are_served_stock_under_fixed_strength_and_cutoff(self):
        final, ref = logits(4, 31), logits(4, 32)
        final[0, 5], ref[0, 5] = 60.0, 55.0  # rows 0 and 2: the passes agree on the top token
        final[2, 8], ref[2, 8] = 60.0, 58.0
        for thinking in (None, torch.zeros(4, dtype=torch.bool)):
            got = cd.guide_(final.clone(), ref.clone(), thinking, strength=0.5, adaptive=False, alpha=0.1)
            for row in (0, 2):
                if thinking is None:
                    self.assertTrue(torch.equal(got[row], final[row]))
                else:
                    self.assertLess((got[row] - final[row]).abs().max().item(), 1e-4)
                self.assertTrue(bool(torch.isfinite(got[row]).all()))
            for row in (1, 3):
                self.assertTrue(bool(torch.isinf(got[row, :FIRST]).any()))
                self.assertFalse(bool(torch.isnan(got[row]).any()))

    def test_per_row_strength_under_the_gate(self):
        final, ref = logits(3, 33), logits(3, 34)
        strength = torch.tensor([[0.0], [0.5], [1.0]])
        got = cd.guide_(final.clone(), ref.clone(), None, strength=strength, adaptive=False, alpha=0.0)
        self.assertTrue(torch.equal(got[0], final[0]))
        want = final.double() + strength.double() * (final.double() - ref.double())
        self.assertLess((got.double() - want).abs().max().item(), 1e-4)


from sglang.srt.configs import inkling2 as cfg_mod  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.srt.models import inkling2 as model_mod  # noqa: E402
from sglang.srt.models.inkling_common import inkling2_loopcd as live_cd  # noqa: E402
from sglang.srt.sampling import sampling_batch_info as sbi  # noqa: E402


class ConfigTest(unittest.TestCase):
    ENV = ("SGLANG_RDNA4_INKLING_LOOPCD", "SGLANG_RDNA4_INKLING_LOOPCD_MODE")

    def config(self, **env):
        saved = {k: os.environ.pop(k, None) for k in self.ENV}
        os.environ.update(env)
        try:
            loop = dict(core_start=6, core_end=42, num_passes=2, gate_rank=8, is_varloop=False)
            return cfg_mod.Inkling2ModelConfig(loop_config=loop)
        finally:
            for k in self.ENV:
                os.environ.pop(k, None)
                if saved[k] is not None:
                    os.environ[k] = saved[k]

    def layout(self, c):
        return (c.num_state_layers, c.num_layer_visits, tuple(c.loopcd_layers))

    def test_flags_and_cache_layout(self):
        off = self.config()
        self.assertEqual((off.loopcd, off.loopcd_hidden), (False, False))
        mode_only = self.config(SGLANG_RDNA4_INKLING_LOOPCD_MODE="hidden")
        self.assertEqual((mode_only.loopcd, mode_only.loopcd_hidden), (False, False))
        logit = self.config(SGLANG_RDNA4_INKLING_LOOPCD="1")
        self.assertEqual((logit.loopcd, logit.loopcd_hidden), (True, False))
        self.assertEqual(len(logit.loopcd_layers), 6)
        hidden = self.config(SGLANG_RDNA4_INKLING_LOOPCD="1", SGLANG_RDNA4_INKLING_LOOPCD_MODE="hidden")
        self.assertEqual((hidden.loopcd, hidden.loopcd_hidden), (False, True))
        # stock cache layout in hidden mode
        self.assertEqual(self.layout(hidden), self.layout(off))
        self.assertNotEqual(self.layout(logit), self.layout(off))
        for name in ("cache_layer_ids", "num_cache_layers", "conv_layer_ids"):
            if hasattr(off, name):
                self.assertEqual(getattr(hidden, name), getattr(off, name), name)


class Req:
    def __init__(self, custom_params):
        self.sampling_params = types.SimpleNamespace(custom_params=custom_params, top_k=1)
        self.grammar = None
        self.custom_logit_processor = None
        self.return_sampling_mask = False
        self.sampling_logprobs_mode = None


class SamplingInfoTest(unittest.TestCase):
    def setUp(self):
        self.saved = (sbi.build_logit_bias, sbi.get_exec)
        sbi.build_logit_bias = lambda reqs, vocab_size, device: None
        sbi.get_exec = lambda: types.SimpleNamespace(features=types.SimpleNamespace(enable_custom_logit_processor=False))

    def tearDown(self):
        sbi.build_logit_bias, sbi.get_exec = self.saved

    def test_request_custom_params_without_a_logit_processor(self):
        info = sbi.SamplingBatchInfo(vocab_size=10, device="cpu")
        self.assertIsNone(info.request_custom_params)
        info.set_step_state([Req(None), Req({})])
        self.assertIsNone(info.request_custom_params)
        self.assertIsNone(info.custom_params)
        info.set_step_state([Req(None), Req({"loopcd_strength": 0.3})])
        self.assertEqual(info.request_custom_params, [None, {"loopcd_strength": 0.3}])
        self.assertIsNone(info.custom_params)  # the logit-processor field is untouched
        self.assertEqual(info.copy_for_forward().request_custom_params, info.request_custom_params)
        info.set_step_state([Req(None)])
        self.assertIsNone(info.request_custom_params)


def batch(mode, slots, params=None, lens=None):
    return types.SimpleNamespace(
        forward_mode=mode,
        req_pool_indices=torch.tensor(slots),
        extend_seq_lens=None if lens is None else torch.tensor(lens),
        sampling_info=types.SimpleNamespace(request_custom_params=params),
    )


class RequestStrengthTest(unittest.TestCase):
    def model(self):
        return types.SimpleNamespace(_loopcd_strength=torch.full((16,), live_cd.STRENGTH), _loopcd_strength_host={})

    def record(self, model, fb):
        model_mod.Inkling2ForConditionalGeneration._request_strengths(model, fb)

    def test_table_follows_the_prefilling_requests(self):
        m, d = self.model(), live_cd.STRENGTH
        self.record(m, batch(ForwardMode.EXTEND, [3, 4], None))
        self.record(m, batch(ForwardMode.EXTEND, [3, 4], [{"thinking_budget": 5}, None]))
        self.assertEqual(m._loopcd_strength_host, {})  # nobody asked: no host state
        self.assertTrue(bool((m._loopcd_strength == d).all()))
        self.record(m, batch(ForwardMode.EXTEND, [3, 4, 5, 6, 99], [{"loopcd_strength": 0.3}, None, {"loopcd_strength": 9}, {"loopcd_strength": "x"}, {"loopcd_strength": 1.0}]))
        want = torch.full((16,), d)
        want[3], want[5] = 0.3, 4.0  # clamped to [0, 4]; junk and absent read the default; slot 99 is off the table
        self.assertTrue(torch.equal(m._loopcd_strength, want))
        # decode and verify steps leave the table alone
        self.record(m, batch(ForwardMode.DECODE, [3], [{"loopcd_strength": 2.0}]))
        self.record(m, batch(ForwardMode.TARGET_VERIFY, [3], [{"loopcd_strength": 2.0}]))
        self.assertTrue(torch.equal(m._loopcd_strength, want))
        # the next request on slot 3 asks for nothing: back to the default; 0 serves stock
        self.record(m, batch(ForwardMode.EXTEND, [3, 5], [None, {"loopcd_strength": 0}]))
        want[3], want[5] = d, 0.0
        self.assertTrue(torch.equal(m._loopcd_strength, want))
        # a capture's dummy batch: no sampling info at all
        fb = batch(ForwardMode.EXTEND, [5])
        fb.sampling_info = None
        self.record(m, fb)
        want[5] = d
        self.assertTrue(torch.equal(m._loopcd_strength, want))

    def test_inert_without_the_table(self):
        m = types.SimpleNamespace(_loopcd_strength=None, _loopcd_strength_host={})
        self.record(m, batch(ForwardMode.EXTEND, [1], [{"loopcd_strength": 0.3}]))
        self.assertEqual(m._loopcd_strength_host, {})


class Layer:
    """Stand-in for a decoder layer: opens a block and writes a state that depends on the
    pass, the row and (like the real coda) on what it reads."""

    def __init__(self, log, name, scale):
        self.log, self.name, self.scale = log, name, scale

    def __call__(self, state, positions, forward_batch, pass_idx=0, messages=None, reference=False):
        self.log.append((self.name, pass_idx, state.partial, list(state.blocks)))
        state.blocks.append(state.partial)
        state.partial = (state.partial.float() * self.scale + (pass_idx + 1) * 0.5).to(state.partial.dtype)


class RunLoopTest(unittest.TestCase):
    def run_loop(self, module, *, hidden_mode, weight):
        log = []
        layers = [Layer(log, n, s) for n, s in (("prelude", 1.25), ("core0", 0.5), ("core1", -1.5), ("coda", 2.0))]
        llm = types.SimpleNamespace(
            config=types.SimpleNamespace(loop_core_layers=range(1, 3), loop_config={"num_passes": 3}, loopcd=False, loopcd_hidden=hidden_mode),
            layers=layers, attn_res=None, loop_scaled_queries=None, loopcd_row_weight=weight,
            _capture=lambda captures, visit, state: None,
        )
        saved = module.LoopMessageBank
        module.LoopMessageBank = lambda bank, queries: bank
        try:
            g = torch.Generator().manual_seed(7)
            state = module.Inkling2AttnResState(None, torch.randn(5, 16, generator=g).to(torch.bfloat16))
            out = module.Inkling2CausalLLM._run_loop(llm, state, torch.arange(5), None, None)
        finally:
            module.LoopMessageBank = saved
        return out, log

    def test_the_coda_reads_the_contrasted_state(self):
        weight = torch.tensor([0.0, 0.25, 0.25, 1.0, 0.0])
        stock, stock_log = self.run_loop(model_mod, hidden_mode=False, weight=None)
        for kw in (dict(hidden_mode=True, weight=None), dict(hidden_mode=False, weight=weight)):
            out, _ = self.run_loop(model_mod, **kw)  # not armed: the stock forward
            self.assertTrue(torch.equal(out.partial, stock.partial))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(out.blocks, stock.blocks, strict=True)))
        out, log = self.run_loop(model_mod, hidden_mode=True, weight=weight)
        name, _, coda_in, coda_blocks = log[-1]
        self.assertEqual(name, "coda")
        first = [e for e in log if e[0] == "core1" and e[1] == 0][0]
        h_r, r_blocks = stock_log[-1][2], stock_log[-1][3]
        # h_1 and the first pass's blocks: what the first pass left (core1's output on pass 0)
        h_1 = (first[2].float() * -1.5 + 0.5).to(torch.bfloat16)
        blocks_1 = [*first[3], first[2]]
        push = lambda a, b: (a.float() + weight[:, None] * (a.float() - b.float())).to(a.dtype)
        self.assertTrue(torch.equal(coda_in, push(h_r, h_1)))
        self.assertFalse(torch.equal(coda_in[1], h_r[1]))
        self.assertTrue(torch.equal(coda_in[0], h_r[0]) and torch.equal(coda_in[4], h_r[4]))
        self.assertEqual(len(coda_blocks), len(r_blocks))
        # the prelude's block and the loop's input are shared by the passes: untouched
        self.assertTrue(torch.equal(coda_blocks[0], r_blocks[0]) and torch.equal(coda_blocks[1], r_blocks[1]))
        self.assertTrue(torch.equal(coda_blocks[2], push(r_blocks[2], blocks_1[2])))
        self.assertFalse(torch.equal(coda_blocks[2], r_blocks[2]))
        self.assertEqual(out.partial.dtype, torch.bfloat16)

    def test_a_weight_of_the_wrong_length_serves_the_stock_forward(self):
        stock, _ = self.run_loop(model_mod, hidden_mode=False, weight=None)
        model_mod._loopcd_skip_logged = False
        out, _ = self.run_loop(model_mod, hidden_mode=True, weight=torch.ones(3))
        self.assertTrue(model_mod._loopcd_skip_logged)
        model_mod._loopcd_skip_logged = False
        self.assertTrue(torch.equal(out.partial, stock.partial))


class HiddenWeightTest(unittest.TestCase):
    def setUp(self):
        self.saved = (model_mod.get_token_to_kv_pool, model_mod.get_req_to_token_pool, live_cd.GUIDE_THINKING)
        table = torch.arange(1, 1 + 8 * 32).view(8, 32)
        model_mod.get_token_to_kv_pool = lambda: types.SimpleNamespace(size=8 * 32 + 1)
        model_mod.get_req_to_token_pool = lambda: types.SimpleNamespace(req_to_token=table)
        cls = model_mod.Inkling2ForConditionalGeneration
        self.model = types.SimpleNamespace(_loopcd_thinking=None)
        self.model._thinking_state = lambda tokens, device: cls._thinking_state(self.model, tokens, device)
        self.weight = lambda ids, pos, fb: cls._loopcd_hidden_weight(self.model, torch.tensor(ids), torch.tensor(pos), fb)

    def tearDown(self):
        model_mod.get_token_to_kv_pool, model_mod.get_req_to_token_pool, live_cd.GUIDE_THINKING = self.saved

    def test_zero_inside_thinking_blocks_across_forwards(self):
        s = live_cd.STRENGTH
        # prefill of two requests (slots 2 and 5): the second ends inside a thinking block
        w = self.weight([11, 12, 13, 21, THINK, 22], [0, 1, 2, 0, 1, 2], batch(ForwardMode.EXTEND, [2, 5], lens=[3, 3]))
        self.assertEqual(w.tolist(), [s, s, s, s, 0.0, 0.0])
        self.assertEqual(w.dtype, torch.float32)
        # decode: slot 5 is still thinking, then closes the block
        w = self.weight([14, 23], [3, 3], batch(ForwardMode.DECODE, [2, 5]))
        self.assertEqual(w.tolist(), [s, 0.0])
        w = self.weight([15, CLOSE], [4, 4], batch(ForwardMode.DECODE, [2, 5]))
        self.assertEqual(w.tolist(), [s, s])
        # a verify block of two rows per request
        w = self.weight([THINK, 16, 24, 25], [5, 6, 5, 6], batch(ForwardMode.TARGET_VERIFY, [2, 5]))
        self.assertEqual(w.tolist(), [0.0, 0.0, s, s])

    def test_guide_thinking_and_other_modes(self):
        live_cd.GUIDE_THINKING = True
        w = self.weight([THINK, 16], [0, 1], batch(ForwardMode.EXTEND, [2], lens=[2]))
        self.assertEqual(w.tolist(), [live_cd.STRENGTH] * 2)
        self.assertIsNone(self.model._loopcd_thinking)
        self.assertIsNone(self.weight([1], [0], batch(ForwardMode.IDLE, [2])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
