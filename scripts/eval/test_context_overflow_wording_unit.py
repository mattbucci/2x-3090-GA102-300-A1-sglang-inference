#!/usr/bin/env python3
"""Patch 107: the tokenizer manager's two length errors must read as a context
overflow to the clients that decide from the text of a 400.

oh-my-pi (18.12.2) ends the session on a 400 unless the text matches one of its
overflow patterns, in which case it compacts and retries; LiteLLM keys on
OpenAI's sentence the same way. Upstream's wording matches none of them (issue
#52, found on the M4 rig). The patterns below are the three the issue quotes.

Run: PYTHONNOUSERSITE=1 <sglang env python> scripts/eval/test_context_overflow_wording_unit.py
"""
import re
import sys
import types
from unittest import mock

OMP_PATTERNS = [
    r"maximum context length is \d+ tokens",
    r"reduce the length of the messages",
    r"context (window|length|size).*(exceeded|overflow|too small)",
]


def overflow_message(input_tokens, max_new_tokens, context_len=65536):
    from sglang.srt.managers import tokenizer_manager as tm

    # Mocks, so later checks in the method that this test is not about pass through.
    self = mock.MagicMock()
    self.context_len = context_len
    self.num_reserved_tokens = 0
    self.allow_auto_truncate = False
    self.validate_total_tokens = True
    obj = mock.MagicMock()
    obj.sampling_params = {"max_new_tokens": max_new_tokens}
    feats = types.SimpleNamespace(enable_encoder_swa_bounded_replay=False)
    with mock.patch.object(tm, "get_exec", lambda: types.SimpleNamespace(features=feats)):
        try:
            tm.TokenizerManager._validate_one_request(self, obj, [0] * input_tokens)
        except ValueError as e:
            return str(e)
    return None


def main():
    fails = 0
    cases = {
        "prompt longer than the context": overflow_message(66518, 16),
        "prompt + completion longer than the context": overflow_message(60000, 32768),
    }
    for name, msg in cases.items():
        ok = msg is not None and any(re.search(p, msg) for p in OMP_PATTERNS)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg!r}")
        fails += not ok
    ok = overflow_message(1000, 16) is None
    print(f"{'PASS' if ok else 'FAIL'}  a request that fits raises nothing")
    fails += not ok
    # upstream's own sentence stays, so anything keyed on it still works
    ok = "is longer than the model's context length" in (cases["prompt longer than the context"] or "")
    print(f"{'PASS' if ok else 'FAIL'}  upstream's sentence is kept")
    fails += not ok
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
