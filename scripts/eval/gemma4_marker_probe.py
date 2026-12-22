#!/usr/bin/env python3
"""Does Gemma 4 itself skip `<|tool_call>`, or does the serving path lose it? (issue #61)

Takes every omp turn whose reply was `call:name{...}` text with no opening marker, rebuilds the prompt up to the end of
that turn's thinking (`...<channel|>`), and asks a server for the next token's log-probs. A model that skips the marker
puts real probability on `call`; if `<|tool_call>` is near certain, the token was lost while serving. An equal number
of good turns, matched on thinking length, is the control. Run it on a server WITHOUT the draft.

`--sample N` instead regenerates the last 40 tokens of thinking plus what follows, N times per turn at the model's
sampling defaults, and counts what comes right after `<channel|>`. Compare a server with the draft to one without.

The prompt is approximate: omp's system prompt and tool schemas (~7.3K tokens) are not in the session, so tools are
declared by name only; the history itself matches the recorded token counts with past thinking kept.

    python scripts/eval/gemma4_marker_probe.py --run evals/swebench/runs/gemma4-31b-omp-v9 --model <dir> --dry-run
"""
import argparse
import json
import math
import os
import re
import urllib.request

LEAK = re.compile(r"\s*call:(\w+)\{")


def turns(run):
    for iid in sorted(os.listdir(f"{run}/sessions")):
        for d, _, files in os.walk(f"{run}/sessions/{iid}"):
            for f in files:
                if not f.endswith(".jsonl"):
                    continue
                msgs = []
                for line in open(os.path.join(d, f)):
                    m = json.loads(line).get("message")
                    if isinstance(m, dict) and m.get("role"):
                        msgs.append(m)
                yield iid, msgs


def split(m):
    b = m["content"] if isinstance(m.get("content"), list) else [{"type": "text", "text": m.get("content") or ""}]
    return ("".join(c.get("thinking") or "" for c in b if c.get("type") == "thinking"),
            "".join(c.get("text") or "" for c in b if c.get("type") == "text"),
            [c for c in b if c.get("type") == "toolCall"])


def to_chat(msgs):
    out = []
    for m in msgs:
        th, tx, calls = split(m)
        if m["role"] == "assistant":
            e = {"role": "assistant", "content": tx}
            if th:
                e["reasoning_content"] = e["reasoning"] = th
            if calls:
                e["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                    "name": c["name"], "arguments": c.get("arguments") or {}}} for c in calls]
            out.append(e)
        elif m["role"] == "toolResult":
            out.append({"role": "tool", "tool_call_id": m.get("toolCallId"), "name": m.get("toolName"), "content": tx})
        elif m["role"] in ("user", "system", "developer"):
            out.append({"role": "system" if m["role"] == "developer" else m["role"], "content": tx})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--out")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    marker = tok.convert_tokens_to_ids("<|tool_call>")
    close = tok.convert_tokens_to_ids("<channel|>")
    call = tok.encode("call", add_special_tokens=False)
    assert len(call) == 1 and marker != tok.unk_token_id and close != tok.unk_token_id
    leaked, good, names = [], [], set()
    for iid, msgs in turns(a.run):
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            th, tx, calls = split(m)
            names.update(c["name"] for c in calls if re.fullmatch(r"\w+", c["name"]))
            if th and LEAK.match(tx):
                leaked.append((iid, msgs[:i], th))
            elif th and calls and not tx.strip():
                good.append((iid, msgs[:i], th))
    control = []
    for x in leaked:
        j = min(range(len(good)), key=lambda k: abs(len(good[k][2]) - len(x[2])))
        control.append(good.pop(j))
    tools = [{"type": "function", "function": {"name": n, "description": n, "parameters": {
        "type": "object", "properties": {}}}} for n in sorted(names)]
    rows = []
    for kind, items in (("leaked", leaked), ("control", control)):
        for iid, hist, th in items:
            text = tok.apply_chat_template(to_chat(hist), tools=tools, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=True)
            text += f"<|channel>thought\n{th}<channel|>"
            ids = tok.encode(text, add_special_tokens=False)
            assert ids[-1] == close, tok.convert_ids_to_tokens(ids[-3:])
            row = {"kind": kind, "instance": iid, "tokens": len(ids), "thinking_chars": len(th)}
            if a.sample and not a.dry_run:
                n = {"marker": 0, "call": 0, "other": 0, "no close": 0}
                for _ in range(a.sample):
                    body = {"input_ids": ids[:-41], "sampling_params": {
                        "max_new_tokens": 400, "temperature": 1.0, "top_p": 0.95, "top_k": 64}}
                    req = urllib.request.Request(f"http://localhost:{a.port}/generate", json.dumps(body).encode(),
                                                 {"Content-Type": "application/json"})
                    o = json.load(urllib.request.urlopen(req, timeout=900))["output_ids"]
                    k = o.index(close) + 1 if close in o else len(o)
                    n["no close" if k >= len(o) else "marker" if o[k] == marker else
                      "call" if o[k] == call[0] else "other"] += 1
                row.update(n)
            elif not a.dry_run:
                body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                        "return_logprob": True, "logprob_start_len": len(ids), "top_logprobs_num": 20}
                req = urllib.request.Request(f"http://localhost:{a.port}/generate", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                top = json.load(urllib.request.urlopen(req, timeout=900))["meta_info"]["output_top_logprobs"][0]
                p = {t[1]: math.exp(t[0]) for t in top}
                row.update(p_marker=p.get(marker, 0.0), p_call=p.get(call[0], 0.0), top1=tok.decode([top[0][1]]))
            rows.append(row)
    if a.dry_run:
        for k in ("leaked", "control"):
            r = [x for x in rows if x["kind"] == k]
            print(k, len(r), "prompts, tokens", min(x["tokens"] for x in r), "to", max(x["tokens"] for x in r))
        print("tools", sorted(names), "marker", marker, "call", call)
        print(repr(text[-160:]))
        return
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    for k in ("leaked", "control"):
        r = [x for x in rows if x["kind"] == k]
        if a.sample:
            print(k, {c: sum(x[c] for x in r) for c in ("marker", "call", "other", "no close")})
            continue
        print(f"{k}: {len(r)} turns, mean P(marker) {sum(x['p_marker'] for x in r) / len(r):.4f}, "
              f"mean P(call) {sum(x['p_call'] for x in r) / len(r):.4f}, "
              f"P(call) > 0.1 in {sum(x['p_call'] > 0.1 for x in r)}")


if __name__ == "__main__":
    main()
