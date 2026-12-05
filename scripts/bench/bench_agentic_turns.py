#!/usr/bin/env python
"""Agentic follow-up turns at depth: per-turn TTFT when every request re-sends the previous turn's generated output.

bench_cache_hit_extend.py appends tokens to a cached prompt; a scaffold instead sends back the model's own reply
(reasoning + tool call, re-rendered by the chat template) plus a tool result. Where that re-render differs from the
generated tokens, the new prompt leaves the cached path inside the previous reply, and a hybrid (GDN / Mamba) model
can only resume from a recurrent-state checkpoint at or before that point. This replays such a loop: a long first
user turn (natural haystack), then --turns tool rounds (thinking on, the model's reply appended as returned, a
~--tool-tokens result), timing each request's first streamed token. Use it to A/B prefix-cache checkpoint policy
(SGLang v1.0.0 `--hybrid-cache-checkpoints-level` 2 vs 3) or any change to the turn path.

  python scripts/bench/bench_agentic_turns.py --port 23334 --name qwen38-l2 --contexts 32768 131072 \
      --out benchmarks/profiling/agentic-turns-qwen38-l2-<date>.json
"""
import argparse, json, os, re, time

import requests

HAY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks", "quality", "haystack-platypus.txt")
AUTH = ({"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"} if os.environ.get("OPENAI_API_KEY") else {})
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file from the repository and return its text.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}},
                   "required": ["path"]}}}]
TASK = ("\n\nYou are auditing the notes above. Read the files notes/part1.txt, notes/part2.txt, ... one at a time with "
        "the read_file tool, one call per reply, and keep going until told to stop.")


class Rejected(Exception):
    """The server refused the request (body = its error text)."""


def stream_chat(base, model, messages, max_tokens, timeout=1800):
    """POST a streamed chat completion; return (ttft_s, total_s, message, usage)."""
    body = {"model": model, "messages": messages, "tools": TOOLS, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); ttft = None
    content, reasoning, calls, usage = [], [], {}, {}
    with requests.post(f"{base}/v1/chat/completions", json=body, headers=AUTH, stream=True, timeout=timeout) as r:
        if r.status_code >= 400:
            raise Rejected(r.text)
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                    ttft = time.perf_counter() - t0
                if d.get("content"):
                    content.append(d["content"])
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                for tc in d.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
    msg = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = [{"id": c["id"] or f"call_{i}", "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"]}}
                             for i, c in sorted(calls.items())]
    return ttft, time.perf_counter() - t0, msg, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334); ap.add_argument("--name", required=True)
    ap.add_argument("--contexts", type=int, nargs="+", default=[32768, 131072])
    ap.add_argument("--turns", type=int, default=6); ap.add_argument("--tool-tokens", type=int, default=1500)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--drop-reasoning", action="store_true", help="send replies back without reasoning_content")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); base = f"http://127.0.0.1:{a.port}"
    model = requests.get(f"{base}/v1/models", headers=AUTH).json()["data"][0]["id"]
    text = open(HAY).read()
    cpt = 3.4; rows = []; off = 0
    for ctx in a.contexts:
        for _ in range(4):  # size the first turn to ctx tokens under the served tokenizer
            requests.post(f"{base}/flush_cache", headers=AUTH, timeout=60)
            first = text[off: off + int(ctx * cpt)]
            messages = [{"role": "user", "content": first + TASK}]
            try:
                ttft, total, msg, usage = stream_chat(base, model, messages, a.max_tokens)
                break
            except Rejected as e:
                m = re.search(r"\((\d+) tokens\)", str(e)) or re.search(r"(\d+) tokens", str(e))
                if not m:
                    raise SystemExit(f"first turn rejected: {str(e)[:200]}")
                cpt = cpt * ctx / int(m.group(1)) * 0.99
        off += int(ctx * cpt)
        turns = [{"turn": 0, "ttft_ms": round(ttft * 1000, 1), "total_s": round(total, 2), "usage": usage,
                  "tool_call": bool(msg.get("tool_calls"))}]
        print(f"{a.name} ctx={usage.get('prompt_tokens')} turn 0 (fresh): TTFT {ttft:.2f} s", flush=True)
        for k in range(1, a.turns + 1):
            if a.drop_reasoning:
                msg.pop("reasoning_content", None)
            messages.append(msg)
            result = text[off: off + int(a.tool_tokens * cpt)]; off += len(result)
            if msg.get("tool_calls"):
                messages.append({"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": result})
            else:
                messages.append({"role": "user", "content": "Next file:\n" + result})
            ttft, total, msg, usage = stream_chat(base, model, messages, a.max_tokens)
            turns.append({"turn": k, "ttft_ms": round(ttft * 1000, 1), "total_s": round(total, 2), "usage": usage,
                          "tool_call": bool(msg.get("tool_calls"))})
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            print(f"{a.name} ctx={usage.get('prompt_tokens')} turn {k}: TTFT {ttft * 1000:.0f} ms"
                  + (f" cached {cached}" if cached is not None else ""), flush=True)
        follow = sorted(t["ttft_ms"] for t in turns[1:])
        rows.append({"context": ctx, "turns": turns, "follow_up_ttft_ms_median": follow[len(follow) // 2]})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"name": a.name, "model": model, "timestamp": time.strftime("%Y-%m-%d %H:%M"),
               "drop_reasoning": a.drop_reasoning, "rows": rows}, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
