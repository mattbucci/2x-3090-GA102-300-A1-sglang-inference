#!/usr/bin/env python3
"""Second-request intrusion on a deep single-user session (experiment 10, 3090-J).

Per depth D: build a deep chat session from a deterministic natural-text document whose message prefix is
byte-identical across turns (radix hit by construction), then for each intruder size I:

  warm gate   turn with the deep history cached: first-token time + cached_tokens (must be a hit)
  solo        a --decode-tokens decode on the cached history: client inter-token time (server-log cross-check)
  intrusion   the same decode again; once its first token arrives, fire one intruder of I fresh tokens
              (--intruder-out output): intruder TTFT (head-of-line block in the queued regime), deep
              inter-token time while the intruder runs (contention in the overlap regime)
  survival    a short deep turn after the intruder: cached_tokens >= 90 % of the deep prefix = survived;
              otherwise the turn IS the re-prefill and its first-token time is the cost of the eviction

The cold prefill (after /flush_cache) is measured once per depth, and again whenever an intruder evicted the
prefix. One JSON per (D, I) under --out-dir, named d<D>-i<I>-<regime>.json, plus a summary.json.
The regime is a label for the server config (queued = MAX_RUNNING 1 as shipped, overlap = --max-running 2).

  python scripts/bench/concurrency_at_depth.py --port 23334 --preset gemma4-31b --regime queued \
      --depths 65536,131072 --intruders 1024,8192,32768 --server-log /path/to/server.log \
      --out-dir benchmarks/concurrency-at-depth/gemma4-31b
"""
import argparse, json, os, random, re, threading, time, urllib.request

HAYSTACK = "benchmarks/quality/haystack-platypus.txt"
SYSTEM = "You are a careful assistant. Answer in one short sentence."
QUESTIONS = ["Name one topic the document above discusses.", "Name another topic the document discusses.",
             "Quote one short phrase from the document.", "Name a third topic from the document.",
             "In one sentence, what is the document's overall subject?", "Name one more topic from the document.",
             "Quote another short phrase from the document."]
VOCAB = ("river lantern copper meadow orbit violet granite harbor signal timber quartz falcon ember saffron "
         "glacier circuit willow marble beacon thistle canyon velvet prism anchor").split()


def post(base, path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def chat_stream(base, model, messages, max_tokens, timeout=7200, live=None, fixed=False):
    """Streamed chat turn: first-token time, per-chunk timestamps, usage, visible content.
    `live` (a dict) gets "first" set at the first token, for a caller waiting in another thread."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    if fixed:  # the full max_tokens: the smoke's deep decode stopped at EOS after 13 tokens, before the intruder
        body["ignore_eos"] = True
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); stamps, usage, content = [], {}, []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    stamps.append(time.time())
                    if live is not None and "first" not in live:
                        live["first"] = stamps[0]
                if d.get("content"):
                    content.append(d["content"])
    ttft = (stamps[0] - t0) if stamps else None
    return {"t0": t0, "ttft_s": ttft, "stamps": stamps, "usage": usage, "content": "".join(content),
            "end": time.time()}


def cached(usage):
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens")


def itl_ms(stamps, lo=None, hi=None):
    """Median client inter-token gap (ms) over chunk stamps, optionally inside [lo, hi]."""
    s = [t for t in stamps if (lo is None or t >= lo) and (hi is None or t <= hi)]
    gaps = sorted(b - a for a, b in zip(s, s[1:]))
    return round(gaps[len(gaps) // 2] * 1000, 2) if gaps else None


def server_gen_tps(log_path, lo, hi):
    """Server-log decode throughput lines with wall-clock stamps inside [lo, hi] (cross-check)."""
    if not log_path or not os.path.exists(log_path):
        return None
    pat = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*\] Decode batch.*?#running-req: (\d+).*?gen throughput \(token/s\): ([0-9.]+)")
    out = []
    for line in open(log_path, errors="replace"):
        m = pat.search(line)
        if not m:
            continue
        ts = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
        if lo - 1 <= ts <= hi + 1:
            out.append({"running": int(m.group(2)), "tok_s": float(m.group(3))})
    return out


def make_doc(tokenizer, target_tokens):
    text = open(HAYSTACK).read()
    ids = tokenizer.encode(text, add_special_tokens=False)
    reps = target_tokens // max(1, len(ids)) + 1
    ids = (ids * reps)[:target_tokens]
    return tokenizer.decode(ids)


def intruder_text(tokenizer, n, seed):
    rng = random.Random(seed)
    words = []
    while True:
        words.extend(rng.choice(VOCAB) for _ in range(256))
        ids = tokenizer.encode(" ".join(words), add_special_tokens=False)
        if len(ids) >= n:
            return tokenizer.decode(ids[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--regime", choices=["queued", "overlap"], required=True)
    ap.add_argument("--depths", default="65536,131072,204800,250000")
    ap.add_argument("--intruders", default="1024,8192,32768")
    ap.add_argument("--decode-tokens", type=int, default=512)
    ap.add_argument("--intruder-out", type=int, default=64)
    ap.add_argument("--turn-tokens", type=int, default=48, help="max_tokens of the short deep turns")
    ap.add_argument("--server-log", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    info = json.loads(urllib.request.urlopen(base + "/get_model_info", timeout=30).read())
    model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(info["model_path"], trust_remote_code=True)
    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"preset": args.preset, "regime": args.regime, "model": model, "cells": []}
    qi = 0

    for D in [int(x) for x in args.depths.split(",")]:
        doc = make_doc(tok, D)
        history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": doc + "\n\n" + QUESTIONS[0]}]

        def prime():
            post(base, "/flush_cache", timeout=120)
            time.sleep(1)
            r = chat_stream(base, model, history, args.turn_tokens)
            return r

        cold = prime()
        prefix_tokens = cold["usage"].get("prompt_tokens", 0)
        history.append({"role": "assistant", "content": cold["content"]})
        print(f"== {args.preset} {args.regime} D={D}: cold prefill {cold['ttft_s']:.1f}s, {prefix_tokens} prompt tokens", flush=True)

        def turn(max_tokens, live=None, fixed=False):
            nonlocal qi
            qi += 1
            msgs = history + [{"role": "user", "content": QUESTIONS[qi % len(QUESTIONS)]}]
            return msgs, chat_stream(base, model, msgs, max_tokens, live=live, fixed=fixed)

        for I in [int(x) for x in args.intruders.split(",")]:
            cell = {"preset": args.preset, "regime": args.regime, "depth_label": D, "intruder_tokens": I,
                    "prefix_tokens": prefix_tokens, "cold_prefill_s": round(cold["ttft_s"], 2)}
            _, warm = turn(args.turn_tokens)
            ok = (cached(warm["usage"]) or 0) >= 0.9 * prefix_tokens
            cell["warm_gate"] = {"ttft_s": round(warm["ttft_s"], 3), "cached_tokens": cached(warm["usage"]),
                                 "prompt_tokens": warm["usage"].get("prompt_tokens"), "hit": ok}
            if not ok:
                cell["instrument_gate"] = "FAIL: warm turn missed the radix cache; survival booleans invalid"
            _, solo = turn(args.decode_tokens, fixed=True)
            cell["solo"] = {"ttft_s": round(solo["ttft_s"], 3), "itl_ms": itl_ms(solo["stamps"]),
                            "tokens": solo["usage"].get("completion_tokens"),
                            "server_log": server_gen_tps(args.server_log, solo["stamps"][0] if solo["stamps"] else solo["t0"], solo["end"])}
            res, live = {}, {}

            def deep_decode():
                res["deep"] = turn(args.decode_tokens, live=live, fixed=True)[1]

            # built before the deep decode starts: tokenizing a 32K intruder outlasted a 512-token deep decode
            intr_msgs = [{"role": "user", "content": intruder_text(tok, I, seed=D * 7 + I) + "\n\nSummarize the list above in five words."}]
            th = threading.Thread(target=deep_decode); th.start()
            while th.is_alive() and "first" not in live:  # the deep decode is running once its first token lands
                time.sleep(0.02)
            time.sleep(1.0)  # fire the intruder 1 s into the deep decode
            intr = chat_stream(base, model, intr_msgs, args.intruder_out)
            th.join()
            deep = res["deep"]
            lo, hi = intr["t0"], intr["end"]
            cell["intrusion"] = {
                "intruder_ttft_s": round(intr["ttft_s"], 3) if intr["ttft_s"] else None,
                "intruder_prompt_tokens": intr["usage"].get("prompt_tokens"),
                "intruder_cached_tokens": cached(intr["usage"]),
                "deep_ttft_s": round(deep["ttft_s"], 3) if deep["ttft_s"] else None,
                "deep_itl_ms_during_intruder": itl_ms(deep["stamps"], lo, hi),
                "deep_itl_ms_outside": itl_ms([t for t in deep["stamps"] if t < lo or t > hi]),
                "deep_max_gap_ms": round(max((b - a for a, b in zip(deep["stamps"], deep["stamps"][1:])), default=0) * 1000, 1),
                "deep_end_before_intruder_first_token": bool(intr["stamps"]) and deep["end"] <= intr["stamps"][0],
                "server_log": server_gen_tps(args.server_log, lo, hi),
            }
            _, post_turn = turn(args.turn_tokens)
            survived = (cached(post_turn["usage"]) or 0) >= 0.9 * prefix_tokens
            cell["survival"] = {"survived": survived, "ttft_s": round(post_turn["ttft_s"], 3),
                                "cached_tokens": cached(post_turn["usage"]),
                                "prompt_tokens": post_turn["usage"].get("prompt_tokens")}
            if not survived:
                cell["survival"]["reprefill_s"] = round(post_turn["ttft_s"], 2)
            json.dump(cell, open(os.path.join(args.out_dir, f"d{D}-i{I}-{args.regime}.json"), "w"), indent=1)
            summary["cells"].append({k: cell[k] for k in ("depth_label", "intruder_tokens", "prefix_tokens", "cold_prefill_s")}
                                    | {"warm_ttft_s": cell["warm_gate"]["ttft_s"], "warm_hit": ok,
                                       "solo_itl_ms": cell["solo"]["itl_ms"],
                                       "intruder_ttft_s": cell["intrusion"]["intruder_ttft_s"],
                                       "deep_itl_ms_during": cell["intrusion"]["deep_itl_ms_during_intruder"],
                                       "survived": survived, "post_ttft_s": cell["survival"]["ttft_s"]})
            print(f"   I={I:6}: warm {cell['warm_gate']['ttft_s']}s hit={ok} | solo itl {cell['solo']['itl_ms']} ms | "
                  f"intruder ttft {cell['intrusion']['intruder_ttft_s']}s, deep itl during {cell['intrusion']['deep_itl_ms_during_intruder']} ms | "
                  f"survived={survived} post ttft {cell['survival']['ttft_s']}s", flush=True)
            if not survived:
                cold = prime()  # the evicted prefix: re-prime cold for the next intruder (measured again)
                history[-1] = {"role": "assistant", "content": cold["content"]}
                print(f"   re-primed cold: {cold['ttft_s']:.1f}s", flush=True)
            json.dump(summary, open(os.path.join(args.out_dir, f"summary-{args.regime}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
