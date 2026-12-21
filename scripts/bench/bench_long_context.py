#!/usr/bin/env python3
"""Long-context single-user sweep (1K → 256K).

Uses sglang.benchmark.serving with random prompts to measure TPOT/TTFT at long
context (the fleet instrument), or — with --prompt-source natural — a natural-text
prompt (the Open-Platypus haystack) streamed through /v1/chat/completions with a
cache flush before every point: TTFT = first streamed token, TPOT = the remaining
output tokens. Random prompts make a speculative-decoding draft near-perfect and
the output degenerate (qwen38 DSpark read 230 tok/s at 262K that way), so a spec
arm is only measurable on natural text; on a plain arm the two agree within a
few percent. Writes JSON matching the format consumed by generate_charts.py so
results drop straight into README tables.

Usage: python bench_long_context.py --port 23334 --name "Devstral-24B 262K" \\
           --max-context 262144 --output benchmarks/devstral-24b/long-context.json
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import requests

NATURAL_HAYSTACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks", "quality", "haystack-platypus.txt")


DEFAULT_CONTEXTS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 196608, 262144]

# A docker-served (secure-launch) server requires a bearer on every endpoint
# but /health and /metrics. sglang.benchmark.serving reads OPENAI_API_KEY; mirror
# SGLANG_API_KEY into it so one variable drives both halves of the instrument.
if os.environ.get("SGLANG_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.environ["SGLANG_API_KEY"]
AUTH = ({"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        if os.environ.get("OPENAI_API_KEY") else {})


def run_bench(base_url, model, input_len, output_len, tokenizer=None):
    cmd = [
        # sglang.benchmark.serving on v0.5.23 too; v1.0.0 dropped the sglang.benchmark.serving shim
        sys.executable, "-m", "sglang.benchmark.serving",
        "--backend", "sglang",
        "--base-url", base_url,
        "--model", model,
        "--dataset-name", "random",
        "--random-input-len", str(input_len),
        "--random-output-len", str(output_len),
        "--num-prompts", "1",
        "--request-rate", "1",
        # range_ratio=0 (upstream default) draws the prompt length UNIFORM in
        # [1, input_len] — a "250K" point can silently measure 60K. Pin exact.
        # (Found 2026-07-14: server-side prefill ground truth showed 121,922
        # total tokens across a 2048+131072+250000 sweep.)
        "--random-range-ratio", "1",
        "--disable-tqdm",
    ]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    text = out.stdout + out.stderr
    metrics = {}
    # bench_serving prints lines like "Mean TPOT (ms):                 11.26"
    NUM = r"([\d.]+)"
    for line in text.splitlines():
        if "Total input tokens" in line:
            m = re.search(NUM + r"\s*$", line)
            if m:
                metrics["actual_input_tokens"] = int(float(m.group(1)))
        elif "Mean TPOT" in line:
            m = re.search(NUM + r"\s*$", line)
            if m:
                metrics["tpot_ms"] = float(m.group(1))
        elif "Mean TTFT" in line:
            m = re.search(NUM + r"\s*$", line)
            if m:
                metrics["ttft_ms"] = float(m.group(1))
        elif "Output token throughput" in line:
            m = re.search(NUM + r"\s*$", line)
            if m:
                metrics["throughput"] = float(m.group(1))
    if "tpot_ms" in metrics and metrics["tpot_ms"] > 0:
        metrics["tok_per_sec"] = round(1000.0 / metrics["tpot_ms"], 1)
    return metrics if metrics else {"error": "parse failed", "raw": text[-2000:]}

_NATURAL = {"text": None, "cpt": 3.4}


def _natural_prompt(approx_tokens, cpt):
    if _NATURAL["text"] is None:
        _NATURAL["text"] = open(os.environ.get("BENCH_HAYSTACK", NATURAL_HAYSTACK)).read()
    text = _NATURAL["text"]
    need = int(approx_tokens * cpt)
    while len(text) < need:
        text += "\n\n" + text
    return text[:need] + "\n\nSummarize the passage above in one paragraph."


def run_natural(base_url, model, input_len, output_len, flush=True):
    """One streamed chat completion on natural text sized to input_len tokens (rescaled
    from the server's own token count when the window overflows). Fresh prefill: the
    radix cache is flushed first. Returns the same metric keys as run_bench."""
    if flush:
        # A server started with --admin-api-key rejects an unauthenticated flush; the point then reuses the previous
        # point's prefix and its TTFT is a cache hit. ADMIN_API_KEY supplies the key; a failed flush is an error.
        admin = os.environ.get("ADMIN_API_KEY")
        headers = {"Authorization": f"Bearer {admin}"} if admin else AUTH
        code = requests.post(f"{base_url}/flush_cache", timeout=30, headers=headers).status_code
        if code != 200:
            raise RuntimeError(f"/flush_cache returned HTTP {code}: the point would not be a fresh prefill "
                               "(set ADMIN_API_KEY for a server started with --admin-api-key)")
    url = f"{base_url}/v1/chat/completions"
    for _attempt in range(4):
        body = {"model": model, "messages": [{"role": "user", "content": _natural_prompt(input_len, _NATURAL["cpt"])}],
                "max_tokens": output_len, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}, "ignore_eos": True,
                "chat_template_kwargs": {"enable_thinking": False},
                # a spec arm's tok/s = acceptance x cycle time; record both, plus an output hash
                # that tells whether two stacks decoded the same continuation
                "return_spec_tokens_details": True}
        t0 = time.perf_counter(); t_first = None; n_out = 0; usage = None; err = None
        text, spec = [], None
        try:
            with requests.post(url, json=body, stream=True, timeout=max(1800, input_len // 100), headers=AUTH) as r:
                if r.status_code != 200:
                    err = r.text[:300]
                else:
                    for line in r.iter_lines():
                        if not line or not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            break
                        j = json.loads(data)
                        if j.get("usage"):
                            usage = j["usage"]
                        spec = (j.get("sglext") or {}).get("spec_tokens_details") or spec
                        for ch in j.get("choices") or []:
                            d = ch.get("delta") or {}
                            if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                                if t_first is None:
                                    t_first = time.perf_counter()
                                n_out += 1
                                text.append(d.get("content") or d.get("reasoning_content") or "")
                t_end = time.perf_counter()
        except Exception as e:
            return {"error": str(e)[:200]}
        if err:
            # v1.0.0 + patch 107: "input (N tokens)"; v1.0.1 upstream wording: "Input length (N tokens)"
            m = re.search(r"[Ii]nput(?: length)? \((\d+) tokens\)", err)
            if m:   # window overflow: the server names the true count — rescale chars/token and retry
                _NATURAL["cpt"] = _NATURAL["cpt"] * input_len / int(m.group(1)) * 0.995
                continue
            return {"error": err}
        if t_first is None or usage is None:
            return {"error": "no streamed tokens / no usage"}
        n_tok = usage.get("completion_tokens") or n_out
        ttft = (t_first - t0) * 1000
        tpot = ((t_end - t_first) * 1000 / (n_tok - 1)) if n_tok > 1 else 0.0
        actual = usage.get("prompt_tokens")
        if actual:   # converge chars/token from the server's own count
            _NATURAL["cpt"] = _NATURAL["cpt"] * input_len / actual
        out = {"actual_input_tokens": actual, "ttft_ms": round(ttft, 2), "tpot_ms": round(tpot, 2),
               "throughput": round(n_tok / (t_end - t0), 2), "tok_per_sec": round(1000.0 / tpot, 1) if tpot > 0 else None,
               "completion_tokens": n_tok, "decode_ms": round((t_end - t_first) * 1000, 1),
               "output_sha1": hashlib.sha1("".join(text).encode()).hexdigest()[:12]}
        if isinstance(spec, dict) and spec.get("spec_verify_ct"):
            out["spec_accept_length"] = round(spec.get("spec_accept_length") or 0.0, 3)
            out["spec_verify_ct"] = spec["spec_verify_ct"]
        return out
    return {"error": "could not fit the prompt into the window after 4 rescales"}


def server_model(base_url):
    r = requests.get(f"{base_url}/v1/models", timeout=5, headers=AUTH)
    return r.json()["data"][0]["id"]


def server_context_length(base_url):
    """Declared --context-length from the live server. A point at exactly this
    value leaves no room for output tokens: input+output overflows the window,
    the request degenerates (TTFT 0.0) and reports artifact tok/s (the 2026-07-14
    second depth bug — surfaced once range_ratio=1 made prompts hit full length)."""
    for ep in ("/server_info", "/get_server_info"):
        try:
            j = requests.get(f"{base_url}{ep}", timeout=10, headers=AUTH).json()
            v = j.get("context_length") or j.get("max_context_len")
            if isinstance(v, int) and v > 0:
                return v
        except Exception:
            continue
    return None


def server_max_tokens(base_url):
    """Real KV-pool capacity (max_total_num_tokens) from the live server, so we
    never bench a context the pool can't hold. An over-cap prompt is rejected /
    never decodes at that length, and bench_serving then logs an artifact tok/s
    (gemma4-26b "75 tok/s @262K" vs 34 @1K). Returns None if unavailable."""
    for ep in ("/server_info", "/get_server_info"):   # /server_info current; other deprecated
        try:
            j = requests.get(f"{base_url}{ep}", timeout=5, headers=AUTH).json()
            v = j.get("max_total_num_tokens")
            if isinstance(v, int) and v > 0:
                return v
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-context", type=int, default=262144)
    ap.add_argument("--output-tokens", type=int, default=100)
    ap.add_argument("--contexts", type=int, nargs="*", default=None,
                    help="Override context list")
    ap.add_argument("--output", default=None)
    ap.add_argument("--tokenizer", default=None,
                    help="Tokenizer path. Required when the served model name "
                         "(--served-model-name on launch.sh) is not a valid HF "
                         "repo id or local path — bench_serving uses --model to "
                         "load the tokenizer.")
    ap.add_argument("--prompt-source", choices=["random", "natural"], default="random",
                    help="random = sglang.benchmark.serving random tokens (fleet instrument); natural = "
                         "haystack text streamed through chat completions, cache flushed per point "
                         "(the only honest instrument for a speculative-decoding arm)")
    args = ap.parse_args()
    natural = args.prompt_source == "natural"

    base = f"http://localhost:{args.port}"
    try:
        requests.get(f"{base}/health", timeout=5)
    except Exception as e:
        print(f"Server not reachable on port {args.port}: {e}", file=sys.stderr)
        sys.exit(1)

    model = server_model(base)
    requested = args.contexts or [c for c in DEFAULT_CONTEXTS if c <= args.max_context]
    max_kv = server_max_tokens(base)
    ctx_len = server_context_length(base)
    if max_kv:
        usable = max_kv - args.output_tokens - 256   # headroom: output + scaffolding
        if ctx_len:
            # input + output must fit the declared context window too
            usable = min(usable, ctx_len - args.output_tokens - 128)
        contexts = sorted({min(c, usable) for c in requested if min(c, usable) > 0})
        dropped = [c for c in requested if c > usable]
        if dropped:
            print(f"NOTE: KV pool max_total_num_tokens={max_kv}; capping input sweep "
                  f"at {usable} usable tokens. Dropping over-cap contexts {dropped} "
                  f"(they can't fit the pool and would log artifact tok/s).")
    else:
        contexts = requested
        print("WARN: couldn't read max_total_num_tokens (no /get_server_info); "
              "benching the full requested range — distrust any non-falling tok/s.")

    print(f"=== {args.name} ({model}) ===")
    print(f"Contexts: {contexts}  (output tokens: {args.output_tokens}, KV pool: {max_kv})\n")

    print("Warmup (3x 128-in 10-out)...")
    for _ in range(3):
        if natural:
            run_natural(base, model, 128, 10, flush=False)
        else:
            run_bench(base, model, 128, 10, tokenizer=args.tokenizer)

    results = []
    for ctx in contexts:
        print(f"  ctx={ctx:>6}: ", end="", flush=True)
        m = (run_natural(base, model, ctx, args.output_tokens) if natural
             else run_bench(base, model, ctx, args.output_tokens, tokenizer=args.tokenizer))
        if m.get("ttft_ms", 1) == 0.0 or "tpot_ms" not in m:
            print(f"  WARN: ctx={ctx} produced a degenerate measurement (ttft=0 / "
                  f"no TPOT) — marking invalid", flush=True)
            m["invalid"] = True
        actual = m.get("actual_input_tokens")
        if actual is not None and actual < 0.95 * ctx:
            print(f"  WARN: requested ctx={ctx} but server saw {actual} input tokens "
                  f"({100*actual/ctx:.0f}%) — depth label unreliable", flush=True)
            m["depth_shortfall"] = True
        if "error" in m:
            print(f"ERROR ({m.get('error')})")
            results.append({"context": ctx, **m})
            break
        print(f"TPOT={m['tpot_ms']:.1f}ms  TTFT={m['ttft_ms']:.0f}ms  {m['tok_per_sec']:.1f} tok/s"
              + (f"  accept {m['spec_accept_length']:.2f} ({m['spec_verify_ct']} verifies)" if "spec_verify_ct" in m else ""))
        results.append({"context": ctx, **m})

    payload = {
        "model": args.name,
        "engine": "SGLang",
        "hardware": "2x RTX 3090 TP=2",
        "benchmark_tool": "bench_long_context natural-text (chat stream, cache flushed per point)" if natural else "sglang.benchmark.serving",
        "prompt_source": args.prompt_source,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_tokens": args.output_tokens,
        "max_total_num_tokens": max_kv,
        "context_sweep": results,
    }
    out_path = args.output or f"benchmarks/{args.name.replace(' ', '_').lower()}_long_context.json"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
