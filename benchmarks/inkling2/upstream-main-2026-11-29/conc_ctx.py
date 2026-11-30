"""n concurrent requests that each hold about CTX tokens of context (a distinct slice of the natural haystack), 256 completion
tokens each (ignore_eos, greedy). Pass 1 primes every prefix (1 token); pass 2 is the measurement, so the prefill is a cache
hit and the wall time is decode. usage: conc_ctx.py <port> <n,n,...> <ctx_tokens>"""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
port, ns, ctx = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
base = f"http://127.0.0.1:{port}"
hay = open("benchmarks/quality/haystack-platypus.txt").read()
chars = ctx * 4
def body(i, max_tokens):
    doc = hay[i * chars:(i + 1) * chars]
    return {"model": "x", "messages": [{"role": "user", "content": doc + f"\n\nSummarize the passage above in detail (request {i})."}],
            "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True}
def one(args):
    i, mt = args
    r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", json.dumps(body(i, mt)).encode(),
                                                                {"Content-Type": "application/json"}), timeout=1800))
    u = r["usage"]; return u["completion_tokens"], u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
for n in ns:
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(one, [(i, 1) for i in range(n)]))
        t0 = time.time(); rows = list(ex.map(one, [(i, 256) for i in range(n)])); dt = time.time() - t0
    toks = sum(r[0] for r in rows)
    print(f"n={n} ctx~{sum(r[1] for r in rows) // n} cached {sum(r[2] for r in rows) / max(1, sum(r[1] for r in rows)):.2f}: total {toks / dt:.1f} tok/s, per request {toks / dt / n:.1f}", flush=True)
