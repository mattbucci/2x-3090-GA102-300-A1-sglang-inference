"""Prefix-cache hits after interleaving: N distinct prompts, then each again; cached_tokens of the repeats.

    cache_interleave_probe.py <port> <n prompts> <words per prompt> <out.json>

The server needs --enable-cache-report. A repeat hits when over 90 % of its prompt is served from the cache. A
single conversation never shows a recurrent-state cache that is too small (issue #42): interleave to see it."""
import json, sys, urllib.request
port, n, words, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
base = f"http://127.0.0.1:{port}"
def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())
model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
text = open("/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference/benchmarks/quality/haystack-platypus.txt").read().split()
def prompt(i):
    return f"Document {i}.\n\n" + " ".join(text[i * 997: i * 997 + words]) + "\n\nIn one sentence, what is this text about?"
def ask(i):
    d = post("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": prompt(i)}], "temperature": 0, "max_tokens": 24})
    u = d["usage"]; return u["prompt_tokens"], (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
first = [ask(i) for i in range(n)]
again = [ask(i) for i in range(n)]
res = {"n": n, "prompt_tokens": first[0][0], "repeat_cached": [c for _, c in again]}
json.dump(res, open(out, "w"))
print(f"n={n} prompt_tokens~{first[0][0]} repeats hit {sum(c > 0.9 * p for p, c in again)}/{n} cached {[c for _, c in again]}")
