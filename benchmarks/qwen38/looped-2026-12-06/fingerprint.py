import hashlib, json, urllib.request
url = "http://localhost:23334/v1/chat/completions"
long_ctx = " ".join(f"Record {i}: the warehouse in sector {i % 37} shipped {i * 7 % 1013} crates on day {i % 365}." for i in range(900))
prompts = [("short", "Explain in two sentences why the sky is blue."),
           ("code", "Write a Python function that merges two sorted lists. Code only."),
           ("long", long_ctx + "\n\nHow many crates did Record 412 report? Answer with the number only.")]
out = {}
for name, p in prompts:
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": p}], "max_tokens": 400, "temperature": 0}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=900))
    m = r["choices"][0]["message"]; text = (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
    out[name] = {"sha": hashlib.sha256(text.encode()).hexdigest()[:12], "prompt_tokens": r["usage"]["prompt_tokens"],
                 "completion_tokens": r["usage"]["completion_tokens"], "tail": (m.get("content") or "")[-60:]}
print(json.dumps(out))
