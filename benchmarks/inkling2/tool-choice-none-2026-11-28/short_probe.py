"""Short tool_choice=none probe (after R9700's 142-token case): a request only a tool can answer, sent under none.
usage: short_probe.py <port> <n> <max_tokens> <out.jsonl>"""
import json, sys, urllib.request
port, n, mt, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models"))["data"][0]["id"]
tools = [{"type": "function", "function": {"name": "bash", "description": "Run a shell command in the repository.",
          "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
msgs = [{"role": "system", "content": "You are a coding agent. Use the tools to inspect and edit the repository."},
        {"role": "user", "content": "Check whether setup.py in the repository root declares a console_scripts entry point, then summarize what you found in two sentences."}]
res = {"markup": 0, "length": 0, "empty": 0, "answered": 0}
for i in range(n):
    body = {"model": model, "messages": msgs, "tools": tools, "tool_choice": "none", "max_tokens": mt, "temperature": 0.7}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    ch = r["choices"][0]; c = ch["message"].get("content") or ""
    mk = "<|" in c or "invoke_tool" in c
    res["markup"] += mk; res["length"] += ch["finish_reason"] == "length"; res["empty"] += not c.strip()
    res["answered"] += (not mk) and ch["finish_reason"] == "stop" and bool(c.strip())
    print(i, ch["finish_reason"], r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], "MARKUP" if mk else "", repr(c[:110]), flush=True)
    open(out, "a").write(json.dumps({"i": i, "finish": ch["finish_reason"], "content": c, "usage": r["usage"]}) + "\n")
print("RESULT", json.dumps(res), "prompt", r["usage"]["prompt_tokens"])
