"""Tool-call emission on inkling2-mini: 50 requests that need a tool, tool_choice auto vs required, sampled as served."""
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
base = f"http://127.0.0.1:{port}"
def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())
model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
TOOLS = [
 {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the repository and return its output.",
  "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
 {"type": "function", "function": {"name": "read", "description": "Read a file from the repository.",
  "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["path"]}}},
 {"type": "function", "function": {"name": "edit", "description": "Replace old_string with new_string in a file.",
  "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
]
FILES = ["src/app/config.py", "lib/parser/tokens.py", "tests/test_router.py", "core/cache/lru.py", "tools/migrate.py",
         "pkg/http/client.py", "docs/conf.py", "src/models/user.py", "utils/dates.py", "service/queue/worker.py"]
ASKS = ["Show me what is in {f}.", "Run the test suite and tell me what fails.", "Find every place that imports from {f}.",
        "How many lines does {f} have?", "In {f}, rename the function load to load_all.",]
tasks = [a.format(f=f) for f in FILES for a in ASKS]
SYS = "You are a coding agent working in a repository. You cannot see any file until you use a tool."
res = {}
for choice in ("auto", "required"):
    rows = []
    for t in tasks:
        d = post("/v1/chat/completions", {"model": model, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": t}],
                                          "tools": TOOLS, "tool_choice": choice, "max_tokens": 2000})
        c = d["choices"][0]; m = c["message"]; calls = m.get("tool_calls") or []
        ok = False
        for k in calls:
            try: json.loads(k["function"]["arguments"]); ok = k["function"]["name"] in ("bash", "read", "edit")
            except Exception: ok = False
        text = m.get("content") or ""
        rows.append({"task": t, "calls": len(calls), "valid": ok, "finish": c.get("finish_reason"), "content_chars": len(text),
                     "markup_in_text": any(x in text for x in ("<tool", "<function", "<invoke", '"name": "bash"', "```bash")),
                     "completion_tokens": d["usage"]["completion_tokens"]})
    res[choice] = rows
    n = len(rows)
    print(choice, "structured call", sum(r["calls"] > 0 for r in rows), "/", n, "valid", sum(r["valid"] for r in rows),
          "call written as text", sum(r["calls"] == 0 and r["markup_in_text"] for r in rows),
          "length cut-offs", sum(r["finish"] == "length" for r in rows), "mean completion tokens", round(sum(r["completion_tokens"] for r in rows) / n))
json.dump(res, open(out, "w"), indent=1)
