# Inkling token count of the probe's replayed prefix for each K (same message builder as the probe).
import json, sys
from sglang.srt.parser.inkling_renderer import render_inkling_messages
L = [json.loads(l) for l in open(sys.argv[1])]
def build(K):
    msgs = [{"role": "system", "content": "You are a coding agent. Use the tools to inspect and edit the repository."}]
    for d in L:
        m = d.get("message") or {}; r = m.get("role")
        if r == "user":
            c = m["content"]; msgs.append({"role": "user", "content": c if isinstance(c, str) else "".join(p.get("text", "") for p in c)})
        elif r == "assistant":
            text = "".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
            think = "".join(p.get("thinking", "") for p in m["content"] if p.get("type") == "thinking")
            calls = [{"id": p["id"], "type": "function", "function": {"name": p["name"], "arguments": json.dumps(p["arguments"])}}
                     for p in m["content"] if p.get("type") == "toolCall"]
            a = {"role": "assistant", "content": text or None, "reasoning_content": think or None}
            if calls: a["tool_calls"] = calls
            msgs.append(a)
        elif r == "toolResult":
            msgs.append({"role": "tool", "tool_call_id": m["toolCallId"],
                         "content": "".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")[:6000]})
        if len(msgs) > K and msgs[-1]["role"] == "tool" and not (len(msgs) > 1 and msgs[-2].get("tool_calls") and len(msgs[-2]["tool_calls"]) > 1):
            break
    return msgs
total = len(build(10**9))
print("messages in session", total)
for K in range(50, total + 1, 25):
    msgs = build(K)
    try:
        n = len(render_inkling_messages(msgs, spec="inkling2"))
    except Exception as e:
        print(K, "render error", repr(e)[:200]); break
    print(K, len(msgs), n, flush=True)
    if n > 175000: break
