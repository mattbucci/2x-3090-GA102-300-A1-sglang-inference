# Offline: render an agent turn (auto) and the same conversation + a user turn under "none" (tools kept, as
# serving now passes them), and report the shared token prefix vs the agent turn's length.
import json
from unittest.mock import MagicMock
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_inkling import InklingChatEncodingAdapter
tools = [{"type": "function", "function": {"name": "bash", "description": "Run a command.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Fix the bug."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.py b.py"}]
ad = InklingChatEncodingAdapter(tokenizer=None, reasoning_parser="inkling", tool_call_parser="inkling2", chat_hooks=MagicMock(), spec="inkling2")
def enc(m, tc, keep):
    req = ChatCompletionRequest(model="x", messages=m, tools=tools, tool_choice=tc)
    return ad.encode_messages(messages=[dict(x) for x in m], request=req, tools=tools if keep else None, thinking=True, image_data=[])
a = enc(msgs, "auto", True)
for label, keep in (("none, tools dropped (upstream)", False), ("none, tools kept (patch 140)", True)):
    b = enc(msgs + [{"role": "user", "content": "Write a handoff."}], "none", keep)
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    print(f"{label}: agent turn {len(a)} tokens, compaction {len(b)}, shared prefix {n}")
