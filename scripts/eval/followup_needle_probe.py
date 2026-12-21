#!/usr/bin/env python
"""Follow-up-turn recall at depth: does a short turn on a long cached prefix still read the prefix?

The stock needle probe is one fresh prefill, so it never runs the small-extend path (prefill CUDA graph replay,
split-KV short-turn route). This sends a long first turn (natural haystack with a planted code, answer "OK"), then a
short second turn asking for the code: the second request reuses the cached prefix and extends it by a few dozen
tokens. PASS = the code is in the reply. Depths are approximate (chars per token), the server's prompt_tokens is
recorded; an over-long prompt is skipped with its error.

  python scripts/eval/followup_needle_probe.py --port 23334 --contexts 32768 131072 215000 --out <json>
"""
import argparse, json, os, random, sys

import requests

HAY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "benchmarks", "quality", "haystack-platypus.txt")
AUTH = ({"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"} if os.environ.get("OPENAI_API_KEY") else {})


def chat(base, model, messages, max_tokens):
    r = requests.post(base + "/v1/chat/completions", headers=AUTH, timeout=1800, json={
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}})
    j = r.json()
    if "choices" not in j:
        return None, None, str(j)[:200]
    m = j["choices"][0]["message"]
    return (m.get("content") or "") + (m.get("reasoning_content") or ""), j["usage"]["prompt_tokens"], None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--contexts", type=int, nargs="+", default=[32768, 131072, 215000])
    ap.add_argument("--positions", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--cpt", type=float, default=3.4); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    model = requests.get(base + "/v1/models", headers=AUTH, timeout=30).json()["data"][0]["id"]
    hay = open(HAY).read(); rng = random.Random(11); rows = []
    for ctx in a.contexts:
        need = int(ctx * a.cpt); text = hay
        while len(text) < need: text += "\n\n" + hay
        text = text[:need]
        for pos in a.positions:
            code = f"{rng.randrange(10**6, 10**7)}"
            cut = text.rfind("\n", 0, int(len(text) * pos)) + 1
            doc = text[:cut] + f"\nNote for the auditor: the vault access code is {code}.\n" + text[cut:]
            first = [{"role": "user", "content": doc + "\n\nReply with the single word OK."}]
            ans1, p1, err = chat(base, model, first, 4)
            if err:
                rows.append({"context": ctx, "position": pos, "error": err}); print(f"ctx~{ctx} pos {pos}: SKIP {err[:90]}"); continue
            turn2 = first + [{"role": "assistant", "content": "OK"},
                             {"role": "user", "content": "What is the vault access code from the note? Digits only."}]
            ans2, p2, err = chat(base, model, turn2, 24)
            ok = bool(ans2) and code in ans2
            rows.append({"context": ctx, "position": pos, "prompt_tokens": p1, "turn2_prompt_tokens": p2,
                         "new_tokens": (p2 or 0) - (p1 or 0), "found": ok, "reply": (ans2 or err or "")[:80]})
            print(f"ctx {p1} pos {pos}: {'PASS' if ok else 'FAIL'} (+{(p2 or 0) - (p1 or 0)} tokens) {(ans2 or err or '')[:40]!r}")
    found = sum(1 for r in rows if r.get("found")); total = sum(1 for r in rows if "error" not in r)
    json.dump({"model": model, "found": found, "total": total, "results": rows}, open(a.out, "w"), indent=1)
    print(f"follow-up needle: {found}/{total}")
    sys.exit(0 if total and found == total else 1)


if __name__ == "__main__":
    main()
