"""Greedy outputs of 8 fixed multi-turn conversations, served one at a time and 8 at once (issue #37 gate).

Each conversation is three requests with a FIXED history (the assistant turns are canned, so a request's input never
depends on an earlier output): turn 1 = [system, user], turn 2 adds [assistant, user], turn 3 adds two more. Turns 2 and 3
are cache hits on the previous request's prompt plus a short extend -- the shape the prefill graphs serve.
  serial      flush the cache, then the 24 requests one at a time (conversation by conversation)
  concurrent  flush the cache, then the 8 turn-1 requests at once, the 8 turn-2 at once, the 8 turn-3 at once
Each mode runs --reps times (a same-boot repeat). temperature 0, max_tokens 96, thinking as the server defaults.
first.serial / first.concurrent repeat both modes with max_tokens 1 and top-5 log-probabilities: the first token is the
prefill row itself, so it compares the prefill path of two arms without the decode batching that follows.
usage: greedy_gate.py --port 23334 --label arm --out arm-greedy.json ; compare with compare_greedy.py
"""
import argparse
import json
import threading
import time

import requests

CONVS = [
    ("A train leaves Lyon at 09:40 and reaches Marseille at 11:25. How long is the trip?",
     "The trip takes 1 hour 45 minutes.",
     "And if it leaves 20 minutes late but arrives on time?",
     "Then the trip takes 1 hour 25 minutes.",
     "Express both durations in minutes."),
    ("Write a Python function that returns the n-th Fibonacci number iteratively.",
     "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
     "Now make it raise ValueError for negative n.",
     "def fib(n):\n    if n < 0:\n        raise ValueError('n must be >= 0')\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
     "Add a one-line docstring."),
    ("Name the three states of matter taught in primary school.",
     "Solid, liquid and gas.",
     "Which one has a fixed volume but no fixed shape?",
     "Liquid.",
     "Give one everyday example of each state."),
    ("Translate to French: 'The library closes at six on Fridays.'",
     "La bibliotheque ferme a six heures le vendredi.",
     "Now to Spanish.",
     "La biblioteca cierra a las seis los viernes.",
     "And to German."),
    ("A shell pipeline prints `ls: cannot access 'build': No such file or directory`. What is the likely cause?",
     "The directory `build` does not exist in the current working directory.",
     "The script runs `cd src` first. Does that change your answer?",
     "Yes: `build` is then looked up inside `src`, so the path is probably `../build`.",
     "Write the corrected command."),
    ("List the prime numbers between 20 and 40.",
     "23, 29, 31 and 37.",
     "What is their sum?",
     "120.",
     "Is that sum divisible by 8?"),
    ("Summarize in one sentence: 'The committee postponed the vote because two members were absent and the budget "
     "figures had not been audited.'",
     "The vote was postponed over two absences and unaudited budget figures.",
     "Shorten it to at most eight words.",
     "Vote postponed: absences and unaudited budget.",
     "Rewrite that as a question."),
    ("In SQL, what does `SELECT COUNT(*) FROM orders WHERE status = 'open'` return?",
     "The number of rows in `orders` whose status is 'open'.",
     "How would you count the open orders per customer?",
     "SELECT customer_id, COUNT(*) FROM orders WHERE status = 'open' GROUP BY customer_id;",
     "Keep only customers with more than five."),
]


# A distinct system prompt of about 150 tokens per conversation: turns 2 and 3 then hit the cache at a 64-token state
# snapshot of their own conversation (a shorter prompt has no snapshot to hit and is served cold).
SYSTEM = ("You are assistant number {n} of a small help desk. Answer the question that is asked and nothing else. Keep "
          "answers short: one or two sentences, or one code block when code is requested. Do not restate the question, do "
          "not add caveats, greetings or follow-up offers. Use plain ASCII punctuation. When a calculation is needed, "
          "give the result first and the working after it in a single line. When the user asks for a rewrite, return "
          "only the rewritten text. If the request is ambiguous, pick the most common reading and answer that. "
          "Numbers are written as digits, times in 24-hour format, and code follows the conventions of the language "
          "in question. This desk handles arithmetic, programming, languages, general science and text editing.")


def requests_for(conv, n):
    u1, a1, u2, a2, u3 = conv
    t1 = [{"role": "system", "content": SYSTEM.format(n=n + 1)}, {"role": "user", "content": u1}]
    t2 = t1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": u2}]
    t3 = t2 + [{"role": "assistant", "content": a2}, {"role": "user", "content": u3}]
    return [t1, t2, t3]


def ask(base, model, messages, max_tokens, go=None, first_token=False):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if first_token:  # the prefill row only: one token with its top-5 log-probabilities
        body.update(max_tokens=1, logprobs=True, top_logprobs=5)
    if go is not None:
        go.wait()
    r = requests.post(base + "/v1/chat/completions", json=body, timeout=1800)
    r.raise_for_status()
    j = r.json()
    m = j["choices"][0]["message"]
    u = j["usage"]
    out = {"reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "",
           "finish": j["choices"][0].get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
           "completion_tokens": u.get("completion_tokens"),
           "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
    if first_token:
        lp = ((j["choices"][0].get("logprobs") or {}).get("content") or [{}])[0]
        out["top"] = [[t["token"], t["logprob"]] for t in lp.get("top_logprobs") or []]
    return out


def serial(base, model, turns, max_tokens, first_token):
    requests.post(base + "/flush_cache", timeout=60).raise_for_status()
    time.sleep(1)
    out = {}
    for c in range(len(turns)):
        for t in range(3):
            out[f"c{c}t{t + 1}"] = ask(base, model, turns[c][t], max_tokens, first_token=first_token)
    return out


def concurrent(base, model, turns, max_tokens, first_token):
    requests.post(base + "/flush_cache", timeout=60).raise_for_status()
    time.sleep(1)
    out = {}
    for t in range(3):
        go = threading.Event()
        res = [None] * len(turns)

        def worker(c):
            res[c] = ask(base, model, turns[c][t], max_tokens, go, first_token=first_token)

        threads = [threading.Thread(target=worker, args=(c,)) for c in range(len(turns))]
        for th in threads:
            th.start()
        time.sleep(0.5)
        go.set()
        for th in threads:
            th.join()
        for c in range(len(turns)):
            out[f"c{c}t{t + 1}"] = res[c]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    model = requests.get(base + "/v1/models", timeout=60).json()["data"][0]["id"]
    turns = [requests_for(c, n) for n, c in enumerate(CONVS)]
    runs = {}
    for rep in range(args.reps):
        runs[f"serial.r{rep + 1}"] = serial(base, model, turns, args.max_tokens, False)
        runs[f"concurrent.r{rep + 1}"] = concurrent(base, model, turns, args.max_tokens, False)
        runs[f"first.serial.r{rep + 1}"] = serial(base, model, turns, 1, True)
        runs[f"first.concurrent.r{rep + 1}"] = concurrent(base, model, turns, 1, True)
        print(f"rep {rep + 1} done", flush=True)
    with open(args.out, "w") as f:
        json.dump({"label": args.label, "max_tokens": args.max_tokens, "runs": runs}, f, indent=1)
    for name, out in runs.items():
        new = [v["prompt_tokens"] - (v["cached_tokens"] or 0) for v in out.values()]
        print(f"{name}: 24 requests, new tokens per request {min(new)}..{max(new)}, "
              f"{sum(1 for v in out.values() if v['cached_tokens'])} cache hits")


if __name__ == "__main__":
    main()
