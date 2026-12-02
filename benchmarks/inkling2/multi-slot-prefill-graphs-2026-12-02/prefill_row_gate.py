"""Prefill-row gate (issue #37): the next-token row a prefill returns, one request at a time and 8 in one batch.

A chat request's first token is a structural token with probability 1, and everything after it comes from decode
steps, so a chat transcript says little about the prefill path of a batch. Here the server's native /generate takes
raw text, so the FIRST generated token is the prefill row of free text; it is returned with its top-5 log-probabilities
(max_new_tokens 1, temperature 0). Four request sets of 8 texts each:
  s1  short cold prompts (about 10-25 tokens each: 8 of them fit one 256-token bucket)
  s2  medium cold prompts (about 70-110 tokens)
  s3  s2 + a short continuation (a cache hit at s2's 64-token state snapshot plus a short extend)
  s4  s3 + another short continuation
  serial  flush, then every text of s1..s4 on its own (single-request prefill batches)
  serial-rev  the same, each set in reverse order: every request has the cache state it had in serial but follows a
          different request, so a graph replay that leaked the previous request's rows or slots would move its row
  batch   flush, then each set as ONE /generate call with a list of 8 texts (multi-request prefill batches)
Each mode runs --reps times. Half the texts end where the next token is certain (a garbage row would move those),
half where it is open (those move with any numeric difference between two paths: benchmarks/inkling2/
decode-vs-prefill-2026-11-30/README.md). usage: prefill_row_gate.py --port 23334 --out arm-rows.json; compare with
compare_rows.py.
"""
import argparse
import json
import time

import requests

S1 = [
    "The capital of France is",
    "Two plus two equals",
    "The opposite of hot is",
    "Monday, Tuesday, Wednesday, Thursday,",
    "My favourite colour is",
    "The best way to spend a rainy afternoon is to",
    "Once upon a time there was a",
    "The first thing I noticed about the house was the",
]
S2 = [
    "The Pacific is the largest of the world's oceans. It lies between Asia and Australia on one side and the Americas "
    "on the other, and it covers about one third of the surface of the planet. The Atlantic is the second largest. "
    "It lies between Europe and Africa on one side and the Americas on the other. So, of the two oceans, the larger "
    "one is the",
    "A week has seven days: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday and Sunday. A year has twelve "
    "months: January, February, March, April, May, June, July, August, September, October, November and December. "
    "The month that comes right after March is",
    "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n\n\n"
    "def div(a, b):\n    if b == 0:\n        raise ZeroDivisionError('division by zero')\n    return a / b\n\n\n"
    "def square(a):\n    return mul(a,",
    "Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius at sea level. Iron melts at about 1538 "
    "degrees Celsius, and gold melts at about 1064 degrees Celsius. Between the freezing point and the boiling point "
    "of water there are therefore exactly one hundred degrees. In Fahrenheit, water freezes at 32 degrees and boils at",
    "The village had one street, and on that street there was a bakery, a post office and a small school. Every "
    "morning the baker opened his shop before sunrise, and the smell of bread reached the houses at the far end of "
    "the street. People who came to buy bread usually stayed to talk, and what they liked to talk about most was",
    "When I think about the places I have lived, the one I miss most is not the largest or the most comfortable. It "
    "was a small flat above a shop, cold in winter and loud in summer, and yet I remember it more fondly than any "
    "house I have had since. What made it special, I think, was",
    "There are many ways to learn a new language. Some people take classes, some people move abroad, and some people "
    "simply read and listen for hours every day. Each method has its strengths and its weaknesses, and no single one "
    "works for everybody. If I had to recommend only one of them to a beginner, I would probably suggest",
    "The meeting started late because the projector would not turn on. Someone went to find a cable, someone else "
    "opened the windows, and the rest of us looked at our phones. When the slides finally appeared on the wall, the "
    "first thing the manager said was",
]
S3_TAIL = [
    " Pacific. The smaller one is the",
    " April, and the month right after April is",
    " a)\n\n\ndef cube(a):\n    return mul(a, mul(a,",
    " 212 degrees. The difference between those two numbers is",
    " the weather. On that particular morning, however, they talked about",
    " the view from the kitchen window, which looked out over",
    " reading, because",
    " that we were out of time. Then he",
]
S4_TAIL = [
    " Atlantic. The ocean between Africa and Australia is the",
    " May. The last month of the year is",
    " a))\n\n\ndef is_even(n):\n    return n % 2 ==",
    " 180. Half of that is",
    " the new teacher, who had arrived the night before from",
    " a row of chestnut trees. In autumn the",
    " it costs almost nothing and you can do it",
    " laughed and asked whether anyone had",
]
SETS = {"s1": S1, "s2": S2, "s3": [a + b for a, b in zip(S2, S3_TAIL)],
        "s4": [a + b + c for a, b, c in zip(S2, S3_TAIL, S4_TAIL)]}


def generate(base, text):
    body = {"text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
            "return_logprob": True, "top_logprobs_num": 5}
    r = requests.post(base + "/generate", json=body, timeout=600)
    r.raise_for_status()
    j = r.json()
    rows = []
    for item in j if isinstance(j, list) else [j]:
        m = item["meta_info"]
        rows.append({"top": [[t[1], t[0]] for t in m["output_top_logprobs"][0]],  # [token id, logprob]
                     "prompt_tokens": m["prompt_tokens"], "cached_tokens": m.get("cached_tokens") or 0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    runs = {}
    for rep in range(args.reps):
        for mode in ("serial", "serial-rev", "batch"):
            requests.post(base + "/flush_cache", timeout=60).raise_for_status()
            time.sleep(1)
            out = {}
            for name, texts in SETS.items():
                if mode == "batch":
                    rows = generate(base, texts)
                elif mode == "serial-rev":  # the same requests, each after a different neighbour
                    rows = [generate(base, t)[0] for t in reversed(texts)][::-1]
                else:
                    rows = [generate(base, t)[0] for t in texts]
                for i, row in enumerate(rows):
                    out[f"{name}.{i}"] = row
            runs[f"{mode}.r{rep + 1}"] = out
    with open(args.out, "w") as f:
        json.dump({"label": args.label, "runs": runs}, f, indent=1)
    for name, out in runs.items():
        new = [v["prompt_tokens"] - v["cached_tokens"] for v in out.values()]
        print(f"{name:14}: 32 rows, new tokens per request {min(new)}..{max(new)}, cache hits {sum(1 for v in out.values() if v['cached_tokens'])}")


if __name__ == "__main__":
    main()
