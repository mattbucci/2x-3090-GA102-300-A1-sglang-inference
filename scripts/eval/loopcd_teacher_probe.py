#!/usr/bin/env python3
"""Teacher-forced LoopCD instrument: rows with one right next token, read from a stock server and a one-pass server.

    loopcd_teacher_probe.py build --out rows.json [--mmlu 6000]      # needs transformers + datasets
    loopcd_teacher_probe.py collect --rows rows.json --port 23334 --label off --out off.json   # stdlib only
    loopcd_teacher_probe.py sweep off.json one.json [--out summary.json]

Sets: mmlu (answer letter, no reasoning), arith (digits of a product or a sum), copy (lines of a file repeated
verbatim), code (HumanEval canonical solution). Every row is the sampled row of a prefill of the row's prefix, the
form the LoopCD gate validated. `sweep` simulates logit-space guides from the two receipts on the final pass's top
tokens (a token missing from the first pass's list takes that list's smallest logprob, which under-states its boost):
adaptive caps, fixed weights, a plausibility mask, and a gate on first-pass disagreement.
"""
import argparse, glob, json, math, os, random, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

TOP, CONTENT, END = 64, 200_004, 200_010
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LETTERS = "ABCD"


def build(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    rng = random.Random(1130)
    docs = []

    def add(kind, name, ask, answer, keep_from=0):
        text = tok.apply_chat_template([{"role": "user", "content": ask}, {"role": "assistant", "content": answer}],
                                       tokenize=False, reasoning_effort="none")
        ids = tok(text, add_special_tokens=False)["input_ids"]
        start = len(ids) - 1 - ids[::-1].index(CONTENT) + 1
        end = ids.index(END, start)
        enc = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids[start:end], (kind, name)
        cuts = [start + j for j, (s, _) in enumerate(enc["offset_mapping"]) if s >= keep_from]
        docs.append({"set": kind, "doc": name, "ids": ids[:end], "cuts": cuts})

    mmlu = list(load_dataset("cais/mmlu", "all", split="test"))
    for i in sorted(rng.sample(range(len(mmlu)), min(a.mmlu, len(mmlu)))):
        q = mmlu[i]
        ask = "\n".join([q["question"], "", *(f"{l}. {t}" for l, t in zip(LETTERS, q["choices"])), "",
                         "Answer with the letter of the correct option only."])
        add("mmlu", f"{q['subject']}/{i}", ask, LETTERS[q["answer"]])
    for i in range(a.arith):
        if i % 2:
            x, y = rng.randrange(100, 1000), rng.randrange(100, 1000)
            ask, ans = f"What is {x} * {y}? Reply with the number only.", str(x * y)
        else:
            x, y = rng.randrange(10**6, 10**7), rng.randrange(10**6, 10**7)
            ask, ans = f"What is {x} + {y}? Reply with the number only.", str(x + y)
        add("arith", f"{'mul' if i % 2 else 'add'}/{i}", ask, ans)
    files = sorted(glob.glob(os.path.join(REPO, "scripts/bench/*.py")) + glob.glob(os.path.join(REPO, "evals/swebench/*.py")))
    n = 0
    for path in files:
        lines = open(path).read().split("\n")
        if len(lines) < 90 or n >= a.copy:
            continue
        window = lines[20:80]
        numbered = "\n".join(f"{k + 1:3d}  {l}" for k, l in enumerate(window))
        ask = f"Here is part of a file with line numbers:\n\n{numbered}\n\nRepeat lines 21 to 30 exactly, without the line numbers and with nothing else."
        add("copy", os.path.basename(path), ask, "\n".join(window[20:30]))
        n += 1
    he = list(load_dataset("openai/openai_humaneval", split="test"))[: a.code]
    for q in he:
        ask = ("Complete the following Python function. Reply with the complete function in one ```python code block "
               "and nothing else.\n\n" + q["prompt"])
        head = "```python\n" + q["prompt"]
        add("code", q["task_id"], ask, head + q["canonical_solution"].rstrip("\n") + "\n```", keep_from=len(head))
    json.dump({"top": TOP, "docs": docs}, open(a.out, "w"))
    by = {}
    for d in docs:
        by.setdefault(d["set"], [0, 0])
        by[d["set"]][0] += 1
        by[d["set"]][1] += len(d["cuts"])
    print("built:", {k: f"{v[0]} docs, {v[1]} rows" for k, v in by.items()})


def collect(a):
    spec = json.load(open(a.rows))
    base = f"http://127.0.0.1:{a.port}"
    lock, done = threading.Lock(), [0]

    def post(path, body):
        req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=600))

    def one(d):
        rows = []
        for cut in d["cuts"]:
            r = post("/generate", {"input_ids": d["ids"][:cut], "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                                   "return_logprob": True, "top_logprobs_num": spec["top"]})
            m = r["meta_info"]
            rows.append({"set": d["set"], "doc": d["doc"], "cut": cut, "gold": d["ids"][cut],
                         "top": [[t[1], round(t[0], 5)] for t in m["output_top_logprobs"][0]]})
        with lock:
            done[0] += 1
            if done[0] % 500 == 0:
                print(f"{done[0]} / {len(spec['docs'])} docs", file=sys.stderr, flush=True)
        return rows

    with ThreadPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(one, spec["docs"]) for r in rs]
    json.dump({"label": a.label, "top": spec["top"], "rows": rows}, open(a.out + ".tmp", "w"))
    os.replace(a.out + ".tmp", a.out)
    print(f"collected {a.label}: {len(rows)} rows")


def binom_p(k, n):
    """Exact two-sided sign test of k successes in n at 1/2."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


def guide(lr, l1, cfg):
    best = max(lr.values())
    cand = [t for t, l in lr.items() if cfg.get("alpha") is None or l >= best + math.log(cfg["alpha"])]
    pr = sorted((math.exp(l) for l in lr.values()), reverse=True)
    w = cfg["s"] * (1 - (pr[0] - pr[1])) if cfg["mode"] == "adaptive" else cfg["s"]
    if cfg.get("gate") == "disagree" and max(lr, key=lr.get) == max(l1, key=l1.get):
        w = 0.0
    floor = min(l1.values())
    g = {t: lr[t] + w * (lr[t] - l1.get(t, floor)) for t in cand}
    z = math.log(sum(math.exp(v) for v in g.values()))
    return {t: v - z for t, v in g.items()}


def sweep(a):
    fin, one = (json.load(open(p))["rows"] for p in a.files)
    assert len(fin) == len(one) and all(x["doc"] == y["doc"] and x["cut"] == y["cut"] for x, y in zip(fin, one))
    configs = [("final", None), ("first pass", None)]
    for s in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        configs.append((f"adaptive {s}", {"mode": "adaptive", "s": s}))
    for s in (0.25, 0.5, 1.0):
        configs.append((f"adaptive {s} + mask 0.1", {"mode": "adaptive", "s": s, "alpha": 0.1}))
        configs.append((f"adaptive {s}, disagreement only", {"mode": "adaptive", "s": s, "gate": "disagree"}))
    for s in (0.1, 0.2, 0.3, 0.5):
        configs.append((f"fixed {s}", {"mode": "fixed", "s": s}))
        configs.append((f"fixed {s} + mask 0.1", {"mode": "fixed", "s": s, "alpha": 0.1}))
    for s in (-0.25, -0.5):
        configs.append((f"toward first pass {-s}", {"mode": "fixed", "s": s}))
    report = {}
    sets = sorted({r["set"] for r in fin})
    for name in sets + ["all"]:
        idx = [i for i, r in enumerate(fin) if name == "all" or r["set"] == name]
        lrs = [dict(map(tuple, fin[i]["top"])) for i in idx]
        l1s = [dict(map(tuple, one[i]["top"])) for i in idx]
        gold = [fin[i]["gold"] for i in idx]
        base_ok = [max(lr, key=lr.get) == g for lr, g in zip(lrs, gold)]
        margins = []
        for lr in lrs:
            p = sorted((math.exp(l) for l in lr.values()), reverse=True)
            margins.append(p[0] - p[1])
        out = {"rows": len(idx), "first_pass_top1_differs_pct": round(100 * sum(
            max(lr, key=lr.get) != max(l1, key=l1.get) for lr, l1 in zip(lrs, l1s)) / len(idx), 1),
            "rows_margin_under_0.5_pct": round(100 * sum(m < 0.5 for m in margins) / len(idx), 1), "configs": {}}
        for label, cfg in configs:
            ok, lp = [], []
            for lr, l1, g in zip(lrs, l1s, gold):
                d = lr if label == "final" else l1 if label == "first pass" else guide(lr, l1, cfg)
                ok.append(max(d, key=d.get) == g)
                if g in lr and g in l1:
                    lp.append(d.get(g, min(d.values())))
            gain = sum(o and not b for o, b in zip(ok, base_ok))
            loss = sum(b and not o for o, b in zip(ok, base_ok))
            lowm = [(o, b) for o, b, m in zip(ok, base_ok, margins) if m < 0.5]
            out["configs"][label] = {"top1_pct": round(100 * sum(ok) / len(ok), 2), "gained": gain, "lost": loss,
                                     "sign_test_p": round(binom_p(gain, gain + loss), 4),
                                     "gold_mean_logprob": round(sum(lp) / max(1, len(lp)), 4),
                                     "top1_pct_margin_under_0.5": round(100 * sum(o for o, _ in lowm) / max(1, len(lowm)), 2)}
        report[name] = out
        print(f"== {name}: {out['rows']} rows, first pass differs on {out['first_pass_top1_differs_pct']} %, "
              f"{out['rows_margin_under_0.5_pct']} % of rows under margin 0.5")
        for label, c in out["configs"].items():
            print(f"   {label:34s} top-1 {c['top1_pct']:6.2f} %  +{c['gained']:<4d} -{c['lost']:<4d} p={c['sign_test_p']:<7} "
                  f"gold logprob {c['gold_mean_logprob']:8.4f}  low-margin top-1 {c['top1_pct_margin_under_0.5']:6.2f} %")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model-dir", default=os.environ.get("INKLING_MODEL_DIR", "/home/letsrtfm/AI/models/hf-3rdparty/Inkling-2-Mini"))
    b.add_argument("--mmlu", type=int, default=6000)
    b.add_argument("--arith", type=int, default=400)
    b.add_argument("--copy", type=int, default=40)
    b.add_argument("--code", type=int, default=80)
    b.add_argument("--out", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--rows", required=True)
    c.add_argument("--port", type=int, default=23334)
    c.add_argument("--label", required=True)
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--out", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("files", nargs=2)
    s.add_argument("--out")
    a = p.parse_args()
    {"build": build, "collect": collect, "sweep": sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
