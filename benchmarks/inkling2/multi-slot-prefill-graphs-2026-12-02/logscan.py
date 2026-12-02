"""Boot facts and per-phase prefill-batch census from a server log (issue #37).
usage: logscan.py <arm> [--json out.json]
Reads /var/tmp/ink-prefill-graph-1202/<arm>-server.log and <arm>-phases.tsv (epoch<TAB>phase, written by suite.sh).
Never echoes log lines that could carry credentials or the argument dump."""
import collections
import datetime
import json
import re
import sys

LOGDIR = "/var/tmp/ink-prefill-graph-1202"
SKIP = re.compile(r"apikey|api-key|bearer|api_key|Authorization|server_args", re.I)
arm = sys.argv[1]
lines = [l.rstrip("\n") for l in open(f"{LOGDIR}/{arm}-server.log", errors="ignore") if not SKIP.search(l)]
facts = {"arm": arm}


def first(pattern, cast=str, which=1):
    for l in lines:
        m = re.search(pattern, l)
        if m:
            return cast(m.group(which))
    return None


facts["max_total_num_tokens"] = first(r"max_total_num_tokens=(\d+)", int)
facts["max_running_requests"] = first(r"max_running_requests=(\d+)", int)
facts["available_gpu_mem_after_boot_gb"] = first(r"available_gpu_mem=([\d.]+) GB", float)
facts["full_layer_tokens"] = first(r"full_layer_tokens=(\d+)", int)
facts["swa_layer_tokens"] = first(r"swa_layer_tokens=(\d+)", int)
m = next((re.search(r"Engine startup timings \(s\): (.*)", l) for l in lines if "Engine startup timings" in l), None)
facts["startup_timings"] = m.group(1) if m else None
caps = []
for l in lines:
    m = re.search(r"TP0 .*Capture (.*?) CUDA graph end\. (.*?)elapsed=([\d.]+) s, mem usage=([\d.]+) GB, avail mem=([\d.]+) GB", l)
    if m:
        caps.append({"graph": m.group(1), "shapes": m.group(2).strip().rstrip(","), "elapsed_s": float(m.group(3)),
                     "mem_gb": float(m.group(4)), "avail_after_gb": float(m.group(5))})
facts["captures_tp0"] = caps
facts["prefill_graph"] = next((c for c in caps if "prefill" in c["graph"]), None)
facts["prefill_disabled_line"] = any("Disable prefill CUDA graph" in l for l in lines)
facts["prefill_slots_line"] = next((re.sub(r"^\[.*?\] ", "", l) for l in lines if "cached-prefix chunks" in l), None)
facts["tracebacks"] = sum(1 for l in lines if "Traceback (most recent call last)" in l)
facts["error_lines"] = sum(1 for l in lines if re.search(r"\bERROR\b|CUDA out of memory|OutOfMemory", l))
warn = collections.Counter()
for l in lines:
    if re.search(r"unguided|fallback|falling back|fall back", l, re.I):
        warn[re.sub(r"\d+", "N", re.sub(r"^\[.*?\] ", "", l))[:160]] += 1
facts["fallback_or_unguided_lines"] = dict(warn)

phases = []
try:
    for l in open(f"{LOGDIR}/{arm}-phases.tsv"):
        t, name = l.rstrip("\n").split("\t")
        phases.append((float(t), name))
except FileNotFoundError:
    pass
census = collections.OrderedDict()
for l in lines:
    m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP0 .*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*cuda graph: (True|False)", l)
    if not m:
        continue
    t = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
    phase = "boot"
    for pt, name in phases:
        if t >= int(pt):
            phase = name
    c = census.setdefault(phase, collections.Counter())
    seqs, toks, graph = int(m.group(2)), int(m.group(3)), m.group(5) == "True"
    c["batches"] += 1
    c["graph"] += graph
    c["le256"] += toks <= 256
    c["le256_one_req"] += toks <= 256 and seqs == 1
    c["le256_multi_req"] += toks <= 256 and seqs > 1
    c["graph_multi_req"] += graph and seqs > 1
    c["multi_req"] += seqs > 1
facts["prefill_batches_by_phase"] = {k: dict(v) for k, v in census.items()}
if "--json" in sys.argv:
    json.dump(facts, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
for k, v in facts.items():
    if k == "prefill_batches_by_phase":
        print("prefill batches by phase (batches / graph / <=256 tok / <=256 one-req / <=256 multi-req / graph multi-req / multi-req):")
        for p, c in v.items():
            print(f"  {p:28} {c.get('batches', 0):5} {c.get('graph', 0):5} {c.get('le256', 0):5} {c.get('le256_one_req', 0):5} "
                  f"{c.get('le256_multi_req', 0):5} {c.get('graph_multi_req', 0):5} {c.get('multi_req', 0):5}")
    elif k == "captures_tp0":
        for c in v:
            print(f"capture: {c['graph']:16} {c['elapsed_s']:6.2f} s {c['mem_gb']:5.2f} GB avail after {c['avail_after_gb']:5.2f} GB  {c['shapes'][:90]}")
    else:
        print(f"{k}: {v}")
