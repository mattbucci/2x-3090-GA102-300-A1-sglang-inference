#!/usr/bin/env python3
"""Issue #48: one summary of the gap-window runs from the raw logs in this directory.
usage: summarize.py [--json out.json]"""
import argparse
import collections
import json
import os
import re
import time

D = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--json")
args = ap.parse_args()


def jl(name):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def ep(ts):
    return time.mktime(time.strptime(ts, "%Y-%m-%dT%H:%M:%S"))


def nvml_at(rows, t):
    """(counter totals, counters the logger knew) per GPU as of time t. Start rows list every counter the
    logger version reads; `total` rows carry the non-zero ones; the oldest rows only a `delta`."""
    cur, known = {}, {}
    for r in rows:
        if r.get("t", 0) > t:
            break
        if "counters" in r:
            cur = {bdf: dict(c) for bdf, c in r["counters"].items()}
            known = {bdf: set(c) for bdf, c in r["counters"].items()}
        elif "total" in r:
            cur = {bdf: dict(c) for bdf, c in r["total"].items()}
        elif "delta" in r:
            for bdf, d in r["delta"].items():
                for k, v in d.items():
                    cur.setdefault(bdf, {})[k] = cur.get(bdf, {}).get(k, 0) + v
    return cur, known


def nvml_between(rows, t0, t1):
    """Counter increments per GPU between two times. A counter the logger did not read yet at t0 is left out."""
    (a, known), (b, _) = nvml_at(rows, max(t0, rows[0]["t"]) if rows else t0), nvml_at(rows, t1)
    out = {}
    for bdf, c in b.items():
        d = {k: v - a.get(bdf, {}).get(k, 0) for k, v in c.items() if k in known.get(bdf, ()) and v != a.get(bdf, {}).get(k, 0)}
        if d:
            out[bdf] = d
    return out


def watch_flags(rows, t0=None, t1=None):
    """Rows with error flags per chain, and time per link speed, from a pcie_link_errors.py watch log."""
    out = {}
    skip, interval = False, 2.0
    for r in rows:
        if r.get("event") == "start":
            skip, interval = True, r.get("interval", 2.0)
            continue
        if skip:               # first row after a start only clears what was latched before
            skip = False
            continue
        if t0 is not None and not (t0 <= r.get("t", 0) <= t1):
            continue
        for gpu, rec in r.items():
            if not isinstance(rec, dict):
                continue
            o = out.setdefault(gpu, {"rows": 0, "min_at": collections.Counter(), "rows_with_flags": 0, "flags": collections.Counter(), "events": []})
            o["rows"] += 1
            o["min_at"][rec.get("link", "?")] += interval / 60
            ev = {f"{dev[-7:]} {name}": n for dev, c in rec.items() if isinstance(c, dict) and dev != "gap" for name, n in c.items() if name != "training"}
            ev.update({f"{dev[-7:]} {name}": 1 for dev, names in rec.get("gap", {}).items() for name in names})  # set between two bursts
            if ev:
                o["rows_with_flags"] += 1
                o["flags"].update(ev.keys())
                o["events"].append({"ts": r["ts"], "link": rec.get("link"), "flags": sorted(ev)})
            for f in ("gpu_config", "bridge_reset", "error"):
                if f in rec:
                    o["flags"][f] += 1
    for o in out.values():
        o["min_at"] = {k: round(v, 1) for k, v in o["min_at"].items()}
        o["flags"] = dict(o["flags"])
    return out


S = {}
nv = jl("nvml-pex.jsonl")
reqs = jl("wake-requests.jsonl")

# ---- wake test
if reqs:
    t0, t1 = reqs[0]["t0"] - 1, reqs[-1]["t1"] + 30
    lat = sorted(q["t1"] - q["t0"] for q in reqs)
    w = {"requests": len(reqs), "http_200": sum(1 for q in reqs if q.get("status") == 200),
         "latency_s_median": round(lat[len(lat) // 2], 3), "latency_s_max": round(lat[-1], 3),
         "start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(reqs[0]["t0"])),
         "end": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(reqs[-1]["t1"])),
         "driver_counter_increments": nvml_between(nv, t0, t1), "flags": watch_flags(jl("watch-wake.jsonl"))}
    # speed log: per-minute rows and slow trainings inside the wake test
    sp = jl("speed-log.jsonl")
    ports = collections.defaultdict(lambda: {"up": 0, "down": 0, "other_training": 0, "slow": [], "up_ms": []})
    for r in sp:
        if "port" not in r:
            continue
        t = ep(r["ts"])
        if "unusual" in r:
            m = re.search(r"training took ([\d.]+) ms", r["unusual"])
            if m and t0 <= t <= t1:
                ports[r["port"]]["slow"].append(float(m.group(1)))
        elif t0 <= t - 60 and t <= t1:
            p = ports[r["port"]]
            p["up"] += r["up"]
            p["down"] += r["down"]
            p["other_training"] += r["other_training"]
            if r.get("up_ms_median") is not None:
                p["up_ms"].append(r["up_ms_median"])
    for port, p in ports.items():
        ms = sorted(p.pop("up_ms"))
        p["up_ms_minute_medians_min_max"] = [ms[0], ms[-1]] if ms else None
        p["wakeups_needing_a_retry"] = len(p["slow"])        # one failed attempt = 24 ms in training
        p["attempts_needed"] = dict(sorted(collections.Counter(round(x / 24.4) + 1 for x in p["slow"]).items()))
        p["slow_ms_max"] = max(p["slow"]) if p["slow"] else None
        p["slow"] = sorted(p["slow"])
    w["speed_log_200us"] = dict(ports)
    # which requests hit a slow training on a link: latency with and without
    slow_t = [ep(r["ts"]) for r in sp if "unusual" in r and "training took" in r["unusual"]]
    hit = [q["t1"] - q["t0"] for q in reqs if any(abs(t - q["t0"]) <= 1.5 for t in slow_t)]
    miss = [q["t1"] - q["t0"] for q in reqs[1:] if not any(abs(t - q["t0"]) <= 1.5 for t in slow_t)]
    med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None
    w["latency_s_median_with_retry"], w["latency_s_median_without_retry"] = med(hit), med(miss)
    w["n_with_retry"], w["n_without_retry"] = len(hit), len(miss)
    p = os.path.join(D, "speed-wake.json")
    if os.path.exists(p):
        w["speed_full_rate"] = json.load(open(p))
    elif os.path.exists(os.path.join(D, "speed-wake.txt")):
        w["speed_full_rate_text"] = open(os.path.join(D, "speed-wake.txt")).read().strip().splitlines()
    S["wake_test"] = w

# ---- rate windows
for key, name in (("idle_no_server", "rate-idle-noserver.json"), ("idle_server_up", "rate-idle-server.json"), ("decode_10min", "rate-decode.json"),
                  ("swe_lane_10s", "rate-load-1.json"), ("swe_lane_60s", "rate-load-2.json"), ("swe_lane_30s", "rate-load-3.json")):
    p = os.path.join(D, name)
    if os.path.exists(p):
        r = json.load(open(p))
        S.setdefault("rate", {})[key] = {"seconds": r.get("seconds"), "polls": r.get("polls"),
                                          "events": {k: v for k, v in r.get("events", {}).items() if v},
                                          "latched_before_start": {k: v for k, v in r.get("latched_before_start", {}).items() if v}}

# ---- decode load
dl = jl("decode-load.jsonl")
if dl:
    t0, t1 = dl[0]["t0"], dl[-1]["t1"]
    S["decode"] = {"requests": len(dl), "errors": sum(1 for q in dl if "error" in q.get("usage", {})),
                   "completion_tokens": sum(q.get("usage", {}).get("completion_tokens", 0) for q in dl),
                   "seconds": round(t1 - t0, 1), "start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
                   "driver_counter_increments": nvml_between(nv, t0, t1)}
    temps = [r for r in nv if "temp_c" in r and t0 - 5 <= r["t"] <= t1]
    if temps:
        S["decode"]["temp_c_first_last"] = [temps[0]["temp_c"], temps[-1]["temp_c"]]

# ---- stress
for tag in ("1", "2"):
    p = os.path.join(D, f"stress-{tag}.json")
    if os.path.exists(p):
        d = json.load(open(p))
        arms = collections.OrderedDict()
        for r in d["rows"]:
            a = arms.setdefault(r["arm"], {"path": r.get("path"), "passes": 0, "seconds": 0.0, "gib_moved": 0.0, "gib_per_s": [],
                                           "flag_events": collections.Counter(), "driver_counters": collections.Counter()})
            a["passes"] += 1
            a["seconds"] += r["seconds"]
            a["gib_moved"] += r["gib_moved"]
            a["gib_per_s"].append(r["gib_per_s"])
            for bdf, c in r["events"].items():
                a["flag_events"].update({f"{bdf[-7:]} {k}": v for k, v in c.items()})
            for bdf, c in r.get("driver_counters", {}).items():
                a["driver_counters"].update({f"{bdf[-7:]} {k}": v for k, v in c.items()})
        for a in arms.values():
            a["seconds"], a["gib_moved"] = round(a["seconds"], 1), round(a["gib_moved"], 1)
            a["flag_events"], a["driver_counters"] = dict(a["flag_events"]), dict(a["driver_counters"])
        S[f"stress_{tag}"] = {"date": d["date"], "gpus": d["gpus"], "arms": arms}

# ---- lane logs
win = {}
for line in open(os.path.join(D, "window.log")):
    m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (gap open|DONE-window)", line)
    if m:
        win[m.group(2)] = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
lane = jl("watch-lane.jsonl") + jl("watch-lane-2.jsonl")
if lane and "gap open" in win:
    S.setdefault("watch", {})["swe_lane_before_window"] = watch_flags(lane, 0, win["gap open"])
    if "DONE-window" in win:
        after = watch_flags(lane, win["DONE-window"], 1e12)
        if after:
            S["watch"]["swe_lane_after_window"] = after
if jl("watch-boot.jsonl"):
    S.setdefault("watch", {})["boot"] = watch_flags(jl("watch-boot.jsonl"))

# ---- driver counters over everything logged
starts = [r for r in nv if r.get("event") == "start"]
if starts:
    first = starts[0]
    tot = nvml_between(nv, 0, 1e12)
    S["driver_counters"] = {"first_reading": first["ts"], "at_first_reading": first["counters"], "last_row": nv[-1]["ts"],
                            "increments_since": tot}

print(json.dumps(S, indent=1))
if args.json:
    json.dump(S, open(args.json, "w"), indent=1)
