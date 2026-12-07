#!/usr/bin/env python3
"""NVIDIA's own PCIe error counters for the GPU end of each link, read through NVML (no root needed).

scripts/pcie_link_errors.py reads status bits, which only say that an error happened at least once since
the last clear. The NVIDIA driver also keeps counters, so this gives totals since the driver loaded and
true rates. They cover the GPU end only:

    what the GPU's receiver saw (host -> card):   receiver_error, bad_tlp, bad_dllp, lcrc_error, naks_sent,
                                                  lane<N>_error (per lane: which lane is the weak one)
    what its transmitter had to repeat (card -> host): naks_received, replay, replay_rollover
    link retrains:                                 l0_to_recovery (a speed change counts too)

`nvidia-smi pci -gErrCnt` prints the same counters once. scripts/pcie_rm_counters.py reads the ones NVML
leaves out (L1 entries, Recovery from L1, sync header errors).

    python scripts/pcie_nvml_counters.py                       # one reading
    python scripts/pcie_nvml_counters.py check                 # one line per GPU; exit 1 when a link trained below
                                                               # what the card can do or a counter that must stay 0 moved
    python scripts/pcie_nvml_counters.py watch --out F.jsonl   # a row whenever a counter moves, plus a heartbeat;
                                                               # each row: link, temperature, power, the change, the totals

Reading the counters does not clear them and does not touch the status bits the other tool reads.
"""
import argparse
import json
import sys
import time

import pynvml as N

FIELDS = {
    "receiver_error": "NVML_FI_DEV_PCIE_COUNT_RECEIVER_ERROR",
    "bad_tlp": "NVML_FI_DEV_PCIE_COUNT_BAD_TLP",
    "bad_dllp": "NVML_FI_DEV_PCIE_COUNT_BAD_DLLP",
    "lcrc_error": "NVML_FI_DEV_PCIE_COUNT_LCRC_ERROR",
    "naks_sent": "NVML_FI_DEV_PCIE_COUNT_NAKS_SENT",
    "naks_received": "NVML_FI_DEV_PCIE_COUNT_NAKS_RECEIVED",
    "replay": "NVML_FI_DEV_PCIE_REPLAY_COUNTER",
    "replay_rollover": "NVML_FI_DEV_PCIE_REPLAY_ROLLOVER_COUNTER",
    "l0_to_recovery": "NVML_FI_DEV_PCIE_L0_TO_RECOVERY_COUNTER",
    "correctable": "NVML_FI_DEV_PCIE_COUNT_CORRECTABLE_ERRORS",
    "non_fatal": "NVML_FI_DEV_PCIE_COUNT_NON_FATAL_ERROR",
    "fatal": "NVML_FI_DEV_PCIE_COUNT_FATAL_ERROR",
    "unsupported_req": "NVML_FI_DEV_PCIE_COUNT_UNSUPPORTED_REQ",
}
FIELDS = {k: getattr(N, v) for k, v in FIELDS.items() if hasattr(N, v)}
LANE_ERROR = getattr(N, "NVML_FI_DEV_PCIE_COUNT_LANE_ERROR", None)   # one counter per lane: the lane is the field's scope
VALUE = {0: "dVal", 1: "uiVal", 2: "ulVal", 3: "ullVal", 4: "sllVal"}


def gpus():
    out = []
    for i in range(N.nvmlDeviceGetCount()):
        h = N.nvmlDeviceGetHandleByIndex(i)
        bdf = N.nvmlDeviceGetPciInfo(h).busId
        out.append((h, (bdf.decode() if isinstance(bdf, bytes) else bdf)[-12:].lower()))
    return out


def counters(h):
    """Counter name -> value; a counter the driver does not report on this GPU is left out."""
    names, ids = list(FIELDS), list(FIELDS.values())
    if LANE_ERROR is not None:
        lanes = range(N.nvmlDeviceGetCurrPcieLinkWidth(h))
        names += [f"lane{i}_error" for i in lanes]
        ids += [(LANE_ERROR, i) for i in lanes]
    vals = N.nvmlDeviceGetFieldValues(h, ids)
    return {name: int(getattr(v.value, VALUE.get(v.valueType, "ullVal"))) for name, v in zip(names, vals) if v.nvmlReturn == 0}


def link(h):
    try:
        return f"gen{N.nvmlDeviceGetCurrPcieLinkGeneration(h)}x{N.nvmlDeviceGetCurrPcieLinkWidth(h)}"
    except N.NVMLError:
        return "?"


def read_all(devs):
    return {bdf: counters(h) for h, bdf in devs}


def state(devs):
    """Link, temperature and power per GPU, for reading the error times against what the card was doing."""
    out = {"links": {}, "temp_c": {}, "power_w": {}}
    for h, bdf in devs:
        out["links"][bdf] = link(h)
        try:
            out["temp_c"][bdf] = N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)
            out["power_w"][bdf] = round(N.nvmlDeviceGetPowerUsage(h) / 1000)
        except N.NVMLError:
            pass
    return out


def cmd_show(args):
    devs = gpus()
    for h, bdf in devs:
        c = counters(h)
        print(f"{bdf}  link {link(h)}")
        for name, value in c.items():
            if name in FIELDS or value:
                print(f"    {name:16s} {value}")


def cmd_check(args):
    """A link that trained below the card's speed at boot stays there until the next boot, and nothing logs it."""
    bad = 0
    for h, bdf in gpus():
        c = counters(h)
        trained, card = N.nvmlDeviceGetMaxPcieLinkGeneration(h), N.nvmlDeviceGetGpuMaxPcieLinkGeneration(h)
        notes = []
        if trained < card:
            notes.append(f"trained at gen {trained} this boot, the card can do gen {card} (a reboot retrains the link, unless the host port is the limit)")
        notes += [f"{k} {c[k]}" for k in ("replay_rollover", "naks_received", "replay", "non_fatal", "fatal") if c.get(k)]
        print(f"{bdf}  gen {trained} of {card}, x{N.nvmlDeviceGetCurrPcieLinkWidth(h)}  receiver_error {c.get('receiver_error', '?')}  "
              f"bad_tlp {c.get('bad_tlp', '?')}  l0_to_recovery {c.get('l0_to_recovery', '?')}  {'NOT OK: ' + '; '.join(notes) if notes else 'ok'}")
        bad += bool(notes)
    return 1 if bad else 0


def cmd_watch(args):
    devs = gpus()
    prev, last_row = read_all(devs), 0.0
    with open(args.out, "a", buffering=1) as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "t": round(time.time(), 3), "event": "start",
                            "interval": args.interval, "counters": prev, **state(devs)}) + "\n")
        while True:
            time.sleep(args.interval)
            try:
                cur = read_all(devs)
            except N.NVMLError as exc:  # a GPU off the bus shows up here
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "t": round(time.time(), 3), "error": repr(exc)[:200]}) + "\n")
                continue
            delta = {bdf: {k: v - prev.get(bdf, {}).get(k, v) for k, v in c.items() if v != prev.get(bdf, {}).get(k, v)} for bdf, c in cur.items()}
            delta = {bdf: d for bdf, d in delta.items() if d}
            now = time.time()
            if delta or now - last_row >= args.heartbeat:
                row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "t": round(now, 3), **state(devs)}
                if delta:
                    row["delta"] = delta
                # running totals in every row, so the increase between any two rows needs no summing
                row["total"] = {bdf: {k: v for k, v in c.items() if v} for bdf, c in cur.items()}
                f.write(json.dumps(row) + "\n")
                last_row = now
            prev = cur


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    w = sub.add_parser("watch", help="log counter changes to a JSONL file until killed")
    w.add_argument("--out", required=True)
    w.add_argument("--interval", type=float, default=1.0, help="seconds between readings")
    w.add_argument("--heartbeat", type=float, default=60.0, help="write a row at least this often")
    sub.add_parser("check", help="one line per GPU, exit 1 when a link is below the card's speed or a must-be-zero counter moved")
    args = ap.parse_args()
    N.nvmlInit()
    try:
        return {"watch": cmd_watch, "check": cmd_check}.get(args.cmd, cmd_show)(args)
    except KeyboardInterrupt:
        pass
    finally:
        N.nvmlShutdown()


if __name__ == "__main__":
    sys.exit(main())
