#!/usr/bin/env python3
"""PCIe link stress with error counting: saturate one direction of one GPU link at a time and count the
link errors that traffic provokes.

A serving load moves tens of MB/s over each link. This drives each link at its ceiling instead, reads the
error status registers with scripts/pcie_link_errors.py (run through `sudo -n`, so sudo must not ask for a
password) and takes the NVIDIA driver's own counters before and after each arm (scripts/pcie_nvml_counters.py).

Arms (each --seconds long, one at a time, nothing else on the GPUs):
    idle        nothing running: the NVIDIA driver parks an idle card's link at 2.5 GT/s
    busy        a light compute loop on every GPU, no bulk transfer: links at full speed, almost no traffic
    h2d:<g>     pinned host buffer -> GPU g        (host to card on g's link)
    d2h:<g>     GPU g -> pinned host buffer        (card to host on g's link)
    p2p:<a>><b> GPU a -> GPU b                     (card to host on a's link, host to card on b's link)
The compute loop also runs in the transfer arms, so both links sit at their full speed in every arm but
`idle` and the link that carries no transfer gives a second floor reading.

With an NVLink bridge between two cards a GPU-to-GPU copy rides the bridge and never touches the PCIe
links. The row then says `nvlink` and is one more floor reading; only h2d and d2h load the PCIe links.

    PYTHONNOUSERSITE=1 python scripts/bench/pcie_link_stress.py --seconds 20 --json out.json

What traffic can and cannot provoke: a link at full speed carries symbols whether or not there is traffic
(unless ASPM puts it to sleep), so the number of bit errors follows the time at that speed and not the
load. Load changes what a bit error turns into: a bad packet that is sent again (under load) instead of a
receiver error and a pass through Recovery (idle symbols). A link that errors once in minutes needs hours
at full speed, not a heavier load; use the loggers for that.

The flag counts are events (a status bit found set in a read-and-clear loop), so they are lower bounds.
The driver counters are true counts for the GPU end. Which device logs an error says which direction
failed: see the docstring of scripts/pcie_link_errors.py.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import torch  # noqa: E402

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(SCRIPTS, "pcie_link_errors.py")
sys.path.insert(0, SCRIPTS)
try:
    import pynvml  # noqa: E402
    import pcie_nvml_counters as driver  # noqa: E402
except ImportError:  # no NVML bindings: flags only
    pynvml = driver = None


def count_errors(seconds):
    # A directory of our own: root may not create a file over one we own in a sticky /tmp.
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rate.json")
        subprocess.run(["sudo", "-n", sys.executable, TOOL, "rate", "--seconds", str(seconds), "--json", out],
                       check=True, stdout=subprocess.DEVNULL)
        return json.load(open(out))


def nvlink_peers(handle):
    """PCI addresses of the GPUs this one reaches over an active NVLink."""
    peers = set()
    for i in range(getattr(pynvml, "NVML_NVLINK_MAX_LINKS", 18)):
        try:
            if pynvml.nvmlDeviceGetNvLinkState(handle, i):
                bdf = pynvml.nvmlDeviceGetNvLinkRemotePciInfo(handle, i).busId
                peers.add((bdf.decode() if isinstance(bdf, bytes) else bdf)[-12:].lower())
        except pynvml.NVMLError:
            break
    return peers


def mover(src, dst, stop, moved):
    nbytes = src.numel() * src.element_size()
    devs = [t.device for t in (src, dst) if t.is_cuda]
    while not stop.is_set():
        dst.copy_(src)
        for dev in devs:
            torch.cuda.synchronize(dev)
        moved[0] += nbytes


def busy_loop(dev, stop):
    """Keep a GPU out of its idle state so the driver holds the link at full speed."""
    a = torch.randn(4096, 4096, device=dev)
    while not stop.is_set():
        (a @ a).sum().item()
        time.sleep(0.005)


def link_speeds(bdfs):
    """Negotiated speed per GPU right now."""
    out = []
    for bdf in bdfs:
        try:
            out.append(open(f"/sys/bus/pci/devices/{bdf}/current_link_speed").read().split()[0])
        except (OSError, IndexError):
            out.append("?")
    return out


def run_arm(name, path, src, dst, seconds, bdfs=(), busy_devs=(), nvml_devs=()):
    stop, moved = threading.Event(), [0]
    threads = [threading.Thread(target=busy_loop, args=(dev, stop), daemon=True) for dev in busy_devs]
    if src is not None:
        threads.append(threading.Thread(target=mover, args=(src, dst, stop, moved), daemon=True))
    for th in threads:
        th.start()
    if threads:
        time.sleep(3.0)  # let the links come up to speed and the copy loop reach its rate before the count starts
    speed0 = link_speeds(bdfs)
    before = driver.read_all(nvml_devs) if nvml_devs else {}
    b0, t0, wall0 = moved[0], time.perf_counter(), time.time()
    try:
        res = count_errors(seconds)
    finally:
        b1, t1 = moved[0], time.perf_counter()
        after = driver.read_all(nvml_devs) if nvml_devs else {}
        speed1 = link_speeds(bdfs)
        stop.set()
        for th in threads:
            th.join()
    gib = (b1 - b0) / 2**30
    counted = {bdf: {k: v - before[bdf][k] for k, v in c.items() if v != before.get(bdf, {}).get(k, v)} for bdf, c in after.items()}
    # `training` is not an error: it counts the polls that caught a root port mid-retrain (a speed change).
    events = {bdf: {k: v for k, v in c.items() if k != "training"} for bdf, c in res["events"].items()}
    row = {"arm": name, "path": path, "t0": round(wall0, 3), "seconds": round(t1 - t0, 2), "gib_moved": round(gib, 1),
           "gib_per_s": round(gib / (t1 - t0), 2), "link_gt_s_start": speed0, "link_gt_s_end": speed1,
           "polls": res["polls"], "events": {k: v for k, v in events.items() if v},
           "training_polls": {bdf: c["training"] for bdf, c in res["events"].items() if c.get("training")},
           "latched_before_start": {k: v for k, v in res["latched_before_start"].items() if v},
           "driver_counters": {bdf: d for bdf, d in counted.items() if d}}
    ev = "; ".join(f"{bdf} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) for bdf, c in row["events"].items())
    dc = "; ".join(f"{bdf} " + ", ".join(f"{k} +{v}" for k, v in sorted(c.items())) for bdf, c in row["driver_counters"].items())
    print(f"{name:8s} {path:6s} {row['gib_per_s']:6.2f} GiB/s {row['gib_moved']:7.1f} GiB  links {'/'.join(speed0)} -> {'/'.join(speed1)} GT/s  "
          f"flags: {ev or 'none'}  driver counters: {dc or 'unchanged' if nvml_devs else 'n/a'}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=20.0, help="count window per arm")
    ap.add_argument("--size-mb", type=int, default=1024, help="transfer buffer size")
    ap.add_argument("--arms", default="idle,busy,h2d,d2h,p2p", help="comma list of arm kinds to run")
    ap.add_argument("--repeat", type=int, default=1, help="passes over the arm list")
    ap.add_argument("--json", help="write the rows to this file (rewritten after every arm)")
    args = ap.parse_args()
    kinds = args.arms.split(",")
    n = torch.cuda.device_count()
    if n == 0:
        sys.exit("no CUDA device visible")
    size = args.size_mb * 2**20
    host = torch.empty(size, dtype=torch.uint8).pin_memory()
    host.random_(0, 256)
    gpu = [torch.empty(size, dtype=torch.uint8, device=f"cuda:{g}").copy_(host) for g in range(n)]
    devs = [f"cuda:{g}" for g in range(n)]
    gpus = [{"index": g, "name": torch.cuda.get_device_properties(g).name,
             "bdf": subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", "-i", str(g)],
                                   capture_output=True, text=True).stdout.strip()} for g in range(n)]
    bdfs = [g["bdf"][-12:].lower() for g in gpus]  # nvidia-smi prints an 8-digit domain, sysfs a 4-digit one
    nvml_devs, peers = [], {}
    if driver:
        pynvml.nvmlInit()
        nvml_devs = [d for d in driver.gpus() if d[1] in bdfs]
        peers = {bdf: sorted(nvlink_peers(h)) for h, bdf in nvml_devs}
    for g in gpus:
        g["nvlink_peers"] = peers.get(g["bdf"][-12:].lower(), [])
    print("GPUs: " + "; ".join(f"{g['index']} = {g['bdf']}" + (f" (NVLink to {', '.join(g['nvlink_peers'])})" if g["nvlink_peers"] else "")
                               for g in gpus), flush=True)
    plan = []
    if "idle" in kinds:
        plan.append(("idle", "", None, None, ()))
    if "busy" in kinds:
        plan.append(("busy", "", None, None, devs))
    for g in range(n):
        if "h2d" in kinds:
            plan.append((f"h2d:{g}", "pcie", host, gpu[g], devs))
        if "d2h" in kinds:
            plan.append((f"d2h:{g}", "pcie", gpu[g], host, devs))
    if "p2p" in kinds:
        plan += [(f"p2p:{a}>{b}", "nvlink" if bdfs[b] in peers.get(bdfs[a], []) else "pcie", gpu[a], gpu[b], devs)
                 for a in range(n) for b in range(n) if a != b]
    rows = []
    for _ in range(args.repeat):
        for name, path, src, dst, busy in plan:
            rows.append(run_arm(name, path, src, dst, args.seconds, bdfs, busy, nvml_devs))
            if args.json:
                tmp = args.json + ".tmp"
                json.dump({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "size_mb": args.size_mb, "gpus": gpus, "rows": rows},
                          open(tmp, "w"), indent=1)
                os.replace(tmp, args.json)


if __name__ == "__main__":
    main()
