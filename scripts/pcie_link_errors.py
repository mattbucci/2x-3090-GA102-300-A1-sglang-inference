#!/usr/bin/env python3
"""PCIe link error check for the GPU slots. Run as root (extended config space is root-only).

Shared with the R9700 rig (their scripts/pcie_link_errors.py, followed up to commit 8df4f1f). What differs
here: the retimer parity registers are handled, `watch` writes the link speed in every row (the NVIDIA
driver steps an idle link down through 5 GT/s to 2.5 GT/s, so a speed between the parked and the full one
is normal on this rig), and `speed` reports the time spent at each speed. For true counts on the GPU end
of a link use scripts/pcie_nvml_counters.py: the NVIDIA driver keeps counters, this tool only sees flags.

A marginal riser, cable or slot shows up as correctable link errors (bad TLP, bad DLLP, replay timer
timeout, REPLAY_NUM rollover) and per-lane errors in the status registers of the devices on the link.
The kernel only reports them when the root port has Advanced Error Reporting; a root port without it
leaves the kernel log and the `aer_dev_*` sysfs counters at zero while the registers fill up. This tool
reads the registers directly.

    sudo python3 scripts/pcie_link_errors.py scan
        One table row per device on each GPU chain (root port, switch ports, GPU): link speed and
        width, ASPM, whether the device has AER, and the error bits that are set now. Reads only.

    sudo python3 scripts/pcie_link_errors.py rate --seconds 10
        Read-and-clear loop over every device on the chains for N seconds; prints error events per
        device as a count and a rate. An event is "the status bit was found set", so the number is a
        lower bound. Bits already set when it starts are printed as "latched before start" and are
        not counted. Run it under load and again when idle.

    sudo python3 scripts/pcie_link_errors.py watch --out /var/tmp/gpu-telemetry/pcie-link-errors.jsonl
        Logger: every --interval seconds, a --burst second read-and-clear loop per chain; one JSON line
        with the counts ("n" polls in "s" seconds), what was already set when the burst began ("gap":
        set at some point since the previous burst, which is the measure for rare events), the link
        speed and width, the GPU's config-space liveness and a flag for bridges that lost their bus
        numbers (a bridge that was reset reads secondary bus 0: that separates a link-down reset from a
        dead GPU). The first time a device stops answering, the config space of the whole chain is
        saved next to the log.

    sudo python3 scripts/pcie_link_errors.py speed --seconds 30
    sudo python3 scripts/pcie_link_errors.py speed --log /var/tmp/gpu-telemetry/pcie-link-speed.jsonl
        Link speed changes, read from the root ports only (no traffic on the links). GPU drivers park an
        idle card's link at 2.5 GT/s and raise it when the card has work, so every idle-to-busy turn is
        a retrain. `--seconds` polls as fast as it can and prints the changes with the time the Link
        Training bit was set for each. `--log` polls every --poll-us microseconds and writes one line
        per minute and port (changes up and down, longest training time, share of time at each speed)
        plus a line at once for anything unusual: training longer than --slow-ms, a change of width, or
        the data link going inactive. Reads only.

A count is the number of polls that found the bit set, so it saturates at the poll rate.

The status bits are write-one-to-clear. `rate` and `watch` clear them; `scan` and `speed` do not. When
the root port has AER and the kernel's AER service handles the errors, prefer `dmesg` and the sysfs
counters (`scan` prints them) because the kernel clears the same bits.

Which side logs what: bad TLP, bad DLLP, receiver and lane errors are logged by the receiving end of
the corrupted packet; replay timer timeout and REPLAY_NUM rollover are logged by the sending end
whose packet was never acknowledged.

At 16 GT/s every lane also carries a data parity check, reported per lane as `parity<N>` (this port's
own receiver found a parity mismatch on lane N), and it exists on ports that have no AER.
- At the card a single-lane flag names the lane of a bit error. Most receiver errors come without one
  on both rigs; the reading that fits is that an error outside a packet breaks the framing, and the link
  is in Recovery before the next parity check. The driver's per-lane counters are the better source.
- At the root port one read with two or more lanes set is counted as one `parity_burst`. It is not a set
  of bit errors: the lanes per burst follow a fair coin per lane. On the AMD root ports of this board a
  burst is the trace of a pass through Recovery that the other end started without warning. On this rig
  every receiver error at the card came with one and none of the speed changes did (the R9700 rig sees
  one at its speed changes too), so here `parity_burst` at the root port counts the card's receiver
  errors a second time.
`training` at a root port counts polls that found the Link Training bit set.

A port without AER still has two flags: `dev_correctable` (Device Status: this port's own receiver saw
a correctable error) and, on a port with a slot, `link_state_changed` (Slot Status: the data link went
down or came up). Both are set from boot until something clears them, so `scan` usually shows them
once; `rate` and `watch` clear them first and then count only new events. A `link_state_changed` that
comes back means the link dropped.

For scale: at the specification's bit error limit of 1e-12 an x8 link at 16 GT/s sees one bit error
about every 8 seconds.

Registers: PCI Express capability (0x10) device status +0x0A, link capability +0x0C, link control +0x10,
link status +0x12 (bit 11 is Link Training), slot capabilities +0x14, slot status +0x1A, link status 2
+0x32; AER extended capability (0x0001) uncorrectable status +0x04, correctable status +0x10; Secondary
PCI Express extended capability (0x0019) lane error status +0x08; Physical Layer 16.0 GT/s extended
capability (0x0026) local data parity mismatch status +0x10, first and second retimer data parity
mismatch status +0x14 and +0x18.
"""
import argparse
import json
import os
import struct
import sys
import time

SYS = "/sys/bus/pci/devices"
SPEED = {1: "2.5", 2: "5", 3: "8", 4: "16", 5: "32", 6: "64"}
PORT_TYPE = {0: "endpoint", 1: "legacy endpoint", 4: "root port", 5: "switch upstream", 6: "switch downstream",
             7: "PCIe-to-PCI bridge", 9: "root complex endpoint"}
CE_BITS = {0: "rx_err", 6: "bad_tlp", 7: "bad_dllp", 8: "replay_rollover", 12: "replay_timeout",
           14: "corrected_internal", 15: "header_log_overflow"}  # bit 13 (advisory non-fatal) is ignored
UE_BITS = {4: "data_link_protocol", 5: "surprise_down", 12: "poisoned_tlp", 13: "flow_control", 14: "completion_timeout",
           15: "completer_abort", 16: "unexpected_completion", 17: "receiver_overflow", 18: "malformed_tlp",
           19: "ecrc", 20: "unsupported_request", 21: "acs_violation", 22: "uncorrectable_internal"}
ADVISORY = 1 << 13
# Device Status: "detected" bits that every PCIe function has, AER or not. Bit 3 (unsupported request)
# is left out: enumeration sets it.
DEVSTA_BITS = {0: "dev_correctable", 1: "dev_nonfatal", 2: "dev_fatal"}


class Dev:
    def __init__(self, bdf, write=False):
        self.bdf = bdf
        self.fd = os.open(f"{SYS}/{bdf}/config", os.O_RDWR if write else os.O_RDONLY)
        self.std, self.ext = {}, {}
        if self.rd(0x06, 2) & 0x10:
            ptr, seen = self.rd(0x34, 1) & 0xFC, set()
            while ptr and ptr not in seen:
                seen.add(ptr)
                self.std[self.rd(ptr, 1)] = ptr
                ptr = self.rd(ptr + 1, 1) & 0xFC
        off, seen = 0x100, set()
        while off and off not in seen and off < 0x1000:
            seen.add(off)
            raw = os.pread(self.fd, 4, off)
            if len(raw) < 4:
                break
            head = struct.unpack("<I", raw)[0]
            if head in (0, 0xFFFFFFFF):
                break
            self.ext[head & 0xFFFF] = off
            off = head >> 20
        self.pcie = self.std.get(0x10)
        self.aer = self.ext.get(0x0001)
        self.sec = self.ext.get(0x0019)
        self.pl16 = self.ext.get(0x0026)
        # Link Status 2: bit 6 = a retimer on the link, bit 7 = two of them
        sta2 = self.rd(self.pcie + 0x32, 2) if self.pcie else 0
        self.retimers = 2 if sta2 & 0x80 else 1 if sta2 & 0x40 else 0
        # Fixed properties, read once: the polling loops call errors() tens of thousands of times a second.
        flags = self.rd(self.pcie + 2, 2) if self.pcie else 0
        self.ptype = (flags >> 4) & 0xF if self.pcie else None
        self.slot = bool(self.pcie and self.ptype in (4, 6) and flags & 0x100)
        # A hot-plug capable slot belongs to the kernel's hotplug driver: its slot status bits are left alone.
        self.hot = bool(self.slot and self.rd(self.pcie + 0x14) & 0x40)

    def rd(self, off, n=4):
        raw = os.pread(self.fd, n, off)
        return int.from_bytes(raw, "little") if len(raw) == n else (1 << (8 * n)) - 1

    def wr(self, off, value, n=4):
        os.pwrite(self.fd, value.to_bytes(n, "little"), off)

    def alive(self):
        return self.rd(0, 2) not in (0xFFFF, 0)

    def port_type(self):
        return self.ptype

    def has_slot(self):
        return self.slot

    def link(self):
        if not self.pcie:
            return {}
        cap, ctl, sta = self.rd(self.pcie + 0x0C), self.rd(self.pcie + 0x10, 2), self.rd(self.pcie + 0x12, 2)
        return {"speed": SPEED.get(sta & 0xF, "?"), "width": (sta >> 4) & 0x3F, "max_speed": SPEED.get(cap & 0xF, "?"),
                "max_width": (cap >> 4) & 0x3F, "aspm": ["off", "L0s", "L1", "L0s+L1"][ctl & 3]}

    def link_now(self):
        sta = self.rd(self.pcie + 0x12, 2) if self.pcie else 0xFFFF
        return "ffff" if sta == 0xFFFF else f"{SPEED.get(sta & 0xF, '?')}x{(sta >> 4) & 0x3F}"

    def errors(self, clear=False, bursts=False):
        """Names of the error bits that are set; with clear=True they are written back (write-one-to-clear).
        With bursts=True a parity read with several lanes set is one `parity_burst`."""
        out = []
        if self.aer:
            ce = self.rd(self.aer + 0x10)
            if ce != 0xFFFFFFFF:
                ce &= ~ADVISORY
                out += [name for bit, name in CE_BITS.items() if ce >> bit & 1]
                if ce and clear:
                    self.wr(self.aer + 0x10, ce)
                ue = self.rd(self.aer + 0x04)
                out += ["ue_" + name for bit, name in UE_BITS.items() if ue >> bit & 1]
                if ue and clear:
                    self.wr(self.aer + 0x04, ue)
        elif self.pcie:
            sta = self.rd(self.pcie + 0x0A, 2)
            if sta != 0xFFFF:
                sta &= 0x7
                out += [name for bit, name in DEVSTA_BITS.items() if sta >> bit & 1]
                if sta and clear:
                    self.wr(self.pcie + 0x0A, sta, 2)
        if self.sec:
            lanes = self.rd(self.sec + 0x08)
            if lanes != 0xFFFFFFFF:
                out += [f"lane{i}" for i in range(32) if lanes >> i & 1]
                if lanes and clear:
                    self.wr(self.sec + 0x08, lanes)
        if self.pl16:
            par = self.rd(self.pl16 + 0x10)
            if par not in (0, 0xFFFFFFFF):
                if bursts and par & (par - 1):
                    out.append("parity_burst")
                else:
                    out += [f"parity{i}" for i in range(32) if par >> i & 1]
                if clear:
                    self.wr(self.pl16 + 0x10, par)
            # The two retimer registers repeat the local one on a link without retimers.
            for n in (1, 2):
                if n <= self.retimers:
                    rt = self.rd(self.pl16 + 0x10 + 4 * n)
                    if rt not in (0, 0xFFFFFFFF):
                        out += [f"retimer{n}_parity{i}" for i in range(32) if rt >> i & 1]
                        if clear:
                            self.wr(self.pl16 + 0x10 + 4 * n, rt)
                elif par not in (0, 0xFFFFFFFF) and clear:
                    self.wr(self.pl16 + 0x10 + 4 * n, par)
        if self.slot and not self.hot:
            slot = self.rd(self.pcie + 0x1A, 2)
            if slot != 0xFFFF and slot & 0x100:
                out.append("link_state_changed")
                if clear:
                    self.wr(self.pcie + 0x1A, 0x100, 2)
        return out


def gpu_chains(bdfs=None, include_all=False):
    """[[root port, ..., GPU], ...] for display-class devices behind a root port that has a slot."""
    chains = []
    for name in sorted(os.listdir(SYS)):
        if bdfs:
            if name not in bdfs:
                continue
        else:
            try:
                cls = int(open(f"{SYS}/{name}/class").read(), 16)
            except (OSError, ValueError):
                continue
            if cls >> 16 != 0x03:
                continue
        parts = [p for p in os.path.realpath(f"{SYS}/{name}").split("/") if p.count(":") == 2 and "." in p]
        if not parts:
            continue
        if not bdfs and not include_all:
            try:
                if not Dev(parts[0]).has_slot():
                    continue
            except OSError:
                continue
        chains.append(parts)
    return chains


def sysfs_aer_total(bdf):
    try:
        for line in open(f"{SYS}/{bdf}/aer_dev_correctable"):
            if line.startswith("TOTAL_ERR_COR"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def cmd_scan(args):
    for chain in gpu_chains(args.bdf, args.all):
        print(f"chain {' > '.join(chain)}")
        for bdf in chain:
            try:
                d = Dev(bdf)
            except OSError as exc:
                print(f"  {bdf}  unreadable: {exc}")
                continue
            if not d.alive():
                print(f"  {bdf}  config space reads ffff (device not answering)")
                continue
            ln = d.link()
            errs = d.errors()
            total = sysfs_aer_total(bdf)
            print(f"  {bdf}  {PORT_TYPE.get(d.port_type(), '?'):17s} {ln.get('speed', '?'):>4} GT/s x{ln.get('width', '?'):<2} "
                  f"(max {ln.get('max_speed', '?')} x{ln.get('max_width', '?')})  ASPM {ln.get('aspm', '?'):6s} "
                  f"AER {'yes' if d.aer else 'NO '}  errors now: {', '.join(errs) if errs else 'none'}"
                  + (f"  kernel correctable total: {total}" if total is not None else ""))
        if not Dev(chain[0]).aer:
            print("  note: the root port has no AER capability, so the kernel cannot log errors on this link")
    print("dev_correctable, link_state_changed and parity<N> are set from boot until cleared; `rate` shows whether they come back")


def clear_sticky(devs):
    """One clearing pass; returns what was set, so history from before the measurement is not counted as a rate."""
    return {d.bdf: found for d in devs for found in [d.errors(clear=True)] if found}


def burst(devs, seconds):
    """Read-and-clear loop. Returns (counts, polls, seconds, pre): `pre` is what one clearing pass found
    before the loop, which is history and not part of the rate."""
    pre = clear_sticky(devs)
    counts = {d.bdf: {} for d in devs}
    roots = [(d, d.pcie + 0x12) for d in devs if d.pcie and d.port_type() == 4]
    polls, t0 = 0, time.perf_counter()
    while True:
        polls += 1
        for d in devs:
            for name in d.errors(clear=True, bursts=True):
                counts[d.bdf][name] = counts[d.bdf].get(name, 0) + 1
        for d, off in roots:
            if d.rd(off, 2) & 0x800:
                counts[d.bdf]["training"] = counts[d.bdf].get("training", 0) + 1
        dt = time.perf_counter() - t0
        if dt >= seconds:
            return counts, polls, dt, pre


def open_chain_devs(chains):
    devs = []
    for chain in chains:
        for bdf in chain:
            try:
                d = Dev(bdf, write=True)
            except OSError:
                continue
            if d.aer or d.sec or d.pl16 or d.pcie:
                devs.append(d)
    return devs


def cmd_rate(args):
    chains = gpu_chains(args.bdf, args.all)
    devs = open_chain_devs(chains)
    counts, polls, dt, latched = burst(devs, args.seconds)
    print(f"{polls} polls of {len(devs)} devices in {dt:.1f} s")
    for chain in chains:
        print(f"chain {' > '.join(chain)}")
        for bdf in chain:
            if bdf in counts:
                c = counts[bdf]
                print(f"  {bdf}  " + (", ".join(f"{k} {v} ({v / dt:.1f}/s)" for k, v in sorted(c.items())) if c else "no errors")
                      + (f"  [latched before start: {', '.join(latched[bdf])}]" if latched.get(bdf) else ""))
    if args.json:
        json.dump({"seconds": round(dt, 2), "polls": polls, "events": counts,
                   "latched_before_start": {d.bdf: latched.get(d.bdf, []) for d in devs}, "chains": chains}, open(args.json, "w"), indent=1)


def dump_chain(chain, path):
    """Config space of every device on the chain as hex, for a loss that a reboot would erase."""
    snap = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "chain": chain, "config": {}}
    for bdf in chain:
        try:
            fd = os.open(f"{SYS}/{bdf}/config", os.O_RDONLY)
            snap["config"][bdf] = os.pread(fd, 4096, 0).hex()
            os.close(fd)
        except OSError as exc:
            snap["config"][bdf] = f"unreadable: {exc}"
    with open(path, "w") as fh:
        json.dump(snap, fh, indent=1)


def cmd_watch(args):
    chains = gpu_chains(args.bdf, args.all)
    groups = [(chain, open_chain_devs([chain]), Dev(chain[-1]), Dev(chain[0])) for chain in chains]
    links = {chain[-1]: port.link_now() for chain, _, _, port in groups}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = open(args.out, "a", buffering=1)
    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "start", "chains": chains,
                          "interval": args.interval, "burst": args.burst, "links": links,
                          "set_before": clear_sticky([d for _, devs, _, _ in groups for d in devs])}) + "\n")
    dumped, last_end = set(), {}
    while True:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "t": round(time.time(), 3)}
        for chain, devs, gpu, port in groups:
            rec = {}
            try:
                began = time.perf_counter()
                counts, polls, dt, pre = burst(devs, args.burst)
                rec = {bdf: c for bdf, c in counts.items() if c}
                rec["s"], rec["n"] = round(dt, 3), polls
                if pre:
                    rec["gap"] = pre
                    if chain[-1] in last_end:
                        rec["gap_s"] = round(began - last_end[chain[-1]], 2)
                last_end[chain[-1]] = time.perf_counter()
                if not gpu.alive():
                    rec["gpu_config"] = "ffff"
                rec["link"] = port.link_now()
                for d in devs:
                    if d.port_type() in (4, 5, 6) and d.alive() and d.rd(0x19, 1) == 0:
                        rec.setdefault("bridge_reset", []).append(d.bdf)
                if ("gpu_config" in rec or "bridge_reset" in rec) and chain[-1] not in dumped:
                    dumped.add(chain[-1])
                    rec["dump"] = f"{args.out}.loss-{time.strftime('%Y%m%dT%H%M%S')}-{chain[-1].replace(':', '')}.json"
                    dump_chain(chain, rec["dump"])
            except OSError as exc:
                rec["error"] = str(exc)
            row[chain[-1]] = rec
        out.write(json.dumps(row) + "\n")
        time.sleep(max(0.0, args.interval - args.burst * len(groups)))


def link_word(dev):
    """Speed, width, Link Training and Data Link Layer Link Active of a port's Link Status."""
    w = os.pread(dev.fd, 2, dev.pcie + 0x12)
    return (w[0] | w[1] << 8) & 0x2BFF


def word_text(v):
    return (f"{SPEED.get(v & 0xF, '?')}x{v >> 4 & 0x3F}" + ("+training" if v & 0x800 else "") + ("" if v & 0x2000 else "+inactive")) if v != 0x2BFF else "ffff"


class SpeedTrack:
    """Turns the stream of link words of one root port into speed changes and training episodes."""

    def __init__(self, bdf, slow_ms):
        self.bdf, self.slow = bdf, slow_ms / 1000
        self.last = self.stable = self.tr_start = None
        self.recent, self.unusual = [], []
        self.reset()

    def reset(self):
        self.up, self.down, self.up_ms, self.down_ms, self.other, self.other_ms = [], [], [], [], 0, []
        self.polls, self.at = 0, {}

    def feed(self, t, v):
        self.polls += 1
        self.at[v & 0xF] = self.at.get(v & 0xF, 0) + 1
        if v == self.last:
            return
        self.last = v
        self.recent = (self.recent + [(round(t, 6), word_text(v))])[-40:]
        if v == 0x2BFF or not v & 0x2000:
            self.flag("link inactive" if v != 0x2BFF else "port reads ffff")
            return
        if v & 0x800:
            if self.tr_start is None:
                self.tr_start = t
            return
        dur = t - self.tr_start if self.tr_start is not None else 0.0
        self.tr_start = None
        key = (v & 0xF, v >> 4 & 0x3F)
        if self.stable is not None and key != self.stable:
            (self.up if key[0] > self.stable[0] else self.down).append(t)
            (self.up_ms if key[0] > self.stable[0] else self.down_ms).append(1e3 * dur)
            if key[1] != self.stable[1]:
                self.flag(f"width changed, link at {word_text(v)}")
        elif dur:
            self.other += 1
            self.other_ms.append(1e3 * dur)
        if dur >= self.slow:
            self.flag(f"training took {1e3 * dur:.1f} ms, link then {word_text(v)}")
        self.stable = key

    def flag(self, what):
        self.unusual.append({"what": what, "recent": list(self.recent)})

    def summary(self):
        mx = lambda v: round(max(v), 3) if v else None
        med = lambda v: round(sorted(v)[len(v) // 2], 3) if v else None
        return {"up": len(self.up), "down": len(self.down), "up_ms_median": med(self.up_ms), "up_ms_max": mx(self.up_ms),
                "down_ms_median": med(self.down_ms), "down_ms_max": mx(self.down_ms), "other_training": self.other,
                "other_training_ms_max": mx(self.other_ms),
                "share_at_gt_s": {SPEED.get(k, "?"): round(n / self.polls, 4) for k, n in sorted(self.at.items())} if self.polls else {},
                "polls": self.polls, "now": word_text(self.last) if self.last is not None else None}


def cmd_speed(args):
    roots = [Dev(chain[0]) for chain in gpu_chains(args.bdf, args.all)]
    tracks = {d.bdf: SpeedTrack(d.bdf, args.slow_ms) for d in roots}
    pc, t0 = time.perf_counter, time.perf_counter()
    if not args.log:
        while pc() - t0 < args.seconds:
            t = pc() - t0
            for d in roots:
                tracks[d.bdf].feed(t, link_word(d))
        for d in roots:
            r = tracks[d.bdf].summary()
            print(f"{d.bdf}: {r['up']} changes up and {r['down']} down in {args.seconds:.0f} s; training median/max up {r['up_ms_median']}/{r['up_ms_max']} ms, "
                  f"down {r['down_ms_median']}/{r['down_ms_max']} ms; {r['other_training']} other training episodes (max {r['other_training_ms_max']} ms); "
                  f"share of time at each speed {r['share_at_gt_s']}; now {r['now']}; {r['polls'] / args.seconds:.0f} polls/s")
            for u in tracks[d.bdf].unusual[:5]:
                print(f"    UNUSUAL {u['what']}: {u['recent'][-6:]}")
        if args.json:
            json.dump({"seconds": args.seconds, "ports": {d.bdf: {**tracks[d.bdf].summary(), "up_ms": [round(x, 3) for x in tracks[d.bdf].up_ms],
                                                                   "down_ms": [round(x, 3) for x in tracks[d.bdf].down_ms],
                                                                   "unusual": tracks[d.bdf].unusual[:20]} for d in roots}},
                      open(args.json, "w"), indent=1)
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    out = open(args.log, "a", buffering=1)
    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "start", "ports": list(tracks), "poll_us": args.poll_us, "slow_ms": args.slow_ms}) + "\n")
    nap, mark = args.poll_us / 1e6, pc()
    while True:
        t = pc() - t0
        for d in roots:
            tr = tracks[d.bdf]
            tr.feed(t, link_word(d))
            if tr.unusual:
                for u in tr.unusual:
                    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "port": d.bdf, "unusual": u["what"], "recent": u["recent"]}) + "\n")
                tr.unusual = []
        if pc() - mark >= 60:
            mark = pc()
            for d in roots:
                out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "port": d.bdf, **tracks[d.bdf].summary()}) + "\n")
                tracks[d.bdf].reset()
        time.sleep(nap)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("scan", cmd_scan), ("rate", cmd_rate), ("watch", cmd_watch)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--bdf", action="append", help="GPU function to check, e.g. 0000:03:00.0 (default: every slotted display device)")
        p.add_argument("--all", action="store_true", help="include display devices behind a root port without a slot (integrated GPU)")
        if name == "rate":
            p.add_argument("--seconds", type=float, default=10.0)
            p.add_argument("--json", help="also write the counts to this file")
        if name == "watch":
            p.add_argument("--out", required=True)
            p.add_argument("--interval", type=float, default=2.0)
            p.add_argument("--burst", type=float, default=0.1)
    p = sub.add_parser("speed", help="link speed changes and training time at the root ports (reads only)")
    p.add_argument("--bdf", action="append", help="GPU function to check (default: every slotted display device)")
    p.add_argument("--all", action="store_true", help="include display devices behind a root port without a slot")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--json", help="with --seconds: also write the summary and every training time to this file")
    p.add_argument("--log", help="run as a logger and append JSON lines to this file")
    p.add_argument("--poll-us", type=float, default=200.0, help="pause between polls in --log mode")
    p.add_argument("--slow-ms", type=float, default=5.0, help="report training episodes at least this long")
    p.set_defaults(fn=cmd_speed)
    args = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("run as root: extended config space (AER, lane error status) is not readable otherwise")
    args.fn(args)


if __name__ == "__main__":
    main()
