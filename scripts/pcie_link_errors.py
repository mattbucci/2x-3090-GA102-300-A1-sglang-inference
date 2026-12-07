#!/usr/bin/env python3
"""PCIe link error check for the GPU slots. Run as root (extended config space is root-only).

Port of the R9700 rig's tool (their scripts/pcie_link_errors.py, commit 74af112) with four additions:
the 16 GT/s per-lane data parity mismatch register is counted on both ends of the link, the Device
Status register is counted on devices without AER (together they are the error signal of a root port
without AER, so the card-to-host direction becomes visible), `rate` reports the bits that were latched
before it started instead of counting them as events, and `watch` records the link speed and width.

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
        with the counts, the GPU's config-space liveness, the link speed and width and, for bridges,
        the bus numbers (a bridge that was reset reads secondary bus 0: that separates a link-down
        reset from a dead GPU). Bits latch between bursts, so an error in the gap still shows up as
        one event in the next row. The NVIDIA driver drops an idle card's link to 2.5 GT/s and raises
        it again under load, so the speed in a row says which state the errors belong to.

The status bits are write-one-to-clear. `rate` and `watch` clear them; `scan` does not. When the root
port has AER and the kernel's AER service handles the errors, prefer `dmesg` and the sysfs counters
(`scan` prints them) because the kernel clears the same bits.

Which side logs what: bad TLP, bad DLLP, receiver and lane errors are logged by the receiving end of
the corrupted packet; replay timer timeout and REPLAY_NUM rollover are logged by the sending end
whose packet was never acknowledged. `dev_corr` on a device without AER says only that the device
detected a correctable error of any of those types. `parityN` is a 16 GT/s data parity mismatch on
lane N at this device's receiver: an odd number of bit errors on that lane since the last SKP ordered
set, whether or not a packet was hit. It only exists at 16 GT/s and above and only counts while the
link is in L0, so it is the closest thing to a per-lane bit error counter. For scale: at the
specification's bit error limit of 1e-12 a 16 GT/s lane sees one bit error about every minute.

Registers: PCI Express capability (0x10) device status +0x0A, link capability +0x0C, link control
+0x10, link status +0x12, link status 2 +0x32; AER extended capability (0x0001) uncorrectable status
+0x04, correctable status +0x10; Secondary PCI Express extended capability (0x0019) lane error status
+0x08; Physical Layer 16.0 GT/s extended capability (0x0026) local data parity mismatch status +0x10,
first and second retimer data parity mismatch status +0x14 and +0x18.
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
DEVSTA_BITS = {0: "dev_corr", 1: "dev_nonfatal", 2: "dev_fatal"}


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

    def rd(self, off, n=4):
        raw = os.pread(self.fd, n, off)
        return int.from_bytes(raw, "little") if len(raw) == n else (1 << (8 * n)) - 1

    def wr(self, off, value, n=4):
        os.pwrite(self.fd, value.to_bytes(n, "little"), off)

    def alive(self):
        return self.rd(0, 2) not in (0xFFFF, 0)

    def port_type(self):
        return (self.rd(self.pcie + 2, 2) >> 4) & 0xF if self.pcie else None

    def has_slot(self):
        return bool(self.pcie and self.rd(self.pcie + 2, 2) & 0x100)

    def link(self):
        if not self.pcie:
            return {}
        cap, ctl, sta = self.rd(self.pcie + 0x0C), self.rd(self.pcie + 0x10, 2), self.rd(self.pcie + 0x12, 2)
        return {"speed": SPEED.get(sta & 0xF, "?"), "width": (sta >> 4) & 0x3F, "max_speed": SPEED.get(cap & 0xF, "?"),
                "max_width": (cap >> 4) & 0x3F, "aspm": ["off", "L0s", "L1", "L0s+L1"][ctl & 3]}

    def link_now(self):
        sta = self.rd(self.pcie + 0x12, 2) if self.pcie else 0xFFFF
        return "ffff" if sta == 0xFFFF else f"{SPEED.get(sta & 0xF, '?')}x{(sta >> 4) & 0x3F}"

    def errors(self, clear=False):
        """Names of the error bits that are set; with clear=True they are written back (write-one-to-clear)."""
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


def burst(devs, seconds):
    counts = {d.bdf: {} for d in devs}
    polls, t0 = 0, time.perf_counter()
    while True:
        polls += 1
        for d in devs:
            for name in d.errors(clear=True):
                counts[d.bdf][name] = counts[d.bdf].get(name, 0) + 1
        dt = time.perf_counter() - t0
        if dt >= seconds:
            return counts, polls, dt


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
    latched = {d.bdf: d.errors(clear=True) for d in devs}
    counts, polls, dt = burst(devs, args.seconds)
    print(f"{polls} polls of {len(devs)} devices in {dt:.1f} s")
    for chain in chains:
        print(f"chain {' > '.join(chain)}")
        for bdf in chain:
            if bdf in counts:
                c = counts[bdf]
                print(f"  {bdf}  " + (", ".join(f"{k} {v} ({v / dt:.1f}/s)" for k, v in sorted(c.items())) if c else "no errors")
                      + (f"  [latched before start: {', '.join(latched[bdf])}]" if latched.get(bdf) else ""))
    if args.json:
        json.dump({"seconds": round(dt, 2), "polls": polls, "events": counts, "latched_before_start": latched,
                   "chains": chains}, open(args.json, "w"), indent=1)


def cmd_watch(args):
    chains = gpu_chains(args.bdf, args.all)
    groups = [(chain, open_chain_devs([chain]), Dev(chain[-1]), Dev(chain[0])) for chain in chains]
    links = {chain[-1]: port.link_now() for chain, _, _, port in groups}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = open(args.out, "a", buffering=1)
    out.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "start", "chains": chains,
                          "interval": args.interval, "burst": args.burst, "links": links}) + "\n")
    while True:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "t": round(time.time(), 3)}
        for chain, devs, gpu, port in groups:
            rec = {}
            try:
                counts, _, dt = burst(devs, args.burst)
                rec = {bdf: c for bdf, c in counts.items() if c}
                rec["s"] = round(dt, 3)
                if not gpu.alive():
                    rec["gpu_config"] = "ffff"
                rec["link"] = port.link_now()
                for d in devs:
                    if d.port_type() in (4, 5, 6) and d.alive() and d.rd(0x19, 1) == 0:
                        rec.setdefault("bridge_reset", []).append(d.bdf)
            except OSError as exc:
                rec["error"] = str(exc)
            row[chain[-1]] = rec
        out.write(json.dumps(row) + "\n")
        time.sleep(max(0.0, args.interval - args.burst * len(groups)))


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
    args = ap.parse_args()
    if os.geteuid() != 0:
        sys.exit("run as root: extended config space (AER, lane error status) is not readable otherwise")
    args.fn(args)


if __name__ == "__main__":
    main()
