#!/usr/bin/env python3
"""All of the NVIDIA driver's PCIe link counters for each GPU, read straight from the resource manager.

NVML exposes about a dozen of the driver's PCIe counters and the per-lane error counters
(scripts/pcie_nvml_counters.py, `nvidia-smi pci -gErrCnt`). The driver keeps more, and this reads them with
the control calls NVML itself makes, through /dev/nvidiactl (no root):

    L1 entries and Recovery entries from L1 (zero here: the cards never use ASPM), all Recovery entries
    sync header errors, and the kind of error behind the per-lane counters
    the cards' own ASPM setting, link caps and status of both ends as the driver sees them

    python3 scripts/pcie_rm_counters.py [--json out.json]            # one reading
    python3 scripts/pcie_rm_counters.py --watch 5 --out F.jsonl      # a row whenever a counter moves, plus a heartbeat

The counters are 16 bits wide (8 per lane) and count since the driver loaded. Reading clears nothing: the
queries that clear status as part of the request (bus info 0x11, 0x12 and every *_CLEAR index) are not used.
Opening a session does not wake a parked link.

Definitions: src/common/sdk/nvidia/inc/ctrl/ctrl2080/ctrl2080bus.h and nvos.h in the open kernel module
source (/usr/src/nvidia-<version>/). Written against driver 595.71.05.
"""
import argparse
import ctypes
import fcntl
import json
import os
import time

u8, u16, u32, u64 = ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint64

NV_ESC_RM_FREE, NV_ESC_RM_CONTROL, NV_ESC_RM_ALLOC = 0x29, 0x2A, 0x2B
NV01_ROOT, NV01_DEVICE_0, NV20_SUBDEVICE_0 = 0x0, 0x80, 0x2080
NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, NV0000_CTRL_CMD_GPU_GET_PCI_INFO = 0x201, 0x205, 0x21B
NV2080_CTRL_CMD_BUS_GET_PEX_COUNTERS, NV2080_CTRL_CMD_BUS_GET_PEX_LANE_COUNTERS, NV2080_CTRL_CMD_BUS_GET_INFO_V2 = 0x20801813, 0x20801816, 0x20801823

PEX_COUNTERS = ["receiver_errors", "replay_count", "replay_rollover_count", "bad_dllp_count", "bad_tlp_count", "8b10b_errors_count",
                "sync_header_errors_count", "lcrc_errors_count", "failed_l0s_exits_count", "naks_sent_count", "naks_rcvd_count",
                "lane_errors", "l1_to_recovery_count", "l0_to_recovery_count", "recovery_count", "chipset_xmit_l0s_entry_count",
                "gpu_xmit_l0s_entry_count", "l1_entry_count", "l1p_entry_count", "deep_l1_entry_count", "aslm_count",
                "total_corr_error_count", "corr_error_count", "non_fatal_error_count", "fatal_error_count", "unsupp_req_count",
                "l1_1_entry_count", "l1_2_entry_count", "l1_2_abort_count", "l1ss_to_deep_l1_timeout_count", "l1_short_duration_count"]
LANE_ERROR_TYPES = ["sync_hdr_coding_err", "sync_hdr_order_err", "os_data_seq_err", "tsx_data_seq_err", "skpos_lfsr_err",
                    "rx_clk_fifo_overflow", "elastic_fifo_overflow", "rcvd_link_num_err", "rcvd_lane_num_err"]
# Bus info indices that only read. 0x11, 0x12 and every *_CLEAR index clear status as part of the request: not used.
BUS_INFO = {0x03: "gpu_link_caps", 0x04: "root_link_caps", 0x07: "gpu_link_ctrl_status", 0x08: "root_link_ctrl_status",
            0x18: "aslm_status", 0x19: "link_width_switch_error_count", 0x1A: "link_speed_switch_error_count",
            0x1B: "gpu_cya_aspm", 0x1C: "gpu_link_linecode_errors", 0x1D: "gpu_link_crc_errors", 0x1E: "gpu_link_naks_received",
            0x1F: "gpu_link_failed_l0s_exits", 0x24: "gpu_link_correctable_errors", 0x25: "gpu_link_nonfatal_errors",
            0x26: "gpu_link_fatal_errors", 0x27: "gpu_link_unsupported_requests", 0x2D: "pcie_gen_info"}


class NVOS00(ctypes.Structure):
    _fields_ = [("hRoot", u32), ("hObjectParent", u32), ("hObjectOld", u32), ("status", u32)]


class NVOS21(ctypes.Structure):
    _fields_ = [("hRoot", u32), ("hObjectParent", u32), ("hObjectNew", u32), ("hClass", u32),
                ("pAllocParms", u64), ("paramsSize", u32), ("status", u32)]


class NVOS54(ctypes.Structure):
    _fields_ = [("hClient", u32), ("hObject", u32), ("cmd", u32), ("flags", u32), ("params", u64), ("paramsSize", u32), ("status", u32)]


class DeviceAlloc(ctypes.Structure):   # NV0080_ALLOC_PARAMETERS
    _fields_ = [("deviceId", u32), ("hClientShare", u32), ("hTargetClient", u32), ("hTargetDevice", u32), ("flags", u32),
                ("vaSpaceSize", u64), ("vaStartInternal", u64), ("vaLimitInternal", u64), ("vaMode", u32)]


class SubdeviceAlloc(ctypes.Structure):   # NV2080_ALLOC_PARAMETERS
    _fields_ = [("subDeviceId", u32)]


class AttachedIds(ctypes.Structure):
    _fields_ = [("gpuIds", u32 * 32)]


class IdInfo(ctypes.Structure):   # NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS
    _fields_ = [("gpuId", u32), ("gpuFlags", u32), ("deviceInstance", u32), ("subDeviceInstance", u32), ("sliStatus", u32),
                ("boardId", u32), ("gpuInstance", u32), ("numaId", ctypes.c_int32)]


class PciInfo(ctypes.Structure):
    _fields_ = [("gpuId", u32), ("domain", u32), ("bus", u16), ("slot", u16)]


class PexCounters(ctypes.Structure):   # NV2080_CTRL_BUS_GET_PEX_COUNTERS_PARAMS
    _fields_ = [("pexCounterMask", u32), ("pexTotalCorrectableErrors", u32), ("pexCorrectableErrors", u16), ("pexTotalNonFatalErrors", u8),
                ("pexTotalFatalErrors", u8), ("pexTotalUnsupportedReqs", u8), ("pexCounters", u16 * 31)]


class LaneCounters(ctypes.Structure):   # NV2080_CTRL_CMD_BUS_GET_PEX_LANE_COUNTERS_PARAMS
    _fields_ = [("pexLaneErrorStatus", u16), ("pexLaneCounter", u8 * 16)]


class BusInfo(ctypes.Structure):
    _fields_ = [("index", u32), ("data", u32)]


class BusInfoV2(ctypes.Structure):   # NV2080_CTRL_BUS_GET_INFO_V2_PARAMS
    _fields_ = [("busInfoListSize", u32), ("busInfoList", BusInfo * 0x34)]


def iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("F") << 8) | nr


class RM:
    def __init__(self):
        self.fd, self.nodes = os.open("/dev/nvidiactl", os.O_RDWR), []
        p = NVOS21(hClass=NV01_ROOT)
        fcntl.ioctl(self.fd, iowr(NV_ESC_RM_ALLOC, ctypes.sizeof(p)), p)
        if p.status:
            raise OSError(f"client alloc failed, status 0x{p.status:x}")
        self.client = p.hObjectNew

    def alloc(self, parent, cls, params):
        p = NVOS21(hRoot=self.client, hObjectParent=parent, hObjectNew=0, hClass=cls,
                   pAllocParms=ctypes.addressof(params), paramsSize=ctypes.sizeof(params))
        fcntl.ioctl(self.fd, iowr(NV_ESC_RM_ALLOC, ctypes.sizeof(p)), p)
        if p.status:
            raise OSError(f"alloc of class 0x{cls:x} failed, status 0x{p.status:x}")
        return p.hObjectNew

    def control(self, obj, cmd, params):
        p = NVOS54(hClient=self.client, hObject=obj, cmd=cmd, params=ctypes.addressof(params), paramsSize=ctypes.sizeof(params))
        fcntl.ioctl(self.fd, iowr(NV_ESC_RM_CONTROL, ctypes.sizeof(p)), p)
        return p.status

    def close(self):
        p = NVOS00(hRoot=self.client, hObjectParent=0, hObjectOld=self.client)
        try:
            fcntl.ioctl(self.fd, iowr(NV_ESC_RM_FREE, ctypes.sizeof(p)), p)
        finally:
            for fd in self.nodes + [self.fd]:
                os.close(fd)


def attach(rm, gpu_id):
    """(PCI address, subdevice handle) for one GPU."""
    info, pci = IdInfo(gpuId=gpu_id), PciInfo(gpuId=gpu_id)
    for cmd, par in ((NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, info), (NV0000_CTRL_CMD_GPU_GET_PCI_INFO, pci)):
        st = rm.control(rm.client, cmd, par)
        if st:
            raise OSError(f"control 0x{cmd:x} failed, status 0x{st:x}")
    bdf = f"{pci.domain:04x}:{pci.bus:02x}:{pci.slot:02x}.0"
    # The driver only hands a device to a process that holds that GPU's device node open (nv_is_gpu_accessible).
    minor = next(line.split()[-1] for line in open(f"/proc/driver/nvidia/gpus/{bdf}/information") if line.startswith("Device Minor"))
    rm.nodes.append(os.open(f"/dev/nvidia{minor}", os.O_RDWR))
    dev = rm.alloc(rm.client, NV01_DEVICE_0, DeviceAlloc(deviceId=info.deviceInstance))
    return bdf, rm.alloc(dev, NV20_SUBDEVICE_0, SubdeviceAlloc(subDeviceId=info.subDeviceInstance))


def read_gpu(rm, sub, bus_info=True):
    out = {"counters": {}, "not_reported": []}
    for bit, name in enumerate(PEX_COUNTERS):       # one counter per call, the way NVML asks
        par = PexCounters(pexCounterMask=1 << bit)
        st = rm.control(sub, NV2080_CTRL_CMD_BUS_GET_PEX_COUNTERS, par)
        if st:
            out["not_reported"].append(f"{name} (status 0x{st:x})")
        else:
            out["counters"][name] = par.pexCounters[bit]
    lanes = LaneCounters()
    st = rm.control(sub, NV2080_CTRL_CMD_BUS_GET_PEX_LANE_COUNTERS, lanes)
    if st:
        out["not_reported"].append(f"lane counters (status 0x{st:x})")
    else:
        out["lane_error_types"] = [n for i, n in enumerate(LANE_ERROR_TYPES) if lanes.pexLaneErrorStatus >> i & 1]
        out["lane_counters"] = list(lanes.pexLaneCounter)   # index = lane number as in the PCIe lane error status
    if bus_info:
        out["bus_info"] = {}
        for index, name in BUS_INFO.items():
            par = BusInfoV2(busInfoListSize=1)
            par.busInfoList[0].index = index
            st = rm.control(sub, NV2080_CTRL_CMD_BUS_GET_INFO_V2, par)
            if st:
                out["not_reported"].append(f"{name} (status 0x{st:x})")
            else:
                out["bus_info"][name] = par.busInfoList[0].data
    return out


def watch(rm, subs, args):
    """Append a JSON line when a counter moved, and every --heartbeat seconds."""
    prev, last = None, 0.0
    with open(args.out, "a", buffering=1) as f:
        while True:
            cur = {}
            for bdf, sub in subs:
                g = read_gpu(rm, sub, bus_info=False)
                cur[bdf] = {"counters": {k: v for k, v in g["counters"].items() if v}, "lanes": g.get("lane_counters", [])[:8]}
            now = time.time()
            if cur != prev or now - last >= args.heartbeat:
                row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "t": round(now, 3), "gpus": cur}
                if prev is None:
                    row["event"] = "start"
                f.write(json.dumps(row) + "\n")
                last = now
            prev = cur
            time.sleep(args.watch)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", help="write the reading to this file")
    ap.add_argument("--watch", type=float, metavar="SECONDS", help="log counter changes to --out at this interval until killed")
    ap.add_argument("--out", help="JSONL file for --watch")
    ap.add_argument("--heartbeat", type=float, default=300.0, help="with --watch: write a row at least this often")
    args = ap.parse_args()
    if args.watch and not args.out:
        ap.error("--watch needs --out")
    rm = RM()
    try:
        ids = AttachedIds()
        st = rm.control(rm.client, NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS, ids)
        if st:
            raise OSError(f"GPU id query failed, status 0x{st:x}")
        subs = sorted(attach(rm, g) for g in ids.gpuIds if g != 0xFFFFFFFF)
        if args.watch:
            watch(rm, subs, args)
        gpus = [{"bdf": bdf, **read_gpu(rm, sub)} for bdf, sub in subs]
    except KeyboardInterrupt:
        return
    finally:
        rm.close()
    for g in gpus:
        print(g["bdf"])
        print("    " + ("  ".join(f"{k} {v}" for k, v in g["counters"].items() if v) or "every counter is zero"))
        if "lane_counters" in g:
            print(f"    per lane {g['lane_counters'][:8]}  kinds seen: {', '.join(g['lane_error_types']) or 'none'}")
        print("    " + "  ".join(f"{k} 0x{v:x}" for k, v in g["bus_info"].items()))
        if g["not_reported"]:
            print("    not reported: " + ", ".join(g["not_reported"]))
    if args.json:
        json.dump({"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpus": gpus}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
