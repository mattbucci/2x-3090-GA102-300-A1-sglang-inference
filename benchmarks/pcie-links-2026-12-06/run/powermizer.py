#!/usr/bin/env python3
"""Read or set the NVIDIA driver's PowerMizer mode on every GPU through NVML (set needs root).
usage: powermizer.py get | set adaptive|max|auto"""
import ctypes
import sys

import pynvml as N

MODES = {"adaptive": N.NVML_POWER_MIZER_MODE_ADAPTIVE, "max": N.NVML_POWER_MIZER_MODE_PREFER_MAXIMUM_PERFORMANCE,
         "auto": N.NVML_POWER_MIZER_MODE_AUTO}
NAMES = {v: k for k, v in MODES.items()}


def get(h):
    m = N.c_nvmlDevicePowerMizerModes_v1_t()
    rc = N.nvmlDeviceGetPowerMizerMode_v1(h, ctypes.byref(m))
    if rc != N.NVML_SUCCESS:
        raise SystemExit(f"get failed: NVML return {rc}")
    return m


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("get", "set") or (sys.argv[1] == "set" and (len(sys.argv) < 3 or sys.argv[2] not in MODES)):
        sys.exit(__doc__)
    N.nvmlInit()
    rc_all = 0
    try:
        for i in range(N.nvmlDeviceGetCount()):
            h = N.nvmlDeviceGetHandleByIndex(i)
            if sys.argv[1] == "set":
                m = get(h)
                m.mode = MODES[sys.argv[2]]
                rc = N.nvmlDeviceSetPowerMizerMode_v1(h, ctypes.byref(m))
                if rc != N.NVML_SUCCESS:
                    print(f"GPU {i}: set {sys.argv[2]} failed, NVML return {rc}")
                    rc_all = 1
            m = get(h)
            print(f"GPU {i}: mode {NAMES.get(m.currentMode, m.currentMode)} (requested field {NAMES.get(m.mode, m.mode)}, supported mask {m.supportedPowerMizerModes})")
    finally:
        N.nvmlShutdown()
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
