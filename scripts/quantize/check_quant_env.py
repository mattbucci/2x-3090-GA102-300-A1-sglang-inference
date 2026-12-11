#!/usr/bin/env python3
"""List files of the calibration env that differ from their install record.

A calibration env is only reproducible if every hand edit of an installed
package is also in this repo. This compares llmcompressor and
compressed-tensors against the hashes pip recorded at install time and against
the copies kept under patches/llmcompressor/. Exit 1 when an edited file has no
copy here, or the copy differs.

    python scripts/quantize/check_quant_env.py      # run with the env's python
"""
import base64
import csv
import hashlib
import importlib.metadata as md
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEPT = os.path.join(REPO, "patches", "llmcompressor")


def edited(dist_name: str) -> tuple[str, list[str]]:
    dist = md.distribution(dist_name)
    root = str(dist.locate_file(""))
    out = []
    for f in dist.files or []:
        if not str(f).endswith(".py") or f.hash is None:
            continue
        path = os.path.join(root, str(f))
        if not os.path.exists(path):
            out.append(f"{f} (missing)")
            continue
        digest = hashlib.new(f.hash.mode, open(path, "rb").read()).digest()
        if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != f.hash.value:
            out.append(str(f))
    return root, out


def main() -> int:
    bad = 0
    for name in ("llmcompressor", "compressed-tensors"):
        try:
            root, files = edited(name)
        except md.PackageNotFoundError:
            print(f"{name}: not installed in this env")
            bad += 1
            continue
        print(f"{name} {md.version(name)}: {len(files)} edited file(s)")
        for f in files:
            rel = f.split("/", 1)[1] if "/" in f else f
            kept = os.path.join(KEPT, rel)
            if name != "llmcompressor" or not os.path.exists(kept):
                print(f"  {f}: NO COPY in patches/llmcompressor/")
                bad += 1
            elif open(kept, "rb").read() != open(os.path.join(root, f), "rb").read():
                print(f"  {f}: differs from patches/llmcompressor/{rel}")
                bad += 1
            else:
                print(f"  {f}: same as patches/llmcompressor/{rel}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
