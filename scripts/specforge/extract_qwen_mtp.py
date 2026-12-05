#!/usr/bin/env python3
"""Extract the multi-token-prediction head of a Qwen3.6 / 3.8 checkpoint into a standalone draft directory.

The original checkpoints carry an MTP head (`mtp.*` tensors) that quantised conversions drop (our AWQ builds have
none). SGLang loads it as an EAGLE-style draft (models/qwen3_5_mtp.py): one full-attention block of its own, the
target's embedding and LM head shared, a one-layer KV pool. The draft directory needs only the original config.json
and the `mtp.*` tensors. After the M4 rig's scripts/extract_qwen_mtp.sh.

  scripts/specforge/extract_qwen_mtp.py Qwen/Qwen3.6-27B                 # -> $MODELS_DIR/drafts/Qwen3.6-27B-mtp
  scripts/specforge/extract_qwen_mtp.py ~/AI/models/Qwen3.6-35B-A3B-BF16 # a local base works too

From a hub repo only config.json, the index and the shards holding `mtp.*` are fetched (4.5 GB for Qwen3.6-27B),
into a temporary directory that is removed afterwards.
"""
import argparse, json, os, shutil, sys, tempfile


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="hub repo id of the original checkpoint, or a local directory holding it")
    ap.add_argument("--out", help="draft directory (default: $MODELS_DIR/drafts/<name>-mtp)")
    a = ap.parse_args()
    from safetensors import safe_open
    from safetensors.torch import save_file

    local = os.path.isdir(os.path.expanduser(a.source))
    name = os.path.basename(a.source.rstrip("/")).replace("-BF16", "")
    models = os.environ.get("MODELS_DIR", os.path.expanduser("~/AI/models"))
    out = a.out or os.path.join(models, "drafts", f"{name}-mtp")
    work = os.path.expanduser(a.source) if local else tempfile.mkdtemp(prefix="qwen-mtp-")
    try:
        if not local:
            from huggingface_hub import hf_hub_download
            for f in ("config.json", "model.safetensors.index.json"):
                hf_hub_download(a.source, f, local_dir=work)
        weight_map = json.load(open(os.path.join(work, "model.safetensors.index.json")))["weight_map"]
        mtp = {k: v for k, v in weight_map.items() if k.startswith("mtp.")}
        if not mtp:
            sys.exit(f"{a.source} has no mtp.* tensors")
        tensors = {}
        for shard in sorted(set(mtp.values())):
            if not local:
                print("fetching", shard, flush=True)
                hf_hub_download(a.source, shard, local_dir=work)
            with safe_open(os.path.join(work, shard), framework="pt", device="cpu") as f:
                for key in sorted(k for k, v in mtp.items() if v == shard):
                    tensors[key] = f.get_tensor(key)
        os.makedirs(out, exist_ok=True)
        # no index file: the loader then reads every *.safetensors in the folder
        save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
        # safetensors writes 0600; the docker-served image runs as uid 10001 and its checkpoint
        # preflight refuses an unreadable draft (all three MTP drafts, found at the v1.0.0 smoke)
        os.chmod(os.path.join(out, "model.safetensors"), 0o644)
        shutil.copyfile(os.path.join(work, "config.json"), os.path.join(out, "config.json"))
    finally:
        if not local:
            shutil.rmtree(work, ignore_errors=True)
    params = sum(t.numel() for t in tensors.values())
    print(f"{out}: {len(tensors)} tensors, {params / 1e6:.1f}M parameters, "
          f"{os.path.getsize(os.path.join(out, 'model.safetensors')) / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
