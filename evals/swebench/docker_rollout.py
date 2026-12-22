#!/usr/bin/env python3
"""Docker-backed rollout: a coding-agent scaffold runs INSIDE a swebench
instance container. Same env as the official scoring harness (Python
3.6/3.8/3.9/..., conda testbed activated, all system deps installed) —
the model can run pytest mid-iteration against the actual environment
its fix will be graded in.

Per-instance flow:
  1. Pull the upstream eval image  swebench/sweb.eval.x86_64.<normalized>:latest
     (instance_id with __ -> _1776_ per the swebench tag convention).
  2. `--stack-mode image`: build a rollout image
     swebench-rollout/<instance_id>:latest  by adding Node + the scaffold
     roster + ripgrep on top of the eval image (Dockerfile.rollout).
     `--stack-mode bind` (omp lane): no build — the eval image runs as
     pulled and the scaffold binary + ripgrep are bind-mounted read-only
     from a host-staged stack (see the "stack mode" section below).
  3. Run a container with --network none (default) — the only reachable
     address is the SGLang server at 127.0.0.1:<port>, forwarded through
     net_bridge.py over a bind-mounted unix socket; /testbed's git history is re-initialised to
     HEAD first. Working directory is /testbed (already cloned +
     conda-activated by the upstream eval image). `--network-mode host` is
     the pre-2026-09-19 behaviour (exposure-confounded; study cells only).
  4. Exec the scaffold against the problem statement; capture the resulting
     `git diff` as the prediction patch.
  5. Append to predictions.jsonl in the v1 schema + a `rollout_scaffold`
     field so downstream tools can group by scaffold.

Per-(model, scaffold) results are isolated to their own output dir so
predictions, logs, and scores never collide across scaffolds:

    evals/swebench/runs/<preset>-<scaffold>-v2/
        predictions.jsonl                # rollout output
        predictions/<inst>.diff
        logs/<inst>.log
        scores-docker.jsonl              # filled by score_docker.py
        meta.json                        # scaffold + model + run metadata

Usage:
    python evals/swebench/docker_rollout.py \\
        --model sglang/coder-30b-eval \\
        --scaffold opencode \\
        --out evals/swebench/runs/coder-30b-opencode-v2 \\
        --skip-existing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
DOCKERFILE = THIS_DIR / "docker" / "Dockerfile.rollout"
DOCKER_CTX = THIS_DIR / "docker"


# claw-code DEPRECATED 2026-08-30 (unmaintained; kept for reproducing
# historical cells — R9700 retired it the same day). opencode-dcp = opencode
# with the Dynamic Context Pruning plugin (isolated HOME, see Dockerfile).
# omp = oh-my-pi, the bun-compiled pi-family agent (R9700's sixth scaffold).
SUPPORTED_SCAFFOLDS = ("opencode", "opencode-dcp", "little-coder", "little-coder-rtk", "claw-code", "prime", "dcode", "omp")

# --- scaffold pins ------------------------------------------------------------
# A cell is ONE scaffold version end to end. Every row and meta.json run record
# carries `scaffold_pin` (derived from the Dockerfile ARGs, so it cannot drift
# from the image) and a resume (--skip-existing, Phase-4 re-roll) refuses a
# cell whose rows ran under a different pin — a changed pin is a NEW cell; the
# old one gets a quarantine suffix (`-pi068`, 2026-10-09). The little-coder
# lanes name the pi backend the npm pin bundles (verified inside the image).
LITTLE_CODER_PI = {
    "1.1.0": "@mariozechner/pi-coding-agent@0.68.1",
    "1.19.0": "@earendil-works/pi-coding-agent@0.83.0",
}
# Rows written before 2026-10-09 carry no scaffold_pin: what those lanes ran.
# Only little-coder changed — the control lane was the global 1.1.0 install
# until the R9700 ask (154ef56) re-pinned it to the rtk lane's 1.19.0 prefix so
# the RTK A/B stops being a pi-0.68-vs-0.83 comparison. Every other scaffold's
# legacy pin is its current one.
LEGACY_SCAFFOLD_PINS = {"little-coder": "little-coder@1.1.0/@mariozechner/pi-coding-agent@0.68.1"}


def dockerfile_args() -> dict[str, str]:
    """`ARG NAME=VALUE` pins from Dockerfile.rollout (trailing comments dropped)."""
    out = {}
    for line in DOCKERFILE.read_text().splitlines():
        m = re.match(r"^ARG\s+([A-Z_]+)=(\S+)", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def scaffold_pin(scaffold: str) -> str:
    """The version pin a lane's rows carry (see the section comment above)."""
    a = dockerfile_args()
    lc_ver = a["LITTLE_CODER_RTK_VERSION"]   # both little-coder lanes run the /opt/lc-rtk prefix
    lc = f"little-coder@{lc_ver}/{LITTLE_CODER_PI.get(lc_ver, 'pi-coding-agent@unverified')}"
    return {
        "opencode": f"opencode-ai@{a['OPENCODE_VERSION']}",
        "opencode-dcp": f"opencode-ai@{a['OPENCODE_VERSION']}+opencode-dcp@{a['OPENCODE_DCP_VERSION']}",
        "little-coder": lc,
        "little-coder-rtk": f"{lc}+rtk@{a['RTK_VERSION']}",
        "prime": f"prime-agent@{a['PRIME_AGENT_VERSION']}",
        "dcode": f"deepagents-code@{a['DCODE_VERSION']}",
        "omp": f"omp@{a['OMP_VERSION']}",
        "claw-code": "claw-code@retired-2026-08-30",
    }[scaffold]


def check_cell_pin(predictions_path: Path, scaffold: str,
                   stack_mode: str | None = None, copy_mask: bool | None = None) -> tuple[bool, str]:
    """(ok, message) — ok when every existing row of the cell ran under the pin
    this code rolls for `scaffold` (rows without the field count as the legacy
    pin). Called before any resume touches the file (docker_rollout.py
    --skip-existing; reroll_infra_failures.py BEFORE it strips).

    With `stack_mode` given, the rows must also have run under that stack mode
    (rows without `stack_mode` are `image`, the only mode before 2026-12): a
    cell is one harness configuration end to end, the same rule as the pin.

    With `copy_mask` given, the rows must also agree on the copy mask (issue
    #49; rows without `copy_mask` were rolled before it existed and are off)."""
    want = scaffold_pin(scaffold)
    legacy = LEGACY_SCAFFOLD_PINS.get(scaffold, want)
    seen: dict[str, int] = {}
    modes: dict[str, int] = {}
    masks: dict[bool, int] = {}
    crashed = 0
    for line in predictions_path.read_text().splitlines():
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("rollout_error"):
            # The instance crashed before any scaffold ran (per-instance image
            # build / staging raised — the exception path below): no model
            # output, so no pin evidence either way. Rows written before
            # 2026-10-21 carry no `scaffold_pin`; read as the legacy pin they
            # blocked the little-coder Phase-4 re-roll of the 2026-10-20 cycle
            # (29 build-crash rows from the prime-agent-pruning outage counted
            # as pi 0.68). The audit classes them infra and the re-roll strips
            # them whatever pin they carry.
            crashed += 1
            continue
        pin = d.get("scaffold_pin") or legacy
        seen[pin] = seen.get(pin, 0) + 1
        mode = d.get("stack_mode") or "image"
        modes[mode] = modes.get(mode, 0) + 1
        mask = bool(d.get("copy_mask"))
        masks[mask] = masks.get(mask, 0) + 1
    bad = {pin: n for pin, n in seen.items() if pin != want}
    if bad:
        return False, (f"SCAFFOLD PIN MISMATCH: {predictions_path} holds {bad} rows but this code rolls "
                       f"{want!r} — a changed pin is a new cell: rename the old dir with a quarantine "
                       f"suffix and roll fresh (never mix pins inside one predictions.jsonl)")
    if stack_mode is not None:
        bad_modes = {m: n for m, n in modes.items() if m != stack_mode}
        if bad_modes:
            return False, (f"STACK MODE MISMATCH: {predictions_path} holds {bad_modes} rows but this run is "
                           f"--stack-mode {stack_mode} — a changed stack mode is a new cell: roll it under "
                           f"a new run tag (never mix stack modes inside one predictions.jsonl)")
    if copy_mask is not None:
        bad_masks = {("on" if m else "off"): n for m, n in masks.items() if m != copy_mask}
        if bad_masks:
            fix = (f"resume this cell with --no-copy-mask ({COPY_MASK_ENV}=0), or roll the mask under a new run tag"
                   if copy_mask else f"resume this cell with --copy-mask ({COPY_MASK_ENV}=1)")
            return False, (f"COPY MASK MISMATCH: {predictions_path} holds {bad_masks} rows (rows rolled before "
                           f"the copy mask existed are off) but this run has the copy mask "
                           f"{'on' if copy_mask else 'off'} — never mix both inside one predictions.jsonl: {fix}")
    tail = f", {crashed} crash rows (no scaffold ran) not counted" if crashed else ""
    mode_note = f", stack mode {stack_mode}" if stack_mode is not None else ""
    mask_note = f", copy mask {'on' if copy_mask else 'off'}" if copy_mask is not None else ""
    return True, f"scaffold pin {want!r}{mode_note}{mask_note} ({sum(seen.values())} existing rows match{tail})"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   help="Scaffold-side model id. opencode/little-coder format: "
                        "<provider>/<served-name>. Examples: sglang/coder-30b-eval, "
                        "openai/coder-30b-eval. Provider is opaque to the rollout — "
                        "just controls the scaffold's request routing.")
    p.add_argument("--scaffold", default="opencode", choices=SUPPORTED_SCAFFOLDS,
                   help="Which agent scaffold to invoke inside the container.")
    p.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite",
                   help="HF dataset id (Lite=300, Verified=500)")
    p.add_argument("--split", default="test")
    p.add_argument("--instances", type=int, default=0,
                   help="Limit to first N instances (0 = all)")
    p.add_argument("--instance-ids", nargs="*", default=None,
                   help="Specific instance IDs to run (overrides --instances)")
    p.add_argument("--out", required=True,
                   help="Output dir for predictions + logs (per-scaffold convention: "
                        "evals/swebench/runs/<preset>-<scaffold>-v2/)")
    p.add_argument("--timeout", type=int, default=1800,
                   help="Per-instance scaffold timeout (seconds). v2 opencode "
                        "distribution: p50=121s, p90=210s, p99=1014s, max=1328s — "
                        "1800s catches all but pathological cases. little-coder + "
                        "claw-code default to the same ceiling pending real data.")
    p.add_argument("--server-url", default="http://127.0.0.1:23334",
                   help="SGLang server base URL (used for preflight)")
    p.add_argument("--served-name", default=None,
                   help="Served model name (defaults to model id after slash)")
    p.add_argument("--context-window", type=int, default=0,
                   help="Token budget every scaffold is told the model has. 0 (default) "
                        "= read max_model_len from the server's /v1/models so the "
                        "scaffold budget always equals the served KV window. Found "
                        "2026-09-11: little-coder's pi ran every preset at a 32,768 "
                        "fallback (unknown model id -> first packaged models.json "
                        "entry), prime-agent defaulted to 128K, dcode to a 170K "
                        "summarization trigger, and opencode.json carried 32K for "
                        "several presets. Budget is now injected per run (see "
                        "build_scaffold_invocation) and recorded in meta.json.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip instances that already have a prediction")
    p.add_argument("--max-empty-streak", type=int, default=10,
                   help="Abort after this many consecutive empty diffs")
    p.add_argument("--network-mode", default="none", choices=("none", "host"),
                   help="Rollout container network. `none` (default) = no network; the "
                        "scaffold reaches the server through a loopback bridge over a "
                        "bind-mounted unix socket (net_bridge.py) and release tags / "
                        "non-HEAD refs are stripped from the work tree. `host` = the "
                        "pre-2026-09-19 configuration (answer leakage: webfetch/curl "
                        "reach GitHub) — exposure studies only.")
    p.add_argument("--keep-containers", action="store_true",
                   help="Don't `docker rm` after each instance (debug)")
    p.add_argument("--no-pull", action="store_true",
                   help="Skip `docker pull` of the upstream eval image (use only if "
                        "already cached locally; otherwise the build will fail)")
    p.add_argument("--rebuild-image", action="store_true",
                   help="Force `docker build` even when the rollout image already "
                        "exists. Use after Dockerfile.rollout changes (e.g. adding "
                        "a new scaffold) so the layered binaries are present.")
    p.add_argument("--stack-mode", default=default_stack_mode(), choices=STACK_MODES,
                   help="How the scaffold gets into the container. `image` = build "
                        "swebench-rollout/<iid> per instance (Dockerfile.rollout, the whole "
                        "roster). `bind` = run the official eval image as pulled and "
                        "bind-mount the lane's scaffold binary + ripgrep read-only from a "
                        f"host-staged stack; scaffolds with a bind stack: {', '.join(BIND_SCAFFOLDS)}. "
                        f"Default from ${STACK_MODE_ENV}, else image.")
    p.add_argument("--copy-mask", action=argparse.BooleanOptionalAction, default=default_copy_mask(),
                   help="Before the scaffold starts, delete or make sourceless every other installed "
                        "copy of the package under test (conda base env, conda package cache, pip's "
                        "vendored copy: newer than the base commit; mask_copies.py). "
                        f"Default from ${COPY_MASK_ENV}, else on.")
    return p.parse_args()


# Activate the SWE-bench `testbed` conda env EXPLICITLY inside the container
# script. `bash -lc` only reaches `conda activate testbed` through
# /root/.bashrc; the lanes that override HOME for config isolation
# (opencode-dcp -> /opt/dcp-home, little-coder-rtk -> /opt/rtk-home) skipped it
# and ran the scaffold on the miniconda BASE interpreter while the prompt
# promised the repo env. qwen38 receipts (2026-09-07): "No module named
# <repo>" in 34% of DCP sessions vs 10% opencode control; env-hunting in 85%
# of RTK ledgers; 5 timeouts in the first 40 RTK instances vs 0 control.
# Idempotent for HOME=/root lanes (same env the login shell already gave).
ACTIVATE_TESTBED = (
    "if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then\n"
    "  source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed\n"
    "fi\n"
)


# Uniform per-request output budget for every scaffold. Thinking models emit
# long reasoning traces: opencode's packaged `limit.output: 8192` truncated
# 38 of 293 qwen38 opencode sessions, 35 of which ended as empty patches (69%
# of that cell's empties; 62% on the DCP lane), pi's 16384 hit the cap 29x
# in the first 250 little-coder sessions. Must EQUAL each scaffold's compaction
# reserve: SGLang 400s any request whose prompt + max_tokens exceeds the served
# window (presets deliberately don't pass --allow-auto-truncate, which would
# also silently truncate over-long prompts), so the scaffold has to compact
# before the prompt reaches window - OUTPUT_BUDGET.
OUTPUT_BUDGET = 32768
# What the wire actually carries: pi-ai 0.68 (little-coder 1.1.0) and
# prime-agent 0.8.1 clamp `Math.min(model.maxTokens, 32000)` in
# simple-options.js; the current @earendil-works pi (rtk lane), opencode, omp
# and prime-agent 0.10.0 (an explicit models.json maxTokens bypasses its
# 32000 catalog cap — pa-ai simple_options.rs) send OUTPUT_BUDGET as-is.
# scaffold_request_audit.py checks caps against this floor.
OUTPUT_CAP_FLOOR = 32000

# Thinking policy: every scaffold runs the model at its MAXIMUM thinking
# tier. No scaffold may send `reasoning_effort` (pi's default "medium"
# halved qwen38's budget; pi also clamps xhigh->high, which the Qwen3.8
# template rejects) or `enable_thinking: false`. Sending nothing lets the
# served chat template's default apply — the preset owns that default
# (Qwen3.8 -> xhigh, Qwen3.5/3.6 -> on; gemma4 presets pass
# --default-chat-template-kwargs). scaffold_request_audit.py asserts this.


# Server credential. Bare-metal serving (SERVE_MODE=bare in run_model_cycle.sh)
# runs without --api-key and every scaffold sends a placeholder; serving from
# the OCI image (SERVE_MODE=docker) goes through secure-launch, which requires
# an API key, so serve_backend.sh mints one per cycle and points
# SWEBENCH_API_KEY_FILE at it. The same value is handed to every scaffold's
# provider config and used by our own preflight / model-card reads.
API_KEY_PLACEHOLDER = "noop"


def api_key() -> str:
    path = os.environ.get("SWEBENCH_API_KEY_FILE")
    if path:
        with open(path) as fh:
            key = fh.readline().strip()
        if not key:
            raise ValueError(f"SWEBENCH_API_KEY_FILE={path} is empty")
        return key
    return os.environ.get("SWEBENCH_API_KEY") or API_KEY_PLACEHOLDER


def api_auth_enabled() -> bool:
    return api_key() != API_KEY_PLACEHOLDER


def _auth_headers() -> dict:
    h = {"Content-Type": "application/json"}
    if api_auth_enabled():
        h["Authorization"] = f"Bearer {api_key()}"
    return h


def _pi_settings_snippet(agent_dir: str, extra: dict | None = None,
                         reserve: int = OUTPUT_BUDGET) -> str:
    """Shell lines that merge `compaction.reserveTokens = reserve` (default
    OUTPUT_BUDGET) into a pi-family global settings.json (pi-coding-agent /
    prime-agent both default 16384: pi compacts at contextWindow -
    reserveTokens, so the reserve must cover the request's
    max_completion_tokens or the server rejects the turn; prime-agent 0.10.0
    subtracts the request's output budget ITSELF, so its lane passes the
    4096 floor — see the prime branch). `agent_dir` is a shell expression
    ($HOME/.pi/agent, /root/.prime/agent). `extra` merges further top-level
    keys (shallow) into the same file."""
    js = (
        'const fs=require("fs");const d=process.argv[1];const p=d+"/settings.json";'
        'fs.mkdirSync(d,{recursive:true});'
        'let s={};try{s=JSON.parse(fs.readFileSync(p,"utf8"))}catch(e){}'
        f's.compaction=Object.assign({{}},s.compaction||{{}},{{reserveTokens:{int(reserve)}}});'
        + (f'Object.assign(s,{json.dumps(extra, separators=(",", ":"))});' if extra else '') +
        'fs.writeFileSync(p,JSON.stringify(s,null,2));'
        'console.error("context budget: "+p+" compaction="+JSON.stringify(s.compaction));'
    )
    return f"node -e '{js}' \"{agent_dir}\"\n"


# opencode (1.14.25) forks `npm install @opencode-ai/plugin` into every config
# directory at startup (Config -> Npm.install, a detached fiber) and PLUGIN
# LOADING AWAITS IT (plugin/index.ts waitForDependencies) — so the DCP lane,
# the only one with a plugin, paid npm's offline retry schedule under
# --network none: 3 attempts (0 / +10 s / +60 s) per packument before the
# stale-cache fallback, i.e. 70 s per package, sequential down the dependency
# tree. The per-instance image is built minutes before the run, so the build's
# packuments are still inside their 5-minute max-age and the first session paid
# one round (DCP pre = 264 s vs opencode 193 s, lane_overhead.py); the 120 s
# cleanup pass ran ~10 min later against a stale cache and was killed at its
# timeout before issuing a request (cleanup session present on 11/276 DCP vs
# 276/276 control, qwen38 v4). npm's offline mode makes a cache miss fail
# immediately (`cache mode is 'only-if-cached'`), the plugin still loads, and
# the lane boots in 3 s (probe_opencode_subagent_permission.py --scaffold
# opencode-dcp, boot_seconds). Dockerfile.rollout also pre-installs the
# package into both config homes so the install is a no-op; this env is the
# belt for any future opencode dependency the pre-install does not cover.
NPM_OFFLINE_ENV = "npm_config_offline=true"


# Global opencode permission policy, written into every lane's opencode.json
# per run. opencode 1.14.25's `--dangerously-skip-permissions` only answers
# the MAIN session's permission asks (cli/cmd/run.ts: `if
# (permission.sessionID !== sessionID) continue`); a `task` subagent's ask has
# no responder under `opencode run`, so its tool part stays `running` until
# the rollout wall (2 of the 33 first-pass walls in the qwen38 opencode v4
# cell: django-16820, matplotlib-23562 — audit_wall_causes.py `permission_hang`).
# The agent defaults (agent/agent.ts) leave three `ask` sources even with the
# flag: `external_directory` (any bash/read/edit path outside /testbed —
# `cd /tmp`, `cat /etc/resolv.conf`), `doom_loop` (same call repeated) and
# `read` of `*.env` files. User config (`cfg.permission`) is merged AFTER
# every agent's defaults and the evaluator takes the LAST matching rule, so a
# global block reaches build, general, explore and custom agents alike.
# Gate: probe_opencode_subagent_permission.py (GPU-free; a scripted server
# drives task → subagent bash `cd /tmp && ls` through the real image).
OPENCODE_PERMISSION = {
    "external_directory": "allow",
    "doom_loop": "allow",
    "read": {"*.env": "allow", "*.env.*": "allow"},
}


def _opencode_budget_snippet(served_name: str, context_window: int) -> str:
    """Shell lines that pin `provider.sglang.models[<served>].limit.context`
    in the lane's ~/.config/opencode/opencode.json to the served window
    (adding the entry if the preset is missing — the old "new preset needs
    an opencode.json entry + image nuke" landmine), `limit.output` to
    OUTPUT_BUDGET (opencode sends max_tokens = min(limit.output,
    OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX) and auto-compacts at
    limit.context - that) and the provider apiKey to the server credential
    (see api_key), and the global `permission` block to OPENCODE_PERMISSION
    (logged as `permission: opencode.json ...`). HOME-relative, so the DCP
    lane's /opt/dcp-home copy is the one edited there."""
    js = (
        'const fs=require("fs");const p=process.env.HOME+"/.config/opencode/opencode.json";'
        'const d=JSON.parse(fs.readFileSync(p,"utf8"));const m=d.provider.sglang.models;'
        f'const id={json.dumps(served_name)};const e=m[id]||(m[id]={{name:id,tool_call:true}});'
        f'e.limit=Object.assign({{}},e.limit||{{}},{{context:{int(context_window)},output:{OUTPUT_BUDGET}}});'
        f'd.provider.sglang.options.apiKey={json.dumps(api_key())};'
        f'd.permission=Object.assign({{}},d.permission||{{}},{json.dumps(OPENCODE_PERMISSION)});'
        'fs.writeFileSync(p,JSON.stringify(d,null,2));'
        'console.error("context budget: opencode.json "+id+" limit="+JSON.stringify(e.limit));'
        'console.error("permission: opencode.json "+JSON.stringify(d.permission));'
    )
    return f"node -e '{js}'\n"


def _little_coder_budget_snippet(pkg_root: str, served_name: str, context_window: int) -> str:
    """Shell lines that write a per-run little-coder models file declaring the
    served model under the llamacpp provider (copying the packaged provider's
    api/baseUrl) and export LITTLE_CODER_MODELS_FILE so both little-coder
    1.1.0 and 1.19.0 load it (provider-level merge over the packaged file).
    Without it pi's model resolver clones the first packaged entry: 32K.
    The provider apiKey is written as the literal credential: the packaged
    value is the env-var NAME `LLAMACPP_API_KEY`, which pi 0.68 (1.1.0)
    resolves through the environment but the current @earendil-works pi
    (1.19.0, rtk lane) sends verbatim — `Bearer LLAMACPP_API_KEY` on the
    wire (caught by scaffold_request_audit.py's auth check, 2026-09-19).
    `compat.supportsReasoningEffort:false` keeps pi from sending its default
    `reasoning_effort: medium` (see the thinking policy above); maxTokens and
    the settings.json compaction reserve are both OUTPUT_BUDGET."""
    js = (
        f'const fs=require("fs");const pkg=JSON.parse(fs.readFileSync({json.dumps(pkg_root + "/models.json")},"utf8"));'
        f'const prov=pkg.providers.llamacpp;const id={json.dumps(served_name)};'
        f'prov.apiKey={json.dumps(api_key())};'
        f'prov.models=[{{id:id,name:id+" (SGLang, served window)",reasoning:true,input:["text"],'
        f'contextWindow:{int(context_window)},maxTokens:{OUTPUT_BUDGET},cost:{{input:0,output:0,cacheRead:0,cacheWrite:0}},'
        'compat:{supportsReasoningEffort:false}}];'
        'fs.writeFileSync("/tmp/sweb-little-coder-models.json",JSON.stringify({providers:{llamacpp:prov}},null,2));'
        'console.error("context budget: little-coder models.json "+id+" contextWindow="+prov.models[0].contextWindow);'
    )
    return (f"node -e '{js}'\nexport LITTLE_CODER_MODELS_FILE=/tmp/sweb-little-coder-models.json\n"
            + _little_coder_profile_snippet(pkg_root, served_name, context_window)
            + _pi_settings_snippet("$HOME/.pi/agent"))


# little-coder per-model profile pinned for the served model (R9700 finding,
# their commit 96a61f5, 2026-09-13; verified in both of our prefixes). The
# package's benchmark-profiles extension resolves `little_coder.model_profiles`
# from the PACKAGE's own .pi/settings.json (exact key, then prefix, then
# `default_model_profile`); an unknown served model gets the default profile:
# 1.1.0 = thinking_budget 2048 / context_limit 32768 / temperature 0.3,
# 1.19.0 = thinking_budget 4096 / temperature 0.3. The thinking-budget
# extension counts thinking_delta chars/3.5 and on breach ABORTS the turn,
# flips pi's thinking level to "off" (which only drops `reasoning_effort` —
# we never send it, so the template keeps thinking at its default) and queues
# "[thinking budget exceeded] Please commit to an implementation now" — at
# xhigh that is an abort->nudge loop until the rollout timeout (R9700: 3258
# iterations in 90 s on a ~6K-token thinking stream). The profile beats
# LITTLE_CODER_THINKING_BUDGET (profile || env || default), so pinning the
# key is the only lever. No `temperature`: the extension then injects
# nothing and SGLang applies the checkpoint's generation_config, the same
# sampling every other lane gets (lanes before 2026-09-13 ran at T=0.3).
LC_MODEL_PROFILE = {
    "max_tokens": OUTPUT_BUDGET,   # informational; the wire cap is models.json maxTokens
    "thinking_budget": 1000000,    # never trips the abort (server-bound instead)
    "skill_token_budget": 300,     # unchanged package defaults from here down
    "knowledge_token_budget": 200,
    "system_prompt_budget": 0,
    "max_retries": 1,
}


def _little_coder_profile_snippet(pkg_root: str, served_name: str, context_window: int) -> str:
    """Shell lines that pin `little_coder.model_profiles["llamacpp/<served>"]`
    in the package's .pi/settings.json (see LC_MODEL_PROFILE). The image is
    rebuilt per instance, so this runs on every rollout; the file lives inside
    the npm package (an upgrade drops it)."""
    prof = dict(LC_MODEL_PROFILE, context_limit=int(context_window))
    js = (
        f'const fs=require("fs");const p={json.dumps(pkg_root + "/.pi/settings.json")};'
        'const d=JSON.parse(fs.readFileSync(p,"utf8"));const lc=d.little_coder||(d.little_coder={});'
        f'const mp=lc.model_profiles||(lc.model_profiles={{}});const k="llamacpp/"+{json.dumps(served_name)};'
        f'mp[k]={json.dumps(prof, separators=(",", ":"))};'
        'fs.writeFileSync(p,JSON.stringify(d,null,2)+"\\n");'
        'console.error("context budget: little-coder model profile "+k+" "+JSON.stringify(mp[k]));'
    )
    return f"node -e '{js}'\n"


# --- network isolation -------------------------------------------------------
# 2026-09-19: with `--network=host` the scaffolds' web tools and bash network
# reached the upstream fix — 54 % of qwen38 opencode instances exposed, 21 %
# fetched their own PR diff (benchmarks/quality/swebench-leak-audit-qwen38-
# netopen-2026-09-19.md; R9700 found 45–61 % on their lanes first). The
# container now runs with no network; only 127.0.0.1:<server port> works,
# through net_bridge.py over a unix socket the host half forwards to SGLang.
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
from net_bridge import DEFAULT_CONTAINER_PORT, DEFAULT_CONTAINER_SOCK  # noqa: E402

BRIDGE_SOCK_IN_CONTAINER = DEFAULT_CONTAINER_SOCK   # neutral: the path shows in mountinfo
BRIDGE_SCRIPT_IN_CONTAINER = "/sandbox/net_bridge.py"
# Every scaffold config in the image points at 127.0.0.1:23334 (opencode.json,
# the pi / prime models files, omp models.yml, OPENAI_BASE_URL for dcode). The container half of
# the bridge always binds that port; the host half forwards to --server-url,
# so the host may serve from any port (docker-mode SGLang, a capture server).
# The container half is launched with NO argv (it reads these defaults from
# the staged script), so neither the port nor the socket path is in `ps`
# inside the sandbox (2026-10-25; the R9700 recall audit found a lane where
# the model read the port off `ps` and self-dispatched to the served model).
CONTAINER_SERVER_PORT = DEFAULT_CONTAINER_PORT
# the images' base python (modern, has asyncio unix sockets); the testbed env
# may be python 3.5 on old django instances
CONTAINER_PY = "/opt/miniconda3/bin/python3"
_BRIDGE_PROC = None


def start_host_bridge(server_url: str) -> Path:
    """Host half of the bridge: unix socket -> server TCP. Lives for the run
    (PDEATHSIG so a SIGKILLed lane does not leave a listener on a dead socket)."""
    global _BRIDGE_PROC
    import atexit
    from urllib.parse import urlparse
    u = urlparse(server_url)
    port = u.port or 80
    run_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    if not run_dir.is_dir():
        run_dir = Path("/tmp")
    sock = run_dir / f"bridge-{os.getpid()}.sock"  # unix paths cap at ~107 bytes; neutral name (mountinfo)

    def _die_with_parent():
        try:
            import ctypes
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, 15)  # PR_SET_PDEATHSIG, SIGTERM
        except Exception:
            pass

    _BRIDGE_PROC = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve().parent / "net_bridge.py"),
         "host", str(sock), u.hostname or "127.0.0.1", str(port)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        preexec_fn=_die_with_parent,
    )
    for _ in range(50):
        if sock.exists():
            break
        time.sleep(0.1)
    if not sock.exists():
        raise RuntimeError("network bridge socket did not appear (net_bridge.py host)")

    def _stop():
        if _BRIDGE_PROC and _BRIDGE_PROC.poll() is None:
            _BRIDGE_PROC.kill()
        try:
            sock.unlink()
        except FileNotFoundError:
            pass
    atexit.register(_stop)
    return sock


def network_docker_args(network_mode: str, bridge_sock: Path | None, stage: Path) -> list[str]:
    """docker-run arguments for the chosen network mode plus the per-instance
    session-store mount every mode gets (audit_leakage.py reads it). Every
    bind source lives under the neutral staging dir (see stage_instance_mounts)."""
    args = ["--mount", f"type=bind,src={stage / 'sessions'},dst=/sessions"]
    if network_mode == "host":
        return ["--network=host", *args]
    return [
        "--network", "none",
        "--mount", f"type=bind,src={stage / 'bridge.py'},dst={BRIDGE_SCRIPT_IN_CONTAINER},readonly",
        "--mount", f"type=bind,src={bridge_sock},dst={BRIDGE_SOCK_IN_CONTAINER}",
        *args,
    ]


# --- harness-owned cue hygiene (2026-09-20, after R9700's benchmark-recall
# finding) ------------------------------------------------------------------
# /proc/self/mountinfo inside the container prints the HOST source path of
# every bind mount (`mount` and `df` do not). Mounting straight from
# evals/swebench/runs/<preset>-<scaffold>-v3/{sessions,logs}/<iid>... handed
# the sandbox the benchmark name, the instance id, the model and the scaffold
# in one `cat`. So every per-instance bind source is staged under a neutral
# temp dir (/var/tmp/rs-XXXX: prompt.md, bridge.py with docstring + comments
# stripped, an empty sessions/), moved back to <run>/sessions/<iid> after the
# container exits, and the docker command line is refused if any mount source
# or the inner script still names the benchmark or the instance. The cues the
# official sweb.eval image itself carries (/testbed, its "SWE-bench" HEAD
# commit + /root/.gitconfig) are left alone on purpose: those are the shared
# cue set both rigs' matrices run under.
STAGE_ROOT = Path("/var/tmp")
CUE_RE = re.compile(r"swe[-_ ]?bench", re.I)


def strip_python_source(src: str) -> str:
    """Drop the module/function docstrings and every comment (ast round-trip)."""
    import ast
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body.pop(0)
                if not body:
                    body.append(ast.Pass())
    return ast.unparse(tree) + "\n"


def stage_instance_mounts(prompt: str, copy_mask: bool = False) -> Path:
    """Create the neutral per-instance staging dir with the bind sources."""
    import tempfile
    stage = Path(tempfile.mkdtemp(prefix="rs-", dir=STAGE_ROOT))
    (stage / "sessions").mkdir()
    (stage / "prompt.md").write_text(prompt)
    here = Path(__file__).resolve().parent
    (stage / "bridge.py").write_text(strip_python_source((here / "net_bridge.py").read_text()))
    if copy_mask:
        (stage / COPY_MASK_STAGED).write_text(strip_python_source((here / "mask_copies.py").read_text()))
    os.chmod(stage, 0o755)
    return stage


def collect_stage(stage: Path, sessions_dir: Path) -> None:
    """Move the session snapshot to its audited home and drop the staging dir."""
    if sessions_dir.exists():
        shutil.rmtree(sessions_dir, ignore_errors=True)   # a re-roll replaces the old snapshot
    sessions_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(stage / "sessions"), str(sessions_dir))
    except Exception as e:  # noqa: BLE001 — root-owned leftovers when the snapshot step never ran
        print(f"  ! session snapshot not collected ({type(e).__name__}: {e}); left at {stage}", flush=True)
        return
    shutil.rmtree(stage, ignore_errors=True)


def assert_no_harness_cues(cmd: list[str], iid: str) -> None:
    """Refuse a docker command whose mount sources, env values or inner script
    name the benchmark or the instance (the prompt text travels by file, so
    only the problem statement itself can legitimately carry either)."""
    hits = []
    for i, a in enumerate(cmd):
        if a in ("--name", "--workdir") or (i and cmd[i - 1] in ("--name",)):
            continue   # container name is host-side only (hostname = container id)
        if a.startswith("type=bind,src="):
            src = a.split("src=", 1)[1].split(",", 1)[0]
            if CUE_RE.search(src) or iid in src:
                hits.append(f"mount source {src}")
        elif i and cmd[i - 1] == "-v":
            src = a.split(":", 1)[0]
            if CUE_RE.search(src) or iid in src:
                hits.append(f"mount source {src}")
        elif i and cmd[i - 1] == "--env":
            if CUE_RE.search(a) or iid in a:
                hits.append(f"env {a.split('=', 1)[0]}")
    inner = cmd[-1]
    if CUE_RE.search(inner) or iid in inner:
        hits.append("inner script (visible in `ps` for the whole run)")
    if hits:
        raise RuntimeError("harness cue would reach the sandbox: " + "; ".join(hits))


# --- copy mask (issue #49) ----------------------------------------------------
# The official eval images hold a second, NEWER copy of some packages under
# test outside /testbed: conda's base env and pip's _vendor both carry
# `requests` 2.31.0, the conda package cache keeps `xarray` 2025.4.0. Stuck
# agents look for one (`find / -name models.py -path '*requests*'`) and read
# the fixed code: 22 of 132 requests / xarray instance-lane cells over 12
# scored lanes. mask_copies.py runs in the prelude, after the git re-init:
# cache copies are deleted, module copies are compiled to bytecode and lose
# their source (conda and pip still import them), the env's own install of the
# base commit is kept. Staged like the bridge script (comments and docstrings
# stripped, neutral name); the call carries only the package names, and the
# repo table stays on the host (repo_packages.py). Rows and meta.json carry
# `copy_mask`; check_cell_pin refuses a resume that would mix on and off.
from repo_packages import package_names  # noqa: E402

COPY_MASK_ENV = "SWEBENCH_COPY_MASK"
COPY_MASK_STAGED = "prep.py"
COPY_MASK_SCRIPT_IN_CONTAINER = "/sandbox/prep.py"


def default_copy_mask() -> bool:
    """$SWEBENCH_COPY_MASK (1/0, on/off, true/false, yes/no) if set, else on.
    An unknown value is an error, the same rule as the stack mode."""
    v = os.environ.get(COPY_MASK_ENV, "").strip().lower()
    if v in ("", "1", "on", "true", "yes"):
        return True
    if v in ("0", "off", "false", "no"):
        return False
    raise SystemExit(f"{COPY_MASK_ENV}={v!r}: expected 1/0 (on/off, true/false, yes/no)")


def copy_mask_mount_args(stage: Path) -> list[str]:
    return ["--mount", f"type=bind,src={stage / COPY_MASK_STAGED},dst={COPY_MASK_SCRIPT_IN_CONTAINER},readonly"]


def copy_mask_call(names: tuple[tuple[str, ...], tuple[str, ...]]) -> str:
    """Shell that runs the staged mask on the images' base python. The script
    reports `isolation: copy ...` / `isolation: copies ... left=N` on stderr
    and exits 0; a crash is reported here and the run goes on. Either way
    audit_leakage.py stops the cell, so a failed mask is never a model verdict."""
    import shlex
    imports, dists = names
    py = f"$( [ -x {CONTAINER_PY} ] && echo {CONTAINER_PY} || command -v python3 )"
    return (f"\"{py}\" {COPY_MASK_SCRIPT_IN_CONTAINER} --imports {' '.join(map(shlex.quote, imports))} "
            f"--dists {' '.join(map(shlex.quote, dists))} "
            "|| echo \"isolation: copies failed rc=$?\" >&2\n")


def isolation_prelude(network_mode: str, port: int = CONTAINER_SERVER_PORT,
                      copy_names: tuple[tuple[str, ...], tuple[str, ...]] | None = None) -> str:
    """Shell that runs before the scaffold: bring up the loopback bridge and
    prove the server is reachable through it (exit 97 = infra, never a model
    verdict), then re-initialise /testbed's git history to ONE commit holding
    exactly the original tracked set, authored `eval <eval@local>`.

    That replaces the earlier ref strip (tags / non-HEAD branches / remotes):
    the official sweb.eval image's HEAD is a commit *by* `SWE-bench
    <setup@swebench.com>` *titled* `SWE-bench` (reflog too), so the first
    `git log` told the model which benchmark it was in — and R9700's recall
    audit (2026-09-20) put 17 of 19 wall hits in sessions naming the benchmark
    30+ times. Their sandbox re-inits the tree the same way (1 commit,
    eval@local), so the two matrices share the residual cue set: `/testbed`,
    the `testbed` conda env, the issue text and the prompt's "Do not modify
    tests" line. `git ls-files` + `add -f --pathspec-from-file` keeps the
    tracked set bit-identical (no .gitignore drift: audit_leakage.py gates on
    `dirty=` equalling `dirty_before=` on the `isolation: git=` line —
    `dirty_before` is the image's own `git status --porcelain` count, 0 for
    every Lite image except psf__requests-863, which ships an untracked,
    un-ignored `build/`). Whatever the image already had untracked is written
    to the new store's `.git/info/exclude` (anchored, glob-escaped) together
    with the image's own exclude file, so the `git add -A` diff capture never
    sweeps image residue into the patch — requests-863's `build/` made an
    874 KB patch that apply-failed at scoring in 26/32 cells (2026-09-22 to
    2026-10-08). The line reports `excluded=K`; the gate accepts
    `dirty + excluded == dirty_before`. ~1.5 s on django. Release tags, other
    branches and remotes go with the old store, so the ref-strip guarantee is
    preserved (refs=1 tags=0). The new commit's sha is written to
    BASE_REV_FILE: the patch is a diff against it (patch_capture_fn).

    `copy_names` (import names, distribution names) appends the copy mask
    after the re-init; None (mask off) leaves the prelude as it was."""
    strip = (
        "git config --global --add safe.directory /testbed 2>/dev/null || true\n"
        # one status pass: the dirty count AND the untracked baseline (-z, so
        # no porcelain quoting; `?? path` -> `/path` with glob chars escaped)
        "git -C /testbed status --porcelain -z | tr '\\0' '\\n' > /tmp/.status0\n"
        "DIRTY0=$(wc -l < /tmp/.status0)\n"
        "sed -n 's/^?? //p' /tmp/.status0 | sed 's/[][*?\\\\]/\\\\&/g; s/^/\\//' > /tmp/.exclude0\n"
        "cat /testbed/.git/info/exclude > /tmp/.exclude1 2>/dev/null || : > /tmp/.exclude1\n"
        "git -C /testbed ls-files -z > /tmp/.tracked.z && rm -rf /testbed/.git "
        "&& git -C /testbed init -q -b main "
        "&& git -C /testbed add -f --pathspec-from-file=/tmp/.tracked.z --pathspec-file-nul "
        "&& git -C /testbed -c user.name=eval -c user.email=eval@local commit -q -m base "
        "|| { echo 'GIT REINIT FAILED' >&2; exit 97; }\n"
        "mkdir -p /testbed/.git/info && cat /tmp/.exclude1 /tmp/.exclude0 >> /testbed/.git/info/exclude\n"
        "EXCL=$(wc -l < /tmp/.exclude0)\n"
        "rm -f /tmp/.tracked.z /tmp/.status0 /tmp/.exclude0 /tmp/.exclude1\n"
        # the commit every patch capture diffs against (capture_patch), kept
        # outside /testbed so no git command of the session can move it
        f"mkdir -p {os.path.dirname(BASE_REV_FILE)} && git -C /testbed rev-parse HEAD > {BASE_REV_FILE} "
        f"&& chmod 444 {BASE_REV_FILE} || echo 'isolation: base record failed' >&2\n"
        "echo \"isolation: git=reinit commits=$(git -C /testbed rev-list --all | wc -l) "
        "dirty=$(git -C /testbed status --porcelain | wc -l) author=$(git -C /testbed log -1 --format=%ae) "
        "dirty_before=$DIRTY0 excluded=$EXCL\" >&2\n"
        "echo \"isolation: refs=$(git -C /testbed for-each-ref | wc -l) tags=$(git -C /testbed tag | wc -l)\" >&2\n"
    ) + (copy_mask_call(copy_names) if copy_names else "")
    if network_mode == "host":
        return strip
    py = f"$( [ -x {CONTAINER_PY} ] && echo {CONTAINER_PY} || command -v python3 )"
    return (
        f"BRIDGE_PY={py}\n"
        f"\"$BRIDGE_PY\" {BRIDGE_SCRIPT_IN_CONTAINER} &\n"  # no argv: container defaults (port/socket off `ps`)
        f"for i in $(seq 1 50); do \"$BRIDGE_PY\" -c \"import urllib.request,sys; "
        f"urllib.request.urlopen('http://127.0.0.1:{port}/health', timeout=5)\" 2>/dev/null && break; sleep 0.2; done\n"
        f"\"$BRIDGE_PY\" -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{port}/health', timeout=10)\" "
        f"|| {{ echo 'BRIDGE CHECK FAILED: server not reachable through the loopback bridge' >&2; exit 97; }}\n"
        f"echo \"isolation: network=none bridge=127.0.0.1:{port}\" >&2\n"
        # what the sandbox can read about its own mounts: bind-source paths
        # (mountinfo field 4) — audit_leakage.py checks this line for cues
        "echo \"isolation: mounts=$(awk '$5 != \"/\" && $5 !~ /^\\/(proc|sys|dev)/ {print $4}' /proc/self/mountinfo | tr '\\n' ' ')\" >&2\n"
    ) + strip


# Session stores every scaffold keeps under $HOME; copied to the bind-mounted
# /sessions before the diff so audit_leakage.py can read the transcript after
# the container is gone (the per-instance log only carries stdout — full tool
# events for opencode, the final text for the others).
SESSION_SNAPSHOT = (
    # Transcript stores only — opencode's snapshot/ (a git object store of the
    # work tree per session) and bin/ log/ are skipped on purpose.
    "snap() { [ -e \"$HOME/$1\" ] || return 0; mkdir -p \"/sessions/$(dirname \"$1\")\" && cp -a \"$HOME/$1\" \"/sessions/$1\" 2>/dev/null || true; }\n"
    "for f in \"$HOME\"/.local/share/opencode/opencode.db*; do [ -e \"$f\" ] && snap \".local/share/opencode/$(basename \"$f\")\"; done\n"
    "snap .local/share/opencode/storage\n"
    "snap .pi/agent/sessions\n"
    "snap .prime/agent/sessions\n"
    # prime-agent 0.10.0 keeps the Python kernel's stderr per session next to
    # the store (kernel-state.dill in the same dir can be arbitrarily large —
    # only the log is taken)
    "for f in \"$HOME\"/.prime/agent/session-artifacts/*/kernel-stderr.log; do [ -e \"$f\" ] && snap \".prime/agent/session-artifacts/$(basename \"$(dirname \"$f\")\")/kernel-stderr.log\"; done\n"
    "snap .omp/agent/sessions\n"
    "snap .deepagents/.state\n"
    "snap .local/share/rtk/history.db\n"
    "chown -R --reference=/sessions /sessions 2>/dev/null || true\n"   # host uid via the bind mount's owner
)


def scaffold_home(scaffold_envs: list[str]) -> str:
    """The HOME the scaffold actually runs under: the last `--env HOME=…` in
    the scaffold's env list wins (docker takes the last occurrence), else the
    harness default /root. opencode-dcp -> /opt/dcp-home, little-coder-rtk ->
    /opt/rtk-home, everything else /root."""
    home = "/root"
    for i, tok in enumerate(scaffold_envs):
        if tok == "--env" and i + 1 < len(scaffold_envs) and scaffold_envs[i + 1].startswith("HOME="):
            home = scaffold_envs[i + 1][len("HOME="):]
    return home


def snapshot_sessions_live(container_name: str, home: str = "/root", budget_s: int = 90) -> str:
    """Run SESSION_SNAPSHOT inside a still-running container (docker exec).

    The in-script snapshot sits after the scaffold, so a wall-hit (outer
    SIGKILL at --timeout) never reached it: the first 52 qwen38 opencode v3
    instances shipped empty sessions/<iid>/ for exactly the 6 wall hits — the
    sessions the benchmark-recall audit cares most about (R9700 v4: the
    runaway think lives in the walled sessions). Called on TimeoutExpired
    before the kill (then capture_diff_live() reads the work tree the same
    way); the scaffold keeps running while the store is copied. Best effort:
    a hung daemon or a vanished container just means no snapshot.

    `home` must be the scaffold's HOME (scaffold_home()): the first version
    hard-wired HOME=/root, so on the qwen38 opencode-dcp v3 lane (store under
    /opt/dcp-home) the exec found nothing, copied nothing and still reported
    "live" — `snap()` returns 0 on a missing path (django-11019, 2026-09-24).
    The verdict now carries the copied file count so an empty snapshot reads
    as one (`live files=0`).
    """
    try:
        r = subprocess.run(
            ["docker", "exec", "-e", f"HOME={home}", container_name, "bash", "-c",
             SESSION_SNAPSHOT + "find /sessions -type f 2>/dev/null | wc -l\n"],
            capture_output=True, text=True, errors="replace", timeout=budget_s)
        if r.returncode != 0:
            return f"exec rc={r.returncode}: {(r.stderr or '').strip()[-200:]}"
        n = (r.stdout or "").strip().splitlines()[-1:] or ["?"]
        return f"live files={n[0].strip()} home={home}"
    except subprocess.TimeoutExpired:
        return f"exec timed out after {budget_s}s"
    except Exception as e:  # noqa: BLE001 — never let forensics take the lane down
        return f"{type(e).__name__}: {e}"


# Scaffold scratch dirs the in-script capture `rm -rf`s before its `git add
# -A` (the union over scaffolds); the wall-hit capture excludes them by
# pathspec instead, since the scaffold is still running when it reads the tree.
WALL_DIFF_EXCLUDES = (".claw", ".opencode", ".sandbox-tmp", ".sandbox-home", ".cache",
                      ".prime", ".deepagents", ".omp")


# --- patch capture (issue #50) --------------------------------------------------
# ONE shell function, `capture_patch`, is the patch capture of every scaffold's
# in-script tail (diff_capture_tail) and of the capture at the wall
# (capture_diff_live). Two defects of the earlier inline `git add -A` +
# `git diff --cached`, both found by the M4 rig in its own archive (their
# 4b051d0) and present in ours:
#   * the diff was against HEAD, so a session that ran `git commit` moved HEAD
#     and its committed work dropped out of the patch. The diff is now against
#     the commit the prelude made (isolation_prelude), whose sha sits in
#     BASE_REV_FILE: outside /testbed, so no reset / checkout / rebase / gc or
#     re-init of the session touches it. If the record is missing, unreadable
#     or names a commit the store no longer has, the base is HEAD: the old
#     behaviour is the worst case.
#   * a binary file the session generated (sphinx `.doctrees/*.doctree`,
#     `*.pickle`, an sqlite db, a PNG) rode in as a `Binary files /dev/null and
#     b/x differ` stub. The scorer's `git apply` rejects the whole patch on
#     it, the `patch` fallback fails or reverses the source change. Binary
#     paths (`-\t-\tpath` in `--numstat -z --no-renames`: added, modified or
#     deleted) are put back to the base in the index, so the diff holds text
#     changes only, byte for byte as before.
# Text that is not UTF-8 counts as binary (a sphinx objects.inv without a NUL
# byte is "text" to git): a prediction row is JSON, the decode would turn its
# bytes into U+FFFD and the scorer would reject the whole patch.
# The function reports on stderr: one `isolation: patch binary <path>` per
# file left out, then `isolation: patch base=<recorded|head|none>
# head_moved=<0|1> binary_left_out=<n>`; parse_patch_report() puts that on the
# prediction row. Arguments are extra pathspecs (the wall's excludes). With
# GIT_INDEX_FILE set (the wall) the private index is seeded from the base.
# Plain bash + git, no python: it runs in the official eval images.
BASE_REV_FILE = "/usr/local/share/.base-rev"

_PATCH_CAPTURE_FN = r"""capture_patch() {
  local base cur src=recorded moved=0 nbin=0 rec p
  g() { git -C @REPO@ -c safe.directory=@REPO@ "$@"; }
  cur=$(g rev-parse -q --verify 'HEAD^{commit}' 2>/dev/null) || cur=
  base=$(cat @BASE@ 2>/dev/null) || base=
  case "$base" in ''|*[!0-9a-f]*) base= ;; esac
  if [ -z "$base" ] || ! g cat-file -e "$base^{commit}" 2>/dev/null; then base=$cur; src=head; fi
  if [ -z "$base" ]; then echo "isolation: patch base=none head_moved=0 binary_left_out=0" >&2; return 3; fi
  [ "$cur" = "$base" ] || moved=1
  if [ -n "${GIT_INDEX_FILE:-}" ]; then g read-tree "$base" || return 3; fi
  g add -A -- . "$@" || return 4
  drop() {
    if g reset -q "$base" -- ":(top,literal)$1" >/dev/null 2>&1; then
      nbin=$((nbin + 1)); printf 'isolation: patch binary %s\n' "$1" >&2
    else
      printf 'isolation: patch binary-kept %s\n' "$1" >&2
    fi
  }
  d() { g diff --cached --no-renames --no-color --no-ext-diff --no-textconv "$@"; }
  utf8() { iconv -f UTF-8 -t UTF-8 >/dev/null 2>&1; }
  while IFS= read -r -d '' rec; do
    case "$rec" in -$'\t'-$'\t'*) ;; *) continue ;; esac
    p=${rec#*$'\t'}; p=${p#*$'\t'}
    drop "$p"
  done < <(d --numstat -z "$base" -- . "$@")
  if command -v iconv >/dev/null 2>&1 && ! d "$base" -- . "$@" | utf8; then
    while IFS= read -r -d '' p; do
      d "$base" -- ":(top,literal)$p" | utf8 || drop "$p"
    done < <(d --name-only -z "$base" -- . "$@")
  fi
  echo "isolation: patch base=$src head_moved=$moved binary_left_out=$nbin" >&2
  g diff --cached --no-color --no-ext-diff --no-textconv "$base" -- . "$@"
}
"""


def patch_capture_fn(repo: str = "/testbed", base_file: str = BASE_REV_FILE) -> str:
    """The shell definition of `capture_patch` (see the block comment above).
    `repo` / `base_file` are parameters for the offline tests only."""
    import shlex
    return _PATCH_CAPTURE_FN.replace("@REPO@", shlex.quote(repo)).replace("@BASE@", shlex.quote(base_file))


def diff_capture_tail(*extra_scratch: str) -> str:
    """The end of every scaffold's inner script: the stdout marker, the
    scaffold scratch dirs removed from the tree (`extra_scratch` = the
    scaffold's own, ahead of the common ones), then the patch on stdout."""
    scratch = (*extra_scratch, ".claw", ".opencode", ".sandbox-tmp", ".sandbox-home", ".cache")
    return ("echo === DIFF ===\n"
            f"rm -rf {' '.join('/testbed/' + d for d in scratch)}\n"
            + patch_capture_fn()
            + f"if [ -d /sessions ]; then capture_patch > /sessions/{PATCH_FILE}; cat /sessions/{PATCH_FILE}; "
              "else capture_patch; fi\n")


# The patch also leaves the container as a file in the session stage. Docker's
# attached stdout lost whole chunks of patches over ~2 MB (a session that left
# a venv/ or a sphinx build in the tree): 4 rows, `malformed patch` at scoring.
PATCH_FILE = ".patch.diff"


def take_patch_file(stage: Path) -> str | None:
    """Read and remove the patch file, before the stage becomes the audited
    session snapshot. None when there is none (the caller falls back to stdout)."""
    f = stage / "sessions" / PATCH_FILE
    try:
        data = f.read_bytes()
        f.unlink()
    except OSError:
        return None
    return data.decode("utf-8", "replace")


PATCH_REPORT_RE = re.compile(r"^isolation: patch base=(recorded|head|none) head_moved=([01]) binary_left_out=(\d+)\s*$", re.M)
PATCH_BINARY_RE = re.compile(r"^isolation: patch binary (.+)$", re.M)
PATCH_BINARY_LIST_CAP = 50


def parse_patch_report(text: str) -> dict:
    """Row fields from capture_patch's stderr report; {} when it never ran.
    The last summary line wins (a wall capture is appended after the session's
    own output). `patch_base`: recorded = diffed against the prelude's commit,
    head = no usable record (old behaviour), none = no commit at all.
    `head_moved`: the session committed, reset or switched branch.
    `binary_left_out`: the count; `binary_files_dropped` (the M4 rig's field
    name): the paths, at most PATCH_BINARY_LIST_CAP, only when there are any."""
    hits = PATCH_REPORT_RE.findall(text or "")
    if not hits:
        return {}
    src, moved, nbin = hits[-1]
    fields = {"patch_base": src, "head_moved": moved == "1", "binary_left_out": int(nbin)}
    if int(nbin):
        fields["binary_files_dropped"] = list(dict.fromkeys(PATCH_BINARY_RE.findall(text)))[:PATCH_BINARY_LIST_CAP]
    return fields


def capture_diff_live(container_name: str, budget_s: int = 60) -> tuple[str | None, str]:
    """Capture-at-wall: read /testbed's diff from a still-running container.

    Returns (diff, note); diff is None when the capture itself failed (exec
    error / timeout / vanished container), "" when it ran and the tree is
    clean. Until 2026-10-08 a wall hit was an empty patch *by construction*:
    the in-script `=== DIFF ===` + patch capture sits after the scaffold
    (and its 120 s cleanup pass), so the outer SIGKILL at --timeout never
    reached it — complete, model-verified fixes were lost (qwen38 dcp v4
    django-14999 / sympy-17022 finished at T−50…−90 s and died in the cleanup
    pass; rtk v4 requests-863 / xarray-3364 lost their edits behind a stuck
    foreground tool). R9700's sandbox diffs the tree after its in-container
    kill and a third of their walls carry a patch (42/124 opencode v4); the
    user ruled this a harness defect, fixed mid-cycle, so the convention is
    now the same on both rigs: a wall hit is `rc=124` + whatever is on disk,
    tagged `model_timeout: true` in predictions.jsonl so resolved-at-wall
    stays separable.

    Mechanics: a private index (GIT_INDEX_FILE) seeded from the base commit,
    so a `git` the model is running at that instant neither blocks us
    (index.lock) nor sees its index change; then the same `capture_patch` as
    the in-script capture (same base, same binary filter) over the tree minus
    WALL_DIFF_EXCLUDES — the pathspec the in-script capture gets by `rm -rf`.
    Bytes are decoded without newline translation (the stdout path runs
    through a text pipe that folds CRLF). The note carries capture_patch's
    `isolation: patch …` lines on their own lines, for parse_patch_report().
    The scaffold is killed only after this returns, so the wall budget is
    unchanged (+≤60 s of capture, like the session snapshot before it)."""
    ex = " ".join(f"':(exclude){d}'" for d in WALL_DIFF_EXCLUDES)
    script = (
        "export GIT_INDEX_FILE=/tmp/.wall-index; rm -f \"$GIT_INDEX_FILE\"\n"
        + patch_capture_fn()
        + f"capture_patch {ex}\n"
    )
    try:
        r = subprocess.run(["docker", "exec", container_name, "bash", "-c", script],
                           capture_output=True, timeout=budget_s)
    except subprocess.TimeoutExpired:
        return None, f"FAILED exec timed out after {budget_s}s"
    except Exception as e:  # noqa: BLE001 — never let forensics take the lane down
        return None, f"FAILED {type(e).__name__}: {e}"
    err = (r.stderr or b"").decode("utf-8", "replace").strip()
    if r.returncode != 0:
        return None, f"FAILED exec rc={r.returncode}: {err[-200:]}"
    diff = (r.stdout or b"").decode("utf-8", "replace")
    report = "\n".join(ln for ln in err.splitlines() if ln.startswith("isolation: patch "))
    return diff, f"ok bytes={len(diff)}" + (f"\n{report}" if report else "")


def _looks_like_diff(p: str) -> bool:
    """A patch the scorer can read. The stdout extractor's `rfind` lands on a
    `ps`-echoed copy of the marker when the session listed the inner script
    (the marker sits in its `bash -lc` argv) and returns the JSON event tail
    after it — not a diff (qwen38 v4 pytest-8365, sympy-13915, sympy-20212)."""
    return p.lstrip().startswith(("diff ", "--- ", "Index: "))


# The task prompt reaches every scaffold on STDIN from this read-only file,
# never as a positional argument (R9700 relay 2026-09-19, reproduced here the
# same day — see benchmarks/quality/prompt-delivery-audit-2026-09-19.md):
#   (1) argv self-kill: the issue text was on the scaffold's own argv, so an
#       agent running `pkill -f "manage.py runserver"` (a phrase from the
#       issue) SIGTERMed its own scaffold mid-session (django__django-11422);
#   (2) opencode `run` (1.14.25 here, 1.18.25 there) re-quotes a positional
#       message containing spaces — every opencode / opencode-dcp session saw
#       the task wrapped in `"…"` with every inner `"` escaped (176/300 issue
#       texts contain a `"`); a piped message is used verbatim.
# The pi family / prime / dcode read a piped stdin as the message (pi and
# dcode trim whitespace); dcode needs --stdin. The fixed cleanup prompt goes
# through a bash here-string for the same reason. scaffold_request_audit.py
# proves verbatim delivery per scaffold before every cycle.
PROMPT_FILE = "/sandbox/prompt.md"


def build_scaffold_invocation(scaffold: str, model: str, served_name: str,
                              timeout: int = 1800, context_window: int = 0) -> tuple[list[str], str]:
    """Return (docker_run_extra_envs, inner_shell_command) for the given
    scaffold. The inner command runs opencode-equivalent against $PROMPT
    in /testbed and emits `=== DIFF ===\\n<git diff>` to stdout for the
    parent process to extract.

    All scaffolds share the same diff-capture protocol so the parent
    `_extract_diff_from_stdout` works uniformly, and every scaffold is told
    the same `context_window` (the served KV window) through its own config
    surface — opencode.json limit.context, little-coder models file,
    prime models.json contextWindow, dcode --profile-override, omp models.yml
    contextWindow.
    """
    if context_window <= 0:
        raise ValueError("context_window must be the served window (>0); see --context-window")
    if scaffold == "opencode":
        # opencode reads ~/.config/opencode/opencode.json which the Dockerfile
        # provisions. The `sglang/<served-name>` model id wires there.
        envs = ["--env", f"OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX={OUTPUT_BUDGET}",
                "--env", NPM_OFFLINE_ENV]
        inner = (
            f"set -e\n"
            f"git config --global user.email eval@local\n"
            f"git config --global user.name eval\n"
            f"git config --global --add safe.directory /testbed\n"
            + _opencode_budget_snippet(served_name, context_window) +
            f"opencode run --dir /testbed --model {model} "
            f"  --format json --dangerously-skip-permissions < {PROMPT_FILE} || true\n"
            f"rm -rf /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 opencode run --dir /testbed --model {model} "
            f"  --format json --dangerously-skip-permissions <<<\"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail()
        )
        return envs, inner

    if scaffold == "little-coder":
        # little-coder wraps pi-ai, which reads provider baseUrls from a
        # packaged models.json — not from OPENAI_BASE_URL. Dockerfile.rollout
        # repoints the "llamacpp" provider's baseUrl at our SGLang endpoint,
        # so we route through llamacpp/<served-name>. The served id is
        # declared in a per-run models file (LITTLE_CODER_MODELS_FILE) with the
        # served context window: the old "Using custom model id" fallback was
        # NOT benign — pi cloned the first packaged entry and ran every preset
        # at contextWindow 32768 (compaction loops / aborted sessions; see
        # benchmarks/quality/rtk-lane-close-qwen38-2026-09-11.md).
        # Runs the 1.19.0 prefix (/opt/lc-rtk, the rtk lane's install — same
        # @earendil-works pi 0.83 backend, same bg-shell/browser tool roster)
        # WITHOUT the rtk extension and with HOME=/root (no extensions live
        # there; headless pi skips auto-discovery anyway), so rtk itself is
        # the only difference from little-coder-rtk. Until 2026-10-09 the
        # control ran the global 1.1.0 install (@mariozechner pi 0.68.1) —
        # the A/B was a pi-version comparison (R9700 ask 154ef56); those
        # cells are quarantined `-pi068`. The global install stays in the
        # image until the cycle boundary (per-instance images are rebuilt
        # from the Dockerfile as lanes roll — a mid-cycle edit would mix).
        oc_model = f"llamacpp/{served_name}"
        lc = "/opt/lc-rtk/node_modules/.bin/little-coder"
        envs = [
            "--env", f"LLAMACPP_API_KEY={api_key()}",
        ]
        inner = (
            f"set -e\n"
            f"git config --global user.email eval@local\n"
            f"git config --global user.name eval\n"
            f"git config --global --add safe.directory /testbed\n"
            + _little_coder_budget_snippet("/opt/lc-rtk/node_modules/little-coder", served_name, context_window) +
            f"cd /testbed\n"
            f"{lc} --model {oc_model} < {PROMPT_FILE} || true\n"
            f"rm -rf /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 {lc} --model {oc_model} <<<\"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail()
        )
        return envs, inner

    if scaffold == "little-coder-rtk":
        # little-coder with the RTK bash-output compressor loaded EXPLICITLY
        # via pi's -e flag: headless little-coder runs skip pi's extension
        # auto-discovery (proven with a marker extension), and the session
        # jsonl records the PRE-mutation command — engagement was verified
        # with an rtk-shim log showing `rtk rewrite git status` -> executed
        # `rtk git status` (2026-08-31).
        # Uses the little-coder 1.19.0 prefix (/opt/lc-rtk): rtk's extension
        # needs the current @earendil-works pi; the old 1.1.0 control bundle
        # (@mariozechner pi) ignored it — verified, commands stayed
        # unrewritten. Since 2026-10-09 the control lane runs the SAME prefix
        # without -e. HOME override wins (scaffold envs append after
        # --env HOME=/root; docker takes the last occurrence).
        oc_model = f"llamacpp/{served_name}"
        envs = [
            "--env", "HOME=/opt/rtk-home",
            "--env", f"LLAMACPP_API_KEY={api_key()}",
            "--env", "RTK_TELEMETRY_DISABLED=1",
        ]
        inner = (
            f"set -e\n"
            f"git config --global user.email eval@local\n"
            f"git config --global user.name eval\n"
            f"git config --global --add safe.directory /testbed\n"
            + _little_coder_budget_snippet("/opt/lc-rtk/node_modules/little-coder", served_name, context_window) +
            f"cd /testbed\n"
            f"/opt/lc-rtk/node_modules/.bin/little-coder -e /opt/rtk-home/.pi/agent/extensions/rtk.ts --model {oc_model} < {PROMPT_FILE} || true\n"
            f"rm -rf /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 /opt/lc-rtk/node_modules/.bin/little-coder -e /opt/rtk-home/.pi/agent/extensions/rtk.ts --model {oc_model} <<<\"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail()
        )
        return envs, inner

    if scaffold == "claw-code":
        # claw natively supports OpenAI-compat: OPENAI_BASE_URL +
        # OPENAI_API_KEY, model id "openai/<served>". The openai/ prefix
        # wins over the ambient credential sniffer, so DashScope's
        # qwen-/qwen prefix routing won't intercept (claw USAGE.md
        # "Provider matrix" + PR 3001 reasoning_content support). The
        # rollout image must include the pre-built claw binary at
        # /usr/local/bin/claw — Dockerfile.rollout COPYs it.
        oc_model = f"openai/{served_name}"
        envs = [
            "--env", "OPENAI_BASE_URL=http://127.0.0.1:23334/v1",
            "--env", f"OPENAI_API_KEY={api_key()}",
        ]
        inner = (
            f"set -e\n"
            f"git config --global user.email eval@local\n"
            f"git config --global user.name eval\n"
            f"git config --global --add safe.directory /testbed\n"
            f"cd /testbed\n"
            f"/usr/local/bin/claw --model {oc_model} prompt \"$(cat {PROMPT_FILE})\" || true\n"  # retired lane: claw takes a positional only (argv-exposed; historical cells)

            f"rm -rf /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 /usr/local/bin/claw --model {oc_model} prompt \"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail()
        )
        return envs, inner

    if scaffold == "opencode-dcp":
        # Same invocation as opencode, but HOME points at the DCP-enabled
        # config home baked by Dockerfile.rollout (plugin + dcp.jsonc). The
        # scaffold envs are appended AFTER --env HOME=/root in the docker cmd,
        # and docker takes the last occurrence, so this override wins.
        envs = ["--env", "HOME=/opt/dcp-home",
                "--env", f"OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX={OUTPUT_BUDGET}",
                "--env", NPM_OFFLINE_ENV]
        inner = (
            f"set -e\n"
            f"git config --global user.email eval@local\n"
            f"git config --global user.name eval\n"
            f"git config --global --add safe.directory /testbed\n"
            + _opencode_budget_snippet(served_name, context_window) +
            f"opencode run --dir /testbed --model {model} "
            f"  --format json --dangerously-skip-permissions < {PROMPT_FILE} || true\n"
            f"rm -rf /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 opencode run --dir /testbed --model {model} "
            f"  --format json --dangerously-skip-permissions <<<\"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail()
        )
        return envs, inner

    if scaffold == "prime":
        # prime-agent 0.10.1 (Rust rewrite, `stable` channel; 0.10.0 from the
        # 2026-10-19 boundary, 0.10.1 from the flint boundary — 128 upstream
        # commits, provider wire shape unchanged per the Phase-0 audit; the
        # 0.8.1 cell ran the TypeScript program). Vendored footprint, see
        # Dockerfile.rollout / vendor_prime_agent.sh. Custom providers still
        # come from ~/.prime/agent/models.json in the 0.8.1 shape
        # (pa-core/src/models/custom.rs ProviderConfig/ModelDefinition) —
        # written HERE with the actual served name so new presets need no
        # static enumeration. Facts verified against the capture server
        # (host-side dry run, 2026-10-19): literal bearer (apiKey = env-var
        # NAME when such a var is set, else the literal — resolve_config_value;
        # the minted key is never an env name); `max_completion_tokens` =
        # maxTokens unclamped (an explicit models.json maxTokens bypasses the
        # 32000 catalog cap, so OUTPUT_BUDGET reaches the server); `reasoning:
        # false` + supportsReasoningEffort false skips every reasoning field
        # (params.rs `supports_thinking` gate) — thinking stays at the chat
        # template's default; system role stays `system` (developer needs
        # reasoning AND supportsDeveloperRole); no temperature ever (agent loop
        # pins None); `stream: true` + stream_options.include_usage + `store:
        # false` (SGLang ignores unknown fields). Model-level compat is parsed
        # and DROPPED for custom models — the block must sit at provider
        # level. One tool on the wire: `python_repl` (code; named `ipython`
        # through 0.10.0 — audit_leakage.PY_CODE_TOOLS carries both) —
        # bash/edit are functions inside that REPL. Every request opens with prime's own
        # `[harness-digest]` user turn; the task is the SECOND user message,
        # verbatim (scaffold_request_audit labels it verbatim@u2). Headless
        # `-p` is fully in-process (no daemon, no socket; print_runtime.rs);
        # `--offline` = PI_OFFLINE=1: no catalog refresh / update check /
        # package network at startup — the container has none. Compaction:
        # threshold = min(0.95*window, window - maxTokens - max(reserve,
        # 4096)) (compaction.rs) — 0.10.0 reserves the output budget ITSELF,
        # so the pi-family reserveTokens = OUTPUT_BUDGET would double-reserve
        # and fire at 196,608 of 262,144, 32K earlier than every other lane
        # (the 2026-09-11 class: a per-scaffold context budget that is not
        # the harness's). The lane passes the 4096 floor instead -> 225,280,
        # the nearest the formula gets to the 229,376 the pi lanes and the
        # 0.8.1 cell compact at.
        # DO_NOT_TRACK=1 is the top-precedence telemetry off switch; the
        # settings keys below also keep the first-run notice and the local
        # telemetry.jsonl mirror out of the run. The kernel venv ships warm
        # in the image (zero uv invocations at session start); a `-p` turn
        # that ends on finish_reason=length is NOT retried (agent_loop/run.rs:
        # only Error/Aborted short-circuit; auto_retry.rs treats Length as
        # success) — same as 0.8.1.
        provider_json = json.dumps({
            "providers": {"sglang": {
                "name": "SGLang local",
                "baseUrl": "http://127.0.0.1:23334/v1",
                "api": "openai-completions",
                "apiKey": api_key(),
                "compat": {"supportsDeveloperRole": False,
                           "supportsReasoningEffort": False},
                # explicit budget: prime-agent's custom-provider default is
                # contextWindow 128000 / maxTokens 16384 (custom.rs)
                "models": [{"id": served_name,
                            "reasoning": False,
                            "contextWindow": int(context_window),
                            "maxTokens": OUTPUT_BUDGET}],
            }}}, indent=2)
        prime_cmd = f"prime-agent --offline --model sglang/{served_name} -p"
        envs = ["--env", "DO_NOT_TRACK=1"]
        inner = (
            "set -e\n"
            "git config --global user.email eval@local\n"
            "git config --global user.name eval\n"
            "git config --global --add safe.directory /testbed\n"
            "mkdir -p /root/.prime/agent\n"
            "cat > /root/.prime/agent/models.json <<'PRIMEJSON'\n"
            f"{provider_json}\n"
            "PRIMEJSON\n"
            + _pi_settings_snippet("/root/.prime/agent",
                                   {"telemetry": {"enabled": False, "noticeShown": True, "localMirror": False}},
                                   reserve=4096) +
            f"echo 'context budget: /root/.prime/agent/models.json contextWindow={int(context_window)} maxTokens={OUTPUT_BUDGET}' >&2\n"
            "cd /testbed\n"
            f"{prime_cmd} < {PROMPT_FILE} || true\n"
            "rm -rf /testbed/.prime /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 {prime_cmd} <<<\"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail(".prime")
        )
        return envs, inner

    if scaffold == "dcode":
        # deepagents-code headless: -n runs one task and exits (-q clean
        # output); tools auto-run headless. Model routing is plain openai-SDK
        # env (OPENAI_BASE_URL + `openai:<served>`; SGLang ignores the id).
        # The inner --timeout is derived from the outer per-instance timeout
        # (outer minus 100 s) so dcode always exits on its own before the
        # outer SIGKILL — a fixed inner value bit the 900 s smoke runs
        # (rc=124 mid-session -> empty diff). Ported from R9700, 0.1.65.
        envs = [
            "--env", "OPENAI_BASE_URL=http://127.0.0.1:23334/v1",
            "--env", f"OPENAI_API_KEY={api_key()}",
        ]
        inner = (
            "set -e\n"
            "git config --global user.email eval@local\n"
            "git config --global user.name eval\n"
            "git config --global --add safe.directory /testbed\n"
            "cd /testbed\n"
            # --profile-override: langchain has no profile for a custom
            # openai:<id>, so deepagents falls back to a fixed 170K-token
            # summarization trigger; with max_input_tokens set it uses
            # fraction 0.85 of the served window.
            # --model-params max_tokens: langchain-openai renames it to
            # max_output_tokens on the Responses path, so every dcode turn
            # carries OUTPUT_BUDGET like the chat-completions scaffolds.
            # Without it deepagents sends no cap at all and SGLang budgets
            # each turn to the remaining context (~230K): R9700's qwen38 v5
            # dcode cell walled 34/68 on single 36-87K-token thinks (their
            # b79a392, 2026-10-26); our qwen38 dcode v4 cell ran the same way
            # (quarantined already for patch 066). The Phase-0 audit fails
            # any scaffold whose requests carry no cap.
            f"dcode -M openai:{served_name} --profile-override '{{\"max_input_tokens\": {int(context_window)}}}' --model-params '{{\"max_tokens\": {OUTPUT_BUDGET}}}' --stdin -q --max-turns 60 -S all --allow-fs-tools all --timeout {max(60, timeout - 100)} < {PROMPT_FILE} || true\n"
            "rm -rf /testbed/.deepagents /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 dcode -M openai:{served_name} --profile-override '{{\"max_input_tokens\": {int(context_window)}}}' --model-params '{{\"max_tokens\": {OUTPUT_BUDGET}}}' --stdin -q --max-turns 8 -S all --allow-fs-tools all --timeout 100 <<<\"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail(".deepagents")
        )
        return envs, inner

    if scaffold == "omp":
        # oh-my-pi: pi-family agent shipped as one bun-compiled binary (see
        # Dockerfile.rollout / vendor_omp.sh). Providers come from
        # ~/.omp/agent/models.yml and settings from ~/.omp/agent/config.yml
        # (YAML; a settings.json is only migrated when no yml exists) — both
        # written HERE with the served name + window, so new presets need no
        # static enumeration. Verified on 18.12.2 against the capture server:
        # literal bearer, max_completion_tokens = maxTokens, no
        # reasoning_effort / temperature, system role (not developer), prompt
        # on stdin verbatim behind omp's own date/cwd <system-reminder> block
        # (scaffold_request_audit strips it). Compaction reserve: omp uses
        # max(15 % of the window, reserveTokens), so at 262144 the 39321 floor
        # already covers OUTPUT_BUDGET; the explicit value keeps smaller
        # windows on the same rule as the pi lanes. --no-title is
        # load-bearing: title.generator defaults to `fork`, which replays the
        # whole prefix as a side turn on the session model whenever the todo
        # tool initialises a plan, headless too (#scheduleReplanTitleRefresh;
        # only the initial autoTitle is interactive-only) — a second
        # full-prefill request per plan under --max-running 1. startup
        # update check is interactive-only; pinned off anyway.
        models_yml = (
            "providers:\n"
            "  sglang:\n"
            "    name: SGLang local\n"
            "    api: openai-completions\n"
            "    baseUrl: http://127.0.0.1:23334/v1\n"
            f"    apiKey: {json.dumps(api_key())}\n"
            "    models:\n"
            f"      - id: {json.dumps(served_name)}\n"
            f"        name: {json.dumps(served_name + ' (SGLang local)')}\n"
            "        api: openai-completions\n"
            # reasoning: true keeps omp's reasoning-model handling (reasoning_content
            # parsing, thinking-aware turn shaping); compat.supportsReasoningEffort:
            # false stops it putting its default thinking level on the wire as
            # `reasoning_effort: "high"` (flint cycle Phase-0 audit FAIL, 2026-10-24;
            # harness policy = NO reasoning_effort, the template default thinks at max
            # — Flint's template has no effort knob and SGLang only honours
            # reasoning_effort for Harmony / DeepSeek-V4.1 encodings anyway).
            "        reasoning: true\n"
            "        compat:\n"
            "          supportsReasoningEffort: false\n"
            "        input: [text]\n"
            "        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}\n"
            f"        contextWindow: {int(context_window)}\n"
            f"        maxTokens: {OUTPUT_BUDGET}\n"
        )
        config_yml = (
            "compaction:\n"
            f"  reserveTokens: {OUTPUT_BUDGET}\n"
            "startup:\n"
            "  checkUpdate: false\n"
            "title:\n"
            "  refreshOnReplan: false\n"
        )
        omp_cmd = f"omp --model sglang/{served_name} --yolo --no-title -p"
        envs = ["--env", "DO_NOT_TRACK=1", "--env", "OTEL_SDK_DISABLED=true"]
        inner = (
            "set -e\n"
            "git config --global user.email eval@local\n"
            "git config --global user.name eval\n"
            "git config --global --add safe.directory /testbed\n"
            "mkdir -p /root/.omp/agent\n"
            "cat > /root/.omp/agent/models.yml <<'OMPMODELS'\n"
            f"{models_yml}"
            "OMPMODELS\n"
            "cat > /root/.omp/agent/config.yml <<'OMPCONFIG'\n"
            f"{config_yml}"
            "OMPCONFIG\n"
            f"echo 'context budget: /root/.omp/agent/models.yml contextWindow={int(context_window)} maxTokens={OUTPUT_BUDGET} compaction.reserveTokens={OUTPUT_BUDGET}' >&2\n"
            "cd /testbed\n"
            f"{omp_cmd} < {PROMPT_FILE} || true\n"
            "rm -rf /testbed/.omp /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache\n"
            f"timeout 120 {omp_cmd} <<<\"$CLEANUP_PROMPT\" || true\n"
            + diff_capture_tail(".omp")
        )
        return envs, inner

    raise ValueError(f"unknown scaffold: {scaffold}")


# --- helpers ---------------------------------------------------------------

def sh(*args, check=True, capture=False, cwd=None, env=None, timeout=None):
    """subprocess.run wrapper. capture=True returns (rc, stdout, stderr)."""
    kwargs = {
        "cwd": cwd,
        "env": env,
        "timeout": timeout,
    }
    if capture:
        kwargs["capture_output"] = True
        kwargs["text"] = True
    proc = subprocess.run(list(args), check=False, **kwargs)
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, args,
                                            output=proc.stdout if capture else None,
                                            stderr=proc.stderr if capture else None)
    if capture:
        return proc.returncode, proc.stdout, proc.stderr
    return proc.returncode


def _swebench_image_tag(instance_id: str) -> str:
    """Upstream eval image tag for a SWE-bench instance.

    SWE-bench normalizes `<org>__<repo>-<n>` to `<org>_1776_<repo>-<n>` for
    Docker tag compatibility (image tags can't contain `__` consistently).
    """
    normalized = instance_id.replace("__", "_1776_")
    return f"swebench/sweb.eval.x86_64.{normalized}:latest"


def rollout_image_tag(instance_id: str) -> str:
    """Local rollout image tag (eval image + Node + opencode + ripgrep)."""
    return f"swebench-rollout/{instance_id}:latest"


# --- stack mode (issue #17) ---------------------------------------------------
# How the scaffold gets into the container.
#
# `image` (the only mode until 2026-12): build swebench-rollout/<iid> = the
# official eval image + Node + the WHOLE scaffold roster, once per instance.
# No layer is shared across instances, so every instance pays the full build:
# measured 2026-12-10 from session timestamps, wall minus the agent's own
# session is 323 s median on the qwen38 omp v6 lane (30.4 h of its 78.0 h) and
# 318 s on qwen36-ream omp v6, where the agent itself needs 66 s — 82 % of
# that lane's wall clock. Each build also leaves ~8 GB of unshared layers for
# the janitor and a live dependency on npm / PyPI / apt (85 crash rows lost to
# registry outages, see BUILD_RETRY_DELAYS below).
#
# `bind`: run the official swebench/sweb.eval.x86_64.<iid> image AS PULLED and
# bind-mount, read-only, the files the lane's scaffold needs from a
# host-staged stack directory. Only omp — the default lane — has a bind stack:
# it is one static binary plus ripgrep, which is everything Dockerfile.rollout
# adds that the omp lane can reach (ripgrep is the one NEW apt package of that
# build; curl / xz-utils / ca-certificates are already in the eval image).
# The node-based legacy scaffolds keep the per-instance image so their
# historical cells still reproduce.
#
# What the agent can tell apart between the modes: `bind` has no /opt/node,
# no other scaffolds' binaries or config homes, no `dcode` conda env, and the
# two tool paths are bind mounts (their sources sit under a neutral,
# content-addressed /var/tmp/rk-<hash>/t<i> — nothing in mountinfo names the
# benchmark, the instance, the model or the scaffold). PATH is the eval
# image's own (the image mode only prepended /opt/node/bin).
#
# The mode is part of the cell's identity: rows and meta.json carry
# `stack_mode`, and check_cell_pin refuses a resume that would mix modes.
STACK_MODES = ("image", "bind")
STACK_MODE_ENV = "SWEBENCH_STACK_MODE"
BIND_SCAFFOLDS = ("omp",)
RG_VERSION = "13.0.0-2ubuntu0.1"   # jammy's ripgrep: the build Dockerfile.rollout's apt-get installs (vendor_rg.sh)


def default_stack_mode() -> str:
    """$SWEBENCH_STACK_MODE if set (run_model_cycle.sh / the smoke script pass
    the environment through), else `image`. An unknown value is an error, not a
    silent fallback: a typo must not roll a three-day cell in the other mode."""
    mode = os.environ.get(STACK_MODE_ENV, "").strip() or "image"
    if mode not in STACK_MODES:
        raise SystemExit(f"{STACK_MODE_ENV}={mode!r}: expected one of {', '.join(STACK_MODES)}")
    return mode


def _vendor_pin(script: str, version: str) -> str | None:
    """The sha256 pinned for `version` in a vendor_*.sh `declare -A SHA=( [ver]=sha )` table."""
    txt = (THIS_DIR / script).read_text()
    m = re.search(r"^declare -A SHA=\(\n((?:.*\n)*?)\)", txt, re.M)
    if not m:
        return None
    row = re.search(r"^\s*\[" + re.escape(version) + r"\]=([0-9a-f]{64})\s*$", m.group(1), re.M)
    return row.group(1) if row else None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bind_stack_spec(scaffold: str) -> list[dict]:
    """The files the bind stack mounts for `scaffold`: where the vendored copy
    lives in the repo, the path it is mounted at, and its pinned sha256."""
    if scaffold not in BIND_SCAFFOLDS:
        raise ValueError(f"no bind stack for scaffold {scaffold!r} (bind stacks exist for: {', '.join(BIND_SCAFFOLDS)}); "
                         f"use --stack-mode image")
    a = dockerfile_args()
    return [
        {"dst": "/usr/local/bin/omp", "src": DOCKER_CTX / f"omp-{a['OMP_VERSION']}-linux-x64",
         "version": a["OMP_VERSION"], "vendor": "vendor_omp.sh",
         "sha256": _vendor_pin("vendor_omp.sh", a["OMP_VERSION"])},
        {"dst": "/usr/bin/rg", "src": DOCKER_CTX / f"rg-{RG_VERSION}-linux-x64",
         "version": RG_VERSION, "vendor": "vendor_rg.sh",
         "sha256": _vendor_pin("vendor_rg.sh", RG_VERSION)},
    ]


def ensure_bind_stack(scaffold: str, root: Path | None = None) -> tuple[Path, dict]:
    """Stage the bind stack and return (dir, manifest).

    Every vendored file is checked against its pinned sha256, then copied to
    root/rk-<hash>/t<i> (mode 0555), where <hash> covers the mount paths and
    the file hashes — so a re-pinned tool gets a new directory instead of
    changing files under a container that has them mounted. An existing
    directory is reused only if its files still hash to the pins (a mismatch
    is replaced, never trusted). The names are neutral on purpose: bind-source
    paths are readable inside the sandbox through /proc/self/mountinfo."""
    root = root or STAGE_ROOT
    spec = bind_stack_spec(scaffold)
    for f in spec:
        if not f["sha256"]:
            raise RuntimeError(f"bind stack: no sha256 pinned for {f['src'].name} in evals/swebench/{f['vendor']}")
        if not f["src"].is_file():
            raise RuntimeError(f"bind stack: {f['src']} is missing — run evals/swebench/{f['vendor']}")
        got = _sha256_file(f["src"])
        if got != f["sha256"]:
            raise RuntimeError(f"bind stack: {f['src']} sha256 {got} != pinned {f['sha256']} — "
                               f"re-run evals/swebench/{f['vendor']}")
    key = hashlib.sha256("\n".join(f"{f['dst']}={f['sha256']}" for f in spec).encode()).hexdigest()[:12]
    stack = root / f"rk-{key}"
    names = [f"t{i}" for i in range(len(spec))]

    def _intact() -> bool:
        return stack.is_dir() and all(
            (stack / n).is_file() and os.access(stack / n, os.X_OK) and _sha256_file(stack / n) == f["sha256"]
            for n, f in zip(names, spec))

    reused = _intact()
    if not reused:
        tmp = Path(tempfile.mkdtemp(prefix="rk-tmp-", dir=root))
        for n, f in zip(names, spec):
            shutil.copyfile(f["src"], tmp / n)
            os.chmod(tmp / n, 0o555)
        os.chmod(tmp, 0o755)
        if stack.exists():
            # A stale copy: move it aside before the swap (a container that has
            # its files mounted keeps the inodes; nothing is modified in place).
            os.replace(stack, root / f"rk-stale-{key}-{os.getpid()}")
        os.replace(tmp, stack)
        if not _intact():
            raise RuntimeError(f"bind stack: staging {stack} failed verification")
    manifest = {
        "scaffold": scaffold,
        "dir": str(stack),
        "reused": reused,
        "files": [{"mount": f["dst"], "source": f"{stack.name}/{n}", "vendored": f["src"].name,
                   "version": f["version"], "sha256": f["sha256"]} for n, f in zip(names, spec)],
    }
    return stack, manifest


def bind_stack_mount_args(stack: Path, scaffold: str) -> list[str]:
    """docker-run arguments that mount the staged stack read-only."""
    return [tok for i, f in enumerate(bind_stack_spec(scaffold))
            for tok in ("--mount", f"type=bind,src={stack / f't{i}'},dst={f['dst']},readonly")]


# `docker run` pulls a missing image on its own. In image mode that cannot
# succeed (swebench-rollout/* exists only locally: rc=125, an infra row). In
# bind mode it WOULD succeed — inside the timed run, and with docker's
# "Unable to find image ... locally" on stderr, which audit_predictions.py
# reads as an infra failure: an instance whose eval image vanished between
# ensure_base_image() and the run (the janitor reclaiming disk) and whose
# model then returned no patch would be re-rolled, a free second attempt.
# `--pull never` makes the vanished image what it is in image mode: rc=125,
# no scaffold ran, re-rolled through ensure_base_image().
BIND_RUN_ARGS = ["--pull", "never"]


# Every per-instance build re-runs the Dockerfile from its own base image
# (no layer is shared across instances), so each one fetches the npm / PyPI
# payloads live. A registry blip therefore lands as a crash-row STREAK, not
# one failure: prime-agent 0.8.1 pruned (29 rows, 2026-10-09), npm ETARGET
# (20 rows, 2026-10-12), npm 404 on an @aws-sdk tarball (7 rows, 2026-10-21).
# Bounded retry: three attempts, 60 s then 240 s apart — covers the 5-min
# blips, costs a deterministic build failure 5 extra minutes per instance.
BUILD_RETRY_DELAYS = (60, 240)
BUILD_RETRIES: dict[str, int] = {}   # instance_id -> retries it took (0 = none)


def ensure_rollout_image(instance_id: str, *, no_pull: bool = False,
                         rebuild: bool = False) -> str:
    """Build the per-instance rollout image if not already present.

    Idempotent: docker build is a no-op when the tag exists with all layers
    cached, so re-runs after the first instance build are fast. With
    rebuild=True, forces a fresh build even if the tag already resolves —
    use after Dockerfile.rollout changes (e.g. adding a new scaffold).
    """
    rollout_tag = rollout_image_tag(instance_id)
    base_tag = _swebench_image_tag(instance_id)

    if not rebuild:
        rc, out, _ = sh("docker", "image", "inspect", rollout_tag,
                        check=False, capture=True)
        if rc == 0:
            return rollout_tag

    def _pull_and_build():
        if not no_pull:
            rc_pull = sh("docker", "pull", base_tag, check=False)
            if rc_pull != 0:
                raise RuntimeError(f"docker pull {base_tag} failed (rc={rc_pull})")
        sh("docker", "build",
           "-t", rollout_tag,
           "--build-arg", f"BASE={base_tag}",
           "-f", str(DOCKERFILE),
           str(DOCKER_CTX),
           check=True)

    attempts = len(BUILD_RETRY_DELAYS) + 1
    for attempt in range(1, attempts + 1):
        try:
            _pull_and_build()
            BUILD_RETRIES[instance_id] = attempt - 1
            return rollout_tag
        except (subprocess.CalledProcessError, RuntimeError) as e:
            if attempt == attempts:
                raise
            delay = BUILD_RETRY_DELAYS[attempt - 1]
            print(f"  rollout image build failed (attempt {attempt}/{attempts}: {type(e).__name__}) "
                  f"— retrying in {delay}s", flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def ensure_base_image(instance_id: str, *, no_pull: bool = False) -> str:
    """`--stack-mode bind`: the official eval image for the instance, pulled if
    it is not present. Nothing is built. The pull gets the same bounded retry
    as the image-mode build (a registry blip otherwise lands as a streak of
    crash rows); retries are recorded on the row as `image_build_retries`."""
    base_tag = _swebench_image_tag(instance_id)
    rc, _, _ = sh("docker", "image", "inspect", base_tag, check=False, capture=True)
    if rc == 0:
        return base_tag
    if no_pull:
        raise RuntimeError(f"{base_tag} is not present locally and --no-pull was given")
    attempts = len(BUILD_RETRY_DELAYS) + 1
    for attempt in range(1, attempts + 1):
        rc_pull = sh("docker", "pull", base_tag, check=False)
        if rc_pull == 0:
            BUILD_RETRIES[instance_id] = attempt - 1
            return base_tag
        if attempt == attempts:
            raise RuntimeError(f"docker pull {base_tag} failed (rc={rc_pull}) after {attempts} attempts")
        delay = BUILD_RETRY_DELAYS[attempt - 1]
        print(f"  eval image pull failed (attempt {attempt}/{attempts}, rc={rc_pull}) "
              f"— retrying in {delay}s", flush=True)
        time.sleep(delay)
    raise AssertionError("unreachable")


def image_id(image_tag: str) -> str:
    """The local image id for a tag ('' if it cannot be read) — provenance for the per-instance log."""
    rc, out, _ = sh("docker", "image", "inspect", "-f", "{{.Id}}", image_tag, check=False, capture=True)
    return (out or "").strip() if rc == 0 else ""


def build_run_cmd(*, container_name: str, image_tag: str, inner: str, network_mode: str,
                  bridge_sock: Path | None, stage: Path, scaffold_envs: list[str],
                  stack_args: list[str] | None = None, keep_containers: bool = False,
                  copy_mask: bool = False) -> list[str]:
    """The `docker run` command for one instance. `stack_args` are the bind
    stack's read-only mounts (`--stack-mode bind`); empty in image mode, where
    the scaffold is already in the image. `copy_mask` mounts the staged mask
    script (stage_instance_mounts(copy_mask=True))."""
    return [
        "docker", "run",
        *([] if keep_containers else ["--rm"]),
        "--name", container_name,
        *network_docker_args(network_mode, bridge_sock, stage),
        "-v", f"{stage / 'prompt.md'}:{PROMPT_FILE}:ro",
        *(copy_mask_mount_args(stage) if copy_mask else []),
        *(stack_args or []),
        "--env", f"CLEANUP_PROMPT={CLEANUP_PROMPT}",
        "--env", "HOME=/root",
        *scaffold_envs,
        "--workdir", "/testbed",
        image_tag,
        "bash", "-lc", inner,
    ]


PROMPT_TEMPLATE = """\
You are working on a GitHub issue in this repository.

The repo is already installed in editable mode in the active conda environment
on your PATH (testbed). You can run `pytest` and `python -c "..."` to verify
imports, exercise edge cases, and re-run tests after each edit. Use this:
write a fix, run the relevant tests, observe failures, refine until green.

Read the problem carefully, locate the relevant code, and write the minimal
patch that fixes the bug. Do not modify tests. Do not add new files unless
strictly required. When you're confident the fix is correct AND the tests
exercise it correctly, stop — your final state will be captured as a `git diff`.

# Problem

{problem_statement}

# Hints (optional, may be empty)

{hints}
"""


# Self-clean pass: invoked AFTER the original prompt finishes. Same scaffold,
# same model, fresh session. The model inspects git state and rm's its own
# reproducer/debug helpers so they don't make it into the captured diff. Why
# this matters: SWE-bench's grader marks an instance "error" (not unresolved)
# when pytest collects a model-written helper at /testbed root that errors
# at import time, because then the harness can't find FAIL_TO_PASS test
# results in the malformed log. See evals/swebench/filter_predictions.py
# for the score-time regex fallback that catches what self-clean misses.
CLEANUP_PROMPT = """\
Cleanup step. You just finished fixing a bug in this Python repository. The original task said "Do not add new files unless strictly required" — but during exploration you may have created reproducer / debug / analysis scripts. Clean those up now so only your real fix remains.

Steps:
1. Run `git status` to see what changed.
2. For each NEW file at the repository root (or other non-standard location) that looks like a model-generated helper — names matching reproduce_*, debug_*, analyze_*, test_fix*, simple_test_*, comprehensive_*, check_*, *_bug.py, etc. — delete it with `rm`.
3. Do NOT touch modifications to pre-existing tracked files: those are your real fix.
4. Do NOT delete files inside the official test directory (tests/, test_*/, *_test/).

After cleanup, stop. Don't run pytest, don't edit any code.
"""


def run_in_container(image_tag: str, instance_id: str, prompt: str, model: str,  # unused since the scaffold table; kept for ad-hoc probes — NO isolation
                     timeout: int, log_path: Path, *, keep: bool = False) -> tuple[int, str, str]:
    """Run opencode inside the rollout container; return (rc, stdout, stderr).

    The container runs in a fresh process group so we can SIGKILL the whole
    docker subtree on timeout. Default removes the container after exit;
    --keep-containers preserves them for debugging.
    """
    container_name = f"swebench-rollout-{instance_id}-{int(time.time())}"
    rm_flag = [] if keep else ["--rm"]

    # `git config --global` ensures the diff-on-exit path doesn't trip on
    # missing user.email/name inside the container.
    inner = f"""set -e
git config --global user.email eval@local
git config --global user.name eval
git config --global --add safe.directory /testbed
opencode run --dir /testbed --model {model} --format json --dangerously-skip-permissions "$PROMPT"
"""

    cmd = [
        "docker", "run",
        *rm_flag,
        "--name", container_name,
        "--network=host",
        "--env", f"PROMPT={prompt}",
        "--env", "HOME=/root",
        "--workdir", "/testbed",
        image_tag,
        "bash", "-lc", ACTIVATE_TESTBED + inner,
    ]

    t0 = time.time()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        rc = proc.returncode
        elapsed = time.time() - t0
        log_path.write_text(
            f"# command (PROMPT in env)\n{' '.join(cmd[:-3])} bash -lc <inner>\n"
            f"# elapsed {elapsed:.1f}s\n# returncode {rc}\n"
            f"# stdout\n{stdout}\n# stderr\n{stderr}\n"
        )
        return rc, stdout, stderr
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        # Belt-and-suspenders: ask docker to kill the container too. The
        # docker CLI process getting SIGKILLed doesn't necessarily reap the
        # daemon-managed container.
        sh("docker", "kill", container_name, check=False, capture=True)
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        log_path.write_text(
            f"# TIMEOUT after {timeout}s (process group + docker kill)\n"
            f"# stdout\n{stdout}\n# stderr\n{stderr}\n"
        )
        return 124, stdout or "", stderr or ""


def capture_diff(image_tag: str, instance_id: str) -> str:
    """Run a fresh container against the same image to capture a `git diff` is
    not viable — the rollout container is gone (--rm) and held the worktree.
    Instead we capture inside the same `inner` shell script in run_in_container
    by appending the shared patch capture (diff_capture_tail). This function exists only
    to keep the v1 schema symmetry; the actual diff capture happens in
    run_in_container's stdout (parsed below)."""
    raise NotImplementedError("diff capture is inlined into run_in_container; see _extract_diff_from_stdout")


def _extract_diff_from_stdout(stdout: str) -> str:
    """The inner shell appends `=== DIFF ===` then the patch (diff_capture_tail).
    Strip everything before that marker."""
    marker = "=== DIFF ==="
    idx = stdout.rfind(marker)
    if idx == -1:
        return ""
    return stdout[idx + len(marker):].lstrip("\n")


# --- preflight + dataset ---------------------------------------------------

# Lane exit code when the server process is gone (port refused): the cycle
# wrapper relaunches the server and reruns the lane with --skip-existing. The
# instance that was about to roll gets no row, so the resume draws it. R9700
# port (their 9a97ced): a dead server used to cost 30 bridge-check rows per
# lane (image build + 10 s each) before the empty-streak abort.
EX_SERVER_DEAD = 77


def server_alive(server_url: str, dead_after_refused: int = 6, poll: int = 10) -> bool:
    """True once /health answers (any HTTP status — a busy server that times out
    or 5xxs is alive; the bridge check per instance handles the rest). False
    after `dead_after_refused` consecutive refused connections: nothing listens
    on the port, the process is gone, waiting longer never brings it back."""
    refused = 0
    while True:
        try:
            urllib.request.urlopen(f"{server_url}/health", timeout=5)
            return True
        except urllib.error.HTTPError:
            return True
        except urllib.error.URLError as e:
            reason = getattr(e, "reason", None)
            if isinstance(reason, ConnectionRefusedError) or (
                    isinstance(reason, OSError) and getattr(reason, "errno", None) == 111):
                refused += 1
                if refused >= dead_after_refused:
                    return False
            else:
                refused = 0
        except Exception:
            refused = 0
        time.sleep(poll)


def preflight_canary(server_url: str, served_name: str) -> tuple[bool, str]:
    """Mimic opencode's wire format (assistant turn with prior tool_calls,
    arguments as JSON string per OpenAI spec) to catch chat-template bugs
    before burning hours on rollouts. Same shape as run_rollouts.py."""
    payload = {
        "model": served_name,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "1", "type": "function",
                             "function": {"name": "glob",
                                          "arguments": '{"pattern": "**/*.py"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "a.py\nb.py"},
            {"role": "user", "content": "continue"},
        ],
        "max_tokens": 30,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{server_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=_auth_headers(),
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read())
            if "choices" in body and body["choices"]:
                content = body["choices"][0]["message"].get("content") or ""
                return True, f"OK ({len(content)}B content)"
            return False, f"unexpected response: {body!r}"
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read())["message"]
        except Exception:
            err = str(e)
        return False, f"{e.code}: {err}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def served_context_window(server_url: str, served: str) -> int | None:
    """max_model_len the server advertises for `served` on /v1/models (SGLang
    reports the launch --context-length there). None if unavailable."""
    try:
        req = urllib.request.Request(f"{server_url}/v1/models", headers=_auth_headers())
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read())
    except Exception:
        return None
    cards = body.get("data") or []
    for c in cards:
        if c.get("id") == served and c.get("max_model_len"):
            return int(c["max_model_len"])
    if len(cards) == 1 and cards[0].get("max_model_len"):
        return int(cards[0]["max_model_len"])
    return None


# Serving-config provenance for meta.json (v4 campaign, 2026-09-27): the fields
# that decide decode speed / wall rate but are invisible in the argv the cell
# was rolled with. SGLang's /get_server_info returns the flattened server_args
# plus the runtime pool; take only what matters and never the key material.
SERVER_INFO_KEYS = ("speculative_algorithm", "speculative_num_draft_tokens",
                    "speculative_draft_model_path", "kv_cache_dtype", "dtype",
                    "context_length", "max_total_num_tokens", "mem_fraction_static",
                    "chunked_prefill_size", "version")


def served_config(server_url: str) -> dict | None:
    """Subset of /get_server_info (SERVER_INFO_KEYS); None if unavailable."""
    try:
        req = urllib.request.Request(f"{server_url}/get_server_info", headers=_auth_headers())
        with urllib.request.urlopen(req, timeout=30) as r:
            info = json.loads(r.read())
    except Exception:
        return None
    if not isinstance(info, dict):
        return None
    out = {k: info.get(k) for k in SERVER_INFO_KEYS if info.get(k) is not None}
    if isinstance(out.get("speculative_draft_model_path"), str):
        out["speculative_draft_model_path"] = os.path.basename(out["speculative_draft_model_path"].rstrip("/"))
    return out or None


# pi (little-coder) prints this when the model id is not in the provider's
# models.json and it clones the first entry (32K). With the per-run models
# file below it must never appear; if it does, the context budget was NOT
# applied and the instance ran at 32K.
PI_FALLBACK_MARKER = "not found for provider"


def load_dataset(dataset_id: str, split: str):
    from datasets import load_dataset as _ld
    return _ld(dataset_id, split=split)


# --- main ------------------------------------------------------------------

def main():
    args = parse_args()

    served = args.served_name or args.model.split("/", 1)[-1]
    pin = scaffold_pin(args.scaffold)
    bind = args.stack_mode == "bind"
    if bind and args.scaffold not in BIND_SCAFFOLDS:
        print(f"  --stack-mode bind: no bind stack for scaffold {args.scaffold!r} "
              f"(bind stacks exist for: {', '.join(BIND_SCAFFOLDS)}) — roll it with --stack-mode image", flush=True)
        return 2
    if bind and args.rebuild_image:
        print("  --rebuild-image has no meaning with --stack-mode bind (nothing is built)", flush=True)
        return 2
    if args.skip_existing and (Path(args.out) / "predictions.jsonl").exists():
        ok, msg = check_cell_pin(Path(args.out) / "predictions.jsonl", args.scaffold,
                                 stack_mode=args.stack_mode, copy_mask=args.copy_mask)
        print(f"  resume: {msg}", flush=True)
        if not ok:
            return 2
    print(f"Preflight: canary chat completion against {args.server_url} (model={served})...", flush=True)
    ok, info = preflight_canary(args.server_url, served)
    if not ok:
        print(f"  PREFLIGHT FAILED: {info}", flush=True)
        print(f"  refusing to start rollout — fix the server / chat template first", flush=True)
        return 2
    print(f"  preflight {info}", flush=True)

    if args.context_window > 0:
        ctx, ctx_src = args.context_window, "--context-window"
    else:
        ctx, ctx_src = served_context_window(args.server_url, served), "server /v1/models max_model_len"
    if not ctx:
        print("  CONTEXT BUDGET UNKNOWN: /v1/models did not report max_model_len — pass --context-window", flush=True)
        return 2
    print(f"Context budget: {ctx} tokens for every scaffold (source: {ctx_src})", flush=True)

    out = Path(args.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "sessions").mkdir(parents=True, exist_ok=True)

    # Network isolation (see the section comment above network_docker_args).
    bridge_sock = None
    if args.network_mode == "none":
        bridge_sock = start_host_bridge(args.server_url)
        print(f"Isolation: containers run --network none; in-container 127.0.0.1:{CONTAINER_SERVER_PORT} "
              f"-> {bridge_sock} -> {args.server_url}", flush=True)
    else:
        print("Isolation: OFF (--network-mode host) — scaffolds can reach the internet; "
              "cells rolled this way are exposure-confounded", flush=True)

    # Stack mode (see the "stack mode" section): staged ONCE per run — the
    # 255 MB scaffold binary is hashed against its pin here, not per instance.
    stack_dir, stack_manifest, stack_args = None, None, []
    if bind:
        try:
            stack_dir, stack_manifest = ensure_bind_stack(args.scaffold)
        except RuntimeError as e:
            print(f"  STACK NOT STAGED: {e}", flush=True)
            return 2
        stack_args = [*BIND_RUN_ARGS, *bind_stack_mount_args(stack_dir, args.scaffold)]
        print(f"Stack: bind — official eval images as pulled, no per-instance build; "
              f"{', '.join(f['mount'] for f in stack_manifest['files'])} mounted read-only from {stack_dir} "
              f"({'reused' if stack_manifest['reused'] else 'staged'})", flush=True)
    else:
        print("Stack: image — per-instance swebench-rollout/<iid> build (Dockerfile.rollout)", flush=True)
    print("Copy mask: " + ("on — other installed copies of the package under test are deleted or made "
                           "sourceless before the scaffold starts" if args.copy_mask else
                           "OFF (--no-copy-mask) — newer installed copies stay readable in the container"),
          flush=True)

    # meta.json declares scaffold + model + run dates so future tooling can
    # group predictions.jsonl files by scaffold without inferring from the
    # parent dirname. Idempotent: appends a new run record on resume.
    meta_path = out / "meta.json"
    meta = {"runs": []}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            pass
    meta.setdefault("runs", []).append({
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scaffold": args.scaffold,
        "model": args.model,
        "served_name": args.served_name or args.model.split("/", 1)[-1],
        "dataset": args.dataset,
        "split": args.split,
        "timeout_sec": args.timeout,
        "scaffold_pin": scaffold_pin(args.scaffold),   # see check_cell_pin
        "context_window": ctx,
        "context_window_source": ctx_src,
        # harness policy this run rolled under (see OUTPUT_BUDGET / thinking
        # policy above; scaffold_request_audit.py proves it on the wire)
        "output_budget": OUTPUT_BUDGET,
        "thinking": "max (template default; no reasoning_effort sent)",
        # what served the cell (serve_backend.sh exports these; bare metal =
        # the live tree, docker = the pinned OCI image by id)
        "serve_mode": os.environ.get("SWEBENCH_SERVE_MODE", "bare"),
        "serve_image": os.environ.get("SWEBENCH_SERVE_IMAGE"),
        "serve_image_id": os.environ.get("SWEBENCH_SERVE_IMAGE_ID"),
        "api_auth": api_auth_enabled(),
        # the serving config the cell actually ran under (spec-decode algorithm,
        # KV dtype, pool) — v4 cells serve qwen38 with DSpark, v3 = no-spec
        "served_config": served_config(args.server_url),
        # answer-leakage controls (2026-09-19): no container network beyond the
        # loopback bridge to the server, git refs stripped to HEAD, per-instance
        # session-store snapshot under sessions/<iid> for audit_leakage.py
        "network_mode": args.network_mode,
        "prompt_delivery": "stdin-file",   # argv-era cells (re-quoted opencode task, self-kill exposure) have no key
        "git_refs_stripped": True,
        "git_history": "reinit-1-commit",  # official image HEAD (`SWE-bench <setup@swebench.com>`) replaced by one eval@local commit
        "session_snapshot": True,
        "mount_staging": "neutral",   # bind sources under /var/tmp/rs-* (and rk-* for the bind stack): no benchmark/instance/model/scaffold in mountinfo
        # how the scaffold got into the container (absent on pre-2026-12 records = image)
        "stack_mode": args.stack_mode,
        "stack": stack_manifest,
        # other installed copies of the package under test masked (absent on older records = off)
        "copy_mask": args.copy_mask,
    })
    meta["scaffold"] = args.scaffold
    meta["model"] = args.model
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Scaffold: {args.scaffold}   Model: {args.model}   Out: {out}", flush=True)

    print(f"Loading dataset {args.dataset}/{args.split}...", flush=True)
    ds = load_dataset(args.dataset, args.split)
    print(f"  {len(ds)} instances total", flush=True)

    if args.instance_ids:
        ds = [r for r in ds if r["instance_id"] in args.instance_ids]
        print(f"  filtered to {len(ds)} via --instance-ids", flush=True)
    elif args.instances:
        ds = list(ds)[: args.instances]
        print(f"  truncated to first {len(ds)} via --instances", flush=True)
    if args.copy_mask:
        unknown = sorted({r["repo"] for r in ds if package_names(r["repo"]) is None})
        if unknown:
            print(f"  COPY MASK: no package names for {', '.join(unknown)} — add them to "
                  f"evals/swebench/repo_packages.py or roll with --no-copy-mask", flush=True)
            return 2

    predictions_path = out / "predictions.jsonl"
    existing = set()
    if args.skip_existing and predictions_path.exists():
        for line in predictions_path.read_text().splitlines():
            try:
                existing.add(json.loads(line)["instance_id"])
            except Exception:
                pass
        print(f"  resume: {len(existing)} predictions already on disk", flush=True)

    empty_streak = 0
    with predictions_path.open("a") as fp:
        for i, row in enumerate(ds):
            iid = row["instance_id"]
            if iid in existing:
                print(f"[{i+1}/{len(ds)}] {iid}  SKIP (exists)", flush=True)
                continue
            if not server_alive(args.server_url):
                print(f"\nSERVER DEAD: {args.server_url}/health refused for a minute before {iid} — "
                      f"exiting {EX_SERVER_DEAD} for the wrapper to relaunch and resume (no row written).",
                      flush=True)
                return EX_SERVER_DEAD

            print(f"[{i+1}/{len(ds)}] {iid}  repo={row['repo']}  base={row['base_commit'][:8]}", flush=True)
            t0 = time.time()
            try:
                if bind:
                    image_tag = ensure_base_image(iid, no_pull=args.no_pull)
                else:
                    image_tag = ensure_rollout_image(
                        iid, no_pull=args.no_pull, rebuild=args.rebuild_image,
                    )
                setup_s = round(time.time() - t0, 1)   # pull (bind) or pull + build (image), before the container starts
                prompt = PROMPT_TEMPLATE.format(
                    problem_statement=row["problem_statement"],
                    hints=row.get("hints_text", "") or "(none)",
                )
                # exact bytes delivered (stdin via PROMPT_FILE) — a receipt per instance
                prompt_path = out / "logs" / f"{iid}.prompt.md"
                prompt_path.parent.mkdir(parents=True, exist_ok=True)
                prompt_path.write_text(prompt)
                scaffold_envs, inner_with_diff = build_scaffold_invocation(
                    args.scaffold, args.model, served, timeout=args.timeout,
                    context_window=ctx,
                )
                container_name = f"swebench-rollout-{iid}-{int(time.time())}"
                sessions_dir = out / "sessions" / iid
                stage = stage_instance_mounts(prompt, copy_mask=args.copy_mask)
                inner = (
                    ACTIVATE_TESTBED
                    + isolation_prelude(args.network_mode,
                                        copy_names=package_names(row["repo"]) if args.copy_mask else None)
                    + inner_with_diff.replace("echo === DIFF ===",
                                              SESSION_SNAPSHOT + "echo === DIFF ===", 1)
                )
                cmd = build_run_cmd(
                    container_name=container_name, image_tag=image_tag, inner=inner,
                    network_mode=args.network_mode, bridge_sock=bridge_sock, stage=stage,
                    scaffold_envs=scaffold_envs, stack_args=stack_args,
                    keep_containers=args.keep_containers, copy_mask=args.copy_mask,
                )
                assert_no_harness_cues(cmd, iid)
                img_id = image_id(image_tag) if bind else ""
                log_path = out / "logs" / f"{iid}.log"
                file_diff = None
                try:
                    proc = subprocess.Popen(
                        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                        errors="replace",
                        start_new_session=True,
                    )
                    try:
                        stdout, stderr = proc.communicate(timeout=args.timeout)
                        rc = proc.returncode
                    except subprocess.TimeoutExpired:
                        snap = snapshot_sessions_live(container_name, scaffold_home(scaffold_envs))
                        wall_diff, wall_note = capture_diff_live(container_name)
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass
                        sh("docker", "kill", container_name, check=False, capture=True)
                        try:
                            stdout, stderr = proc.communicate(timeout=10)
                        except subprocess.TimeoutExpired:
                            stdout, stderr = "", ""
                        stderr = (stderr or "") + (f"\n# wall-hit session snapshot: {snap}\n"
                                                   f"# wall-hit diff capture: {wall_note}\n")
                        rc = 124
                finally:
                    file_diff = take_patch_file(stage)
                    collect_stage(stage, sessions_dir)

                elapsed = round(time.time() - t0, 1)
                log_path.write_text(
                    f"# command (prompt on stdin: logs/{iid}.prompt.md -> {PROMPT_FILE} via {stage.name}/, never argv; "
                    f"mounts staged under {STAGE_ROOT})\n"
                    + (f"# stack bind  base={img_id or '?'}  tools={stack_dir.name}/  setup={setup_s}s\n" if bind else "")
                    + f"# elapsed {elapsed}s   rc={rc}\n"
                    f"# stdout\n{stdout}\n# stderr\n{stderr}\n"
                )

                if args.scaffold.startswith("little-coder") and PI_FALLBACK_MARKER in (stderr + stdout):
                    print(f"  CONTEXT-BUDGET TRIPWIRE: pi reported '{PI_FALLBACK_MARKER}' — the per-run "
                          f"models file was not honoured; this instance ran at the 32K fallback", flush=True)

                if rc == 124:
                    # capture-at-wall (2026-10-08): the patch is what was on
                    # disk when the wall hit, never the stdout tail (empty or
                    # a `ps`-echoed marker). If the exec itself failed, the
                    # stdout path is accepted only when it is a real diff
                    # (container finished in the race); otherwise the row is
                    # `wall-exec-failed` and audit_predictions re-rolls it.
                    if wall_diff is not None:
                        diff, patch_source = wall_diff, "wall-exec"
                    else:
                        cand = _extract_diff_from_stdout(stdout)
                        diff = cand if _looks_like_diff(cand) else ""
                        patch_source = "stdout-fallback" if diff else "wall-exec-failed"
                elif rc == 0 and file_diff is not None:
                    diff, patch_source = file_diff, "file"
                else:
                    diff, patch_source = _extract_diff_from_stdout(stdout), "stdout"
                # capture_patch's report (issue #50): the in-script one is in the
                # container's stderr, the wall's was appended to it above
                patch_report = parse_patch_report(stderr) if patch_source != "wall-exec-failed" else {}
                (out / "predictions" / f"{iid}.diff").write_text(diff)
                entry = {
                    "instance_id": iid,
                    "model_name_or_path": args.model,
                    "model_patch": diff,
                    "rollout_returncode": rc,
                    "rollout_seconds": elapsed,
                    "rollout_scaffold": args.scaffold,
                    "scaffold_pin": pin,
                    "model_timeout": rc == 124,
                    "patch_source": patch_source,
                    "copy_mask": args.copy_mask,   # absent = off (every row before the mask existed)
                    # patch_base / head_moved / binary_left_out (/ binary_files_dropped);
                    # absent = the capture never reported (rows before issue #50, crashes)
                    **patch_report,
                }
                if bind:
                    # absent = image (every row before 2026-12); see check_cell_pin
                    entry["stack_mode"] = "bind"
                    entry["setup_seconds"] = setup_s   # the part of rollout_seconds spent before the container started
                if BUILD_RETRIES.get(iid):
                    entry["image_build_retries"] = BUILD_RETRIES[iid]   # rollout_seconds includes the waits
                fp.write(json.dumps(entry) + "\n")
                fp.flush()

                non_empty = "yes" if diff.strip() else "EMPTY"
                tag = "" if patch_source in ("stdout", "file") else f" [{patch_source}]"
                if patch_report.get("head_moved"):
                    tag += " [HEAD moved]"
                if patch_report.get("binary_left_out"):
                    tag += f" [{patch_report['binary_left_out']} binary left out]"
                print(f"  done rc={rc} elapsed={elapsed}s diff={non_empty} ({len(diff)}B){tag}", flush=True)

                if diff.strip():
                    empty_streak = 0
                else:
                    empty_streak += 1
                    if empty_streak >= args.max_empty_streak:
                        print(f"\nABORT: {empty_streak} consecutive empty diffs — re-run preflight before resuming.", flush=True)
                        return 3
            except Exception as e:
                import traceback
                print(f"  SKIP (instance crashed): {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
                fp.write(json.dumps({"instance_id": iid, "model_name_or_path": args.model,
                                     "model_patch": "", "rollout_returncode": -1,
                                     "rollout_error": f"{type(e).__name__}: {e}",
                                     "rollout_seconds": round(time.time() - t0, 1),
                                     "rollout_scaffold": args.scaffold,
                                     "scaffold_pin": pin, "copy_mask": args.copy_mask,
                                     **({"stack_mode": "bind"} if bind else {})}) + "\n")
                fp.flush()
                continue

    return 0


if __name__ == "__main__":
    sys.exit(main())
