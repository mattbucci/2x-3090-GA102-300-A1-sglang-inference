#!/usr/bin/env python3
"""Offline tests for the rollout stack modes (docker_rollout.py --stack-mode
image|bind), the janitor's base-image rule and the cycle's in-flight leak
audit. No docker daemon, no GPU, no server: `docker` (and `df` for the
janitor) are fakes placed first on PATH that record their calls.

Run: python3 evals/swebench/test_stack_mode.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import docker_rollout as dr  # noqa: E402

FAILS: list[str] = []
N = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global N
    N += 1
    if not cond:
        FAILS.append(f"{name}: {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  — {detail}" if detail and not cond else ""))


def raises(fn, exc=Exception) -> str | None:
    try:
        fn()
    except exc as e:  # noqa: BLE001
        return str(e) or type(e).__name__
    return None


FAKE_DOCKER = r'''#!/usr/bin/env python3
import json, os, sys, time
state_p = os.environ["FAKE_DOCKER_STATE"]
st = json.load(open(state_p))
a = sys.argv[1:]
st.setdefault("calls", []).append(a)
rc, out = 0, ""
def save():
    json.dump(st, open(state_p, "w"))
if a[:2] == ["image", "inspect"]:
    tag = a[-1]
    img = st["images"].get(tag)
    if img is None:
        rc = 1
    elif "-f" in a:
        fmt = a[a.index("-f") + 1]
        out = {"{{.Id}}": img.get("id", "sha256:fake"), "{{.Created}}": img.get("created", ""),
               "{{.Metadata.LastTagTime.Unix}}": str(img.get("pulled", 0))}.get(fmt, "")
elif a[:1] == ["pull"]:
    if st.get("pull_fails", 0) > 0:
        st["pull_fails"] -= 1; rc = 1
    else:
        st["images"][a[1]] = {"id": "sha256:pulled", "pulled": int(time.time())}
elif a[:1] == ["rmi"]:
    if a[1] in st["images"] and a[1] not in st.get("in_use", []):
        del st["images"][a[1]]
    else:
        rc = 1
elif a[:1] == ["ps"]:
    out = "\n".join(st.get("ps", []))
save()
if out:
    print(out)
sys.exit(rc)
'''


class FakeDocker:
    """A `docker` on PATH backed by a JSON state file."""

    def __init__(self, tmp: Path, extra_bins: dict[str, str] | None = None):
        self.bin = tmp / "bin"
        self.bin.mkdir(parents=True, exist_ok=True)
        self.state = tmp / "docker-state.json"
        self.state.write_text(json.dumps({"images": {}, "calls": []}))
        (self.bin / "docker").write_text(FAKE_DOCKER)
        (self.bin / "docker").chmod(0o755)
        for name, body in (extra_bins or {}).items():
            (self.bin / name).write_text(body)
            (self.bin / name).chmod(0o755)
        self.env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "FAKE_DOCKER_STATE": str(self.state)}

    def get(self) -> dict:
        return json.loads(self.state.read_text())

    def set(self, **kw) -> None:
        st = self.get()
        st.update(kw)
        self.state.write_text(json.dumps(st))

    def calls(self, *prefix: str) -> list[list[str]]:
        return [c for c in self.get()["calls"] if c[:len(prefix)] == list(prefix)]


def test_default_mode() -> None:
    print("default_stack_mode")
    old = os.environ.pop(dr.STACK_MODE_ENV, None)
    try:
        check("unset -> image", dr.default_stack_mode() == "image")
        os.environ[dr.STACK_MODE_ENV] = "bind"
        check("bind", dr.default_stack_mode() == "bind")
        os.environ[dr.STACK_MODE_ENV] = "  "
        check("blank -> image", dr.default_stack_mode() == "image")
        os.environ[dr.STACK_MODE_ENV] = "bnid"
        check("typo is an error, not a fallback", raises(dr.default_stack_mode, SystemExit) is not None)
    finally:
        os.environ.pop(dr.STACK_MODE_ENV, None)
        if old is not None:
            os.environ[dr.STACK_MODE_ENV] = old


def test_vendor_pins() -> None:
    print("vendor pins")
    a = dr.dockerfile_args()
    omp = dr._vendor_pin("vendor_omp.sh", a["OMP_VERSION"])
    rg = dr._vendor_pin("vendor_rg.sh", dr.RG_VERSION)
    check("omp pin parsed", bool(omp and re.fullmatch(r"[0-9a-f]{64}", omp)), str(omp))
    check("rg pin parsed", bool(rg and re.fullmatch(r"[0-9a-f]{64}", rg)), str(rg))
    deb = re.search(r"declare -A DEB_SHA=\(\n\s*\[[^\]]+\]=([0-9a-f]{64})", (HERE / "vendor_rg.sh").read_text())
    check("rg pin is the binary's, not the .deb's", bool(deb) and rg != deb.group(1))
    check("unknown version has no pin", dr._vendor_pin("vendor_omp.sh", "0.0.0") is None)
    spec = dr.bind_stack_spec("omp")
    check("omp stack mounts omp + rg", [f["dst"] for f in spec] == ["/usr/local/bin/omp", "/usr/bin/rg"])
    check("no bind stack for opencode", raises(lambda: dr.bind_stack_spec("opencode"), ValueError) is not None)


def _fake_spec(tmp: Path):
    """Point bind_stack_spec at two small fake vendored files with matching pins."""
    src = tmp / "vendor"
    src.mkdir(exist_ok=True)
    files = []
    for name, dst, body in (("omp-9-linux-x64", "/usr/local/bin/omp", b"#!/bin/sh\necho omp\n"),
                            ("rg-9-linux-x64", "/usr/bin/rg", b"#!/bin/sh\necho rg\n")):
        (src / name).write_bytes(body)
        files.append({"dst": dst, "src": src / name, "version": "9", "vendor": "vendor_x.sh",
                      "sha256": hashlib.sha256(body).hexdigest()})
    return files


def test_stage(tmp: Path) -> None:
    print("ensure_bind_stack")
    spec = _fake_spec(tmp)
    real_spec = dr.bind_stack_spec
    dr.bind_stack_spec = lambda scaffold: spec
    root = tmp / "stage"
    root.mkdir()
    try:
        stack, man = dr.ensure_bind_stack("omp", root=root)
        check("staged under rk-<12 hex>", bool(re.fullmatch(r"rk-[0-9a-f]{12}", stack.name)) and stack.parent == root, stack.name)
        check("first call is not a reuse", man["reused"] is False)
        modes = [stat.S_IMODE((stack / n).stat().st_mode) for n in ("t0", "t1")]
        check("files are 0555", modes == [0o555, 0o555], str(modes))
        check("contents match the pins", all(dr._sha256_file(stack / f"t{i}") == f["sha256"] for i, f in enumerate(spec)))
        check("manifest lists mounts + hashes", [f["mount"] for f in man["files"]] == ["/usr/local/bin/omp", "/usr/bin/rg"]
              and all(len(f["sha256"]) == 64 for f in man["files"]))
        check("staged names are neutral", not any(w in " ".join(f["source"] for f in man["files"]) for w in ("omp", "rg-", "swe")))
        stack2, man2 = dr.ensure_bind_stack("omp", root=root)
        check("second call reuses the same dir", stack2 == stack and man2["reused"] is True)
        os.chmod(stack / "t1", 0o755)
        (stack / "t1").write_bytes(b"tampered")
        stack3, man3 = dr.ensure_bind_stack("omp", root=root)
        check("a tampered copy is replaced, not trusted", stack3 == stack and man3["reused"] is False
              and dr._sha256_file(stack / "t1") == spec[1]["sha256"])
        check("the stale copy was moved aside, not edited in place", any(p.name.startswith("rk-stale-") for p in root.iterdir()))
        spec[0]["src"].write_bytes(b"different build")
        msg = raises(lambda: dr.ensure_bind_stack("omp", root=root), RuntimeError)
        check("a vendored file that fails its pin is refused", bool(msg) and "sha256" in msg, str(msg))
        spec[0]["src"].unlink()
        msg = raises(lambda: dr.ensure_bind_stack("omp", root=root), RuntimeError)
        check("a missing vendored file names its vendor script", bool(msg) and "vendor_x.sh" in msg, str(msg))
        spec[1]["sha256"] = None
        spec[0]["src"].write_bytes(b"#!/bin/sh\necho omp\n")
        msg = raises(lambda: dr.ensure_bind_stack("omp", root=root), RuntimeError)
        check("an unpinned file is refused", bool(msg) and "no sha256 pinned" in msg, str(msg))
    finally:
        dr.bind_stack_spec = real_spec


def test_run_cmd(tmp: Path) -> None:
    print("build_run_cmd")
    stage = tmp / "rs-abcd"
    stage.mkdir()
    sock = Path("/run/user/1000/bridge-1.sock")
    iid = "django__django-11283"
    envs = ["--env", "DO_NOT_TRACK=1"]
    legacy = [
        "docker", "run", "--rm", "--name", "c1",
        *dr.network_docker_args("none", sock, stage),
        "-v", f"{stage / 'prompt.md'}:{dr.PROMPT_FILE}:ro",
        "--env", f"CLEANUP_PROMPT={dr.CLEANUP_PROMPT}",
        "--env", "HOME=/root",
        *envs,
        "--workdir", "/testbed",
        dr.rollout_image_tag(iid),
        "bash", "-lc", "true",
    ]
    image_cmd = dr.build_run_cmd(container_name="c1", image_tag=dr.rollout_image_tag(iid), inner="true",
                                 network_mode="none", bridge_sock=sock, stage=stage, scaffold_envs=envs)
    check("image mode builds the pre-change command, token for token", image_cmd == legacy)
    stack = tmp / "rk-0123456789ab"
    args = dr.bind_stack_mount_args(stack, "omp")
    check("two read-only file mounts", args == [
        "--mount", f"type=bind,src={stack}/t0,dst=/usr/local/bin/omp,readonly",
        "--mount", f"type=bind,src={stack}/t1,dst=/usr/bin/rg,readonly"], str(args))
    args = [*dr.BIND_RUN_ARGS, *args]
    bind_cmd = dr.build_run_cmd(container_name="c1", image_tag=dr._swebench_image_tag(iid), inner="true",
                                network_mode="none", bridge_sock=sock, stage=stage, scaffold_envs=envs,
                                stack_args=args)
    check("bind mode never pulls inside the timed run", bind_cmd[bind_cmd.index("--pull") + 1] == "never"
          and bind_cmd.index("--pull") < bind_cmd.index(dr._swebench_image_tag(iid)) and "--pull" not in image_cmd)
    check("bind mode runs the official eval image", "swebench/sweb.eval.x86_64.django_1776_django-11283:latest" in bind_cmd
          and not any(t.startswith("swebench-rollout/") for t in bind_cmd))
    check("bind mode keeps --network none + the bridge + the session mount",
          bind_cmd[bind_cmd.index("--network") + 1] == "none" and any("dst=/sessions" in t for t in bind_cmd)
          and any(dr.BRIDGE_SOCK_IN_CONTAINER in t for t in bind_cmd))
    at = next(i for i in range(len(bind_cmd)) if bind_cmd[i:i + len(args)] == args)
    without_stack = bind_cmd[:at] + bind_cmd[at + len(args):]
    check("bind differs from image only by the image tag and the stack mounts",
          [dr.rollout_image_tag(iid) if t == dr._swebench_image_tag(iid) else t for t in without_stack] == image_cmd)
    check("the cue guard accepts the bind command", raises(lambda: dr.assert_no_harness_cues(bind_cmd, iid)) is None)
    leaky = dr.build_run_cmd(container_name="c1", image_tag=dr._swebench_image_tag(iid), inner="true",
                             network_mode="none", bridge_sock=sock, stage=stage, scaffold_envs=envs,
                             stack_args=["--mount", "type=bind,src=/x/evals/swebench/docker/omp,dst=/usr/local/bin/omp,readonly"])
    check("the cue guard refuses a stack mounted straight from the repo", raises(lambda: dr.assert_no_harness_cues(leaky, iid)) is not None)


def test_cell_pin(tmp: Path) -> None:
    print("check_cell_pin with stack modes")
    pin = dr.scaffold_pin("omp")
    def cell(rows):
        p = tmp / f"pred-{time.time_ns()}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p
    img_row = {"instance_id": "a", "scaffold_pin": pin}
    bind_row = {"instance_id": "b", "scaffold_pin": pin, "stack_mode": "bind"}
    crash = {"instance_id": "c", "rollout_error": "x", "stack_mode": "bind"}
    check("rows without stack_mode resume as image", dr.check_cell_pin(cell([img_row]), "omp", stack_mode="image")[0])
    ok, msg = dr.check_cell_pin(cell([img_row]), "omp", stack_mode="bind")
    check("an image cell refuses a bind resume", not ok and "STACK MODE MISMATCH" in msg, msg)
    check("a bind cell resumes as bind", dr.check_cell_pin(cell([bind_row]), "omp", stack_mode="bind")[0])
    check("a bind cell refuses an image resume", not dr.check_cell_pin(cell([bind_row]), "omp", stack_mode="image")[0])
    check("a mixed cell is refused either way", not dr.check_cell_pin(cell([img_row, bind_row]), "omp", stack_mode="bind")[0]
          and not dr.check_cell_pin(cell([img_row, bind_row]), "omp", stack_mode="image")[0])
    check("crash rows carry no mode evidence", dr.check_cell_pin(cell([img_row, crash]), "omp", stack_mode="image")[0])
    check("callers that pass no mode are unaffected", dr.check_cell_pin(cell([img_row, bind_row]), "omp")[0])
    ok, msg = dr.check_cell_pin(cell([{"instance_id": "a", "scaffold_pin": "omp@0.0.1", "stack_mode": "bind"}]), "omp", stack_mode="bind")
    check("the pin check still fires first", not ok and "SCAFFOLD PIN MISMATCH" in msg, msg)


def test_base_image(tmp: Path) -> None:
    print("ensure_base_image (fake docker)")
    fd = FakeDocker(tmp / "fd1")
    old_path, old_delays = os.environ["PATH"], dr.BUILD_RETRY_DELAYS
    os.environ["PATH"] = fd.env["PATH"]
    os.environ["FAKE_DOCKER_STATE"] = fd.env["FAKE_DOCKER_STATE"]
    dr.BUILD_RETRY_DELAYS = (0, 0)
    try:
        iid = "sympy__sympy-20590"
        tag = dr._swebench_image_tag(iid)
        fd.set(images={tag: {"id": "sha256:abc"}})
        check("present image: returned, nothing pulled", dr.ensure_base_image(iid) == tag and not fd.calls("pull"))
        check("image_id reads the local id", dr.image_id(tag) == "sha256:abc")
        fd.set(images={}, calls=[])
        dr.BUILD_RETRIES.clear()
        check("absent image: pulled once", dr.ensure_base_image(iid) == tag and len(fd.calls("pull")) == 1
              and dr.BUILD_RETRIES.get(iid) == 0)
        check("nothing is ever built in bind mode", not fd.calls("build"))
        fd.set(images={}, calls=[], pull_fails=2)
        dr.BUILD_RETRIES.clear()
        check("two failed pulls then success: retries recorded", dr.ensure_base_image(iid) == tag
              and len(fd.calls("pull")) == 3 and dr.BUILD_RETRIES.get(iid) == 2, str(dr.BUILD_RETRIES))
        fd.set(images={}, calls=[], pull_fails=9)
        msg = raises(lambda: dr.ensure_base_image(iid), RuntimeError)
        check("three failed pulls: the instance crashes (crash row, re-rolled)", bool(msg) and "after 3 attempts" in msg
              and len(fd.calls("pull")) == 3, str(msg))
        fd.set(images={}, calls=[], pull_fails=0)
        msg = raises(lambda: dr.ensure_base_image(iid, no_pull=True), RuntimeError)
        check("--no-pull with an absent image is an error", bool(msg) and "--no-pull" in msg and not fd.calls("pull"))
        check("image_id of an absent image is empty", dr.image_id("nope:latest") == "")
    finally:
        os.environ["PATH"] = old_path
        dr.BUILD_RETRY_DELAYS = old_delays


def test_cli_guards(tmp: Path) -> None:
    print("docker_rollout.py CLI guards (no server needed: they fire first)")
    base = [sys.executable, str(HERE / "docker_rollout.py"), "--model", "sglang/x", "--out", str(tmp / "out"),
            "--server-url", "http://127.0.0.1:9"]
    r = subprocess.run([*base, "--scaffold", "opencode", "--stack-mode", "bind"], capture_output=True, text=True)
    check("bind + a scaffold with no bind stack exits 2 before any work", r.returncode == 2 and "no bind stack" in r.stdout, r.stdout[-200:])
    r = subprocess.run([*base, "--scaffold", "omp", "--stack-mode", "bind", "--rebuild-image"], capture_output=True, text=True)
    check("bind + --rebuild-image is refused", r.returncode == 2 and "nothing is built" in r.stdout, r.stdout[-200:])
    r = subprocess.run([*base, "--scaffold", "omp"], capture_output=True, text=True,
                       env={**os.environ, dr.STACK_MODE_ENV: "bogus"})
    check("an unknown $SWEBENCH_STACK_MODE stops the run", r.returncode != 0 and "expected one of" in (r.stderr + r.stdout))
    pred = tmp / "out" / "predictions.jsonl"
    pred.parent.mkdir(parents=True, exist_ok=True)
    pred.write_text(json.dumps({"instance_id": "a", "scaffold_pin": dr.scaffold_pin("omp")}) + "\n")
    r = subprocess.run([*base, "--scaffold", "omp", "--stack-mode", "bind", "--skip-existing"], capture_output=True, text=True)
    check("resuming an image cell in bind mode exits 2", r.returncode == 2 and "STACK MODE MISMATCH" in r.stdout, r.stdout[-300:])


FAKE_DF = '''#!/bin/sh
# df -BG --output=avail /   and   df --output=avail -h /
echo "Avail"; echo "${FAKE_FREE_GB}G"
'''
# the janitor asks pgrep whether a docker pull/build is in flight; the host may
# really have one (a lane rolling beside this test), so answer from the test
FAKE_PGREP = '''#!/bin/sh
[ "${FAKE_BUILD_IN_FLIGHT:-0}" = 1 ] && { echo 4242; exit 0; }
exit 1
'''


def run_janitor(fd: FakeDocker, runs: Path, free_gb: int, build_in_flight: bool = False) -> None:
    """One pass of the janitor against the fakes (it loops forever: kill it after the pass)."""
    env = {**fd.env, "RUNS_DIR": str(runs), "INTERVAL": "600", "FAKE_FREE_GB": str(free_gb), "BASE_KEEP_FREE_GB": "200",
           "FAKE_BUILD_IN_FLIGHT": "1" if build_in_flight else "0"}
    p = subprocess.Popen(["bash", str(HERE / "rollout_image_janitor.sh")], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    deadline = time.time() + 20
    while time.time() < deadline:
        # the pass ends with `sleep $INTERVAL`
        kids = subprocess.run(["ps", "--ppid", str(p.pid), "-o", "args="], capture_output=True, text=True).stdout
        if "sleep 600" in kids:
            break
        time.sleep(0.2)
    os.killpg(p.pid, 15)
    p.communicate(timeout=10)


def test_janitor(tmp: Path) -> None:
    print("rollout_image_janitor.sh (fake docker + fake df)")
    now = int(time.time())
    iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))  # noqa: E731

    def lane(name: str, iids_done: list[str]) -> Path:
        runs = tmp / name / "runs"
        d = runs / "x-omp-v9"
        (d / "logs").mkdir(parents=True)
        (d / "predictions.jsonl").write_text("".join(json.dumps({"instance_id": i}) + "\n" for i in iids_done))
        for i in iids_done:
            lp = d / "logs" / f"{i}.log"
            lp.write_text("x")
            os.utime(lp, (now - 100, now - 100))
        return runs

    base = lambda i: dr._swebench_image_tag(i)      # noqa: E731
    roll = lambda i: dr.rollout_image_tag(i)        # noqa: E731
    df = {"df": FAKE_DF, "pgrep": FAKE_PGREP}

    # (a) image-mode lane, plenty of disk: rollout images go, bases stay
    fd = FakeDocker(tmp / "ja", df)
    fd.set(images={roll("a__a-1"): {"created": iso(now - 500)}, base("a__a-1"): {"pulled": now - 600},
                   roll("a__a-2"): {"created": iso(now - 50)}, base("a__a-2"): {"pulled": now - 60}},
           ps=["c1"])
    run_janitor(fd, lane("ja", ["a__a-1", "a__a-2"]), free_gb=800)
    im = fd.get()["images"]
    check("(a) used rollout image removed", roll("a__a-1") not in im)
    check("(a) rollout image newer than the lane's log is kept (in flight / someone else's)", roll("a__a-2") in im)
    check("(a) base images kept while the disk has room", base("a__a-1") in im and base("a__a-2") in im)
    check("(a) build cache pruned during a rollout", bool(fd.calls("builder", "prune")))

    # (b) image-mode lane, disk low, rollout phase: bases of finished instances go too
    fd = FakeDocker(tmp / "jb", df)
    fd.set(images={roll("a__a-1"): {"created": iso(now - 500)}, base("a__a-1"): {"pulled": now - 600},
                   base("a__a-3"): {"pulled": now - 600}, base("a__a-4"): {"pulled": now - 10},
                   base("z__z-9"): {"pulled": now - 600}},
           ps=["c1"])
    run_janitor(fd, lane("jb", ["a__a-1", "a__a-3", "a__a-4"]), free_gb=150)
    im = fd.get()["images"]
    check("(b) rollout image and its base removed", roll("a__a-1") not in im and base("a__a-1") not in im)
    check("(b) a base left from an earlier pass is reclaimed too", base("a__a-3") not in im)
    check("(b) a base pulled after the lane used it is kept (the next lane's)", base("a__a-4") in im)
    check("(b) a base the lane never rolled is not touched", base("z__z-9") in im)

    # (c) disk low but nothing rolling (scoring runs from these images): bases stay
    fd = FakeDocker(tmp / "jc", df)
    fd.set(images={base("a__a-1"): {"pulled": now - 600}}, ps=[])
    run_janitor(fd, lane("jc", ["a__a-1"]), free_gb=150)
    check("(c) no base removed outside the rollout phase", base("a__a-1") in fd.get()["images"] and not fd.calls("rmi"))
    check("(c) no cache prune outside the rollout phase", not fd.calls("builder", "prune"))

    # (d) bind lane (no rollout images at all), disk low, rolling
    fd = FakeDocker(tmp / "jd", df)
    fd.set(images={base("a__a-1"): {"pulled": now - 600}, base("a__a-2"): {"pulled": now - 600}},
           ps=["c1"], in_use=[base("a__a-2")])
    run_janitor(fd, lane("jd", ["a__a-1", "a__a-2"]), free_gb=150)
    im = fd.get()["images"]
    check("(d) bind lane: finished instance's base removed when the disk is low", base("a__a-1") not in im)
    check("(d) a base a running container holds survives (rmi refused)", base("a__a-2") in im)

    # (e) bind lane, plenty of disk: nothing is removed at all
    fd = FakeDocker(tmp / "je", df)
    fd.set(images={base("a__a-1"): {"pulled": now - 600}}, ps=["c1"])
    run_janitor(fd, lane("je", ["a__a-1"]), free_gb=800)
    check("(e) bind lane with room: the pull cache is left alone", base("a__a-1") in fd.get()["images"] and not fd.calls("rmi"))

    # (f) a pull or build in flight: the cache prune waits (containerd GC races the ingest)
    fd = FakeDocker(tmp / "jf", df)
    fd.set(images={}, ps=["c1"])
    run_janitor(fd, lane("jf", ["a__a-1"]), free_gb=800, build_in_flight=True)
    check("(f) no cache prune while a pull/build is in flight", not fd.calls("builder", "prune") and not fd.calls("image", "prune"))


def test_inflight_audit(tmp: Path) -> None:
    print("run_model_cycle.sh in-flight leak audit")
    src = (HERE / "run_model_cycle.sh").read_text()
    m = re.search(r"^INFLIGHT_AUDIT_INTERVAL=.*?^trap stop_inflight_audit EXIT\n", src, re.M | re.S)
    check("the block is present in the cycle script", bool(m))
    if not m:
        return
    work = tmp / "inflight"
    (work / "bin").mkdir(parents=True)
    (work / "cell").mkdir()
    (work / "logs").mkdir()
    # fake `python`: the audit "fails" while the file FAIL exists
    (work / "bin" / "python").write_text(f'#!/bin/sh\necho "audit $@"\n[ -e {work}/FAIL ] && exit 1\nexit 0\n')
    (work / "bin" / "python").chmod(0o755)
    script = work / "t.sh"
    script.write_text(
        "set -uo pipefail\n"
        f'REPO_DIR=/nonexistent; LOG_DIR={work}/logs; PRESET=t\n'
        'log() { echo "[t] $*"; }\n'
        + m.group(0) +
        f'start_inflight_audit omp {work}/cell\n'
        'echo "PID=$INFLIGHT_PID"\n'
        'sleep 2.5\n'                                   # no predictions yet: nothing may run
        f'echo \'{{"instance_id":"a"}}\' > {work}/cell/predictions.jsonl\n'
        'sleep 2.5\n'                                   # one audit, ok
        f'touch {work}/FAIL; echo \'{{"instance_id":"b"}}\' >> {work}/cell/predictions.jsonl\n'
        'sleep 2.5\n'                                   # one audit, failing
        'sleep 2.5\n'                                   # same row count: no re-run
        'stop_inflight_audit\n'
        'echo STOPPED\n'
        'sleep 2.5\n'
        'echo END\n')
    env = {**os.environ, "PATH": f"{work / 'bin'}:{os.environ['PATH']}", "INFLIGHT_AUDIT_INTERVAL": "1"}
    r = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=60)
    out = r.stdout
    ok_lines = re.findall(r"in-flight leak audit omp: ok at (\d+) rows", out)
    warn_lines = re.findall(r"WARNING: in-flight leak audit FAILS at (\d+) rows", out)
    check("no audit before the first row", "ok at 0 rows" not in out)
    check("one ok line at 1 row", ok_lines == ["1"], out)
    check("one WARNING at 2 rows, not repeated while the row count is unchanged", warn_lines == ["2"], out)
    check("the audit ran with --require-isolation and wrote outside the cell",
          "--require-isolation" in (work / "logs" / "leak-audit-inflight-omp.log").read_text()
          and str(work / "logs") in (work / "logs" / "leak-audit-inflight-omp.log").read_text())
    after = out.split("STOPPED", 1)[1] if "STOPPED" in out else "x"
    check("nothing runs after stop_inflight_audit", "audit" not in after and "END" in after, after)
    pid = re.search(r"PID=(\d+)", out)
    alive = pid and subprocess.run(["ps", "-p", pid.group(1)], capture_output=True).returncode == 0
    check("the watcher process is gone", not alive)
    # interval 0 = off
    script2 = work / "t2.sh"
    script2.write_text("set -uo pipefail\nREPO_DIR=/x; LOG_DIR=/x; PRESET=t\nlog() { echo \"$*\"; }\n" + m.group(0)
                       + f"start_inflight_audit omp {work}/cell\necho \"PID=[$INFLIGHT_PID]\"\n")
    r = subprocess.run(["bash", str(script2)], env={**env, "INFLIGHT_AUDIT_INTERVAL": "0"}, capture_output=True, text=True, timeout=20)
    check("INFLIGHT_AUDIT_INTERVAL=0 starts nothing", "PID=[]" in r.stdout, r.stdout + r.stderr)


def test_audit_digests(tmp: Path) -> None:
    """scaffold_request_audit.py's capture server records what else the model
    is shown (system prompt + tools) as digests, and in full beside the
    receipt — the evidence that two container setups look the same to it."""
    print("request audit: system prompt + tool digests")
    import socket
    import urllib.request
    import scaffold_request_audit as sra
    cap = tmp / "capture-dir"
    cap.mkdir()
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    src = sra.CAPTURE_SERVER.replace("/cap/", f"{cap}/").replace("23334", str(port))
    check("the capture server source was re-pointed for the test", "/cap/" not in src and str(port) in src)
    (cap / "capsrv.py").write_text(src)
    (cap / "current").write_text("omp\n")
    srv = subprocess.Popen([sys.executable, str(cap / "capsrv.py"), "m", "262144"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        def post(body: dict) -> None:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            for _ in range(50):
                try:
                    urllib.request.urlopen(req, timeout=5).read()
                    return
                except OSError:
                    time.sleep(0.1)
            raise RuntimeError("capture server did not answer")
        tools = [{"type": "function", "function": {"name": "read", "parameters": {}}},
                 {"type": "function", "function": {"name": "bash", "parameters": {}}}]
        base = {"model": "m", "messages": [{"role": "system", "content": "You are a coding agent."},
                                           {"role": "user", "content": "task"}], "tools": tools}
        post(base)
        post({**base, "messages": [{"role": "system", "content": [{"type": "text", "text": "You are a coding agent."}]},
                                   {"role": "user", "content": "task"}]})
        post({**base, "messages": [{"role": "system", "content": "You are a coding agent. Rules from ~/.config/other-agent apply."},
                                   {"role": "user", "content": "task"}]})
        post({**base, "tools": tools + [{"type": "function", "function": {"name": "mcp_extra", "parameters": {}}}]})
        post({"model": "m", "messages": [{"role": "user", "content": "title?"}]})
    finally:
        srv.terminate()
        srv.wait(timeout=10)
    rows = [json.loads(line) for line in (cap / "requests.jsonl").read_text().splitlines()]
    shown = [r["body"].get("_shown") for r in rows]
    check("five requests captured, each with a digest", len(rows) == 5 and all(shown), str(len(rows)))
    check("digest names the tools", shown[0]["tool_names"] == ["bash", "read"] and rows[0]["body"]["tools_n"] == 2)
    check("the same prompt as a string or as text blocks digests the same", shown[0] == shown[1])
    check("a changed system prompt changes the digest", shown[2]["system_sha256"] != shown[0]["system_sha256"]
          and shown[2]["tools_sha256"] == shown[0]["tools_sha256"])
    check("an added tool changes the digest", shown[3]["tools_sha256"] != shown[0]["tools_sha256"]
          and shown[3]["system_sha256"] == shown[0]["system_sha256"] and "mcp_extra" in shown[3]["tool_names"])
    check("a request with neither is recorded as empty, not skipped", shown[4]["system_len"] == 0 and shown[4]["tool_names"] == [])
    check("full copies are written once, from the first request",
          (cap / "omp.system.txt").read_text() == "You are a coding agent."
          and json.loads((cap / "omp.tools.json").read_text()) == json.loads(json.dumps(tools, sort_keys=True)))
    check("the existing receipt fields are untouched", rows[0]["body"]["messages_n"] == 2 and rows[0]["body"]["user0"]["text"] == "task"
          and rows[0]["scaffold"] == "omp")


def test_real_stack(tmp: Path) -> None:
    print("the real vendored stack (skipped when the binaries are not in this tree)")
    spec = dr.bind_stack_spec("omp")
    missing = [f["src"].name for f in spec if not f["src"].is_file()]
    if missing:
        print(f"  skip: {missing} not present (vendor_omp.sh / vendor_rg.sh)")
        return
    root = tmp / "realstage"
    root.mkdir()
    stack, man = dr.ensure_bind_stack("omp", root=root)
    check("real omp + rg pass their pins and stage", (stack / "t0").is_file() and (stack / "t1").is_file())
    out = subprocess.run([str(stack / "t1"), "--version"], capture_output=True, text=True).stdout
    check("staged rg runs and is ripgrep 13.0.0", out.startswith("ripgrep 13.0.0"), out[:60])
    out = subprocess.run([str(stack / "t0"), "--version"], capture_output=True, text=True).stdout.strip()
    check("staged omp runs and reports the pinned version", out == f"omp/{dr.dockerfile_args()['OMP_VERSION']}", out[:60])


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="stackmode-test-") as t:
        tmp = Path(t)
        test_default_mode()
        test_vendor_pins()
        test_stage(tmp)
        test_run_cmd(tmp)
        test_cell_pin(tmp)
        test_base_image(tmp)
        test_cli_guards(tmp)
        test_janitor(tmp)
        test_inflight_audit(tmp)
        test_audit_digests(tmp)
        test_real_stack(tmp)
    print(f"\n{N - len(FAILS)}/{N} passed")
    for f in FAILS:
        print(f"FAIL {f}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
