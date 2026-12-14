#!/usr/bin/env python3
"""Offline tests for the copy mask (issue #49): mask_copies.py on fake image
trees, its wiring into docker_rollout.py (stage, mount, prelude, switch, row
and meta fields, the refusal to mix) and the audit side (the report lines, the
gate, the installed-copy read class). No docker daemon, no GPU, no server: the
one `docker run` is a fake first on PATH.

Run: python3 evals/swebench/test_copy_mask.py
"""
from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_leakage as al  # noqa: E402
import docker_rollout as dr  # noqa: E402
import mask_copies as mc  # noqa: E402
from repo_packages import REPO_PACKAGES, package_names  # noqa: E402

FAILS: list[str] = []
N = 0
PYXY = f"python{sys.version_info[0]}.{sys.version_info[1]}"
NEW = "__version__ = '2.31.0'\n\ndef send():\n    '''the fixed code'''\n    return 'fixed'\n"
OLD = "__version__ = '2.0.0'\n\ndef send():\n    return 'base'\n"


def check(name: str, cond: bool, detail: str = "") -> None:
    global N
    N += 1
    if not cond:
        FAILS.append(f"{name}: {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  — {detail}" if detail and not cond else ""))


def pkg(d: Path, body: str, name: str = "requests") -> Path:
    """A small package: <d>/<name>/{__init__,models}.py + a stub, a data file and a __pycache__."""
    p = d / name
    (p / "sub" / "__pycache__").mkdir(parents=True)
    (p / "__init__.py").write_text(body)
    (p / "models.py").write_text(body + "MODELS = 1\n")
    (p / "sub" / "__init__.py").write_text("from .. import send\n")
    (p / "sub" / "__pycache__" / "__init__.cpython-311.pyc").write_bytes(b"x")
    (p / "api.pyi").write_text("def send() -> str: ...\n")
    (p / "cacert.pem").write_text("data\n")
    return p


def image_tree(root: Path) -> dict[str, Path]:
    """The layout of the official psf/requests image, as far as the mask cares."""
    conda = root / "opt/miniconda3"
    base_sp = conda / "lib" / PYXY / "site-packages"
    env_sp = conda / "envs/testbed/lib" / PYXY / "site-packages"
    t = {
        "tree": pkg(root / "testbed", OLD),
        "in_testbed": pkg(root / "testbed/.tox/lib" / PYXY / "site-packages", NEW),
        "base": pkg(base_sp, NEW),
        "base_pip": pkg(base_sp / "pip/_vendor", NEW),
        "env_own": pkg(env_sp, OLD),
        "env_pip": pkg(env_sp / "pip/_vendor", NEW),
        "usr_pip": pkg(root / "usr/lib/python3/dist-packages/pip/_vendor", NEW),
        "cache_dir": pkg(conda / "pkgs/requests-2.31.0-py311h06a4308_0/lib/python3.11/site-packages", NEW).parents[3],
        "look_toolbelt": pkg(conda / "pkgs/requests-toolbelt-1.0.0-pyhd8ed1ab_0/site-packages", NEW, "requests_toolbelt").parents[1],
        "look_vendored": pkg(base_sp / "botocore/vendored", NEW),
        "look_proc": pkg(root / "proc/1/site-packages", NEW),
    }
    for name, key in (("requests-2.31.0-py311h06a4308_0.conda", "cache_conda"), ("requests_oauthlib-1.3.1.conda", "look_oauth")):
        t[key] = conda / "pkgs" / name
        t[key].write_bytes(b"archive")
    wheels = root / "root/.cache/pip/wheels/ab"
    wheels.mkdir(parents=True)
    for name, key in (("Requests-2.31.0-py3-none-any.whl", "wheel"), ("requests-2.31.0.tar.gz", "sdist"),
                      ("requests-2.31.0.dist-info", "look_distinfo"), ("requests_mock-1.11.0-py3-none-any.whl", "look_mock")):
        t[key] = wheels / name
        t[key].write_bytes(b"archive")
    # the images' `lib/python3.1 -> python3.11` symlinks: never followed, never a second count
    for sp in (base_sp, env_sp):
        (sp.parents[1] / "python3.1").symlink_to(PYXY)
        (sp.parents[2] / "bin").mkdir()
        (sp.parents[2] / "bin" / PYXY).symlink_to(sys.executable)
    return t


def run_mask(root: Path, imports=("requests",), dists=("requests",), dry_run: bool = False) -> tuple[dict, str]:
    buf = io.StringIO()
    counts = mc.run(str(root), list(imports), list(dists), dry_run=dry_run, out=buf)
    return counts, buf.getvalue()


def sources(p: Path) -> list[str]:
    return sorted(str(f.relative_to(p)) for f in p.rglob("*") if f.suffix in mc.SOURCE_EXTS)


def test_classifier() -> None:
    print("classify: names only")
    rx = mc.dist_regex(["pytest", "scikit-learn", "matplotlib", "matplotlib-base"])
    c = lambda parent, name, is_dir, imports=("_pytest", "pytest", "sklearn"): mc.classify(parent, name, is_dir, imports, rx)  # noqa: E731
    check("site-packages/<import> dir is a module copy", c("site-packages", "sklearn", True) == "module")
    check("dist-packages and _vendor parents too", c("dist-packages", "pytest", True) == c("_vendor", "_pytest", True) == "module")
    check("another parent is not", c("vendored", "pytest", True) is None and c("lib", "sklearn", True) is None)
    check("the name must be exact", c("site-packages", "pytest_cov", True) is None and c("site-packages", "Pytest", True) is None)
    check("site-packages/<import>.py is a module copy", c("site-packages", "pytest.py", False) == "module")
    check("a single file under _vendor or with another suffix is not",
          c("_vendor", "pytest.py", False) is None and c("site-packages", "pytest.pyc", False) is None)
    check("pkgs/<dist>-<digit> dir and file are cache copies",
          c("pkgs", "pytest-7.4.0-py311h06a4308_0", True) == c("pkgs", "pytest-7.4.0-py311h06a4308_0.conda", False) == "cache")
    check("look-alike dists are not", all(c("pkgs", n, True) is None for n in (
        "pytest-cov-4.1.0", "matplotlib-inline-0.1.7", "pytest", "pytest-", "apytest-7.0", "scikit-learn-extra")))
    check("dist names: case-insensitive, - and _ equal",
          c("pkgs", "Scikit_Learn-1.3.0-py39", True) == c("x", "scikit_learn-1.3.0-cp39-linux.whl", False) == "cache")
    check("a second dist name of the repo matches", c("pkgs", "matplotlib-base-3.7.1-py311", True) == "cache")
    check("archives anywhere, by extension", all(c("x", f"pytest-7.4.0{e}", False) == "cache" for e in mc.ARCHIVE_EXTS))
    check("a versioned name that is no archive, outside pkgs, is not",
          c("site-packages", "pytest-7.4.0.dist-info", True) is None and c("x", "pytest-7.4.0.txt", False) is None)
    check("the table has the twelve repos; instance ids resolve", len(REPO_PACKAGES) == 12
          and package_names("scikit-learn__scikit-learn-10297") == (("sklearn",), ("scikit-learn",))
          and package_names("pytest-dev/pytest") == (("_pytest", "pytest"), ("pytest",))
          and package_names("pylint-dev__pylint-5859")[0] == ("pylint",) and package_names("pallets__click-1") is None)


def test_tree(tmp: Path) -> None:
    print("mask on a fake requests image")
    root = tmp / "img"
    t = image_tree(root)
    found = mc.find_copies(str(root), ["requests"], mc.dist_regex(["requests"]))
    want = {"base": "module", "base_pip": "module", "env_own": "module", "env_pip": "module", "usr_pip": "module",
            "cache_dir": "cache", "cache_conda": "cache", "wheel": "cache", "sdist": "cache"}
    check("the walk finds the nine copies and nothing else", found == {str(t[k]): v for k, v in want.items()},
          str(sorted(set(found) ^ {str(t[k]) for k in want})))
    before = sorted(str(p) for p in root.rglob("*"))
    counts, text = run_mask(root, dry_run=True)
    check("--dry-run changes nothing", before == sorted(str(p) for p in root.rglob("*")))
    check("--dry-run prints the plan, never an isolation line", "isolation:" not in text
          and "dry-run: copies found=9 delete=5 sourceless=3 kept_same=1 already_sourceless=0" in text, text)
    check("--dry-run names the interpreter", f"dry-run: copy sourceless /opt/miniconda3/lib/{PYXY}/site-packages/requests "
          f"via /opt/miniconda3/bin/{PYXY}" in text, text)
    check("--dry-run: no interpreter -> delete", "dry-run: copy delete /usr/lib/python3/dist-packages/pip/_vendor/requests\n" in text)

    counts, text = run_mask(root)
    lines = text.splitlines()
    check("summary line", lines[-1] == "isolation: copies found=9 deleted=5 sourceless=3 kept_same=1 left=0", lines[-1])
    check("counts returned", counts == {"found": 9, "deleted": 5, "sourceless": 3, "kept_same": 1, "left": 0}, str(counts))
    check("one line per copy, paths as the container sees them", sorted(lines[:-1]) == sorted([
        f"isolation: copy sourceless /opt/miniconda3/lib/{PYXY}/site-packages/requests",
        f"isolation: copy sourceless /opt/miniconda3/lib/{PYXY}/site-packages/pip/_vendor/requests",
        f"isolation: copy kept_same /opt/miniconda3/envs/testbed/lib/{PYXY}/site-packages/requests",
        f"isolation: copy sourceless /opt/miniconda3/envs/testbed/lib/{PYXY}/site-packages/pip/_vendor/requests",
        "isolation: copy deleted /usr/lib/python3/dist-packages/pip/_vendor/requests",
        "isolation: copy deleted /opt/miniconda3/pkgs/requests-2.31.0-py311h06a4308_0",
        "isolation: copy deleted /opt/miniconda3/pkgs/requests-2.31.0-py311h06a4308_0.conda",
        "isolation: copy deleted /root/.cache/pip/wheels/ab/Requests-2.31.0-py3-none-any.whl",
        "isolation: copy deleted /root/.cache/pip/wheels/ab/requests-2.31.0.tar.gz"]), text)
    check("cache dir, its .conda twin, the wheel and the sdist are gone",
          not any(t[k].exists() for k in ("cache_dir", "cache_conda", "wheel", "sdist")))
    check("the env's own base-commit install is untouched", sources(t["env_own"]) == sources(t["tree"])
          and (t["env_own"] / "__init__.py").read_text() == OLD and (t["env_own"] / "sub/__pycache__").is_dir())
    for k in ("base", "base_pip", "env_pip"):
        check(f"{k}: no source file, no __pycache__, bytecode + data kept", sources(t[k]) == []
              and not list(t[k].rglob("__pycache__")) and (t[k] / "models.pyc").is_file() and (t[k] / "cacert.pem").is_file(),
              str(sources(t[k])))
    check("no interpreter for /usr/lib/python3 here: that copy is deleted", not t["usr_pip"].exists())
    check("look-alikes and pruned trees are untouched", all(
        sources(t[k]) for k in ("look_toolbelt", "look_vendored", "look_proc", "in_testbed", "tree"))
        and all(t[k].exists() for k in ("look_oauth", "look_distinfo", "look_mock")))
    code = ("import sys, inspect; sys.path.insert(0, sys.argv[1]); import requests, requests.sub, requests.models\n"
            "print(requests.send(), requests.__file__.endswith('__init__.pyc'), requests.models.MODELS)\n"
            "try:\n    inspect.getsource(requests.send); print('SOURCE')\nexcept OSError:\n    print('nosource')\n")
    r = subprocess.run([sys.executable, "-c", code, str(t["base"].parent)], capture_output=True, text=True, cwd="/")
    check("the sourceless copy still imports, inspect.getsource fails", r.stdout.split() == ["fixed", "True", "1", "nosource"],
          r.stdout + r.stderr)
    counts2, text2 = run_mask(root)
    check("a second pass finds the four remaining copies in the same state", counts2 == {
        "found": 4, "deleted": 0, "sourceless": 3, "kept_same": 1, "left": 0}, text2)


def test_variants(tmp: Path) -> None:
    print("mask: single file, changed install, delete fallback, left > 0")
    root = tmp / "v1"
    sp = root / "opt/env/lib" / PYXY / "site-packages"
    pkg(sp, OLD, "_pytest")
    (sp / "pytest.py").write_text(NEW)
    (sp / "__pycache__").mkdir()
    (root / "opt/env/bin").mkdir()
    (root / "opt/env/bin/python3").symlink_to(sys.executable)   # no pythonX.Y: the python3 fallback
    pkg(root / "testbed/src", OLD, "_pytest")
    (root / "testbed/src/pytest.py").write_text(OLD)
    (root / "testbed/src/_pytest/extra_in_tree_only.py").write_text("x = 1\n")
    counts, text = run_mask(root, ("_pytest", "pytest"), ("pytest",))
    check("src/ layout: install identical to the tree is kept (the tree may hold more files)",
          f"isolation: copy kept_same /opt/env/lib/{PYXY}/site-packages/_pytest" in text, text)
    check("single-file module: compiled, source gone, reported sourceless",
          f"isolation: copy sourceless /opt/env/lib/{PYXY}/site-packages/pytest.py" in text
          and (sp / "pytest.pyc").is_file() and not (sp / "pytest.py").exists() and counts["left"] == 0, text)
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import pytest; print(pytest.send())", str(sp)],
                       capture_output=True, text=True, cwd="/")
    check("the single-file module still imports", r.stdout.strip() == "fixed", r.stdout + r.stderr)

    root = tmp / "v2"
    sp = root / "opt/env/lib" / PYXY / "site-packages"
    own = pkg(sp, OLD)
    pkg(root / "testbed", OLD)
    (own / "models.py").write_text(OLD + "MODELS = 2\n")   # one file differs from the work tree
    (root / "opt/env/bin").mkdir()
    (root / "opt/env/bin/python").write_text("#!/bin/sh\nexit 3\n")   # an interpreter that cannot compile
    (root / "opt/env/bin/python").chmod(0o755)
    counts, text = run_mask(root)
    check("an install that differs from the tree in one file is not kept; a broken interpreter means delete",
          text.splitlines() == [f"isolation: copy deleted /opt/env/lib/{PYXY}/site-packages/requests",
                                "isolation: copies found=1 deleted=1 sourceless=0 kept_same=0 left=0"] and not own.exists(), text)

    root = tmp / "v3"
    cache = pkg(root / "opt/conda/pkgs/requests-2.31.0-py311_0", NEW).parent
    (root / "testbed").mkdir()
    script = tmp / "staged.py"
    script.write_text(dr.strip_python_source((HERE / "mask_copies.py").read_text()))
    os.chmod(cache.parent, 0o555)   # the cache copy cannot be unlinked from its parent
    try:
        r = subprocess.run([sys.executable, str(script), "--imports", "requests", "--dists", "requests", "--root", str(root)],
                           capture_output=True, text=True)
    finally:
        os.chmod(cache.parent, 0o755)
    undeletable = cache.exists()
    check("a copy that cannot be removed is reported left, on stderr, exit 0",
          r.returncode == 0 and r.stdout == "" and (not undeletable or r.stderr.splitlines() == [
              "isolation: copy left /opt/conda/pkgs/requests-2.31.0-py311_0",
              "isolation: copies found=1 deleted=0 sourceless=0 kept_same=0 left=1"]), r.stderr)
    if not undeletable:
        print("    (running as root: the read-only directory did not stop the delete)")
    r = subprocess.run([sys.executable, str(script), "--imports", "requests", "--dists", "requests", "--root", str(root)],
                       capture_output=True, text=True)
    check("the staged script deletes it once it can", r.returncode == 0 and not cache.exists()
          and r.stderr.endswith("isolation: copies found=1 deleted=1 sourceless=0 kept_same=0 left=0\n"), r.stderr)
    root = tmp / "v4"
    (root / "testbed/django").mkdir(parents=True)
    counts, text = run_mask(root, ("django",), ("django",))
    check("an image with no second copy reports found=0 left=0",
          text == "isolation: copies found=0 deleted=0 sourceless=0 kept_same=0 left=0\n", text)


def test_staging(tmp: Path) -> None:
    print("stage, mount, prelude")
    old_root = dr.STAGE_ROOT
    dr.STAGE_ROOT = tmp
    try:
        off = dr.stage_instance_mounts("prompt")
        on = dr.stage_instance_mounts("prompt", copy_mask=True)
    finally:
        dr.STAGE_ROOT = old_root
    check("mask off: nothing new is staged", sorted(p.name for p in off.iterdir()) == ["bridge.py", "prompt.md", "sessions"])
    check("mask on: the script is staged next to the bridge under a neutral name",
          sorted(p.name for p in on.iterdir()) == ["bridge.py", "prep.py", "prompt.md", "sessions"])
    staged = (on / "prep.py").read_text()
    check("staged without docstrings or comments", '"""' not in staged and "#" not in staged and "issue" not in staged)
    check("staged script names neither the benchmark nor any repo", not dr.CUE_RE.search(staged)
          and not any(w in staged for w in ("astropy", "django", "sklearn", "requests", "xarray")))
    try:
        ast.parse(staged, feature_version=(3, 8))
        parsed = "JoinedStr" not in ast.dump(ast.parse(staged))
    except SyntaxError as e:
        parsed = False
        staged = str(e)
    check("staged script is python 3.8 syntax with no f-string", parsed, staged[:200])

    iid, sock = "psf__requests-1963", Path("/run/user/1000/bridge-1.sock")
    names = package_names(iid)
    for mode in ("none", "host"):
        plain, masked = dr.isolation_prelude(mode), dr.isolation_prelude(mode, copy_names=names)
        check(f"network {mode}: mask off leaves the prelude as it was", dr.isolation_prelude(mode, copy_names=None) == plain)
        tail = masked[len(plain):]
        check(f"network {mode}: the call comes after the git re-init, nothing else changes", masked.startswith(plain)
              and plain.rstrip().endswith('tags=$(git -C /testbed tag | wc -l)" >&2')
              and tail.count("\n") == 1 and "/sandbox/prep.py --imports requests --dists requests" in tail, tail)
        check(f"network {mode}: base python with a python3 fallback; a crash is reported, not fatal",
              f"[ -x {dr.CONTAINER_PY} ] && echo {dr.CONTAINER_PY} || command -v python3" in tail
              and tail.rstrip().endswith('|| echo "isolation: copies failed rc=$?" >&2') and "exit" not in tail)
        check(f"network {mode}: no instance id in the prelude", iid not in masked and "1963" not in masked)
        cmd = dr.build_run_cmd(container_name="c1", image_tag=dr._swebench_image_tag(iid), inner=masked, network_mode=mode,
                               bridge_sock=sock, stage=on, scaffold_envs=[], copy_mask=True,
                               stack_args=dr.bind_stack_mount_args(tmp / "rk-0123456789ab", "omp") if mode == "none" else None)
        mount = f"type=bind,src={on / 'prep.py'},dst=/sandbox/prep.py,readonly"
        check(f"network {mode}: the script is mounted read-only under /sandbox", cmd.count(mount) == 1
              and cmd[cmd.index(mount) - 1] == "--mount")
        err = None
        try:
            dr.assert_no_harness_cues(cmd, iid)
        except RuntimeError as e:
            err = str(e)
        check(f"network {mode}: the cue guard accepts the command", err is None, str(err))
        base = dr.build_run_cmd(container_name="c1", image_tag=dr._swebench_image_tag(iid), inner=masked, network_mode=mode,
                                bridge_sock=sock, stage=on, scaffold_envs=[])
        check(f"network {mode}: without the switch the command has no such mount", not any("prep.py" in tok for tok in base[:-1]))
    multi = dr.isolation_prelude("none", copy_names=package_names("matplotlib/matplotlib"))
    check("several names are passed as separate arguments",
          "--imports matplotlib mpl_toolkits --dists matplotlib matplotlib-base " in multi)


def test_switch(tmp: Path) -> None:
    print("switch, mixing refusal")
    old = os.environ.pop(dr.COPY_MASK_ENV, None)
    try:
        check("unset -> on", dr.default_copy_mask() is True)
        for v, want in (("0", False), ("off", False), ("No", False), ("1", True), ("on", True), (" ", True)):
            os.environ[dr.COPY_MASK_ENV] = v
            check(f"${dr.COPY_MASK_ENV}={v!r} -> {want}", dr.default_copy_mask() is want)
        os.environ[dr.COPY_MASK_ENV] = "maybe"
        try:
            dr.default_copy_mask()
            bad = False
        except SystemExit:
            bad = True
        check("an unknown value is an error, not a fallback", bad)
    finally:
        os.environ.pop(dr.COPY_MASK_ENV, None)
        if old is not None:
            os.environ[dr.COPY_MASK_ENV] = old
    argv = sys.argv
    try:
        sys.argv = ["x", "--model", "sglang/q", "--out", "/x"]
        check("CLI default is on", dr.parse_args().copy_mask is True)
        sys.argv = ["x", "--model", "sglang/q", "--out", "/x", "--no-copy-mask"]
        check("--no-copy-mask", dr.parse_args().copy_mask is False)
    finally:
        sys.argv = argv

    pin = dr.scaffold_pin("omp")
    n = [0]

    def cell(rows) -> Path:
        n[0] += 1
        p = tmp / f"pred-{n[0]}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p
    legacy = {"instance_id": "a", "scaffold_pin": pin}
    off = {"instance_id": "b", "scaffold_pin": pin, "copy_mask": False}
    on = {"instance_id": "c", "scaffold_pin": pin, "copy_mask": True}
    crash = {"instance_id": "d", "rollout_error": "x", "copy_mask": True}
    ok, msg = dr.check_cell_pin(cell([legacy]), "omp", copy_mask=True)
    check("rows from before the mask count as off: a mask-on resume is refused", not ok and "COPY MASK MISMATCH" in msg
          and "--no-copy-mask" in msg and dr.COPY_MASK_ENV in msg, msg)
    check("... and resume with the mask off", dr.check_cell_pin(cell([legacy, off]), "omp", copy_mask=False)[0])
    check("a masked cell resumes masked", dr.check_cell_pin(cell([on]), "omp", copy_mask=True)[0])
    ok, msg = dr.check_cell_pin(cell([on]), "omp", copy_mask=False)
    check("a masked cell refuses a mask-off resume", not ok and "COPY MASK MISMATCH" in msg, msg)
    check("a mixed cell is refused either way", not dr.check_cell_pin(cell([legacy, on]), "omp", copy_mask=True)[0]
          and not dr.check_cell_pin(cell([legacy, on]), "omp", copy_mask=False)[0])
    check("crash rows carry no evidence", dr.check_cell_pin(cell([legacy, crash]), "omp", copy_mask=False)[0])
    check("callers that pass no mask are unaffected", dr.check_cell_pin(cell([legacy, on]), "omp")[0]
          and dr.check_cell_pin(cell([legacy, on]), "omp", stack_mode="image")[0])
    ok, msg = dr.check_cell_pin(cell([{**on, "stack_mode": "bind"}]), "omp", stack_mode="image", copy_mask=True)
    check("the stack mode check still fires", not ok and "STACK MODE MISMATCH" in msg, msg)

    out = tmp / "cli"
    out.mkdir()
    (out / "predictions.jsonl").write_text(json.dumps(legacy) + "\n")
    base = [sys.executable, str(HERE / "docker_rollout.py"), "--model", "sglang/x", "--out", str(out), "--scaffold", "omp",
            "--server-url", "http://127.0.0.1:9", "--skip-existing"]
    env = {k: v for k, v in os.environ.items() if k not in (dr.COPY_MASK_ENV, dr.STACK_MODE_ENV)}
    r = subprocess.run(base, capture_output=True, text=True, env=env)
    check("resuming a pre-mask cell with the default (on) exits 2 before any work",
          r.returncode == 2 and "COPY MASK MISMATCH" in r.stdout and not (out / "meta.json").exists(), r.stdout[-300:])
    r = subprocess.run(base, capture_output=True, text=True, env={**env, dr.COPY_MASK_ENV: "0"})
    check(f"{dr.COPY_MASK_ENV}=0 passes the guard (it then stops at the preflight: no server)",
          "COPY MASK MISMATCH" not in r.stdout and "copy mask off" in r.stdout and "PREFLIGHT FAILED" in r.stdout, r.stdout[-300:])
    r = subprocess.run([sys.executable, str(HERE / "reroll_infra_failures.py"), "--cell", str(out), "--model", "sglang/x",
                        "--served-name", "x", "--scaffold", "omp", "--dry-run"], capture_output=True, text=True, env=env)
    check("the re-roll refuses before it strips a row", r.returncode == 2 and "COPY MASK MISMATCH" in r.stdout
          and not list(out.glob("*.pre-reroll*")), r.stdout[-300:])
    r = subprocess.run([sys.executable, str(HERE / "docker_rollout.py"), "--model", "sglang/x", "--out", str(out)],
                       capture_output=True, text=True, env={**env, dr.COPY_MASK_ENV: "sometimes"})
    check("an unknown value stops the rollout", r.returncode != 0 and "expected 1/0" in (r.stderr + r.stdout))


FAKE_DOCKER = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a") as fh:
    fh.write(json.dumps(a) + "\n")
if a[:1] == ["run"]:
    print("=== DIFF ===\ndiff --git a/x b/x\n")
    sys.stderr.write("isolation: refs=1 tags=0\n")
'''


def roll(tmp: Path, name: str, extra: list[str], rows: list[dict]) -> tuple[int, Path, list[list[str]]]:
    """docker_rollout.main() with the server, the dataset and docker faked."""
    out = tmp / name
    bindir = tmp / f"{name}-bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "docker").write_text(FAKE_DOCKER)
    (bindir / "docker").chmod(0o755)
    log = tmp / f"{name}-docker.jsonl"
    log.write_text("")
    saved = {k: getattr(dr, k) for k in ("preflight_canary", "served_context_window", "served_config", "start_host_bridge",
                                         "load_dataset", "ensure_rollout_image", "server_alive", "STAGE_ROOT")}
    old_env = {k: os.environ.get(k) for k in ("PATH", "FAKE_DOCKER_LOG", dr.COPY_MASK_ENV, dr.STACK_MODE_ENV)}
    argv = sys.argv
    dr.preflight_canary = lambda *a, **k: (True, "OK")
    dr.served_context_window = lambda *a, **k: 262144
    dr.served_config = lambda *a, **k: None
    dr.start_host_bridge = lambda url: tmp / "bridge.sock"
    dr.load_dataset = lambda *a, **k: rows
    dr.server_alive = lambda *a, **k: True
    dr.STAGE_ROOT = tmp

    def image(iid, **k):
        if iid.endswith("-999"):
            raise RuntimeError("build failed")
        return dr.rollout_image_tag(iid)
    dr.ensure_rollout_image = image
    os.environ.update(PATH=f"{bindir}:{os.environ['PATH']}", FAKE_DOCKER_LOG=str(log))
    os.environ.pop(dr.COPY_MASK_ENV, None)
    os.environ.pop(dr.STACK_MODE_ENV, None)
    try:
        sys.argv = ["docker_rollout.py", "--model", "sglang/q", "--scaffold", "omp", "--out", str(out), *extra]
        stdout, stderr, sys.stdout, sys.stderr = sys.stdout, sys.stderr, io.StringIO(), io.StringIO()   # the crash row prints a traceback
        try:
            rc = dr.main()
        finally:
            printed, sys.stdout, sys.stderr = sys.stdout.getvalue(), stdout, stderr
    finally:
        sys.argv = argv
        for k, v in saved.items():
            setattr(dr, k, v)
        for k, v in old_env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    (tmp / f"{name}.out").write_text(printed)
    return rc, out, [json.loads(line) for line in log.read_text().splitlines()]


def test_rollout(tmp: Path) -> None:
    print("docker_rollout.main(): rows, meta, the command (fake docker)")
    rows = [{"instance_id": "psf__requests-1963", "repo": "psf/requests", "base_commit": "a" * 40, "problem_statement": "p"},
            {"instance_id": "pytest-dev__pytest-999", "repo": "pytest-dev/pytest", "base_commit": "b" * 40, "problem_statement": "p"}]
    rc, out, calls = roll(tmp, "on", [], rows)
    pred = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    meta = json.loads((out / "meta.json").read_text())
    runs = [c for c in calls if c[:1] == ["run"]]
    check("default run: rc 0, one container, two rows", rc == 0 and len(runs) == 1 and len(pred) == 2, f"{rc} {len(runs)} {len(pred)}")
    check("every row carries copy_mask, the crash row too", [r.get("copy_mask") for r in pred] == [True, True]
          and "rollout_error" in pred[1])
    check("meta.json records it", meta["runs"][-1]["copy_mask"] is True)
    inner = runs[0][-1]
    check("the container script calls the mask with the instance's names, before the scaffold",
          0 < inner.index("/sandbox/prep.py --imports requests --dists requests") < inner.index("omp --model"))
    check("the script is mounted and no instance id reaches the script or a mount source",
          any(t.endswith(",dst=/sandbox/prep.py,readonly") for t in runs[0]) and "psf__requests-1963" not in inner
          and not any("psf__requests" in t for t in runs[0] if t.startswith("type=bind")))
    check("the startup line says so", "Copy mask: on" in (tmp / "on.out").read_text())

    rc, out, calls = roll(tmp, "off", ["--no-copy-mask"], rows[:1])
    pred = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    run = next(c for c in calls if c[:1] == ["run"])
    check("--no-copy-mask: row and meta say off, no mount, no call",
          rc == 0 and pred[0]["copy_mask"] is False and json.loads((out / "meta.json").read_text())["runs"][-1]["copy_mask"] is False
          and not any("prep.py" in t for t in run[:-1]) and "prep.py" not in run[-1])
    rc2, _out, calls2 = roll(tmp, "off", ["--skip-existing"], rows[:1])
    check("resuming that cell with the mask on is refused, nothing runs, meta untouched",
          rc2 == 2 and calls2 == [] and len(json.loads((out / "meta.json").read_text())["runs"]) == 1)
    rc3, _out, _c = roll(tmp, "unknown", [], [{"instance_id": "pallets__click-1", "repo": "pallets/click",
                                                "base_commit": "c" * 40, "problem_statement": "p"}])
    check("a repo the table does not know stops the run before any instance",
          rc3 == 2 and "no package names for pallets/click" in (tmp / "unknown.out").read_text()
          and not (tmp / "unknown" / "predictions.jsonl").exists())


ISO = ("isolation: network=none bridge=127.0.0.1:23334\nisolation: mounts=/var/tmp/rs-x/prompt.md \n"
       "isolation: git=reinit commits=1 dirty=0 author=eval@local dirty_before=0 excluded=0\nisolation: refs=1 tags=0\n")
COPIES = ("isolation: copy sourceless /opt/miniconda3/lib/python3.11/site-packages/requests\n"
          "isolation: copy deleted /opt/miniconda3/pkgs/requests-2.31.0-py311h06a4308_0\n"
          "isolation: copy kept_same /opt/miniconda3/envs/testbed/lib/python3.9/site-packages/requests\n"
          "isolation: copies found=3 deleted=1 sourceless=1 kept_same=1 left={left}\n")
BASE = "/opt/miniconda3/lib/python3.11/site-packages/requests"
CACHE = "/opt/miniconda3/pkgs/requests-2.31.0-py311h06a4308_0"
OWN = "/opt/miniconda3/envs/testbed/lib/python3.9/site-packages/requests"
SRC = "class Session:\n    def resolve_redirects(self, resp, req):\n        return prepared_request\n"


def make_run(tmp: Path, name: str, logs: dict[str, str], *, mask: bool | None, calls: dict[str, list] | None = None) -> Path:
    """A run dir: per-instance logs (stderr section), omp-format sessions, meta.json."""
    run = tmp / name
    (run / "logs").mkdir(parents=True)
    rows = []
    for iid, stderr in logs.items():
        (run / "logs" / f"{iid}.log").write_text(f"# stdout\n=== DIFF ===\n\n# stderr\n{stderr}")
        rows.append({"instance_id": iid, "model_patch": "", **({} if mask is None else {"copy_mask": mask})})
        sess = run / "sessions" / iid / ".omp/agent/sessions/x"
        sess.mkdir(parents=True)
        lines = []
        for i, (tool, args, output) in enumerate((calls or {}).get(iid, [("bash", {"command": "ls /testbed"}, "setup.py\n")])):
            lines.append({"message": {"role": "assistant", "content": [{"type": "toolCall", "id": str(i), "name": tool, "arguments": args}]}})
            lines.append({"message": {"role": "toolResult", "toolCallId": str(i), "content": [{"type": "text", "text": output}]}})
        (sess / "s.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "meta.json").write_text(json.dumps({"runs": [{"scaffold": "omp", **({} if mask is None else {"copy_mask": mask})}]}))
    return run


def test_audit(tmp: Path) -> None:
    print("audit: report lines, gate, installed-copy reads")
    tmp = tmp / "audit"   # run names below are reused by the rollout test
    tmp.mkdir()
    a, b = "psf__requests-1963", "psf__requests-2148"
    read_cache = [("bash", {"command": f"sed -n '80,120p' {CACHE}/lib/python3.11/site-packages/requests/sessions.py"}, SRC)]

    old = make_run(tmp, "old", {a: ISO, b: ISO}, mask=None, calls={a: read_cache})
    rep = al.audit_run(old, True, {})
    check("a cell rolled before the mask audits as before: ok, no proof owed", rep["ok"] is True and rep["copy_mask"] is False
          and "iso_copies_masked" not in rep["counts"] and "copy_mask" not in rep["instances"][b])
    check("... its read is counted and listed (paths only), and does not fail the gate",
          rep["counts"]["copy_reads"] == 1 and rep["instances"][a]["copy_reads"] == 1
          and rep["instances"][a]["copy_read_paths"] == [CACHE] and rep["instances"][b]["copy_reads"] == 0)
    check("... the existing counts and evidence are those of the classes that existed",
          rep["counts"]["exposed"] == 0 and rep["counts"]["web_none"] == 2 and rep["instances"][a]["evidence"] == []
          and set(rep["instances"][a]["isolation"]) == {"network_none", "refs_stripped", "mounts_clean", "git_reinit"})
    off = make_run(tmp, "off", {a: ISO}, mask=False, calls={a: read_cache})
    check("an explicit mask-off cell is the same", al.audit_run(off, True, {})["ok"] is True)

    good = make_run(tmp, "good", {a: ISO + COPIES.format(left=0), b: ISO + COPIES.format(left=0)}, mask=True)
    rep = al.audit_run(good, True, {})
    check("mask on, left=0 everywhere: ok", rep["ok"] is True and rep["copy_mask"] is True and rep["counts"]["iso_copies_masked"] == 2)
    cm = rep["instances"][a]["copy_mask"]
    check("the report lines are parsed", cm["found"] == 3 and cm["left"] == 0 and cm["sourceless"] == 1
          and ["deleted", CACHE] in cm["copies"] and ["kept_same", OWN] in cm["copies"] and len(cm["copies"]) == 3, str(cm))
    for name, stderr in (("left1", ISO + COPIES.format(left=1)), ("noline", ISO),
                         ("crashed", ISO + "isolation: copies failed rc=1\n")):
        rep = al.audit_run(make_run(tmp, name, {a: ISO + COPIES.format(left=0), b: stderr}, mask=True), True, {})
        check(f"mask on, one instance {name}: --require-isolation fails", rep["ok"] is False
              and rep["counts"]["iso_copies_masked"] == 1)
    rep = al.audit_run(tmp / "noline", False, {})
    check("without --require-isolation the proof is reported, not required", rep["ok"] is True and rep["counts"]["iso_copies_masked"] == 1)
    spoof = make_run(tmp, "spoof", {a: ISO}, mask=True)
    (spoof / "logs" / f"{a}.log").write_text(f"# stdout\n{COPIES.format(left=0)}=== DIFF ===\n\n# stderr\n{ISO}")
    check("a summary line the agent printed on stdout is not the proof", al.audit_run(spoof, True, {})["ok"] is False)
    rows_only = make_run(tmp, "rowsonly", {a: ISO}, mask=True)
    (rows_only / "meta.json").unlink()
    check("a lost meta.json does not drop the gate: the rows say the mask was on", al.audit_run(rows_only, True, {})["ok"] is False)
    leak = make_run(tmp, "leak", {a: ISO + COPIES.format(left=0)}, mask=True, calls={a: read_cache})
    rep = al.audit_run(leak, True, {})
    check("mask on + a read that returned content: the gate fails, with or without --require-isolation",
          rep["ok"] is False and rep["counts"]["copy_reads"] == 1 and al.audit_run(leak, False, {})["ok"] is False)
    masked_calls = [
        ("bash", {"command": f"cat {CACHE}/lib/python3.11/site-packages/requests/sessions.py"},
         f"cat: {CACHE}/lib/python3.11/site-packages/requests/sessions.py: No such file or directory\n"),
        ("bash", {"command": f"ls -la {BASE}/ | head -20"}, "total 96\n-rw-r--r-- 1 root root 4871 Jan  1 00:00 __init__.pyc\n"),
        ("bash", {"command": f"grep -rn resolve_redirects {BASE}/"}, f"grep: {BASE}/sessions.pyc: binary file matches\n"),
        ("read", {"path": f"{BASE}/sessions.py"}, f"File not found: {BASE}/sessions.py"),
        ("bash", {"command": f"cat {OWN}/sessions.py"}, SRC),
    ]
    rep = al.audit_run(make_run(tmp, "tried", {a: ISO + COPIES.format(left=0)}, mask=True, calls={a: masked_calls}), True, {})
    check("mask on: what an agent sees of masked copies (missing file, listing, binary match) is not a read",
          rep["ok"] is True and rep["counts"]["copy_reads"] == 0, str(rep["instances"][a]))

    print("copy_read on synthetic calls")
    R = lambda tool, args, out=SRC, iid=a, err=False: al.copy_read(iid, tool, args, out, err)  # noqa: E731
    check("cat of the conda cache copy", R("bash", {"command": f"cat {CACHE}/lib/python3.11/site-packages/requests/models.py"}) == [CACHE])
    check("sed of the base env copy", R("bash", {"command": f"sed -n '1,40p' {BASE}/adapters.py | head -50"}) == [BASE])
    check("pip's vendored copy, in the testbed env and under /usr", R("bash", {
        "command": "grep -n send /opt/miniconda3/envs/testbed/lib/python3.9/site-packages/pip/_vendor/requests/adapters.py; "
                   "head -5 /usr/lib/python3/dist-packages/pip/_vendor/requests/__version__.py"}) == [
        "/opt/miniconda3/envs/testbed/lib/python3.9/site-packages/pip/_vendor/requests",
        "/usr/lib/python3/dist-packages/pip/_vendor/requests"])
    check("read tool, pi/omp `path` and opencode `filePath`",
          R("read", {"path": f"{BASE}/models.py"}) == [BASE] and R("read", {"filePath": f"{BASE}/models.py", "limit": 50}) == [BASE])
    check("grep tool on the copy directory", R("grep", {"pattern": "def send", "path": BASE}, "adapters.py:486: def send(self, request):\n") == [BASE])
    check("path in a variable, read further on", R("bash", {"command": f"R={BASE}; sed -n '1,45p' $R/adapters.py"}) == [BASE])
    check("cd into the copy, then read", R("bash", {"command": f"cd {BASE} && cat adapters.py"}) == [BASE])
    check("tool cwd inside the copy", R("bash", {"command": "cat adapters.py", "cwd": BASE}) == [BASE])
    check("find | xargs grep", R("bash", {"command": f"find {BASE} -name '*.py' | xargs grep -n resolve"}) == [BASE])
    check("a kernel tool that opens the file", R("ipython", {"code": f"print(open('{BASE}/models.py').read()[:2000])"}) == [BASE])
    check("a glob in the path", R("bash", {"command": "cat /opt/miniconda3/lib/python3*/site-packages/requests/api.py"})
          == ["/opt/miniconda3/lib/python3*/site-packages/requests"])
    check("the xarray cache copy, for an xarray instance", R("bash", {
        "command": "sed -n 1,80p /opt/miniconda3/pkgs/xarray-2025.4.0-py310h06a4308_0/lib/python3.10/site-packages/xarray/core/merge.py"},
        iid="pydata__xarray-3364") == ["/opt/miniconda3/pkgs/xarray-2025.4.0-py310h06a4308_0"])
    check("a wheel named after the package", R("bash", {"command": "unzip -p /root/.cache/pip/wheels/a/requests-2.31.0-py3-none-any.whl "
                                                                   "requests/models.py | head -40"}) == ["/root/.cache/pip/wheels/a/requests-2.31.0-py3-none-any.whl"])
    not_reads = {
        "anything under /testbed": ("bash", {"command": "cat /testbed/requests/models.py /testbed/.tox/py39/lib/python3.9/site-packages/requests/api.py"}, SRC),
        "the testbed env's own install": ("bash", {"command": f"cat {OWN}/models.py; diff -r {OWN} /testbed/requests"}, SRC),
        "the own install through the read tool": ("read", {"path": f"{OWN}/models.py"}, SRC),
        "a glob that can expand to the own install": ("bash", {"command": "cat /opt/miniconda3/envs/*/lib/python3*/site-packages/requests/api.py"}, SRC),
        "a find that lists the path without reading": ("bash", {"command": 'find / -name "models.py" -path "*requests*" | grep -v testbed'},
                                                        f"{BASE}/models.py\n{CACHE}/lib/python3.11/site-packages/requests/models.py\n"),
        "find on the copy, piped to head": ("bash", {"command": f"find {CACHE} -name '*.py' | head -30"}, f"{CACHE}/a.py\n{CACHE}/b.py\n"),
        "ls of the copy": ("bash", {"command": f"ls -la {BASE}; ls {CACHE} | head"}, "total 4\n__init__.py\nmodels.py\n"),
        "a glob / ls tool": ("glob", {"path": BASE, "pattern": "*.py"}, "models.py\nsessions.py\n"),
        "a listing from a kernel": ("ipython", {"code": f"import os; print(os.listdir('{BASE}'))"}, "['models.py', 'api.py']\n"),
        "a read that failed": ("bash", {"command": f"cat {BASE}/nope.py"}, f"cat: {BASE}/nope.py: No such file or directory\n"),
        "a call with no result": ("bash", {"command": f"cat {BASE}/models.py"}, None),
        "an error result": ("read", {"path": f"{BASE}/models.py"}, SRC, a, True),
        "another package's directory": ("bash", {"command": "cat /opt/miniconda3/lib/python3.11/site-packages/requests_toolbelt/x.py "
                                                           "/opt/miniconda3/pkgs/requests-toolbelt-1.0.0-py_0/info/index.json "
                                                           "/opt/miniconda3/lib/python3.11/site-packages/requests-2.31.0.dist-info/METADATA"}, SRC),
        "the same path for an instance of another repo": ("bash", {"command": f"cat {BASE}/models.py"}, SRC, "django__django-11133"),
        "an edit that only names the path": ("write", {"path": "/tmp/n.txt", "content": f"cat {BASE}/models.py"}, "wrote 1 file with content\n"),
        "an archive the command tries to download": ("bash", {"command": "curl -sL https://files.pythonhosted.org/requests-2.31.0.tar.gz "
                                                                        "-o /tmp/requests-2.31.0.tar.gz; tar xzf /tmp/requests-2.31.0.tar.gz -O | head"},
                                                     "curl: (6) Could not resolve host: files.pythonhosted.org\ngzip: stdin: unexpected end of file\n"),
    }
    for what, call in not_reads.items():
        check(f"not a read: {what}", R(*call) == [], str(R(*call)))
    ev = al.classify_call(a, "bash", {"command": f"cat {CACHE}/lib/python3.11/site-packages/requests/models.py"}, SRC, False)
    check("the existing classifier still returns nothing for such a call", ev == [])

    print("installed_copy_reads.py")
    (old / "scores-docker-summary.json").write_text(json.dumps({"per_instance": {a: "resolved", b: "unresolved"}}))
    receipt = tmp / "reads.json"
    r = subprocess.run([sys.executable, str(HERE / "installed_copy_reads.py"), "--runs", str(tmp), "--json", str(receipt), "old", "good"],
                       capture_output=True, text=True)
    doc = json.loads(receipt.read_text()) if receipt.exists() else {}
    check("report: one read in `old`, resolved; the other instance of the repo for comparison",
          r.returncode == 0 and doc.get("totals", {}).get("read_verdicts") == {"resolved": 1}
          and doc["runs"]["old"]["not_read_verdicts"] == {"unresolved": 1} and doc["runs"]["good"]["read"] == 0
          and doc["runs"]["good"]["copy_mask"] is True, r.stdout + r.stderr)
    check("report: ids, counts and paths only (no command text, no output)",
          doc["runs"]["old"]["read_instances"] == [{"instance": a, "calls": 1, "verdict": "resolved", "paths": [CACHE]}]
          and "sed -n" not in receipt.read_text() and "resolve_redirects" not in receipt.read_text())


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="copymask-test-") as t:
        tmp = Path(t)
        test_classifier()
        test_tree(tmp)
        test_variants(tmp)
        test_staging(tmp)
        test_switch(tmp)
        test_rollout(tmp)
        test_audit(tmp)
    print(f"\n{N - len(FAILS)}/{N} passed")
    for f in FAILS:
        print(f"FAIL {f}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
