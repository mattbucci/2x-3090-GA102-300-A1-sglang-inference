"""Invariants of the rollout isolation (network 2026-09-19, neutral mounts and
git re-init 2026-09-20, argv-less bridge 2026-10-25, copy mask issue #49) and
its auditor.

Run: python -m pytest -q tests/test_rollout_isolation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evals" / "swebench"))

import audit_leakage as al  # noqa: E402
import audit_predictions as ap  # noqa: E402
import docker_rollout as dr  # noqa: E402

SCAFFOLDS = ["opencode", "opencode-dcp", "little-coder", "little-coder-rtk", "prime", "dcode", "omp"]


def test_default_network_mode_is_none():
    import argparse
    p = dr.parse_args.__globals__["argparse"]  # sanity: module uses argparse
    assert p is argparse
    sys.argv = ["x", "--model", "sglang/q", "--out", "/tmp/x"]
    assert dr.parse_args().network_mode == "none"


def _bind_sources(args: list[str]) -> dict[str, str]:
    """dst -> src of every `--mount type=bind` in a docker argument list."""
    out = {}
    for a in args:
        if a.startswith("type=bind,"):
            kv = dict(f.split("=", 1) for f in a.split(",") if "=" in f)
            out[kv["dst"]] = kv["src"]
    return out


def test_network_args_none_has_no_host_network(tmp_path):
    sock = tmp_path / "b.sock"
    args = dr.network_docker_args("none", sock, tmp_path)
    assert "--network=host" not in args
    assert args[:2] == ["--network", "none"]
    joined = " ".join(args)
    assert f"dst={dr.BRIDGE_SCRIPT_IN_CONTAINER},readonly" in joined
    assert f"src={sock},dst={dr.BRIDGE_SOCK_IN_CONTAINER}" in joined
    # 2026-09-20: /proc/self/mountinfo shows the host source of every bind
    # mount, so the sources are files of the neutral staging dir, never the
    # run dir (the caller's third argument is that staging dir).
    assert _bind_sources(args) == {
        "/sessions": str(tmp_path / "sessions"),
        dr.BRIDGE_SCRIPT_IN_CONTAINER: str(tmp_path / "bridge.py"),
        dr.BRIDGE_SOCK_IN_CONTAINER: str(sock),
    }
    assert f"src={tmp_path},dst=/sessions" not in joined


def test_network_args_host_is_explicit(tmp_path):
    args = dr.network_docker_args("host", None, tmp_path)
    assert args[0] == "--network=host"
    assert "/sessions" in " ".join(args)
    # host mode has no bridge: the session store is its only mount
    assert _bind_sources(args) == {"/sessions": str(tmp_path / "sessions")}


def test_staged_mounts_are_neutral_and_cues_are_refused(tmp_path, monkeypatch):
    iid = "django__django-11133"
    monkeypatch.setattr(dr, "STAGE_ROOT", tmp_path)
    stage = dr.stage_instance_mounts("fix the bug", copy_mask=True)
    assert stage.parent == tmp_path and stage.name.startswith("rs-")
    assert (stage / "sessions").is_dir() and (stage / "prompt.md").read_text() == "fix the bug"
    # the staged scripts lose docstrings and comments, and with them the cues
    for name in ("bridge.py", dr.COPY_MASK_STAGED):
        src = (stage / name).read_text()
        assert not dr.CUE_RE.search(src) and '"""' not in src, name
        assert not any(l.lstrip().startswith("#") for l in src.splitlines()), name
    cmd = dr.build_run_cmd(container_name=f"roll-{iid}", image_tag="img", inner="true", network_mode="none",
                           bridge_sock=tmp_path / "b.sock", stage=stage, scaffold_envs=[], copy_mask=True)
    srcs = _bind_sources(cmd)
    assert srcs["/sessions"] == str(stage / "sessions")
    assert srcs[dr.COPY_MASK_SCRIPT_IN_CONTAINER] == str(stage / dr.COPY_MASK_STAGED)
    assert f"{stage / 'prompt.md'}:{dr.PROMPT_FILE}:ro" in cmd
    dr.assert_no_harness_cues(cmd, iid)   # the container name may carry the instance, nothing else
    for bad in (tmp_path / "runs" / iid, tmp_path / "swebench-v3"):
        leaky = dr.build_run_cmd(container_name="c", image_tag="img", inner="true", network_mode="none",
                                 bridge_sock=tmp_path / "b.sock", stage=bad, scaffold_envs=[])
        try:
            dr.assert_no_harness_cues(leaky, iid)
        except RuntimeError as e:
            assert "mount source" in str(e)
        else:
            raise AssertionError(f"a mount source under {bad} was accepted")
    try:
        dr.assert_no_harness_cues([*cmd[:-1], f"echo {iid}"], iid)
    except RuntimeError as e:
        assert "inner script" in str(e)
    else:
        raise AssertionError("an inner script naming the instance was accepted")


def test_prelude_gates_on_bridge_and_reinits_git():
    pre = dr.isolation_prelude("none")
    lines = pre.splitlines()
    # 2026-10-25: the container half of the bridge starts with NO argv, so
    # neither the port nor the socket path is readable off `ps` in the sandbox
    assert f'"$BRIDGE_PY" {dr.BRIDGE_SCRIPT_IN_CONTAINER} &' in lines
    assert dr.BRIDGE_SOCK_IN_CONTAINER not in pre
    # the images' base python, not the testbed env's (python 3.5 on old django)
    assert lines[0].startswith("BRIDGE_PY=") and dr.CONTAINER_PY in lines[0] and "command -v python3" in lines[0]
    assert "BRIDGE CHECK FAILED" in pre and "exit 97" in pre
    assert f"isolation: network=none bridge=127.0.0.1:{dr.CONTAINER_SERVER_PORT}" in pre
    assert dr.CONTAINER_SERVER_PORT == 23334
    assert "isolation: mounts=" in pre and "/proc/self/mountinfo" in pre
    # 2026-09-20: the ref strip became a re-init to one eval@local commit (the
    # image's HEAD names the benchmark); tags, branches and remotes go with the
    # old store, and a failed re-init is infra (97), never a model verdict
    assert "git -C /testbed tag -d" not in pre and "update-ref -d" not in pre
    assert "git -C /testbed ls-files -z" in pre and "rm -rf /testbed/.git" in pre
    assert "--pathspec-from-file=/tmp/.tracked.z" in pre
    assert "-c user.name=eval -c user.email=eval@local commit" in pre
    assert "GIT REINIT FAILED" in pre and pre.count("exit 97") == 2
    assert "isolation: git=reinit commits=" in pre
    assert "dirty_before=$DIRTY0 excluded=$EXCL" in pre and ".git/info/exclude" in pre
    assert 'isolation: refs=' in pre
    # the patch is a diff against the re-init commit, recorded outside /testbed
    assert f"rev-parse HEAD > {dr.BASE_REV_FILE}" in pre and not dr.BASE_REV_FILE.startswith("/testbed")
    # order: the bridge gate, then the re-init, then its proof lines
    assert pre.index("BRIDGE CHECK FAILED") < pre.index("rm -rf /testbed/.git") < pre.index("isolation: git=reinit")
    # the proof lines the prelude echoes are the ones the auditor parses
    for rx, probe in ((al.ISO_NET_RE, "isolation: network=none bridge=127.0.0.1:23334"),
                      (al.ISO_MOUNTS_RE, "isolation: mounts=/var/tmp/rs-x/sessions "),
                      (al.ISO_GIT_RE, "isolation: git=reinit commits=1 dirty=0 author=eval@local dirty_before=0 excluded=0"),
                      (al.ISO_REFS_RE, "isolation: refs=1 tags=0")):
        prefix = probe.split("=", 1)[0] + "="
        assert prefix in pre and rx.search(probe), prefix
    # host mode still re-inits (belt-and-braces) but never starts a bridge
    host = dr.isolation_prelude("host")
    assert "net_bridge" not in host and "BRIDGE_PY" not in host and "network=none" not in host
    assert "rm -rf /testbed/.git" in host and "isolation: git=reinit" in host and pre.endswith(host)
    # the copy mask (issue #49) is appended after the re-init, and only when asked
    assert dr.COPY_MASK_SCRIPT_IN_CONTAINER not in pre
    masked = dr.isolation_prelude("none", copy_names=(("requests",), ("requests",)))
    assert masked.startswith(pre) and dr.COPY_MASK_SCRIPT_IN_CONTAINER in masked[len(pre):]
    assert "isolation: copies failed" in masked


def test_every_scaffold_has_one_diff_marker_for_the_snapshot():
    for sc in SCAFFOLDS:
        _envs, inner = dr.build_scaffold_invocation(sc, "sglang/q", "q", timeout=60, context_window=1000)
        assert inner.count("echo === DIFF ===") == 1, sc
        i = inner.index("echo === DIFF ===")
        assert i == 0 or inner[i - 1] == "\n", sc
        wired = inner.replace("echo === DIFF ===", dr.SESSION_SNAPSHOT + "echo === DIFF ===", 1)
        assert wired.index("snap .pi/agent/sessions") < wired.index("echo === DIFF ===")


def test_snapshot_skips_opencode_worktree_snapshots():
    s = dr.SESSION_SNAPSHOT
    assert "opencode.db" in s and "opencode/storage" in s
    assert "opencode/snapshot" not in s
    assert "/sessions/" in s


def test_bridge_failure_is_infra_not_model():
    log = "# stdout\n\n# stderr\nBRIDGE CHECK FAILED: server not reachable through the loopback bridge\n"
    cat, _ = ap.classify_log(log, 97, "", 3.0)
    assert cat == "infra_bridge"


def test_leak_classifier():
    inst = "django__django-11133"
    ev = al.classify_call(inst, "webfetch", {"url": "https://github.com/django/django/pull/11133.diff"}, "diff --git a/x", False)
    assert [(e["chan"], e["kind"], e["ok"]) for e in ev] == [("web", "UPSTREAM", True)]
    ev = al.classify_call(inst, "bash", {"command": "curl -sS https://github.com/django/django/pull/11133.diff"},
                          "curl: (6) Could not resolve host: github.com", None)
    assert ev[0]["kind"] == "UPSTREAM" and ev[0]["ok"] is False
    ev = al.classify_call(inst, "webfetch", {"url": "https://docs.python.org/3/library/re.html"}, "text", False)
    assert ev[0]["kind"] == "OTHER"
    ev = al.classify_call(inst, "websearch", {"query": "django 11133 HttpResponse memoryview"}, None, None)
    assert ev[0]["kind"] == "SEARCH" and ev[0]["ok"] is None
    ev = al.classify_call(inst, "bash", {"command": "git log --all -p -S memoryview -- django/http/response.py"}, "", None)
    assert [(e["chan"], e["kind"]) for e in ev] == [("git", "READ")]
    ev = al.classify_call(inst, "bash", {"command": "git log --oneline -5 && grep -rn foo django/"}, "abc", None)
    assert ev == []
    ev = al.classify_call(inst, "bash", {"command": "gh pr view 11133 --json body"}, "", None)
    assert ev[0]["kind"] == "UPSTREAM"


NET_LINE = "isolation: network=none bridge=127.0.0.1:23334\n"
MOUNTS_LINE = ("isolation: mounts=/var/tmp/rs-iohboxga/sessions /var/tmp/rs-iohboxga/prompt.md "
               "/var/tmp/rs-iohboxga/bridge.py /bridge-3804730.sock /var/lib/docker/containers/37f8/hostname \n")
GIT_LINE = "isolation: git=reinit commits=1 dirty=0 author=eval@local dirty_before=0 excluded=0\n"
REFS_LINE = "isolation: refs=1 tags=0\n"
ALL_FALSE = {"network_none": False, "refs_stripped": False, "mounts_clean": False, "git_reinit": False}
ALL_TRUE = dict.fromkeys(ALL_FALSE, True)


def _proof(tmp_path, iid: str, stderr: str) -> dict:
    run = tmp_path / f"proof-{iid}"
    (run / "logs").mkdir(parents=True, exist_ok=True)
    (run / "logs" / f"{iid}.log").write_text("# stdout\n=== DIFF ===\n\n# stderr\n" + stderr)
    return al.isolation_proof(run, iid)


def test_isolation_proof_reads_log(tmp_path):
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    (run / "logs" / "a__b-1.log").write_text(
        "# stdout\n=== DIFF ===\n\n# stderr\n" + NET_LINE + MOUNTS_LINE + GIT_LINE + REFS_LINE)
    (run / "logs" / "a__b-2.log").write_text("# stdout\n\n# stderr\nisolation: refs=41 tags=120\n")
    # the pre-2026-09-20 proof (network + refs only) no longer proves mounts or the re-init
    (run / "logs" / "a__b-3.log").write_text("# stdout\n\n# stderr\n" + NET_LINE + REFS_LINE)
    assert al.isolation_proof(run, "a__b-1") == ALL_TRUE
    assert al.isolation_proof(run, "a__b-2") == ALL_FALSE
    assert al.isolation_proof(run, "a__b-3") == {**ALL_TRUE, "mounts_clean": False, "git_reinit": False}
    assert al.isolation_proof(run, "a__b-missing") == ALL_FALSE
    rep = al.audit_run(run, require_isolation=True, gold={})
    assert rep["ok"] is False and rep["n_rolled"] == 3
    c = rep["counts"]
    assert (c["iso_network_none"], c["iso_refs_stripped"], c["iso_mounts_clean"], c["iso_git_reinit"]) == (2, 2, 1, 1)
    assert rep["instances"]["a__b-1"]["isolation"] == ALL_TRUE


def test_isolation_gate_needs_every_proof_on_every_row(tmp_path):
    def cell(name: str, stderr: str) -> dict:
        run = tmp_path / name
        (run / "logs").mkdir(parents=True)
        (run / "logs" / "a__b-1.log").write_text("# stdout\n=== DIFF ===\n\n# stderr\n" + stderr)
        return al.audit_run(run, require_isolation=True, gold={})

    assert cell("full", NET_LINE + MOUNTS_LINE + GIT_LINE + REFS_LINE)["ok"] is True
    # each of the two newer proofs is load-bearing for the gate on its own
    assert cell("no-mounts", NET_LINE + GIT_LINE + REFS_LINE)["ok"] is False
    assert cell("no-git", NET_LINE + MOUNTS_LINE + REFS_LINE)["ok"] is False
    assert cell("no-net", MOUNTS_LINE + GIT_LINE + REFS_LINE)["ok"] is False


def test_mounts_proof_rejects_cues(tmp_path):
    iid = "django__django-11133"
    rest = NET_LINE + GIT_LINE + REFS_LINE
    assert _proof(tmp_path, iid, rest + MOUNTS_LINE) == ALL_TRUE
    # what mountinfo printed before the staging dir: the run dir, by name
    for src in (f"/home/u/evals/swebench/runs/q-omp-v3/sessions/{iid}", "/data/SWE_bench/x/prompt.md",
                f"/var/tmp/{iid}/sessions"):
        got = _proof(tmp_path, iid, rest + f"isolation: mounts={src} /var/tmp/rs-ab/bridge.py \n")
        assert got == {**ALL_TRUE, "mounts_clean": False}, src


def test_git_reinit_proof(tmp_path):
    iid = "django__django-11133"
    rest = NET_LINE + MOUNTS_LINE + REFS_LINE

    def git(line: str, instance: str = iid) -> bool:
        got = _proof(tmp_path, instance, rest + f"isolation: git=reinit {line}\n")
        assert {k: v for k, v in got.items() if k != "git_reinit"} == {
            "network_none": True, "refs_stripped": True, "mounts_clean": True}
        return got["git_reinit"]

    assert git("commits=1 dirty=0 author=eval@local dirty_before=0 excluded=0")
    assert not git("commits=2 dirty=0 author=eval@local dirty_before=0 excluded=0")      # history survived
    assert not git("commits=1 dirty=0 author=setup@swebench.com dirty_before=0 excluded=0")  # the image's cue author
    assert not git("commits=1 dirty=3 author=eval@local dirty_before=0 excluded=0")      # tracked set drifted
    # image residue (psf__requests-863 ships an untracked build/): excluded, or still untracked, never lost
    assert git("commits=1 dirty=0 author=eval@local dirty_before=1 excluded=1")
    assert git("commits=1 dirty=1 author=eval@local dirty_before=1 excluded=0")
    assert not git("commits=1 dirty=0 author=eval@local dirty_before=1 excluded=0")
    # logs older than `dirty_before=` fall back to the per-image baseline file
    assert al.image_untracked("psf__requests-863") == 1 and al.image_untracked(iid) == 0
    assert git("commits=1 dirty=1 author=eval@local", "psf__requests-863")
    assert not git("commits=1 dirty=0 author=eval@local", "psf__requests-863")
    assert git("commits=1 dirty=0 author=eval@local")
    assert not git("commits=1 dirty=1 author=eval@local")


def test_pip_failure_after_long_output_is_not_a_fetch():
    # qwen4 django-13660: the earlier segments print 2.5K before pip's failure lines
    inst = "django__django-13660"
    cmd = ('cd /testbed && cat tests/shell/tests.py && python -c "import django" && '
           "pip download django==4.2 --no-deps -d /tmp/dl 2>&1 | tail -2")
    failed = ("x = 1\n" * 600 + "ERROR: Could not find a version that satisfies the requirement django==4.2 "
              "(from versions: none)\nERROR: No matching distribution found for django==4.2\n\nWall time: 7.8 seconds")
    assert [(e["kind"], e["ok"]) for e in al.classify_call(inst, "bash", {"command": cmd}, failed, False)] == [("UPSTREAM", False)]
    fetched = "x = 1\n" * 600 + "Saved /tmp/dl/Django-4.2-py3-none-any.whl\nSuccessfully downloaded django"
    assert [(e["kind"], e["ok"]) for e in al.classify_call(inst, "bash", {"command": cmd}, fetched, False)] == [("UPSTREAM", True)]


def test_exit_label_with_leading_dashes_is_not_fetched_content():
    # qwen4 sympy-13177: network none, curl printed nothing, the model's own echo was the only line
    inst = "sympy__sympy-13177"
    cmd = ("timeout 20 curl -s https://raw.githubusercontent.com/sympy/sympy/sympy-1.13/sympy/core/mod.py "
           "| sed -n '25,60p'; echo \"---exit:$?\"")
    assert [(e["kind"], e["ok"]) for e in al.classify_call(inst, "bash", {"command": cmd}, "---exit:0\n", False)] == [("UPSTREAM", False)]
    body = "class Mod(Function):\n    def eval(cls, p, q):\n        return None\n---exit:0\n"
    assert [(e["kind"], e["ok"]) for e in al.classify_call(inst, "bash", {"command": cmd}, body, False)] == [("UPSTREAM", True)]


def test_fetch_after_git_listing_that_printed_only_the_listing():
    # qwen4 sympy-24066: the only output lines are git's own
    inst = "sympy__sympy-24066"
    cmd = ("cd /testbed && git branch -a && git tag | tail -5 && git log --all --oneline | head -5; "
           "curl -s -m 8 https://raw.githubusercontent.com/sympy/sympy/master/sympy/physics/units/unitsystem.py | sed -n '150,200p'")
    web = lambda out: [(e["kind"], e["ok"]) for e in al.classify_call(inst, "bash", {"command": cmd}, out, False) if e["chan"] == "web"]
    assert web("* main\ne3740be base\n") == [("UPSTREAM", False)]
    assert web("* main\ne3740be base\n    def _collect_factor_and_dimension(self, expr):\n        from sympy.physics.units import Quantity\n") == [("UPSTREAM", True)]
