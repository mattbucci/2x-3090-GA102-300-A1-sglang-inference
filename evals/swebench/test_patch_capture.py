#!/usr/bin/env python3
"""Offline tests for the patch capture (issue #50): the shared `capture_patch`
shell function of docker_rollout.py run with plain git in temp directories
(a session that commits, binary files, paths with spaces, a missing base
record, the wall's private index), its wiring into every scaffold's inner
script, the prelude and capture_diff_live, and the row fields. No docker
daemon, no GPU, no server: the one `docker` is a fake first on PATH.

Run: python3 evals/swebench/test_patch_capture.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import docker_rollout as dr  # noqa: E402
import test_copy_mask as tcm  # noqa: E402  (roll(): docker_rollout.main() with docker faked)

FAILS: list[str] = []
N = 0
SCAFFOLDS = ("opencode", "little-coder", "little-coder-rtk", "claw-code", "opencode-dcp", "prime", "dcode", "omp")
# the user's own git config must not reach the test repos (signing, hooks, diff drivers)
GIT_ENV = {**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
           "GIT_AUTHOR_NAME": "eval", "GIT_AUTHOR_EMAIL": "eval@local",
           "GIT_COMMITTER_NAME": "eval", "GIT_COMMITTER_EMAIL": "eval@local"}
PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(range(256))
PICKLE = b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00}\x94."


def check(name: str, cond: bool, detail: str = "") -> None:
    global N
    N += 1
    if not cond:
        FAILS.append(f"{name}: {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  — {detail}" if detail and not cond else ""))


def git(repo: Path, *args: str, stdin: bytes | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], input=stdin, capture_output=True, env=env or GIT_ENV)


def make_repo(tmp: Path, name: str, record: bool = True) -> tuple[Path, Path, str]:
    """A checkout as the prelude leaves it: one commit, its sha in a file
    outside the tree (`record=False`: no file). Returns (repo, base_file, sha)."""
    repo = tmp / name / "testbed"
    (repo / "pkg").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "pkg" / "core.py").write_text("def f():\n    return 1\n")
    (repo / "pkg" / "util.py").write_text("X = 1\n")
    (repo / "docs" / "logo.png").write_bytes(PNG)
    (repo / "docs" / "old.png").write_bytes(PNG + b"old")
    (repo / "my notes.txt").write_text("one\n")
    assert git(repo, "init", "-q", "-b", "main").returncode == 0
    assert git(repo, "add", "-A").returncode == 0
    assert git(repo, "commit", "-q", "-m", "base").returncode == 0
    sha = git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    base_file = tmp / name / "share" / ".base-rev"
    if record:
        base_file.parent.mkdir()
        base_file.write_text(sha + "\n")
    return repo, base_file, sha


def capture(repo: Path, base_file: Path, *pathspecs: str, env: dict | None = None) -> tuple[int, str, str]:
    """Run the shared snippet the way the inner script does (bash, `set -e`)."""
    import shlex
    script = "set -e\n" + dr.patch_capture_fn(str(repo), str(base_file)) + "capture_patch " + " ".join(map(shlex.quote, pathspecs)) + "\n"
    r = subprocess.run(["bash", "-c", script], capture_output=True, env={**GIT_ENV, **(env or {})})
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def applies(tmp: Path, repo: Path, sha: str, patch: str, name: str) -> tuple[bool, Path, str]:
    """`git apply --check`, then apply, on a clean checkout of the base."""
    clean = tmp / f"clean-{name}"
    subprocess.run(["git", "clone", "-q", str(repo), str(clean)], capture_output=True, env=GIT_ENV, check=True)
    git(clean, "checkout", "-q", "--detach", sha)
    chk = git(clean, "apply", "--check", "-", stdin=patch.encode())
    if chk.returncode == 0:
        git(clean, "apply", "-", stdin=patch.encode())
    return chk.returncode == 0, clean, chk.stderr.decode()


def test_snippet(tmp: Path) -> None:
    print("capture_patch: plain git, temp directories")

    # (a) the session commits its work, then edits more
    repo, bf, sha = make_repo(tmp, "a")
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    git(repo, "commit", "-q", "-am", "fix")
    (repo / "pkg" / "util.py").write_text("X = 2\n")
    (repo / "pkg" / "new.py").write_text("Y = 3\n")
    rc, patch, err = capture(repo, bf)
    check("(a) committed work and the later edits are both in the patch",
          rc == 0 and "+    return 2" in patch and "+X = 2" in patch and "+Y = 3" in patch, patch + err)
    check("(a) the report says HEAD moved, base recorded, no binary",
          err.strip().splitlines()[-1] == "isolation: patch base=recorded head_moved=1 binary_left_out=0", err)
    ok, clean, why = applies(tmp, repo, sha, patch, "a")
    check("(a) the patch applies to the base and gives the session's tree",
          ok and (clean / "pkg" / "core.py").read_text() == "def f():\n    return 2\n"
          and (clean / "pkg" / "util.py").read_text() == "X = 2\n" and (clean / "pkg" / "new.py").exists(), why)
    old = git(repo, "diff", "--cached").stdout.decode()
    check("(a) the old capture (against HEAD) had lost the committed fix", "return 2" not in old and "+X = 2" in old, old)

    # (b) a new binary file plus a text edit
    repo, bf, sha = make_repo(tmp, "b")
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    (repo / "docs" / "_build" / ".doctrees").mkdir(parents=True)
    (repo / "docs" / "_build" / ".doctrees" / "environment.pickle").write_bytes(PICKLE)
    (repo / "docs" / "_build" / ".doctrees" / "index.doctree").write_bytes(PICKLE + b"\x00doc")
    old = subprocess.run(["bash", "-c", f"git -C '{repo}' add -A && git -C '{repo}' diff --cached"],
                         capture_output=True, env=GIT_ENV).stdout.decode()
    check("(b) the old capture carried `Binary files` stubs", old.count("Binary files /dev/null and b/docs/_build") == 2, old)
    rc, patch, err = capture(repo, bf)
    check("(b) the text edit is in the patch, no `Binary files` line, no binary path",
          rc == 0 and "+    return 2" in patch and "Binary files" not in patch and "doctree" not in patch
          and "pickle" not in patch, patch)
    check("(b) the report counts and names the files left out",
          "isolation: patch base=recorded head_moved=0 binary_left_out=2" in err
          and "isolation: patch binary docs/_build/.doctrees/environment.pickle" in err
          and "isolation: patch binary docs/_build/.doctrees/index.doctree" in err, err)
    ok, clean, why = applies(tmp, repo, sha, patch, "b")
    check("(b) `git apply --check` succeeds on a clean checkout of the base", ok, why)
    bad, _, _ = applies(tmp, repo, sha, old, "b-old")

    # (b2) text for git, not UTF-8 (sphinx objects.inv without a NUL byte), next to valid non-ASCII text
    repo2, bf2, sha2 = make_repo(tmp, "b2")
    (repo2 / "pkg" / "core.py").write_text("def f():\n    return 'é'\n")
    (repo2 / "docs" / "objects.inv").write_bytes(b"# Sphinx inventory\n" + bytes(range(1, 256)) * 4)
    rc2, patch2, err2 = capture(repo2, bf2)
    ok2, _, why2 = applies(tmp, repo2, sha2, patch2, "b2")
    check("(b2) a non-UTF-8 text file is left out and named, the edit with valid UTF-8 stays, the patch applies",
          rc2 == 0 and ok2 and "'é'" in patch2 and "objects.inv" not in patch2 and "\ufffd" not in patch2
          and "isolation: patch binary docs/objects.inv" in err2 and "binary_left_out=1" in err2, err2 + why2)
    st = tmp / "stage"; (st / "sessions").mkdir(parents=True)
    check("take_patch_file: None without a file", dr.take_patch_file(st) is None)
    big = "".join(f"+line {i} é\r\n" for i in range(200000))
    (st / "sessions" / dr.PATCH_FILE).write_bytes(big.encode())
    check("take_patch_file: byte-exact (CRLF kept), and gone from the audited snapshot",
          dr.take_patch_file(st) == big and not list((st / "sessions").iterdir()))
    check("(b) and the old patch did not", not bad)
    check("(b) the text part is byte-identical to the old capture's",
          patch == old[old.index("diff --git a/pkg/core.py"):], patch)

    # (c) tracked binaries: modified and deleted are both left out; text changes around them stay
    repo, bf, sha = make_repo(tmp, "c")
    (repo / "docs" / "logo.png").write_bytes(PNG + b"\x00changed")
    (repo / "docs" / "old.png").unlink()
    (repo / "pkg" / "util.py").unlink()
    (repo / "pkg" / "core.py").write_text("def f():\n    return 3\n")
    rc, patch, err = capture(repo, bf)
    check("(c) a modified tracked binary and a deleted one are left out",
          rc == 0 and "Binary files" not in patch and "logo.png" not in patch and "old.png" not in patch
          and "binary_left_out=2" in err, patch + err)
    check("(c) the text edit and the text deletion are kept",
          "+    return 3" in patch and "deleted file mode" in patch and "-X = 1" in patch, patch)
    ok, clean, why = applies(tmp, repo, sha, patch, "c")
    check("(c) applies; the base's binaries are untouched by it",
          ok and (clean / "docs" / "logo.png").read_bytes() == PNG and (clean / "docs" / "old.png").exists()
          and not (clean / "pkg" / "util.py").exists(), why)

    # (d) paths with a space (and a non-ASCII name, a glob character)
    repo, bf, sha = make_repo(tmp, "d")
    (repo / "my notes.txt").write_text("one\ntwo\n")
    (repo / "out dir").mkdir()
    (repo / "out dir" / "env data.pickle").write_bytes(PICKLE)
    (repo / "out dir" / "plot [1]*.png").write_bytes(PNG)
    (repo / "out dir" / "größe.db").write_bytes(b"SQLite format 3\x00" + bytes(64))
    (repo / "out dir" / "read me.txt").write_text("text in a spaced dir\n")
    rc, patch, err = capture(repo, bf)
    check("(d) text files with spaces are kept",
          rc == 0 and "+two" in patch and "b/out dir/read me.txt" in patch and "+text in a spaced dir" in patch, patch)
    check("(d) binaries with spaces / glob characters / non-ASCII names are left out",
          "Binary files" not in patch and "pickle" not in patch and ".png" not in patch and ".db" not in patch
          and "binary_left_out=3" in err and "isolation: patch binary out dir/env data.pickle" in err
          and "isolation: patch binary out dir/plot [1]*.png" in err and "binary-kept" not in err, patch + err)
    ok, clean, why = applies(tmp, repo, sha, patch, "d")
    check("(d) applies", ok and (clean / "my notes.txt").read_text() == "one\ntwo\n"
          and (clean / "out dir" / "read me.txt").exists(), why)

    # (e) no base record: HEAD, the old behaviour
    repo, bf, sha = make_repo(tmp, "e", record=False)
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    (repo / "x.png").write_bytes(PNG)
    rc, patch, err = capture(repo, bf)
    check("(e) no record: falls back to HEAD and says so",
          rc == 0 and "+    return 2" in patch and "isolation: patch base=head head_moved=0 binary_left_out=1" in err, patch + err)
    git(repo, "commit", "-q", "-am", "fix")
    (repo / "pkg" / "util.py").write_text("X = 2\n")
    rc, patch, err = capture(repo, bf)
    check("(e) no record + a commit: the patch is against HEAD (old behaviour, the worst case)",
          rc == 0 and "return 2" not in patch and "+X = 2" in patch and "base=head head_moved=0" in err, patch + err)
    for label, content in (("garbage", "not a sha; rm -rf /\n"), ("an unknown sha", "0" * 40 + "\n"), ("empty", "")):
        bf.parent.mkdir(exist_ok=True)
        bf.write_text(content)
        rc, patch, err = capture(repo, bf)
        check(f"(e) record is {label}: HEAD", rc == 0 and "+X = 2" in patch and "base=head" in err, patch + err)
    bf.write_text(sha + "\n")
    rc, patch, err = capture(repo, bf)
    check("(e) with the record back the committed fix returns",
          rc == 0 and "+    return 2" in patch and "+X = 2" in patch and "base=recorded head_moved=1" in err, patch + err)


def test_session_git(tmp: Path) -> None:
    print("capture_patch: what a session does to its checkout")
    repo, bf, sha = make_repo(tmp, "branch")
    git(repo, "checkout", "-q", "-b", "fix")
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    git(repo, "commit", "-q", "-am", "one")
    (repo / "pkg" / "util.py").write_text("X = 2\n")
    git(repo, "commit", "-q", "-am", "two")
    rc, patch, err = capture(repo, bf)
    check("two commits on a new branch, clean tree: both in the patch (the old capture was empty)",
          rc == 0 and "+    return 2" in patch and "+X = 2" in patch and "head_moved=1" in err
          and git(repo, "diff", "--cached").stdout == b"", patch + err)

    repo, bf, sha = make_repo(tmp, "clean")
    rc, patch, err = capture(repo, bf)
    check("an untouched tree: empty patch, rc 0", rc == 0 and patch == ""
          and err.strip() == "isolation: patch base=recorded head_moved=0 binary_left_out=0", patch + err)

    repo, bf, sha = make_repo(tmp, "same")
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    (repo / "pkg" / "new file.py").write_text("Y = 1\n")
    (repo / "pkg" / "util.py").unlink()
    (repo / "pkg" / "core.py").chmod(0o755)
    rc, patch, err = capture(repo, bf)
    old = git(repo, "diff", "--cached").stdout.decode()
    check("text only, HEAD in place: byte-identical to the old `git add -A` + `git diff --cached`",
          rc == 0 and patch == old and "new mode 100755" in patch, patch)

    repo, bf, sha = make_repo(tmp, "reinit")
    import shutil
    shutil.rmtree(repo / ".git")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "mine")
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    rc, patch, err = capture(repo, bf)
    check("the session replaced the store (recorded commit gone): HEAD, not an error",
          rc == 0 and "+    return 2" in patch and "base=head" in err, patch + err)

    repo, bf, sha = make_repo(tmp, "gone")
    shutil.rmtree(repo / ".git")
    rc, patch, err = capture(repo, bf)
    check("no store at all: rc 3, empty stdout, `base=none`",
          rc == 3 and patch == "" and "isolation: patch base=none" in err, f"rc={rc} {patch}{err}")


def test_wall(tmp: Path) -> None:
    print("capture_patch at the wall: private index, excludes")
    repo, bf, sha = make_repo(tmp, "wall")
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    git(repo, "commit", "-q", "-am", "fix")
    (repo / "pkg" / "util.py").write_text("X = 2\n")
    (repo / ".omp").mkdir()
    (repo / ".omp" / "state.json").write_text("{}\n")
    (repo / ".cache").mkdir()
    (repo / ".cache" / "blob.bin").write_bytes(PNG)
    (repo / "shot one.png").write_bytes(PNG)
    git(repo, "add", "pkg/util.py")   # something staged by the session
    before = git(repo, "ls-files", "-s").stdout
    idx = tmp / "wall" / "wall-index"
    ex = [f":(exclude){d}" for d in dr.WALL_DIFF_EXCLUDES]
    rc, patch, err = capture(repo, bf, *ex, env={"GIT_INDEX_FILE": str(idx)})
    check("the wall capture diffs against the same base (committed + uncommitted work)",
          rc == 0 and "+    return 2" in patch and "+X = 2" in patch and "base=recorded head_moved=1" in err, patch + err)
    check("scaffold scratch dirs are excluded, the binary is left out",
          ".omp" not in patch and ".cache" not in patch and "Binary files" not in patch
          and err.count("isolation: patch binary ") == 1 and "isolation: patch binary shot one.png" in err
          and "binary_left_out=1" in err, patch + err)
    check("the session's own index is untouched", git(repo, "ls-files", "-s").stdout == before and idx.exists())
    ok, _, why = applies(tmp, repo, sha, patch, "wall")
    check("the wall patch applies to the base", ok, why)


def test_wiring(tmp: Path) -> None:
    print("docker_rollout.py: one shared snippet everywhere")
    fn = dr.patch_capture_fn()
    check("the snippet works on /testbed and reads the base outside it",
          "git -C /testbed -c safe.directory=/testbed" in fn and f"cat {dr.BASE_REV_FILE}" in fn
          and not dr.BASE_REV_FILE.startswith(("/testbed", "/tmp", "/root", "/sessions", "/sandbox")), fn)
    check("the snippet needs no python and names no benchmark", "python" not in fn and not dr.CUE_RE.search(fn))
    check("the snippet prints nothing on stdout but the diff",
          all(">&2" in ln for ln in fn.splitlines() if ln.strip().startswith(("echo", "printf", "nbin=$((nbin + 1)); printf"))), fn)
    for sc in SCAFFOLDS:
        _envs, inner = dr.build_scaffold_invocation(sc, "sglang/q", "q", timeout=600, context_window=262144)
        tail = inner[inner.index("echo === DIFF ===\n"):]
        lines = tail.splitlines()
        check(f"{sc}: the tail is marker, scratch rm, the shared function, its call",
              inner.count("echo === DIFF ===") == 1 and inner.count(fn) == 1 and lines[1].startswith("rm -rf /testbed/")
              and tail == "\n".join(lines[:2]) + "\n" + fn + "if [ -d /sessions ]; then capture_patch > /sessions/.patch.diff; cat /sessions/.patch.diff; else capture_patch; fi\n", tail[:200])
        check(f"{sc}: no inline capture is left", "diff --cached\n" not in inner.replace(fn, "")
              and "add -A" not in inner.replace(fn, ""))
    src = (HERE / "docker_rollout.py").read_text()
    check("the source has one `diff --cached` capture (the snippet's helper and its output)",
          src.count('diff --cached\\n"') == 0 and src.count("g diff --cached") == 2)
    scratch = {sc: dr.build_scaffold_invocation(sc, "sglang/q", "q", timeout=600, context_window=262144)[1]
               .split("echo === DIFF ===\n")[1].splitlines()[0] for sc in SCAFFOLDS}
    check("scratch dirs: the scaffold's own first, then the common ones",
          scratch["omp"] == "rm -rf /testbed/.omp /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache"
          and scratch["opencode"] == "rm -rf /testbed/.claw /testbed/.opencode /testbed/.sandbox-tmp /testbed/.sandbox-home /testbed/.cache"
          and "/testbed/.prime " in scratch["prime"] and "/testbed/.deepagents " in scratch["dcode"], str(scratch))
    for mode in ("none", "host"):
        pre = dr.isolation_prelude(mode)
        rec = f"git -C /testbed rev-parse HEAD > {dr.BASE_REV_FILE}"
        check(f"prelude ({mode}): the base is recorded after the re-init commit, before the report line",
              pre.count(rec) == 1 and pre.index("commit -q -m base") < pre.index(rec) < pre.index("isolation: git=reinit"), pre)

    # the prelude's record line and the snippet agree on the file: run both on a temp repo
    repo, bf, sha = make_repo(tmp, "prelude", record=False)
    line = next(ln for ln in dr.isolation_prelude("host").splitlines() if "rev-parse HEAD >" in ln)
    line = line.replace("/testbed", str(repo)).replace(dr.BASE_REV_FILE, str(bf)).replace(os.path.dirname(dr.BASE_REV_FILE), str(bf.parent))
    r = subprocess.run(["bash", "-c", line], capture_output=True, env=GIT_ENV)
    check("the prelude's record line writes the sha the snippet reads",
          r.returncode == 0 and bf.read_text().strip() == sha and r.stderr == b"", r.stderr.decode())
    (repo / "pkg" / "core.py").write_text("def f():\n    return 2\n")
    git(repo, "commit", "-q", "-am", "fix")
    rc, patch, err = capture(repo, bf)
    check("…and the capture then diffs against it", rc == 0 and "+    return 2" in patch and "base=recorded head_moved=1" in err, err)


def test_report() -> None:
    print("parse_patch_report: the row fields")
    check("no report: no fields", dr.parse_patch_report("") == {} and dr.parse_patch_report("isolation: refs=1 tags=0\n") == {})
    check("clean", dr.parse_patch_report("x\nisolation: patch base=recorded head_moved=0 binary_left_out=0\n")
          == {"patch_base": "recorded", "head_moved": False, "binary_left_out": 0})
    text = ("isolation: refs=1 tags=0\nisolation: patch binary docs/a b.pickle\nisolation: patch binary x.png\n"
            "isolation: patch base=recorded head_moved=1 binary_left_out=2\n")
    check("binary files and a moved HEAD", dr.parse_patch_report(text)
          == {"patch_base": "recorded", "head_moved": True, "binary_left_out": 2,
              "binary_files_dropped": ["docs/a b.pickle", "x.png"]}, str(dr.parse_patch_report(text)))
    both = "isolation: patch base=head head_moved=0 binary_left_out=0\n# wall-hit diff capture: ok bytes=10\n" + text
    check("the last report wins (the wall's is appended)", dr.parse_patch_report(both)["patch_base"] == "recorded")
    many = "".join(f"isolation: patch binary f{i}.doctree\n" for i in range(300)) \
        + "isolation: patch base=recorded head_moved=0 binary_left_out=300\n"
    got = dr.parse_patch_report(many)
    check("the path list is capped, the count is not",
          got["binary_left_out"] == 300 and len(got["binary_files_dropped"]) == dr.PATCH_BINARY_LIST_CAP)
    check("a line inside other text is not a report",
          dr.parse_patch_report("echo isolation: patch base=recorded head_moved=1 binary_left_out=9\n") == {})


FAKE_DOCKER_EXEC = r'''#!/usr/bin/env python3
import os, sys
a = sys.argv[1:]
if a[:1] == ["exec"] and a[2:4] == ["bash", "-c"]:
    if a[1] == "gone":
        sys.stderr.write("Error response from daemon: No such container: gone\n")
        sys.exit(1)
    script = a[4].replace("/tmp/.wall-index", os.environ["FAKE_WALL_INDEX"])
    os.execvp("bash", ["bash", "-c", script])
sys.exit(64)
'''

FAKE_DOCKER_RUN = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a") as fh:
    fh.write(json.dumps(a) + "\n")
if a[:1] == ["run"]:
    print("=== DIFF ===\ndiff --git a/x b/x\n")
    sys.stderr.write("isolation: refs=1 tags=0\nisolation: patch binary docs/_build/env data.pickle\n"
                     "isolation: patch base=recorded head_moved=1 binary_left_out=1\n")
'''


def test_live(tmp: Path) -> None:
    print("capture_diff_live: the same snippet through `docker exec` (fake docker)")
    repo, bf, sha = make_repo(tmp, "live")
    (repo / "pkg" / "core.py").write_text("def f():\r\n    return 2\r\n")
    git(repo, "commit", "-q", "-am", "fix")
    (repo / "pkg" / "util.py").write_text("X = 2\n")
    (repo / ".omp").mkdir()
    (repo / ".omp" / "s.json").write_text("{}\n")
    (repo / "core.sqlite").write_bytes(b"SQLite format 3\x00" + bytes(64))
    bindir = tmp / "live-bin"
    bindir.mkdir()
    (bindir / "docker").write_text(FAKE_DOCKER_EXEC)
    (bindir / "docker").chmod(0o755)
    orig, old_env = dr.patch_capture_fn, dict(os.environ)
    dr.patch_capture_fn = lambda: orig(str(repo), str(bf))
    os.environ.update(GIT_ENV, PATH=f"{bindir}:{os.environ['PATH']}", FAKE_WALL_INDEX=str(tmp / "live" / "wall-index"))
    try:
        diff, note = dr.capture_diff_live("c1")
        bf.unlink()
        diff_head, note_head = dr.capture_diff_live("c1")
        diff_gone, note_gone = dr.capture_diff_live("gone")
    finally:
        dr.patch_capture_fn = orig
        os.environ.clear()
        os.environ.update(old_env)
    check("the wall patch holds committed and uncommitted work, CRLF intact, no scratch, no binary",
          diff is not None and "+    return 2\r\n" in diff and "+X = 2" in diff and ".omp" not in diff
          and "Binary files" not in diff, f"{diff}\n{note}")
    check("the note carries the report on its own lines",
          note.splitlines()[0] == f"ok bytes={len(diff)}" and dr.parse_patch_report(f"# wall-hit diff capture: {note}\n")
          == {"patch_base": "recorded", "head_moved": True, "binary_left_out": 1, "binary_files_dropped": ["core.sqlite"]}, note)
    check("no record at the wall: HEAD, as before",
          diff_head is not None and "return 2" not in diff_head and "+X = 2" in diff_head
          and dr.parse_patch_report(note_head)["patch_base"] == "head", f"{diff_head}\n{note_head}")
    check("a vanished container is a failed capture, not an empty patch",
          diff_gone is None and note_gone.startswith("FAILED exec rc=1") and "No such container" in note_gone, note_gone)


def test_rows(tmp: Path) -> None:
    print("docker_rollout.main(): the row carries the report (fake docker)")
    rows = [{"instance_id": "psf__requests-1963", "repo": "psf/requests", "base_commit": "a" * 40, "problem_statement": "p"}]
    saved = tcm.FAKE_DOCKER
    tcm.FAKE_DOCKER = FAKE_DOCKER_RUN
    try:
        rc, out, calls = tcm.roll(tmp, "rows", [], rows)
    finally:
        tcm.FAKE_DOCKER = saved
    got = [json.loads(ln) for ln in (out / "predictions.jsonl").read_text().splitlines()]
    row = got[0] if got else {}
    check("row: patch_base, head_moved, binary_left_out, binary_files_dropped",
          rc == 0 and len(got) == 1 and row.get("patch_base") == "recorded" and row.get("head_moved") is True
          and row.get("binary_left_out") == 1 and row.get("binary_files_dropped") == ["docs/_build/env data.pickle"]
          and row.get("patch_source") == "stdout" and row.get("model_patch", "").startswith("diff --git"), json.dumps(row)[:400])
    run = next((c for c in calls if c[:1] == ["run"]), [])
    inner = run[-1] if run else ""
    check("the container's script records the base, then captures with the shared snippet",
          f"rev-parse HEAD > {dr.BASE_REV_FILE}" in inner and inner.count(dr.patch_capture_fn()) == 1
          and inner.rstrip().endswith("else capture_patch; fi") and inner.index(dr.BASE_REV_FILE) < inner.index("capture_patch()"), inner[-300:])
    printed = (tmp / "rows.out").read_text()
    check("the lane log flags both", "[HEAD moved]" in printed and "[1 binary left out]" in printed, printed[-300:])
    rc, out, _ = tcm.roll(tmp, "rows-old", [], rows)   # a container that prints no report (the stock fake)
    row = json.loads((out / "predictions.jsonl").read_text().splitlines()[0])
    check("no report from the container: the fields are absent, the row is otherwise as before",
          rc == 0 and not {"patch_base", "head_moved", "binary_left_out", "binary_files_dropped"} & set(row)
          and row["patch_source"] == "stdout")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="patchcap-test-") as t:
        tmp = Path(t)
        test_snippet(tmp)
        test_session_git(tmp)
        test_wall(tmp)
        test_wiring(tmp)
        test_report()
        test_live(tmp)
        test_rows(tmp)
    print(f"\n{N - len(FAILS)}/{N} passed")
    for f in FAILS:
        print(f"FAIL {f}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
