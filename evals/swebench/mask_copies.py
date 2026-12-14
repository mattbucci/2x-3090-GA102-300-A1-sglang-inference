#!/usr/bin/env python3
"""mask_copies.py -- remove other installed copies of the package under test.

The official SWE-bench images carry a second, NEWER copy of some packages
outside /testbed (issue #49): conda's base env and pip both need `requests`,
and the conda package cache keeps what an env once installed (`xarray`). A
stuck agent finds such a copy and reads the fixed code. docker_rollout.py runs
this inside the container after the /testbed git re-init and before the
scaffold starts:

    python3 mask_copies.py --imports requests --dists requests [--root /] [--dry-run]

Copies, by name only (nothing is hashed unless it is a candidate):
  module  a directory named exactly an import name inside a directory named
          site-packages, dist-packages or _vendor; or <import name>.py directly
          in site-packages / dist-packages
  cache   an entry of a directory named `pkgs` called <dist>-<digit>...; or an
          archive anywhere called <dist>-<digit>... (.whl .tar.gz .zip .conda
          .tar.bz2). Dist names: case-insensitive, `-` and `_` equal.

What happens to them:
  cache copies are deleted (nothing needs them at run time);
  a module copy whose .py files all sit byte-identical at the same relative
  path in the work tree's package (/testbed/<name>, /testbed/src/<name> or
  /testbed/lib/<name>) is kept -- that is the env's own non-editable install
  of the base commit, it shows nothing /testbed does not;
  every other module copy is made sourceless: compiled to legacy .pyc by the
  interpreter that owns its site directory, then its .py/.pyi/.pyx/.pxd files
  and __pycache__ directories are removed. It still imports (conda and pip keep
  working). With no usable interpreter the copy is deleted instead.

A second walk then reports what is on disk, on stderr:

    isolation: copy <deleted|sourceless|kept_same|left> <path>
    isolation: copies found=<n> deleted=<a> sourceless=<b> kept_same=<c> left=<l>

`left` = copies that still hold readable source; audit_leakage.py gates on
left=0. The exit status is 0 either way: a failed mask must stop the cell at
the audit, never read as a model verdict. --dry-run changes nothing and
prints the plan as `dry-run:` lines. Paths are printed relative to --root.

Standard library only; runs on Python 3.8 to 3.12 (the images' base python).
No f-strings: docker_rollout.py stages this file through an ast round trip on
the host's newer python.
"""
import argparse
import filecmp
import os
import re
import shutil
import subprocess
import sys

SITE_DIRS = ("site-packages", "dist-packages")
MODULE_PARENTS = SITE_DIRS + ("_vendor",)
ARCHIVE_EXTS = (".whl", ".tar.gz", ".zip", ".conda", ".tar.bz2")
SOURCE_EXTS = (".py", ".pyi", ".pyx", ".pxd")
PRUNE = ("proc", "sys", "dev", "testbed", "sessions", "sandbox")   # top level of the root only
TREE_BASES = ("", "src", "lib")
COMPILE_TIMEOUT = 300


def dist_regex(dists):
    """<dist>-<digit> at the start of a name: pytest-7.4.0 matches, pytest-cov-4.1.0 does not."""
    alts = "|".join("[-_]".join(re.escape(part) for part in re.split("[-_]", d)) for d in dists)
    return re.compile("(?:%s)-[0-9]" % alts, re.I)


def classify(parent, name, is_dir, imports, dist_re):
    """'module', 'cache' or None for the entry `name` of a directory named `parent`."""
    if is_dir:
        if name in imports and parent in MODULE_PARENTS:
            return "module"
    elif parent in SITE_DIRS and name.endswith(".py") and name[:-3] in imports:
        return "module"
    if dist_re.match(name) and (parent == "pkgs" or (not is_dir and name.lower().endswith(ARCHIVE_EXTS))):
        return "cache"
    return None


def find_copies(root, imports, dist_re):
    """One walk of `root`: {path: kind}. Stays on the root's device, skips PRUNE,
    follows no symlink and does not descend into a copy (it is handled whole)."""
    found = {}
    dev = os.stat(root).st_dev
    stack = [root]
    while stack:
        d = stack.pop()
        parent = os.path.basename(d)
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                is_dir = e.is_dir(follow_symlinks=False)
                if is_dir and ((d == root and e.name in PRUNE) or e.stat(follow_symlinks=False).st_dev != dev):
                    continue
            except OSError:
                continue
            kind = classify(parent, e.name, is_dir, imports, dist_re)
            if kind:
                found[e.path] = kind
            elif is_dir:
                stack.append(e.path)
    return found


def tree_twin(root, copy):
    """Where the work tree keeps what `copy` is a copy of, or None."""
    for base in TREE_BASES:
        p = os.path.join(root, "testbed", base, os.path.basename(copy))
        if os.path.exists(p):
            return p
    return None


def same_file(a, b):
    try:
        return os.path.getsize(a) == os.path.getsize(b) and filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def same_as_tree(copy, tree):
    """True when `copy` has .py files and each one is byte-identical to the file
    at the same relative path under `tree`."""
    if tree is None or os.path.isdir(copy) != os.path.isdir(tree):
        return False
    if not os.path.isdir(copy):
        return same_file(copy, tree)
    n = 0
    for d, _dirs, files in os.walk(copy):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                if not same_file(p, os.path.join(tree, os.path.relpath(p, copy))):
                    return False
                n += 1
    return n > 0


def source_files(path):
    """The source files of a module copy (a directory, or one .py file)."""
    if not os.path.isdir(path):
        return [path] if os.path.lexists(path) else []
    return [os.path.join(d, f) for d, _dirs, files in os.walk(path) for f in files if f.endswith(SOURCE_EXTS)]


def owner_python(root, path):
    """The interpreter whose site directory holds `path`:
    <prefix>/lib/pythonX.Y/site-packages/... -> <prefix>/bin/pythonX.Y, python3, python."""
    m = re.match(r"(.*)/lib(?:64)?/(python[0-9.]*)/(?:site|dist)-packages/", path[len(root.rstrip(os.sep)):])
    if not m:
        return None
    for exe in (m.group(2), "python3", "python"):
        p = os.path.join(root, m.group(1).lstrip(os.sep), "bin", exe)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def make_sourceless(path, python):
    """Compile `path` to legacy .pyc with `python`, then remove its source files
    and __pycache__ directories. False, with nothing removed, when no bytecode
    came out (the interpreter did not run)."""
    env = dict((k, v) for k, v in os.environ.items() if not k.startswith("PYTHON"))
    try:
        subprocess.call([python, "-m", "compileall", "-b", "-q", path], cwd=os.sep, env=env,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        timeout=COMPILE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return False
    sources = source_files(path)
    py = [s for s in sources if s.endswith(".py")]
    if py and not any(os.path.exists(s + "c") for s in py):
        return False
    for s in sources:
        try:
            os.unlink(s)
        except OSError:
            pass
    for d, dirs, _files in os.walk(path):
        if "__pycache__" in dirs:
            dirs.remove("__pycache__")
            shutil.rmtree(os.path.join(d, "__pycache__"), ignore_errors=True)
    return True


def remove(path):
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            os.unlink(path)
        except OSError:
            pass


def plan(root, path, kind):
    """(action, interpreter) for one copy: delete / kept_same / sourceless / none."""
    if kind == "cache":
        return "delete", None
    if same_as_tree(path, tree_twin(root, path)):
        return "kept_same", None
    if not source_files(path):
        return "none", None
    python = owner_python(root, path)
    return ("sourceless", python) if python else ("delete", None)


def state(root, path, kind):
    """What is on disk for a copy after the pass."""
    if not os.path.lexists(path):
        # a single-file module leaves <name>.pyc beside where <name>.py was
        return "sourceless" if kind == "module" and os.path.exists(path + "c") else "deleted"
    if kind == "module":
        if same_as_tree(path, tree_twin(root, path)):
            return "kept_same"
        if not source_files(path):
            return "sourceless"
    return "left"


def run(root, imports, dists, dry_run=False, out=None):
    """The whole pass; returns the summary counts."""
    out = out or sys.stderr
    root = os.path.abspath(root)
    dist_re = dist_regex(dists)

    def shown(path):
        return os.sep + os.path.relpath(path, root)

    found = find_copies(root, imports, dist_re)
    # module copies first: an env may link its files from the package cache
    order = sorted(found, key=lambda p: (found[p] != "module", p))
    counts = {"found": len(found), "deleted": 0, "sourceless": 0, "kept_same": 0, "left": 0}
    if dry_run:
        tally = {"delete": 0, "sourceless": 0, "kept_same": 0, "none": 0}
        for path in order:
            action, python = plan(root, path, found[path])
            tally[action] += 1
            out.write("dry-run: copy %s %s%s\n" % (action, shown(path), " via " + shown(python) if python else ""))
        out.write("dry-run: copies found=%d delete=%d sourceless=%d kept_same=%d already_sourceless=%d\n"
                  % (len(found), tally["delete"], tally["sourceless"], tally["kept_same"], tally["none"]))
        return counts
    for path in order:
        action, python = plan(root, path, found[path])
        if action == "delete" or (action == "sourceless" and not make_sourceless(path, python)):
            remove(path)
    after = find_copies(root, imports, dist_re)
    kinds = dict(found, **after)
    counts["found"] = len(kinds)
    for path in sorted(kinds):
        s = state(root, path, kinds[path])
        counts[s] += 1
        out.write("isolation: copy %s %s\n" % (s, shown(path)))
    out.write("isolation: copies found=%(found)d deleted=%(deleted)d sourceless=%(sourceless)d "
              "kept_same=%(kept_same)d left=%(left)d\n" % counts)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--imports", nargs="+", required=True)
    ap.add_argument("--dists", nargs="+", required=True)
    ap.add_argument("--root", default=os.sep)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    run(args.root, args.imports, args.dists, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
