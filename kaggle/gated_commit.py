"""Commit the staged changes only after the pytest gate passes (kaggle/HANDOFF.md, "Conventions and gotchas").

    .venv/Scripts/python.exe kaggle/gated_commit.py <label> (-F <message file> | -m <message>)

Every commit goes through this script, HANDOFF-only commits included. It refuses to commit unless:

1. something is staged, and nothing else differs from HEAD: no unstaged change to a tracked file and no untracked file
   (the gate tests the working tree, the commit records the index, so the two must be the same content); and no staged,
   non-empty file has the bytes of a file in the OGC source checkout (``GN_OGC_SRC``, default as ``gate.sh``'s; line
   endings aside). ``OGC_HARMLESS`` lists the checkout's files that may match (its licence text). Without the checkout
   this check cannot run, and the output says so;
2. ``kaggle/gate.sh <label>`` exits 0, run with ``TMP``/``TEMP`` and pytest's ``--basetemp`` (through
   ``PYTEST_ADDOPTS``) on F: (C: is full; a full C: once made ``tmp_path`` setup fail);
3. the gate's log ends as ``gate.sh`` writes it: the pytest summary line has passes and no "failed" or "error", the
   ``tests: N; skipped: M`` line is there with one ``skipped:`` line per skipped test, and ``exit: 0``;
4. the index and the working tree are the same after the gate as before it.

The scope of the gate is read from the index, never from an option: if every staged change is a modification of
``kaggle/HANDOFF.md`` or ``kaggle/HANDOFF_ARCHIVE.md``, the short gate runs (only the tests that read them, listed in
``gate.sh``); any add, delete, rename or other file means the full one. ``gate.sh`` gets it as ``GATE_SCOPE``.

The message's ``GATE_LOG`` (or, if absent, a new last line) becomes ``Gate: N passed, M skipped (<log name>)``, or
``Gate (HANDOFF-only): ...`` after the short gate.
``GATE_CMD`` and ``GATE_TMP`` (environment) replace the gate command and the temp root; the test uses them.
Exit codes: 0 committed; 2 refused before the gate; 3 the gate failed; 4 the log did not show a clean pass;
5 the tree changed during the gate; 6 ``git commit`` failed.

Scratch (each gate's ``--basetemp``, ``<root>/<label>_<YYYYMMDD_HHMMSS>``, about 0.15 GB; once filled F:):
- before the gate, the free space on the scratch root's disk must be at least ``MIN_FREE_BYTES`` (2 GB, 2^30 bytes
  each; ``GATE_MIN_FREE_BYTES`` replaces it), else refused (exit 2) with the number;
- after a commit, that run's folder is deleted;
- after a gate that ran but led to no commit (exits 3-6), its folder is kept, marked ``GATE_FAILED``, and every other
  marked folder is deleted, so at most one failed run's scratch remains.
Only a direct child of the scratch root (``F:/pytest_tmp``, or ``GATE_TMP``) whose name is a run id is ever deleted,
never a link or junction, never anything else.
"""
import hashlib
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time

DEFAULT_TMP_ROOT = "F:/pytest_tmp"
MIN_FREE_BYTES = 2 * 1024 ** 3
FAILED_MARKER = "GATE_FAILED"
RUN_ID = re.compile(r"[A-Za-z0-9_.-]+_\d{8}_\d{6}")
HANDOFF_FILES = ("kaggle/HANDOFF.md", "kaggle/HANDOFF_ARCHIVE.md")
DEFAULT_OGC_SRC = "F:/ogc_restore/ogc-3dgs"  # as gate.sh's
OGC_HARMLESS = ("LICENSE",)  # paths in the OGC checkout whose bytes may be committed: a published licence's text


def git(*a, check=True):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=check).stdout


def tree_state():
    """The staged tree id and the porcelain status (everything that could differ between index, tree and HEAD)."""
    return git("write-tree").strip(), git("status", "--porcelain", "--untracked-files=all")


def refuse_reason(status: str) -> str:
    """Why the working tree is not committable as staged, or '' if it is."""
    lines = [l for l in status.split("\n") if l]
    if not lines:
        return "nothing is staged"
    bad = [l for l in lines if l.startswith("??") or l[1] != " "]
    if bad:
        return "unstaged or untracked changes (the gate would test what the commit does not record): " + "; ".join(bad[:8])
    return ""


def staged_changes() -> list:
    """(status letter, new blob id, path) of every staged change; a rename is a delete and an add."""
    f = git("diff-index", "--cached", "--no-renames", "--ignore-submodules=none", "--abbrev=40", "-z", "HEAD").split("\0")
    return [(meta.split()[4], meta.split()[3], path) for meta, path in zip(f[0::2], f[1::2])]


def gate_scope(changes: list) -> str:
    """"handoff" if every staged change modifies HANDOFF or its archive, else "full"."""
    return "handoff" if changes and all(s == "M" and p in HANDOFF_FILES for s, _, p in changes) else "full"


def _digest(b: bytes) -> str:
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def ogc_check(changes: list, src: str):
    """(why the commit is refused or '', notes to print): no staged, non-empty file may hold an OGC file's bytes."""
    if not os.path.isdir(src):
        return "", [f"WARNING: no OGC source checkout at {src} (GN_OGC_SRC): the staged files were NOT compared with OGC's"]
    theirs = {}
    for d, dirs, files in os.walk(src):
        dirs[:] = [x for x in dirs if x != ".git"]
        for n in files:
            with open(os.path.join(d, n), "rb") as f:
                b = f.read()
            if b.strip():
                theirs.setdefault(_digest(b), []).append(os.path.relpath(os.path.join(d, n), src).replace("\\", "/"))
    if not theirs:
        return "", [f"WARNING: the OGC source checkout at {src} holds no file: the staged files were NOT compared with OGC's"]
    bad, notes = [], []
    for status, blob, path in changes:
        if status == "D":
            continue
        r = subprocess.run(["git", "cat-file", "blob", blob], capture_output=True)
        hits = theirs.get(_digest(r.stdout), []) if r.returncode == 0 else []  # not a blob: a submodule's commit
        if any(h in OGC_HARMLESS for h in hits):
            notes.append(f"note: {path} has the bytes of OGC's {hits[0]}, allowed (OGC_HARMLESS)")
        elif hits:
            bad.append(f"{path} (OGC's {hits[0]})")
    return ("staged files with the bytes of OGC's files, which are never committed: " + "; ".join(bad)) if bad else "", notes


def parse_log(text: str):
    """(ok, passed, skipped, problems) from a gate.sh log."""
    problems = []
    summ = [l for l in text.split("\n") if re.match(r"^=*\s*\d+ (passed|failed)|^=*\s*\d+ error", l.strip())]
    s = summ[-1] if summ else ""
    m = re.search(r"(\d+) passed", s)
    passed = int(m.group(1)) if m else 0
    if not summ:
        problems.append("no pytest summary line")
    if re.search(r"\d+ failed", s):
        problems.append(f"summary has failures: {s.strip()}")
    if re.search(r"\d+ errors?\b", s):
        problems.append(f"summary has errors: {s.strip()}")
    if passed == 0:
        problems.append("no test passed")
    t = re.search(r"^tests: (\d+); skipped: (\d+)$", text, re.M)
    skipped = int(t.group(2)) if t else -1
    if not t:
        problems.append("no 'tests: N; skipped: M' line (the skip list was not printed)")
    elif len(re.findall(r"^  skipped: ", text, re.M)) != skipped:
        problems.append("the skip list does not name every skipped test")
    if not re.search(r"^exit: 0$", text, re.M):
        problems.append("the log does not end with 'exit: 0'")
    return (not problems), passed, skipped, problems


def free_space_refusal(root: str, min_bytes: int = MIN_FREE_BYTES, disk_usage=shutil.disk_usage) -> str:
    """Why the gate must not start for lack of space on ``root``'s disk, or '' (``disk_usage`` as ``shutil``'s)."""
    free = disk_usage(root).free
    if free >= min_bytes:
        return ""
    return (f"only {free / 2 ** 30:.2f} GB ({free} bytes) free on the disk of {root}; the gate needs at least "
            f"{min_bytes / 2 ** 30:.2f} GB ({min_bytes} bytes). Free some space (a gate's scratch is about 0.15 GB, "
            f"its log a few hundred KB) and retry")


def _is_link(path: str) -> bool:
    return os.path.islink(path) or bool(getattr(os.path, "isjunction", lambda p: False)(path))


def run_dir_or_none(root: str, path: str):
    """``path``'s real path if it may be deleted: a directory directly under ``root`` (real paths), named as a run id,
    neither it nor ``root`` a link or junction; else None."""
    if not path or _is_link(path) or _is_link(root) or not os.path.isdir(path):
        return None
    r, p = os.path.realpath(root), os.path.realpath(path)
    if os.path.dirname(p) != r or os.path.dirname(r) == r:  # a direct child, and the root is not a drive's root
        return None
    if not RUN_ID.fullmatch(os.path.basename(p)):
        return None
    return p


def _rmtree(path: str) -> None:
    def onerror(func, p, _exc):  # read-only files (as git's objects on Windows)
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onerror=onerror)


def remove_run_dir(root: str, path: str) -> bool:
    """Delete one run's scratch folder if ``run_dir_or_none`` allows it; True if it was deleted."""
    p = run_dir_or_none(root, path)
    if p is None:
        return False
    _rmtree(p)
    return True


def keep_latest_failure(root: str, base: str) -> list:
    """Mark ``base`` as a failed run (creating it if the gate never did) and delete every other marked run folder under
    ``root``; returns the deleted names."""
    os.makedirs(base, exist_ok=True)
    open(os.path.join(base, FAILED_MARKER), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    keep = os.path.realpath(base)
    gone = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.realpath(p) == keep or not os.path.isfile(os.path.join(p, FAILED_MARKER)):
            continue
        if remove_run_dir(root, p):
            gone.append(name)
    return gone


def message_with_gate(msg: str, passed: int, skipped: int, logname: str, scope: str = "full") -> str:
    g = f"Gate{' (HANDOFF-only)' if scope == 'handoff' else ''}: {passed} passed, {skipped} skipped ({logname})"
    return msg.replace("GATE_LOG", g) if "GATE_LOG" in msg else msg.rstrip("\n") + "\n\n" + g + "\n"


def main(argv=None, disk_usage=shutil.disk_usage) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3 or argv[1] not in ("-F", "-m"):
        print(__doc__)
        return 2
    label, how, val = argv
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
        print("refused: the label must be [A-Za-z0-9_.-]+")
        return 2
    msg = open(val, encoding="utf-8").read() if how == "-F" else val
    repo = git("rev-parse", "--show-toplevel").strip()
    os.chdir(repo)
    before = tree_state()
    why = refuse_reason(before[1])
    if why:
        print(f"refused: {why}")
        return 2
    changes = staged_changes()
    why, notes = ogc_check(changes, os.environ.get("GN_OGC_SRC") or DEFAULT_OGC_SRC)
    for n in notes:
        print(n)
    if why:
        print(f"refused: {why}")
        return 2
    scope = gate_scope(changes)
    print(f"gate scope: {scope}", flush=True)
    tmp_root = os.environ.get("GATE_TMP", DEFAULT_TMP_ROOT).replace("\\", "/").rstrip("/")
    # forward slashes only: pytest splits PYTEST_ADDOPTS shell-style, and a backslash there is an escape (it was lost once)
    base = f"{tmp_root}/{label}_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(tmp_root, exist_ok=True)
    low = free_space_refusal(tmp_root, int(os.environ.get("GATE_MIN_FREE_BYTES", MIN_FREE_BYTES)), disk_usage)
    if low:
        print(f"refused: {low}")
        return 2
    rc, text = _gate_and_commit(label, msg, before, tmp_root, base, scope)
    print(text)
    if rc == 0:
        if remove_run_dir(tmp_root, base):
            print(f"scratch removed: {base}")
    else:
        gone = keep_latest_failure(tmp_root, base)
        print(f"scratch kept (failed run): {base}" + (f"; older failed runs removed: {gone}" if gone else ""))
    return rc


def _gate_and_commit(label: str, msg: str, before, tmp_root: str, base: str, scope: str):
    """Run the gate of ``scope`` with ``base`` as pytest's basetemp and commit on a clean pass: (exit code, message)."""
    env = dict(os.environ, TMP=tmp_root, TEMP=tmp_root, GATE_SCOPE=scope,  # always set: an inherited value never counts
               PYTEST_ADDOPTS=(os.environ.get("PYTEST_ADDOPTS", "") + f" --basetemp={base}").strip())
    cmd = shlex.split(os.environ.get("GATE_CMD", "bash kaggle/gate.sh")) + [label]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    m = re.findall(r"^log: (.+)$", out, re.M)
    if r.returncode != 0:
        return 3, f"gate failed (exit {r.returncode}); NOT committed. {out[-600:]}"
    if not m or not os.path.exists(m[-1].strip()):
        return 4, "refused: the gate printed no log path"
    log = m[-1].strip()
    ok, passed, skipped, problems = parse_log(open(log, encoding="utf-8", errors="replace").read())
    if not ok:
        return 4, f"refused: the log does not show a clean pass ({os.path.basename(log)}): " + "; ".join(problems)
    after = tree_state()
    if after != before:
        return 5, "refused: the index or the working tree changed while the gate ran"
    full = message_with_gate(msg, passed, skipped, os.path.basename(log), scope)
    c = subprocess.run(["git", "commit", "-q", "-F", "-"], input=full, text=True, capture_output=True)
    if c.returncode != 0:
        return 6, f"git commit failed: {c.stderr}"
    return 0, (f"committed {git('rev-parse', '--short', 'HEAD').strip()}: {passed} passed, {skipped} skipped "
               f"({os.path.basename(log)})")


if __name__ == "__main__":
    sys.exit(main())
