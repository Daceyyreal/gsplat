"""E11's identity list (kaggle/PREREG_GN.md Amendment 23 g, note 1 b): the repository files in the import closure of
E11's job, its process wrapper (with C3DGS's script and the fork's hooks), its scene module and its notebook builder, as
this tool computes it. Note 2 records the list at the pin from this tool, never by hand.

    python kaggle/e11_identity.py                        # this checkout's working tree: one repository path per line
    python kaggle/e11_identity.py --at <commit>          # the closure at <commit> (its files extracted from git)
    python kaggle/e11_identity.py --at <commit> --blobs  # each file with its blob id at <commit>, then the gsplat/
                                                         # tree, the setup.py blob and the notebooks' blob ids

The closure is computed in a fresh interpreter (``--child <root>``) that puts ``<root>/bench/gn``, ``<root>/kaggle`` and
``<root>`` first on ``sys.path`` and imports ``ENTRY``: the job, the process wrapper and the script it runs
(``e3q_c3dgs_run``, which ``e11_run.main`` imports at run time), the fork's hooks (``e4p_hooks.install`` picks them at
run time), the scene module, OGC's loader, E7's estimate and verdict modules (``e7_scenes.scene_data``'s lazy import)
and the notebook builder. Every module then loaded counts, and so does every module reachable as an attribute of a
repository module: so ``kaggle/gn_e7_scene.py``, which ``gn_e11_scene`` loads under the private name
``gn_e7_scene_for_e11``, outside ``sys.modules``, is caught. A module counts when its ``__file__`` is an absolute path to
an existing ``.py`` file under ``<root>``, outside ``<root>/gsplat`` (counted by its tree) and outside any installed
package directory; torch's ``_classes`` and ``_ops``, whose ``__file__`` is a bare name, are not files and do not count,
and neither does this tool. An import that fails is an error: no list is computed from a partial import.
"""

import argparse
import importlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import types

ENTRY = ("gn_e11_scene", "e11_run", "e11_scenes", "build_gn_e11_bench", "e3q_c3dgs_run", "e4p_hooks", "e5_hooks",
         "e7_hooks", "e7", "e4p_ogc", "e7_estimate")
ARCHIVE_PATHS = (":(glob)kaggle/**/*.py", ":(glob)kaggle/*.json", "bench", "gsplat", "setup.py")
NOTEBOOKS = ("kaggle/gn_e11_bench_S1.ipynb", "kaggle/gn_e11_bench_S2.ipynb")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SELF = os.path.realpath(os.path.abspath(__file__))


def counts(path, root: str):
    """The repository path (``a/b.py``) a module's ``__file__`` stands for under ``root``, or None (note 1 b's rule)."""
    if not isinstance(path, str) or not os.path.isabs(path):
        return None  # e.g. torch's _classes / _ops: a bare name, not a file
    rp, root = os.path.realpath(path), os.path.realpath(root)
    if not rp.endswith(".py") or not os.path.isfile(rp) or rp == SELF or not rp.startswith(root + os.sep):
        return None
    rel = os.path.relpath(rp, root).replace(os.sep, "/")
    parts = rel.split("/")
    if parts[0] == "gsplat" or parts[0].startswith(".") or "site-packages" in parts or "dist-packages" in parts:
        return None
    return rel


def files_of(modules, root: str) -> list:
    """The repository files of ``modules`` and of every module reachable as an attribute of a repository module."""
    seen, files, stack = set(), set(), list(modules)
    while stack:
        m = stack.pop()
        if id(m) in seen:
            continue
        seen.add(id(m))
        rel = counts(getattr(m, "__file__", None), root)
        if rel is None:
            continue
        files.add(rel)
        stack.extend(v for v in list(vars(m).values()) if isinstance(v, types.ModuleType) and id(v) not in seen)
    return sorted(files)


def child(root: str) -> list:
    """In a fresh interpreter: import ``ENTRY`` from ``root`` and return the closure (any import error raises)."""
    root = os.path.realpath(root)
    sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.getcwd()) != os.path.realpath(HERE)]
    for p in (root, os.path.join(root, "kaggle"), os.path.join(root, "bench", "gn")):
        sys.path.insert(0, p)
    for name in ENTRY:
        importlib.import_module(name)
    mods = [m for k, m in list(sys.modules.items()) if k != "__main__"]
    return files_of(mods, root)


BEGIN, END = "E11_IDENTITY_BEGIN", "E11_IDENTITY_END"  # the child's list between these lines (imports may print)


def closure(root: str) -> list:
    """The closure of the tree at ``root``, computed in a fresh interpreter."""
    p = subprocess.run([sys.executable, SELF, "--child", root], capture_output=True, text=True, cwd=root)
    lines = p.stdout.splitlines()
    if p.returncode != 0 or BEGIN not in lines or END not in lines:
        raise RuntimeError(f"e11_identity: the closure of {root} failed (exit {p.returncode}):\n{p.stderr[-3000:]}")
    return lines[lines.index(BEGIN) + 1:lines.index(END)]


def git(*args, repo: str = REPO) -> bytes:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True).stdout


def closure_at(commit: str, repo: str = REPO) -> list:
    """The closure at ``commit``: its files (``ARCHIVE_PATHS``) extracted from git to a temporary directory."""
    data = git("archive", "--format=tar", commit, "--", *ARCHIVE_PATHS, repo=repo)
    with tempfile.TemporaryDirectory(prefix="e11_identity_") as d:
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            try:
                t.extractall(d, filter="data")
            except TypeError:  # Python without extraction filters
                t.extractall(d)
        return closure(d)


def blobs_at(commit: str, files, repo: str = REPO) -> list:
    """(blob or tree id, path) at ``commit``: each file, then the gsplat/ tree, the setup.py blob and the notebooks."""
    out = [(git("rev-parse", f"{commit}:{f}", repo=repo).decode().strip(), f) for f in files]
    for extra in ("gsplat", "setup.py") + NOTEBOOKS:
        p = subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "-q", f"{commit}:{extra}"], capture_output=True,
                           text=True)
        out.append((p.stdout.strip() if p.returncode == 0 else "(absent)", extra + ("/" if extra == "gsplat" else "")))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--at", default=None, help="a commit: the closure of its tree (default: this working tree)")
    ap.add_argument("--blobs", action="store_true", help="with --at: blob ids, the gsplat/ tree, setup.py, notebooks")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        files = child(a.child)
        print("\n".join([BEGIN] + files + [END]), flush=True)
        return 0
    if a.blobs and not a.at:
        ap.error("--blobs needs --at <commit>")
    files = closure_at(a.at) if a.at else closure(REPO)
    if a.blobs:
        commit = git("rev-parse", a.at).decode().strip()
        print(f"# E11 identity list at {commit}: {len(files)} repository files (kaggle/e11_identity.py)")
        for blob, path in blobs_at(commit, files):
            print(f"{blob}  {path}")
    else:
        print("\n".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
