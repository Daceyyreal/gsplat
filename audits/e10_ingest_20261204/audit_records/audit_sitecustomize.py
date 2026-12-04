"""Audit hooks (installed only when AUDIT_LOG_DIR is set): every file-system discovery call (glob.glob/iglob,
os.listdir/scandir/walk, pathlib.Path.glob/rglob/iterdir, fnmatch.filter) is recorded by its first caller frame inside
the audited worktree (AUDIT_ROOT), with whether any path it returned is the bundle folder kaggle/gn_e10 or under it
(a path component exactly 'gn_e10'). One JSON line per call site at exit, per process (<AUDIT_LOG_DIR>/<pid>.jsonl).
Read-only: the wrapped calls return what the originals return.
"""
import os

if os.environ.get("AUDIT_LOG_DIR"):
    import atexit
    import fnmatch
    import glob
    import json
    import pathlib
    import re
    import sys

    _ROOT = os.path.normcase(os.path.abspath(os.environ["AUDIT_ROOT"]))
    _SITES = {}
    _HIT = re.compile(r"(^|/)gn_e10(/|$)")

    def _site():
        f = sys._getframe(1)
        while f is not None:
            raw = f.f_code.co_filename
            fn = os.path.normcase(os.path.abspath(raw))
            if not raw.startswith("<") and fn.startswith(_ROOT) and not fn.endswith("sitecustomize.py"):
                return f"{os.path.relpath(fn, _ROOT)}:{f.f_lineno}".replace("\\", "/")
            f = f.f_back
        return None

    def _note(kind, arg, results):
        try:
            s = _site()
            if s is None:
                return
            hit = [str(r) for r in results if _HIT.search(str(r).replace("\\", "/"))]
            rec = _SITES.setdefault(s, {"kind": kind, "kinds": [], "calls": 0, "gn_e10_hits": 0, "examples": [],
                                        "args": []})
            if kind not in rec["kinds"]:
                rec["kinds"].append(kind)
            rec["calls"] += 1
            a = str(arg)
            if a not in rec["args"] and len(rec["args"]) < 5:
                rec["args"].append(a)
            rec["gn_e10_hits"] += len(hit)
            for h in hit[:3]:
                if len(rec["examples"]) < 5:
                    rec["examples"].append(h)
        except Exception:
            pass

    _glob, _iglob = glob.glob, glob.iglob

    def g_glob(pathname, *a, **k):
        r = _glob(pathname, *a, **k)
        _note("glob.glob", pathname, r)
        return r

    def g_iglob(pathname, *a, **k):
        r = list(_iglob(pathname, *a, **k))
        _note("glob.iglob", pathname, r)
        return iter(r)

    glob.glob, glob.iglob = g_glob, g_iglob

    _listdir, _scandir, _walk = os.listdir, os.scandir, os.walk

    def o_listdir(path="."):
        r = _listdir(path)
        _note("os.listdir", path, [f"{path}/{x}" for x in r])
        return r

    def o_walk(top, *a, **k):
        for dirpath, dirnames, filenames in _walk(top, *a, **k):
            _note("os.walk", top, [dirpath] + [f"{dirpath}/{x}" for x in list(dirnames) + list(filenames)])
            yield dirpath, dirnames, filenames

    os.listdir, os.walk = o_listdir, o_walk

    class _Scan:
        """An iterator over os.scandir's entries that records them when exhausted or closed."""

        def __init__(self, it, path):
            self._it, self._path, self._seen, self._done = it, path, [], False

        def __iter__(self):
            return self

        def __next__(self):
            try:
                e = next(self._it)
            except StopIteration:
                self._finish()
                raise
            self._seen.append(e.path)
            return e

        def _finish(self):
            if not self._done:
                self._done = True
                _note("os.scandir", self._path, self._seen)

        def close(self):
            self._finish()
            if hasattr(self._it, "close"):
                self._it.close()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()
            return False

    def o_scandir(path="."):
        return _Scan(_scandir(path), path)

    os.scandir = o_scandir

    for name in ("glob", "rglob", "iterdir"):
        orig = getattr(pathlib.Path, name)

        def make(orig, name):
            def wrapped(self, *a, **k):
                r = list(orig(self, *a, **k))
                _note(f"Path.{name}", f"{self} {a}", r)
                return iter(r)
            return wrapped

        setattr(pathlib.Path, name, make(orig, name))

    _filter = fnmatch.filter

    def f_filter(names, pat):
        r = _filter(names, pat)
        _note("fnmatch.filter", pat, r)
        return r

    fnmatch.filter = f_filter

    @atexit.register
    def _dump():
        try:
            p = os.path.join(os.environ["AUDIT_LOG_DIR"], f"{os.getpid()}.jsonl")
            with open(p, "a", encoding="utf-8") as f:
                for s, rec in _SITES.items():
                    f.write(json.dumps({"site": s, "argv": sys.argv[:3], **rec}) + "\n")
        except Exception:
            pass
