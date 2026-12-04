"""Which code lists a folder holding gn_e10 during `import torch`, with kaggle/ on sys.path (as the checkers have it)."""
import os
import re
import sys
import traceback

sys.path.insert(0, os.path.abspath("kaggle"))
HIT = re.compile(r"(^|[/\\])gn_e10([/\\]|$)")
shown = {"n": 0, "calls": 0}
_listdir, _scandir = os.listdir, os.scandir


def report(kind, path, names):
    if any(HIT.search(os.path.join(str(path), str(n))) for n in names):
        shown["calls"] += 1
        if shown["n"] < 3:
            shown["n"] += 1
            print(f"--- {kind}({path!r}) returned the gn_e10 entry; stack (innermost last):")
            for fr in traceback.extract_stack()[:-2][-10:]:
                print(f"   {fr.filename.split('site-packages')[-1].split('Lib')[-1]}:{fr.lineno} {fr.name}: "
                      f"{(fr.line or '')[:100]}")


def listdir(p="."):
    r = _listdir(p)
    report("os.listdir", p, r)
    return r


class Scan:
    def __init__(self, it, p):
        self.it, self.p = it, p

    def __iter__(self):
        return self

    def __next__(self):
        e = next(self.it)
        if HIT.search(e.path):
            report("os.scandir", self.p, [e.name])
        return e

    def __enter__(self):
        return self

    def __exit__(self, *a):
        getattr(self.it, "close", lambda: None)()

    def close(self):
        getattr(self.it, "close", lambda: None)()


os.listdir = listdir
os.scandir = lambda p=".": Scan(_scandir(p), p)
import torch  # noqa: E402,F401

print(f"calls returning the gn_e10 entry during `import torch`: {shown['calls']}; sys.path[0] = {sys.path[0]}")
