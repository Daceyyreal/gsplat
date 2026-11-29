"""Generate E10's notebooks, one per session (kaggle/PREREG_GN.md Amendment 22 c, g): the notebooks are build output;
edit this file.

    python kaggle/build_gn_e10_bench.py <pin: the commit holding E10's code>

writes ``kaggle/gn_e10_bench_S1.ipynb`` and ``kaggle/gn_e10_bench_S2.ipynb``, titled "E10 S1" and "E10 S2" (the plan:
``kaggle/e10_sessions.json``; S1 drjohnson, playroom, truck; S2 kitchen, room, bonsai, counter; one lane, sequential).

**E5's code cells, reused** (``build_gn_e5_bench.cells_for``, unchanged and imported), as E7's builder reuses them:
every cell goes through ``subs``, exact substitutions that must each occur the stated number of times. What they
change:
- the output directories (``gn10/``, ``gn10_work/``, ``e10_inria/``, ``/tmp/gn10_cache``), the bundle
  (``E10_bundle_S#.zip``, arcname ``gn10/``; the bundled files: E5's names and R40's ``gn10_r40_<scene>.json``), the
  attempt file (``"e10": true``), the session plan and the job (``kaggle/gn_e10_scene.py``);
- **the pin** (Amendment 22 g, code identity): the checkout is the pinned commit, not the branch's head, and the cell
  asserts it;
- the restore takes E10 outputs only.
The job's files keep E5's names (``gn5_*``) inside ``gn10/``.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_gn_e5_bench as b5  # noqa: E402

PLAN = json.load(open(os.path.join(HERE, "e10_sessions.json")))["sessions"]
SESSIONS = tuple(PLAN)
TITLE = "E10"  # Amendment 22: "E10 S1", "E10 S2"


def title(session: str) -> str:
    return f"{TITLE} {session}"


def subs(session: str, pin: str):
    """(old, new, count) for E5's code cells."""
    return [
        (f'SESSION = "{session}"  # Amendment 17 Note 2 C8: this notebook\'s session',
         f'SESSION = "{session}"  # Amendment 22: this notebook\'s session', 1),
        ('BRANCH = "bench/gn-vq"',
         f'BRANCH = "bench/gn-vq"\nPIN = "{pin}"  # Amendment 22 g: every E10 session runs this commit', 1),
        ('git -C {SRC_DIR} checkout -q FETCH_HEAD ', 'git -C {SRC_DIR} checkout -q {PIN} ', 1),
        ('print("gsplat commit:", COMMIT)',
         'assert COMMIT.startswith(PIN), f"checked out {COMMIT}, not the pin {PIN} (Amendment 22 g)"\n'
         'print("gsplat commit:", COMMIT)', 1),
        ('GN5_OUT = f"{WORK}/gn5"  # E5 result files (bundled)',
         'GN5_OUT = f"{WORK}/gn10"  # E10 result files, E5\'s file names (bundled)', 1),
        ('GN5_WORK = f"{WORK}/gn5_work"', 'GN5_WORK = f"{WORK}/gn10_work"', 1),
        ('GN_CACHE = "/tmp/gn5_cache"', 'GN_CACHE = "/tmp/gn10_cache"', 1),
        ('INRIA_DIR = f"{WORK}/e5_inria"', 'INRIA_DIR = f"{WORK}/e10_inria"', 1),
        ('ASSIGNMENT = f"{SRC_DIR}/kaggle/e5_sessions.json"  # Amendment 17 Note 4',
         'ASSIGNMENT = f"{SRC_DIR}/kaggle/e10_sessions.json"  # Amendment 22 c', 1),
        ('BUNDLE = f"{WORK}/E5_bundle_{SESSION}"', 'BUNDLE = f"{WORK}/E10_bundle_{SESSION}"', 1),
        ('return name.startswith("gn5_") or name.startswith("gn_e5_") or name.startswith("timings_")',
         'return name.startswith("gn5_") or name.startswith("gn10_") or name.startswith("gn_e10_") '
         'or name.startswith("timings_")', 1),
        ('def write_bundle(out_dir, bundle_path, arc="gn5"):', 'def write_bundle(out_dir, bundle_path, arc="gn10"):', 1),
        ('a = json.load(open(os.path.join(output_dir, "gn5", "gn5_attempt.json")))',
         'a = json.load(open(os.path.join(output_dir, "gn10", "gn5_attempt.json")))', 1),
        ('if not isinstance(a, dict) or not a.get("e5"):', 'if not isinstance(a, dict) or not a.get("e10"):', 1),
        ('elif name == "gn5" and depth > 0:', 'elif name == "gn10" and depth > 0:', 1),
        ('print(f"not restoring {dirpath}: not an E5 output of attempt {ATTEMPT}")',
         'print(f"not restoring {dirpath}: not an E10 output of attempt {ATTEMPT}")', 1),
        ('os.path.join(o["dir"], "gn5", "gn5_meta_*.json")', 'os.path.join(o["dir"], "gn10", "gn5_meta_*.json")', 1),
        ('src = os.path.join(o["dir"], "gn5", f)', 'src = os.path.join(o["dir"], "gn10", f)', 1),
        ('for sub, dst in (("gn5_work", GN5_WORK), ("e5_inria", INRIA_DIR)):',
         'for sub, dst in (("gn10_work", GN5_WORK), ("e10_inria", INRIA_DIR)):', 1),
        ('json.dump({"e5": True, "session": SESSION, "attempt": ATTEMPT, "amendment": "PREREG_GN.md Amendment 17 d; Notes 1-3"},',
         'json.dump({"e10": True, "session": SESSION, "attempt": ATTEMPT, "amendment": "PREREG_GN.md Amendment 22"},', 1),
        ('kaggle/gn_e5_scene.py --build_only', 'kaggle/gn_e10_scene.py --build_only', 1),
        ('raise RuntimeError(f"no {ASSIGNMENT}: Amendment 17 Note 4 (the session assignment) is committed before any E5 run")',
         'raise RuntimeError(f"no {ASSIGNMENT}: the E10 session plan is committed before any E10 run")', 1),
        ('PY, f"{SRC_DIR}/kaggle/gn_e5_scene.py", "--scene", scene, "--session", SESSION,',
         'PY, f"{SRC_DIR}/kaggle/gn_e10_scene.py", "--scene", scene, "--session", SESSION,', 1),
        ('name = f"gn_e5_{scene}"', 'name = f"gn_e10_{scene}"', 1),
        ('import gn_e5_scene as e5job', 'import gn_e10_scene as e5job', 1),
        ('raise RuntimeError(f"E5 job failed: {JOB_FAILED}; the bundle has its log tail")',
         'raise RuntimeError(f"E10 job failed: {JOB_FAILED}; the bundle has its log tail")', 1),
    ]


def markdown(session: str, pin: str) -> str:
    (lane,) = PLAN[session]["lanes"]
    return rf"""
# {title(session)}

Kaggle notebook title: **{title(session)}** (`bench/gn-vq`, `kaggle/gn_e10_bench_{session}.ipynb`; Amendment 22).
Pinned commit: `{pin}` (Amendment 22 g: both E10 sessions run this commit; the cell asserts the checkout).

`kaggle/PREREG_GN.md` **Amendment 22** registers E10 (exploratory, on the gate scenes): **R39**, a training-free 2 x 2
of labels and codeword rules (four processes per scene: j = -1, 0, +1 at seed 0, j = 0 at seed 1; each saves `c3dgs`,
`ogc_gram` and the four rule cells `e10_cc`, `e10_co`, `e10_oc`, `e10_oo`, no fine-tuning), and **R40**, the
Schur-complement diagnostic, run after the processes on the harness's training views only. This session runs
{", ".join(lane)}, in that order, one at a time, with `kaggle/gn_e10_scene.py`.

**No verdict here:** the session's summary holds per-scene parts only; R39's contrasts and R40's two drop rules are
computed locally over both sessions' committed bundles.

**OGC's code** (Amendment 18 c, note 3): the URL, then the private dataset "E5p OGC source 49ccae72"; else `derived`. It
stays in `/tmp`; the bundle step refuses any file matching OGC's code.

**Kaggle settings:** accelerator *GPU T4 x2*, Internet *on*. Attach the dataset holding the cached gsplat wheel
(`wheels/`, the cu130 key) and "E5p OGC source 49ccae72".

| Step | What |
|---|---|
| 1 | config, helpers (the pin) |
| 1b | OGC preflight |
| 2 | restore: every `wheels/`; earlier E10 outputs of this attempt |
| 3 | install gsplat at the pin; `gn5_env_{session}.json` |
| 4 | build C3DGS once |
| 5 | the lane: {", ".join(lane)} |
| 6 | `gn5_summary_{session}.json`: per-scene parts, no verdict |
| 7 | `E10_bundle_{session}.zip`, arcname `gn10/` (the Kaggle dataset "E10 {session} bundle"); raises last if a job crashed |
"""


def cells_for(session: str, pin: str):
    cells = b5.cells_for(session)
    assert cells[0]["cell_type"] == "markdown"
    cells[0] = {**cells[0], "source": markdown(session, pin).strip("\n")}
    for old, new, count in subs(session, pin):
        n = sum(c["source"].count(old) for c in cells if c["cell_type"] == "code")
        if n != count:
            raise RuntimeError(f"E5's builder changed: {old[:60]!r} occurs {n} times, expected {count}")
        for c in cells:
            if c["cell_type"] == "code":
                c["source"] = c["source"].replace(old, new)
    return cells


def build(path: str, session: str, pin: str) -> None:
    nb = {"cells": cells_for(session, pin),
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {path} ({title(session)}, pin {pin})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: build_gn_e10_bench.py <pin>")
    for s in SESSIONS:
        build(os.path.join(HERE, f"gn_e10_bench_{s}.ipynb"), s, sys.argv[1])
