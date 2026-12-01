"""R33 (Amendment 21, kaggle/PREREG_GN.md), not run: builds the two session notebooks, ``gn_r33_s1_counter.ipynb``
(session 1: counter alone, the smoke) and ``gn_r33_s2_nine.ipynb`` (session 2: the other nine, largest first), which
compute R33's training-views-only ratio with ``kaggle/drafts/r33_cv_ratio.py`` at one pinned commit (the code-identity
rule, Amendment 21 k: both sessions run the same commit; no file the job imports changes between them). The scene list
is the only difference in what the two notebooks compute (Amendment 21 j).

    .venv/Scripts/python.exe kaggle/drafts/build_r33_notebook.py <commit holding kaggle/drafts/r33_cv_ratio.py>

It reads no test view and computes no test-view metric (the job's guards raise). Inputs: Internet on, GPU T4 x2;
optionally a dataset holding a ``wheels/`` folder from an earlier session (gsplat's wheel, keyed as the E5-E7 notebooks
key it: ``<gsplat tree[:12]>-<setup.py blob[:8]>-torch<version>-sm<major>.<minor>``), else the wheel is built (about
73 min). Output: ``r33_s1_bundle.zip`` or ``r33_s2_bundle.zip`` with ``setup.json``, ``session_<s>.json``, one JSON and
one log per scene, ingested as data only (Kaggle datasets "R33 S1 bundle", "R33 S2 bundle").

Notebook-side guards (2026-12-01, notebook only: the pin and Amendment 21 k's files unchanged; ``HELPERS`` is pasted
into the run cell verbatim and executed here too, so the tests call the notebook's own functions):
- the bundle zip is rewritten after every scene, passed or failed, so the latest zip holds every finished scene;
- no scene starts if the session's elapsed time + its high estimate (Amendment 21 l: 0.9 h) + 15 min for the zip would
  pass 11 h; each such scene prints ``DEFERRED <scene>``; a third session would be a departure from Amendment 21, so the
  notebook only reports it;
- session 2 only: ``EXPECTED_WHEEL_KEY`` (session 1's key, pasted from its ``setup.json``) in a cell before setup; empty
  stops the notebook there; after setup, a different wheel key, or a C3DGS checkout other than the pinned C3DGS commit,
  puts counter first in the scene list (Amendment 21 j) and prints ``WHEEL/BUILD CHANGED: counter re-runs``. Session 2
  does not read session 1's C3DGS build record (that would need session 1's bundle attached): it compares the C3DGS
  commit its own build checked out with the commit the pin fixes; the torch and CUDA build of PyTorch are in the key.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FORK_URL = "https://github.com/Daceyyreal/gsplat.git"
# Amendment 21 j: session 1 counter alone; session 2 the other nine, largest first (e6_scenes.N_SPLATS)
SESSIONS = {
    "s1": ("gn_r33_s1_counter.ipynb", "R33 S1 (counter, smoke)", ["counter"]),
    "s2": ("gn_r33_s2_nine.ipynb", "R33 S2 (the other nine)",
           ["treehill", "flowers", "drjohnson", "playroom", "truck", "kitchen", "room", "bonsai", "train"]),
}

MD = """# {title}: a training-views-only transfer ratio (Amendment 21)

For each of the ten scenes with an OGC row: four seeded folds of the **training** views; per fold, C3DGS's
sensitivity and VQ and this project's 16 x 16 GN metric from the in-fold views, OGC's Gram VQ (this project's derived
code) on that metric, both codebooks scored by PSNR on the in-fold and the held-out training views. **No test view is
read and no test-view metric is computed** (the job's guards make those calls raise). Accelerator GPU T4 x2, Internet
on. Pinned commit: `{commit}` (the code-identity rule: every R33 session runs this commit). Scenes, in run order:
{scenes}. Session 1 is the smoke: check its log against `kaggle/drafts/R33_SMOKE_CHECKLIST.md` before session 2.

The bundle zip is rewritten after every scene; no scene starts if it could not finish, with its zip, by 11 h (it prints
`DEFERRED <scene>`; nothing here runs a third session).{extra}"""

MD_S2 = """

**Before running: paste session 1's wheel key** (the `"wheel_key"` in session 1's `setup.json`, also its printed line
`wheel key <key> restored|built`) into `EXPECTED_WHEEL_KEY` in the first code cell. Empty stops the notebook there. A
different key, or a C3DGS checkout other than the pinned commit, puts counter first in this session's scenes."""

EXPECTED = r'''# Session 2 only: session 1's wheel key, from session 1's setup.json ("wheel_key") or its line "wheel key <key> ..."
EXPECTED_WHEEL_KEY = ""
if not EXPECTED_WHEEL_KEY.strip():
    raise RuntimeError("EXPECTED_WHEEL_KEY is empty: paste session 1's wheel key (setup.json 'wheel_key') into this "
                       "cell and run again (Amendment 21 j: counter re-runs if the key or C3DGS's build changed)")'''

SETUP = r'''import glob, json, os, shutil, subprocess, sys, threading, time
SESSION_T0 = time.time()  # the deadline guard's clock (the run cell)
PIN, REPO, C3DGS, WORK = "{commit}", "/tmp/gsplat", "/tmp/c3dgs", "/kaggle/working/r33"
def sh(cmd, cwd=None):
    print("$", cmd, flush=True); subprocess.run(cmd, shell=True, check=True, cwd=cwd)
if os.path.isdir("/usr/local/cuda/bin"):
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]; os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
sh(f"git clone --branch bench/gn-vq {fork} {{REPO}} && git -C {{REPO}} checkout -q {{PIN}}")
assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip().startswith(PIN)
sys.path[:0] = [f"{{REPO}}/kaggle", f"{{REPO}}/bench/gn"]
import torch
cap = ".".join(map(str, torch.cuda.get_device_capability(0)))  # "7.5" on a T4, as the E5-E7 keys
tree = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD:gsplat"], text=True).strip()
setup_rev = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD:setup.py"], text=True).strip()
key = f"{{tree[:12]}}-{{setup_rev[:8]}}-torch{{torch.__version__.replace('+', '_')}}-sm{{cap}}"
found = [p for p in glob.glob("/kaggle/input/**/wheels/" + key + "/gsplat-*.whl", recursive=True)]
wheel_dir = f"/kaggle/working/wheels/{{key}}"
os.makedirs(wheel_dir, exist_ok=True)
if found:
    shutil.copy(found[0], wheel_dir); print("restored wheel", found[0])
else:
    os.environ["MAX_JOBS"] = "2"; os.environ["TORCH_CUDA_ARCH_LIST"] = cap
    sh(f"{{sys.executable}} -m pip wheel -v --no-build-isolation --no-deps -w {{wheel_dir}} {{REPO}}")
sh(f"{{sys.executable}} -m pip install -q {{glob.glob(wheel_dir + '/gsplat-*.whl')[0]}} remotezip plyfile")
import e3q_c3dgs
build = e3q_c3dgs.build(sys.executable, C3DGS, torch.__version__, torch.version.cuda)
assert build["ok"], build["failed_step"]
os.makedirs(WORK, exist_ok=True)
json.dump({{"commit": PIN, "session": "{session}", "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0), "wheel_key": key, "wheel_restored": bool(found),
           "c3dgs_build": build}}, open(f"{{WORK}}/setup.json", "w"), indent=2, default=str)
print("wheel key", key, "restored" if found else "built", flush=True)'''

# Pure pieces, pasted verbatim into the run cell and executed by this module for the tests (no file at the pin needed).
HELPERS = r'''HIGH_S = 0.9 * 3600  # Amendment 21 l: about 0.5-0.9 h per scene; the high end for every scene
ZIP_S = 15 * 60  # the zip's allowance
LIMIT_S = 11 * 3600  # Kaggle stops at 12 h; an hour to spare


def may_start(elapsed_s, high_s=HIGH_S, zip_s=ZIP_S, limit_s=LIMIT_S):
    """A scene starts only if the elapsed time + its high estimate + the zip allowance stays within the limit."""
    return elapsed_s + high_s + zip_s <= limit_s


def rewrite_bundle(work, bundle_zip):
    """The zip of ``work`` written to a temporary name, then moved over ``bundle_zip`` (never a half-written zip)."""
    import os, shutil
    assert bundle_zip.endswith(".zip"), bundle_zip
    tmp = shutil.make_archive(bundle_zip[:-4] + ".tmp", "zip", work)
    os.replace(tmp, bundle_zip)
    return bundle_zip


def session_scenes(scenes, expected_key, key, build, c3dgs_commit):
    """Session 2's scene list (Amendment 21 j): counter first if the wheel key differs from session 1's or C3DGS's
    checkout is not the pinned commit; with the reasons."""
    why = []
    if (expected_key or "").strip() != key:
        why.append(f"wheel key {key} differs from session 1's {(expected_key or '').strip()!r}")
    head = (build or {}).get("head")
    if head != c3dgs_commit:
        why.append(f"C3DGS checkout {head!r} differs from the pinned C3DGS commit {c3dgs_commit}")
    scenes = list(scenes)
    if why and "counter" not in scenes:
        scenes = ["counter"] + scenes
    return scenes, why'''

RUN = r'''import traceback, types
import e3p_inria as ei, e5_data as ed, e6_scenes as es
SCENES = {scenes}  # the run order (Amendment 21 j); the scene list is what differs between the two session notebooks
{helpers}


{session_check}BUNDLE = "/kaggle/working/r33_{session}_bundle.zip"
STATUS = {{"session": "{session}", "scenes": list(SCENES), "changed": CHANGED, "high_s": HIGH_S, "zip_s": ZIP_S,
          "limit_s": LIMIT_S, "started_s": {{}}, "finished": {{}}, "deferred": []}}
ZIP_LOCK = threading.Lock()
def save_and_zip():
    with ZIP_LOCK:
        json.dump(STATUS, open(f"{{WORK}}/session_{session}.json", "w"), indent=2)
        rewrite_bundle(WORK, BUNDLE)
def prepare(scene):
    data, inria, model = f"/tmp/data/{{scene}}", f"/tmp/inria/{{scene}}", f"/tmp/model/{{scene}}"
    a = types.SimpleNamespace(scene=scene, data_dir=data, data_root="/tmp/data", dataset=es.DATASET[scene], keep_data=False)
    ed.ensure_data(a, es.DATA_FACTOR[scene])
    ei.fetch_scene(ei.ARCHIVE_URL, scene, inria, members=es.INRIA_PINS[scene])  # Amendment 15 note i's pins
    e3q_c3dgs.layout_model(inria, model)
    cfg = ei.parse_cfg_args(open(os.path.join(inria, "cfg_args")).read())
    return data, inria, model, cfg
def queue(gpu, scenes):
    for scene in scenes:
        elapsed = time.time() - SESSION_T0
        if not may_start(elapsed):
            print(f"DEFERRED {{scene}}: elapsed {{elapsed / 3600:.2f}} h + high estimate {{HIGH_S / 3600:.2f}} h + zip "
                  f"{{ZIP_S / 60:.0f}} min > {{LIMIT_S / 3600:.0f}} h", flush=True)
            STATUS["deferred"].append(scene); save_and_zip()
            continue
        STATUS["started_s"][scene] = elapsed
        dirs, outcome = [], None
        try:
            data, inria, model, cfg = prepare(scene)
            dirs = [data, inria, model]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            r = subprocess.run([sys.executable, f"{{REPO}}/kaggle/drafts/r33_cv_ratio.py", "--scene", scene, "--c3dgs", C3DGS,
                                "--model", model, "--source", data, "--images", cfg["images"], "--out", WORK, "--repo", REPO,
                                "--data_device", es.START_DEVICE[scene]], capture_output=True, text=True, env=env)
            log = r.stdout[-50000:] + r.stderr[-50000:]
            outcome = r.returncode
        except Exception:  # a failed download or layout: the scene fails, the next one starts
            log = traceback.format_exc()
            outcome = "prepare failed"
        open(f"{{WORK}}/log_{{scene}}.txt", "w").write(log)
        print(scene, "gpu", gpu, "exit", outcome, flush=True)
        print(log[-20000:], flush=True)
        for d in dirs or [f"/tmp/data/{{scene}}", f"/tmp/inria/{{scene}}", f"/tmp/model/{{scene}}"]:
            shutil.rmtree(d, ignore_errors=True)
        STATUS["finished"][scene] = {{"exit": outcome, "elapsed_s": time.time() - SESSION_T0}}
        save_and_zip()  # the latest zip holds every finished scene
        print(f"{{os.path.basename(BUNDLE)}} rewritten after {{scene}}", flush=True)
PARALLEL = False  # E5 ran its scenes one at a time for host RAM (Amendment 17 Note 1); True splits them over the two T4s
qs = [SCENES[0::2], SCENES[1::2]] if PARALLEL else [SCENES]
ts = [threading.Thread(target=queue, args=(i, q)) for i, q in enumerate(qs)]
[t.start() for t in ts]; [t.join() for t in ts]
save_and_zip()
if STATUS["deferred"]:
    print(f"DEFERRED (not run): {{STATUS['deferred']}}. A third session would be a departure from Amendment 21: this "
          "notebook only reports it.", flush=True)
for p in sorted(glob.glob(f"{{WORK}}/*/r33_*.json")):
    j = json.load(open(p)); print(os.path.basename(p), j.get("ratio"))'''

S1_CHECK = "CHANGED = []  # session 1 sets the key (Amendment 21 j)\n"
S2_CHECK = '''SCENES, CHANGED = session_scenes(SCENES, EXPECTED_WHEEL_KEY, key, build, e3q_c3dgs.C3DGS_COMMIT)
if CHANGED:
    print("WHEEL/BUILD CHANGED: counter re-runs (Amendment 21 j):", "; ".join(CHANGED), flush=True)
print("scenes, in run order:", SCENES, flush=True)
'''

exec(HELPERS, globals())  # the tests call the notebook's own functions


def cells_for(session, commit):
    name, title, scenes = SESSIONS[session]
    code = lambda src: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}  # noqa: E731
    cells = [{"cell_type": "markdown", "metadata": {},
              "source": MD.format(commit=commit, title=title, scenes=", ".join(scenes),
                                  extra=MD_S2 if session == "s2" else "")}]
    if session == "s2":
        cells.append(code(EXPECTED))
    cells.append(code(SETUP.format(commit=commit, fork=FORK_URL, session=session)))
    cells.append(code(RUN.format(scenes=repr(scenes), session=session, helpers=HELPERS,
                                 session_check=S2_CHECK if session == "s2" else S1_CHECK)))
    return cells


def build(commit):
    for session, (name, title, scenes) in SESSIONS.items():
        nb = {"cells": cells_for(session, commit),
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
              "nbformat": 4, "nbformat_minor": 5}
        out = os.path.join(HERE, name)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(nb, f, indent=1)
            f.write("\n")
        print(out)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "<commit>")
