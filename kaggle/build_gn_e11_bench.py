"""Generate E11's notebooks, one per session (kaggle/PREREG_GN.md Amendment 23 b, f, note 1): the notebooks are build
output; edit this file.

    python kaggle/build_gn_e11_bench.py <pin>

writes ``kaggle/gn_e11_bench_S1.ipynb`` and ``S2`` (S2 for a carried process only), titled "E11 OGC seed check S#", both
with ``PIN = "<pin>"``: the pin (note 1 a) is the last code commit of note 1's fixes; ``UNPINNED`` builds notebooks that
stop at their checkout (the code commits before the pin carry those). The plan, ``kaggle/e11_sessions.json``: S1 runs two
lanes at once, one per T4 (23 b: lane 0 bonsai, counter, truck, playroom; lane 1 kitchen, room, drjohnson); S2 has an
empty lane, so it runs only what S1 left unsettled (E7's carry-over, 23 f).

**E7's code cells, reused** (``build_gn_e7_bench.cells_for``, unchanged and imported, itself E5's cells with E7's
substitutions): every cell goes through ``subs``, exact substitutions each of which must occur the stated number of
times, so a change in E7's (or E5's) builder breaks this one instead of passing silently. What they change:
- the output directories (``gn11/``, ``gn11_work/``, ``e11_inria/``, ``/tmp/gn11_cache``), the bundle
  (``E11_bundle_S#.zip``, arcname ``gn11/``), the attempt file (``"e11": true``), the session plan, the job
  (``kaggle/gn_e11_scene.py``) and its scene module (``kaggle/e11_scenes.py``), and the deadline: 11 h after the
  notebook's start (23 f), not E5's 11.5 h;
- **the pin** (note 1 a, E10's form): step 3 checks out ``PIN``, not the branch's head, and asserts it before gsplat is
  installed and before any job;
- **the restore** (note 1 c) takes, per carried scene, the meta, the results CSV and the bundled call logs
  (``gn_e11_<scene>_*_ogc_seed.json``) from an earlier session's bundle (the dataset "E11 S# bundle");
- **the memory sampler** (note 1 g): ``start_monitor`` (step 1) appends the VM's available RAM and each GPU's memory to
  ``gn11/gn_e11_monitor_<session>.csv`` every 30 s, from before the lanes until just before the bundle; it never stops
  the run;
- **S2's carry-over** (note 5 ii; S2 only, so S1's notebook stays the one that ran, blob ``f67a2f00``): every (scene,
  half) planned for an earlier session whose output was restored, not settled there, in the plan's order, a scene with
  no restored meta (never started) included; with no earlier session's output restored, S2 stops before any job.
The lanes run at the same time, lane i on GPU i (E5's ``run_lanes``); a two-lane session runs no carried scene (E5's
rule), so a carry-over goes to S2.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_gn_e7_bench as b7  # noqa: E402

PLAN = json.load(open(os.path.join(HERE, "e11_sessions.json")))["sessions"]
SESSIONS = tuple(PLAN)
TITLE = "E11 OGC seed check"  # e11_scenes.TITLE
UNPINNED = "UNPINNED"
PIN_RE = re.compile(r"^(UNPINNED|[0-9a-f]{8,40})$")

MONITOR = '''

def start_monitor(path, interval_s=30.0):
    """Amendment 23 note 1 g: a sampler thread; every interval_s it appends one line to path (bundled): the time, the
    VM's available and total RAM (psutil) and each GPU's memory used and total (nvidia-smi, MiB). A failed sample writes
    its error in its line and the sampler goes on; a sampler that cannot start or dies is reported and the run goes on.
    Returns stop(): a last sample, then the thread stops."""
    import csv as _csv
    import threading

    cols = ["time", "t_s", "vm_available_bytes", "vm_total_bytes", "gpu_used_mib", "gpu_total_mib", "error"]
    t0 = time.time()

    def sample():
        row, errs = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "t_s": round(time.time() - t0, 1)}, []
        try:
            import psutil

            vm = psutil.virtual_memory()
            row.update(vm_available_bytes=vm.available, vm_total_bytes=vm.total)
        except Exception as e:  # noqa: BLE001
            errs.append(f"ram: {e}")
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
            gpus = [[int(x) for x in ln.split(",")] for ln in out.stdout.splitlines() if ln.strip()]
            if out.returncode != 0 or not gpus:
                raise RuntimeError(f"nvidia-smi exit {out.returncode}: {(out.stderr or out.stdout).strip()[-200:]}")
            row.update(gpu_used_mib=json.dumps([g[1] for g in gpus]), gpu_total_mib=json.dumps([g[2] for g in gpus]))
        except Exception as e:  # noqa: BLE001
            errs.append(f"gpu: {e}")
        row["error"] = "; ".join(errs)
        try:
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=cols)
                if new:
                    w.writeheader()
                w.writerow({k: row.get(k, "") for k in cols})
        except Exception as e:  # noqa: BLE001
            print(f"MONITOR: a sample was not written: {e}", flush=True)

    stop = threading.Event()

    def loop():
        try:
            while not stop.wait(interval_s):
                sample()
        except Exception as e:  # noqa: BLE001
            print(f"MONITOR STOPPED: {e}; the run goes on", flush=True)

    try:
        sample()
        th = threading.Thread(target=loop, name="e11_monitor", daemon=True)
        th.start()
    except Exception as e:  # noqa: BLE001
        print(f"MONITOR NOT STARTED: {e}; the run goes on", flush=True)
        return lambda: None

    def finish():
        try:
            stop.set()
            th.join(timeout=60)
            sample()
        except Exception as e:  # noqa: BLE001
            print(f"MONITOR: no last sample: {e}", flush=True)

    return finish

'''


# Amendment 23 note 5 (ii): S2's carry-over. E7's (E5's) function, as the pinned notebooks hold it, and its replacement
CARRY_OLD = '''def carried_scenes(out_dir, lanes):
    # Note 4 with Amendment 20 note 1: every half planned for an earlier session, not in this session's lane, of a
    # restored scene neither dropped nor stopped, with a process of that half not settled (or never started)
    plan = json.load(open(ASSIGNMENT))["sessions"]
    when = {(e["scene"], e["half"]): sid for sid, d in plan.items() for lane in d["lanes"] for e in lane}
    mine = {(e["scene"], e["half"]) for lane in lanes for e in lane}
    out = []
    for scene in es.SCENES:
        mp = f"{out_dir}/gn5_meta_{scene}.json"
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp))
        procs = m.get("processes") or {}
        for half in es.HALVES:
            sid = when.get((scene, half))
            if (scene, half) in mine or sid is None or list(plan).index(sid) >= list(plan).index(SESSION):
                continue
            keys = [es.process_key(p) for _, p in es.half_processes(scene, (half,))]
            if not m.get("dropped") and not m.get("stopped_17i") and not all((procs.get(k) or {}).get("settled")
                                                                              for k in keys):
                out.append({"scene": scene, "half": half})
    return out
'''
CARRY_NEW = '''def carried_scenes(out_dir, lanes):
    # Amendment 23 note 5 (ii): every (scene, half) planned for an earlier session whose output step 2 restored (FOUND),
    # not in this session's lane, in the plan's order, unless the scene's restored meta records it dropped or stopped or
    # every process of that half settled; a scene with no restored meta (never started) is carried. With no earlier
    # session's output restored, this session stops here, before any job.
    plan = json.load(open(ASSIGNMENT))["sessions"]
    order = list(plan)
    earlier = order[:order.index(SESSION)]
    found = {o["session"] for o in FOUND["outputs"]}
    restored = [sid for sid in earlier if sid in found]
    if earlier and not restored:
        raise RuntimeError(f"no earlier session's output was restored (planned before {SESSION}: {earlier}); attach the "
                           f"dataset 'E11 {earlier[-1]} bundle' (Amendment 23 note 5)")
    mine = {(e["scene"], e["half"]) for lane in lanes for e in lane}
    out = []
    for sid in restored:
        for lane in plan[sid]["lanes"]:
            for e in lane:
                entry = {"scene": e["scene"], "half": e["half"]}
                if (e["scene"], e["half"]) in mine or entry in out:
                    continue
                mp = f"{out_dir}/gn5_meta_{e['scene']}.json"
                if not os.path.exists(mp):
                    out.append(entry)  # never started (note 5 ii)
                    continue
                m = json.load(open(mp))
                procs = m.get("processes") or {}
                keys = [es.process_key(p) for _, p in es.half_processes(e["scene"], (e["half"],))]
                if not m.get("dropped") and not m.get("stopped_17i") and not all((procs.get(k) or {}).get("settled")
                                                                                  for k in keys):
                    out.append(entry)
    return out
'''
CARRY_MD_OLD = "session left unsettled; a process"
CARRY_MD_NEW = ("session left unsettled or never started, in the plan's order, and stops if no earlier session's output "
                "was restored\n(Amendment 23 note 5); a process")


def title(session: str) -> str:
    return f"{TITLE} {session}"


def subs(session: str, pin: str):
    """(old, new, count) for E7's code cells (E7's substitutions already applied); S2's carry-over (note 5) for every
    session after the first."""
    return _subs(session, pin) + ([(CARRY_OLD, CARRY_NEW, 1)] if session != SESSIONS[0] else [])


def _subs(session: str, pin: str):
    return [
        (f'SESSION = "{session}"  # Amendment 20 l: this notebook\'s session',
         f'SESSION = "{session}"  # Amendment 23: this notebook\'s session', 1),
        # the pin (note 1 a, E10's form)
        ('BRANCH = "bench/gn-vq"',
         f'BRANCH = "bench/gn-vq"\nPIN = "{pin}"  # Amendment 23 note 1 a: S1\'s lanes and any S2 run this commit', 1),
        ('git -C {SRC_DIR} checkout -q FETCH_HEAD ', 'git -C {SRC_DIR} checkout -q {PIN} ', 1),
        ('print("gsplat commit:", COMMIT)',
         'assert COMMIT.startswith(PIN), f"checked out {COMMIT}, not the pin {PIN} (Amendment 23 note 1 a)"\n'
         'print("gsplat commit:", COMMIT)', 1),
        ('GN5_OUT = f"{WORK}/gn7"  # E7 result files, E5\'s file names (bundled)',
         'GN5_OUT = f"{WORK}/gn11"  # E11 result files, E5\'s file names (bundled)', 1),
        ('GN5_WORK = f"{WORK}/gn7_work"', 'GN5_WORK = f"{WORK}/gn11_work"', 1),
        ('GN_CACHE = "/tmp/gn7_cache"', 'GN_CACHE = "/tmp/gn11_cache"', 1),
        ('INRIA_DIR = f"{WORK}/e7_inria"', 'INRIA_DIR = f"{WORK}/e11_inria"', 1),
        ('ASSIGNMENT = f"{SRC_DIR}/kaggle/e7_sessions.json"  # Amendment 20 note 1',
         'ASSIGNMENT = f"{SRC_DIR}/kaggle/e11_sessions.json"  # Amendment 23 b, f', 1),
        ('BUNDLE = f"{WORK}/E7_bundle_{SESSION}"', 'BUNDLE = f"{WORK}/E11_bundle_{SESSION}"', 1),
        # the memory sampler (note 1 g): its file and interval, the function, its start and stop around the lanes
        ('PREFLIGHT_FILE = f"{GN5_OUT}/gn5_ogc_preflight.json"\n',
         'PREFLIGHT_FILE = f"{GN5_OUT}/gn5_ogc_preflight.json"\n'
         'MONITOR_FILE = f"{GN5_OUT}/gn_e11_monitor_{SESSION}.csv"  # Amendment 23 note 1 g (bundled)\n'
         'MONITOR_S = 30.0\n', 1),
        ('def is_e5_file(name):\n', MONITOR.lstrip("\n") + '\ndef is_e5_file(name):\n', 1),
        ('try:\n    run_lanes(lane_jobs, progress=progress, start_cutoff_s=START_CUTOFF_S, sequential=SEQUENTIAL)\n'
         'finally:\n    print("log tails:", write_log_tails(jobs, GN5_OUT), flush=True)\n',
         'MONITOR_STOP = start_monitor(MONITOR_FILE, MONITOR_S)  # Amendment 23 note 1 g\n'
         'try:\n    run_lanes(lane_jobs, progress=progress, start_cutoff_s=START_CUTOFF_S, sequential=SEQUENTIAL)\n'
         'finally:\n    MONITOR_STOP()  # a last sample, then the sampler stops (before the bundle)\n'
         '    print("log tails:", write_log_tails(jobs, GN5_OUT), flush=True)\n', 1),
        ('return name.startswith("gn5_") or name.startswith("gn_e7_") or name.startswith("timings_")',
         'return name.startswith("gn5_") or name.startswith("gn_e11_") or name.startswith("timings_")', 1),
        ('def write_bundle(out_dir, bundle_path, arc="gn7"):', 'def write_bundle(out_dir, bundle_path, arc="gn11"):', 1),
        ('DEADLINE_S = 11.5 * 3600', 'DEADLINE_S = 11.0 * 3600  # Amendment 23 f: 11 h;', 1),
        # the restore: E11 outputs only, with their call logs (note 1 c)
        ('a = json.load(open(os.path.join(output_dir, "gn7", "gn5_attempt.json")))',
         'a = json.load(open(os.path.join(output_dir, "gn11", "gn5_attempt.json")))', 1),
        ('if not isinstance(a, dict) or not a.get("e7"):', 'if not isinstance(a, dict) or not a.get("e11"):', 1),
        ('elif name == "gn7" and depth > 0:', 'elif name == "gn11" and depth > 0:', 1),
        ('print(f"not restoring {dirpath}: not an E7 output of attempt {ATTEMPT}")',
         'print(f"not restoring {dirpath}: not an E11 output of attempt {ATTEMPT}")', 1),
        ('os.path.join(o["dir"], "gn7", "gn5_meta_*.json")', 'os.path.join(o["dir"], "gn11", "gn5_meta_*.json")', 1),
        ('        for f in (f"gn5_meta_{scene}.json", f"gn5_results_{scene}.csv"):\n',
         '        logs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(o["dir"], "gn11",\n'
         '                                                                         f"gn_e11_{scene}_*_ogc_seed.json")))\n'
         '        for f in [f"gn5_meta_{scene}.json", f"gn5_results_{scene}.csv"] + logs:  # Amendment 23 note 1 c\n', 1),
        ('src = os.path.join(o["dir"], "gn7", f)', 'src = os.path.join(o["dir"], "gn11", f)', 1),
        ('for sub, dst in (("e7_inria", INRIA_DIR),):', 'for sub, dst in (("e11_inria", INRIA_DIR),):', 1),
        ('json.dump({"e7": True, "session": SESSION, "attempt": ATTEMPT, "amendment": "PREREG_GN.md Amendment 20; note 1"},',
         'json.dump({"e11": True, "session": SESSION, "attempt": ATTEMPT, "amendment": "PREREG_GN.md Amendment 23"},', 1),
        # the build and the jobs
        ('kaggle/gn_e7_scene.py --build_only', 'kaggle/gn_e11_scene.py --build_only', 1),
        ('import e7_scenes as es', 'import e11_scenes as es', 1),
        ('raise RuntimeError(f"no {ASSIGNMENT}: Amendment 20 note 1 (the session plan) is committed before any E7 run")',
         'raise RuntimeError(f"no {ASSIGNMENT}: Amendment 23 (the session plan) is committed before any E11 run")', 1),
        ('raise RuntimeError(f"{bad} are not E7 halves (Amendment 20 c, j)")',
         'raise RuntimeError(f"{bad} are not E11 entries (Amendment 23 b)")', 1),
        ('PY, f"{SRC_DIR}/kaggle/gn_e7_scene.py", "--scene", scene, "--session", SESSION, "--halves", str(half),',
         'PY, f"{SRC_DIR}/kaggle/gn_e11_scene.py", "--scene", scene, "--session", SESSION, "--halves", str(half),', 1),
        ('name = f"gn_e7_{scene}_h{half}"', 'name = f"gn_e11_{scene}_h{half}"', 1),
        ('import gn_e7_scene as e5job', 'import gn_e11_scene as e5job', 1),
        ('raise RuntimeError(f"E7 job failed: {JOB_FAILED}; the bundle has its log tail")',
         'raise RuntimeError(f"E11 job failed: {JOB_FAILED}; the bundle has its log tail")', 1),
        ("From attached E7 outputs of this attempt (gn7/gn5_attempt.json:",
         "From attached E11 outputs of this attempt (gn11/gn5_attempt.json:", 1),
        ('# "e7" true and the same attempt, any session; Note 2 C6)',
         '# "e11" true and the same attempt, any session; Note 2 C6)', 1),
        ("# e7_inria/<scene>/; no work directory)", "# e11_inria/<scene>/; no work directory)", 1),
        ("# Step 7: the bundle (E7's csv / json files of gn7/; nothing of OGC's). e7_inria/ stays for a later session.",
         "# Step 7: the bundle (E11's csv / json files of gn11/; nothing of OGC's). e11_inria/ stays for a later session.", 1),
    ]


def markdown(session: str, pin: str) -> str:
    lanes = PLAN[session]["lanes"]
    earlier = [s for s in SESSIONS if SESSIONS.index(s) < SESSIONS.index(session)]
    attach = [("**\"E5p OGC dissection pilot\"**, attempt 2's version (pinned)",
               "`wheels/` only: the gsplat wheel for the image's torch, built if the image's key changed"),
              ("**\"E5p OGC source 49ccae72\"** (private dataset)", "OGC's code if the URL fails")]
    if earlier:
        attach.append((", ".join(f'**"E11 {s} bundle"**' for s in earlier) + " (private dataset: `E11_bundle_S#.zip` "
                       "unchanged; not the notebook's output, note 1 c)",
                       "its `gn11/`: each carried scene's meta, results and call logs, to run a deferred or deadline-cut "
                       "process (23 f)"))
    rows = "\n".join(f"| {a} | {b} |" for a, b in attach)
    plan = "; ".join(f"lane {i} (GPU {i}): " + (", ".join(f"**{e['scene']}**" for e in lane) or "none")
                     for i, lane in enumerate(lanes))
    md = _markdown(session, pin, rows, plan)
    if session != SESSIONS[0]:  # Amendment 23 note 5 (S1's notebook unchanged)
        if md.count(CARRY_MD_OLD) != 1:
            raise RuntimeError(f"the markdown's carry-over sentence occurs {md.count(CARRY_MD_OLD)} times, expected 1")
        md = md.replace(CARRY_MD_OLD, CARRY_MD_NEW)
    return md


def _markdown(session: str, pin: str, rows: str, plan: str) -> str:
    return rf"""
# {title(session)}

Kaggle notebook title: **{title(session)}** (`bench/gn-vq`, `kaggle/gn_e11_bench_{session}.ipynb`; Amendment 23).
Pinned commit: `{pin}` (Amendment 23 note 1 a: S1's lanes and any S2 run this commit; step 3 asserts the checkout).

`kaggle/PREREG_GN.md` **Amendment 23** registers E11, a fine-tuned OGC colour-VQ seed check (post hoc, sensitivity only):
per scene three processes at j = 0, process seed 0, with OGC's colour-VQ seed 0, 1 and 2 (`j0_p0_o0`-`o2`), each
saving `c3dgs` and `ogc_gram`, then fine-tuning `c3dgs_ft`, `ogc_gram_ft` (arm R) and `ogc_gram_ft_g` (arm G) by E7's
fork; the seed reaches OGC's `gram_kmeans` through `kaggle/e11_run.py` (23 c), and each process's call log, bundled as
`gn_e11_<scene>_<process>_a<attempt>_ogc_seed.json`, is checked (note 1 d). This session: {plan}; the lanes at the same
time, one scene at a time in each, with `kaggle/gn_e11_scene.py`. A one-lane session then runs any scene an earlier
session left unsettled; a process an earlier session settled is neither checked again nor rerun (note 1 c).

**No verdict here, no reading**: E11's quantities are computed locally from the committed bundle (23 e).

**OGC's code** (Amendment 18 c, note 3): the URL, then the private dataset "E5p OGC source 49ccae72", each verified by
HEAD `49ccae72` and tree `9feebced`; else `derived` (with which the seed check fails: 23 c). It stays in `/tmp`; the
bundle step refuses any file matching one of its paths or hashes, or holding a commit's author or committer line.

**Kaggle settings:** accelerator *GPU T4 x2*, Internet *on*.

| Attach | What this session takes from it |
|---|---|
{rows}

| Step | What |
|---|---|
| 1 | config, helpers (the pin; deadline 11 h after the notebook's start; the memory sampler) |
| 1b | OGC preflight: every source, one line each |
| 2 | restore: every `wheels/`; earlier E11 bundles of this attempt, scene by scene (meta, results, call logs) |
| 3 | install gsplat at the pin (the checkout asserted); `gn5_env_{session}.json` |
| 4 | build C3DGS once |
| 5 | the lanes (one per T4), then, in a one-lane session, the carried-over scenes; the sampler from before the lanes to the bundle (`gn_e11_monitor_{session}.csv`, every 30 s) |
| 6 | `gn5_summary_{session}.json`: per-scene parts, no reading |
| 7 | `E11_bundle_{session}.zip` (`_a<k>` for a 17 i rerun), arcname `gn11/` (the dataset "E11 {session} bundle"); raises last if a job crashed |
"""


def cells_for(session: str, pin: str):
    if not PIN_RE.match(pin):
        raise ValueError(f"pin {pin!r}: 8 to 40 lowercase hex digits of a commit, or {UNPINNED} (Amendment 23 note 1 a)")
    cells = b7.cells_for(session)
    assert cells[0]["cell_type"] == "markdown"
    cells[0] = {**cells[0], "source": markdown(session, pin).strip("\n")}
    for old, new, count in subs(session, pin):
        n = sum(c["source"].count(old) for c in cells if c["cell_type"] == "code")
        if n != count:
            raise RuntimeError(f"E7's builder changed: {old[:60]!r} occurs {n} times, expected {count}")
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
        raise SystemExit(f"usage: build_gn_e11_bench.py <pin: the last code commit of note 1's fixes, or {UNPINNED}>")
    for s in SESSIONS:
        build(os.path.join(HERE, f"gn_e11_bench_{s}.ipynb"), s, sys.argv[1])
