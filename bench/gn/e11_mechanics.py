"""E11's mechanics for one session's bundle (kaggle/drafts/E11_SMOKE_CHECKLIST.md with kaggle/PREREG_GN.md Amendment 23
note 1 h): every checklist item the bundle can show, scripted; no analysis value. Report only.

    .venv/Scripts/python.exe bench/gn/e11_mechanics.py <root> --session S1 --out <dir>

``<root>/<session>/gn11/`` is the session's bundle: before the ingest, ``E11_bundle_<session>.zip`` extracted under
``<root>/<session>/``; after it, the committed copy (``<root>`` = ``kaggle/gn_e11``). For S2 and later, ``<root>`` also
holds the earlier sessions' committed copies. Writes ``<dir>/e11_mechanics_<session>.json`` and ``.txt`` (``<dir>``
outside the bundles) and exits 1 if any check fails.

**Provenance.** Written on 2026-12-10, after E11 S1 ended. ``E11_bundle_S1.zip`` had reached this machine before this
file was committed, and Claude had not opened it. Dace's review had read the session's output and flagged the lane
problem (item h: GPU 1 idle), so this checker was written knowing that flag. It decides mechanics only and computes no
analysis value: no PSNR is printed, pooled or compared with a reference, and C3DGS's spread (note 1 f.1) is reported only
as zero or not (item e), its size being ``bench/gn/e11.py``'s quantity, computed after the ingest.

**FROZEN** from its commit, like ``bench/gn/e11.py``: it changes only through a dated note of Amendment 23 that names the
change. Its tests (``bench/gn/test_gn.py``, ``test_e11_mechanics_*``) use synthetic inputs only. **Changed once, by
Amendment 23 note 4 (2026-12-11):** item h's job end and overlap floor (below); nothing else.

The items (Dace's list of 2026-12-10; the checklist's sections in brackets):
- **a. The environment** [1, 2]: ``gn5_env_<S>.json``'s gsplat commit is the pin (note 2, the full hash), its wheel key
  note 2's, its GPU 2 x Tesla T4; every job's ``--commit`` and every row's ``gsplat_commit`` are the pin's first 12
  digits; C3DGS built at ``2a234af5`` (the declared ``<cstdint>`` retry its only nonzero step); ``gn5_attempt.json``
  E11's, attempt 1.
- **b. OGC's preflight** [2]: the source the chain uses is the URL or the dataset, not ``derived`` (with ``derived`` the
  seed check fails by design, 23 c), verified at HEAD ``49ccae72`` and tree ``9feebced``; each source's line reported;
  every scene's clone verified at both; every row's source and OGC commit.
- **c. Per process** [3, 5]: settled, outcome, attempts (device, kind, OOM, deadline cut), deferrals with their reasons,
  deadline cuts; the time rules: no job starts after 9.5 h (the notebook's start cutoff), no C3DGS run starts within the
  reserve of the 11 h deadline (10.5 h), and the guard (Amendment 17 Note 4 a with 23 f, note 1 e): a deferred process's
  high estimate is ``kaggle/e11_scenes.py``'s ``HIGH_S`` exactly and exceeded the time left; a process deferred behind
  names the first deferred one; every attempt that ran had its high estimate within the time left at its start. The
  times come from the deadline (the notebook's start + 11 h), the sampler's first line (just before the lanes) and the
  jobs' recorded run times (``timings_<S>.json``); the time base is checked against the timed setup steps. The seed
  record and the rows: **``bench/gn/e11.py``'s ``mechanics``** (the bundled call log of the kept attempt: present, at
  least one call, every call's seed and its ``ogc_seed`` v, agreeing with the meta's last ``ogc_seed_checks`` entry;
  every ok row of the kept attempt; arm G's ``frozen_changed`` empty), whose only accepted problem is a process that the
  meta records as deferred; beside it, per settled process: its five rows ok, each once (no config twice), arm R or G
  as E7's fork names them, arm G's ``e7_record`` arm G; the call log naming the attempt's fork config; no ``*_own`` row.
- **d. Completeness** [6]: exactly the expected files: the session's seven, per scene its meta and results, its log
  tail if its job ran in this session, a call log per attempt that ran (a deadline-cut attempt's is optional), a log
  tail per job the start cutoff skipped (``skipped_by_cutoff``, never started); CSV and JSON only, E11's names only, no
  e-mail address, no OGC marker, no commit header line; the summary per-scene parts only (no reading).
- **e. C3DGS's rows** [4, note 1 h]: per scene, whether each of the five rows is identical across the three processes
  (no value: zero spread or not); every row identical is the alarm.
- **f. Memory** [5]: per attempt, the C3DGS process's ``wrapper.max_memory_reserved`` and the steps' ``cuda_peak.reserved``
  against 15 GB (the checklist) and the GPU's total (``gn5_env``, 15.64 GB); the host RSS (the steps' ``host_rss``,
  job and children, and the wrapper's).
- **g. The sampler** [5, note 1 g]: ``gn_e11_monitor_<S>.csv``: its samples, the VM's minimum available RAM against 2 GB
  (a check), the failed samples and the gaps (an interval over two sampling periods: reported, not checks, as note 1 g
  makes a failed sample no stop), each GPU's used memory, the coverage of the lanes.
- **h. The lanes** [2, 5]: whether both GPUs carried work (a sample over 1,024 MiB used) and scenes overlapped, as
  ``kaggle/e11_sessions.json`` plans the session; if not, whether Amendment 17 Note 2 C11's fallback explains it: the
  VM's total RAM below the notebook's ``NOTE1_SESSION_RAM``, one GPU used, no overlap, the scenes in the plan's order.
  A job runs from its recorded start to its own recorded end, its last step's end in the session; two jobs overlap
  only if they intersect by more than 60 s (note 4: start plus the notebook's run time, which counts from the launch a
  few seconds earlier, made back-to-back jobs overlap by under a second).
- **i. ``checks_ok``** [3]: empty on ``uncompressed`` and the fine-tuned rows, ``True`` on the others, as on E7's
  committed rows (every ``kaggle/gn_e7/S*/gn7/gn5_results_*.csv``, its ok rows).
- **S2 and later** [7]: ``bench/gn/e11.py``'s ``load`` (every earlier copy's rows unchanged in the latest, no config
  twice); per scene carried from an earlier copy, that copy's settled processes with the same attempts and seed checks,
  and its call logs byte for byte.

**Not mechanized** (the bundle cannot show them; ``NOT_MECHANIZED``): no other Kaggle session ran and nothing was pushed
while this one ran [1]; Internet on and the attached inputs [1] (only through their effects: the URL source verified,
the wheel restored or built); the notebook imported from the commit note 2 names [1] (only the checkout: the env's
commit); the printed lines ("lanes in parallel", "gsplat commit:", "MONITOR NOT STARTED") [2] (through their effects:
items a, g and h); the fork config files [3] (``gn11_work/``, not bundled: their ``e11``, ``ogc_seed``, ``own_rows`` and
fine-tuned rows through the call log, which the wrapper writes only from an E11 config, and the rows); stopping at the
alarm [4] (Dace's); each lane's time against 23 h [5] (reported: a lower bound by its own statement, no check); the
ingest itself [6] (its own step); S2's dataset holding ``E11_bundle_S1.zip`` unchanged and S1's notebook output not
attached [7] (not in S2's bundle; the restored files' identity is checked instead); the size of C3DGS's spread [4] (not
computed here by design: note 1 f.1 is ``bench/gn/e11.py``'s).
"""

import argparse
import calendar
import csv
import io
import json
import os
import re
import sys
import time
from itertools import combinations
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
KAGGLE = os.path.join(REPO, "kaggle")
for _p in (HERE, KAGGLE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import e11  # noqa: E402  (the frozen analysis checker: its names, its load and its mechanics)

PIN = "498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8"  # Amendment 23 note 2
WHEEL_KEY = "33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5"  # note 2's gsplat tree and setup.py blob, the image's torch
GPU_NAME, GPU_COUNT = "Tesla T4", 2  # note 2
OGC_HEAD = "49ccae72e75eec9877354ed72074827531f7fd79"
OGC_TREE = "9feebced57d11c6204077baa717528952be811ce"
C3DGS = "2a234af5"
DEADLINE_S = 11.0 * 3600  # 23 f; the notebook's DEADLINE_S (the job's --deadline is the notebook's start + this)
RESERVE_S = 1800.0  # 23 f; the job's --reserve_s
START_CUTOFF_S = 9.5 * 3600  # the notebook's START_CUTOFF_S: no job starts later
BLOCK_S = 60.0  # the job's start_blocker: no C3DGS run with less than this left before the deadline less the reserve
VRAM_BOUND = 15e9  # the checklist's section 5
VM_MIN = 2e9  # 23 i(5); the checklist's section 5
MONITOR_S = 30.0  # note 1 g
WORK_MIB = 1024  # item h: a GPU carried work if a sample shows more than this used
OVERLAP_FLOOR_S = 60.0  # item h (Amendment 23 note 4): two jobs overlap only if they intersect by more than this
SETUP_KEYS = ("ogc_preflight_s", "restore_s", "install_s", "c3dgs_build_s")  # the notebook's timed steps before the lanes
BASE_TOL_S = (-5.0, 600.0)  # item c: the sampler's start less (deadline - 11 h) less the timed setup steps
STARTUP_TOL_S = (-5.0, 900.0)  # item c: a job's recorded start less its reconstructed launch
UNSURE_S = 300.0  # item c: a time rule within this of its bound, the wrong way, is reported, not failed
LANE_HOURS = {"S1": (8.15, 7.73)}  # 23 h: the lanes' estimate, a lower bound (reported only)
DECLARED_RETRY = ("diff_gaussian_rasterization", "diff_gaussian_rasterization_cstdint")  # E10's, E7's: the build's retry
E7_ROOT = os.path.join(KAGGLE, "gn_e7")
PLAN = os.path.join(KAGGLE, "e11_sessions.json")
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
OGC_MARKERS = (b"def gram_kmeans", b"PolyForm Noncommercial License", b"class VectorQuantize")
COMMIT_HEADER = re.compile(rb"(^|[\r\n\"])\s*(author|committer) [^\r\n]*<[^>\r\n]*>", re.M)  # the notebook's bundle guard
MONITOR_COLS = ["time", "t_s", "vm_available_bytes", "vm_total_bytes", "gpu_used_mib", "gpu_total_mib", "error"]
SCENES, SEEDS = e11.SCENES, e11.SEEDS
ROWS = ("c3dgs", "ogc_gram", "c3dgs_ft", "ogc_gram_ft", "ogc_gram_ft_g")  # 23 b, in the job's order
ARM = {"c3dgs_ft": "R", "ogc_gram_ft": "R", "ogc_gram_ft_g": "G"}  # E7's fork (Amendment 20 d, e)
UNCOMPRESSED = "uncompressed"
SESSION_FILES = ("gn5_attempt.json", "gn5_c3dgs_build.json", "gn5_env_{S}.json", "gn5_ogc_preflight.json",
                 "gn5_summary_{S}.json", "timings_{S}.json", "gn_e11_monitor_{S}.csv")
ITEMS = {"a": "the environment", "b": "OGC's preflight", "c": "per process: settling, deferrals, time rules, seed record "
         "and rows", "d": "completeness and hygiene", "e": "C3DGS's rows across the processes (the alarm)",
         "f": "memory per attempt", "g": "the sampler", "h": "the lanes", "i": "checks_ok against E7's convention",
         "s2": "an earlier session's copy carried (S2 and later)"}
NOT_MECHANIZED = [
    "[1] note 2's record and the notebook as the builder's output at the pin: the gate's "
    "test_build_gn_e11_bench_notebooks and note 2, not the bundle",
    "[1] no other Kaggle session ran and nothing was pushed while this one ran",
    "[1] Internet on and the attached inputs (only through their effects: the URL source verified, the wheel restored "
    "or built)",
    "[1] the notebook imported from the commit note 2 names (only the checkout: the env's gsplat commit)",
    "[2] the printed lines ('lanes in parallel', 'gsplat commit:', 'MONITOR NOT STARTED'): through their effects, items "
    "a, g and h",
    "[3] the fork config files (gn11_work/, not bundled): their e11, ogc_seed, own_rows and fine-tuned rows through the "
    "call log (written only from an E11 config) and the rows",
    "[4] stopping at the alarm (Dace's)",
    "[5] each lane's time against 23 h (reported: a lower bound by its own statement)",
    "[6] the ingest itself (its own step)",
    "[7] S2's dataset holding E11_bundle_S1.zip unchanged, and S1's notebook output not attached (not in S2's bundle; "
    "the restored files' identity is checked instead)",
    "[4] the size of C3DGS's spread (by design: note 1 f.1 is bench/gn/e11.py's)",
]


# --------------------------------------------------------------------------------------------------------- helpers
def _utc(ts: str) -> float:
    """A job's or the sampler's local time string (time.strftime; the Kaggle VM runs UTC) as epoch seconds."""
    return float(calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%S")))


def _read_csv(path: str) -> List[Dict]:
    with open(path, "rb") as f:
        return list(csv.DictReader(io.StringIO(f.read().decode("utf-8"), newline="")))


def _json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _rel(path: str) -> str:
    """The path from the repository's root where it is inside it (another drive or outside: as given)."""
    try:
        rel = os.path.relpath(path, REPO)
    except ValueError:
        return path
    return path if rel.startswith("..") else rel.replace(os.sep, "/")


def _scene_of_tail(name: str) -> Optional[str]:
    m = re.fullmatch(r"gn_e11_(.+)_h0_log_tail\.json", name)
    return m.group(1) if m else None


def note1_threshold(session: str, kaggle_dir: str = KAGGLE) -> int:
    """The session notebook's ``NOTE1_SESSION_RAM`` (Amendment 17 Note 2 C11's threshold, as the notebook holds it)."""
    nb = _json(os.path.join(kaggle_dir, f"gn_e11_bench_{session}.ipynb"))
    code = "\n".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                     for c in nb["cells"] if c["cell_type"] == "code")
    (v,) = re.findall(r"^NOTE1_SESSION_RAM = ([0-9_]+)", code, re.M)
    return int(v.replace("_", ""))


def high_s() -> Dict[str, float]:
    """23 f's high estimate per scene, as the job used it (``kaggle/e11_scenes.py``: note 1 e, no CPU ratio)."""
    import e11_scenes as es

    return dict(es.HIGH_S)


def checks_ok_convention(paths: List[str]) -> Dict[str, Dict[str, int]]:
    """{class: {checks_ok value: count}} over the ok rows of the given results CSVs; class ``uncompressed``,
    ``fine-tuned`` (an arm named) or ``unfine-tuned``."""
    out: Dict[str, Dict[str, int]] = {}
    for p in paths:
        for r in _read_csv(p):
            if r.get("status") != "ok":
                continue
            cls = (UNCOMPRESSED if r.get("config") == UNCOMPRESSED else
                   "fine-tuned" if (r.get("arm") or "") != "" else "unfine-tuned")
            d = out.setdefault(cls, {})
            d[r.get("checks_ok", "<absent>")] = d.get(r.get("checks_ok", "<absent>"), 0) + 1
    return out


# ------------------------------------------------------------------------------------------------------ the bundle
def load_bundle(root: str, S: str) -> Dict:
    g = os.path.join(root, S, "gn11")
    names = sorted(os.listdir(g))
    B = {"dir": g, "names": names, "unreadable": [], "metas": {}, "rows": {}, "tails": {}, "logs": {}}

    def get(name, how):
        p = os.path.join(g, name)
        if name not in names:
            return None
        try:
            return how(p)
        except Exception as e:  # noqa: BLE001  (reported as a failed check)
            B["unreadable"].append(f"{name}: {type(e).__name__}: {e}")
            return None

    for key, f in (("attempt", "gn5_attempt.json"), ("build", "gn5_c3dgs_build.json"), ("env", f"gn5_env_{S}.json"),
                   ("pre", "gn5_ogc_preflight.json"), ("summary", f"gn5_summary_{S}.json"),
                   ("timings", f"timings_{S}.json")):
        B[key] = get(f, _json)
    B["monitor"] = get(f"gn_e11_monitor_{S}.csv", _read_csv)
    if B["monitor"] is not None:
        with open(os.path.join(g, f"gn_e11_monitor_{S}.csv"), newline="", encoding="utf-8") as f:
            B["monitor_cols"] = next(csv.reader(f), [])
    for n in names:
        if n.startswith("gn5_meta_") and n.endswith(".json"):
            m = get(n, _json)
            if m is not None:
                B["metas"][n[len("gn5_meta_"):-len(".json")]] = m
        elif n.startswith("gn5_results_") and n.endswith(".csv"):
            rr = get(n, _read_csv)
            if rr is not None:
                B["rows"][n[len("gn5_results_"):-len(".csv")]] = rr
        elif _scene_of_tail(n):
            t = get(n, _json)
            if t is not None:
                B["tails"][_scene_of_tail(n)] = t
        elif n.endswith("_ogc_seed.json"):
            lg = get(n, _json)
            if lg is not None:
                B["logs"][n] = lg
    return B


def _ran_here(m: Dict, S: str) -> bool:
    return any(s.get("session") == S for s in m.get("sessions", []))


def _steps_of(m: Dict, att_name: str) -> List[Dict]:
    pat = re.compile(rf"(^|_){re.escape(att_name)}($|_)")
    return [s for s in m.get("steps", []) if pat.search(s.get("name", ""))]


def _step(m: Dict, name: str) -> Optional[Dict]:
    return next((s for s in m.get("steps", []) if s.get("name") == name), None)


def job_end(m: Dict, start: float) -> float:
    """Item h (Amendment 23 note 4): a job's own recorded end, the end (timestamp + time) of its last step recorded from
    its start on (an earlier session's steps of a carried scene come before it); its start if it recorded none."""
    ends = [_utc(s["timestamp"]) + float(s.get("time_s") or 0.0) for s in m.get("steps", [])
            if s.get("timestamp") and _utc(s["timestamp"]) >= start - 1.0]
    return max(ends, default=start)


# ------------------------------------------------------------------------------------------------------- the checks
def run(root: str, session: str, e7_root: str = E7_ROOT, plan_path: str = PLAN, kaggle_dir: str = KAGGLE) -> Dict:
    S = session
    rec: Dict = {"session": S, "bundle": os.path.join(root, S, "gn11"), "items": {k: {"title": t, "checks": [],
                                                                                        "facts": {}}
                                                                                    for k, t in ITEMS.items()},
                 "not_mechanized": NOT_MECHANIZED}
    fails: List[str] = []
    notes: List[str] = []

    def check(item: str, ok, what: str) -> bool:
        rec["items"][item]["checks"].append({"ok": bool(ok), "what": what})
        if not ok:
            fails.append(f"{item}: {what}")
        return bool(ok)

    def fact(item: str, key: str, value):
        rec["items"][item]["facts"][key] = value

    def note(item: str, what: str):
        notes.append(f"{item}: {what}")

    B = load_bundle(root, S)
    check("d", not B["unreadable"], f"every file reads ({B['unreadable']})")
    metas, rowsets, tails, logs = B["metas"], B["rows"], B["tails"], B["logs"]
    order = [s for s in SCENES if s in metas]
    ran = [s for s in order if _ran_here(metas[s], S)]
    skipped = [s for s in SCENES if s in tails and tails[s].get("skipped_by_cutoff")]
    plan = _json(plan_path)["sessions"]
    lanes = [[e["scene"] for e in lane] for lane in plan[S]["lanes"]]
    HIGH = high_s()
    env = B["env"] or {}
    timings = B["timings"] or {}
    mon = B["monitor"] or []

    # ---------------------------------------------------------------------------------------------- a. environment
    gpu = env.get("gpu") or {}
    check("a", env.get("gsplat_commit") == PIN, f"gn5_env_{S}.json: gsplat commit {env.get('gsplat_commit')} is the pin "
                                               f"{PIN}")
    check("a", env.get("session") == S, f"gn5_env_{S}.json: session {env.get('session')}")
    check("a", env.get("wheel_key") == WHEEL_KEY, f"wheel key {env.get('wheel_key')} is note 2's {WHEEL_KEY}")
    check("a", gpu.get("name") == GPU_NAME and gpu.get("count") == GPU_COUNT,
          f"GPU {gpu.get('name')} x {gpu.get('count')} is {GPU_COUNT} x {GPU_NAME}")
    jobs_commit = {s: [x.get("commit") for x in metas[s].get("sessions", []) if x.get("session") == S] for s in ran}
    check("a", all(c == [PIN[:12]] for c in jobs_commit.values()),
          f"every job of {S} ran with --commit {PIN[:12]} ({jobs_commit})")
    row_commits = sorted({r.get("gsplat_commit", "<absent>") for rr in rowsets.values() for r in rr})
    check("a", row_commits == [PIN[:12]], f"every row's gsplat_commit is {PIN[:12]} ({row_commits})")
    build = B["build"] or {}
    rcs = [(s.get("name"), s.get("returncode")) for s in build.get("steps", [])]
    bad = [x for x in rcs if x[1] != 0]
    check("a", build.get("ok") is True and str(build.get("commit", "")).startswith(C3DGS) and build.get("failed_step") is None
          and (bad == [] or (bad == [(DECLARED_RETRY[0], 1)] and (DECLARED_RETRY[1], 0) in rcs
                             and any("cstdint" in str(d) for d in build.get("deviations", [])))),
          f"C3DGS built at {C3DGS}, the declared <cstdint> retry its only nonzero step ({bad})")
    att = B["attempt"] or {}
    check("a", att.get("e11") is True and att.get("session") == S and att.get("attempt") == 1,
          f"gn5_attempt.json: e11 true, session {S}, attempt 1 ({att})")
    fact("a", "gpu", gpu)
    fact("a", "torch", env.get("torch"))
    fact("a", "wheel_restored", env.get("wheel_restored"))
    fact("a", "wheel_built_s", timings.get("gsplat_wheel_build_s"))
    fact("a", "c3dgs_build_nonzero_steps", bad)

    # ---------------------------------------------------------------------------------------------------- b. OGC
    pre = B["pre"] or {}
    lines = pre.get("lines") or []
    src_ok = {}
    for src in ("url", "dataset"):
        ls = [x for x in lines if x.startswith(f"OGC PREFLIGHT {src}")]
        src_ok[src] = len(ls) == 1 and re.search(r"\sok\s", ls[0]) is not None and OGC_HEAD in ls[0] and OGC_TREE in ls[0]
        fact("b", f"line_{src}", ls)
    srcs = {s.get("source"): s for s in pre.get("sources", [])}
    for src, s in srcs.items():
        src_ok[src] = src_ok.get(src, False) and bool(s.get("ok")) and s.get("head") == OGC_HEAD and s.get("tree") == OGC_TREE
    first = pre.get("first_ok")
    check("b", first in ("url", "dataset"), f"the chain uses {first}: the URL or the dataset, not derived (23 c)")
    check("b", src_ok.get(first, False), f"the chain's source {first} verified at HEAD {OGC_HEAD[:8]} and tree "
                                         f"{OGC_TREE[:8]}")
    check("b", pre.get("commit_pinned") == OGC_HEAD and pre.get("tree_pinned") == OGC_TREE, "the preflight's pins")
    fact("b", "first_ok", first)
    fact("b", "sources_ok", src_ok)
    fact("b", "both_sources_ok", bool(src_ok.get("url")) and bool(src_ok.get("dataset")))
    per_scene_src = {}
    for s in order:
        m = metas[s]
        oc = m.get("ogc_clone") or {}
        per_scene_src[s] = m.get("ogc_sources")
        check("b", oc.get("verified") is True and oc.get("head") == OGC_HEAD and oc.get("tree") == OGC_TREE
              and m.get("ogc_source") in ("url", "dataset") and m.get("ogc_commit") == OGC_HEAD,
              f"{s}: OGC's clone verified at HEAD and tree, source {m.get('ogc_source')}")
        rs = {(r.get("ogc_source"), r.get("ogc_commit")) for r in rowsets.get(s, [])}
        check("b", all(a in ("url", "dataset") and c == OGC_HEAD for a, c in rs),
              f"{s}: every row's OGC source and commit ({sorted(rs)})")
    fact("b", "scene_sources", per_scene_src)

    # ---------------------------------------------------------------------------------------- c. per process, rules
    deadlines = sorted({float(metas[s]["deadline"]) for s in ran if metas[s].get("sessions", [{}])[-1].get("session") == S})
    check("c", len(deadlines) == 1 or (len(deadlines) == 2 and deadlines[1] - deadlines[0] <= 1.0),
          f"one deadline for the session's jobs ({deadlines})")
    D = deadlines[0] if deadlines else None
    T0 = D - DEADLINE_S if D is not None else None
    reserves = sorted({metas[s].get("reserve_s") for s in ran})
    check("c", reserves in ([RESERVE_S], []), f"the reserve {reserves} is {RESERVE_S:.0f} s (23 f)")
    mon_t0 = _utc(mon[0]["time"]) if mon else None
    setup = sum(float(timings.get(k) or 0.0) for k in SETUP_KEYS)
    base = (mon_t0 - T0 - setup) if (mon_t0 is not None and T0 is not None) else None
    time_ok = check("c", base is not None and BASE_TOL_S[0] <= base <= BASE_TOL_S[1],
                    f"the time base: the sampler's first line less (the deadline - 11 h) less the timed setup steps "
                    f"({setup:.0f} s) is {base if base is None else round(base, 1)} s, within {BASE_TOL_S}")
    fact("c", "notebook_start_utc", None if T0 is None else time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(T0)))
    fact("c", "sampler_start_h", None if T0 is None or mon_t0 is None else (mon_t0 - T0) / 3600)
    fact("c", "setup_s", setup)
    fact("c", "time_base_residual_s", base)
    ram_totals = sorted({int(r["vm_total_bytes"]) for r in mon if r.get("vm_total_bytes", "") != ""})
    threshold = note1_threshold(S, kaggle_dir)
    sequential = bool(ram_totals) and ram_totals[0] < threshold
    flat = [s for lane in lanes for s in lane]
    carried = [s for s in SCENES if (s in ran or s in skipped) and s not in flat]
    if len(lanes) == 1:
        queues = [lanes[0] + carried]
    elif sequential:
        queues = [flat]
    else:
        queues = [list(lane) for lane in lanes]
    start_of = {s: _utc(next(x for x in metas[s]["sessions"] if x.get("session") == S)["started"]) for s in ran}
    elapsed = {s: timings.get(f"gn_e11_{s}_h0_s") for s in ran}
    check("c", all(isinstance(v, (int, float)) for v in elapsed.values()),
          f"a recorded run time for every job that ran ({elapsed})")
    timeline, cutoff_rows = {}, []
    for qi, q in enumerate(queues):
        started = sorted([s for s in q if s in ran], key=lambda s: start_of[s])
        planned = [s for s in q if s in ran]
        check("c", started == planned or len(lanes) == 1,
              f"queue {qi}: the jobs started in the plan's order ({started} against {planned})")
        t = mon_t0
        for s in started:
            launch = t
            delay = start_of[s] - launch if launch is not None else None
            timeline[s] = {"queue": qi, "launch_h": None if T0 is None or launch is None else (launch - T0) / 3600,
                           "start_h": None if T0 is None else (start_of[s] - T0) / 3600,
                           "run_s": elapsed[s], "startup_s": delay}
            check("c", delay is not None and STARTUP_TOL_S[0] <= delay <= STARTUP_TOL_S[1],
                  f"{s}: its recorded start less its reconstructed launch is {delay if delay is None else round(delay)} s")
            if T0 is not None and launch is not None:
                hi = min(start_of[s], launch + 30.0) - T0
                if hi <= START_CUTOFF_S:
                    cutoff_rows.append((s, "started", "honoured", hi / 3600))
                elif launch - T0 > START_CUTOFF_S + UNSURE_S:
                    cutoff_rows.append((s, "started", "VIOLATED", (launch - T0) / 3600))
                else:
                    cutoff_rows.append((s, "started", "within the clock's uncertainty", (launch - T0) / 3600))
            t = (t + float(elapsed[s] or 0.0)) if t is not None else None
        for s in [s for s in q if s in skipped]:
            if T0 is None or t is None:
                cutoff_rows.append((s, "skipped", "not determinable", None))
                continue
            when = t - T0  # the queue freed (the last started job's end), when the cutoff was read
            verdict = ("honoured" if when > START_CUTOFF_S else
                       "VIOLATED" if when + 30.0 + UNSURE_S <= START_CUTOFF_S else "within the clock's uncertainty")
            cutoff_rows.append((s, "skipped", verdict, when / 3600))
        fact("c", f"queue_{qi}", {"scenes": q, "ran": started, "skipped": [s for s in q if s in skipped],
                                  "run_h": sum(float(elapsed[s] or 0.0) for s in started) / 3600})
    for s, what, verdict, h in cutoff_rows:
        if not time_ok:
            note("c", f"9.5 h cutoff: {s} {what}: not checked (the time base fails)")
            continue
        check("c", verdict != "VIOLATED", f"9.5 h cutoff: {s} {what} at {h if h is None else round(h, 3)} h: {verdict}")
        if verdict not in ("honoured", "VIOLATED"):
            note("c", f"9.5 h cutoff: {s} {what}: {verdict}")
    fact("c", "cutoff_9_5h", cutoff_rows)
    for s in skipped:
        t_ = tails[s]
        check("c", s not in ran and t_.get("exit_code") is None and t_.get("lines_total") == 0,
              f"{s}: skipped by the start cutoff, never started (no job of {S}, no exit code, an empty log)")
    fact("c", "timeline", timeline)
    fact("c", "lane_estimate_h_23h", LANE_HOURS.get(S))

    probs_by_scene = {}
    data = {}
    proc_facts: Dict = {}
    deferred_list = []
    for s in order:
        m = metas[s]
        procs = m.get("processes") or {}
        rr = rowsets.get(s, [])
        by: Dict[str, List[Dict]] = {}
        for r in rr:
            by.setdefault(r.get("config"), []).append(r)
        dup = sorted(c for c, v in by.items() if len(v) > 1 and c != UNCOMPRESSED)
        check("c", not dup, f"{s}: no config twice (note 1 c) ({dup})")
        unc_ok = [r for r in by.get(UNCOMPRESSED, []) if r.get("status") == "ok"]
        check("c", len(unc_ok) == 1, f"{s}: one ok uncompressed row ({len(unc_ok)})")
        own = sorted(c for c in by if c.endswith("_own"))
        check("c", not own, f"{s}: no *_own row (own_rows [], 23 b) ({own})")
        data[s] = {"session": S, "dir": B["dir"], "rows": {c: v[-1] for c, v in by.items()}, "meta": m}
        first_deferred = None
        pf = {}
        for v in SEEDS:
            key = e11.process_key(v)
            pr = procs.get(key)
            if pr is None:
                check("c", False, f"{s} {key}: no process record")
                continue
            atts = pr.get("attempts", [])
            f = {"settled": pr.get("settled"), "outcome": pr.get("outcome"), "outcome_e11": pr.get("outcome_e11"),
                 "final_attempt": pr.get("final_attempt"), "settled_in": pr.get("session"),
                 "attempts": [{k: a.get(k) for k in ("attempt", "session", "device", "kind", "oom", "deadline_cut",
                                                     "results_exist", "primary_missing", "status")} for a in atts],
                 "deferred": pr.get("deferred")}
            pf[key] = f
            dfr = pr.get("deferred")
            if pr.get("settled"):
                check("c", dfr is None, f"{s} {key}: settled with no deferral left")
                k = pr.get("final_attempt")
                if pr.get("outcome") != "not_run":
                    for row in ROWS:
                        cfg = e11.config(row, v)
                        got = by.get(cfg, [])
                        ok = len(got) == 1 and got[0].get("status") == "ok" and str(got[0].get("attempt")) == str(k)
                        check("c", ok, f"{s} {cfg}: ok, once, of the kept attempt {k} "
                                       f"({[(x.get('status'), x.get('attempt')) for x in got]})")
                        if row in ARM and got:
                            check("c", got[0].get("arm") == ARM[row], f"{s} {cfg}: arm {got[0].get('arm')} is {ARM[row]}")
                        if row == "ogc_gram_ft_g" and got and got[0].get("status") == "ok":
                            er = json.loads(got[0].get("e7_record") or "{}")
                            arm_rec = (er.get("e7") or {}).get("arm")
                            check("c", arm_rec == "G" and "frozen_changed" in er and not er["frozen_changed"],
                                  f"{s} {cfg}: e7_record's arm {arm_rec}, frozen_changed "
                                  f"{er.get('frozen_changed', '<absent>')!r} (arm G's guard, 23 g)")
                    lg = logs.get(e11.call_log_name(s, key, k)) or {}
                    calls = lg.get("calls", [])
                    check("c", lg.get("fork_config") == f"{key}_a{k}_fork.json" and len(calls) >= 1,
                          f"{s} {key}: the kept attempt's call log names its fork config and holds "
                          f"{len(calls)} call(s)")
                    f["call_log"] = {"n_calls": len(calls), "seeds": sorted({c.get("seed") for c in calls}, key=str),
                                     "ogc_seed": lg.get("ogc_seed"), "K": sorted({c.get("K") for c in calls}, key=str)}
                    last = ((m.get("ogc_seed_checks") or {}).get(key) or [None])[-1] or {}
                    f["seed_check"] = {x: last.get(x) for x in ("attempt", "ok", "log", "n_calls", "seeds", "log_seed")}
            else:
                ok = isinstance(dfr, dict) and bool(dfr.get("reason")) and dfr.get("session") == S
                check("c", ok, f"{s} {key}: not settled, so deferred in {S} with a reason ({dfr})")
                if not ok:
                    continue
                deferred_list.append({"scene": s, "process": key, "reason": dfr["reason"]})
                here_atts = [a for a in atts if a.get("session") == S]
                if "high_s" in dfr:
                    want = f"deadline guard (Note 4 a): high estimate {dfr['high_s']:,.0f} s > {dfr['left_s']:,.0f} s left"
                    check("c", dfr["high_s"] == HIGH[s] and dfr["high_s"] > dfr["left_s"] and dfr["reason"] == want
                          and first_deferred is None,
                          f"{s} {key}: the guard deferred it: high estimate {dfr['high_s']:,.1f} s (HIGH_S "
                          f"{HIGH[s]:,.1f} s, 23 f) > {dfr['left_s']:,.1f} s left")
                    if T0 is not None:
                        f["deferred_at_h"] = (D - RESERVE_S - dfr["left_s"] - T0) / 3600
                        sk = _step(m, f"process_{key}")
                        f["skip_step_at_h"] = None if sk is None else (_utc(sk["timestamp"]) - T0) / 3600
                    first_deferred = first_deferred or key
                elif dfr["reason"].startswith("an earlier process of the scene ("):
                    want = f"an earlier process of the scene ({first_deferred}) is deferred (Note 4 a; 17 d's order)"
                    check("c", first_deferred is not None and dfr["reason"] == want and not here_atts,
                          f"{s} {key}: deferred behind {first_deferred} (Note 4 a; 17 d's order), not started in {S}")
                elif dfr["reason"].startswith("deadline-cut (Note 4 b)"):
                    cut = [a for a in atts if a.get("deadline_cut")]
                    check("c", len(cut) >= 1 and any(c.get("process") == key for c in m.get("deadline_cuts", [])),
                          f"{s} {key}: deadline-cut (Note 4 b), recorded in deadline_cuts")
                    first_deferred = first_deferred or key
                else:
                    note("c", f"{s} {key}: deferred: {dfr['reason']}")
                    first_deferred = first_deferred or key
            # every attempt of this session that ran: the 10.5 h rule and the guard at its start
            for a in atts:
                if a.get("session") != S or T0 is None:
                    continue
                st = _step(m, f"c3dgs_{a.get('name')}")
                if st is None:
                    check("c", False, f"{s} {a.get('name')}: no C3DGS step record")
                    continue
                ts = _utc(st["timestamp"])
                left = D - RESERVE_S - ts
                late = "honoured" if left >= BLOCK_S + 1 else ("VIOLATED" if left < -UNSURE_S else
                                                                 "within the clock's uncertainty")
                g_margin = left - HIGH[s]
                gv = "honoured" if g_margin >= 1 else ("VIOLATED" if g_margin < -UNSURE_S else
                                                       "within the clock's uncertainty")
                f.setdefault("attempt_rules", {})[a.get("name")] = {
                    "c3dgs_start_h": (ts - T0) / 3600, "left_s": left, "high_s": HIGH[s], "rule_10_5h": late,
                    "guard": gv}
                if not time_ok:
                    note("c", f"{s} {a.get('name')}: the 10.5 h rule and the guard not checked (the time base fails)")
                    continue
                check("c", late != "VIOLATED", f"{s} {a.get('name')}: C3DGS started at {(ts - T0) / 3600:.3f} h, "
                                               f"{left:,.0f} s before 10.5 h: {late}")
                check("c", gv != "VIOLATED", f"{s} {a.get('name')}: the guard at its start: {left:,.0f} s left against "
                                             f"the high estimate {HIGH[s]:,.0f} s: {gv}")
                for v_ in (late, gv):
                    if v_ not in ("honoured", "VIOLATED"):
                        note("c", f"{s} {a.get('name')}: {v_}")
        cuts = m.get("deadline_cuts", [])
        proc_facts[s] = {"processes": pf, "done": m.get("done"), "missing_or_failed": m.get("missing_or_failed"),
                         "unsettled": m.get("unsettled_processes"), "deviations": m.get("deviations"),
                         "failed_steps": m.get("failed_steps"), "skipped_steps": m.get("skipped_steps"),
                         "deadline_cuts": cuts, "rows_ok": sum(1 for r in rr if r.get("status") == "ok")}
        if m.get("dropped") or m.get("stopped_17i"):
            note("c", f"{s}: dropped {m.get('dropped')}, stopped {m.get('stopped_17i')}")
    probs = e11.mechanics(data)  # bench/gn/e11.py: the seed record, the kept attempt, arm G's guard
    accepted = []
    for p in probs:
        mm = re.fullmatch(r"(\S+) (j0_p0_o\d): not settled \(session (\S+)\)", p)
        dfr = (((metas.get(mm.group(1)) or {}).get("processes") or {}).get(mm.group(2)) or {}).get("deferred") if mm else None
        if mm and isinstance(dfr, dict):
            accepted.append(p)
        else:
            check("c", False, f"bench/gn/e11.py mechanics: {p}")
    fact("c", "e11_mechanics_problems", probs)
    fact("c", "e11_mechanics_accepted_as_deferred", accepted)
    fact("c", "processes", proc_facts)
    fact("c", "deferred_for_a_later_session", deferred_list)
    fact("c", "call_logs", len(logs))

    # ---------------------------------------------------------------------------------------------- d. completeness
    want = {f.format(S=S) for f in SESSION_FILES}
    optional = set()
    for s in order:
        want |= {f"gn5_meta_{s}.json", f"gn5_results_{s}.csv"}
        for key, pr in (metas[s].get("processes") or {}).items():
            for a in pr.get("attempts", []):
                (optional if a.get("deadline_cut") else want).add(e11.call_log_name(s, key, a.get("attempt")))
    want |= {f"gn_e11_{s}_h0_log_tail.json" for s in ran + skipped}
    names = set(B["names"])
    missing, extra = sorted(want - names), sorted(names - want - optional)
    check("d", not missing, f"no expected file missing ({missing})")
    check("d", not extra, f"no file beyond the expected ones ({extra})")
    fact("d", "files", len(names))
    fact("d", "call_logs", sorted(n for n in names if n.endswith("_ogc_seed.json")))
    for s in ran:
        t_ = tails.get(s) or {}
        last = (t_.get("tail") or [""])[-1]
        okline = last == f"[{s}] E5 job DONE" if metas[s].get("done") else last.startswith(f"[{s}] E5 job FINISHED:")
        check("d", t_.get("exit_code") == 0 and not t_.get("skipped_by_cutoff") and okline,
              f"{s}: its job exited 0 and its log ends as its meta's done ({metas[s].get('done')}) says: {last!r}")
    exts = sorted({os.path.splitext(n)[1] for n in names})
    blobs = {n: _bytes(os.path.join(B["dir"], n)) for n in names}
    hits = sorted(n for n, x in blobs.items() if EMAIL.search(x))
    marks = sorted(n for n, x in blobs.items() if any(k in x for k in OGC_MARKERS))
    heads = sorted(n for n, x in blobs.items() if COMMIT_HEADER.search(x))
    foreign = sorted(n for n in names if not (n.startswith(("gn5_", "gn_e11_", "timings_"))))
    check("d", set(exts) <= {".csv", ".json"} and not foreign, f"CSV and JSON only, E11's names only ({exts}, {foreign})")
    check("d", not hits and not marks and not heads, f"no e-mail address {hits}, no OGC marker {marks}, no commit header "
                                                     f"line {heads}")
    summ = B["summary"] or {}
    sc = summ.get("scenes") or {}
    check("d", summ.get("session") == S and sorted(sc) == sorted(metas)
          and all((v or {}).get("per_scene_parts") == {} for v in sc.values()),
          f"gn5_summary_{S}.json: the bundle's scenes, per-scene parts only, no reading (Note 2 C5)")

    # ------------------------------------------------------------------------------------------ e. the alarm (no value)
    alarm = {}
    for s in order:
        by = {r.get("config"): r for r in rowsets.get(s, []) if r.get("status") == "ok"}
        ident = {}
        for row in ROWS:
            vals = [by.get(e11.config(row, v), {}).get("PSNR_ii") for v in SEEDS]
            if all(x not in (None, "") for x in vals):
                ident[row] = "identical" if len({float(x) for x in vals}) == 1 else "not identical"
            else:
                ident[row] = "not all three ok"
        is_alarm = all(x == "identical" for x in ident.values())
        alarm[s] = {"rows": ident, "alarm": is_alarm}
        check("e", not is_alarm, f"{s}: not every row identical across j0_p0_o0-o2 (the alarm: stop and report)")
    fact("e", "per_scene", alarm)

    # ------------------------------------------------------------------------------------------------- f. memory
    total = gpu.get("total_memory")
    mem = {}
    for s in order:
        m = metas[s]
        for key, pr in (m.get("processes") or {}).items():
            for a in pr.get("attempts", []):
                name = a.get("name")
                w = ((m.get("runs") or {}).get(name) or {}).get("wrapper") or {}
                steps = _steps_of(m, name)
                res = [st["cuda_peak"]["reserved"] for st in steps if isinstance(st.get("cuda_peak"), dict)]
                rss = [st["host_rss"]["rss_peak_bytes"] for st in steps if isinstance(st.get("host_rss"), dict)
                       and st["host_rss"].get("rss_peak_bytes")]
                wr = (w.get("host_rss") or {}).get("rss_peak_bytes")
                mmr = w.get("max_memory_reserved")
                mem[f"{s} {name}"] = {"session": a.get("session"), "wrapper_max_memory_reserved": mmr,
                                      "steps_cuda_peak_reserved": max(res) if res else None,
                                      "host_rss_peak": max(rss + ([wr] if wr else [])) if (rss or wr) else None}
                if a.get("session") != S:
                    continue
                check("f", isinstance(mmr, (int, float)) and mmr < VRAM_BOUND and (total is None or mmr < total),
                      f"{s} {name}: the C3DGS process's reserved peak {mmr} < 15 GB and < the GPU's {total}")
                check("f", res and max(res) < VRAM_BOUND, f"{s} {name}: the steps' reserved peak "
                                                         f"{max(res) if res else None} < 15 GB")
        harness = [st for st in m.get("steps", []) if not re.search(r"j0_p0_o\d_a\d", st.get("name", ""))
                   and isinstance(st.get("cuda_peak"), dict)]
        mem[f"{s} (scene steps)"] = {"steps_cuda_peak_reserved": max((st["cuda_peak"]["reserved"] for st in harness),
                                                                     default=None),
                                     "host_rss_peak": max((st["host_rss"]["rss_peak_bytes"] for st in harness
                                                           if isinstance(st.get("host_rss"), dict)
                                                           and st["host_rss"].get("rss_peak_bytes")), default=None)}
    here = {k: v for k, v in mem.items() if v.get("session") in (S, None)}
    fact("f", "per_attempt", mem)
    fact("f", "max_wrapper_reserved", max((v.get("wrapper_max_memory_reserved") or 0 for v in here.values()),
                                          default=None))
    fact("f", "max_steps_reserved", max((v.get("steps_cuda_peak_reserved") or 0 for v in here.values()), default=None))
    fact("f", "max_host_rss", max((v.get("host_rss_peak") or 0 for v in here.values()), default=None))
    fact("f", "gpu_total_memory", total)
    fact("f", "host_rss_per_queue", {qi: max((v.get("host_rss_peak") or 0 for k, v in here.items()
                                              if k.split(" ")[0] in q), default=None) for qi, q in enumerate(queues)})

    # ---------------------------------------------------------------------------------------------- g. the sampler
    check("g", B.get("monitor_cols") == MONITOR_COLS and len(mon) >= 1, f"gn_e11_monitor_{S}.csv: its columns and at "
                                                                       f"least one sample ({len(mon)})")
    ts_ = [float(r["t_s"]) for r in mon]
    gaps = [(round(ts_[i - 1], 1), round(ts_[i] - ts_[i - 1], 1)) for i in range(1, len(ts_))
            if ts_[i] - ts_[i - 1] > 2 * MONITOR_S]
    errs = [(r.get("time"), r.get("error")) for r in mon if r.get("error")]
    avail = [int(r["vm_available_bytes"]) for r in mon if r.get("vm_available_bytes", "") != ""]
    used = [json.loads(r["gpu_used_mib"]) for r in mon if r.get("gpu_used_mib", "") != ""]
    n_gpu = max((len(u) for u in used), default=0)
    per_gpu = [[u[i] for u in used if len(u) > i] for i in range(n_gpu)]
    check("g", ts_ == sorted(ts_) and (not ts_ or ts_[0] == 0.0), "the samples in time order from t_s 0")
    check("g", bool(avail) and min(avail) >= VM_MIN, f"the VM's available RAM never below 2 GB (minimum "
                                                     f"{min(avail) if avail else None})")
    if errs:
        note("g", f"{len(errs)} failed samples (note 1 g: reported, not a stop)")
    if gaps:
        note("g", f"{len(gaps)} gaps over {2 * MONITOR_S:.0f} s: {gaps[:10]}")
    span = sum(float(elapsed.get(s) or 0.0) for s in ran) if len(queues) == 1 else max(
        (sum(float(elapsed.get(s) or 0.0) for s in q if s in ran) for q in queues), default=0.0)
    check("g", bool(ts_) and ts_[-1] >= span - 2 * MONITOR_S, f"the samples cover the lanes ({ts_[-1] if ts_ else None} s "
                                                               f"against the lanes' {span:.0f} s)")
    fact("g", "samples", len(mon))
    fact("g", "failed_samples", errs)
    fact("g", "max_interval_s", max((ts_[i] - ts_[i - 1] for i in range(1, len(ts_))), default=None))
    fact("g", "gaps_over_2_periods", gaps)
    fact("g", "vm_available_min_bytes", min(avail) if avail else None)
    fact("g", "vm_total_bytes", ram_totals)
    fact("g", "gpu_used_mib_max", [max(p) if p else None for p in per_gpu])
    fact("g", "gpu_samples_above_0_mib", [sum(1 for x in p if x > 0) for p in per_gpu])
    fact("g", "gpu_total_mib", sorted({r.get("gpu_total_mib") for r in mon if r.get("gpu_total_mib")}))

    # ------------------------------------------------------------------------------------------------ h. the lanes
    worked = [bool(p) and max(p) > WORK_MIB for p in per_gpu]
    iv = {s: (start_of[s], job_end(metas[s], start_of[s])) for s in ran}  # note 4: each job's own recorded end
    inter = {(a, b): min(iv[a][1], iv[b][1]) - max(iv[a][0], iv[b][0]) for a, b in combinations(ran, 2)}
    overlaps = sorted(p for p, x in inter.items() if x > OVERLAP_FLOOR_S)
    in_order = sorted(ran, key=lambda s: start_of[s])
    plan_order = [s for s in flat + carried if s in ran]
    if len(lanes) >= 2:
        parallel = len(worked) >= 2 and all(worked[:2]) and bool(overlaps)
        c11 = (sequential and len(worked) >= 2 and worked[0] and not any(worked[1:]) and not overlaps
               and in_order == plan_order)
        verdict = ("as planned: both GPUs carried work and scenes overlapped" if parallel and not sequential else
                   "not as planned; explained by Note 2 C11's fallback: the VM's RAM below NOTE1_SESSION_RAM, the scenes "
                   "in series on GPU 0 in the plan's order" if c11 else "NOT AS PLANNED and not explained by C11")
        check("h", (parallel and not sequential) or c11, f"the lanes: {verdict}")
    else:
        one = bool(worked) and worked[0] and not any(worked[1:]) and not overlaps
        verdict = "as planned: one lane, on GPU 0, in series" if one else "NOT AS PLANNED (one lane)"
        check("h", one, f"the lanes: {verdict}")
    fact("h", "plan_lanes", lanes)
    fact("h", "gpu_carried_work", worked)
    fact("h", "overlapping_scenes", overlaps)
    fact("h", "overlap_floor_s", OVERLAP_FLOOR_S)
    fact("h", "intersections_s", {f"{a} {b}": x for (a, b), x in inter.items() if x > -OVERLAP_FLOOR_S})
    fact("h", "job_intervals_h", None if T0 is None else {s: [(a - T0) / 3600, (b - T0) / 3600] for s, (a, b) in iv.items()})
    fact("h", "start_order", in_order)
    fact("h", "vm_total_bytes", ram_totals)
    fact("h", "note1_session_ram", threshold)
    fact("h", "ram_below_threshold_by", (threshold - ram_totals[0]) if ram_totals else None)
    fact("h", "c11_sequential", sequential)
    fact("h", "verdict", verdict)

    # ------------------------------------------------------------------------------------------------ i. checks_ok
    import glob

    e7_paths = sorted(glob.glob(os.path.join(e7_root, "S*", "gn7", "gn5_results_*.csv")))
    e7c = checks_ok_convention(e7_paths)
    e11c = checks_ok_convention([os.path.join(B["dir"], f"gn5_results_{s}.csv") for s in order])
    want_c = {UNCOMPRESSED: {""}, "fine-tuned": {""}, "unfine-tuned": {"True"}}
    check("i", {k: set(v) for k, v in e7c.items()} == want_c, f"E7's convention: {e7c} ({len(e7_paths)} files)")
    check("i", all(set(v) <= want_c[k] for k, v in e11c.items()), f"E11's ok rows follow it: {e11c}")
    fact("i", "e7_files", len(e7_paths))
    fact("i", "e7_example", _rel(e7_paths[0]) if e7_paths else None)
    fact("i", "e7", e7c)
    fact("i", "e11", e11c)

    # ------------------------------------------------------------------------------------------------ S2 and later
    earlier = sorted((d for d in os.listdir(root) if re.fullmatch(r"S\d+", d) and int(d[1:]) < int(S[1:])
                      and os.path.isdir(os.path.join(root, d, "gn11"))), key=lambda d: int(d[1:]))
    fact("s2", "earlier_copies", earlier)
    if earlier:
        try:
            e11.load(root)
            check("s2", True, "bench/gn/e11.py load: every earlier copy's rows unchanged, no config twice")
        except e11.BundleError as e:
            check("s2", False, f"bench/gn/e11.py load: {e}")
        for E in earlier:
            Eb = load_bundle(root, E)
            for s, em in Eb["metas"].items():
                if s not in metas:
                    continue
                for key, epr in (em.get("processes") or {}).items():
                    if not epr.get("settled"):
                        continue
                    pr = (metas[s].get("processes") or {}).get(key) or {}
                    same = (pr.get("attempts") == epr.get("attempts") and pr.get("settled")
                            and ((metas[s].get("ogc_seed_checks") or {}).get(key) == (em.get("ogc_seed_checks") or {}).get(key)))
                    check("s2", same, f"{s} {key}: settled in {E}, its attempts and seed checks unchanged in {S}")
                for n in [n for n in Eb["names"] if n.startswith(f"gn_e11_{s}_") and n.endswith("_ogc_seed.json")]:
                    a_ = _bytes(os.path.join(Eb["dir"], n))
                    b_ = _bytes(os.path.join(B["dir"], n)) if n in names else None
                    check("s2", a_ == b_, f"{s}: {E}'s call log {n} in {S}'s bundle byte for byte")

    rec["fails"], rec["notes"] = fails, notes
    rec["ok"] = not fails
    return rec


# ------------------------------------------------------------------------------------------------------- the report
def _gb(x) -> str:
    return "None" if x is None else f"{x / 1e9:.2f} GB ({x / 2 ** 30:.2f} GiB)"


def _n(x, spec: str) -> str:
    return "None" if x is None else format(x, spec)


def report(r: Dict) -> str:
    S, it = r["session"], r["items"]
    L = [f"E11 mechanics, {S} (bench/gn/e11_mechanics.py; kaggle/drafts/E11_SMOKE_CHECKLIST.md with note 1 h). "
         "Mechanics only; no analysis value.", ""]
    a, b, c, g, h, f = (it[k]["facts"] for k in "abcghf")
    L.append(f"a. GPU {a['gpu']}; torch {a['torch']}; wheel restored {a['wheel_restored']} (built "
             f"{a['wheel_built_s']} s); C3DGS nonzero build steps {a['c3dgs_build_nonzero_steps']}")
    L.append(f"b. the chain uses {b['first_ok']}; sources ok {b['sources_ok']}; both ok {b['both_sources_ok']}")
    L.append(f"c. notebook start {c['notebook_start_utc']} UTC; the sampler from {_n(c['sampler_start_h'], '.4f')} h; "
             f"setup {c['setup_s']:.0f} s; time base residual {_n(c['time_base_residual_s'], '.1f')} s; call logs "
             f"{c['call_logs']}")
    for k in sorted(x for x in c if x.startswith("queue_")):
        q = c[k]
        L.append(f"   {k}: {q['scenes']}; ran {q['ran']} ({q['run_h']:.3f} h); skipped {q['skipped']}")
    for s, t in c["timeline"].items():
        L.append(f"   {s}: launch {_n(t['launch_h'], '.3f')} h, start {_n(t['start_h'], '.3f')} h (startup "
                 f"{_n(t['startup_s'], '.0f')} s), run {_n(t['run_s'], '.0f')} s")
    L.append("   9.5 h cutoff: " + "; ".join(f"{s} {w} {v} at {_n(h, '.3f')} h" for s, w, v, h in c["cutoff_9_5h"]))
    for s, p in c["processes"].items():
        L.append(f"   {s}: done {p['done']}, rows ok {p['rows_ok']}, unsettled {p['unsettled']}, deadline cuts "
                 f"{p['deadline_cuts']}, deviations {p['deviations']}, failed steps {p['failed_steps']}")
        for key, q in p["processes"].items():
            at = ", ".join(f"a{x['attempt']} {x['session']} {x['device']} {x['kind']} oom {x['oom']}"
                           + (" CUT" if x.get("deadline_cut") else "") for x in q["attempts"])
            extra = ""
            if q.get("call_log"):
                cl, sc_ = q["call_log"], q.get("seed_check") or {}
                extra = (f"; call log: {cl['n_calls']} call(s), seeds {cl['seeds']}, ogc_seed {cl['ogc_seed']}, K "
                         f"{cl['K']}; meta's check: attempt {sc_.get('attempt')}, ok {sc_.get('ok')}")
            if q.get("deferred"):
                extra += f"; DEFERRED: {q['deferred']['reason']}"
                if q.get("deferred_at_h") is not None:
                    extra += f" (at {q['deferred_at_h']:.3f} h)"
            for an, ar in (q.get("attempt_rules") or {}).items():
                extra += (f"; {an}: C3DGS at {ar['c3dgs_start_h']:.3f} h, {ar['left_s']:,.0f} s left, 10.5 h "
                          f"{ar['rule_10_5h']}, guard {ar['guard']}")
            L.append(f"      {key}: settled {q['settled']} ({q['outcome']}{', ' + q['outcome_e11'] if q['outcome_e11'] else ''}),"
                     f" final attempt {q['final_attempt']}; attempts [{at}]{extra}")
    L.append(f"   bench/gn/e11.py mechanics: {c['e11_mechanics_problems']} (accepted as deferred: "
             f"{c['e11_mechanics_accepted_as_deferred']})")
    L.append(f"   deferred for a later session: {c['deferred_for_a_later_session']}")
    L.append(f"d. {it['d']['facts']['files']} files; call logs {len(it['d']['facts']['call_logs'])}")
    for s, e in it["e"]["facts"]["per_scene"].items():
        L.append(f"e. {s}: " + ", ".join(f"{k} {v}" for k, v in e["rows"].items()) + f"; alarm {e['alarm']}")
    L.append(f"f. max: C3DGS process reserved {_gb(f['max_wrapper_reserved'])}; steps reserved "
             f"{_gb(f['max_steps_reserved'])}; host RSS {_gb(f['max_host_rss'])}; GPU total {_gb(f['gpu_total_memory'])}; "
             "host RSS per queue " + ", ".join(f"{q} {_gb(v)}" for q, v in f["host_rss_per_queue"].items()))
    for k, v in f["per_attempt"].items():
        L.append(f"   {k} ({v.get('session', '')}): C3DGS {_gb(v.get('wrapper_max_memory_reserved'))}, steps "
                 f"{_gb(v.get('steps_cuda_peak_reserved'))}, host RSS {_gb(v.get('host_rss_peak'))}")
    L.append(f"g. {g['samples']} samples; failed {len(g['failed_samples'])}; max interval {g['max_interval_s']} s; gaps "
             f"over 60 s {g['gaps_over_2_periods']}; VM available min {_gb(g['vm_available_min_bytes'])}; VM total "
             f"{g['vm_total_bytes']}; GPU used max {g['gpu_used_mib_max']} MiB; samples above 0 MiB "
             f"{g['gpu_samples_above_0_mib']}; GPU total {g['gpu_total_mib']}")
    L.append(f"h. {h['verdict']}; plan {h['plan_lanes']}; GPUs carried work {h['gpu_carried_work']}; overlaps "
             f"{h['overlapping_scenes']} (over {h['overlap_floor_s']:.0f} s; intersections of the jobs' recorded "
             f"intervals within the floor: " + ", ".join(f"{k} {v:+.1f} s" for k, v in h["intersections_s"].items())
             + f"); start order {h['start_order']}; VM total {h['vm_total_bytes']} against "
             f"NOTE1_SESSION_RAM {h['note1_session_ram']} (below by {h['ram_below_threshold_by']} B); C11 sequential "
             f"{h['c11_sequential']}")
    i = it["i"]["facts"]
    L.append(f"i. E7 ({i['e7_files']} files, e.g. {i['e7_example']}): {i['e7']}; E11: {i['e11']}")
    if it["s2"]["facts"].get("earlier_copies"):
        L.append(f"S2: earlier copies {it['s2']['facts']['earlier_copies']}")
    n = sum(len(x["checks"]) for x in it.values())
    L += ["", f"checks: {n}; failed: {len(r['fails'])}"] + [f"   FAIL {x}" for x in r["fails"]]
    L += [f"notes: {len(r['notes'])}"] + [f"   NOTE {x}" for x in r["notes"]]
    L += ["not mechanized:"] + [f"   {x}" for x in r["not_mechanized"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the bundles' root: <root>/<session>/gn11/")
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True, help="a directory outside the bundles")
    a = ap.parse_args(argv)
    root, out = os.path.realpath(a.root), os.path.realpath(a.out)
    g = os.path.join(root, a.session)
    if out == g or out.startswith(g + os.sep):
        ap.error(f"--out {a.out} is inside the bundle ({g}); write it elsewhere")
    r = run(a.root, a.session)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"e11_mechanics_{a.session}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(r, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    txt = report(r)
    with open(os.path.join(a.out, f"e11_mechanics_{a.session}.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    sys.stdout.write(txt)
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
