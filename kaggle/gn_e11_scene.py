"""E11's scene job (kaggle/PREREG_GN.md Amendment 23 f, note 1): E7's scene job, ``kaggle/gn_e7_scene.py``, run unchanged
with E11's scenes, processes, rows and process wrapper put in its place.

    python kaggle/gn_e11_scene.py --scene <scene> --session S1 --halves 0 --data_root ... --c3dgs_dir ... \\
        --out_dir ... --deadline <epoch seconds> --keep_data          (every argument as gn_e7_scene.py's)

What is put in place, in a private copy of E7's job module (``base``, loaded from ``gn_e7_scene.py`` under its own name,
so the imported ``gn_e7_scene`` stays E7's), at import:
- ``es`` -> ``kaggle/e11_scenes.py`` (23 b: three processes per scene, j = 0, process seed 0, OGC seeds 0, 1, 2; rows
  ``c3dgs``, ``ogc_gram``, ``c3dgs_ft``, ``ogc_gram_ft``, ``ogc_gram_ft_g``);
- ``WRAPPER`` -> ``kaggle/e11_run.py`` (23 c: the seed bound into OGC's ``gram_kmeans``, its call log);
- ``e5`` -> a copy of ``bench/gn/e5`` whose ``process_key`` and ``config_name`` add the running process's OGC seed
  (``j0_p0_o<v>``, ``p0_o<v>_<row>``), so E7's attempt records, deadline-cuts and rows keep the three processes apart;
- ``estimate_high`` -> 23 f's high estimate, ``e11_scenes.HIGH_S``, on every device (note 1 e: no CPU ratio);
- ``append_row`` -> E7's, refusing a second row of a process row's config in the scene's CSV (note 1 c; the
  ``uncompressed`` row keeps E7's rule);
- ``process`` -> E7's ``process`` with the seed set around it, and:
  - a process settled before this run (by an earlier session, restored from its bundle, or by an earlier run of the job)
    is left as E7's job leaves it: neither checked again nor rerun (note 1 c);
  - after the process, the call log of every attempt it ran is copied from the work directory to the output directory
    as ``gn_e11_<scene>_<key>_a<k>_ogc_seed.json`` (``e11_scenes.call_log_name``), so the bundle holds it (note 1 d);
  - **the seed check** (23 c, note 1 d) reads the bundled copy of the settled attempt's call log (the attempt whose rows
    are kept): it must exist and hold at least one call, and every call's seed and the log's ``ogc_seed`` must be v. If
    not, that attempt's rows are taken out of the results (kept in the meta, report only) and the process is rerun once,
    whole; if the rerun fails the check too, its rows are written failed, reason "seed not bound (Amendment 23 c)".
E7's attempt rules, guard and deadline-cut (Note 4) apply unchanged. No file of E7's, E5's, R33's or E10's is edited.
"""

import csv
import json
import os
import shutil
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "bench", "gn")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import importlib.util  # noqa: E402

import e5 as _e5  # noqa: E402
import e11_scenes as es  # noqa: E402

# E7's job module, loaded as a private copy (its own globals): the imported ``gn_e7_scene``, which E7's code and tests
# use, is never changed by what is put in place below
_spec = importlib.util.spec_from_file_location("gn_e7_scene_for_e11", os.path.join(HERE, "gn_e7_scene.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

WRAPPER = os.path.join(HERE, "e11_run.py")
SEED_FAIL = "seed not bound (Amendment 23 c)"


class DuplicateRow(RuntimeError):
    """A second row of a process row's config in a scene's results CSV (Amendment 23 note 1 c)."""


def _e5_copy():
    m = types.ModuleType("e5_e11")
    m.__dict__.update(_e5.__dict__)
    m.__doc__ = "bench/gn/e5 with E11's process keys and config names (the running process's OGC seed)"
    m.process_key = lambda j, seed: es.process_key_v(j, seed, es.current())
    m.config_name = lambda j, seed, row: es.config_name_v(j, seed, row, es.current())
    return m


def estimate_high(ctx, index: int, device: str) -> float:
    """23 f (note 1 e): 1.5 x (E6's j0_p0 block + E7's arm G row), per scene, on every device (no CPU ratio)."""
    return es.HIGH_S[ctx.scene]


_append_row = base.append_row


def append_row(csv_path: str, row: dict) -> None:
    """E7's ``append_row``; a second row of a process row's config in the scene's CSV is refused (note 1 c)."""
    cfg = row.get("config", "")
    if cfg != base.UNCOMPRESSED and os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            dup = [r for r in csv.DictReader(f) if r.get("config") == cfg and r.get("scene") == row.get("scene")]
        if dup:
            raise DuplicateRow(f"{row.get('scene')} {cfg}: {os.path.basename(csv_path)} already holds a row of this config "
                               f"(attempt {dup[0].get('attempt')}, session {dup[0].get('session')}); a second one is "
                               "refused (Amendment 23 note 1 c)")
    _append_row(csv_path, row)


def bundle_call_logs(ctx, key: str, pr: dict) -> list:
    """Note 1 d: copy the call log of every attempt of process ``key`` that this run's work directory holds to the output
    directory (bundled); returns the names copied. A copy that fails is recorded and does not stop the job (the seed
    check then finds no call log)."""
    out = []
    for att in pr.get("attempts", []):
        k = att.get("attempt")
        src = es.seed_log_path(os.path.join(ctx.args.work_dir, f"{key}_a{k}_fork.json"))
        if not os.path.exists(src):
            continue
        dst = os.path.join(ctx.args.out_dir, es.call_log_name(ctx.scene, key, k))
        try:
            shutil.copyfile(src, dst)
            out.append(os.path.basename(dst))
        except OSError as e:
            ctx.meta.setdefault("deviations", []).append(f"process {key} attempt {k}: its call log was not copied to the "
                                                         f"output directory ({e}; Amendment 23 note 1 d)")
    return out


def seed_check(ctx, key: str, v: int, attempt: int) -> dict:
    """23 c, note 1 d: the bundled copy of attempt ``attempt``'s call log (the attempt whose rows are kept)."""
    path = os.path.join(ctx.args.out_dir, es.call_log_name(ctx.scene, key, attempt))
    rec = {"attempt": attempt, "log": os.path.basename(path), "ogc_seed": v}
    if not os.path.exists(path):
        return {**rec, "ok": False, "why": "no call log"}
    try:
        with open(path) as f:
            log = json.load(f)
    except (OSError, ValueError) as e:
        return {**rec, "ok": False, "why": f"unreadable call log: {e}"}
    seeds = [c.get("seed") for c in log.get("calls", [])]
    rec.update(n_calls=len(seeds), seeds=sorted(set(seeds)), log_seed=log.get("ogc_seed"))
    if not seeds:
        return {**rec, "ok": False, "why": "no gram_kmeans call logged"}
    if any(s != v for s in seeds) or log.get("ogc_seed") != v:
        return {**rec, "ok": False, "why": f"logged seeds {sorted(set(seeds))}, not {v}"}
    return {**rec, "ok": True}


_process = base.process


def process(ctx, proc, **kw) -> None:
    v = int(proc["ogc_seed"])
    key = es.process_key(proc)
    meta, csv_path = ctx.meta, kw["csv_path"]
    if (meta["processes"].get(key) or {}).get("settled"):
        return  # note 1 c: settled before this run (an earlier session's, restored): neither checked again nor rerun
    es.CURRENT[0] = v
    try:
        for _ in range(2):  # the process, then at most one rerun after a failed seed check (23 c)
            try:
                _process(ctx, proc, **kw)
            finally:
                pr = meta["processes"].get(key) or {}
                pr["ogc_seed"] = v
                bundle_call_logs(ctx, key, pr)  # note 1 d: every attempt's call log, kept or not
            if not pr.get("settled") or "final_attempt" not in pr or pr.get("outcome") == "not_run":
                ctx.save()
                return
            chk = seed_check(ctx, key, v, pr["final_attempt"])
            meta.setdefault("ogc_seed_checks", {}).setdefault(key, []).append(chk)
            if chk["ok"]:
                ctx.save()
                return
            configs = {es.config_name_v(proc["j"], proc["seed"], r, v) for r in pr.get("rows", [])}
            k = str(pr["final_attempt"])
            taken = base.take_rows(csv_path, lambda r: r.get("config") in configs and str(r.get("attempt")) == k
                                   and r.get("session") == ctx.args.session)
            if pr.get("e11_seed_rerun"):
                for r in taken:
                    base.append_row(csv_path, {**r, "status": "failed", "reason": SEED_FAIL})
                pr["outcome_e11"] = SEED_FAIL
                meta["deviations"].append(f"process {key}: the seed check failed again after its rerun ({chk['why']}); "
                                          f"its rows are failed (Amendment 23 c)")
                ctx.save()
                base.log(ctx.scene, f"process {key}: SEED CHECK FAILED after its rerun: {chk['why']}")
                return
            pr.setdefault("seed_check_removed_rows", {})[k] = taken
            pr.update(settled=False, e11_seed_rerun=True, next_kind="rerun")
            meta["deviations"].append(f"process {key}: the seed check failed ({chk['why']}); its rows are moved out "
                                      f"of the results and the process reruns once, whole (Amendment 23 c)")
            ctx.save()
            base.log(ctx.scene, f"process {key}: SEED CHECK FAILED ({chk['why']}); rerun once")
    finally:
        es.CURRENT[0] = None


base.es = es
base.SCENES = es.SCENES
base.WRAPPER = WRAPPER
base.e5 = _e5_copy()
base.estimate_high = estimate_high
base.append_row = append_row
base.process = process
main = base.main
summarize = base.summarize

if __name__ == "__main__":
    sys.exit(main())
