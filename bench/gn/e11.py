"""E11's analysis (kaggle/PREREG_GN.md Amendment 23 e, f; note 1 c, d, f; note 3 a): OGC's colour-VQ seed SD on the
gate scenes, from E11's committed bundles (``kaggle/gn_e11/S*/gn11/``), and section 35's comparisons. Sensitivity only:
no registered verdict, test of record, CLAIMS status or earlier FINDINGS section changes through it.

    python bench/gn/e11.py kaggle/gn_e11 --out <a path outside the bundles>/e11_analysis.json

**FROZEN.** Written from Amendment 23 and its notes 1-3 and committed on 2026-12-10, while E11 S1 ran and before any
E11 bundle reached this machine. From then on this file changes only through a dated note of Amendment 23 that names
the change. Its tests (``bench/gn/test_gn.py``) use synthetic inputs only.

Notation: scene s, process j0_p0_o<v> with OGC seed v = 0, 1, 2, and x_{s,r,v} the protocol ii PSNR (``PSNR_ii``) of row
r. OGC rows U = ``ogc_gram``, R = ``ogc_gram_ft``, G = ``ogc_gram_ft_g``; C3DGS rows C = ``c3dgs``, C_R = ``c3dgs_ft``. A
value exists only for a row whose status is ok (note 3 a: a process that fails its seed check after its rerun has all
five rows failed, so it leaves every quantity of its scene that needs it).
- **23 e 1-2:** per row, over the scenes with all three seeds ok, V_{s,r} (sample variance, 2 df) and
  sigma_r^2 = mean_s V_{s,r}, df = 2 n_s, with the 90% interval [df sigma^2 / chi2_0.95(df), df sigma^2 / chi2_0.05(df)]
  and its square roots.
- **23 e 3:** rho = mean_s C_s / sqrt(sigma_R^2 sigma_G^2), C_s the sample covariance of R and G over v, over the scenes
  with R and G ok for all three seeds (sigma_R^2 and sigma_G^2 over the same scenes); 90% interval by Fisher's z with
  standard error 1 / sqrt(df - 2).
- **23 e 4:** D_{s,v} = x_{s,G,v} - x_{s,R,v} over the same scenes; sigma_D^2 and its interval as 1-2; sigma_eq =
  sqrt(sigma_D^2 / 2), its interval's ends likewise.
- **23 e 5:** every decision of ``kaggle/e29_breakeven/e29_breakeven.json`` (both standard-error forms) against
  sigma_U (E5's P1; P2, "partly"), sigma_R (E6's P_FT and leave-one-out cases) or sigma_eq (E7's readings, "Delta_refit's
  term measured, Delta_cb's not"), read at the estimate and at the 90% upper bound as "below sigma_O*" or "not below"; a
  decision with no break-even is reported so; an estimate at or above a break-even is flagged for disclosure, as that
  decision's noise being underestimated by the registered standard error, not as a changed outcome.
- **23 e 6 (descriptive):** each scene's seed-0 rows minus E6's (``kaggle/gn_e6/S1``-``S3``) and E7's
  (``kaggle/gn_e7/S*``) committed ``j0_p0`` rows of the same names.
- **Note 1 f.1:** C3DGS's spread, sigma_C and sigma_C_R as in 1-2. It is same-session, same-lane rerun noise only: a
  scene's three processes ran one after another in one lane, on one GPU, in one session and image.
- **Note 1 f.2 (secondary):** sigma'_r = sqrt(max(0, sigma_r^2 - sigma_{c(r)}^2)), c(U) = C, c(R) = c(G) = C_R, both
  pooled over the scenes with r and c(r) ok for all three seeds; a point estimate, no interval, under the assumption
  that an OGC row carries the same GPU noise as its C3DGS row. sigma'_U and sigma'_R are read against 5's break-evens as
  "below" or "not below", labelled secondary: they decide nothing. sigma'_G is reported only. sigma_D and sigma_eq have
  no secondary form.
- **23 f:** a pooled value (and every reading made from it) is formed only when its n_s >= 5; with fewer, only the
  per-scene values are reported. A scene dropped (17 d) or stopped (17 i) leaves the analysis, with its reason.

**Bundles** (note 1 c, d): every session's ``gn11/`` under the root. A scene's rows come from its latest copy (S2's for a
scene carried over), which must hold every earlier copy's rows unchanged (Amendment 20 note 6); no config may appear
twice in a copy (``BundleError`` otherwise). The mechanics are checked and listed, not repaired: per process, the kept
attempt's bundled call log (``gn_e11_<scene>_j0_p0_o<v>_a<k>_ogc_seed.json``) must exist, hold at least one call, have
every call's seed and its ``ogc_seed`` equal to v, and agree with the meta's last ``ogc_seed_checks`` entry; every ok row
must name the kept attempt; arm G's ok rows must have ``frozen_changed`` empty. Any problem makes ``mechanics_ok``
false; the quantities are still computed.
"""

import argparse
import csv
import glob
import io
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BREAKEVEN = os.path.join(REPO, "kaggle", "e29_breakeven", "e29_breakeven.json")
E6_ROOT = os.path.join(REPO, "kaggle", "gn_e6")
E7_ROOT = os.path.join(REPO, "kaggle", "gn_e7")

SCENES = ("bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom")  # 23 b
SEEDS = (0, 1, 2)  # 23 b: k = 3
OGC = {"U": "ogc_gram", "R": "ogc_gram_ft", "G": "ogc_gram_ft_g"}
C3DGS = {"C": "c3dgs", "C_R": "c3dgs_ft"}
ROWS = {**OGC, **C3DGS}
C_OF = {"U": "C", "R": "C_R", "G": "C_R"}  # note 1 f.2
N_MIN = 5  # 23 f
LEVEL = 0.90
SEED_FAIL = "seed not bound (Amendment 23 c)"
E6_SESSIONS = ("S1", "S2", "S3")  # 23 e 6: E6 part (b)'s sessions
F1_NOTE = ("same-session, same-lane rerun noise only: a scene's three processes ran one after another in one lane, "
           "on one GPU, in one session and image (note 1 f.1)")


class BundleError(RuntimeError):
    """A bundle that breaks note 1 c's rules (a config twice in a copy, or a carried copy that changed a row)."""


def process_key(v: int) -> str:
    return f"j0_p0_o{int(v)}"


def config(row: str, v: int) -> str:
    return f"p0_o{int(v)}_{row}"


def call_log_name(scene: str, key: str, attempt) -> str:
    return f"gn_e11_{scene}_{key}_a{int(attempt)}_ogc_seed.json"


# ------------------------------------------------------------------------------------------------------- the bundles
def _session_no(name: str) -> int:
    m = re.fullmatch(r"S(\d+)", name)
    return int(m.group(1)) if m else -1


def _read_csv(path: str) -> List[Dict]:
    with open(path, "rb") as f:
        text = f.read().decode("utf-8")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def load(root: str, sub: str = "gn11") -> Dict[str, Dict]:
    """Per scene its latest copy: ``{"session", "dir", "rows": {config: row}, "meta", "copies": [sessions]}``."""
    copies: Dict[str, List[Dict]] = {}
    sess = sorted((d for d in os.listdir(root) if _session_no(d) >= 0 and os.path.isdir(os.path.join(root, d, sub))),
                  key=_session_no)
    for s in sess:
        d = os.path.join(root, s, sub)
        for p in sorted(glob.glob(os.path.join(d, "gn5_results_*.csv"))):
            scene = os.path.basename(p)[len("gn5_results_"):-len(".csv")]
            rows = [r for r in _read_csv(p) if r.get("scene") == scene]
            seen = {}
            for r in rows:
                if r["config"] in seen:
                    raise BundleError(f"{s} {scene}: config {r['config']} appears twice (note 1 c)")
                seen[r["config"]] = r
            mp = os.path.join(d, f"gn5_meta_{scene}.json")
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
            copies.setdefault(scene, []).append({"session": s, "dir": d, "rows": seen, "meta": meta})
    out = {}
    for scene, cs in copies.items():
        latest = cs[-1]
        for earlier in cs[:-1]:
            for cfg, r in earlier["rows"].items():
                if latest["rows"].get(cfg) != r:
                    raise BundleError(f"{scene}: {latest['session']}'s copy does not hold {earlier['session']}'s row "
                                      f"{cfg} unchanged (note 1 c; Amendment 20 note 6)")
        out[scene] = {**latest, "copies": [c["session"] for c in cs]}
    return out


def _value(r: Optional[Dict]):
    """(value, None) for an ok row with a finite PSNR_ii, else (None, why)."""
    if r is None:
        return None, "no row"
    if r.get("status") != "ok":
        return None, f"{r.get('status')}: {r.get('reason', '')}".strip()
    try:
        x = float(r.get("PSNR_ii", ""))
    except ValueError:
        return None, "PSNR_ii not a number"
    return (x, None) if math.isfinite(x) else (None, "PSNR_ii not finite")


def values(data: Dict[str, Dict]):
    """(x, missing, excluded): x[scene][row key][v] for ok rows; missing[(scene, row key, v)] = why; excluded[scene] =
    why (dropped, stopped or never run; 23 f)."""
    x, missing, excluded = {}, {}, {}
    for scene in SCENES:
        d = data.get(scene)
        if d is None:
            excluded[scene] = "no bundle holds the scene"
            continue
        m = d["meta"]
        if m.get("dropped") or m.get("stopped_17i"):
            excluded[scene] = ("dropped: " + str((m.get("dropped") or {}).get("reason")) if m.get("dropped") else
                               "stopped (17 i): " + str((m.get("stopped_17i") or {}).get("reason")))
            continue
        x[scene] = {}
        for k, row in ROWS.items():
            x[scene][k] = {}
            for v in SEEDS:
                val, why = _value(d["rows"].get(config(row, v)))
                if why is None:
                    x[scene][k][v] = val
                else:
                    missing[(scene, k, v)] = why
    return x, missing, excluded


# ------------------------------------------------------------------------------------------------------ the statistics
def _var(a: List[float]) -> float:
    m = sum(a) / len(a)
    return sum((t - m) ** 2 for t in a) / (len(a) - 1)


def _cov(a: List[float], b: List[float]) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((s - ma) * (t - mb) for s, t in zip(a, b)) / (len(a) - 1)


def complete(x, keys) -> List[str]:
    """The scenes with every row of ``keys`` ok for all three seeds."""
    return [s for s in SCENES if s in x and all(len(x[s][k]) == len(SEEDS) for k in keys)]


def _series(x, scene, k) -> List[float]:
    return [x[scene][k][v] for v in SEEDS]


def pooled(per_scene: Dict[str, float]) -> Dict:
    """23 e 2 (and 23 f's n_s >= 5): the mean of per-scene variances with df = 2 n_s and its 90% interval."""
    n = len(per_scene)
    out = {"n_s": n, "scenes": list(per_scene), "per_scene": dict(per_scene), "df": 2 * n}
    if n < N_MIN:
        return {**out, "pooled": None, "why": f"n_s = {n} < {N_MIN}: only the per-scene values (23 f)"}
    s2, df = sum(per_scene.values()) / n, 2 * n
    lo, hi = df * s2 / stats.chi2.ppf((1 + LEVEL) / 2, df), df * s2 / stats.chi2.ppf((1 - LEVEL) / 2, df)
    return {**out, "pooled": {"sigma2": s2, "sigma": math.sqrt(s2), "sigma2_ci90": [lo, hi],
                              "sigma_ci90": [math.sqrt(lo), math.sqrt(hi)]}}


def sigma_rows(x, keys) -> Dict[str, Dict]:
    """23 e 1-2 per row (note 1 f.1 for C and C_R): each over its own complete scenes."""
    return {k: pooled({s: _var(_series(x, s, k)) for s in complete(x, [k])}) for k in keys}


def correlation(x) -> Dict:
    """23 e 3 over the scenes with R and G ok for all three seeds."""
    sc = complete(x, ["R", "G"])
    per = {s: _cov(_series(x, s, "R"), _series(x, s, "G")) for s in sc}
    out = {"n_s": len(sc), "scenes": sc, "per_scene_cov": per, "df": 2 * len(sc)}
    if len(sc) < N_MIN:
        return {**out, "rho": None, "why": f"n_s = {len(sc)} < {N_MIN}: only the per-scene values (23 f)"}
    vr = sum(_var(_series(x, s, "R")) for s in sc) / len(sc)
    vg = sum(_var(_series(x, s, "G")) for s in sc) / len(sc)
    if vr <= 0 or vg <= 0:
        return {**out, "rho": None, "why": "a pooled variance is 0: rho undefined"}
    rho = (sum(per.values()) / len(sc)) / math.sqrt(vr * vg)
    se = 1 / math.sqrt(2 * len(sc) - 2)
    z = math.atanh(max(-1 + 1e-15, min(1 - 1e-15, rho)))
    q = stats.norm.ppf((1 + LEVEL) / 2)
    return {**out, "rho": rho, "rho_ci90": [math.tanh(z - q * se), math.tanh(z + q * se)], "se_z": se,
            "sigma2_R": vr, "sigma2_G": vg}


def refit_term(x) -> Dict:
    """23 e 4: sigma_D over the scenes with R and G ok for all three seeds; sigma_eq = sqrt(sigma_D^2 / 2)."""
    sc = complete(x, ["R", "G"])
    out = pooled({s: _var([x[s]["G"][v] - x[s]["R"][v] for v in SEEDS]) for s in sc})
    p = out["pooled"]
    if p is not None:
        lo, hi = p["sigma2_ci90"]
        out["sigma_eq"] = math.sqrt(p["sigma2"] / 2)
        out["sigma_eq_ci90"] = [math.sqrt(lo / 2), math.sqrt(hi / 2)]
    return out


def secondary(x) -> Dict[str, Dict]:
    """Note 1 f.2: sigma'_r over the scenes with r and c(r) ok for all three seeds; a point estimate, floored at 0."""
    out = {}
    for r, c in C_OF.items():
        sc = complete(x, [r, c])
        per = {s: {"V_r": _var(_series(x, s, r)), "V_c": _var(_series(x, s, c))} for s in sc}
        o = {"row": OGC[r], "c3dgs_row": C3DGS[c], "n_s": len(sc), "scenes": sc, "per_scene": per,
             "assumption": "an OGC row carries the same GPU noise as its C3DGS row (note 1 f.2)"}
        if len(sc) < N_MIN:
            out[r] = {**o, "sigma_prime": None, "why": f"n_s = {len(sc)} < {N_MIN}: only the per-scene values (23 f)"}
            continue
        s2r = sum(p["V_r"] for p in per.values()) / len(sc)
        s2c = sum(p["V_c"] for p in per.values()) / len(sc)
        out[r] = {**o, "sigma2_r": s2r, "sigma2_c": s2c, "floored": s2r - s2c < 0,
                  "sigma_prime": math.sqrt(max(0.0, s2r - s2c))}
    return out


# ------------------------------------------------------------------------------------------------- 23 e 5's readings
def _target(decision: str):
    """(quantity, mark) that 23 e 5 compares a section 35 decision against."""
    if decision.startswith("E5 P1"):
        return "U", ""
    if decision.startswith("E5 P2"):
        return "U", "partly: ogc_scalar is not run; its seed effect and correlation with ogc_gram's stay unmeasured"
    if decision.startswith("E6 "):
        return "R", ""
    if decision.startswith("E7 "):
        return "eq", "Delta_refit's term measured, Delta_cb's not"
    raise ValueError(f"{decision!r}: not a decision 23 e 5 reads")


def _below(value: float, star: float) -> str:
    return "below sigma_O*" if value < star else "not below"


def readings(decisions: List[Dict], sig: Dict[str, Dict], term: Dict, sec: Dict[str, Dict]) -> Dict[str, List[Dict]]:
    """23 e 5 (registered) and note 1 f.2's secondary readings, one per decision and standard-error form."""
    reg, second = [], []
    for d in decisions:
        q, mark = _target(d["decision"])
        star = d.get("sigma_star")
        base = {"decision": d["decision"], "se_form": d.get("se_form"), "k": d.get("k"), "sigma_star": star,
                "measured": {"U": "sigma_U", "R": "sigma_R", "eq": "sigma_eq"}[q], "mark": mark}
        if q == "eq":
            est = term.get("sigma_eq")
            hi = (term.get("sigma_eq_ci90") or [None, None])[1]
        else:
            p = sig[q]["pooled"]
            est, hi = (p["sigma"], p["sigma_ci90"][1]) if p else (None, None)
        if star is None:
            reg.append({**base, "reading": "no break-even"})
        elif est is None:
            reg.append({**base, "reading": f"not read: n_s < {N_MIN} (23 f)"})
        else:
            reg.append({**base, "estimate": est, "upper90": hi, "at_estimate": _below(est, star),
                        "at_upper90": _below(hi, star), "disclose_underestimated_se": est >= star})
        if q in ("U", "R"):
            sp = sec[q].get("sigma_prime")
            row = {**base, "measured": f"sigma'_{q}", "label": "secondary (note 1 f.2): decides nothing",
                   "assumption": sec[q]["assumption"]}
            if star is None:
                second.append({**row, "reading": "no break-even"})
            elif sp is None:
                second.append({**row, "reading": f"not read: n_s < {N_MIN} (23 f)"})
            else:
                second.append({**row, "estimate": sp, "reading": _below(sp, star)})
    return {"registered": reg, "secondary": second}


# ------------------------------------------------------------------------------------------------- 23 e 6's reference
def reference(root: str, sub: str, sessions=None, rows=tuple(ROWS.values())) -> Dict:
    """{(scene, row): PSNR_ii} of the committed j0_p0 rows (``p0_<row>``, ok) of E6 or E7; every copy must agree."""
    got: Dict = {}
    for d in sorted(glob.glob(os.path.join(root, "S*", sub))):
        s = os.path.basename(os.path.dirname(d))
        if sessions is not None and s not in sessions:
            continue
        for p in glob.glob(os.path.join(d, "gn5_results_*.csv")):
            for r in _read_csv(p):
                if r.get("scene") not in SCENES or r.get("status") != "ok":
                    continue
                row = r["config"][len("p0_"):] if r["config"].startswith("p0_") else None
                if row not in rows:
                    continue
                val = float(r["PSNR_ii"])
                k = (r["scene"], row)
                if k in got and got[k] != val:
                    raise BundleError(f"{root}: {k} differs between copies ({got[k]} and {val})")
                got[k] = val
    return got


def descriptive(x, e6: Dict, e7: Dict) -> Dict[str, Dict]:
    """23 e 6: each scene's seed-0 rows minus E6's and E7's j0_p0 rows of the same names (descriptive only)."""
    out = {}
    for s in x:
        out[s] = {}
        for k, row in ROWS.items():
            if 0 not in x[s][k]:
                continue
            out[s][row] = {"e11_o0": x[s][k][0],
                           "minus_e6": x[s][k][0] - e6[(s, row)] if (s, row) in e6 else None,
                           "minus_e7": x[s][k][0] - e7[(s, row)] if (s, row) in e7 else None}
    return out


# ------------------------------------------------------------------------------------------------------- the mechanics
def mechanics(data: Dict[str, Dict]) -> List[str]:
    """Note 1 d's seed record, the kept attempt of every ok row, arm G's guard; the problems found (none: [])."""
    problems = []
    for scene in SCENES:
        d = data.get(scene)
        if d is None or d["meta"].get("dropped") or d["meta"].get("stopped_17i"):
            continue
        procs, checks = d["meta"].get("processes") or {}, d["meta"].get("ogc_seed_checks") or {}
        for v in SEEDS:
            key = process_key(v)
            pr = procs.get(key) or {}
            if not pr.get("settled"):
                problems.append(f"{scene} {key}: not settled (session {d['session']})")
                continue
            if pr.get("outcome") == "not_run":
                continue
            a = pr.get("final_attempt")
            path = os.path.join(d["dir"], call_log_name(scene, key, a))
            log_ok, why = False, "no bundled call log"
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    log = json.load(f)
                seeds = [c.get("seed") for c in log.get("calls", [])]
                log_ok = bool(seeds) and all(t == v for t in seeds) and log.get("ogc_seed") == v
                why = None if log_ok else f"logged seeds {sorted(set(map(str, seeds)))}, ogc_seed {log.get('ogc_seed')}"
            failed_twice = pr.get("outcome_e11") == SEED_FAIL
            if not log_ok and not failed_twice:
                problems.append(f"{scene} {key} attempt {a}: the seed record fails ({why}) (note 1 d)")
            last = (checks.get(key) or [None])[-1]
            if not last or last.get("attempt") != a or bool(last.get("ok")) != log_ok or \
                    last.get("log") != os.path.basename(path):
                problems.append(f"{scene} {key}: the meta's last seed check does not match the bundled call log of "
                                f"attempt {a} (note 1 d)")
            for row in ROWS.values():
                r = d["rows"].get(config(row, v))
                if r is None:
                    problems.append(f"{scene} {config(row, v)}: no row although the process settled")
                elif r.get("status") == "ok" and str(r.get("attempt")) != str(a):
                    problems.append(f"{scene} {config(row, v)}: ok row of attempt {r.get('attempt')}, not the kept {a}")
                elif failed_twice and (r.get("status"), r.get("reason")) != ("failed", SEED_FAIL):
                    problems.append(f"{scene} {config(row, v)}: not failed '{SEED_FAIL}' (note 3 a)")
            g = d["rows"].get(config(OGC["G"], v))
            if g is not None and g.get("status") == "ok":
                rec = json.loads(g.get("e7_record") or "{}")
                if rec.get("frozen_changed"):
                    problems.append(f"{scene} {config(OGC['G'], v)}: arm G's frozen values moved (23 g)")
    return problems


# ------------------------------------------------------------------------------------------------------------ the whole
def analyse(root: str, breakeven: str = BREAKEVEN, e6_root: str = E6_ROOT, e7_root: str = E7_ROOT) -> Dict:
    data = load(root)
    x, missing, excluded = values(data)
    sig = sigma_rows(x, list(ROWS))
    term = refit_term(x)
    sec = secondary(x)
    with open(breakeven, encoding="utf-8") as f:
        be = json.load(f)
    probs = mechanics(data)
    return {
        "note": "E11 (Amendment 23 e, f; notes 1-3): sensitivity only; no registered verdict, test of record, CLAIMS "
                "status or earlier FINDINGS section changes through it",
        "scenes": {s: {"session": d["session"], "copies": d["copies"]} for s, d in sorted(data.items())},
        "excluded": excluded,
        "missing": {f"{s} {ROWS[k]} o{v}": why for (s, k, v), why in sorted(missing.items())},
        "mechanics_ok": not probs, "mechanics": probs,
        "sigma": {ROWS[k]: sig[k] for k in OGC},  # 23 e 1-2
        "correlation_RG": correlation(x),  # 23 e 3
        "refit_term": term,  # 23 e 4
        "readings": readings(be["decisions"], sig, term, sec),  # 23 e 5; note 1 f.2
        "c3dgs_spread": {ROWS[k]: {**sig[k], "what": F1_NOTE} for k in C3DGS},  # note 1 f.1
        "secondary_sigma_O": {OGC[k]: v for k, v in sec.items()},  # note 1 f.2
        "descriptive_vs_e6_e7": descriptive(x, reference(e6_root, "gn6", E6_SESSIONS),  # E6 has no arm G row
                                            reference(e7_root, "gn7")),  # 23 e 6
        "not_estimated": "GPU nondeterminism of OGC's rows on its own (no repeat control; 23 e 7)",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the committed E11 bundles, e.g. kaggle/gn_e11 (S1/gn11, S2/gn11)")
    ap.add_argument("--out", required=True, help="the analysis JSON, written outside the bundles")
    a = ap.parse_args(argv)
    root, out = os.path.realpath(a.root), os.path.realpath(a.out)
    if out == root or out.startswith(root + os.sep):
        ap.error(f"--out {a.out} is inside the bundles ({a.root}); write it elsewhere")
    res = analyse(a.root)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"E11 analysis: {len(res['scenes'])} scenes, excluded {sorted(res['excluded'])}, mechanics "
          f"{'ok' if res['mechanics_ok'] else 'PROBLEMS: ' + '; '.join(res['mechanics'])}; written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
