"""E10's declared analysis (PREREG_GN.md Amendment 22 e, f and note 1), from the committed bundles only.

    .venv/Scripts/python.exe bench/gn/e10.py --out <dir>     # writes <dir>/e10_analysis.json and .txt

**Written after the E10 data existed and before any analysis of it** (2026-12-04): no Amendment 22 checker was committed
before the bundles, so this file was written from Amendment 22's text (items e and f) and note 1 (a, b), and committed as
code before it was first run on the bundles; it is not edited after seeing its output (a fix, if one is needed, is a
new, separate commit that says so). **Inputs by explicit path only:** ``kaggle/gn_e10/S1/gn10/`` and ``S2/gn10/``,
each scene's files named from Amendment 22 c's session lists (S1 drjohnson, playroom, truck; S2 kitchen, room, bonsai,
counter), and each folder's file list checked to hold exactly those scenes; for one cross-check, E6's committed rows by
explicit path (``kaggle/gn_e6/S1``-``S5``). No glob or directory scan reaches outside these folders. Every meta must say
``experiment`` E10, and every row, environment record and meta session must carry gsplat commit ``7a72fded``, or the
tool stops.

What it computes, each item with the text it follows:

- **R39 (Amendment 22 e).** Per scene, each row's curve is its (npz bytes, protocol ii PSNR) at j = -1, 0, +1, seed 0
  (one process per point, as E5's ``curve``). The four cells' **common rate range** is the intersection of their
  log10-byte ranges. A(X) = the mean of cell X's fitted PSNR over that range, with **E5's registered fit**
  (``g2``'s domain-scaled polynomial in log10 bytes, ``numpy.polynomial.Polynomial.fit``, degree min(3, points - 1), the
  arithmetic of ``g2._bd_scaled_avg_diff``) and **PCHIP beside** (``scipy.interpolate.PchipInterpolator`` on the same
  axes, integrated exactly, as ``bd_sensitivity._pchip_avg``). BD(X) := A(X) - A(cc). The contrasts (R44):
  BD_assign | c = BD(oc); BD_assign | o = BD(oo) - BD(co); BD_codeword | c = BD(co); BD_codeword | o = BD(oo) - BD(oc);
  BD_assign and BD_codeword their means; I = BD(oo) - BD(oc) - BD(co); P1* = BD(oo) (checked equal to BD_assign +
  BD_codeword); P1_common = A(ogc_gram) - A(c3dgs) on the same range; the literal-row residual P1_common - P1*. E5's
  registered P1 on E10's own rows (``e5.pair_parts``, the rows' own range) is reported beside; nothing is mixed with
  E5's section 19 values.
- **Inference (e):** per contrast, the mean over the scenes, SE = SD / sqrt(n) (SD with n - 1), the 90% t-interval
  (n - 1 df; t at 0.95), the count of positive scenes; each contrast's pointwise seed noise at j = 0 from the j = 0
  processes seeded 0 and 1 (``e5.noise``: D_sp, v_s, SD_pool, SE_noise = SD_pool / sqrt(2 n)). Margin delta = 0.07 dB.
- **R39's table (e)**, applied to the registered fit, and beside it to PCHIP (labelled): "carries" for BD_assign and
  BD_codeword = 90% lower bound > delta; "negligible" = the 90% interval inside [-delta, +delta]; the interaction carries
  when |I|'s lower bound > delta, i.e. the interval lies wholly above +delta or wholly below -delta. **Interpretation
  (the text does not define it):** the residual row "carries" is read as for the interaction (the interval wholly
  outside [-delta, +delta]), since the residual has no declared sign; its one-sided reading (lower bound > delta) is
  printed beside.
- **R40 (Amendment 22 f, note 1).** Per scene, from ``gn10_r40_<scene>.json`` (computed in the job): the declared
  reading (all 64 probes, the noise-scaled ridge: ``primary.primary``) rho_e, rho_tr, f, g; the fixed ridges 1e-3 and
  1e-2; the split halves; the probe-consistent reading of each (note 1 b); the count and share of negative e^T S e
  (note 1 a); the half-step shares; the xyz set (for C only). Means over the scenes.
- **The two drop rules (R42), as declared:** B dropped if the mean over scenes of g < 0.26 dB; C dropped if the mean
  of g < T_C = max(0.10, 0.25 x FT_gain) = 0.2034 dB (FT_gain 0.8136, Amendment 22 f's table; recomputed here from
  E6's committed rows as a check only, the rule uses the declared 0.2034). g is the declared reading's. **Undecided per
  idea** if the primary ridge and the fixed 1e-3 ridge disagree on the rule (f), or the declared and the
  probe-consistent readings disagree (note 1 b). Reported beside, not deciding: the share of scenes with g >= 0.07 dB;
  f per scene; the xyz set's g (C only).
- **Reported unjudged:** per scene and process, the native-vs-diagonal gaps PSNR(e10_cc) - PSNR(c3dgs) and
  PSNR(e10_oo) - PSNR(ogc_gram) (and their byte ratios), and the in-job sanity values (g's diagonal-cell check). P1's
  attribution comes only from the cell contrasts, never from these. The half-step share's use is not declared: any
  reading of it is post hoc.

Seed handling (declared in e): every BD is from the seed-0 curves; the seed-1 process enters only each contrast's
SE_noise at j = 0. OGC's VQ is seeded 0 in every process (its own generator), so on the O-label cells the seed-1
process varies only what the process seed reaches (C3DGS's geometry VQ and GPU non-determinism); this file reports
the noise as declared and does not change it.
"""
import argparse
import csv
import json
import math
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import e5  # noqa: E402  (E5's curve, noise and registered BD; unchanged)
import g2  # noqa: E402

E10 = os.path.join(REPO, "kaggle", "gn_e10")
E6 = os.path.join(REPO, "kaggle", "gn_e6")
E6_SESSIONS = ("S1", "S2", "S3", "S4", "S5")
SESSIONS = ("S1", "S2")
SESSION_SCENES = {"S1": ("drjohnson", "playroom", "truck"), "S2": ("kitchen", "room", "bonsai", "counter")}  # c
PIN = "7a72fded"  # Amendment 22 g: both sessions' pinned commit
SCENES = ("bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom")  # Amendment 22 c's order
CELLS = ("e10_cc", "e10_co", "e10_oc", "e10_oo")
ROWS = ("c3dgs", "ogc_gram") + CELLS
POINTS = (-1, 0, 1)
DELTA = 0.07  # e: E7's equivalence margin
LEVEL = 0.95  # the 90% two-sided t-interval
B_THRESHOLD = 0.26  # f, idea B
FT_GAIN_DECLARED = {"bonsai": 1.0073, "counter": 0.7327, "kitchen": 1.2196, "room": 0.8737, "truck": 0.3043,
                    "drjohnson": 0.7602, "playroom": 0.7972}  # f's table
FT_GAIN_MEAN_DECLARED = 0.8136
F_C = 0.25
T_C_FLOOR = 0.10
T_C = 0.2034  # f: max(0.10, 0.25 x 0.8136), as declared
G_MARGIN = 0.07  # f: "the share of scenes with g >= 0.07 dB"
READINGS = ("primary", "half_A", "half_B")
RIDGES = ("primary", "fixed_0.001", "fixed_0.01")


# ------------------------------------------------------------------ data
def load(base: str = E10) -> dict:
    """Each scene's rows (``e5.scene_data``: psnr and bytes keyed by (j, seed, row), ok rows only), meta and R40
    record, from the session that ran it; refuses unless every scene has its 25 rows ok and every sanity verdict ok."""
    out = {}
    for S in SESSIONS:
        g = os.path.join(base, S, "gn10")
        metas = sorted(n for n in os.listdir(g) if n.startswith("gn5_meta_") and n.endswith(".json"))  # inside gn10/ only
        assert metas == sorted(f"gn5_meta_{sc}.json" for sc in SESSION_SCENES[S]), (S, metas)
        env = json.load(open(os.path.join(g, f"gn5_env_{S}.json"), encoding="utf-8"))
        assert env["session"] == S and env["gsplat_commit"].startswith(PIN), (S, env.get("gsplat_commit"))
        for sc in SESSION_SCENES[S]:
            assert sc not in out, f"{sc} in two sessions"
            meta = json.load(open(os.path.join(g, f"gn5_meta_{sc}.json"), encoding="utf-8"))
            assert meta["experiment"] == "E10", (sc, meta.get("experiment"))
            assert meta["sessions"] and all(s["commit"].startswith(PIN) for s in meta["sessions"]), sc
            with open(os.path.join(g, f"gn5_results_{sc}.csv"), newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            assert all(r["gsplat_commit"].startswith(PIN) and r["scene"] == sc for r in rows), sc
            r40 = json.load(open(os.path.join(g, f"gn10_r40_{sc}.json"), encoding="utf-8"))
            assert r40["scene"] == sc, sc
            psnr, nbytes = {}, {}
            for r in rows:
                if r["config"] == "uncompressed":
                    continue
                assert r["status"] == "ok", (sc, r["config"])
                key = (int(r["j"]), int(r["process_seed"]), r["row"])
                psnr[key], nbytes[key] = float(r["PSNR_ii"]), int(float(r["npz_bytes"]))
            assert len(rows) == 25 and len(psnr) == 24, (sc, len(rows))
            san = {pk: p["fork"][str(p["final_attempt"])]["e10"]["sanity"] for pk, p in meta["processes"].items()}
            assert all(s["verdict"] == "ok" for s in san.values()), sc
            out[sc] = {"session": S, "psnr": psnr, "bytes": nbytes, "meta": meta, "r40": r40, "sanity": san,
                       "rows": rows}
    assert set(out) == set(SCENES), sorted(out)
    return out


def curve(d: dict, row: str):
    b = [d["bytes"][(j, 0, row)] for j in POINTS]
    p = [d["psnr"][(j, 0, row)] for j in POINTS]
    return b, p


# ------------------------------------------------------------------ A(X) over a given range
def avg_registered(b, p, lo: float, hi: float) -> float:
    """The registered fit's mean over [lo, hi] (log10 bytes): ``g2._bd_scaled_avg_diff``'s arithmetic for one curve."""
    x, y = np.log10(np.asarray(b, float)), np.asarray(p, float)
    deg = int(min(g2.DEGREE, len(x) - 1))
    integ = np.polynomial.Polynomial.fit(x, y, deg).integ()
    return float((integ(hi) - integ(lo)) / (hi - lo))


def avg_pchip(b, p, lo: float, hi: float) -> float:
    from scipy.interpolate import PchipInterpolator

    x, y = np.log10(np.asarray(b, float)), np.asarray(p, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    assert np.all(np.diff(x) > 0)
    return float(PchipInterpolator(x, y).integrate(lo, hi) / (hi - lo))


def common_range(d: dict):
    ranges = [np.log10(np.asarray(curve(d, c)[0], float)) for c in CELLS]
    return max(float(r.min()) for r in ranges), min(float(r.max()) for r in ranges)


def contrasts(A: dict) -> dict:
    """R44's contrasts from A(X) over the common range."""
    BD = {c: A[c] - A["e10_cc"] for c in CELLS}
    out = {
        "BD_assign|c": BD["e10_oc"],
        "BD_assign|o": BD["e10_oo"] - BD["e10_co"],
        "BD_codeword|c": BD["e10_co"],
        "BD_codeword|o": BD["e10_oo"] - BD["e10_oc"],
        "I": BD["e10_oo"] - BD["e10_oc"] - BD["e10_co"],
        "P1*": BD["e10_oo"],
        "P1_common": A["ogc_gram"] - A["c3dgs"],
    }
    out["BD_assign"] = (out["BD_assign|c"] + out["BD_assign|o"]) / 2.0
    out["BD_codeword"] = (out["BD_codeword|c"] + out["BD_codeword|o"]) / 2.0
    out["residual"] = out["P1_common"] - out["P1*"]
    return out


def pointwise(d: dict, seed: int) -> dict:
    """Each contrast evaluated on the j = 0 PSNRs of the process seeded ``seed`` (the pointwise seed noise, e)."""
    return contrasts({r: d["psnr"][(0, seed, r)] for r in ROWS})


CONTRASTS = ("BD_assign", "BD_codeword", "I", "BD_assign|c", "BD_assign|o", "BD_codeword|c", "BD_codeword|o", "P1*",
             "P1_common", "residual")


def t_summary(vals) -> dict:
    from scipy.stats import t as student_t

    n = len(vals)
    mean = sum(vals) / n
    sd = st.stdev(vals)
    se = sd / math.sqrt(n)
    tq = float(student_t.ppf(LEVEL, n - 1))
    return {"n": n, "mean": mean, "sd": sd, "se": se, "t": tq, "df": n - 1, "ci90": [mean - tq * se, mean + tq * se],
            "n_positive": sum(1 for v in vals if v > 0)}


def carries_pos(s) -> bool:
    return s["ci90"][0] > DELTA


def negligible(s) -> bool:
    return -DELTA <= s["ci90"][0] and s["ci90"][1] <= DELTA


def carries_abs(s) -> bool:
    return s["ci90"][0] > DELTA or s["ci90"][1] < -DELTA


def r39_claim(S: dict) -> dict:
    """Amendment 22 e's table, row by row."""
    a, c, i = S["BD_assign"], S["BD_codeword"], S["I"]
    if carries_abs(i):
        claim = ("labels and rule are co-adapted: the main effects are not read alone, the four simple effects are")
        row = 4
    elif carries_pos(a) and negligible(c) and negligible(i):
        claim, row = "OGC's training-free lead lives in its labels: with OGC's labels, either rule keeps it", 1
    elif negligible(a) and carries_pos(c) and negligible(i):
        claim, row = "it lives in OGC's codeword rule: any labels gain under the Gram-weighted solve", 2
    elif carries_pos(a) and carries_pos(c) and negligible(i):
        claim, row = "both contribute; their shares BD_assign / P1* and BD_codeword / P1* are reported", 3
    else:
        claim, row = "undecided: shares reported, no claim", 5
    res = S["residual"]
    return {"row": row, "claim": claim,
            "flags": {"BD_assign": {"carries": carries_pos(a), "negligible": negligible(a)},
                      "BD_codeword": {"carries": carries_pos(c), "negligible": negligible(c)},
                      "I": {"carries_abs": carries_abs(i), "negligible": negligible(i)}},
            "residual_carries": carries_abs(res), "residual_carries_one_sided": carries_pos(res),
            "shares": {"BD_assign/P1*": a["mean"] / S["P1*"]["mean"], "BD_codeword/P1*": c["mean"] / S["P1*"]["mean"]}}


def r39(data: dict) -> dict:
    per = {}
    for sc in SCENES:
        d = data[sc]
        lo, hi = common_range(d)
        if not hi > lo:
            per[sc] = {"common_range_log10": [lo, hi], "computed": False}
            continue
        A_reg = {r: avg_registered(*curve(d, r), lo, hi) for r in ROWS}
        A_pch = {r: avg_pchip(*curve(d, r), lo, hi) for r in ROWS}
        reg, pch = contrasts(A_reg), contrasts(A_pch)
        for C in (reg, pch):
            assert abs(C["P1*"] - (C["BD_assign"] + C["BD_codeword"])) < 1e-9  # e's identity
            assert abs(C["I"] - (C["BD_assign|o"] - C["BD_assign|c"])) < 1e-9
            assert abs(C["I"] - (C["BD_codeword|o"] - C["BD_codeword|c"])) < 1e-9
        rows_cover = {r: [float(np.log10(min(curve(d, r)[0]))) <= lo, float(np.log10(max(curve(d, r)[0]))) >= hi]
                      for r in ("c3dgs", "ogc_gram")}
        e5p1 = e5.pair_parts({sc: {"psnr": d["psnr"], "bytes": d["bytes"], "image": {}}}, "ogc_gram", "c3dgs")
        per[sc] = {"computed": True, "common_range_log10": [lo, hi], "common_range_bytes": [10 ** lo, 10 ** hi],
                   "rows_cover_common_range": rows_cover, "A_registered": A_reg, "A_pchip": A_pch,
                   "registered": reg, "pchip": pch, "pointwise_j0": {0: pointwise(d, 0), 1: pointwise(d, 1)},
                   "P1_e5_method_own_range": e5p1["P"][sc]}
    ok = [s for s in SCENES if per[s]["computed"]]
    out = {"per_scene": per, "scenes_used": ok, "scenes_missing": [s for s in SCENES if s not in ok]}
    for fit in ("registered", "pchip"):
        S = {c: t_summary([per[s][fit][c] for s in ok]) for c in CONTRASTS}
        out[fit] = {"summary": S, "table": r39_claim(S)}
    noise = {}
    for c in CONTRASTS:
        nz = e5.noise({s: [per[s]["pointwise_j0"][0][c], per[s]["pointwise_j0"][1][c]] for s in ok})
        noise[c] = {"SD_pool": nz["SD_pool"], "SE_noise": nz["SE_noise"], "n": nz["n"],
                    "D_sp": {s: nz["per_scene"][s]["D_sp"] for s in ok}}
    out["seed_noise_j0"] = noise
    out["P1_e5_method_own_range"] = {"per_scene": {s: per[s]["P1_e5_method_own_range"] for s in ok},
                                     "mean": st.mean(per[s]["P1_e5_method_own_range"] for s in ok)}
    return out


# ------------------------------------------------------------------ R40
def ft_gain_check() -> dict:
    """FT_gain per scene from E6's committed rows (j = 0, the seed pair's mean of c3dgs_ft - c3dgs), checked against
    the declared table; every copy of a carried row must agree. A check only: the rule uses the declared T_C."""
    per, copies_agree = {}, True
    for sc in SCENES:
        vals = {}
        for S in E6_SESSIONS:
            p = os.path.join(E6, S, "gn6", f"gn5_results_{sc}.csv")  # explicit path: no directory scan
            if not os.path.isfile(p):
                continue
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["config"] in ("p0_c3dgs", "p0_c3dgs_ft", "p1_c3dgs", "p1_c3dgs_ft") and r["status"] == "ok":
                        v = float(r["PSNR_ii"])
                        if r["config"] in vals and vals[r["config"]] != v:
                            copies_agree = False
                        vals[r["config"]] = v
        if len(vals) != 4:
            per[sc] = None
            continue
        per[sc] = ((vals["p0_c3dgs_ft"] - vals["p0_c3dgs"]) + (vals["p1_c3dgs_ft"] - vals["p1_c3dgs"])) / 2.0
    got = [v for v in per.values() if v is not None]
    mean = st.mean(got) if len(got) == len(SCENES) else None
    agree = all(per[s] is not None and abs(per[s] - FT_GAIN_DECLARED[s]) <= 5e-5 for s in SCENES)
    return {"per_scene": per, "mean": mean, "copies_agree": copies_agree,
            "agrees_with_declared_table_to_5e-5": agree,
            "mean_agrees_to_5e-5": mean is not None and abs(mean - FT_GAIN_MEAN_DECLARED) <= 5e-5,
            "T_C_recomputed": None if mean is None else max(T_C_FLOOR, F_C * mean), "T_C_declared": T_C}


def r40(data: dict) -> dict:
    per = {}
    for sc in SCENES:
        r = data[sc]["r40"]
        rec = {}
        for rd in READINGS:
            for rg in RIDGES:
                x = r[rd][rg]
                rec[f"{rd}/{rg}"] = {k: x[k] for k in ("rho_e", "rho_tr", "f", "g_db", "n_negative_eSe",
                                                       "share_negative_eSe", "half_step")}
                rec[f"{rd}/{rg}"]["consistent"] = {k: x["consistent"][k] for k in ("rho_e", "rho_tr", "f", "g_db")}
        xyz = {rg: {k: r["xyz"]["readings"][rg][k] for k in ("rho_e", "rho_tr", "f", "g_db", "n_negative_eSe",
                                                              "share_negative_eSe", "half_step")}
               for rg in RIDGES} if r["xyz"]["computed"] else None
        per[sc] = {"readings": rec, "xyz": xyz, "xyz_computed": r["xyz"]["computed"],
                   "n_colour_quantized": r["n_colour_quantized"], "pass_time_s": r["pass_time_s"],
                   "cuda_peak_reserved": r["cuda_peak_reserved"]}

    def mean_of(key, field, consistent=False):
        vals = [(per[s]["readings"][key]["consistent"] if consistent else per[s]["readings"][key])[field] for s in SCENES]
        return st.mean(vals)

    means = {k: {f: mean_of(k, f) for f in ("rho_e", "rho_tr", "f", "g_db")} for k in per[SCENES[0]]["readings"]}
    means_c = {k: {f: mean_of(k, f, True) for f in ("rho_e", "rho_tr", "f", "g_db")} for k in per[SCENES[0]]["readings"]}
    xyz_g = st.mean(per[s]["xyz"]["primary"]["g_db"] for s in SCENES) if all(per[s]["xyz"] for s in SCENES) else None

    def rule(threshold):
        g_primary = means["primary/primary"]["g_db"]
        g_fixed = means["primary/fixed_0.001"]["g_db"]
        g_cons = means_c["primary/primary"]["g_db"]
        d_primary, d_fixed, d_cons = g_primary < threshold, g_fixed < threshold, g_cons < threshold
        undecided = (d_primary != d_fixed) or (d_primary != d_cons)
        outcome = "undecided (held)" if undecided else ("dropped" if d_primary else "not ruled out (held)")
        return {"threshold_db": threshold, "mean_g_primary_ridge": g_primary, "mean_g_fixed_1e-3": g_fixed,
                "mean_g_probe_consistent": g_cons, "drops_primary": d_primary, "drops_fixed_1e-3": d_fixed,
                "drops_probe_consistent": d_cons, "outcome": outcome}

    g = {s: per[s]["readings"]["primary/primary"]["g_db"] for s in SCENES}
    return {"per_scene": per, "means": means, "means_probe_consistent": means_c,
            "rule_B": rule(B_THRESHOLD), "rule_C": rule(T_C), "ft_gain_check": ft_gain_check(),
            "share_scenes_g_ge_0.07": sum(1 for v in g.values() if v >= G_MARGIN) / len(SCENES),
            "g_per_scene": g, "f_per_scene": {s: per[s]["readings"]["primary/primary"]["f"] for s in SCENES},
            "xyz_mean_g_primary_ridge_C_only": xyz_g,
            "half_step_note": "reported as declared (f); its use is not declared, so any reading of it is post hoc"}


# ------------------------------------------------------------------ reported unjudged
def native_vs_diagonal(data: dict) -> dict:
    out = {}
    for sc in SCENES:
        d = data[sc]
        out[sc] = {}
        for pk, p in d["meta"]["processes"].items():
            j, seed = p["j"], p["seed"]
            k = lambda r: (j, seed, r)  # noqa: E731
            out[sc][pk] = {
                "psnr_cc_minus_c3dgs": d["psnr"][k("e10_cc")] - d["psnr"][k("c3dgs")],
                "psnr_oo_minus_ogc_gram": d["psnr"][k("e10_oo")] - d["psnr"][k("ogc_gram")],
                "bytes_cc_over_c3dgs": d["bytes"][k("e10_cc")] / d["bytes"][k("c3dgs")],
                "bytes_oo_over_ogc_gram": d["bytes"][k("e10_oo")] / d["bytes"][k("ogc_gram")],
                "sanity_d_rel": {q: v["d_rel"] for q, v in d["sanity"][pk]["pairs"].items()}}
    return out


# ------------------------------------------------------------------ report
def fmt(x, n=4):
    return "-" if x is None else f"{x:+.{n}f}"


def report(R: dict) -> str:
    L = ["E10 declared analysis (bench/gn/e10.py; PREREG_GN.md Amendment 22 e, f, note 1). Exploratory, report only.", ""]
    r39_ = R["r39"]
    L.append(f"R39: scenes used {r39_['scenes_used']}; missing {r39_['scenes_missing']}")
    for fit in ("registered", "pchip"):
        L.append(f"-- R39 contrasts, {fit} fit{' (beside)' if fit == 'pchip' else ''}: mean, SE, 90% CI (t {r39_[fit]['summary']['I']['t']:.4f}, {r39_[fit]['summary']['I']['df']} df), n positive; SE_noise (j = 0)")
        for c in CONTRASTS:
            s = r39_[fit]["summary"][c]
            L.append(f"   {c:14s} {fmt(s['mean'])}  SE {s['se']:.4f}  CI [{fmt(s['ci90'][0])}, {fmt(s['ci90'][1])}]  "
                     f"pos {s['n_positive']}/{s['n']}  SE_noise {r39_['seed_noise_j0'][c]['SE_noise']:.4f}")
        t = r39_[fit]["table"]
        L.append(f"   table row {t['row']}: {t['claim']}")
        L.append(f"   flags {json.dumps(t['flags'])}; residual carries {t['residual_carries']} "
                 f"(one-sided {t['residual_carries_one_sided']}); shares {json.dumps({k: round(v, 4) for k, v in t['shares'].items()})}")
    L.append("-- per scene (registered): " + "; ".join(
        f"{s} " + ", ".join(f"{c} {fmt(r39_['per_scene'][s]['registered'][c])}" for c in
                            ("BD_assign", "BD_codeword", "I", "P1*", "P1_common", "residual"))
        for s in r39_["scenes_used"]))
    L.append("-- per scene (PCHIP): " + "; ".join(
        f"{s} " + ", ".join(f"{c} {fmt(r39_['per_scene'][s]['pchip'][c])}" for c in
                            ("BD_assign", "BD_codeword", "I", "P1*", "P1_common", "residual"))
        for s in r39_["scenes_used"]))
    L.append("-- rows cover the common range (c3dgs, ogc_gram: [low end, high end]): " + "; ".join(
        f"{s} {r39_['per_scene'][s]['rows_cover_common_range']}" for s in r39_["scenes_used"]))
    L.append(f"-- beside: E5's registered P1 method on E10's rows (own range): " + ", ".join(
        f"{s} {fmt(v)}" for s, v in r39_["P1_e5_method_own_range"]["per_scene"].items())
        + f"; mean {fmt(r39_['P1_e5_method_own_range']['mean'])}")
    q = R["r40"]
    L.append("")
    L.append("R40 (declared reading: all 64 probes, noise-scaled ridge), per scene g / f / rho_e / rho_tr; negative e^T S e share; half-step share (either):")
    for s in SCENES:
        x = q["per_scene"][s]["readings"]["primary/primary"]
        L.append(f"   {s:9s} g {x['g_db']:.4f}  f {x['f']:.4f}  rho_e {x['rho_e']:.4f}  rho_tr {x['rho_tr']:.4f}  "
                 f"neg {x['share_negative_eSe']:.5f}  half-step {x['half_step']['either']:.4f}  "
                 f"| consistent rho_e {x['consistent']['rho_e']:.4f} g {x['consistent']['g_db']:.4f}")
    for k, v in q["means"].items():
        L.append(f"   mean {k:22s} g {v['g_db']:.4f}  f {v['f']:.4f}  rho_e {v['rho_e']:.4f}  rho_tr {v['rho_tr']:.4f}"
                 f"  | consistent g {q['means_probe_consistent'][k]['g_db']:.4f} rho_e {q['means_probe_consistent'][k]['rho_e']:.4f}")
    for name in ("rule_B", "rule_C"):
        r = q[name]
        L.append(f"   {name}: threshold {r['threshold_db']} dB; mean g {r['mean_g_primary_ridge']:.4f} (fixed 1e-3 "
                 f"{r['mean_g_fixed_1e-3']:.4f}, consistent {r['mean_g_probe_consistent']:.4f}) -> {r['outcome']}")
    fc = q["ft_gain_check"]
    L.append(f"   FT_gain check (E6 rows): mean {fmt(fc['mean'])}, agrees with the table {fc['agrees_with_declared_table_to_5e-5']}, "
             f"copies agree {fc['copies_agree']}, T_C recomputed {fc['T_C_recomputed']}")
    L.append(f"   beside: share of scenes with g >= 0.07 dB {q['share_scenes_g_ge_0.07']:.4f}; xyz set mean g (C only) "
             f"{fmt(q['xyz_mean_g_primary_ridge_C_only'])}; {q['half_step_note']}")
    L.append("")
    L.append("Native vs diagonal, unjudged (PSNR cc - c3dgs, oo - ogc_gram; dB):")
    for s, procs in R["native_vs_diagonal"].items():
        L.append(f"   {s}: " + "; ".join(f"{pk} {fmt(v['psnr_cc_minus_c3dgs'])} / {fmt(v['psnr_oo_minus_ogc_gram'])}"
                                         for pk, v in procs.items()))
    return "\n".join(L) + "\n"


def run(base: str = E10) -> dict:
    data = load(base)
    return {"tool": "bench/gn/e10.py", "amendment": "PREREG_GN.md Amendment 22 (e, f) and note 1",
            "r39": r39(data), "r40": r40(data), "native_vs_diagonal": native_vs_diagonal(data)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the folder for e10_analysis.json and e10_analysis.txt")
    a = ap.parse_args(argv)
    R = run()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "e10_analysis.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(R, f, indent=1, sort_keys=True, default=float)
        f.write("\n")
    txt = report(R)
    with open(os.path.join(a.out, "e10_analysis.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    sys.stdout.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
