"""E29's break-even (FINDINGS section 35): the OGC colour-VQ seed SD at which each seed-pair decision would change.

Post hoc, report only, declared in FINDINGS section 35 before any value here was computed (the declaration's commit
precedes this file). For every decision E29 classes as using the within-scene j = 0 seed pair's noise, ``sigma_O*`` is
the smallest OGC colour-VQ seed SD (dB of protocol ii's PSNR, one OGC row at one point) at which the decision would
differ from its registered value. sigma_O enters as an extra per-measurement variance: a per-measurement SD becomes
sqrt(SD^2 + k sigma_O^2), k = the OGC rows in the paired difference, every other input as registered. Also: a proxy for
sigma_O, C3DGS's own colour-VQ seed SD from the j = 0 seed pair; each count criterion's per-scene distances; Dace's
decision rule. Nothing here changes a registered verdict, a test of record or a claim's status.

It reads the committed bundles by explicit paths only (E5 S1-S3, E6 S1-S3, E7 S1-S11, E10 S1-S2) through the registered
code (``e5``, ``e5_verdict``, ``e6``, ``e7``, ``e10``; ``check_s26.df_tests`` for the readings with their own degrees of
freedom). Only the bundle folders are made explicit: each loader's ``bundle_dirs`` is replaced by the explicit list
while it loads, and restored after. At sigma_O = 0 every registered value it uses must reproduce, or it stops.

    .venv/Scripts/python.exe bench/gn/e29_breakeven.py --out kaggle/e29_breakeven
"""
import argparse
import json
import math
import os
import sys
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import e5  # noqa: E402
import e5_verdict as ev  # noqa: E402
import e6  # noqa: E402
import e7  # noqa: E402
import e10  # noqa: E402
import check_s26 as c26  # noqa: E402

DECLARED_AT = "b3ba1253"  # FINDINGS section 35's declaration, committed alone before this file
KAGGLE = os.path.join(REPO, "kaggle")
E5_DIRS = tuple(os.path.join(KAGGLE, "gn_e5", s, "gn5") for s in ("S1", "S2", "S3"))
E6_DIRS = tuple(os.path.join(KAGGLE, "gn_e6", s, "gn6") for s in ("S1", "S2", "S3"))  # part (b)
E7_DIRS = tuple(os.path.join(KAGGLE, "gn_e7", f"S{i}", "gn7") for i in range(1, 12))
E10_BASE = os.path.join(KAGGLE, "gn_e10")  # e10.load reads S1/gn10 and S2/gn10 by name, and asserts both
EXPLORATORY_LEFT_OUT = c26.EXPLORATORY_LEFT_OUT  # "drjohnson", declared at c95c369f
CRIT3 = 2.0  # criterion 3: r(P_bar) > 2 x r(SE)
SIGMA_MAX = 10.0  # dB: a decision unchanged up to here is reported as not changing
GRID = 4000
RULE_FACTOR = 2.0  # Dace's rule: drafted only if the smallest sigma_O* < 2 x its matching pooled proxy

# printed values of the registered computation (FINDINGS sections 21, 22 a, 25 and 26), reproduced at sigma_O = 0
EXPECT_9 = {  # printed to 9 decimals: |got - printed| <= 6e-10
    "E5 P1 P_bar": 0.355834374, "E5 P1 SD_pool": 0.012122221, "E5 P1 SE_noise": 0.003239800,
    "E5 P2 P_bar": 0.187408298, "E5 P2 SD_pool": 0.000627531, "E5 P2 SE_noise": 0.000167715,
    "E6 P_FT P_bar": 0.042490731, "E6 P_FT SD_pool": 0.032555899, "E6 P_FT SE_noise": 0.008700930,
    "E7 refit Delta_bar": -0.020086807, "E7 refit SD_pool": 0.014714759, "E7 refit SE": 0.005561656,
    "E7 cb Delta_bar": 0.008438079, "E7 cb SD_pool": 0.029460386, "E7 cb SE": 0.011134979,
    "E7 SD_BD": 0.024221637, "E7 SE_BD": 0.012947010,
    "E7 exploratory refit SD_pool": 0.015831109, "E7 exploratory cb SD_pool": 0.031169125,
    "E7 replicate SE": 0.012846400,
}
EXPECT_LOO_6 = {  # section 22 a, printed to 6 decimals: left-out scene -> (P_bar, SE_noise)
    "bonsai": (0.039208, 0.010098), "counter": (0.031938, 0.007936), "kitchen": (0.047490, 0.008696),
    "room": (0.040235, 0.008794), "truck": (0.046692, 0.010151), "drjohnson": (0.050342, 0.009723),
    "playroom": (0.041530, 0.010138),
}
EQUIV_NOT_SUP = "equivalent; not superior"


# ------------------------------------------------------------------------------ loading, explicit folders only
@contextmanager
def explicit_dirs(module, dirs):
    """``module.bundle_dirs`` returns exactly ``dirs`` while the block runs; the module's own is restored after."""
    missing = [d for d in dirs if not os.path.isdir(d)]
    if missing:
        raise FileNotFoundError(f"bundle folders missing: {missing}")
    old = module.bundle_dirs
    module.bundle_dirs = lambda root: list(dirs)
    try:
        yield
    finally:
        module.bundle_dirs = old


def load_e5():
    """``e5_verdict.verdict``'s first steps over E5_DIRS: the scenes' data and E5's verdict record."""
    with explicit_dirs(ev, E5_DIRS):
        data = ev.load(os.path.join(KAGGLE, "gn_e5"))
    dropped = ev.dropped_scenes(data["metas"])
    scenes = {s: e5.scene_data(data["rows"].get(s, [])) for s in ev.es.SCENES if s not in dropped}
    return scenes, e5.verdict(scenes, dropped)


def load_e6():
    """``e6.verdict``'s first steps over E6_DIRS (part (b)): the scenes' data and part (b)'s verdict record."""
    with explicit_dirs(e6, E6_DIRS):
        data = e6.load(os.path.join(KAGGLE, "gn_e6"))
    dropped = {s: r for s, r in ev.dropped_scenes(data["metas"]).items() if s in e6.es.PART_B}
    scenes = {s: e6.scene_data(data["rows"].get(s, []), s) for s in e6.es.PART_B if s not in dropped}
    return scenes, e6.verdict_b(scenes, dropped)


def load_e7():
    """``e7.verdict``'s first steps over E7_DIRS: the scenes' data and E7's verdict record."""
    with explicit_dirs(e7, E7_DIRS):
        data = e7.load(os.path.join(KAGGLE, "gn_e7"))
    dropped = {s: r for s, r in ev.dropped_scenes(data["metas"]).items() if s in e7.es.SCENES}
    scenes = {s: e7.scene_data(data["rows"].get(s, []), s) for s in e7.es.SCENES if s not in dropped}
    return scenes, e7.verdict_e7(scenes, dropped)


# ------------------------------------------------------------------------------ the break-even algebra
def inflate(sd: float, k: int, sigma: float) -> float:
    """A per-measurement SD with sigma_O added as an extra variance on each of k OGC rows."""
    return math.sqrt(sd * sd + k * sigma * sigma)


def crit3_closed(p_bar: float, sd: float, n: int, a: int, k: int, c: float = CRIT3):
    """sigma_O* for r(p_bar) > c x SE, SE = sqrt(SD^2 + k sigma^2) / sqrt(a n), the rounding aside; None if the criterion
    fails already at sigma_O = 0 (more noise cannot pass it)."""
    x = a * n * (p_bar / c) ** 2 - sd * sd
    return math.sqrt(x / k) if p_bar > 0 and x > 0 else None


def first_change(decide, hi: float = SIGMA_MAX, grid: int = GRID):
    """The smallest sigma >= 0 with decide(sigma) != decide(0): the first change on a log grid from 1e-6 dB to ``hi``,
    then bisection between that grid point and the one before it. None if nothing changes up to ``hi``."""
    d0 = decide(0.0)
    prev = 0.0
    for i in range(grid + 1):
        x = 1e-6 * (hi / 1e-6) ** (i / grid)
        if decide(x) != d0:
            lo, up = prev, x
            for _ in range(300):
                mid = (lo + up) / 2
                if decide(mid) != d0:
                    up = mid
                else:
                    lo = mid
                if up - lo <= 1e-14 * max(1.0, up):
                    break
            return up
        prev = x
    return None


def crit3_decider(P, sd, k, divisor):
    """E5's criterion 3 as registered (``e5.criteria``, rounded, strict) with SE = sqrt(SD^2 + k sigma^2) / divisor."""
    return lambda s: e5.criteria(P, inflate(sd, k, s) / divisor)["c3_above_noise"]


def e7_complete(V7):
    return {kk: not V7["incomplete_reasons"][kk] for kk in e7.ORDER}


def e7_decider(V7, se_of, part="outcomes"):
    """E7's tests of record (``e7.run_tests``: both Holm families, orders recomputed) with SE = se_of(primary, sigma)."""
    parts, n, complete = V7["primaries"], V7["n"], e7_complete(V7)

    def run(s):
        return e7.run_tests(parts, complete, n, {kk: se_of(kk, s) for kk in e7.ORDER})

    if part == "outcomes":
        return lambda s: tuple(run(s)["outcomes"][kk] for kk in e7.ORDER)
    if part == "refit_sup_c3":
        return lambda s: run(s)["superiority"]["results"]["refit"]["c3_above"]
    raise ValueError(part)


def e7_df_decider(V7, se_of, df_of):
    """The readings with their own degrees of freedom (``check_s26.df_tests``: the count over the n scenes)."""
    parts, n = V7["primaries"], V7["n"]
    r = e5.r9

    def decide(s):
        prim = {kk: {"bar": r(parts[kk]["delta_bar"]), "se": r(se_of(kk, s)), "df": df_of[kk],
                     "deltas": {sc: r(v["delta"]) for sc, v in parts[kk]["per_scene"].items()}}
                for kk in e7.ORDER if not V7["incomplete_reasons"][kk]}
        t = c26.df_tests(prim, n)
        return tuple(e7.outcome(t["superiority"]["results"].get(kk), t["equivalence"]["results"].get(kk))
                     for kk in e7.ORDER)

    return decide


# ------------------------------------------------------------------------------ the proxy
def pair_var(x0: float, x1: float) -> float:
    """One row's pair variance from its two j = 0 processes: (x_0 - x_1)^2 / 2."""
    return (x0 - x1) ** 2 / 2.0


def proxy_table(psnr_by_scene, c_row: str, o_row: str):
    """Per scene the C3DGS row's and the OGC row's pair variances and proxy^2 = their difference; pooled: the mean of the
    C3DGS row's pair variances minus the mean of the OGC row's, over the scenes with all four values."""
    per = {}
    for s, ps in psnr_by_scene.items():
        v = [ps.get((0, p, row)) for row in (c_row, o_row) for p in (0, 1)]
        if any(x is None for x in v):
            per[s] = None
            continue
        pc, po = pair_var(v[0], v[1]), pair_var(v[2], v[3])
        per[s] = {"c_pair_var": pc, "o_pair_var": po, "proxy2": pc - po, "proxy": math.sqrt(max(0.0, pc - po)),
                  "nonpositive": pc - po <= 0}
    return per


def pooled(*tables):
    rows = [v for t in tables for v in t.values() if v is not None]
    if not rows:
        return None
    mc = sum(v["c_pair_var"] for v in rows) / len(rows)
    mo = sum(v["o_pair_var"] for v in rows) / len(rows)
    return {"n_pairs": len(rows), "mean_c_pair_var": mc, "mean_o_pair_var": mo, "proxy2": mc - mo,
            "proxy": math.sqrt(max(0.0, mc - mo)), "nonpositive": mc - mo <= 0}


# ------------------------------------------------------------------------------ the counts
def distances(values, sd, k, proxy):
    """Each scene's value in units of SD, and of sqrt(SD^2 + k proxy^2)."""
    with_p = inflate(sd, k, proxy)
    return {s: {"value": v, "in_SD_pool": v / sd, "in_SD_pool_with_proxy": v / with_p} for s, v in values.items()}


# ------------------------------------------------------------------------------ the analysis
def analyse(scenes5, V5, scenes6, V6, scenes7, V7, d10):
    fails, repro = [], []

    def expect(name, got, tol=6e-10, want=None):
        w = EXPECT_9[name] if want is None else want
        ok = got is not None and abs(got - w) <= tol
        repro.append({"value": name, "got": got, "printed": w, "ok": ok})
        if not ok:
            fails.append(f"{name}: {got} against the printed {w}")

    # sigma_O = 0: the registered values and verdicts
    P1, P2 = V5["primaries"]["P1"], V5["primaries"]["P2"]
    PFT = V6["primary"]
    for tag, pr in (("E5 P1", P1), ("E5 P2", P2), ("E6 P_FT", PFT)):
        expect(f"{tag} P_bar", pr["criteria"]["P_bar"])
        expect(f"{tag} SD_pool", pr["noise"]["SD_pool"])
        expect(f"{tag} SE_noise", pr["noise"]["SE_noise"])
    for tag, ok in (("E5 outcome pass", V5["outcome"] == "pass"), ("E6 part (b) outcome pass", V6["outcome"] == "pass")):
        repro.append({"value": tag, "ok": ok})
        if not ok:
            fails.append(tag)
    P7 = V7["primaries"]
    for kk in e7.ORDER:
        expect(f"E7 {kk} Delta_bar", P7[kk]["delta_bar"])
        expect(f"E7 {kk} SD_pool", P7[kk]["noise"]["SD_pool"])
        expect(f"E7 {kk} SE", P7[kk]["noise"]["SE"])
    sd_bd = V7["robustness"]["SD_BD"]["SD_BD"]
    expect("E7 SD_BD", sd_bd)
    expect("E7 SE_BD", V7["robustness"]["SE_BD"])
    rep_sd = V7["secondaries"]["g6_replicate"]["sd_across_scenes"]["pair_replicate_minus_R"]
    expect("E7 replicate SE", rep_sd / math.sqrt(V7["n"]))
    vs_x = {kk: [p["v_s"] for s, p in P7[kk]["noise"]["per_scene"].items()
                 if p["v_s"] is not None and s != EXPLORATORY_LEFT_OUT] for kk in e7.ORDER}
    sd_x = {kk: math.sqrt(sum(v) / len(v)) for kk, v in vs_x.items()}
    df_x = {kk: len(v) for kk, v in vs_x.items()}
    for kk in e7.ORDER:
        expect(f"E7 exploratory {kk} SD_pool", sd_x[kk])
    n5, n6, n7 = V5["n"], V6["n"], V7["n"]

    # the decisions: (name, matching pipeline, k, form, decide, closed form, value at 0 as text)
    decisions = []

    def add(name, pipeline, k, form, decide, closed=None, note=""):
        d0 = decide(0.0)
        decisions.append({"decision": name, "pipeline": pipeline, "k": k, "se_form": form, "at_0": d0,
                          "sigma_star": first_change(decide), "closed_form": closed, "note": note})

    for tag, pr, k, n, pipe in (("E5 P1, criterion 3", P1, 1, n5, "unfine-tuned"),
                                ("E5 P2, criterion 3", P2, 2, n5, "unfine-tuned"),
                                ("E6 P_FT, criterion 3", PFT, 1, n6, "fine-tuned")):
        sd, pb = pr["noise"]["SD_pool"], pr["criteria"]["P_bar"]
        for form, a in (("registered, SD_pool / sqrt(2n)", 2), ("SD_pool / sqrt(n)", 1)):
            add(tag, pipe, k, form, crit3_decider(pr["P"], sd, k, math.sqrt(a * n)), crit3_closed(pb, sd, n, a, k))

    loo = {}
    for left in list(PFT["P"]):  # the scenes in part (b)'s order
        P = {s: v for s, v in PFT["P"].items() if s != left}
        nz = e5.noise({s: v["D_sp"] for s, v in PFT["noise"]["per_scene"].items() if s != left})
        c = e5.criteria(P, nz["SE_noise"])
        loo[left] = {"P": P, "noise": nz, "criteria": c}
        want_pb, want_se = EXPECT_LOO_6[left]
        expect(f"E6 leave-one-out {left} P_bar", c["P_bar"], tol=6e-7, want=want_pb)
        expect(f"E6 leave-one-out {left} SE_noise", nz["SE_noise"], tol=6e-7, want=want_se)
        for form, a in (("registered, SD_pool / sqrt(2n)", 2), ("SD_pool / sqrt(n)", 1)):
            add(f"E6 leave-one-out, {left} out, criterion 3", "fine-tuned", 1, form,
                crit3_decider(P, nz["SD_pool"], 1, math.sqrt(a * nz["n"])),
                crit3_closed(c["P_bar"], nz["SD_pool"], nz["n"], a, 1))

    sdp = {kk: P7[kk]["noise"]["SD_pool"] for kk in e7.ORDER}
    rec = e7_decider(V7, lambda kk, s: inflate(sdp[kk], 2, s) / math.sqrt(n7))
    rob = e7_decider(V7, lambda kk, s: math.sqrt(2) * inflate(sd_bd, 1, s) / math.sqrt(n7))
    expl = e7_df_decider(V7, lambda kk, s: inflate(sd_x[kk], 2, s) / math.sqrt(n7), df_x)
    repl = e7_df_decider(V7, lambda kk, s: inflate(rep_sd, 2, s) / math.sqrt(n7), {kk: n7 - 1 for kk in e7.ORDER})
    for tag, dec, want in (("E7 tests of record", rec, tuple(V7["outcomes"][kk] for kk in e7.ORDER)),
                           ("E7 robustness reading", rob, tuple(V7["robustness"]["outcomes"][kk] for kk in e7.ORDER)),
                           ("E7 exploratory sensitivity", expl, (EQUIV_NOT_SUP, EQUIV_NOT_SUP)),
                           ("E7 replicate reading", repl, (EQUIV_NOT_SUP, EQUIV_NOT_SUP))):
        ok = dec(0.0) == want == (EQUIV_NOT_SUP, EQUIV_NOT_SUP)
        repro.append({"value": f"{tag}: outcomes at sigma_O = 0", "got": list(dec(0.0)), "printed": list(want), "ok": ok})
        if not ok:
            fails.append(f"{tag}: outcomes {dec(0.0)} against {want}")
    add("E7 tests of record (outcomes)", "fine-tuned", 2, "registered, SD_pool / sqrt(n)", rec)
    add("E7 robustness reading (outcomes)", "fine-tuned", 2, "registered, sqrt(2) x SD_BD / sqrt(n)", rob,
        note="SD_BD inflated with k = 1 per arm, inside the registered sqrt(2)")
    add("E7 exploratory sensitivity (outcomes)", "fine-tuned", 2, "SD_pool without drjohnson / sqrt(n), df 6", expl)
    add("E7 replicate reading (outcomes)", "fine-tuned", 2, "replicate SD / sqrt(n), df n - 1", repl)
    component = {"decision": "E7 tests of record: Delta_refit's superiority criterion 3 (component; the count fails)",
                 "pipeline": "fine-tuned", "k": 2, "se_form": "registered, SD_pool / sqrt(n)",
                 "at_0": e7_decider(V7, lambda kk, s: inflate(sdp[kk], 2, s) / math.sqrt(n7), "refit_sup_c3")(0.0)}
    component["sigma_star"] = first_change(e7_decider(V7, lambda kk, s: inflate(sdp[kk], 2, s) / math.sqrt(n7),
                                                      "refit_sup_c3"))

    # closed form against the bisection on the registered, rounded comparison
    for d in decisions:
        if "criterion 3" not in d["decision"]:
            continue
        cf, bs = d["closed_form"], d["sigma_star"]
        if (cf is None) != (bs is None) or (cf is not None and abs(cf - bs) > 1e-6):
            fails.append(f"{d['decision']} ({d['se_form']}): closed form {cf} against the bisection {bs}")

    # the proxy
    psnr5 = {s: sd["psnr"] for s, sd in scenes5.items()}
    psnr10 = {s: d["psnr"] for s, d in d10.items()}
    psnr6 = {s: sd["psnr"] for s, sd in scenes6.items()}
    t5 = proxy_table(psnr5, "c3dgs", "ogc_gram")
    t10 = proxy_table(psnr10, "c3dgs", "ogc_gram")
    t6 = proxy_table(psnr6, "c3dgs_ft", "ogc_gram_ft")
    prox = {"unfine-tuned": {"E5": {"per_scene": t5, "pooled": pooled(t5)},
                             "E10": {"per_scene": t10, "pooled": pooled(t10)},
                             "E5 and E10": {"pooled": pooled(t5, t10)}},
            "fine-tuned": {"E6 part (b)": {"per_scene": t6, "pooled": pooled(t6)}}}
    match = {"unfine-tuned": prox["unfine-tuned"]["E5 and E10"]["pooled"]["proxy"],
             "fine-tuned": prox["fine-tuned"]["E6 part (b)"]["pooled"]["proxy"]}

    # the counts
    counts = {}
    for tag, pr, k, pipe in (("E5 P1", P1, 1, "unfine-tuned"), ("E5 P2", P2, 2, "unfine-tuned"),
                             ("E6 P_FT", PFT, 1, "fine-tuned")):
        vals = {s: (0.0 if v is None else v) for s, v in pr["P"].items()}
        counts[tag] = {"k": k, "SD_pool": pr["noise"]["SD_pool"], "proxy": match[pipe],
                       "n_positive": pr["criteria"]["n_positive"], "needed": pr["criteria"]["positives_needed"],
                       "per_scene": distances(vals, pr["noise"]["SD_pool"], k, match[pipe])}
    counts["E6 P_FT leave-one-out"] = {
        left: {"SD_pool": c["noise"]["SD_pool"], "n_positive": c["criteria"]["n_positive"],
               "needed": c["criteria"]["positives_needed"],
               "per_scene": distances({s: (0.0 if v is None else v) for s, v in c["P"].items()}, c["noise"]["SD_pool"],
                                      1, match["fine-tuned"])}
        for left, c in loo.items()}
    sup = V7["tests"]["superiority"]["results"]["refit"]
    counts["E7 Delta_refit superiority count"] = {
        "k": 2, "SD_pool": sdp["refit"], "proxy": match["fine-tuned"], "sign": sup["sign"], "n_sign": sup["n_sign"],
        "needed": sup["needed"],
        "per_scene": distances({s: v["delta"] for s, v in P7["refit"]["per_scene"].items()}, sdp["refit"], 2,
                               match["fine-tuned"])}

    # Dace's rule
    for d in decisions:
        p = match[d["pipeline"]]
        d["matching_proxy"] = p
        d["ratio"] = (d["sigma_star"] / p) if d["sigma_star"] is not None and p > 0 else None
        d["below_rule"] = d["sigma_star"] is not None and d["sigma_star"] < RULE_FACTOR * p
    finite = [d for d in decisions if d["sigma_star"] is not None]
    reg = [d for d in finite if not d["se_form"].startswith("SD_pool / sqrt(n)")]

    def reading(pool, key):
        if not pool:
            return None
        d = min(pool, key=key)
        return {"decision": d["decision"], "se_form": d["se_form"], "sigma_star": d["sigma_star"],
                "matching_proxy": d["matching_proxy"], "twice_proxy": RULE_FACTOR * d["matching_proxy"],
                "ratio": d["ratio"], "drafted": bool(d["below_rule"])}

    readings = {"smallest sigma_O*, every form (as declared)": reading(finite, lambda d: d["sigma_star"]),
                "smallest sigma_O*, without section 25's sqrt(n) forms": reading(reg, lambda d: d["sigma_star"]),
                "smallest sigma_O* / matching proxy, every form": reading(
                    [d for d in finite if d["ratio"] is not None], lambda d: d["ratio"])}
    outs = {k: (v["drafted"] if v else None) for k, v in readings.items()}
    agree = len({v for v in outs.values() if v is not None}) <= 1
    head = readings["smallest sigma_O*, every form (as declared)"]
    if head is None:
        out = "no decision has a finite break-even up to the search bound: no run, disclosure only"
    elif head["drafted"]:
        out = "a targeted fine-tuned OGC-seed check is drafted"
    else:
        out = "no run, disclosure only"
    rule = {"factor": RULE_FACTOR, "readings": readings, "readings_agree": agree,
            "outcome": out + ("" if agree else " (the readings disagree: Dace decides)")}
    return {"declared_at": DECLARED_AT, "fails": fails, "reproduction": repro, "decisions": decisions,
            "component": component, "proxy": prox,
            "matching_proxy": match, "counts": counts, "rule": rule,
            "n": {"E5": n5, "E6 part (b)": n6, "E7": n7, "E10": len(d10)}}


# ------------------------------------------------------------------------------ output
def f9(x):
    return "-" if x is None else f"{x:.9f}"


def text_report(R) -> str:
    L = ["# E29's break-even (FINDINGS section 35): bench/gn/e29_breakeven.py's output", "",
         f"Declared at {R['declared_at']} (FINDINGS section 35), before any value here was computed. Post hoc, report "
         "only: nothing here changes a registered verdict.", ""]
    L += ["## Reproduction at sigma_O = 0", "", "| Value | Recomputed | Printed | Agrees |", "|---|---|---|---|"]
    for r in R["reproduction"]:
        got = r.get("got")
        g = f9(got) if isinstance(got, float) else ("-" if got is None else str(got))
        p = r.get("printed")
        pp = f9(p) if isinstance(p, float) else ("-" if p is None else str(p))
        L.append(f"| {r['value']} | {g} | {pp} | {'yes' if r['ok'] else 'NO'} |")
    L += ["", "## Break-even sigma_O* (dB) per decision", "",
          "| Decision | Matching pipeline | k | Standard error | Decision at sigma_O = 0 | sigma_O* (bisection) | "
          "sigma_O* (closed form) | Matching pooled proxy | sigma_O* / proxy | Below 2 x proxy |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for d in R["decisions"]:
        at0 = " / ".join(d["at_0"]) if isinstance(d["at_0"], tuple) else ("holds" if d["at_0"] else "fails")
        ratio = "-" if d["ratio"] is None else f"{d['ratio']:.3f}"
        L.append(f"| {d['decision']} | {d['pipeline']} | {d['k']} | {d['se_form']} | {at0} | {f9(d['sigma_star'])} | "
                 f"{f9(d['closed_form'])} | {f9(d['matching_proxy'])} | {ratio} | {'yes' if d['below_rule'] else 'no'} |")
    c = R["component"]
    L += ["", f"Component: {c['decision']}: at sigma_O = 0 {'holds' if c['at_0'] else 'fails'}; sigma_O* "
              f"{f9(c['sigma_star'])} dB (it cannot change the outcome by itself).", ""]
    L += ["## The proxy (dB^2 for pair variances; the proxy in dB)", ""]
    for pipe, groups in R["proxy"].items():
        for g, t in groups.items():
            p = t["pooled"]
            if "per_scene" not in t:
                L += [f"{pipe}, {g}, pooled over {p['n_pairs']} scene pairs: mean C3DGS row pair variance "
                      f"{p['mean_c_pair_var']:.3e}, mean OGC row pair variance {p['mean_o_pair_var']:.3e}, proxy^2 "
                      f"{p['proxy2']:+.3e}, proxy {p['proxy']:.6f} dB" + (" (proxy^2 <= 0)" if p["nonpositive"] else ""),
                      ""]
                continue
            L += [f"### {pipe}: {g}", "", "| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | "
                  "proxy | proxy^2 <= 0 |", "|---|---|---|---|---|---|"]
            for s, v in t["per_scene"].items():
                if v is None:
                    L.append(f"| {s} | missing | missing | - | - | - |")
                else:
                    L.append(f"| {s} | {v['c_pair_var']:.3e} | {v['o_pair_var']:.3e} | {v['proxy2']:+.3e} | "
                             f"{v['proxy']:.6f} | {'yes' if v['nonpositive'] else 'no'} |")
            L += [f"| pooled ({p['n_pairs']} scene pairs) | {p['mean_c_pair_var']:.3e} | {p['mean_o_pair_var']:.3e} | "
                  f"{p['proxy2']:+.3e} | {p['proxy']:.6f} | {'yes' if p['nonpositive'] else 'no'} |", ""]
    m = R["matching_proxy"]
    L += [f"Matching pooled proxies: unfine-tuned (E5 and E10) {m['unfine-tuned']:.6f} dB; fine-tuned (E6 part (b)) "
          f"{m['fine-tuned']:.6f} dB.", ""]
    L += ["## Count distances (descriptive)", ""]
    for tag, cnt in R["counts"].items():
        if tag == "E6 P_FT leave-one-out":
            L += [f"### {tag} (each case's own SD_pool; proxy {m['fine-tuned']:.6f} dB, k = 1)", "",
                  "| Left out | SD_pool | Positive | Needed | Smallest positive scene | its value / SD_pool | "
                  "with the proxy |", "|---|---|---|---|---|---|---|"]
            for left, cc in cnt.items():
                pos = {s: v for s, v in cc["per_scene"].items() if e5.r9(v["value"]) > 0}
                s_min = min(pos, key=lambda s: pos[s]["value"]) if pos else None
                L.append(f"| {left} | {cc['SD_pool']:.9f} | {cc['n_positive']} | {cc['needed']} | {s_min or '-'} | "
                         + (f"{pos[s_min]['in_SD_pool']:.3f} | {pos[s_min]['in_SD_pool_with_proxy']:.3f} |" if s_min
                            else "- | - |"))
            L.append("")
            continue
        L += [f"### {tag} (SD_pool {cnt['SD_pool']:.9f}; proxy {cnt['proxy']:.6f} dB; k = {cnt['k']})", ""]
        if "sign" in cnt:
            L.append(f"Scenes with Delta_bar's sign ({'+' if cnt['sign'] > 0 else '-'}): {cnt['n_sign']} of "
                     f"{len(cnt['per_scene'])}, {cnt['needed']} needed.")
        else:
            L.append(f"Positive: {cnt['n_positive']} of {len(cnt['per_scene'])}, {cnt['needed']} needed.")
        L += ["", "| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |", "|---|---|---|---|"]
        for s, v in cnt["per_scene"].items():
            L.append(f"| {s} | {v['value']:+.9f} | {v['in_SD_pool']:+.3f} | {v['in_SD_pool_with_proxy']:+.3f} |")
        L.append("")
    L += ["## Dace's rule", ""]
    for name, r in R["rule"]["readings"].items():
        if r is None:
            L.append(f"- {name}: no finite break-even")
            continue
        ratio = "-" if r["ratio"] is None else f"{r['ratio']:.3f}"
        L.append(f"- {name}: {r['decision']} ({r['se_form']}), sigma_O* {r['sigma_star']:.9f} dB against 2 x proxy "
                 f"{r['twice_proxy']:.9f} dB (ratio {ratio}): {'below' if r['drafted'] else 'not below'}")
    L += ["", f"Outcome: {R['rule']['outcome']}.", ""]
    return "\n".join(L)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output folder (created if missing)")
    a = ap.parse_args(argv)
    scenes5, V5 = load_e5()
    scenes6, V6 = load_e6()
    scenes7, V7 = load_e7()
    d10 = e10.load(E10_BASE)
    R = analyse(scenes5, V5, scenes6, V6, scenes7, V7, d10)
    if R["fails"]:
        print("STOP: the registered values do not reproduce:\n  " + "\n  ".join(R["fails"]))
        return 1
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "e29_breakeven.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(jsonable({k: v for k, v in R.items() if k != "fails"}), f, indent=1)
        f.write("\n")
    with open(os.path.join(a.out, "e29_breakeven.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text_report(R))
    print(text_report(R))
    return 0


if __name__ == "__main__":
    sys.exit(main())
