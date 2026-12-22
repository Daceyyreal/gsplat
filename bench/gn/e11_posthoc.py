"""E11's post hoc quantities: **post hoc, computed before declaration** (FINDINGS' process note of 2026-12-21).

    .venv/Scripts/python.exe bench/gn/e11_posthoc.py --out kaggle/e11_analysis/e11_posthoc.json

They were computed in scratch while E11's committed output (``kaggle/e11_analysis/e11_analysis.json``, ``911980a6``)
was reviewed, before any declaration, contrary to FINDINGS' rule that a post hoc analysis is declared before it is
computed; the review's own script and output are kept in ``audits/e11_review_20261220/``. This file recomputes the same
quantities, with the review script's arithmetic in the same order, from the committed inputs only. None enters any
verdict, test of record or CLAIMS status; the registered readings (Amendment 23 e 5, in ``e11_analysis.json``) stay
primary.

The quantities (the note's items 1-4):
1. Per row (``ogc_gram``, ``ogc_gram_ft``, ``ogc_gram_ft_g``, ``refit_term``, ``c3dgs``, ``c3dgs_ft``), from its
   per-scene variances V_s in ``e11_analysis.json`` (2 df each, k = 7 scenes): each scene's share of sum V_s;
   Bartlett's test (statistic with its usual correction, df 6, upper tail); Cochran's C = max V_s / sum V_s, with its
   critical values for k = 7 groups of 3 (1 / (1 + (k - 1) / F(1 - alpha / k; 2, 2 (k - 1)))); Satterthwaite's
   df_eff = (sum V_s)^2 / sum(V_s^2 / 2); the 90% upper bound for sigma at df_eff, sqrt(sigma^2 df_eff /
   chi2_0.05(df_eff)), beside the registered one (df 14); and the same without kitchen (six scenes: sigma^2, df_eff,
   the bound at df_eff and at df 12). sigma_eq's estimate and bounds follow refit_term's, divided by sqrt(2).
2. ``readings.registered`` re-marked against each decision's sigma_star at the estimate, the registered 90% upper bound
   and the bound at df_eff ("below sigma_O*" or "not below").
3. Each leave-one-out case's own six-scene sigma_R (the mean of ``ogc_gram_ft``'s V_s without the scene left out), its
   upper bound at df 12, and the re-marks.
4. Kitchen's and bonsai's per-process PSNR_ii (``PSNR_ii``, e11.py:148) by session, from the committed bundles'
   latest copies (``kaggle/gn_e11/S*/gn11/``, read by ``e11.load``): each process's session (its kept attempt's), the
   five rows' values for o0, o1 and o2, o0 minus the mean of o1 and o2, |o1 - o2|, and the process farthest from the
   three-process mean.

The output: sorted keys, floats at full precision (``repr``), LF line endings on every platform, the top-level
``label``. ``bench/gn/test_gn.py`` checks every value against ``audits/e11_review_20261220/review_out.txt``, as text and
with no tolerance: 66 of the values (42 shares; 24 six-scene values of item 3) are rounded in that record, and are
checked there at its printed digits.
"""

import argparse
import hashlib
import json
import math
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import e11  # noqa: E402 (frozen; only its bundle reader is used)

ANALYSIS = os.path.join(REPO, "kaggle", "e11_analysis", "e11_analysis.json")
ANALYSIS_SHA256 = "6a16b89fcf35d8c6e3ed1df06cece3475eef73d40fb85bbb88fee954cfa2a1fa"  # as committed at 911980a6
BUNDLES = os.path.join(REPO, "kaggle", "gn_e11")
LABEL = "post hoc, computed before declaration (FINDINGS process note 2026-12-21)"
SCENES = ("bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom")
ROWS = {"ogc_gram": ("sigma", "ogc_gram"), "ogc_gram_ft": ("sigma", "ogc_gram_ft"),
        "ogc_gram_ft_g": ("sigma", "ogc_gram_ft_g"), "refit_term": ("refit_term", None),
        "c3dgs": ("c3dgs_spread", "c3dgs"), "c3dgs_ft": ("c3dgs_spread", "c3dgs_ft")}
SESSION_SCENES = ("kitchen", "bonsai")
SESSION_ROWS = ("c3dgs", "c3dgs_ft", "ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g")
BELOW, NOT_BELOW = "below sigma_O*", "not below"


def load_analysis(path=ANALYSIS):
    raw = open(path, "rb").read()
    h = hashlib.sha256(raw).hexdigest()
    if h != ANALYSIS_SHA256:
        raise SystemExit(f"{path}: sha256 {h}, not the committed {ANALYSIS_SHA256}")
    return json.loads(raw.decode("utf-8")), h


def _node(J, name):
    a, b = ROWS[name]
    return J[a] if b is None else J[a][b]


def _source(name):
    a, b = ROWS[name]
    return (a if b is None else f"{a}.{b}") + ".per_scene"


def bartlett(v, df_i=2):
    """Bartlett's statistic for k variances of df_i degrees of freedom each, and its chi2 (k - 1) upper tail."""
    kk = len(v)
    n_k = df_i * kk
    sp = sum(v) / kk
    num = n_k * math.log(sp) - df_i * sum(math.log(x) for x in v)
    den = 1 + (1 / (3 * (kk - 1))) * (kk / df_i - 1 / n_k)
    t = num / den
    return t, float(stats.chi2.sf(t, kk - 1))


def df_eff(v):
    """Satterthwaite's effective df of the mean of variances with 2 df each."""
    return sum(v) ** 2 / sum(x * x / 2 for x in v)


def upper90(s2, df):
    """The 90% interval's upper end for sigma (chi2 form): sqrt(s2 df / chi2_0.05(df))."""
    return math.sqrt(s2 * df / stats.chi2.ppf(0.05, df))


def cochran_critical(alpha, k, n):
    f = stats.f.ppf(1 - alpha / k, n - 1, (n - 1) * (k - 1))
    return float(1 / (1 + (k - 1) / f))


def _mark(value, star):
    return BELOW if value < star else NOT_BELOW


def per_row(J):
    """Item 1, per row."""
    out = {}
    for name in ROWS:
        nd = _node(J, name)
        ps = nd["per_scene"]
        tot = sum(ps.values())
        v = [ps[s] for s in SCENES]
        s2 = sum(v) / 7
        t, p = bartlett(v)
        de = df_eff(v)
        vk = [ps[s] for s in SCENES if s != "kitchen"]
        s2k = sum(vk) / 6
        dek = df_eff(vk)
        out[name] = {
            "source": _source(name),
            "per_scene_sum": tot,
            "shares": {s: ps[s] / tot for s in SCENES},
            "sigma2": s2,
            "sigma": math.sqrt(s2),
            "bartlett": {"chi2": t, "p": p},
            "cochran": {"C": max(v) / sum(v), "scene": max(ps, key=ps.get)},
            "df_eff": de,
            "upper90_df_eff": upper90(s2, de),
            "upper90_registered": nd["pooled"]["sigma_ci90"][1],
            "without_kitchen": {"sigma2": s2k, "sigma": math.sqrt(s2k), "df_eff": dek,
                                "upper90_df_eff": upper90(s2k, dek), "upper90_df12": upper90(s2k, 12)},
        }
    return out


def sigma_eq(J, rows):
    r = rows["refit_term"]
    return {"estimate": math.sqrt(r["sigma2"] / 2), "upper90_registered": J["refit_term"]["sigma_eq_ci90"][1],
            "upper90_df_eff": r["upper90_df_eff"] / math.sqrt(2),
            "without_kitchen": {"estimate": math.sqrt(r["without_kitchen"]["sigma2"] / 2),
                                "upper90_df_eff": r["without_kitchen"]["upper90_df_eff"] / math.sqrt(2)}}


def remarked(J, rows, eq):
    """Item 2: every registered reading at the estimate, the registered bound and the bound at df_eff."""
    out = []
    for i, d in enumerate(J["readings"]["registered"]):
        dec = d["decision"]
        if dec.startswith("E7"):
            est, rup, dup = eq["estimate"], eq["upper90_registered"], eq["upper90_df_eff"]
        else:
            r = rows["ogc_gram" if dec.startswith("E5") else "ogc_gram_ft"]
            est, rup, dup = r["sigma"], r["upper90_registered"], r["upper90_df_eff"]
        star = d["sigma_star"]
        out.append({"index": i, "decision": dec, "se_form": d["se_form"], "sigma_star": star, "estimate": est,
                    "upper90_registered": rup, "upper90_df_eff": dup, "at_estimate": _mark(est, star),
                    "at_upper90_registered": _mark(rup, star), "at_upper90_df_eff": _mark(dup, star)})
    return out


def leave_one_out(J):
    """Item 3: each leave-one-out case's own six-scene sigma_R, its bound at df 12, and the re-marks."""
    ps = J["sigma"]["ogc_gram_ft"]["per_scene"]
    out = []
    for i, d in enumerate(J["readings"]["registered"]):
        if "leave-one-out, " not in d["decision"]:
            continue
        left = d["decision"].split("leave-one-out, ")[1].split(" out")[0]
        v6 = [ps[s] for s in SCENES if s != left]
        s6 = math.sqrt(sum(v6) / 6)
        up12 = upper90(sum(v6) / 6, 12)
        star = d["sigma_star"]
        out.append({"index": i, "decision": d["decision"], "se_form": d["se_form"], "left_out": left,
                    "sigma_star": star, "sigma_R_six": s6, "upper90_df12": up12, "at_estimate": _mark(s6, star),
                    "at_upper90_df12": _mark(up12, star)})
    return out


def session_check(bundles=BUNDLES):
    """Item 4: kitchen's and bonsai's PSNR_ii per process, with each process's session."""
    data = e11.load(bundles)
    out = {}
    for scene in SESSION_SCENES:
        d = data[scene]
        sessions = {}
        for v in e11.SEEDS:
            pr = d["meta"]["processes"][e11.process_key(v)]
            kept = [a for a in pr["attempts"] if a["attempt"] == pr.get("final_attempt")]
            sessions[f"o{v}"] = kept[0].get("session") if kept else None
        rows = {}
        for row in SESSION_ROWS:
            o0, o1, o2 = (float(d["rows"][e11.config(row, v)]["PSNR_ii"]) for v in e11.SEEDS)
            m3 = (o0 + o1 + o2) / 3
            dev = [abs(o0 - m3), abs(o1 - m3), abs(o2 - m3)]
            far = max(range(3), key=lambda j: dev[j])
            rows[row] = {"o0": o0, "o1": o1, "o2": o2, "o0_minus_mean_o1_o2": o0 - (o1 + o2) / 2,
                         "abs_o1_minus_o2": abs(o1 - o2), "farthest_from_mean": f"o{far}"}
        out[scene] = {"latest_copy": d["session"], "sessions": sessions, "rows": rows}
    return out


def compute(analysis=ANALYSIS, bundles=BUNDLES):
    J, h = load_analysis(analysis)
    rows = per_row(J)
    eq = sigma_eq(J, rows)
    return {
        "label": LABEL,
        "inputs": {"e11_analysis_sha256": h},
        "per_row": rows,  # 1
        "cochran_critical": {"0.05": cochran_critical(0.05, 7, 3), "0.01": cochran_critical(0.01, 7, 3)},  # 1
        "sigma_eq": eq,  # 1, for refit_term
        "remarked": remarked(J, rows, eq),  # 2
        "leave_one_out_six_scene": leave_one_out(J),  # 3
        "session_check": session_check(bundles),  # 4
    }


def write(res, out):
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the post hoc JSON (kaggle/e11_analysis/e11_posthoc.json)")
    a = ap.parse_args(argv)
    write(compute(), a.out)
    print(f"E11 post hoc ({LABEL}): written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
