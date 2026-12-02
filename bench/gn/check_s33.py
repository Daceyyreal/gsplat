"""FINDINGS section 33: R33, the training-views-only transfer ratio (Amendment 21; exploratory, report only).
Recomputes, from the committed bundles only (``kaggle/gn_r33/S1``, ``kaggle/gn_r33/S2``):

- the ingest mechanics (``mechanics``): each scene's training and test counts against E5's or E6's committed split, the
  fold sizes against the pinned ``r33_cv_ratio.folds``, no test image name in ``fold_of``, finite r_f and D_f, D_probe
  on fold 0 only, OGC's 15 iterations (``call.iters`` and the reseed list), the guard line in every log and no
  ``Forbidden``, both sessions' wheel key and C3DGS build;
- per scene (Amendment 21 d-f, h.1): the fold gains, r_f, k_s, r_s (the mean of the fold ratios over folds with
  gain_in > 0), the ratio of the fold means, SE_naive and SE_s (Nadeau-Bengio, sd with k_s - 1, n_out/n_in = 1/3);
  D_f, D_s and its SEs, D_probe, n_train. Each is computed here independently and checked equal to the pinned
  functions (``ratio``, ``fold_se``) and to the values the job stored;
- **Amendment 21 e's rule first**, for r_s and separately for D_s, by the pinned ``usefulness`` and independently here;
- **only for a measure the rule calls informative** (h.2, h.3): Spearman's rho with P1, P2 and P_FT (section 29's
  registered values, PCHIP beside) over the scenes with a value, exact p over all n! orderings; for r_s, rho with E2's
  ratio on the eight scenes with both (section 32's), descriptive; for D_s, rho with P1 one-sided negative, rho with
  r_s descriptive, rho with n_train beside. A measure the rule calls uninformative gets no correlation: none is computed.

    .venv/Scripts/python.exe bench/gn/check_s33.py [--print]
"""
import functools
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "kaggle", "drafts"))

FINDINGS = os.path.join(REPO, "kaggle", "FINDINGS.md")
R33 = os.path.join(REPO, "kaggle", "gn_r33")
SCENES = ("bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom", "flowers", "treehill", "train")
SESSION = {"counter": "S1", **{s: "S2" for s in SCENES if s != "counter"}}
E2_SCENES = ("bonsai", "counter", "kitchen", "room", "truck", "flowers", "treehill", "train")  # section 32's eight
TARGETS = ("P1", "P2", "P_FT")
N_OUT_OVER_IN = 1.0 / 3.0  # Amendment 21 e
MIN_SCENES, FACTOR, MAD_K = 8, 2.0, 1.4826  # Amendment 21 e
SPLIT_META = {"bonsai": "kaggle/gn_e5/S3/gn5/gn5_meta_bonsai.json", "counter": "kaggle/gn_e5/S1/gn5/gn5_meta_counter.json",
              "kitchen": "kaggle/gn_e5/S1/gn5/gn5_meta_kitchen.json", "room": "kaggle/gn_e5/S1/gn5/gn5_meta_room.json",
              "truck": "kaggle/gn_e5/S2/gn5/gn5_meta_truck.json", "drjohnson": "kaggle/gn_e5/S2/gn5/gn5_meta_drjohnson.json",
              "playroom": "kaggle/gn_e5/S3/gn5/gn5_meta_playroom.json",
              "flowers": "kaggle/gn_e6/S4/gn6/gn5_meta_flowers.json",
              "treehill": "kaggle/gn_e6/S5/gn6/gn5_meta_treehill.json", "train": "kaggle/gn_e6/S4/gn6/gn5_meta_train.json"}
GUARD = "guards installed (scene readers, the test-camera accessor, the evaluation routine, psnr x2, lpips x2)"


def _json(rel):
    return json.load(open(os.path.join(REPO, rel), encoding="utf-8"))


def record(scene):
    return _json(f"kaggle/gn_r33/{SESSION[scene]}/{scene}/r33_{scene}.json")


def log_text(scene):
    return open(os.path.join(R33, SESSION[scene], f"log_{scene}.txt"), encoding="utf-8", errors="replace").read()


# ------------------------------------------------------------------ the mechanics (the ingest's table)
def mechanics():
    import r33_cv_ratio as r33

    rows, problems = {}, []
    sessions = {s: _json(f"kaggle/gn_r33/{s}/session_{s.lower()}.json") for s in ("S1", "S2")}
    setups = {s: _json(f"kaggle/gn_r33/{s}/setup.json") for s in ("S1", "S2")}
    for scene in SCENES:
        rec, log, ref = record(scene), log_text(scene), _json(SPLIT_META[scene])
        sc, fo = ref["split_check"], rec["folds"]
        n = rec["n_train"]
        row = {"n_train": n, "e_n_train": ref["n_train_views"], "test_dropped": rec["n_test_dropped"],
               "e_n_test": sc["n_test"], "fold_sizes": rec["fold_sizes"],
               "want_sizes": [r33.folds(n).count(i) for i in range(4)],
               "fold_of_n": len(rec["fold_of"]), "test_name_leak": len(set(rec["fold_of"]) & set(sc["test_names"])),
               "D_probe_fold0_only": fo[0]["D_probe"] is not None and all(f["D_probe"] is None for f in fo[1:]),
               "ogc_iters_call": sorted({f["ogc"]["call"]["iters"] for f in fo}),
               "reseed_len": sorted({len(f["ogc"]["reseeded_per_iteration"]) for f in fo}),
               "guard_line": f"{scene}: {GUARD}" in log, "forbidden": "Forbidden" in log,
               "finished": f"{scene}: finished" in log, "traceback": "Traceback" in log,
               "gn_checksum_max": max(f["gn_checksum_rel_diff"] for f in fo),
               "peak_cuda_reserved_gb": max(f["peak"]["cuda_max_reserved_gb"] for f in fo),
               "peak_host_gb": max(f["peak"]["host_max_rss_gb"] for f in fo),
               "exit": sessions[SESSION[scene]]["finished"][scene]["exit"]}
        row["ok"] = (row["n_train"] == row["e_n_train"] and row["test_dropped"] == row["e_n_test"]
                     and row["fold_sizes"] == row["want_sizes"] and row["fold_of_n"] == n and row["test_name_leak"] == 0
                     and row["D_probe_fold0_only"] and row["ogc_iters_call"] == [15] and row["reseed_len"] == [15]
                     and row["guard_line"] and not row["forbidden"] and row["finished"] and not row["traceback"]
                     and row["exit"] == 0 and row["gn_checksum_max"] < 1e-4 and row["peak_cuda_reserved_gb"] < 15.6)
        if not row["ok"]:
            problems.append(scene)
        rows[scene] = row
    env = {"keys": [setups[s]["wheel_key"] for s in ("S1", "S2")], "commit": [setups[s]["commit"] for s in ("S1", "S2")],
           "c3dgs_head": [setups[s]["c3dgs_build"].get("head") for s in ("S1", "S2")],
           "c3dgs_ok": [setups[s]["c3dgs_build"]["ok"] for s in ("S1", "S2")],
           "changed": sessions["S2"]["changed"], "deferred": sessions["S1"]["deferred"] + sessions["S2"]["deferred"]}
    env["ok"] = (env["keys"][0] == env["keys"][1] and env["commit"] == ["1d7ec069", "1d7ec069"]
                 and env["c3dgs_head"][0] == env["c3dgs_head"][1] and all(env["c3dgs_ok"]) and not env["changed"]
                 and not env["deferred"])
    if not env["ok"]:
        problems.append("sessions")
    return rows, env, problems


# ------------------------------------------------------------------ per scene, independently (Amendment 21 d-f)
def _sd(v):
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def se_pair(values):
    """(k, sd, SE_naive, SE_s) of the finite values; None SEs with fewer than two (Amendment 21 e)."""
    v = [x for x in values if x is not None and math.isfinite(x)]
    if len(v) < 2:
        return len(v), None, None, None
    sd = _sd(v)
    return len(v), sd, sd / math.sqrt(len(v)), sd * math.sqrt(1.0 / len(v) + N_OUT_OVER_IN)


def per_scene():
    import r33_cv_ratio as r33

    out, mismatches = {}, []
    for scene in SCENES:
        rec = record(scene)
        gi = [f["gain_in"] for f in rec["folds"]]
        go = [f["gain_out"] for f in rec["folds"]]
        r_f = [(o / i) if i > 0 else None for i, o in zip(gi, go)]
        ok_r = [x for x in r_f if x is not None]
        r_s = sum(ok_r) / len(ok_r) if ok_r else None
        rom = (sum(go) / len(go)) / (sum(gi) / len(gi)) if sum(gi) > 0 else None
        k, sd, se_n, se_s = se_pair(r_f)
        D_f = [f["D_f"] for f in rec["folds"]]
        D_s = sum(D_f) / len(D_f)
        kd, sdd, sed_n, sed_s = se_pair(D_f)
        row = {"gain_in": gi, "gain_out": go, "r_f": r_f, "k_s": k, "r_s": r_s, "ratio_of_means": rom, "sd": sd,
               "se_naive": se_n, "se_s": se_s, "D_f": D_f, "D_s": D_s, "D_k": kd, "D_sd": sdd, "D_se_naive": sed_n,
               "D_se_s": sed_s, "D_probe": rec["D_probe"], "n_train": rec["n_train"]}
        # the same through the pinned functions, and as the job stored them
        pin_r = r33.ratio(list(zip(gi, go)))
        pin_se, pin_dse = r33.fold_se(r_f), r33.fold_se(D_f)
        checks = [("r_f", r_f, pin_r["per_fold"]), ("r_f stored", r_f, [f["r_f"] for f in rec["folds"]]),
                  ("r_s", r_s, pin_r["mean_of_ratios"]), ("r_s stored", r_s, rec["ratio"]["mean_of_ratios"]),
                  ("ratio of means", rom, pin_r["ratio_of_means"]), ("rom stored", rom, rec["ratio"]["ratio_of_means"]),
                  ("SE_s", se_s, pin_se["se"]), ("SE_s stored", se_s, rec["ratio_se"]["se"]),
                  ("SE_naive", se_n, pin_se["se_naive"]), ("D_s stored", D_s, rec["D_s"]),
                  ("D SE_s", sed_s, pin_dse["se"]), ("D SE_s stored", sed_s, rec["D_se"]["se"]),
                  ("D_probe fold 0", rec["D_probe"], rec["folds"][0]["D_probe"])]
        for name, a, b in checks:
            if not _close(a, b):
                mismatches.append(f"{scene}: {name} {a!r} != {b!r}")
        out[scene] = row
    return out, mismatches


def _close(a, b, tol=1e-12):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ------------------------------------------------------------------ Amendment 21 e's rule, independently
def rule(values, ses):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    se = [x for x in ses if x is not None and math.isfinite(x)]
    out = {"n_with_value": len(vals), "n_with_se": len(se), "median_se": statistics.median(se) if se else None,
           "s_between": None, "sd": None}
    if len(vals) >= 2:
        med = statistics.median(vals)
        out["s_between"] = MAD_K * statistics.median([abs(v - med) for v in vals])
        out["sd"] = statistics.stdev(vals)
    out["threshold"] = FACTOR * out["median_se"] if out["median_se"] is not None else None
    out["informative"] = (len(vals) >= MIN_SCENES and out["median_se"] is not None
                          and out["s_between"] >= out["threshold"])
    return out


def rules(P):
    import r33_cv_ratio as r33

    res, mismatches = {}, []
    for name, vk, sk in (("r_s", "r_s", "se_s"), ("D_s", "D_s", "D_se_s")):
        mine = rule([P[s][vk] for s in SCENES], [P[s][sk] for s in SCENES])
        pin = r33.usefulness({s: P[s][vk] for s in SCENES}, {s: P[s][sk] for s in SCENES})
        for key in ("n_with_value", "n_with_se", "median_se", "s_between", "sd", "informative"):
            if not _close(mine[key], pin[key]) if not isinstance(mine[key], bool) else mine[key] != pin[key]:
                mismatches.append(f"rule {name}: {key} {mine[key]!r} != pinned {pin[key]!r}")
        mine["pinned_reason"] = pin["reason"]
        res[name] = mine
    return res, mismatches


# ------------------------------------------------------------------ exact Spearman, vectorized over all n! orderings
def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


@functools.lru_cache(maxsize=4)
def all_perms(n):
    """Every permutation of range(n) as an int8 array [n!, n], built by inserting each new element at every place."""
    import numpy as np

    P = np.zeros((1, 0), dtype=np.int8)
    for k in range(n):
        P = np.concatenate([np.insert(P, j, k, axis=1) for j in range(k + 1)], axis=0)
    return P


def spearman_exact(x, y, chunk=400_000):
    """rho (Pearson of mid-ranks), the exact two-sided p (|rho_perm| >= |rho| - 1e-12) and the exact one-sided p for a
    negative rho (rho_perm <= rho + 1e-12), over all n! orderings of y's ranks; and whether ties occurred."""
    import numpy as np

    rx, ry = np.array(ranks(x)), np.array(ranks(y))
    xc, yc = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((xc ** 2).sum()) * float((yc ** 2).sum()))
    rho = float((xc * yc).sum()) / den
    P = all_perms(len(x))
    two = neg = 0
    for a in range(0, P.shape[0], chunk):
        r = (yc[P[a:a + chunk]] @ xc) / den
        two += int((np.abs(r) >= abs(rho) - 1e-12).sum())
        neg += int((r <= rho + 1e-12).sum())
    tot = P.shape[0]
    ties = len(set(rx.tolist())) < len(x) or len(set(ry.tolist())) < len(y)
    return {"n": len(x), "rho": rho, "p_two": two / tot, "p_neg": neg / tot, "hits_two": two, "hits_neg": neg,
            "tot": tot, "ties": ties}


# ------------------------------------------------------------------ the reads, only behind an informative rule
def reads(P, R):
    out = {"r_s": None, "D_s": None}
    if R["r_s"]["informative"]:
        import check_s29 as c29
        import check_s32 as c32

        V = c29.facts()["vals"]
        ss = [s for s in SCENES if P[s]["r_s"] is not None]
        o = {}
        for ti, t in enumerate(TARGETS):
            for fi, fit in enumerate(("reg", "pchip")):
                o[(t, fit)] = spearman_exact([P[s]["r_s"] for s in ss], [V[s][ti][fi] for s in ss])
        e2 = c32.facts()["ratio"]
        both = [s for s in E2_SCENES if P[s]["r_s"] is not None]
        o[("E2 ratio", "-")] = spearman_exact([P[s]["r_s"] for s in both], [e2[s] for s in both])
        out["r_s"] = o
    if R["D_s"]["informative"]:
        import check_s29 as c29

        V = c29.facts()["vals"]
        o = {}
        for fi, fit in enumerate(("reg", "pchip")):
            o[("P1", fit)] = spearman_exact([P[s]["D_s"] for s in SCENES], [V[s][0][fi] for s in SCENES])
        if R["r_s"]["informative"]:  # a correlation of r_s: only if r_s is informative too (Amendment 21 e)
            both = [s for s in SCENES if P[s]["r_s"] is not None]
            o[("r_s", "-")] = spearman_exact([P[s]["D_s"] for s in both], [P[s]["r_s"] for s in both])
        o[("n_train", "-")] = spearman_exact([P[s]["D_s"] for s in SCENES], [P[s]["n_train"] for s in SCENES])
        out["D_s"] = o
    return out


GATE = ("bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom")  # section 29's sets


def f4(x):
    return f"{x:.4f}"


def strings(F):
    """Every row and number section 33 must hold, formatted as the text prints them."""
    P, R = F["P"], F["R"]
    rows = []
    for s in SCENES:
        p = P[s]
        rows.append(f"| {s} | {'gate' if s in GATE else 'development'} | {p['n_train']} | "
                    + ", ".join(f4(x) for x in p["r_f"]) + f" | {p['k_s']} | {f4(p['r_s'])} | {f4(p['ratio_of_means'])} | "
                    f"{f4(p['se_naive'])} | {f4(p['se_s'])} | {f4(p['D_s'])} | {f4(p['D_se_s'])} | {f4(p['D_probe'])} |")
    rule_rows = []
    for name in ("r_s", "D_s"):
        r = R[name]
        rule_rows.append(f"| {name} | {r['n_with_value']} | {r['s_between']:.6f} | {r['median_se']:.6f} | "
                         f"{r['threshold']:.6f} | {r['sd']:.4f} | {'informative' if r['informative'] else 'uninformative'} |")
    reads_rows = []
    d = F["reads"]["D_s"]
    if d is not None:
        for (other, fit), v in d.items():
            label = {"P1": f"P1 ({'registered' if fit == 'reg' else 'PCHIP'})", "n_train": "n_train", "r_s": "r_s"}[other]
            one = (f"{v['p_neg']:.4f} ({v['hits_neg']:,} of {v['tot']:,})" if other == "P1"
                   else "not declared")  # Amendment 21 f: one-sided negative for P1 only
            reads_rows.append(f"| D_s with {label} | {v['n']} | {v['rho']:+.4f} | {one} | {v['p_two']:.4f} |")
    margin = R["r_s"]["threshold"] - R["r_s"]["s_between"]
    rs = [P[s]["r_s"] for s in SCENES]
    nums = [f"short by {margin:.2e}", f"by {margin:.2e}, {100 * margin / R['r_s']['threshold']:.3f}% of the threshold",
            f"S_between {R['r_s']['s_between']:.6f} against 2 x median SE_s {R['r_s']['threshold']:.6f}",
            f"S_between {R['D_s']['s_between']:.6f} against {R['D_s']['threshold']:.6f}",
            f"Every r_s is below 1 ({f4(min(rs))} to {f4(max(rs))})" if max(rs) < 1 else "SOME r_s >= 1",
            f"at least {min(P[s]['D_s'] / P[s]['D_probe'] for s in SCENES):.2f} times its D_probe",
            "Every fold has gain_in > 0, so every scene has k_s = 4" if all(P[s]["k_s"] == 4 for s in SCENES)
            else "SOME FOLD HAS gain_in <= 0",
            f"10! = {math.factorial(10):,} orderings"]
    if d is not None:
        v = d[("P1", "reg")]
        nums.append(f"its rho with P1 is {v['rho']:+.4f} (one-sided exact p {v['p_neg']:.4f})")
        if not any(v2["ties"] for v2 in d.values()):
            nums.append("(no ties; P1's ranks are the same")
    return {"rows": rows, "rule": rule_rows, "reads": reads_rows, "nums": nums}


def run():
    import check_s21 as c21

    txt = open(FINDINGS, encoding="utf-8").read().replace("\r\n", "\n")
    s0 = txt.index("**R33, a training-views-only transfer ratio (section 33")
    summary = txt[s0:txt.index("\n\n", s0)]  # the top summary's entry is checked with the section
    sec = re.sub(r"\s+", " ", c21.section(txt, 33, "R33") + " " + summary)
    F = facts()
    fails = list(F["mismatches"]) + [f"mechanics: {p}" for p in F["mech_problems"]]
    exp = set()
    for v in strings(F).values():
        for s in v:
            exp.add(s)
            if re.sub(r"\s+", " ", s) not in sec:
                fails.append(f"not in the text: {s!r}")
    if F["R"]["r_s"]["informative"] or F["reads"]["r_s"] is not None:
        fails.append("the text is written for an uninformative r_s")
    if "no correlation of r_s is computed" not in sec:
        fails.append("the text must say that no correlation of r_s is computed")
    if any(v["ties"] for o in F["reads"].values() if o for v in o.values()):
        fails.append("ties occurred: the text must say mid-ranks were used")
    return {"n_numbers": len(exp), "fails": fails, "F": F}


def facts():
    rows, env, mech_problems = mechanics()
    P, mism = per_scene()
    R, rmism = rules(P)
    return {"mech": rows, "env": env, "mech_problems": mech_problems, "P": P, "mismatches": mism + rmism, "R": R,
            "reads": reads(P, R)}


def _print(F):
    print("mechanics problems:", F["mech_problems"], "| mismatches:", F["mismatches"])
    for name in ("r_s", "D_s"):
        R = F["R"][name]
        print(f"RULE {name}: n with value {R['n_with_value']}, n with SE {R['n_with_se']}, S_between "
              f"{R['s_between']}, 2 x median SE {R['threshold']} (median SE {R['median_se']}), sd {R['sd']} -> "
              f"{'INFORMATIVE' if R['informative'] else 'UNINFORMATIVE'} (pinned: {R['pinned_reason']})")
    for s in SCENES:
        p = F["P"][s]
        print(s, json.dumps({k: p[k] for k in ("r_f", "k_s", "r_s", "ratio_of_means", "se_naive", "se_s", "D_f", "D_s",
                                                "D_se_naive", "D_se_s", "D_probe", "n_train")}))
    for name, o in F["reads"].items():
        if o is None:
            print(f"{name}: uninformative, no correlation computed")
            continue
        for k, v in o.items():
            print(name, k, json.dumps(v))


def main() -> int:
    if "--print" in sys.argv:
        F = facts()
        _print(F)
        for k, v in strings(F).items():
            print(f"--- {k}")
            print("\n".join(v))
        return 0
    res = run()
    for f in res["fails"]:
        print("FAIL", f)
    print(f"FINDINGS section 33: {res['n_numbers']} recomputed rows and numbers, {len(res['fails'])} failures")
    return 1 if res["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
