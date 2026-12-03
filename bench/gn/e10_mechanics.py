"""E10's mechanics (kaggle/drafts/E10_SMOKE_CHECKLIST.md, every item scripted) and the OGC-seed identity, from the
committed bundles only; no analysis value. Report only: what FINDINGS quotes about the runs' mechanics comes from here.

    .venv/Scripts/python.exe bench/gn/e10_mechanics.py --out <dir>     # writes <dir>/e10_mechanics.json and .txt

Written 2026-12-04 after the bundles were ingested (the same checks were first run by a session script on the
extracted zips before the ingest; this is that script, committed, reading the committed copies). Inputs by explicit
path only: ``kaggle/gn_e10/S1/gn10/`` and ``S2/gn10/``, each scene's files named from Amendment 22 c's session lists,
and ``kaggle/e10_sessions.json``. It exits 1 if any check fails.

The checks (the checklist's sections): 1. setup (the pin, the GPU, the wheel key, C3DGS's build at 2a234af5 with the
declared <cstdint> retry, OGC's preflight on both sources and the chain's choice); 2. the 25-row job (every row ok,
four settled processes, one attempt each, no OOM, no deviation, the sanity line ok, the fork's checks empty, the job's
last line); 3. R40 (the guard, no 'Forbidden', overlap 0, the model unchanged, 64 probes, the int8 steps, the
colour-quantized count equal to the j = 0, seed 0 process's, the gradient norms, the blocks, g and the negative counts
and the probe-consistent block in every reading, xyz); 4. memory (each C3DGS run's reserved peak, R40's reserved peak
against the checklist's 14 GB bound, host RSS against the session's RAM); 5. timing; 6. the bundle (CSV and JSON only, no
e-mail address, no OGC source marker). Beside them: the test views against ceil(n / 8); labels_survived and
codebook_int8 on every row; and the **OGC-seed identity**: OGC's side (the oo-vs-ogc_gram sanity record, and the
ogc_gram / e10_oo / e10_oc rows' distinct indices, codebook entries and both entropies) equal between the j = 0
processes seeded 0 and 1, scene by scene, with the C3DGS side (cc-vs-c3dgs record; c3dgs / e10_cc / e10_co rows) shown
beside.
"""
import argparse
import csv
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
E10 = os.path.join(REPO, "kaggle", "gn_e10")
SESSION_SCENES = {"S1": ("drjohnson", "playroom", "truck"), "S2": ("kitchen", "room", "bonsai", "counter")}
PIN = "7a72fded"
C3DGS = "2a234af5"
OGC_HEAD, OGC_TREE = "49ccae72e75eec9877354ed72074827531f7fd79", "9feebced57d11c6204077baa717528952be811ce"
WHEEL_KEY = "33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5"
ROWS = ("c3dgs", "ogc_gram", "e10_cc", "e10_co", "e10_oc", "e10_oo")
PROCS = {"j0_p0": (0, 0), "j0_p1": (0, 1), "j-1_p0": (-1, 0), "j+1_p0": (1, 0)}
R40_BOUND = 14e9  # the checklist's section 4: "It must stay under about 14 GB reserved"
GUARD = "R40: training-view guard installed (runner.valset, protocol ii views, the harness's evaluation (eval_views))"
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
OGC_MARKERS = (b"def gram_kmeans", b"PolyForm Noncommercial License", b"class VectorQuantize")
OGC_COLS = ("distinct_indices", "codebook_distinct", "index_entropy_bits", "codebook_entropy_bits")


def config(j, seed, row):
    return (f"p{seed}_" if j == 0 else f"j{j:+d}_p{seed}_") + row


def run(base: str = E10) -> dict:
    fails, rec = [], {"sessions": {}, "scenes": {}}

    def check(ok, what):
        if not ok:
            fails.append(what)
        return bool(ok)

    for S, scenes in SESSION_SCENES.items():
        g = os.path.join(base, S, "gn10")
        names = sorted(os.listdir(g))  # inside gn10/ only
        want = sorted([f"gn5_env_{S}.json", f"gn5_summary_{S}.json", f"timings_{S}.json", "gn5_attempt.json",
                       "gn5_c3dgs_build.json", "gn5_ogc_preflight.json"]
                      + [f"{p}{sc}{x}" for sc in scenes for p, x in (("gn5_meta_", ".json"), ("gn5_results_", ".csv"),
                                                                     ("gn10_r40_", ".json"), ("gn_e10_", "_log_tail.json"))])
        check(names == want, f"{S}: the bundle's files are exactly the expected {len(want)}")
        env = json.load(open(os.path.join(g, f"gn5_env_{S}.json"), encoding="utf-8"))
        build = json.load(open(os.path.join(g, "gn5_c3dgs_build.json"), encoding="utf-8"))
        pre = json.load(open(os.path.join(g, "gn5_ogc_preflight.json"), encoding="utf-8"))
        att = json.load(open(os.path.join(g, "gn5_attempt.json"), encoding="utf-8"))
        timings = json.load(open(os.path.join(g, f"timings_{S}.json"), encoding="utf-8"))
        rcs = [(s["name"], s.get("returncode")) for s in build["steps"]]
        bad = [x for x in rcs if x[1] != 0]
        check(env["gsplat_commit"].startswith(PIN) and env["session"] == S, f"{S}: gsplat commit and session")
        check(env["gpu"]["name"] == "Tesla T4", f"{S}: GPU")
        check(env["wheel_key"] == WHEEL_KEY and env["wheel_restored"] is True, f"{S}: wheel key restored")
        check(build["commit"].startswith(C3DGS) and build["ok"] is True and build["failed_step"] is None
              and (bad == [] or (bad == [("diff_gaussian_rasterization", 1)]
                                 and ("diff_gaussian_rasterization_cstdint", 0) in rcs
                                 and any("cstdint" in d for d in build["deviations"]))),
              f"{S}: C3DGS build (the declared <cstdint> retry only)")
        lines = pre.get("lines") or []
        for src in ("url", "dataset"):
            ls = [x for x in lines if x.startswith(f"OGC PREFLIGHT {src}")]
            check(len(ls) == 1 and " ok " in ls[0] and OGC_HEAD in ls[0] and OGC_TREE in ls[0], f"{S}: preflight {src}")
        check(pre.get("first_ok") == "url", f"{S}: the chain uses url")
        check(att.get("e10") is True and att.get("session") == S, f"{S}: gn5_attempt")
        rec["sessions"][S] = {"gpu": env["gpu"], "wheel_key": env["wheel_key"], "wheel_restored": env["wheel_restored"],
                              "build_nonzero_steps": bad, "timings_s": timings,
                              "gsplat_commit": env["gsplat_commit"], "ogc_chain": pre.get("first_ok")}
        for sc in scenes:
            m = json.load(open(os.path.join(g, f"gn5_meta_{sc}.json"), encoding="utf-8"))
            r40 = json.load(open(os.path.join(g, f"gn10_r40_{sc}.json"), encoding="utf-8"))
            tail = json.load(open(os.path.join(g, f"gn_e10_{sc}_log_tail.json"), encoding="utf-8"))
            with open(os.path.join(g, f"gn5_results_{sc}.csv"), newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            by = {r["config"]: r for r in rows}
            s = {"session": S}
            check(m["experiment"] == "E10" and all(x["commit"].startswith(PIN) for x in m["sessions"]), f"{sc}: E10 at the pin")
            check(m["c3dgs_commit"].startswith(C3DGS) and m["ogc_commit"] == OGC_HEAD, f"{sc}: C3DGS and OGC commits")
            oc = m["ogc_clone"]
            check(oc["ok"] and oc["verified"] and oc["head"] == OGC_HEAD and oc["tree"] == OGC_TREE
                  and oc["ogc_source"] == "url" and m["ogc_source"] == "url", f"{sc}: OGC clone verified, source url")
            check(m["k"] == 4096 and m["lam"] == 0.001 and m["sanity_bound"] == 0.5, f"{sc}: K, lam, the sanity bound")
            want_cfg = {config(j, sd, r) for (j, sd) in PROCS.values() for r in ROWS} | {"uncompressed"}
            check(len(rows) == 25 and set(by) == want_cfg and all(r["status"] == "ok" for r in rows)
                  and all(r["gsplat_commit"].startswith(PIN) for r in rows), f"{sc}: 25 rows, all ok, at the pin")
            check(all(int(float(by[c]["npz_bytes"])) > 0 and by[c]["PSNR_ii"] != "" for c in want_cfg - {"uncompressed"}),
                  f"{sc}: bytes and PSNR on every compressed row")
            check(m["missing_or_failed"] == [] and m["unsettled_processes"] == [] and m["deviations"] == []
                  and m["failed_steps"] == [] and m["skipped_steps"] == [] and m["done"] is True
                  and not m.get("deadline_cuts"), f"{sc}: nothing missing, unsettled, deviated, failed, skipped or cut")
            check(tail["exit_code"] == 0 and tail["tail"][-1] == f"[{sc}] E10 job DONE", f"{sc}: exit 0 and the DONE line")
            s["processes"] = {}
            for pk, p in m["processes"].items():
                a = p["attempts"]
                ok = (len(a) == 1 and a[0]["attempt"] == 0 and a[0]["oom"] is False and a[0]["results_exist"] is True
                      and a[0]["primary_missing"] is False and a[0]["checks_failed"] == [] and a[0]["status"] == "ok"
                      and a[0]["c3dgs_eval"]["all_evaluated"] and p["settled"] and p["outcome"] == "done")
                check(ok, f"{sc} {pk}: one attempt, no OOM, settled, checks empty")
                san = p["fork"][str(p["final_attempt"])]["e10"]["sanity"]
                run_ = m["runs"][a[0]["name"]]
                check(san["verdict"] == "ok" and all(math.isfinite(v["d_rel"]) and v["d_rel"] < 0.5
                                                     for v in san["pairs"].values()), f"{sc} {pk}: sanity ok")
                check(run_["returncode"] == 0 and run_["ok"], f"{sc} {pk}: the C3DGS run's exit code")
                s["processes"][pk] = {"device": a[0]["device"], "oom": a[0]["oom"],
                                      "d_rel": {q: v["d_rel"] for q, v in san["pairs"].items()},
                                      "c3dgs_max_memory_reserved": run_["wrapper"]["max_memory_reserved"],
                                      "c3dgs_wall_s": run_["wrapper"]["wall_s"]}
            n_all, nt = m["loaded_size_check"]["views"], m["split_check"]["n_test"]
            check(nt == math.ceil(n_all / 8) and m["n_train_views"] == n_all - nt, f"{sc}: test views = ceil(n / 8)")
            s["views"] = {"n": n_all, "n_test": nt, "n_train": m["n_train_views"]}
            # R40
            blob = json.dumps(m) + json.dumps(tail) + json.dumps(r40)
            check(m["r40"]["ok"] is True and sum(GUARD in x for x in tail["tail"]) == 1 and "Forbidden" not in blob
                  and "BUNDLE GUARD" not in blob, f"{sc}: R40 ok, the guard line, no Forbidden, no bundle guard")
            check(r40["train_test_overlap"] == 0 and r40["n_train_views"] == m["n_train_views"]
                  and r40["model_unchanged"] is True and r40["model_sha1_before"] == r40["model_sha1_after"]
                  and r40["probes"] == 64 and r40["geometry_qa_read_at"] == "c3dgs_save"
                  and r40["int8_steps"]["opacity"] > 0 and r40["int8_steps"]["scaling_factor"] > 0
                  and r40["n_colour_quantized"] == m["processes"]["j0_p0"]["fork"]["0"]["n_colour_quantized"],
                  f"{sc}: R40's training-view, model, probe, int8 and count records")
            for att_ in ("colour", "opacity", "log_scaling_factor_u", "xyz"):
                gn = r40["grad_norms"][att_]
                check(all(math.isfinite(gn[k]) and gn[k] > 0 for k in ("rms_all", "rms_rows")) and gn["n_none"] == 0
                      and gn["n_probe_views"] == 64 * r40["n_train_views"], f"{sc}: gradient norms {att_}")
            bc = r40["blocks_check"]
            check(bc["finite"] and bc["nonzero"] and all(bc[h]["n_zero_trace"] < bc[h]["n"] for h in "AB"),
                  f"{sc}: blocks finite and nonzero")
            for half in ("primary", "half_A", "half_B"):
                for ridge in ("primary", "fixed_0.001", "fixed_0.01"):
                    x = r40[half][ridge]
                    check(x["g_db"] is not None and math.isfinite(x["g_db"]) and x["g_db"] > 0
                          and 0 < x["Delta"] < r40["sse_c"] and "n_negative_eSe" in x and "share_negative_eSe" in x
                          and 0 <= x["consistent"]["rho_e"] <= 1 and 0 <= x["consistent"]["f"] <= 1,
                          f"{sc}: R40 {half}/{ridge}")
            check(r40["xyz"]["computed"] is True, f"{sc}: xyz computed")
            sr = (m["sessions"][0].get("session_ram") or {}).get("total_bytes")
            rss = max([st["host_rss"]["rss_peak_bytes"] for st in m["steps"] if isinstance(st.get("host_rss"), dict)
                       and st["host_rss"].get("rss_peak_bytes")]
                      + [r_["wrapper"]["host_rss"]["rss_peak_bytes"] for r_ in m["runs"].values()])
            check(sr is not None and rss < sr - 2e9, f"{sc}: host RSS under the session's RAM less 2 GB")
            s["r40"] = {"cuda_peak_reserved": r40["cuda_peak_reserved"], "cuda_peak": r40["cuda_peak"],
                        "within_checklist_bound_14GB": r40["cuda_peak_reserved"] < R40_BOUND,
                        "pass_time_s": r40["pass_time_s"], "n_colour_quantized": r40["n_colour_quantized"],
                        "gpu_total_memory": env["gpu"]["total_memory"]}
            s["host_rss_peak_bytes"], s["session_ram_bytes"] = rss, sr
            s["job_s"] = m["timings_s"]["job"]
            s["labels_survived_codebook_int8_values"] = sorted({r.get("labels_survived", "<absent>") for r in rows}
                                                               | {r.get("codebook_int8", "<absent>") for r in rows})
            # the OGC-seed identity (j = 0, seeds 0 and 1)
            p0, p1 = m["processes"]["j0_p0"]["fork"]["0"]["e10"]["sanity"]["pairs"], \
                m["processes"]["j0_p1"]["fork"]["0"]["e10"]["sanity"]["pairs"]
            same = {"e10_oo_vs_ogc_gram_record": p0["e10_oo_vs_ogc_gram"] == p1["e10_oo_vs_ogc_gram"],
                    "e10_cc_vs_c3dgs_record": p0["e10_cc_vs_c3dgs"] == p1["e10_cc_vs_c3dgs"]}
            for r in ROWS:
                same[r] = {c: by[config(0, 0, r)][c] == by[config(0, 1, r)][c] for c in OGC_COLS}
            s["seed0_vs_seed1_equal"] = same
            s["n_colour_quantized_equal_seed0_seed1"] = (by[config(0, 0, "c3dgs")]["n_colour_quantized"]
                                                         == by[config(0, 1, "c3dgs")]["n_colour_quantized"])
            rec["scenes"][sc] = s
        # the bundle: file types, e-mail addresses, OGC markers
        exts = sorted({os.path.splitext(n)[1] for n in names})
        hits = [n for n in names for x in [open(os.path.join(g, n), "rb").read()] if EMAIL.search(x)]
        marks = [n for n in names for x in [open(os.path.join(g, n), "rb").read()] if any(k in x for k in OGC_MARKERS)]
        check(exts == [".csv", ".json"] and not hits and not marks, f"{S}: CSV and JSON only, no e-mail, no OGC marker")
        rec["sessions"][S].update(file_types=exts, email_files=hits, ogc_marker_files=marks)
    ogc_side = all(s["seed0_vs_seed1_equal"]["e10_oo_vs_ogc_gram_record"]
                   and all(all(s["seed0_vs_seed1_equal"][r].values()) for r in ("ogc_gram", "e10_oo", "e10_oc"))
                   for s in rec["scenes"].values())
    c_side_differs = all(not s["seed0_vs_seed1_equal"]["e10_cc_vs_c3dgs_record"]
                         and not all(s["seed0_vs_seed1_equal"]["c3dgs"].values()) for s in rec["scenes"].values())
    rec["ogc_seed_identity"] = {"ogc_side_equal_on_every_scene": ogc_side,
                                "c3dgs_side_differs_on_every_scene": c_side_differs}
    allp = [(sc, pk, v) for sc, s in rec["scenes"].items() for pk, v in s["processes"].items()]
    rec["summary"] = {
        "d_rel_max": {q: max(((v["d_rel"][q], sc, pk) for sc, pk, v in allp)) for q in allp[0][2]["d_rel"]},
        "d_rel_min": {q: min(((v["d_rel"][q], sc, pk) for sc, pk, v in allp)) for q in allp[0][2]["d_rel"]},
        "c3dgs_reserved_max": max((v["c3dgs_max_memory_reserved"], sc, pk) for sc, pk, v in allp),
        "r40_reserved": {sc: s["r40"]["cuda_peak_reserved"] for sc, s in rec["scenes"].items()},
        "r40_over_checklist_bound": sorted(sc for sc, s in rec["scenes"].items()
                                           if not s["r40"]["within_checklist_bound_14GB"]),
    }
    rec["fails"] = fails
    return rec


def report(r: dict) -> str:
    L = ["E10 mechanics (bench/gn/e10_mechanics.py; kaggle/drafts/E10_SMOKE_CHECKLIST.md scripted). Report only.", ""]
    for S, s in r["sessions"].items():
        L.append(f"{S}: GPU {s['gpu']['name']} x{s['gpu']['count']} ({s['gpu']['total_memory']} B); wheel {s['wheel_key']} "
                 f"restored {s['wheel_restored']}; gsplat {s['gsplat_commit'][:8]}; OGC chain {s['ogc_chain']}; C3DGS "
                 f"build nonzero steps {s['build_nonzero_steps']} (the declared <cstdint> retry); files {s['file_types']}, "
                 f"e-mail {s['email_files']}, OGC markers {s['ogc_marker_files']}; timings {json.dumps(s['timings_s'])}")
    L.append("")
    for sc, s in r["scenes"].items():
        x = s["r40"]
        L.append(f"{sc} ({s['session']}): views {s['views']['n']}, test {s['views']['n_test']}, train {s['views']['n_train']}; "
                 f"R40 reserved {x['cuda_peak_reserved'] / 1e9:.2f} GB of {x['gpu_total_memory'] / 1e9:.2f} GB "
                 f"(allocated {x['cuda_peak'] / 1e9:.2f}; under 14 GB: {x['within_checklist_bound_14GB']}), pass "
                 f"{x['pass_time_s']:.0f} s; host RSS peak {s['host_rss_peak_bytes'] / 1e9:.2f} of "
                 f"{s['session_ram_bytes'] / 1e9:.2f} GB; job {s['job_s']:.0f} s")
        for pk, v in s["processes"].items():
            L.append(f"   {pk}: d_rel oo-vs-ogc_gram {v['d_rel']['e10_oo_vs_ogc_gram']:.6f}, cc-vs-c3dgs "
                     f"{v['d_rel']['e10_cc_vs_c3dgs']:.6f}; C3DGS run reserved {v['c3dgs_max_memory_reserved'] / 1e9:.2f} GB, "
                     f"{v['c3dgs_wall_s']:.0f} s; device {v['device']}, oom {v['oom']}")
        eq = s["seed0_vs_seed1_equal"]
        L.append(f"   seed 0 vs 1 at j = 0 equal: oo-vs-ogc_gram record {eq['e10_oo_vs_ogc_gram_record']}, cc-vs-c3dgs "
                 f"record {eq['e10_cc_vs_c3dgs_record']}; " + "; ".join(
                     f"{rw} {all(eq[rw].values())}" for rw in ROWS)
                 + f"; n_colour_quantized {s['n_colour_quantized_equal_seed0_seed1']}; labels_survived/codebook_int8 "
                   f"values {s['labels_survived_codebook_int8_values']}")
    sm = r["summary"]
    L += ["", f"d_rel max: " + "; ".join(f"{q} {v[0]:.6f} ({v[1]} {v[2]})" for q, v in sm["d_rel_max"].items()),
          f"d_rel min: " + "; ".join(f"{q} {v[0]:.6f} ({v[1]} {v[2]})" for q, v in sm["d_rel_min"].items()),
          f"C3DGS runs' reserved max: {sm['c3dgs_reserved_max'][0] / 1e9:.2f} GB ({sm['c3dgs_reserved_max'][1]} "
          f"{sm['c3dgs_reserved_max'][2]})",
          "R40 reserved: " + ", ".join(f"{sc} {v / 1e9:.2f}" for sc, v in sm["r40_reserved"].items())
          + f" GB; over the checklist's 14 GB bound: {sm['r40_over_checklist_bound']}",
          f"OGC-seed identity: OGC side equal between seeds 0 and 1 on every scene: "
          f"{r['ogc_seed_identity']['ogc_side_equal_on_every_scene']}; C3DGS side differs on every scene: "
          f"{r['ogc_seed_identity']['c3dgs_side_differs_on_every_scene']}",
          f"checks failed: {len(r['fails'])}"] + [f"   FAIL {f}" for f in r["fails"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "e10_mechanics.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(r, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    txt = report(r)
    with open(os.path.join(a.out, "e10_mechanics.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    sys.stdout.write(txt)
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
