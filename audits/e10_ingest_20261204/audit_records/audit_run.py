"""Run every checker and number generator in one audit worktree, with the discovery hooks on.

    python audit_run.py <state A|B> <worktree> <scratch out root>

Per run: stdout, stderr, exit code and wall time; --out targets under <out root>/<state>/out/; hook logs under
<out root>/<state>/hooks/<run name>/.
"""
import json, os, subprocess, sys, time

state, wt, root = sys.argv[1], sys.argv[2], sys.argv[3]
PY = "F:/gsplat/.venv/Scripts/python.exe"
SP = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(root, state, "out")
os.makedirs(OUT, exist_ok=True)

RUNS = [(f"check_s{i}", ["bench/gn/check_s%d.py" % i]) for i in range(11, 34)]
RUNS += [
    ("e5_verdict", ["bench/gn/e5_verdict.py", "kaggle/gn_e5", "--out", f"{OUT}/gn5_verdict.json"]),
    ("e6_b", ["bench/gn/e6.py", "b", "kaggle/gn_e6", "--out", f"{OUT}/gn6_verdict_b.json"]),
    ("e6_a", ["bench/gn/e6.py", "a", "kaggle/gn_e6", "--out", f"{OUT}/gn6_reader_a.json"]),
    ("e7", ["bench/gn/e7.py", "kaggle/gn_e7", "--out", f"{OUT}/gn7_verdict.json"]),
    ("bd_sensitivity", ["bench/gn/bd_sensitivity.py", "--out", f"{OUT}/bd_sensitivity.json"]),
]
RUNS += [(n, [f"bench/gn/{n}.py"]) for n in ("e3p_estimate", "e3r_estimate", "e4q_estimate", "e5_estimate",
                                              "e5_feasibility", "e6_estimate", "e6_feasibility", "e7_estimate")]
RUNS += [(n, [f"kaggle/drafts/{n}.py"]) for n in ("e8_estimate_draft", "e9_dl3dv_power_draft", "e9_v3_cost_draft",
                                                  "e9_spearman_power_draft")]
RUNS += [(n, [f"paper/figs/{n}.py"]) for n in ("f1_rd_curves", "f2_p1_decomposition", "f4_ac_refit", "f5_codewords",
                                               "t1_e5_primaries", "t2_e6_pft", "t3_e6_part_a", "e7_make_all",
                                               "appendix_tables", "check_figs")]
RUNS += [("check_tex", ["paper/tex/check_tex.py"])]

tmp = os.path.join(root, state, "tmp")
os.makedirs(tmp, exist_ok=True)
summary = []
for name, argv in RUNS:
    hooks = os.path.join(root, state, "hooks", name)
    os.makedirs(hooks, exist_ok=True)
    env = dict(os.environ, AUDIT_LOG_DIR=hooks, AUDIT_ROOT=wt, PYTHONPATH=os.path.join(SP, "audit"),
               GN_OGC_SRC="F:/ogc_restore/ogc-3dgs", GN_C3DGS_SRC="F:/c3dgs_src_2a234af5", PYTHONIOENCODING="utf-8",
               TMP=tmp, TEMP=tmp, MPLBACKEND="Agg")
    t = time.time()
    try:
        r = subprocess.run([PY, *argv], cwd=wt, env=env, capture_output=True, timeout=3600)
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = "timeout", e.stdout or b"", e.stderr or b""
    dt = time.time() - t
    with open(os.path.join(root, state, f"{name}.stdout"), "wb") as f:
        f.write(so)
    with open(os.path.join(root, state, f"{name}.stderr"), "wb") as f:
        f.write(se)
    summary.append({"name": name, "argv": argv, "rc": rc, "seconds": round(dt, 1)})
    print(state, name, rc, round(dt, 1), flush=True)
json.dump(summary, open(os.path.join(root, state, "summary.json"), "w"), indent=1)
