"""E11 S1's measured times per scene and per process, from the extracted bundle (mechanics only: no row value read).

    python s1_times.py <gn11 dir>

Per scene: the job's run time (timings_S1.json, the notebook's measure), its setup (the job's start to its first C3DGS
step), each process's span (its C3DGS step to the next process's C3DGS step, or to the job's last step's end), and the
ratio of each process's span to 23 f's basis (E6's j0_p0 block + E7's G row, kaggle/e11_scenes.py)."""
import calendar
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
G = sys.argv[1]
REPO = sys.argv[2] if len(sys.argv) > 2 else "F:/gsplat"
sys.path.insert(0, os.path.join(REPO, "kaggle"))
import e11_scenes as es  # noqa: E402


def utc(ts):
    return calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%S"))


tim = json.load(open(os.path.join(G, "timings_S1.json")))
out = {}
for scene in es.SCENES:
    p = os.path.join(G, f"gn5_meta_{scene}.json")
    if not os.path.exists(p):
        continue
    m = json.load(open(p))
    t0 = utc(m["sessions"][0]["started"])
    steps = [s for s in m["steps"] if "timestamp" in s]
    ends = [utc(s["timestamp"]) + (s.get("time_s") or 0) for s in steps]
    c3 = [s for s in steps if s["name"].startswith("c3dgs_")]
    spans = {}
    for i, c in enumerate(c3):
        a = utc(c["timestamp"])
        b = utc(c3[i + 1]["timestamp"]) if i + 1 < len(c3) else max(ends)
        spans[c["name"][len("c3dgs_"):]] = b - a
    basis = es.E6_BLOCK_S[scene] + es.G_ROW_S[scene]
    out[scene] = {"run_s": tim.get(f"gn_e11_{scene}_h0_s"), "setup_s": (utc(c3[0]["timestamp"]) - t0) if c3 else None,
                  "spans_s": spans, "basis_s": basis, "high_s": es.HIGH_S[scene],
                  "ratio_to_basis": {k: v / basis for k, v in spans.items()},
                  "c3dgs_run_time_s": {k: (m["runs"].get(k) or {}).get("time_s") for k in spans},
                  "tail_after_last_s": None}
    print(scene, json.dumps(out[scene], default=lambda x: round(x, 1)))
json.dump(out, open(os.path.join(os.path.dirname(G.rstrip("/\\")), "..", "s1_times.json"), "w"), indent=1)
