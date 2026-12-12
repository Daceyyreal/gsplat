"""E11 S2's projected timeline, in series on GPU 0 (Amendment 23 note 5 iv): kitchen's j0_p0_o1 and o2, then room's and
drjohnson's three processes, against 9.5 h (no job starts later), 10.5 h (no C3DGS run starts later), 11 h (the
deadline) and the guard (a process starts only if its high estimate, kaggle/e11_scenes.py's HIGH_S, fits in the time
left before 10.5 h).

Inputs, all recorded: S1's bundle (F:/e11_s1_work/e11_s1/S1/gn11): the notebook's time before its lanes, the jobs' launch
lags and gaps, kitchen's setup and its measured process (j0_p0_o0), and the ratio of each of S1's 13 measured processes
to 23 f's basis (E6's j0_p0 block + E7's arm G row, e11_scenes.E6_BLOCK_S + G_ROW_S); room's and drjohnson's setup from
the E7 and E10 records (the largest); their processes from the basis times S1's ratios (lowest and highest), and at
the high estimate (1.5 x the basis) as the pessimistic case. A wheel build, if the image's key changed, adds E7 S11's
4,035 s (a variant). Mechanics only: no row value is read.

    python s2_projection.py <S1 gn11 dir> <repo>
"""
import calendar
import glob
import json
import os
import re
import sys
import time

G, REPO = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(REPO, "kaggle"))
import e11_scenes as es  # noqa: E402

DEADLINE, RESERVE, CUTOFF = 11 * 3600.0, 1800.0, 9.5 * 3600


def utc(ts):
    return calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%S"))


def spans(m, t0):
    """(setup, [process spans], tail) of a job from its own records: setup = start to its first C3DGS step; a process =
    its C3DGS step to the next one (the last: to the job's last step's end); tail = 0 (the last span holds it)."""
    st = [s for s in m["steps"] if s.get("timestamp") and utc(s["timestamp"]) >= t0 - 1]
    ends = [utc(s["timestamp"]) + float(s.get("time_s") or 0) for s in st]
    c3 = [s for s in st if s["name"].startswith("c3dgs_")]
    sp = []
    for i, c in enumerate(c3):
        a = utc(c["timestamp"])
        b = utc(c3[i + 1]["timestamp"]) if i + 1 < len(c3) else max(ends)
        sp.append((c["name"][len("c3dgs_"):], b - a))
    return utc(c3[0]["timestamp"]) - t0, sp, max(ends)


tim = json.load(open(os.path.join(G, "timings_S1.json")))
mon0 = None
with open(os.path.join(G, "gn_e11_monitor_S1.csv"), newline="") as f:
    next(f)
    mon0 = utc(next(f).split(",")[0])
metas = {s: json.load(open(p)) for s in es.SCENES for p in [os.path.join(G, f"gn5_meta_{s}.json")] if os.path.exists(p)}
T0 = metas["bonsai"]["deadline"] - DEADLINE
pre_lanes = mon0 - T0
ratios, setups, lags, gaps, measured = [], {}, [], [], {}
prev_end = None
for s in sorted(metas, key=lambda s: utc(metas[s]["sessions"][0]["started"])):
    t0 = utc(metas[s]["sessions"][0]["started"])
    setup, sp, end = spans(metas[s], t0)
    setups[s] = setup
    basis = es.E6_BLOCK_S[s] + es.G_ROW_S[s]
    for name, d in sp:
        ratios.append((d / basis, s, name))
    measured[s] = sp
    if prev_end is not None:
        gaps.append(t0 - prev_end)
    prev_end = end
print(f"S1: the notebook's time before its lanes {pre_lanes:.0f} s; jobs' gap (previous job's last step end to the next "
      f"job's recorded start) {min(gaps):.1f} to {max(gaps):.1f} s")
for s, sp in measured.items():
    print(f"S1 {s}: setup {setups[s]:.0f} s; processes " + ", ".join(f"{n} {d:.0f} s" for n, d in sp)
          + f"; basis {es.E6_BLOCK_S[s] + es.G_ROW_S[s]} s; high {es.HIGH_S[s]:.1f} s")
rmin, rmax = min(ratios), max(ratios)
print(f"S1's ratio, measured process / 23 f's basis: {rmin[0]:.4f} ({rmin[1]} {rmin[2]}) to {rmax[0]:.4f} ({rmax[1]} "
      f"{rmax[2]}), over {len(ratios)} processes")


def rec_setup(scene):
    """The largest setup (job start to its first C3DGS step) in the E7 and E10 records of ``scene``, per session."""
    out = []
    for pat in (f"kaggle/gn_e7/S*/gn7/gn5_meta_{scene}.json", f"kaggle/gn_e10/S*/gn10/gn5_meta_{scene}.json"):
        paths = sorted(glob.glob(os.path.join(REPO, pat)), key=lambda p: int(re.search(r"[/\\]S(\d+)[/\\]", p).group(1)))
        if not paths:
            continue
        m = json.load(open(paths[-1]))
        for x in m["sessions"]:
            t0 = utc(x["started"])
            c3 = [s for s in m["steps"] if s["name"].startswith("c3dgs_") and s.get("timestamp") and utc(s["timestamp"]) >= t0]
            if c3:
                out.append((utc(c3[0]["timestamp"]) - t0, pat.split("/")[1], x["session"]))
    return out


lag = 3.0  # launch to recorded start (S1: 2.0-2.8 s)
gap = max(gaps)  # previous job's last step end to the next job's start, the largest in S1 (it includes the lag)
case_rows = {}
for case in ("low", "high_ratio", "high_estimate"):
    t = pre_lanes
    rows = []
    for scene, n_proc in (("kitchen", 2), ("room", 3), ("drjohnson", 3)):
        if scene == "kitchen":
            setup = setups["kitchen"]
            per = measured["kitchen"][0][1] if case != "high_estimate" else es.HIGH_S["kitchen"]
        else:
            rs = rec_setup(scene)
            setup = max(x[0] for x in rs)
            basis = es.E6_BLOCK_S[scene] + es.G_ROW_S[scene]
            per = {"low": rmin[0] * basis, "high_ratio": rmax[0] * basis, "high_estimate": es.HIGH_S[scene]}[case]
        start = t + (lag if not rows else gap)
        procs = []
        p0 = start + setup
        for i in range(n_proc):
            procs.append((p0 + i * per, p0 + (i + 1) * per))
        end = procs[-1][1]
        rows.append({"scene": scene, "start": start, "setup": setup, "per": per, "procs": procs, "end": end})
        t = end
    case_rows[case] = rows
    print(f"\ncase {case}:")
    for r in rows:
        print(f"  {r['scene']}: job start {r['start'] / 3600:.3f} h (cutoff 9.5 h: {'ok' if r['start'] <= CUTOFF else 'LATE'});"
              f" setup {r['setup']:.0f} s; process {r['per']:.0f} s x {len(r['procs'])}; C3DGS starts "
              + ", ".join(f"{a / 3600:.3f} h" for a, _ in r["procs"]) + f"; job end {r['end'] / 3600:.3f} h")
    last = rows[-1]
    a, b = last["procs"][-1]
    left = DEADLINE - RESERVE - a
    print(f"  drjohnson's last process: starts {a / 3600:.3f} h, ends {b / 3600:.3f} h; at its start {left:,.0f} s left "
          f"before 10.5 h against its high estimate {es.HIGH_S['drjohnson']:,.0f} s: guard "
          f"{'passes' if es.HIGH_S['drjohnson'] <= left else 'DEFERS'}; 10.5 h {'ok' if a <= DEADLINE - RESERVE else 'LATE'};"
          f" 11 h {'ok' if b <= DEADLINE else 'OVER'}")
    print(f"  with a wheel build (+4,035 s, E7 S11's): drjohnson's last process starts {(a + 4035) / 3600:.3f} h, left "
          f"{left - 4035:,.0f} s against {es.HIGH_S['drjohnson']:,.0f} s; ends {(b + 4035) / 3600:.3f} h")
print("\nroom's and drjohnson's setups in the records:", {s: rec_setup(s) for s in ("room", "drjohnson")})
