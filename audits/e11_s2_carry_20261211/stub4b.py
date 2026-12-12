"""Finding 4b, at the pin: S2's notebook as committed in 9de115cd (PIN 498c2fe2), its own restore cell (step 2) and the
carry-over part of its lanes cell (step 5, up to the RAM line), run on a stub S1 output: bonsai, counter, truck and
playroom settled; kitchen with j0_p0_o0 settled, j0_p0_o1 deferred by the guard and j0_p0_o2 deferred behind it; room
and drjohnson never started (no file at all, as the 9.5 h start cutoff leaves them). The job modules are the pin's,
extracted with git archive. Prints what S2 would restore and carry.

    python stub4b.py <repo> <scratch dir>
"""
import csv
import json
import os
import subprocess
import sys

REPO, OUT = sys.argv[1], sys.argv[2]
PIN, NB_COMMIT = "498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8", "9de115cd"
pin_dir = os.path.join(OUT, "pin498")
files = subprocess.run(["git", "-C", REPO, "ls-tree", "-r", "--name-only", PIN, "--", "kaggle", "bench/gn"],
                       capture_output=True, text=True, check=True).stdout.split()
files = [f for f in files if (f.startswith("kaggle/") and f.count("/") == 1 and f.endswith((".py", ".json")))
         or (f.startswith("bench/gn/") and f.count("/") == 2 and f.endswith(".py"))]
os.makedirs(pin_dir, exist_ok=True)
tar = os.path.join(OUT, "pin498.tar")
subprocess.run(["git", "-C", REPO, "archive", "-o", tar, PIN, "--"] + files, check=True)
import tarfile  # noqa: E402  (Python's, not Git Bash's tar, which read "C:" as a remote host)

with tarfile.open(tar) as tf:
    tf.extractall(pin_dir, filter="data")
print(f"the pin's files: {len(files)} extracted from {PIN[:8]} (kaggle/*.py, kaggle/*.json, bench/gn/*.py)")
nb = json.loads(subprocess.run(["git", "-C", REPO, "show", f"{NB_COMMIT}:kaggle/gn_e11_bench_S2.ipynb"],
                               capture_output=True, check=True).stdout)
code = [c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in nb["cells"]
        if c["cell_type"] == "code"]
restore = next(c for c in code if c.startswith("# Step 2: restore"))
lanes = next(c for c in code if c.startswith("# Step 5: the lanes"))
assert 'PIN = "498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8"' in code[0] and 'SESSION = "S2"' in code[0]
carry_part = lanes[:lanes.index("\ndef e5_job(")]

# the stub S1 output, as the dataset "E11 S1 bundle" mounts it: <input>/<dataset>/gn11/
inp = os.path.join(OUT, "stub4b", "input", "e11-s1-bundle")
g1 = os.path.join(inp, "gn11")
os.makedirs(g1, exist_ok=True)
json.dump({"e11": True, "session": "S1", "attempt": 1, "amendment": "PREREG_GN.md Amendment 23"},
          open(os.path.join(g1, "gn5_attempt.json"), "w"))
keys = ["j0_p0_o0", "j0_p0_o1", "j0_p0_o2"]
for scene in ("bonsai", "counter", "truck", "playroom", "kitchen"):
    procs = {}
    for v, k in enumerate(keys):
        if scene == "kitchen" and v == 1:
            procs[k] = {"attempts": [], "settled": False, "deferred": {"reason": "deadline guard (Note 4 a): stub",
                                                                       "session": "S1", "high_s": 4908.0}}
        elif scene == "kitchen" and v == 2:
            procs[k] = {"attempts": [], "settled": False, "deferred": {"reason": "an earlier process of the scene "
                                                                       "(j0_p0_o1) is deferred", "session": "S1"}}
        else:
            procs[k] = {"attempts": [{"attempt": 0, "session": "S1"}], "settled": True, "outcome": "done",
                        "final_attempt": 0}
            json.dump({"ogc_seed": v, "calls": [{"seed": v}]},
                      open(os.path.join(g1, f"gn_e11_{scene}_{k}_a0_ogc_seed.json"), "w"))
    json.dump({"scene": scene, "processes": procs}, open(os.path.join(g1, f"gn5_meta_{scene}.json"), "w"))
    with open(os.path.join(g1, f"gn5_results_{scene}.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["scene", "config", "status"])

work = os.path.join(OUT, "stub4b", "working")
ns = {"__name__": "stub4b"}
exec("import glob, hashlib, json, os, re, shutil, subprocess, sys, time", ns)
ns.update(SESSION="S2", ATTEMPT=1, INPUT_ROOT=os.path.dirname(inp), GN5_OUT=os.path.join(work, "gn11"),
          INRIA_DIR=os.path.join(work, "e11_inria"), WHEEL_ROOT=os.path.join(work, "wheels"),
          SRC_DIR=pin_dir.replace(os.sep, "/"), record_timing=lambda *a: None)
ns["ATTEMPT_FILE"] = os.path.join(ns["GN5_OUT"], "gn5_attempt.json")
import re  # noqa: E402

(ram,) = re.findall(r"^NOTE1_SESSION_RAM = ([0-9_]+)", code[0], re.M)
ns["NOTE1_SESSION_RAM"] = int(ram.replace("_", ""))  # cell 1's constant (the lanes cell prints the RAM line with it)
import time as _time  # noqa: E402

ns.update(NOTEBOOK_T0=_time.time(), DEADLINE_S=11.0 * 3600)  # cell 1's (the lanes cell's first line reads them)
ns["ASSIGNMENT"] = f"{ns['SRC_DIR']}/kaggle/e11_sessions.json"
for d in (ns["GN5_OUT"], ns["INRIA_DIR"]):
    os.makedirs(d, exist_ok=True)
exec(restore, ns)
print("FOUND outputs:", [(os.path.basename(o["dir"]), o["session"]) for o in ns["FOUND"]["outputs"]])
print("RESTORED:", ns["RESTORED"])
print("metas in S2's gn11/:", sorted(n for n in os.listdir(ns["GN5_OUT"]) if n.startswith("gn5_meta_")))
exec(carry_part, ns)
import e11_scenes  # noqa: E402  (the module the cell imported)
print("e11_scenes from:", e11_scenes.__file__)
print("plan S1 lanes:", [[e["scene"] for e in ln] for ln in json.load(open(ns["ASSIGNMENT"]))["sessions"]["S1"]["lanes"]])
print("CARRIED:", ns["CARRIED"])
print("LANES:", ns["LANES"])
never = [s for s in ("room", "drjohnson") if {"scene": s, "half": 0} not in ns["CARRIED"]]
print("never-started scenes not carried:", never)
print("4b", "CONFIRMED" if never == ["room", "drjohnson"] and ns["CARRIED"] == [{"scene": "kitchen", "half": 0}]
      else "REFUTED")
