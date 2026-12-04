"""Compare the A (HEAD, no gn_e10) and B (ingest staged) audit runs.

    python -I audit_compare.py <scratch out root> <worktree A> <worktree B> <report.txt>

1. Per run: exit codes equal; stdout and stderr byte-identical after replacing each worktree's root (and each state's
   --out folder) by a placeholder (the only expected difference between the two states' outputs).
2. The --out files: byte-identical.
3. The two worktrees after the runs: every file except .git, __pycache__ and kaggle/gn_e10/** byte-identical (the
   generators write into paper/figs/out).
4. The hooks: every recorded call site, and any whose returned paths included kaggle/gn_e10 (or a path under it).
"""
import hashlib, json, os, sys

root, A, B, rep = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
L = []


def norm(b: bytes, state: str, wt: str) -> bytes:
    for r in (wt, wt.replace("/", "\\"), wt.replace("/", "\\\\"), os.path.join(root, state, "out"),
              os.path.join(root, state, "out").replace("/", "\\"), os.path.join(root, state, "tmp"),
              os.path.join(root, state, "tmp").replace("/", "\\")):
        for v in {r, r.lower(), r.upper(), r[:1].lower() + r[1:], r[:1].upper() + r[1:]}:
            b = b.replace(v.encode(), b"<ROOT>")
    return b


sa = json.load(open(os.path.join(root, "A", "summary.json")))
sb = json.load(open(os.path.join(root, "B", "summary.json")))
assert [r["name"] for r in sa] == [r["name"] for r in sb]
diffs = []
for ra, rb in zip(sa, sb):
    n = ra["name"]
    row = [n, f"rc A {ra['rc']} B {rb['rc']}", f"{ra['seconds']}s/{rb['seconds']}s"]
    same = ra["rc"] == rb["rc"]
    for ext in ("stdout", "stderr"):
        a = norm(open(os.path.join(root, "A", f"{n}.{ext}"), "rb").read(), "A", A)
        b = norm(open(os.path.join(root, "B", f"{n}.{ext}"), "rb").read(), "B", B)
        eq = a == b
        same &= eq
        row.append(f"{ext} {'identical' if eq else 'DIFFERENT'} ({len(a)} B)")
        if not eq:
            diffs.append((n, ext))
    L.append(("OK   " if same else "DIFF ") + " | ".join(row))
L.append("")
oa, ob = os.path.join(root, "A", "out"), os.path.join(root, "B", "out")
for f in sorted(set(os.listdir(oa)) | set(os.listdir(ob))):
    pa, pb = os.path.join(oa, f), os.path.join(ob, f)
    if not (os.path.isfile(pa) and os.path.isfile(pb)):
        L.append(f"DIFF --out file {f}: present in {'A' if os.path.isfile(pa) else ''}{'B' if os.path.isfile(pb) else ''} only")
        diffs.append((f, "out"))
        continue
    a, b = norm(open(pa, "rb").read(), "A", A), norm(open(pb, "rb").read(), "B", B)
    L.append(f"{'OK  ' if a == b else 'DIFF'} --out file {f} ({len(a)} B)")
    if a != b:
        diffs.append((f, "out"))


def tree(wt):
    out = {}
    for d, dirs, files in os.walk(wt):
        dirs[:] = [x for x in dirs if x not in (".git", "__pycache__")]
        rel = os.path.relpath(d, wt).replace("\\", "/")
        if rel == "kaggle/gn_e10" or rel.startswith("kaggle/gn_e10/"):
            continue
        for f in files:
            if rel == "." and f == ".git":
                continue
            p = os.path.join(d, f)
            out[os.path.normpath(os.path.join(rel, f)).replace("\\", "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


ta, tb = tree(A), tree(B)
only = sorted(set(ta) ^ set(tb))
changed = sorted(k for k in set(ta) & set(tb) if ta[k] != tb[k])
L.append("")
L.append(f"worktrees after the runs (excluding .git, __pycache__, kaggle/gn_e10/**): {len(ta)} files in A, {len(tb)} in B; "
         f"only in one: {only}; different: {changed}")
if only or changed:
    diffs.append(("worktree", f"{only} {changed}"))

L.append("")
hits_total = 0
for state in ("A", "B"):
    sites = {}
    hd = os.path.join(root, state, "hooks")
    for run in sorted(os.listdir(hd)):
        for f in os.listdir(os.path.join(hd, run)):
            for line in open(os.path.join(hd, run, f), encoding="utf-8"):
                r = json.loads(line)
                s = sites.setdefault(r["site"], {"calls": 0, "hits": 0, "runs": set(), "examples": [], "kinds": set()})
                s["calls"] += r["calls"]
                s["hits"] += r["gn_e10_hits"]
                s["runs"].add(run)
                s["kinds"].update(r.get("kinds") or [r["kind"]])
                s["examples"] += r["examples"][:2]
    hit = {k: v for k, v in sites.items() if v["hits"]}
    hits_total += sum(v["hits"] for v in hit.values()) if state == "B" else 0
    L.append(f"hooks, state {state}: {len(sites)} discovery call sites executed; sites that returned a kaggle/gn_e10 path: {len(hit)}")
    for k, v in sorted(hit.items()):
        L.append(f"   {k} ({', '.join(sorted(v['kinds']))}) in {sorted(v['runs'])}: {v['hits']} paths, e.g. {v['examples'][:2]}")
    if state == "B":
        json.dump({k: {**v, "runs": sorted(v["runs"]), "kinds": sorted(v["kinds"])} for k, v in sites.items()},
                  open(os.path.join(root, "hook_sites_B.json"), "w"), indent=1)
L.append("")
L.append(f"RESULT: {len(diffs)} differences; {hits_total} kaggle/gn_e10 paths returned to any call site in state B")
for d in diffs:
    L.append(f"   {d}")
open(rep, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
