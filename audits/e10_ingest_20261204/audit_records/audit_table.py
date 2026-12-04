"""Write the audit table (Dace's step 2a), merging the static rows with the hooks' state-B record.

    python -I audit_table.py <static.tsv> <hook_sites_B.json> <out.md>
"""
import json, re, sys
from collections import Counter

static, hooks, out = sys.argv[1], sys.argv[2], sys.argv[3]
H = json.load(open(hooks, encoding="utf-8"))
rows = [l.rstrip("\n").split("\t") for l in open(static, encoding="utf-8")][1:]


def reason(site, kind, cls, stmt):
    f = site.split(":")[0]
    if f == "bench/gn/check_s30.py":
        return "no (fixed)", "frozen tuple E0_E4Q_DIRS (this fix); the glob it replaces, kaggle/gn_e[0-4]*, matched gn_e10"
    if site.startswith("bench/gn/test_gn.py") and "gn_e[0-4]" in stmt:
        return "fixture only", "the regression test shows the OLD glob reaching dummy gn_e10/gn_e11 on tmp_path"
    if cls == "N":
        return "no", "a name filter applied to names from a listing in this table; no listing reaches kaggle/gn_e10"
    if cls == "F":
        return "no", "one fixed experiment folder named literally"
    if cls == "K":
        return "no", "Kaggle runtime path, a job's work/output dir, or a tmp/test root"
    if f.startswith("bench/gn/dryrun/"):
        return "no", "dry-run stand-in roots (tmp folders built by the dry run)"
    if re.match(r"kaggle/build_|kaggle/drafts/build_", f):
        return "no", "notebook code run on Kaggle (/kaggle/input, the session's work and output folders)"
    if re.match(r"kaggle/(gn_e\d+[a-z]*_scene|tilequant_|e4p_ogc|e5_scenes|e6_scenes)", f):
        return "no", "Kaggle job: its own work, output, data or package folders"
    if f == "kaggle/gated_commit.py":
        return "no", "the gate's scratch root (F:/pytest_tmp)"
    if f == "bench/check_e7_ingest.py":
        return "no", "an unzipped bundle given on the command line, and kaggle/gn_e7's S#/gn7 folders"
    if re.match(r"bench/gn/check_s(11|12|15|23|26)\.py", f):
        return "no", "a fixed experiment folder (gn_e2b, gn_e2c, gn_e3r, gn_e6/S4-S5, gn_e7) held in a constant"
    if re.match(r"bench/gn/(e5_verdict|e6|e7)\.py", f):
        return "no", "root = the command-line folder (kaggle/gn_e5, gn_e6, gn_e7), children holding gn5/gn6/gn7"
    if f == "paper/figs/appendix_tables.py":
        return "no", "EXPERIMENTS' fixed gn_e5/gn_e6/gn_e7 S# folders, paper/tex, bench/gn/check_s*.py"
    if f in ("paper/tex/check_tex.py",) or f == "paper/make_arxiv.py":
        return "no", "paper/tex, or make_arxiv's own output folders (it exports git objects of paper/ only)"
    if f.startswith("tests/"):
        return "no", "gsplat's own tests: tmp, reference and package folders"
    if f == "bench/gn/test_gn.py":
        return "no", "tmp fixtures, paper/tex, bench/gn/check_s*.py, or kaggle/gn_e5|6|7 S# folders from app_sessions rows"
    return "CHECK", "unclassified"


lines = ["# E10 ingest audit: data-discovery patterns (Dace's step 2a), 2026-12-04", "",
         "Static rows: every discovery call (glob/iglob/rglob/os.walk/listdir/scandir/fnmatch/Path.glob/iterdir), and every "
         "regex/startswith/endswith line touching gn_e, gn5_, gn_ or kaggle, in tracked .py files under bench/, kaggle/, "
         "paper/, tests/ (the working copy with check_s30's fix). Columns 'B calls' / 'B gn_e10 hits': the hooks' record "
         "of that site in the audit run with E10's bundles staged (blank: not executed by any checker or generator).", "",
         "| site | kind | can it match kaggle/gn_e10/**? | why | B calls | B gn_e10 hits | statement |",
         "|---|---|---|---|---|---|---|"]
tally = Counter()
for site, kind, cls, stmt in rows:
    v, why = reason(site, kind, cls, stmt)
    tally[v] += 1
    h = H.get(site, {})
    st = stmt.replace("|", "\\|")[:160]
    lines.append(f"| {site} | {kind} | {v} | {why} | {h.get('calls', '')} | {h.get('hits', '') if h else ''} | `{st}` |")
lines += ["", f"Totals: {dict(tally)} over {len(rows)} rows.", "",
          "Hook sites in state B that are not discovery statements of the repo (the first repo frame of a call made inside a "
          "library):"]
static_sites = {r[0] for r in rows}
for k, v in sorted(H.items()):
    if k not in static_sites:
        lines.append(f"- {k}: kinds {v['kinds']}, {v['calls']} calls, {v['hits']} kaggle/gn_e10 paths"
                     + (" (import torch -> torch/utils/_pytree.py:182 importlib.metadata.version('optree') lists every "
                        "sys.path folder, kaggle/ included, for *.dist-info; the name gn_e10 is listed, never opened)"
                        if v["hits"] else ""))
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print(dict(tally), len(rows))
