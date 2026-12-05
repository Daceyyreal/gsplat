"""Report-only audit (2026-12-05, Dace's step 3): for every number in every CLAIMS row (groups A-H), the FINDINGS
sections where it occurs (as test_claims_group_h_restates_section_26 matches: the token, or the token without its sign,
as a substring), against the sections the row cites (s## tokens anywhere in the row). Verdicts:
- "cited": it occurs in a section the row cites;
- "ACCIDENTAL": it occurs only in sections the row does not cite;
- "ABSENT": it occurs nowhere in FINDINGS;
- "no citation": the row cites no section (matches listed).
No file in the repository is written."""
import re
import sys

sys.path.insert(0, "F:/gsplat/bench/gn")
import check_s21 as c21  # noqa: E402

NUM = c21.NUM
claims = open("F:/gsplat/paper/CLAIMS.md", encoding="utf-8").read().replace("\r\n", "\n")
findings = open("F:/gsplat/kaggle/FINDINGS.md", encoding="utf-8").read().replace("\r\n", "\n")

heads = [(m.start(), m.group(1)) for m in re.finditer(r"^## (\d+)\. ", findings, re.M)]
secs = {}
for i, (a, n) in enumerate(heads):
    b = heads[i + 1][0] if i + 1 < len(heads) else len(findings)
    secs[n] = findings[a:b]
front = findings[:heads[0][0]]  # the summary and process notes before section 1
secs["front"] = front

group = None
rows = []
for line in claims.split("\n"):
    g = re.match(r"^## \(([A-H])\)", line)
    if g:
        group = g.group(1)
        continue
    if line.startswith("## "):
        group = None
    m = re.match(r"^\| ([A-H]\d+) \|(.*)$", line)
    if m and group:
        rows.append((group, m.group(1), m.group(2)))

out = ["| Group | Row | Number | Cited sections | Matching sections | Verdict |", "|---|---|---|---|---|---|"]
counts = {}
flag = []
for g, rid, body in rows:
    cited = sorted(set(re.findall(r"\bs(\d+)\b", body)), key=int)
    for tok in dict.fromkeys(NUM.findall(body)):
        bare = tok.lstrip("+-")
        match = [n for n, t in secs.items() if tok in t or bare in t]
        if not match:
            v = "ABSENT"
        elif not cited:
            v = "no citation"
        elif any(n in cited for n in match):
            v = "cited"
        else:
            v = "ACCIDENTAL"
        counts[v] = counts.get(v, 0) + 1
        ms = ", ".join(match[:12]) + (f", ... ({len(match)} sections)" if len(match) > 12 else "")
        line = f"| {g} | {rid} | {tok} | {', '.join(cited) or '-'} | {ms or '-'} | {v} |"
        out.append(line)
        if v in ("ACCIDENTAL", "ABSENT"):
            flag.append(line)
open("F:/s35_followup/claims_audit_full.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
open("F:/s35_followup/claims_audit_flagged.md", "w", encoding="utf-8").write("\n".join(out[:2] + flag) + "\n")
print(len(rows), "rows;", counts)
