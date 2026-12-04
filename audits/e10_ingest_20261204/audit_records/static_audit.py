"""Static audit of data-discovery patterns (Dace's step 2a), over tracked .py files in bench/, kaggle/, paper/, tests/.

    python -I static_audit.py <repo> <out.tsv>

Rows: every discovery call (glob/iglob/rglob/os.walk/listdir/scandir/fnmatch/Path.glob/iterdir) and every
regex / startswith / endswith call whose line mentions gn_e, gn5_, gn_ or kaggle. For each: file:line, kind, the
statement (continuation lines joined), and a first classification by rule (refined by hand afterwards):
  K  argument rooted at a Kaggle runtime path (/kaggle/working, /kaggle/input, a job's WORK/OUT) or a temp root
  F  argument names one fixed folder other than kaggle/gn_e10 (a literal path component), or a fixed file list
  W  a wildcard at the kaggle/ level (kaggle/*, kaggle/gn_*, kaggle/gn_e*, kaggle/**): CAN match kaggle/gn_e10
  N  a name filter (regex/startswith/endswith) applied to names from a call listed elsewhere
  ?  variable root: read by hand
"""
import re, subprocess, sys

repo, out = sys.argv[1], sys.argv[2]
files = [f for f in subprocess.run(["git", "-C", repo, "ls-files", "*.py"], capture_output=True, text=True,
                                    check=True).stdout.split("\n")
         if re.match(r"(bench|kaggle|paper|tests)/", f)]
DISC = re.compile(r"\b(glob\.glob|glob\.iglob|iglob|\.rglob|\.glob\(|os\.walk|listdir|scandir|fnmatch|\.iterdir)\b|"
                  r"\bglob\(")
NAMEF = re.compile(r"(re\.(search|match|fullmatch|findall|compile)|\.startswith|\.endswith)\(")
TOUCH = re.compile(r"gn_e|gn5_|gn_|kaggle")
rows = []
for f in files:
    L = open(f"{repo}/{f}", encoding="utf-8", errors="replace").read().split("\n")
    for i, line in enumerate(L):
        s = line.strip()
        if s.startswith("#"):
            continue
        disc = DISC.search(line) and not re.search(r"^\s*(import|from)\s", line)
        namef = NAMEF.search(line) and TOUCH.search(line)
        if not (disc or namef):
            continue
        stmt, j, depth = line.strip(), i, line.count("(") - line.count(")")
        while depth > 0 and j + 1 < len(L) and j - i < 6:
            j += 1
            stmt += " " + L[j].strip()
            depth += L[j].count("(") - L[j].count(")")
        if disc:
            kind = DISC.search(line).group(0)
            if re.search(r"/kaggle/(working|input)|\bWORK\b|\bOUT_DIR\b|tmp_path|tempfile|TemporaryDirectory|basetemp", stmt):
                c = "K"
            elif re.search(r"[\"']kaggle[\"']\s*,\s*[\"'](gn_\*|gn_e\*|\*|\*\*)[\"']|kaggle/(gn_\*|gn_e\*|\*\*|\*)|"
                           r"[\"']kaggle[\"']\s*\)\s*\)?\s*$|walk\(.*[\"']kaggle[\"']\)|gn_e\[", stmt):
                c = "W"
            elif re.search(r"[\"']gn_(e\d+[a-z_]*|r33|e\d+_[a-z_]+)[\"']|kaggle/gn_(e\d+[a-z0-9_]*|r33)/", stmt):
                c = "F"
            else:
                c = "?"
        else:
            kind, c = NAMEF.search(line).group(1), "N"
        rows.append((f"{f}:{i + 1}", kind, c, stmt[:300].replace("\t", " ")))
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("site\tkind\tclass\tstatement\n")
    for r in rows:
        fh.write("\t".join(r) + "\n")
from collections import Counter
print(len(rows), "rows;", dict(Counter(r[2] for r in rows)))
print("by top folder:", dict(Counter(r[0].split("/")[0] for r in rows)))
