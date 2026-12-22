"""FINDINGS section 36: E11's write-up (Amendment 23 e, f; post hoc, sensitivity only). Reads the section's text and
checks it against the two committed outputs, ``kaggle/e11_analysis/e11_analysis.json`` (``911980a6``) and
``e11_posthoc.json`` (``591950ab``), and the committed records it cites. Every failure starts with its item's letter:

- **(a) the numbers.** Every number of the write-up (the section above its dated notes) is declared here with its
  path, ``DECLARED`` for the prose and ``tables()`` for the tables, and is that path's value at the printed precision.
  The signs are CLAIMS's (``check_claims_numbers.matches``, imported unchanged): a number written with ``-`` matches
  only a negative value, one written with ``+`` or unsigned only a non-negative one. A number that is not declared
  fails, and so does a declared one that is missing. ``LABELS`` are the phrases whose numbers are no values (an item, a
  section, a level), each written out with its digits. ``--print`` lists every number with its path.
- **(b) containment.** A number whose source is ``e11_posthoc.json`` sits under the heading ``POST`` or in a sentence
  that says "post hoc"; so does any undeclared number printed like one of them and like no registered one.
- **(c) the counts,** recomputed from the estimates, bounds and break-evens, not from the stored marks: the registered
  readings below at the estimate and at the upper bound, the post hoc ones, the readings not below at the upper bound
  only, the leave-one-out cases under both forms (registered and six-scene), the secondary's, and the session check's;
  the marks in the tables and in the outputs; and the facts the bullets state in words.
- **(d) the outputs' sha256,** on disk and as committed.
- **(e) the commits:** every hash the write-up cites is a commit here, ``ANCESTORS`` hold, and the lines it cites by
  number hold the words it cites them for, at ``b70c94d8``.
- **(f) the disclosure** 23 e 5 asks for: the readings it names are the ones at or above their break-even, and it says
  "not a changed outcome".
- **(g) the dated notes** below the write-up are byte for byte those of ``b70c94d8`` (a checkout's CRLF aside); only a
  new heading may follow them.

    .venv/Scripts/python.exe bench/gn/check_s36.py [--print]
"""
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
from decimal import Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import check_claims_numbers as cn  # noqa: E402 (CLAIMS's tokens and sign rules, unchanged)

FINDINGS = os.path.join(REPO, "kaggle", "FINDINGS.md")
OUTPUTS = {  # source: (path, the commit that added it, sha256)
    "A": ("kaggle/e11_analysis/e11_analysis.json", "911980a6",
          "6a16b89fcf35d8c6e3ed1df06cece3475eef73d40fb85bbb88fee954cfa2a1fa"),
    "P": ("kaggle/e11_analysis/e11_posthoc.json", "591950ab",
          "83de6e609b269ee2563c7526038e3cfc4e7dabb90c5b0d1efdb06d0b07e19f2c"),
}
HEAD = "## 36. E11:"
POST = "### Post hoc, computed before declaration"
NOTES = "### Dated note (2026-12-11): E11 S1's mechanics; no analysis value\n"
SOURCE = {"A": "e11_analysis.json", "P": "e11_posthoc.json", "C": "count", "PC": "post hoc count", "R": "record"}
NOTES_AT = "b70c94d8"  # the last commit before the write-up
ANCESTORS = (("58396544", "80a45eb4"), ("fd581bdc", "802a8a68"), ("4965085d", "802a8a68"))
LINES = (  # (file, first line, last line, words those lines hold), at NOTES_AT
    ("kaggle/HANDOFF.md", 8010, 8011, "It was committed before any E11 bundle reached this machine and is **frozen**"),
    ("kaggle/PREREG_GN.md", 5172, 5175, "as that decision's noise being underestimated by the registered standard "
                                        "error, **not as a changed outcome**"),
    ("kaggle/PREREG_GN.md", 5306, 5307, "so arm R's C3DGS row stands for both fine-tuned arms"),
    ("kaggle/PREREG_GN.md", 5108, 5109, "C3DGS's arm G row is not run"),
)
SCENES = ("bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom")
ROWS = ("c3dgs", "ogc_gram", "c3dgs_ft", "ogc_gram_ft", "ogc_gram_ft_g")
BELOW, NOT_BELOW = "below sigma_O*", "not below"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")

# phrases whose numbers are no values: removed before a prose unit's numbers are read, each with its digits written out
LABELS = [re.compile(x, re.M) for x in (
    r"^## 36\.", r"\bAmendment 23\b", r"\b23 [abf]\b", r"\b23 e(?: (?:[34567]|1-5)\b|(?=,))",  # E11's registration
    r"\bnote(?: 1 f| 4's)\b", r"\bnotes 1-(?:3|6)\b", r"\b[1-6] \(`[0-9a-f]{8}`:",  # its notes, and the list of them
    r"\b[Ss]ection (?:35|22 a)\b", r"\bcriterion 3\b", r"\bk = 2\b",  # section 35's terms
    r"\bj = 0, process seed 0\b", r"\bseed 0, 1 and 2\b", r"\bseed other than 0\b", r"\bseed-0\b",  # 23 b's design
    r"(?<![\w.])90%", r"\bat 5%", r"\bat 1%", r"\bthe 1% critical\b", r"\bthe 5% one\b",  # levels
    r"\bsqrt\(sigma_D\^2 / 2\)", r"\bsqrt\(max\(0, sigma_r\^2 - sigma_c\^2\)\)", r"\bsigma_G\^2", r"\bdB\^2",
    r"\b2 df each\b", r"\bdf 12\b",  # 23 e 1's df per scene; two per scene over six scenes
    r"\bThe interval holds 0\.",  # checked in facts()
)]


# ------------------------------------------------------------------------------------------------- the declared numbers
def A(path, fmt=".6f"):
    return ("A", path, fmt)


def P(path, fmt=".6f"):
    return ("P", path, fmt)


def C(name):  # a count of counts(); "ph_": from e11_posthoc.json
    return ("PC" if name.startswith("ph_") else "C", name, "d")


def R(name, fmt="d"):  # a value of records()
    return ("R", name, fmt)


S, L6 = "sigma/{}/pooled/sigma", "leave_one_out_six_scene/{}/"
DECLARED = {  # the start of a prose unit: its numbers in order (tables: tables())
    HEAD: [A(S.format(r), ".4f") for r in ("ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g")]
    + [C("up"), C("n"), C("est"), C("ph_eff")],
    "**Data.**": [A("sigma/ogc_gram/n_s", "d"), R("processes")],
    "**Mechanics**": [R("S1 checks"), R("S2 checks"), R("processes"), A("sigma/ogc_gram/n_s", "d"), R("n_s needed")],
    "**sigma_O per OGC row**": [A("sigma/ogc_gram/df", "d")],
    "- **The arms' correlation**": [A("correlation_RG/rho", "+.4f"), A("correlation_RG/rho_ci90/0", "+.4f"),
                                    A("correlation_RG/rho_ci90/1", "+.4f"), A("correlation_RG/df", "d")],
    "- **Δ_refit's OGC term**": [A("refit_term/pooled/sigma"), A("refit_term/pooled/sigma_ci90/0"),
                                 A("refit_term/pooled/sigma_ci90/1"), A("refit_term/sigma_eq"),
                                 A("refit_term/sigma_eq_ci90/0"), A("refit_term/sigma_eq_ci90/1")],
    "**The 24 readings**": [C("n")],
    "- **Readings 7, 9 and 19": [C("disclosed/0"), C("disclosed/1"), C("disclosed/2"), C("disclosed_registered/0"),
                                 C("disclosed_registered/1"), C("disclosed_registered/2")],
    "- **Not below at the upper bound only**": [C(f"up_only/{i}") for i in range(6)],
    "The largest absolute difference": [C("largest/unfine-tuned"), C("largest/fine-tuned")],
    "**f.1's premise does not hold for kitchen.**": [R("S1 RAM", ",d"), R("S2 RAM", ",d")],
    "Arm G's sigma' is 0": [A("secondary_sigma_O/ogc_gram_ft_g/sigma_prime", ".0f"),
                            A("secondary_sigma_O/ogc_gram_ft_g/sigma2_r", ".3e"),
                            A("secondary_sigma_O/ogc_gram_ft_g/sigma2_c", ".3e")],
    "**Do the scenes share one variance?**": [A("sigma/ogc_gram/df", "d"), P("cochran_critical/0.05", ".4f"),
                                              P("cochran_critical/0.01", ".4f")],
    "- **Unequal variances:**": [P("per_row/ogc_gram/shares/kitchen", "%.2f"),
                                 P("per_row/ogc_gram_ft/shares/kitchen", "%.2f")],
    "- **The readings at the df_eff bound.**": [
        P("per_row/ogc_gram/upper90_df_eff"), P("remarked/3/sigma_star"), C("n_E6"),
        P("per_row/ogc_gram_ft/upper90_df_eff"), P("remarked/16/sigma_star"), P("sigma_eq/upper90_df_eff"),
        P("remarked/20/sigma_star"), C("ph_eff"), C("n"), C("up")],
    "Under `SD_pool` / sqrt(2n)": [
        C("ph_loo_2n_est"), C("n_loo"), C("ph_loo_2n_up"), C("n_loo"), C("ph_loo_n_est"), C("n_loo"), C("loo_n_est"),
        C("ph_loo_n_est_lost"), C("ph_loo_n_up"), C("n_loo"), C("loo_n_up"), C("ph_loo_n_up_won")],
    "`o0` is the farthest process": [C("ph_far_kitchen"), C("ph_n_rows"), C("ph_far_bonsai"), C("ph_n_rows")],
    "- **E6's leave-one-out cases:**": [C("loo_2n_est"), C("n_loo"), C("loo_2n_up"), C("n_loo"), C("loo_n_est"),
                                        C("n_loo"), C("ph_loo_n_est"), C("n_loo")],
    "- **Secondary (note 1 f; decides nothing):**": [A("c3dgs_spread/c3dgs_ft/pooled/sigma"),
                                                     A(S.format("ogc_gram_ft")), A(S.format("ogc_gram_ft_g"))],
}


def short(value, star):
    return "below" if value < star else "not below"


def tables(D):
    """Per table, by its header: the expected rows, a row's cells being (text with {} for a number, its numbers)."""
    J, H = D["A"], D["P"]
    ci = "[{}, {}]"
    t = {}
    t["| Row | sigma_O | 90% interval |"] = [
        [(lab, []), ("{}", [A(f"sigma/{r}/pooled/sigma")]),
         (ci, [A(f"sigma/{r}/pooled/sigma_ci90/{i}") for i in (0, 1)])]
        for r, lab in (("ogc_gram", "`ogc_gram` (U, unfine-tuned)"), ("ogc_gram_ft", "`ogc_gram_ft` (R, arm R)"),
                       ("ogc_gram_ft_g", "`ogc_gram_ft_g` (G, arm G)"))]
    t["| Scene | U | R | G | D (23 e 4: `D_{s,v} = x_{s,G,v} - x_{s,R,v}`) |"] = [
        [(s, [])] + [("{}", [A(f"{q}/per_scene/{s}", ".3e")]) for q in
                     ("sigma/ogc_gram", "sigma/ogc_gram_ft", "sigma/ogc_gram_ft_g", "refit_term")] for s in SCENES]
    rows = []
    for i, r in enumerate(J["readings"]["registered"]):
        q, tag = f"readings/registered/{i}/", {"": "", "p": " (partly)", "D": " (Δ_refit only)"}[r["mark"][:1]]
        rows.append([(str(i), []), (r["decision"], []), (r["se_form"], []), (r["measured"] + tag, []),
                     ("{}", [A(q + "estimate")]), ("{}", [A(q + "upper90")]), ("{}", [A(q + "sigma_star")]),
                     (short(r["estimate"], r["sigma_star"]), []), (short(r["upper90"], r["sigma_star"]), [])])
    t["| # | Decision | Standard error | Measured | Estimate | 90% upper | sigma_O* | At the estimate | "
      "At the upper bound |"] = rows
    rows = []
    for s in SCENES:
        row = [(s, [])]
        for r in ROWS:
            q = f"descriptive_vs_e6_e7/{s}/{r}/"
            none = get(J, q + "minus_e6") is None  # E6 has no arm G row
            row.append(("- / {}" if none else "{} / {}",
                        ([] if none else [A(q + "minus_e6", "+.4f")]) + [A(q + "minus_e7", "+.4f")]))
        rows.append(row)
    t["| Scene | " + " | ".join(f"`{r}`" for r in ROWS) + " |"] = rows
    t["| Row | sigma_c | 90% interval |"] = [
        [(lab, []), ("{}", [A(f"c3dgs_spread/{r}/pooled/sigma")]),
         (ci, [A(f"c3dgs_spread/{r}/pooled/sigma_ci90/{i}") for i in (0, 1)])]
        for r, lab in (("c3dgs", "`c3dgs` (C)"), ("c3dgs_ft", "`c3dgs_ft` (C_R)"))]
    sp = "secondary_sigma_O/{}/sigma_prime"
    t["| OGC row | C3DGS row | sigma' | Readings |"] = [
        [("`ogc_gram` (U)", []), ("`c3dgs`", []), ("{}", [A(sp.format("ogc_gram"))]),
         ("below on E5's {} of {}", [C("sec_E5"), C("n_E5")])],
        [("`ogc_gram_ft` (R)", []), ("`c3dgs_ft`", []), ("{}", [A(sp.format("ogc_gram_ft"))]),
         ("below on E6's {} of {}; not below on reading {} ({})",
          [C("sec_E6"), C("n_E6"), C("sec_not"), A("readings/secondary/9/sigma_star")])],
        [("`ogc_gram_ft_g` (G)", []), ("`c3dgs_ft`", []), ("{} (floored)", [A(sp.format("ogc_gram_ft_g"))]),
         ("reported only", [])]]
    t["| Row | Bartlett p | Cochran's C (scene) | df_eff | Upper, registered (df 14) | Upper at df_eff | "
      "Upper at df_eff, no kitchen |"] = [
        [(lab, []), ("{}", [P(f"per_row/{r}/bartlett/p", "p")]),
         ("{} (" + H["per_row"][r]["cochran"]["scene"] + ")", [P(f"per_row/{r}/cochran/C", ".4f")]),
         ("{}", [P(f"per_row/{r}/df_eff", ".2f")]), ("{}", [P(f"per_row/{r}/upper90_registered")]),
         ("{}", [P(f"per_row/{r}/upper90_df_eff")]), ("{}", [P(f"per_row/{r}/without_kitchen/upper90_df_eff")])]
        for r, lab in [(r, f"`{r}`") for r in ("ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g")]
        + [("refit_term", "D (sigma_D)"), ("c3dgs", "`c3dgs`"), ("c3dgs_ft", "`c3dgs_ft`")]]
    rows, loo = [], H["leave_one_out_six_scene"]
    for j in range(0, len(loo), 2):  # each scene's registered form, then SD_pool / sqrt(n)
        a, b, q, q1 = loo[j], loo[j + 1], L6.format(j), L6.format(j + 1)
        marks = [" / ".join(short(x[k], x["sigma_star"]) for k in ("sigma_R_six", "upper90_df12")) for x in (a, b)]
        rows.append([(a["left_out"], []), ("{}", [P(q + "sigma_R_six")]), ("{}", [P(q + "upper90_df12")]),
                     ("{}", [P(q + "sigma_star")]), (marks[0], []), ("{}", [P(q1 + "sigma_star")]), (marks[1], [])])
    t["| Left out | sigma_R, six scenes | Upper, df 12 | sigma_O*, SD_pool / sqrt(2n) | At the estimate / bound | "
      "sigma_O*, SD_pool / sqrt(n) | At the estimate / bound |"] = rows
    t["| Scene | Row | o0 | o1 | o2 | o0 - mean(o1, o2) | abs(o1 - o2) | Farthest from the mean |"] = [
        [(s, []), (f"`{r}`", [])] + [("{}", [P(f"session_check/{s}/rows/{r}/{k}", f)]) for k, f in
                                     (("o0", ".4f"), ("o1", ".4f"), ("o2", ".4f"), ("o0_minus_mean_o1_o2", "+.4f"),
                                      ("abs_o1_minus_o2", ".4f"))]
        + [(H["session_check"][s]["rows"][r]["farthest_from_mean"], [])] for s in ("kitchen", "bonsai") for r in ROWS]
    return t


# --------------------------------------------------------------------------------------------------------- the sources
def get(tree, path):
    for k in path.split("/"):
        tree = tree[int(k)] if isinstance(tree, list) else tree[k]
    return tree


def _read(path):
    return open(path, encoding="utf-8").read().replace("\r\n", "\n")


def _git(*args, stdin=None):
    return subprocess.run(["git", "-C", REPO, *args], input=stdin, capture_output=True)


@functools.lru_cache(maxsize=None)
def committed(rev, path):
    return _git("show", f"{rev}:{path}").stdout


@functools.lru_cache(maxsize=None)
def metas():
    d = os.path.join(REPO, "kaggle", "gn_e11", "S2", "gn11")
    return {s: json.loads(_read(os.path.join(d, f"gn5_meta_{s}.json"))) for s in SCENES}


def records(sec):
    """The values the write-up takes from a committed record, each found by its own words there: section 36's dated
    notes (the ingests' mechanics), Amendment 23 f, and kitchen's meta in S2's bundle (the VMs' RAM totals)."""
    def one(text, pattern):
        got = set(re.findall(pattern, re.sub(r"\s+", " ", text)))
        assert len(got) == 1, (pattern, got)
        return int(got.pop())

    s1, s2 = (sec[sec.index(f"### Dated note ({d})"):] for d in ("2026-12-11", "2026-12-12"))
    s1 = s1[:s1.index("### Dated note (2026-12-12)")]
    ram = [x["session_ram"]["total_bytes"] for x in metas()["kitchen"]["sessions"]]
    return {"S1 checks": one(s1, r"Its second run, after the fix: (\d+) checks, none failed"),
            "S2 checks": one(s2, r"as its S2 item requires: (\d+) checks, none failed"),
            "processes": one(s2, r"All (\d+) processes of the seven scenes are now settled and done"),
            "n_s needed": one(_read(os.path.join(REPO, "kaggle", "PREREG_GN.md")),
                              r"The pooled readings are formed when n_s >= (\d+);"),
            "S1 RAM": ram[0], "S2 RAM": ram[1]}


def counts(D):
    """Item (c): every count from the values and the break-evens (value < sigma_O*), never from a stored mark."""
    J, H = D["A"], D["P"]
    reg, sec, eff, six = (J["readings"]["registered"], J["readings"]["secondary"], H["remarked"],
                          H["leave_one_out_six_scene"])

    def idx(rows, key, keep=lambda r: True):
        return [i for i, r in enumerate(rows) if keep(r) and r[key] < r["sigma_star"]]

    def is_loo(r):
        return "leave-one-out" in r["decision"]

    def form(two_n):
        return lambda r: is_loo(r) and ("sqrt(2n)" in r["se_form"]) == two_n

    est, up = idx(reg, "estimate"), idx(reg, "upper90")
    out = {"n": len(reg), "est": len(est), "up": len(up), "ph_eff": len(idx(eff, "upper90_df_eff")),
           "n_E5": sum(r["decision"].startswith("E5") for r in reg),
           "n_E6": sum(r["decision"].startswith("E6") for r in reg),
           "n_loo": sum(form(True)(r) for r in reg), "ph_n_rows": len(H["session_check"]["kitchen"]["rows"])}
    disclosed = [i for i in range(len(reg)) if i not in est]
    out.update({f"disclosed/{j}": i for j, i in enumerate(disclosed)})
    for j, i in enumerate(disclosed):  # the same case under the registered form, if below there at the estimate
        same = [k for k in est if reg[k]["decision"] == reg[i]["decision"] and "sqrt(2n)" in reg[k]["se_form"]]
        out[f"disclosed_registered/{j}"] = same[0] if same else None
    up_only = [i for i in est if i not in up]
    out.update({f"up_only/{j}": i for j, i in enumerate(up_only)})
    out.update({"n_disclosed": len(disclosed), "n_up_only": len(up_only)})
    for two_n, f in ((True, "2n"), (False, "n")):
        out[f"loo_{f}_est"], out[f"loo_{f}_up"] = (len(idx(reg, k, form(two_n))) for k in ("estimate", "upper90"))
        out[f"ph_loo_{f}_est"], out[f"ph_loo_{f}_up"] = (len(idx(six, k, form(two_n)))
                                                         for k in ("sigma_R_six", "upper90_df12"))
    lost = set(idx(reg, "estimate", form(False))) - {six[i]["index"] for i in idx(six, "sigma_R_six", form(False))}
    won = {six[i]["index"] for i in idx(six, "upper90_df12", form(False))} - set(idx(reg, "upper90", form(False)))
    out["ph_loo_n_est_lost"], out["ph_loo_n_up_won"] = (min(x) if len(x) == 1 else None for x in (lost, won))
    s5, s6 = ([i for i, r in enumerate(sec) if r["decision"].startswith(e)] for e in ("E5", "E6"))
    b = idx(sec, "estimate")
    out["sec_E5"], out["sec_E6"] = len(set(s5) & set(b)), len(set(s6) & set(b))
    out["sec_not"] = min(set(s6) - set(b), default=None)
    for s in ("kitchen", "bonsai"):
        rows = H["session_check"][s]["rows"].values()
        out[f"ph_far_{s}"] = sum(max((0, 1, 2), key=lambda j: abs(r[f"o{j}"] - (r["o0"] + r["o1"] + r["o2"]) / 3)) == 0
                                 for r in rows)
    for name, rows in (("unfine-tuned", ROWS[:2]), ("fine-tuned", ROWS[2:])):
        out[f"largest/{name}"], out[f"largest_at/{name}"] = max(
            (abs(x), f"({s}, `{r}`, minus {k[-2:].upper()}'s)") for s in SCENES for r in rows
            for k, x in J["descriptive_vs_e6_e7"][s][r].items() if k != "e11_o0" and x is not None)
    return out


def resolve(entry, D):
    src, path, _ = entry
    return D["C"].get(path) if src in ("C", "PC") else D["R"][path] if src == "R" else get(D[src], path)


def printed(entry, x):
    """The value as the section prints it (``+`` in the format: a sign always; ``%``: per cent; ``p``: a p value)."""
    fmt = entry[2]
    if x is None:
        return "no value"
    if entry[1].startswith("largest/"):
        fmt = ".4f"
    if fmt == "p":
        fmt = ".4f" if x >= 1e-3 else ".2e"
    return format(x * 100, fmt[1:]) if fmt.startswith("%") else format(x, fmt)


def number_fails(sign, val, entry, D):
    """None, or why the printed number (its sign, its digits) is not the entry's value."""
    x = resolve(entry, D)
    want = printed(entry, x)
    why = f"{sign}{val} is not {SOURCE[entry[0]]} {entry[1]} ({want})"
    if x is None or sign + val != want:
        return why
    if "e" in val or not isinstance(x, float):
        return None if (sign == "-") == (x < 0) else why
    y = x * 100 if entry[2].startswith("%") else x
    return None if cn.matches(sign, val, [("-" if y < 0 else "", format(Decimal(repr(abs(y))), "f"))]) else why


# ------------------------------------------------------------------------------------------------------------ the text
def parts(txt):
    """(the write-up, the dated notes and what follows them), both within section 36."""
    a = txt.index(HEAD)
    b = txt.find("\n## ", a)
    sec = txt[a:] if b < 0 else txt[a:b + 1]
    k = sec.index(NOTES)
    return sec[:k], sec[k:]


def units(text):
    """(kind, text, heading): the headings, paragraphs and bullets with their lines joined, and the tables' lines."""
    out, head = [], ""
    for para in re.split(r"\n{2,}", text.strip("\n")):
        lines = para.split("\n")
        if lines[0].startswith("|"):
            out.append(("table", lines, head))
            continue
        items = []
        for x in lines:
            if x.startswith(("- ", "#")) or not items:
                items.append(x)
            else:
                items[-1] += " " + x.strip()
        for x in items:
            if x.startswith("#"):
                head = x
            out.append(("text", x, head))
    return out


def tokens(text):
    for rx in LABELS:
        text = rx.sub(" ", text)
    return cn.numbers(text)


def sentences(text):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z*`(\"])", text)


def check_numbers(us, D):
    """Items (a) and (b); returns the failures and [(unit, printed number, entry)]."""
    fails, seen = [], []

    def posthoc_ok(head, sentence):
        return head == POST or "post hoc" in sentence.lower()

    def compare(where, head, got, entries, whole):
        if len(got) != len(entries):
            fails.append(f"(a) {where}: {len(got)} numbers {[s + v for s, v, _ in got]}, {len(entries)} declared")
        for (s, v, sentence), entry in zip(got, entries):
            why = number_fails(s, v, entry, D)
            if why:
                fails.append(f"(a) {where}: {why}")
            seen.append((where, s + v, entry))
            if entry[0] in ("P", "PC") and not posthoc_ok(head, sentence):
                fails.append(f"(b) {where}: {s + v} is post hoc ({entry[1]}), outside its heading and with no "
                             "'post hoc' in its sentence")

    T, used, loose = tables(D), set(), []
    for kind, u, head in us:
        if kind == "table":
            want = T.get(u[0])
            if want is None:
                fails.append(f"(a) an undeclared table: {u[0]}")
                loose += [(head, x, x) for x in u]
                continue
            used.add(u[0])
            if len(u) != len(want) + 2:
                fails.append(f"(a) table {u[0][:40]}: {len(u) - 2} rows, {len(want)} declared")
            for line, row in zip(u[2:], want):
                cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
                for (tpl, entries), cell in zip(row, cells if len(cells) == len(row) else [""] * len(row)):
                    num = r"([+-]?)([\d.,]*\d(?:e[+-]\d+)?)"
                    m = re.fullmatch(num.join(re.escape(x) for x in tpl.split("{}")), cell)
                    where = f"table '{u[0][:30]}...', row '{row[0][0]}'"
                    if not m:
                        fails.append(f"({'c' if 'below' in tpl else 'a'}) {where}: '{cell}' is not '{tpl}'")
                        loose.append((head, line, line))
                        continue
                    g = m.groups()
                    compare(where, head, [(g[i], g[i + 1], line) for i in range(0, len(g), 2)], entries, line)
            continue
        got = [(s, v, sent) for sent in sentences(u) for s, v in tokens(sent)]
        if [x[:2] for x in got] != tokens(u):  # a label must not span two sentences
            fails.append(f"(a) '{u[:40]}': its numbers depend on the sentence split")
        keys = [k for k in DECLARED if u.startswith(k)]
        if keys:
            used.add(keys[0])
            if len(got) == len(DECLARED[keys[0]]):
                compare(f"'{keys[0]}'", head, got, DECLARED[keys[0]], u)
                continue
        if got or keys:
            fails.append(f"(a) '{u[:40]}': {[s + v for s, v, _ in got]}, not the "
                         f"{len(DECLARED[keys[0]]) if keys else 0} declared")
        loose += [(head, u, sent) for sent in sentences(u)]
    for k in [*DECLARED, *T]:
        if k not in used:
            fails.append(f"(a) missing: {k[:60]}")
    # (b) for what is not declared: a decimal printed like a post hoc number and like no registered one
    every = [e for es in DECLARED.values() for e in es]
    every += [e for rows in T.values() for row in rows for _, es in row for e in es]
    show = {src: {printed(e, resolve(e, D)).lstrip("+-") for e in every if e[0] == src} for src in ("A", "P")}
    only = {x for x in show["P"] - show["A"] if "." in x}
    for head, u, sent in loose:
        for s, v in cn.numbers(sent):
            if v in only and not posthoc_ok(head, sent):
                fails.append(f"(b) '{u[:40]}': {s + v} is a post hoc number, outside its heading and with no "
                             "'post hoc' in its sentence")
    return fails, seen


def check_counts(us, D):
    """Item (c): the counts where the text states them, the stored marks, and the facts stated in words."""
    J, H, c, fails = D["A"], D["P"], D["C"], []
    text = "\n".join(u for kind, u, _ in us if kind == "text")
    rows = "\n".join("\n".join(u) for kind, u, _ in us if kind == "table")
    loo = "`SD_pool` / sqrt({})".format
    listed = [str(c[f"up_only/{j}"]) for j in range(c["n_up_only"])]
    listed = ", ".join(listed[:-1]) + " and " + listed[-1]
    for where, want in (
            (text, f"at the registered 90% upper bound {c['up']} of the {c['n']} readings are below their break-even "
                   f"({c['est']} at the estimate), at a post hoc bound allowing unequal scene variances "
                   f"{c['ph_eff']};"),
            (text, f"That is {c['ph_eff']} of {c['n']} below, against {c['up']} at the registered bound."),
            (text, f"- **Not below at the upper bound only** ({WORDS[c['n_up_only']]} readings): {listed}, all E6's."),
            (text, f"Under {loo('2n')}, {c['ph_loo_2n_est']} of {c['n_loo']} are below at the estimate and "
                   f"{c['ph_loo_2n_up']} of {c['n_loo']} at the bound, as registered."),
            (text, f"Under {loo('n')}, {c['ph_loo_n_est']} of {c['n_loo']} are below at the estimate (registered "
                   f"{c['loo_n_est']}: room's case, reading {c['ph_loo_n_est_lost']}, is no longer below) and "
                   f"{c['ph_loo_n_up']} of {c['n_loo']} at the bound (registered {c['loo_n_up']}: kitchen's case, "
                   f"reading {c['ph_loo_n_up_won']}, now is)."),
            (text, f"under {loo('2n')}, {c['loo_2n_est']} of {c['n_loo']} below at the estimate and {c['loo_2n_up']} "
                   f"of {c['n_loo']} at the bound; under {loo('n')}, {c['loo_n_est']} of {c['n_loo']} below at the "
                   f"estimate as registered, {c['ph_loo_n_est']} of {c['n_loo']} with six-scene sigma_R (post hoc)."),
            (rows, f"below on E5's {c['sec_E5']} of {c['n_E5']} |"),
            (rows, f"below on E6's {c['sec_E6']} of {c['n_E6']}; not below on reading {c['sec_not']} ("),
            (text, f"in {c['ph_far_kitchen']} of kitchen's {c['ph_n_rows']} rows (`c3dgs`, `c3dgs_ft`) and in "
                   f"{c['ph_far_bonsai']} of bonsai's {c['ph_n_rows']} (`c3dgs_ft`)."),
            (text, f"on the unfine-tuned rows {c['largest_at/unfine-tuned']} and "),
            (text, f"on the fine-tuned rows {c['largest_at/fine-tuned']}.")):
        if where.count(want) != 1:
            fails.append(f"(c) the text does not say: {want}")
    # the stored marks equal the recomputed ones
    reg, eff, six = J["readings"]["registered"], H["remarked"], H["leave_one_out_six_scene"]
    for name, rs, pairs in (("registered", reg, (("estimate", "at_estimate"), ("upper90", "at_upper90"))),
                            ("secondary", J["readings"]["secondary"], (("estimate", "reading"),)),
                            ("remarked", eff, (("estimate", "at_estimate"),
                                               ("upper90_registered", "at_upper90_registered"),
                                               ("upper90_df_eff", "at_upper90_df_eff"))),
                            ("leave_one_out_six_scene", six, (("sigma_R_six", "at_estimate"),
                                                              ("upper90_df12", "at_upper90_df12")))):
        for i, r in enumerate(rs):
            for value, mark in pairs:
                if r[mark] != (BELOW if r[value] < r["sigma_star"] else NOT_BELOW):
                    fails.append(f"(c) {name}[{i}].{mark} is not what its value gives")
    for ok, what in facts(D):
        if not ok:
            fails.append(f"(c) not so in the outputs: {what}")
    return fails


def facts(D):
    """What the text says in words, from the outputs and the bundles."""
    J, H = D["A"], D["P"]
    reg, eff, row, crit = J["readings"]["registered"], H["remarked"], H["per_row"], H["cochran_critical"]

    def below(i):  # at the estimate, the registered bound and the post hoc bound
        return [r[k] < r["sigma_star"] for r, k in ((reg[i], "estimate"), (reg[i], "upper90"),
                                                    (eff[i], "upper90_df_eff"))]

    C_ = {r: v["cochran"]["C"] for r, v in row.items()}
    ran = {s: [[a["session"] for a in m["processes"][f"j0_p0_o{v}"]["attempts"]] for v in (0, 1, 2)]
           for s, m in metas().items()}
    kit = metas()["kitchen"]["sessions"]
    lo, hi = J["correlation_RG"]["rho_ci90"]
    ns = [v["n_s"] for k in ("sigma", "c3dgs_spread", "secondary_sigma_O") for v in J[k].values()]
    far = {r: v["farthest_from_mean"] for r, v in H["session_check"]["kitchen"]["rows"].items()}
    return (
        (lo < 0 < hi, "the correlation's interval holds 0"),
        (all(below(i) == [True] * 3 for i in range(4)), "E5's readings are below at every reading"),
        (all(r["estimate"] < r["sigma_star"] for r in J["readings"]["secondary"][:4]), "E5's secondary ones too"),
        (all(below(i) == [True, True, False] for i in range(20, 24)), "E7's are below but at the df_eff bound"),
        ((below(4), below(5)) == ([True, True, False], [True, False, False]), "P_FT's two forms"),
        (not any(below(i)[2] for i in range(4, 20)), "none of E6's 16 is below at the df_eff bound"),
        (min(r["sigma_star"] for r in eff[:4]) == eff[3]["sigma_star"], "E5's smallest break-even is reading 3's"),
        (max(r["sigma_star"] for r in eff[4:20]) == eff[16]["sigma_star"], "E6's largest is reading 16's"),
        (max(r["sigma_star"] for r in eff[20:]) == eff[20]["sigma_star"], "E7's largest is reading 20's"),
        ([r for r in row if row[r]["bartlett"]["p"] >= 0.05] == ["ogc_gram_ft_g"], "Bartlett's test at 5%"),
        ({r for r in C_ if C_[r] > crit["0.01"]} == {"ogc_gram", "ogc_gram_ft"}, "Cochran's C at 1%"),
        ({r for r in C_ if C_[r] > crit["0.05"]} == {"ogc_gram", "ogc_gram_ft", "c3dgs"}, "Cochran's C at 5%"),
        ({row[r]["cochran"]["scene"] for r in ("ogc_gram", "ogc_gram_ft")} == {"kitchen"}, "kitchen's shares"),
        ({v for r, v in far.items() if r.startswith("ogc")} == {"o1", "o2"}, "kitchen's OGC rows: o1 or o2 farthest"),
        ({r for r, v in far.items() if v == "o0"} == {"c3dgs", "c3dgs_ft"}, "kitchen's rows with o0 farthest"),
        (ran.pop("kitchen") == [["S1"], ["S2"], ["S2"]], "kitchen's o0 ran in S1, its o1 and o2 in S2"),
        ({s: x[0][0] for s, x in ran.items() if x == [x[0]] * 3 and len(x[0]) == 1} ==
         {"bonsai": "S1", "counter": "S1", "truck": "S1", "playroom": "S1", "room": "S2", "drjohnson": "S2"},
         "the other six scenes' sessions, one attempt each"),
        (kit[0]["image"] == kit[1]["image"] and kit[0]["commit"] == kit[1]["commit"], "kitchen's image and commit"),
        (J["excluded"] == {} and J["missing"] == {} and J["mechanics"] == [] and J["mechanics_ok"], "nothing excluded"),
        (set(ns + [J["correlation_RG"]["n_s"], J["refit_term"]["n_s"]]) == {7}, "every n_s is 7"),
        (J["secondary_sigma_O"]["ogc_gram_ft_g"]["floored"], "arm G's sigma' is floored"),
    )


def check_outputs(raw):
    """Item (d)."""
    fails = []
    for src, (path, commit, sha) in OUTPUTS.items():
        for what, data in ((path, raw[src]), (f"{path} at {commit}", committed(commit, path))):
            h = hashlib.sha256(data).hexdigest()
            if h != sha:
                fails.append(f"(d) {what}: sha256 {h[:8]}..., not {sha[:8]}...")
    return fails


@functools.lru_cache(maxsize=None)
def _known(hashes):
    out = _git("cat-file", "--batch-check", stdin="".join(f"{h}^{{commit}}\n" for h in hashes).encode()).stdout
    return [h for h, x in zip(hashes, out.decode().splitlines()) if x.split()[1:2] != ["commit"]]


@functools.lru_cache(maxsize=None)
def _history():
    fails = [f"(e) {a} is not an ancestor of {b}" for a, b in ANCESTORS
             if _git("merge-base", "--is-ancestor", a, b).returncode != 0]
    for path, a, b, words in LINES:
        got = " ".join(x.strip() for x in committed(NOTES_AT, path).decode("utf-8").splitlines()[a - 1:b])
        if words not in got:
            fails.append(f"(e) {path}:{a}-{b} at {NOTES_AT} does not hold: {words}")
    return fails


def check_commits(writeup):
    """Item (e)."""
    cited = tuple(sorted(set(re.findall(r"`([0-9a-f]{8})`", writeup))))
    fails = [f"(e) {h} is not a commit here" for h in _known(cited)]
    fails += [f"(e) {h} is not cited" for h in sorted({x for p in ANCESTORS for x in p} - set(cited))]
    for path, a, b, _ in LINES:
        if f"{a}-{b}`" not in writeup:
            fails.append(f"(e) {path}:{a}-{b} is not cited")
    return fails + _history()


def check_disclosure(us, D):
    """Item (f)."""
    named = [D["C"][f"disclosed/{j}"] for j in range(D["C"]["n_disclosed"])]
    flagged = [i for i, r in enumerate(D["A"]["readings"]["registered"]) if r["disclose_underestimated_se"]]
    fails = [] if named == flagged else [f"(f) the output flags {flagged}, the values give {named}"]
    start = "- **Readings " + ", ".join(map(str, named[:-1])) + f" and {named[-1]}, disclosed as 23 e 5 asks:**"
    bullet = [u for kind, u, _ in us if kind == "text" and u.startswith(start)]
    if len(bullet) != 1:
        return fails + [f"(f) no bullet starts: {start}"]
    for words in ('"as that decision\'s noise being underestimated by the registered standard error, not as a changed '
                  'outcome"', "(`PREREG_GN.md:5172-5175`)",
                  "that decision's noise is underestimated; this is not a changed outcome."):
        if words not in bullet[0]:
            fails.append(f"(f) the disclosure does not say: {words}")
    return fails


def check_notes(notes):
    """Item (g)."""
    old = parts(committed(NOTES_AT, "kaggle/FINDINGS.md").decode("utf-8"))[1]
    rest = notes[len(old):]
    if not notes.startswith(old) or (rest.strip() and not re.match(r"\n*### ", rest)):
        k = next((i for i, (a, b) in enumerate(zip(old, notes)) if a != b), min(len(old), len(notes)))
        return [f"(g) the dated notes differ from {NOTES_AT}'s at character {k}: {notes[max(0, k - 20):k + 20]!r}"]
    return []


def run(txt=None, paths=None):
    """``txt``: FINDINGS' text; ``paths``: {"A" or "P": a file in place of the committed output's (the test's)}."""
    raw = {s: open((paths or {}).get(s) or os.path.join(REPO, *path.split("/")), "rb").read()
           for s, (path, _, _) in OUTPUTS.items()}
    fails = check_outputs(raw)
    try:
        writeup, notes = parts(_read(FINDINGS) if txt is None else txt)
    except ValueError:
        return {"fails": fails + ["(a) section 36 or its dated notes are not in FINDINGS"], "n_numbers": 0,
                "numbers": []}
    D = {s: json.loads(x.decode("utf-8")) for s, x in raw.items()}
    D["C"], D["R"] = counts(D), records(parts(committed(NOTES_AT, "kaggle/FINDINGS.md").decode("utf-8"))[1])
    us = units(writeup)
    bad, seen = check_numbers(us, D)
    fails += bad + check_counts(us, D) + check_commits(writeup) + check_disclosure(us, D) + check_notes(notes)
    return {"fails": fails, "n_numbers": len(seen), "numbers": seen}


def main() -> int:
    res = run()
    if "--print" in sys.argv:
        for where, text, (src, path, _) in res["numbers"]:
            print(text, SOURCE[src], path, where, sep="\t")
    for f in res["fails"]:
        print("FAIL", f)
    print(f"FINDINGS section 36: {res['n_numbers']} numbers against their paths, {len(res['fails'])} failures")
    return 1 if res["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
