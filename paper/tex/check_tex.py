"""Check every number in the paper's LaTeX sources (``paper/tex/*.tex``) against the files it cites.

    .venv/Scripts/python.exe paper/tex/check_tex.py

The sources are written one sentence per line, each result sentence with a trailing comment naming its FINDINGS
sections (``s19``, ``s21 secondary 1``) and its ``paper/CLAIMS.md`` rows (``A2``, ``F1``). Amendments are cited as
``Am17 b`` so that they cannot be read as CLAIMS rows. For each line:

1. **Numbers.** Every number in the line's text (comments, ``\\label``, ``\\ref``, ``\\cite``, ``\\input`` and
   ``\\includegraphics`` arguments and lengths removed; thousands separators kept, as FINDINGS prints them) must be in
   ``ALLOW`` or appear, at the same rounding and with a matching sign (6), as a number in the line's cited sources: the
   cited FINDINGS sections and CLAIMS rows. A line that cites neither is checked against all of FINDINGS and CLAIMS.
   **Or by rounding, on a line that cites a source** (``rounded_match``): the number equals a more precise cited number
   rounded to the prose number's own decimals, has at least 2 significant digits, and is not ambiguous. The cited
   CLAIMS rows are looked at first, then the cited sections. Two different numbers rounding to it fail as ambiguous,
   unless one is itself a rounding of the other (one quantity printed twice). An uncited line and a design line (4) stay
   exact, and so does every count.
2. **Counts.** Every "k of n" (also "k of the n") and "k/n" in the line's text must appear as written in its cited
   sources (or, with no citation, in FINDINGS or CLAIMS), in either form: so a count is checked even where k and n are
   integers that ``ALLOW`` lets pass as numbers.
3. **Citations.** A line that states a result (a number outside ``ALLOW``, a count, or one of ``RESULT_WORDS``) must
   cite at least one CLAIMS row in its trailing comment. Every cited CLAIMS row and FINDINGS section must exist. A
   figure named in a comment as ``Fig.N`` is not a CLAIMS row and is ignored for the lookup. A row is cited only as its
   own item (``cited_ids``): a ``;``-separated segment whose ``,``-separated parts are all IDs, each optionally with
   one parenthetical. Any other ID-shaped token in a comment outside quotes and parentheses fails as ambiguous.
4. **Amendment items (design lines only, in ``DESIGN_FILES`` only).** In Section 5.2's file (``sec5_2_e7design.tex``;
   in any other file an amendment item is an annotation only and the line is checked as in 1-3), a comment may cite an
   item of an amendment in ``DESIGN_AMENDMENTS`` (E7's, 20) as ``Am20 f`` (item f) or ``Am20 note 1``, each as its
   own ``;``-separated item, optionally with the exact lines of ``kaggle/PREREG_GN.md`` it quotes:
   ``Am20 f (PREREG_GN.md:4064, 4066)``. An item that does not exist, or a cited line outside its item, fails. A
   **design line** cites amendment items and no FINDINGS section or CLAIMS row and has none of ``RESULT_WORDS``: its
   numbers and counts must appear in the cited items' text (the cited lines when given, else the whole item, from its
   heading to the next), and it needs no CLAIMS row. **Every other line is checked as in 1-3, with amendment items
   ignored as sources:** an item never verifies a number on a result line, and a result line whose only citations are
   amendment items fails.
5. **Quoted numbers.** A number another work reports, which no FINDINGS section or CLAIMS row holds, is cited as its own
   ``;``-separated item ``quoted <bibkey>`` (optionally with one parenthetical, its place in the source). The key must
   be a ``references.bib`` entry with rows in ``paper/QUOTES.md``, and the line's numbers may then be those rows'
   Number cells (exactly as printed), besides the line's other sources; such an item stands in for the CLAIMS row of
   rule 3. ``\\code{...}`` spans that are a path with line numbers (``scene/gaussian_model.py:69``) state nothing and
   are not read.
6. **Signs: the CLAIMS number test's rule** (``bench/gn/check_claims_numbers.py``'s ``matches``, imported unchanged and
   given equal values, so that only its sign rule acts; declared in FINDINGS' process notes, 2026-12-12). A number
   written negative in the paper (``$-x$``, ``\\textminus x``, ``{-}x``, a Unicode minus) matches only a negative source
   number; one written with ``+``, and one written unsigned, only a non-negative one. Zero is no exception: ``-0.00`` is
   negative and ``0.00`` non-negative, as CLAIMS reads them. A ``-`` or ``+`` is a sign only when it stands right before
   the digits and is not itself preceded by a letter, a digit or ``.``, ``,``, ``)``, ``]``, ``}``, ``-``, ``+`` or a
   plus-minus: so a range (``2.75--3.86``, or with an en dash), a hyphen (``Llama-2``), a binary minus after a closing
   brace and ``+-``, ``\\pm`` or ``\\mp`` are not signs. Source numbers (FINDINGS, CLAIMS, QUOTES and, on a design line,
   amendment items) are read with their signs by the same rule. A number that would match a source number of the other
   sign fails as a **sign mismatch**, naming the paper's value and the source's. ``ALLOW``'s constants pass whatever
   their sign (``$j = -1$``).
   **``MAGNITUDE``, per occurrence, pinned** (FINDINGS' process note of 2026-12-13). An unsigned number whose sign its
   sentence's words carry ("its .npz shrank by") may pass on its entry. An entry's key is (tex file, anchor text,
   number), with a required sign word and a pin; its line is for reporting only. The paper is written one sentence per
   line, so an entry names the number written unsigned in the sentence of its file that holds its anchor. The pin
   names ``kaggle/FINDINGS.md``, a section, an anchor and the value written negative. An entry is valid only if: the
   anchor occurs exactly once within that section; on the anchor's line the pinned magnitude occurs at least once, and
   every occurrence there is negative; that magnitude equals the number as written, under ``matches``' rounding; the
   sign word is in the occurrence's sentence; the entry names exactly one occurrence; and the pinned section is among
   the sections the line cites. A valid entry decides its occurrence before the strict match, whatever else the cited
   sources hold: an **allowlist hit**. An invalid entry fails as **stale**, as does one whose anchor or number is
   missing, and its occurrence also goes through the strict match. The same number elsewhere, with no entry of its own,
   is checked as any other. An entry whose file is not among the checked files fails when ``paper/tex/`` itself is
   checked; a test's own directory skips it.

Every ``*.tex`` file in ``paper/tex/`` is read as its own file, so a file brought in by ``\\input`` (Section 5.2's
``sec5_2_e7design.tex``) is checked, and each failure names that file and its own line number; the ``\\input`` line
itself states nothing. Lines holding a ``\\TODO`` placeholder are skipped. The tables and figures come from
``paper/figs/`` (checked by ``paper/figs/check_figs.py``) and are not read here. Other integers 0-10 (j, seeds,
criteria, "8 bits") are allowed without a source.

It prints each failure and exits 1 if there is any, 0 otherwise.
"""

import decimal
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FINDINGS = os.path.join(REPO, "kaggle", "FINDINGS.md")
CLAIMS = os.path.join(REPO, "paper", "CLAIMS.md")
PREREG = os.path.join(REPO, "kaggle", "PREREG_GN.md")
QUOTES = os.path.join(REPO, "paper", "QUOTES.md")
BIB = os.path.join(HERE, "references.bib")

# structural constants: integers 0-10, the codebook size K, fine-tuning's iterations, OGC's iterations and chunk,
# the metric's width, the decimals of the criteria, the year, the dataset name "Mip-NeRF 360"
ALLOW = {str(i) for i in range(11)} | {"4,096", "5,000", "15", "25,000", "16", "2026", "360"}
RESULT_WORDS = re.compile(r"\b(passed|failed|positive on|held(?!-)|led|negative|reproduced|equalled|agreed|rose|fell|stayed|"
                          r"smaller|larger)\b")
NUM = re.compile(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w,])|(?<![\w.,])\d+(?:\.\d+)?(?![\w]|,\d)")
STRIP = [
    re.compile(r"\\(?:label|ref|eqref|cite[pt]?|input|includegraphics|graphicspath|usepackage|documentclass|"
               r"bibliography|bibliographystyle|setlength)(?:\[[^\]]*\])?\{[^}]*\}(?:\{[^}]*\})?"),
    re.compile(r"\d+(?:\.\d+)?\s*(?:\\linewidth|\\textwidth|\\columnwidth|pt|em|cm|mm|in)\b"),
    re.compile(r"\\code\{[^{}]*\.py:[\d,\-\s]+\}"),  # a file:line pointer (rule 5) states nothing
]
CLAIM_ID = re.compile(r"\b([A-H]\d{1,2})\b")
FIG = re.compile(r"\bFig\.\s*\d+")
QUOTED = re.compile(r'"[^"]*"')
ITEM_ID = re.compile(r"^([A-H]\d{1,2})(?:\s*\([^()]*\))?$")


def cited_ids(comment):
    """CLAIMS rows cited by a trailing comment, and ID-shaped tokens that are not citations.

    A ';'-separated segment cites rows only if every ','-separated part of it is an ID, optionally followed by one
    parenthetical ("A1 (the common limits block)"). Quoted text (FINDINGS section titles) and parentheticals are
    ignored. Any other ID-shaped token ("common E5 limits", "Am17 Note 2 C7", "as A4 and A5 state it") is returned
    as ambiguous, so it can never resolve silently to a row."""
    c = re.sub(r"\([^()]*\)", " ", QUOTED.sub(" ", FIG.sub(" ", comment)))
    ids, ambiguous = [], []
    for seg in c.split(";"):
        parts = [p.strip() for p in seg.split(",")]
        found = [CLAIM_ID.findall(p) for p in parts]
        if not any(found):
            continue
        if all(ITEM_ID.match(p) for p in parts):
            ids += [ITEM_ID.match(p).group(1) for p in parts]
        else:
            ambiguous += [x for f in found for x in f]
    return ids, ambiguous
COUNT = re.compile(r"(?<![\w.,/])(\d+)(?:\s+of\s+(?:the\s+)?|/)(\d+)(?![\w.,/])")
SECTION = re.compile(r"\bs(\d{1,2})\b")
# amendments whose items may verify a design line's numbers (E7's design, Section 5.2); a cite of any other amendment
# ("Am18 c", "Am19 c") stays an annotation, as before items were sources, so facts such as OGC's licence version still
# need their CLAIMS row
DESIGN_AMENDMENTS = {"20"}
# the files whose lines may be design lines: Section 5.2 (E7's design) alone, in sec5_2_e7design.tex (\input by
# sec5_finetuning.tex, whose 5.1 holds results); in any other file, sec5_finetuning.tex included, an amendment item
# is an annotation only and the line is checked as if items were never sources
DESIGN_FILES = {"sec5_2_e7design.tex"}
QUOTE_ITEM = re.compile(r"^\s*quoted ([A-Za-z][\w-]*)(?:\s*\([^()]*\))?\s*$")
AM_ITEM = re.compile(r"^\s*Am(\d{1,2}) (note \d{1,2}|[a-z])(?:\s*\(PREREG_GN\.md:([\d, ]+)\))?\s*$")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def numbers(text):
    return NUM.findall(text)


# rule 6: LaTeX's sign spellings as single characters (\textminus and {-} a minus, {+} a plus, \pm and \mp plus-minus)
SIGN_TEX = [(re.compile(r"\\textminus(?:\{\})?\s*"), "\u2212"), (re.compile(r"\{-\}"), "\u2212"),
            (re.compile(r"\{\+\}"), "+"), (re.compile(r"\\pm(?![A-Za-z])\s*"), "\u00b1"),
            (re.compile(r"\\mp(?![A-Za-z])\s*"), "\u2213")]
NOT_BEFORE_SIGN = set("._,)]}-+\u00b1\u2213")


def sign_before(text, i):
    """Rule 6: '-' or '+' when a sign is written right before position ``i`` of ``text``, else ''."""
    if i == 0:
        return ""
    c = text[i - 1]
    if c == "\u2212":
        return "-"
    if c in "-+":
        prev = text[i - 2] if i > 1 else ""
        return "" if (prev.isalnum() or prev in NOT_BEFORE_SIGN) else c
    return ""


def signed_numbers(text):
    """Rule 6: (sign, number) for every number of ``text``, sign '-', '+' or ''."""
    for rx, rep in SIGN_TEX:
        text = rx.sub(rep, text)
    return [(sign_before(text, m.start()), m.group(0)) for m in NUM.finditer(text)]


def merged(*maps):
    """The union of {number: signs} maps."""
    out = {}
    for d in maps:
        for k, v in d.items():
            out.setdefault(k, set()).update(v)
    return out


def _claims_check():
    """Rule 6: ``bench/gn/check_claims_numbers.py``, loaded from its file unchanged (its ``matches`` is the sign rule)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_claims_numbers_for_check_tex",
                                                  os.path.join(REPO, "bench", "gn", "check_claims_numbers.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CN = _claims_check()

# rule 6: unsigned numbers whose sign their sentence's words carry, one entry per occurrence, each pinned to its source
# (FINDINGS' process note of 2026-12-13): (tex file, anchor text, number as written) -> its sign word (required), its
# line (reporting only), its pin (kaggle/FINDINGS.md, a section, an anchor occurring once within that section, and the
# value as that section prints it, negative) and why
MAGNITUDE = {
    ("sec4_dissection.tex", "shrank by", "10.68"): {
        "sign_word": "shrank", "line": 66,
        "pin": {"file": "kaggle/FINDINGS.md", "section": 22, "anchor": "**The `.npz`:** `ogc_gram`", "value": "-10.68"},
        "why": "the first end of the .npz range (\"its .npz shrank by 10.68% to 0.63%\"); s22 e and CLAIMS F9 print it "
               "negative"},
    ("sec4_dissection.tex", "shrank by", "0.63"): {
        "sign_word": "shrank", "line": 66,
        "pin": {"file": "kaggle/FINDINGS.md", "section": 22, "anchor": "**The `.npz`:** `ogc_gram`", "value": "-0.63"},
        "why": "the second end of the .npz range (\"its .npz shrank by 10.68% to 0.63%\"); s22 e and CLAIMS F9 print it "
               "negative"},
}
PIN_FILE = "kaggle/FINDINGS.md"  # a pin names a section of FINDINGS; no other source is cut into sections


def compatible(sign, signs, magnitude=False):
    """Rule 6: may a source number written with any of ``signs`` verify a paper number written with ``sign``? The CLAIMS
    number test decides: its ``matches``, on equal values, so that only its sign rule acts (``-`` a negative source
    only; ``+`` and unsigned a non-negative one only). ``magnitude``: either sign (to name a sign mismatch's source)."""
    return CN.matches(sign, "1", [(s, "1") for s in sorted(signs)], magnitude=magnitude)


def pin_problem(pin, x, sec_text, cited_secs):
    """Rule 6: why a ``MAGNITUDE`` entry's ``pin`` does not support the paper's unsigned ``x`` on a line that cites the
    FINDINGS sections ``cited_secs``, or None (FINDINGS' process note of 2026-12-13). The pin names
    ``kaggle/FINDINGS.md``, a section, an anchor and the value written negative: the anchor occurs exactly once within
    the section; on the anchor's line the value's magnitude occurs at least once, and every occurrence there is
    negative; that magnitude equals ``x`` as the CLAIMS number test rounds (its ``matches``); and the section is among
    those the line cites."""
    f, s, anchor, value = pin.get("file"), pin.get("section"), pin.get("anchor") or "", str(pin.get("value") or "")
    if f != PIN_FILE:
        return f"its pin's file {f!r} is not {PIN_FILE}"
    m = re.fullmatch(r"-(\d[\d,]*(?:\.\d+)?)", value)
    if not m:
        return f"its pinned value {value!r} is not written negative"
    mag = m.group(1)
    text = sec_text.get(s)
    if text is None:
        return f"its pinned section {s} is not in FINDINGS"
    n = text.count(anchor) if anchor else 0
    if n != 1:
        return f"its pinned anchor {anchor!r} occurs {n} times in section {s}, not once"
    i = text.index(anchor)
    end = text.find("\n", i)
    signs = tokens(text[text.rfind("\n", 0, i) + 1:end if end >= 0 else len(text)]).get(mag)
    if not signs:
        return f"its pinned magnitude {mag} is not on its anchor's line in section {s}"
    if signs != {"-"}:
        return f"its pinned magnitude {mag} is not negative at every occurrence on its anchor's line in section {s}"
    if not CN.matches("", x, [("", mag)]):
        return f"its pinned magnitude {mag} does not equal {x} as the CLAIMS number test rounds"
    if s not in cited_secs:
        return f"its pinned section {s} is not among the sections its line cites"
    return None


def has_word(text, word):
    """Rule 6: ``word`` stands in ``text`` as a whole word (a ``MAGNITUDE`` entry's sign word in its sentence)."""
    return re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text) is not None


def _dec(x):
    return decimal.Decimal(x.replace(",", ""))


def _decimals(x):
    return len(x.split(".")[1]) if "." in x else 0


def significant(x):
    """Significant digits as printed: leading zeros never count, an integer's trailing zeros do not either."""
    s = x.replace(",", "")
    return len(s.replace(".", "").lstrip("0")) if "." in s else len(s.strip("0"))


def rounds_to(src, x):
    """``src`` (more decimals than ``x``) rounded to ``x``'s decimals equals ``x``; an exact tie may go either way."""
    d = _decimals(x)
    if _decimals(src) <= d:
        return False
    q = decimal.Decimal(1).scaleb(-d)
    return _dec(x) in (_dec(src).quantize(q, decimal.ROUND_HALF_UP), _dec(src).quantize(q, decimal.ROUND_HALF_EVEN))


def rounded_match(x, tiers, sign="", magnitude=False):
    """Match ``x`` (written with ``sign``) by rounding against ``tiers`` ({number: signs} maps, the cited rows first,
    then the cited sections), only source numbers of a compatible sign (rule 6; ``magnitude`` as in ``compatible``)
    counting: the first tier holding a candidate decides. Returns ("ok", [source]), ("ambiguous", [sources]), ("few", [])
    or (None, [])."""
    for tier in tiers:
        found = sorted((s for s, sg in tier.items() if compatible(sign, sg, magnitude) and rounds_to(s, x)),
                       key=_decimals, reverse=True)
        if not found:
            continue
        if significant(x) < 2:
            return "few", found
        distinct = []
        for s in found:  # a coarser print of a number already kept is the same quantity
            if not any(rounds_to(k, s) for k in distinct):
                distinct.append(s)
        return ("ok", distinct) if len(distinct) == 1 else ("ambiguous", distinct)
    return (None, [])


def split_comment(line):
    m = re.search(r"(?<!\\)%", line)
    return (line[:m.start()], line[m.start() + 1:]) if m else (line, "")


def stated(line):
    """A line's text as the rules read it (its trailing comment split off, ``STRIP`` applied) and its comment; the text
    is None when the line states nothing (blank, or a ``\\TODO`` placeholder)."""
    text, comment = split_comment(line)
    for rx in STRIP:
        text = rx.sub(" ", text)
    return (None if not text.strip() or r"\TODO" in text else text), comment


def sources():
    f = read(FINDINGS)
    secs = {}
    for m in re.finditer(r"^## (\d+)\. ", f, re.M):
        secs[int(m.group(1))] = m.start()
    starts = sorted(secs.items(), key=lambda x: x[1])
    sec_text = {n: f[s:(starts[i + 1][1] if i + 1 < len(starts) else len(f))] for i, (n, s) in enumerate(starts)}
    c = read(CLAIMS)
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| ([A-H]\d{1,2}) \|.*$", c, re.M)}
    return f, sec_text, c, rows


def amendment_items():
    """``kaggle/PREREG_GN.md``'s items by (amendment, item): each ``### x.`` under ``## Amendment N`` and each ``###
    Amendment N note K``, as its lines from its heading to the next heading, keyed by line number (1-based)."""
    lines = read(PREREG).splitlines()
    heads = [i for i, ln in enumerate(lines) if re.match(r"#{2,3} ", ln)]
    out, amend = {}, None
    for n, i in enumerate(heads):
        line = lines[i]
        end = heads[n + 1] if n + 1 < len(heads) else len(lines)
        body = {j + 1: lines[j] for j in range(i, end)}
        if line.startswith("## "):
            m = re.match(r"## Amendment (\d+) \(", line)
            amend = m.group(1) if m else None
            continue
        m = re.match(r"### Amendment (\d+) note (\d+) \(", line)
        if m:
            out[(m.group(1), f"note {m.group(2)}")] = body
        elif amend and re.match(r"### [a-z]\. ", line):
            out[(amend, line[4])] = body
    return out


def cited_items(comment):
    """Amendment items cited by a trailing comment, each its own ';'-separated item ("Am20 f", "Am20 note 1",
    "Am20 f (PREREG_GN.md:4064, 4066)"), as (amendment, item, [cited line numbers])."""
    out = []
    for seg in comment.split(";"):
        m = AM_ITEM.match(seg)
        if m:
            out.append((m.group(1), m.group(2), [int(x) for x in re.findall(r"\d+", m.group(3) or "")]))
    return out


def quotes():
    """``paper/QUOTES.md``'s Number cells by bib key (rule 5), as {number: signs} (rule 6); the other columns are never
    sources."""
    out = {}
    if not os.path.exists(QUOTES):
        return out
    for m in re.finditer(r"^\| ([A-Za-z][\w-]*) \| ([^|]+?) \|", read(QUOTES), re.M):
        if m.group(1) != "Key":
            d = out.setdefault(m.group(1), {})
            for s, x in signed_numbers(m.group(2)):
                d.setdefault(x, set()).add(s)
    return out


def cited_quotes(comment):
    """The ``quoted <bibkey>`` items of a trailing comment (rule 5), each its own ';'-separated item."""
    return [m.group(1) for m in (QUOTE_ITEM.match(seg) for seg in comment.split(";")) if m]


def counts(text):
    """The "k of n" / "k of the n" / "k/n" phrases of ``text`` as (k, n) pairs."""
    return COUNT.findall(text)


def tokens(text):
    """A source's numbers as {number: signs} (rule 6); FINDINGS and CLAIMS write ratios as "2.49x", read as the
    number."""
    out = {}
    for s, x in signed_numbers(re.sub(r"(\d)x\b", r"\1 x", text)):
        out.setdefault(x, set()).add(s)
    return out


def written(tier_or_pool, xs):
    """The source values of ``xs`` as written, with their signs ("-0.0201", "0.0201")."""
    return sorted({f"{s}{x}" for x in xs for s in tier_or_pool.get(x, ())})


def run(tex_dir=HERE):
    f_all, sec_text, c_all, rows = sources()
    items = amendment_items()
    all_tokens = merged(tokens(f_all), tokens(c_all))
    qs = quotes()
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", read(BIB))) if os.path.exists(BIB) else set()
    fails, n_numbers, n_lines, n_result, n_rounded, n_magnitude = [], 0, 0, 0, 0, 0
    paths = sorted(glob.glob(os.path.join(tex_dir, "*.tex")))
    # rule 6, before any occurrence is decided: per MAGNITUDE entry, its anchor's lines and its occurrences (the number
    # written unsigned in a line of the entry's file holding its anchor); then its hits and the first reason it is stale
    mag = {k: {"anchor": [], "occ": [], "hit": 0, "stale": None} for k in MAGNITUDE}
    for path in paths:
        name = os.path.basename(path)
        for i, line in enumerate(read(path).splitlines(), 1):
            text = stated(line)[0]
            if text is None:
                continue
            for k in MAGNITUDE:
                if k[0] == name and k[1] in text:
                    mag[k]["anchor"].append(i)
                    mag[k]["occ"] += [i for sg, x in signed_numbers(text) if not sg and x == k[2] and x not in ALLOW]
    checked_files = set()
    for path in paths:
        name = os.path.basename(path)
        checked_files.add(name)
        for i, line in enumerate(read(path).splitlines(), 1):
            text, comment = stated(line)
            if text is None:
                continue  # a placeholder states nothing
            n_lines += 1
            ids, ambiguous = cited_ids(comment)
            qkeys = cited_quotes(comment)
            for k in qkeys:
                if k not in qs:
                    fails.append(f"{name}:{i}: cites quoted {k}, which has no row in paper/QUOTES.md")
                if k not in bib_keys:
                    fails.append(f"{name}:{i}: cites quoted {k}, which is not a references.bib entry")
            quoted = merged(*[qs.get(k, {}) for k in qkeys])
            for x in ambiguous:
                fails.append(f"{name}:{i}: '{x}' in the comment is not a citation item; write it as its own "
                             f"';'-separated item, or reword (ambiguous ID)")
            secs = [int(s) for s in SECTION.findall(comment)]
            ams = [x for x in cited_items(comment) if x[0] in DESIGN_AMENDMENTS] if name in DESIGN_FILES else []
            am_text = []
            for a, k, refs in ams:
                body = items.get((a, k))
                if body is None:
                    fails.append(f"{name}:{i}: cites Amendment {a} item {k!r}, which does not exist")
                    continue
                for r in refs:
                    if r not in body:
                        fails.append(f"{name}:{i}: PREREG_GN.md:{r} is outside Amendment {a} item {k!r} (lines "
                                     f"{min(body)}-{max(body)})")
                am_text += [body[r] for r in refs if r in body] if refs else list(body.values())
            am_names = ", ".join(f"Am{a} {k}" + (f" (PREREG_GN.md:{', '.join(map(str, refs))})" if refs else "")
                                 for a, k, refs in ams)
            # a design line: amendment items its only citations, no result word; only there may an item verify a number
            design = bool(ams) and not secs and not ids and not RESULT_WORDS.search(text)
            for cid in ids:
                if cid not in rows:
                    fails.append(f"{name}:{i}: cites CLAIMS row {cid}, which does not exist")
            for s in secs:
                if s not in sec_text:
                    fails.append(f"{name}:{i}: cites FINDINGS section {s}, which does not exist")
            cited = merged(*[tokens(sec_text.get(s, "")) for s in secs], *[tokens(rows.get(c, "")) for c in ids])
            if design:
                pool, src = tokens(" ".join(am_text)), " ".join(am_text)
                where = f"its cited amendment items {am_names}"
            else:  # amendment items are not sources here
                pool = merged(cited if (secs or ids) else ({} if qkeys else all_tokens), quoted)
                src = " ".join([sec_text.get(s, "") for s in secs] + [rows.get(c, "") for c in ids]) if (secs or ids) \
                    else f_all + " " + c_all
                where = "its cited sources " + ", ".join([f"s{s}" for s in secs] + ids + [f"quoted {k}" for k in qkeys]) \
                    if (secs or ids or qkeys) else "FINDINGS or CLAIMS"
            src_counts = set(counts(" ".join(src.split())))
            line_counts = counts(" ".join(text.split()))
            for k, n in line_counts:
                n_numbers += 1
                if (k, n) not in src_counts:
                    fails.append(f"{name}:{i}: the count {k} of {n} is not in {where}")
            checked = [(sg, x) for sg, x in signed_numbers(text) if x not in ALLOW]
            tiers = [] if design else [t for t in (merged(*[tokens(rows.get(c, "")) for c in ids]),
                                                   merged(*[tokens(sec_text.get(s, "")) for s in secs])) if t]
            for sg, x in checked:
                n_numbers += 1
                # rule 6: the MAGNITUDE entries naming this occurrence (unsigned, its file, its anchor in this sentence)
                # decide it before the strict match: a valid one is an allowlist hit; an invalid one is stale, and the
                # occurrence goes on to the strict match
                keys = [k for k in MAGNITUDE if not sg and k[0] == name and k[2] == x and k[1] in text]
                decided = False
                for k in keys:
                    e, occ = MAGNITUDE[k], mag[k]["occ"]
                    why = ("it names the same occurrence as another entry" if len(keys) > 1 else
                           f"it names {len(occ)} occurrences (lines {', '.join(map(str, occ))}), not one"
                           if len(occ) != 1 else
                           f"its sign word {e['sign_word']!r} is absent from its sentence"
                           if not has_word(text, e["sign_word"]) else
                           pin_problem(e.get("pin") or {}, x, sec_text, secs))
                    if why is None:
                        n_magnitude += 1
                        mag[k]["hit"] += 1
                        decided = True
                    elif mag[k]["stale"] is None:
                        mag[k]["stale"] = why
                if decided:
                    continue
                if x in pool and compatible(sg, pool[x]):
                    continue
                status, src_nums = rounded_match(x, tiers, sg)
                if status == "ok":
                    n_rounded += 1
                    continue
                if status == "ambiguous":
                    fails.append(f"{name}:{i}: {sg}{x} is ambiguous: {', '.join(src_nums)} in {where} all round to it")
                elif status == "few":
                    fails.append(f"{name}:{i}: {sg}{x} is not in {where}, and has too few significant digits to match "
                                 f"{src_nums[0]} by rounding")
                else:
                    other = [x] if x in pool else rounded_match(x, tiers, "", magnitude=True)[1]  # its magnitude
                    if other:
                        srcs = written(pool, other) if x in pool else sorted(
                            {v for t in tiers for v in written(t, other)})
                        if sg:
                            fails.append(f"{name}:{i}: sign mismatch: the paper writes {sg}{x}, {where} hold "
                                         f"{', '.join(srcs)}")
                        else:
                            fails.append(f"{name}:{i}: sign mismatch: the paper writes {x} unsigned, which matches only "
                                         f"a non-negative source number (rule 6), and {where} hold {', '.join(srcs)}")
                    else:
                        fails.append(f"{name}:{i}: {sg}{x} is not in {where}")
            if (checked or line_counts or RESULT_WORDS.search(text)) and not design:
                n_result += 1
                if not ids and ams and not secs:
                    fails.append(f"{name}:{i}: states a result citing only amendment items ({am_names}); an amendment "
                                 f"item verifies design lines only, a result needs a CLAIMS row: {text.strip()[:70]!r}")
                elif not ids and not qkeys:
                    fails.append(f"{name}:{i}: states a result without a CLAIMS row in its trailing comment: "
                                 f"{text.strip()[:90]!r}")
    # rule 6: every MAGNITUDE entry names exactly one occurrence and decides it (FINDINGS' process note of 2026-12-13)
    paper_dir = os.path.realpath(tex_dir) == os.path.realpath(HERE)
    for k, e in MAGNITUDE.items():
        f, anchor, x = k
        m = mag[k]
        if f not in checked_files and not paper_dir:
            continue  # a test's own directory, without the entry's file
        why = (f"its file {f} is not in paper/tex/" if f not in checked_files else
               f"its anchor {anchor!r} is missing from {f}" if not m["anchor"] else
               f"its number {x} is missing from its anchor's sentence (written unsigned)" if not m["occ"] else
               m["stale"] or (None if m["hit"] else "it decided no occurrence"))
        if why:
            fails.append(f"MAGNITUDE entry ({f}, {anchor!r}, {x}) (line {e['line']}): stale: {why}")
    return {"fails": fails, "n_numbers": n_numbers, "n_rounded": n_rounded, "n_lines": n_lines, "n_result_lines": n_result,
            "n_magnitude": n_magnitude}


def main():
    res = run()
    for f in res["fails"]:
        print("FAIL:", f)
    print(f"paper/tex: {res['n_lines']} lines, {res['n_result_lines']} result lines, {res['n_numbers']} numbers checked "
          f"({res['n_rounded']} by rounding, {res['n_magnitude']} allowlist hits), {len(res['fails'])} failures")
    return 1 if res["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
