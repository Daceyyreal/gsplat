"""paper/CLAIMS.md's numbers against the sources each row cites (sign-aware); the gate test is
``test_claims_numbers_in_their_cited_sources`` in ``bench/gn/test_gn.py``.

Made from the report-only audit of 2026-12-05 (``audits/claims_numbers_20261205/claims_audit.py``), with three changes:
the match is on whole numbers with their sign, not substrings; a row's citations of the FINDINGS summary and of PREREG
amendments and notes are read as sources; and a number may be the cited value rounded to the decimals CLAIMS prints.

For every row of groups A-H, every number in the row (code spans, ISO dates and ``file:line`` pointers removed) must
appear in a source the row cites:

- ``s<N>`` (``s22 a``, ``s26 "..."``): FINDINGS section N, whole;
- ``summary``: FINDINGS' text before section 1;
- ``Amendment <N>`` (with items or notes, ``Amendment 17 Notes 1 and 3``, ``Amendment 20 f``) or ``Am<N>``: every
  heading block of ``kaggle/PREREG_GN.md`` whose heading names Amendment N, with its notes.

A number matches a source number when it is equal, or when the source number rounded (half up or half even) to the
decimals the CLAIMS number prints is equal. **Signs:** a number CLAIMS writes with ``-`` matches only a negative source
number, and one written with ``+`` or unsigned only a non-negative one (from 2026-12-11, Dace: an unsigned number had
matched either sign, so a dropped minus passed). ``MAGNITUDE``, for an unsigned number whose sign the row's words
carry, is empty from 2026-12-13 (FINDINGS' process note of that date): its one entry, E13's 25.9, went when E13 was
written with signed values, and the gate test keeps it empty; any future entry needs per-occurrence pinned support
first, declared in a dated note. Thousands separators are ignored; a trailing ``%`` or ``x`` is not part of the number.

Small integers pass trivially (nearly every section holds 0-10), so for them this check says little: counts ("6 of 7",
"5 needed") are verified by the section checkers (``check_s##.py``), not here. Identifiers that are not values (a
version, a PR number, an amendment or section number written without its citation form) are in ``ALLOW``, one reason
each, and only those the row's citations cannot verify: on 2026-12-10 E12's 18 and 1 and C2's 1063, which their rows'
citations already verify, were removed, and the gate test keeps it so.
"""

from __future__ import annotations

import decimal
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CLAIMS = os.path.join(REPO, "paper", "CLAIMS.md")
FINDINGS = os.path.join(REPO, "kaggle", "FINDINGS.md")
PREREG = os.path.join(REPO, "kaggle", "PREREG_GN.md")

NUM = re.compile(r"(?<![\w.])([+-]?)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?(?:e[+-]?\d+)?)(?!\w|\.\d)")
STRIP = [
    re.compile(r"`[^`]*`"),  # code spans: paths, commits, names
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # dates
    re.compile(r"\b[\w./-]+\.(?:md|py|json|csv|tex|sh):\d+(?:[-,]\s*\d+)*"),  # file:line pointers
]

# (row, number as CLAIMS writes it): why it is no value to verify
ALLOW = {
    ("E7", "2.10"): "torch's version on Kaggle's T4 image, 2.10.0+cu128 (s14's session table)",
}

# (row, unsigned number as CLAIMS writes it): why the row's words carry its sign, so it may match a negative source.
# Empty from 2026-12-13 (FINDINGS' process note): an entry needs per-occurrence pinned support first, declared in a
# dated note; the gate test keeps it empty
MAGNITUDE = {}


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n")


def findings_parts(text=None):
    text = read(FINDINGS) if text is None else text
    heads = [(m.start(), m.group(1)) for m in re.finditer(r"^## (\d+)\. ", text, re.M)]
    secs = {n: text[a:(heads[i + 1][0] if i + 1 < len(heads) else len(text))] for i, (a, n) in enumerate(heads)}
    return secs, text[:heads[0][0]]


def prereg_amendments(text=None):
    """Amendment number -> the text of every heading block (## or ###) whose heading names it."""
    text = read(PREREG) if text is None else text
    blocks = re.split(r"(?m)^(?=#{2,3} )", text)
    out = {}
    for b in blocks:
        head = b.split("\n", 1)[0]
        for n in set(re.findall(r"Amendment (\d+)\b", head)):
            out[n] = out.get(n, "") + b
    return out


def rows(text=None):
    text = read(CLAIMS) if text is None else text
    group, out = None, []
    for line in text.split("\n"):
        g = re.match(r"^## \(([A-H])\)", line)
        if g:
            group = g.group(1)
            continue
        if line.startswith("## "):
            group = None
        m = re.match(r"^\| ([A-H]\d+) \|(.*)$", line)
        if m and group:
            out.append((m.group(1), m.group(2)))
    return out


def numbers(text):
    for rx in STRIP:
        text = rx.sub(" ", text)
    return [(s, v) for s, v in NUM.findall(text)]


def _dec(v):
    return decimal.Decimal(v.replace(",", ""))


def _places(v):
    v = v.replace(",", "")
    if "e" in v:
        return None
    return len(v.split(".")[1]) if "." in v else 0


def matches(sign, val, pool, magnitude=False):
    """``pool``: (sign, value) pairs of the cited sources. ``-`` matches a negative source number only; ``+`` and
    unsigned a non-negative one only; ``magnitude`` (an unsigned ``MAGNITUDE`` entry) either sign."""
    want = _dec(val)
    places = _places(val)
    for s, v in pool:
        if sign == "-" and s != "-":
            continue
        if sign != "-" and s == "-" and not (magnitude and sign == ""):
            continue
        got = _dec(v)
        if got == want:
            return True
        if places is not None and (_places(v) or 0) > places:
            q = decimal.Decimal(1).scaleb(-places)
            for mode in (decimal.ROUND_HALF_UP, decimal.ROUND_HALF_EVEN):
                if got.quantize(q, rounding=mode) == want:
                    return True
    return False


def cited_text(body, secs, front, amends):
    parts, names = [], []
    for n in sorted(set(re.findall(r"\bs(\d+)\b", body)), key=int):
        if n in secs:
            parts.append(secs[n])
            names.append(f"s{n}")
    if re.search(r"\bsummary\b", body):
        parts.append(front)
        names.append("summary")
    for n in sorted(set(re.findall(r"\b(?:Amendments? |Am)(\d+)\b", body)), key=int):
        if n in amends:
            parts.append(amends[n])
            names.append(f"Am{n}")
    return "\n".join(parts), names


def run(claims_text=None, findings_text=None, prereg_text=None):
    secs, front = findings_parts(findings_text)
    amends = prereg_amendments(prereg_text)
    fails, n = [], 0
    rs = rows(claims_text)
    for rid, body in rs:
        src, names = cited_text(body, secs, front, amends)
        pool = numbers(src)
        for sign, val in dict.fromkeys(numbers(body)):
            n += 1
            if (rid, val) in ALLOW and not sign:
                continue
            if not names:
                fails.append(f"{rid}: {sign}{val}: the row cites no FINDINGS section, summary or amendment")
            elif not matches(sign, val, pool, magnitude=not sign and (rid, val) in MAGNITUDE):
                fails.append(f"{rid}: {sign}{val} is not in its cited sources {', '.join(names)}")
    return {"fails": fails, "n_numbers": n, "n_rows": len(rs)}


if __name__ == "__main__":
    import sys

    res = run()
    for f in res["fails"]:
        print(f)
    print(f"paper/CLAIMS.md: {res['n_rows']} rows, {res['n_numbers']} numbers, {len(res['fails'])} failures")
    sys.exit(1 if res["fails"] else 0)
