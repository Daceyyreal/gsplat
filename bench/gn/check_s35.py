"""FINDINGS section 35: E29's break-even (post hoc, report only; declared at ``b3ba1253``). Renders, from the committed
output only (``kaggle/e29_breakeven/e29_breakeven.json``, ``774b9f19``), the section's results block at the precision
``e29_breakeven.md`` prints, and checks it:

- both output files against their sha256 at ``774b9f19``;
- the block in FINDINGS equals ``render()`` (whitespace aside), so no value in it is typed by hand;
- every number in the block occurs in ``e29_breakeven.md``, except the ones ``render()`` derives (the 4-decimal roundings
  of a break-even, the count of agreeing reproduction rows), each recomputed here from the JSON, and the labels in
  ``LABELS`` (section numbers, the rounding place);
- the rule's reading per decision follows section 35's dated note (``d876010f``): "rule not applicable" for every
  fine-tuned decision (the fine-tuned pooled proxy^2 is not positive), "not below" or "below" for the unfine-tuned ones
  from the output's own comparison.

    .venv/Scripts/python.exe bench/gn/check_s35.py [--print]
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

FINDINGS = os.path.join(REPO, "kaggle", "FINDINGS.md")
OUT = os.path.join(REPO, "kaggle", "e29_breakeven")
JSON_PATH = os.path.join(OUT, "e29_breakeven.json")
MD_PATH = os.path.join(OUT, "e29_breakeven.md")
SHA = {"e29_breakeven.json": "284dd551", "e29_breakeven.md": "c669c6d9"}  # prefixes, as committed at 774b9f19
SHA_END = {"e29_breakeven.json": "6f2dba", "e29_breakeven.md": "e839cc"}
HEAD = "### Results (from the committed output; transcribed by `bench/gn/check_s35.py`, no value typed by hand)"
END = "### Dated note (2026-12-05; Dace's decision on the rule's reading; no new value)"
NUM = re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![\w.])")
# labels, not values: the sections the reproduction row names, and the rounding place of the 4-decimal column
LABELS = {"21", "22", "25", "26", "4"}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load():
    return json.load(open(JSON_PATH, encoding="utf-8"))


def f9(x):
    return "-" if x is None else f"{x:.9f}"


def reading(d):
    """The 2 x proxy rule's reading for one decision, as section 35's dated note records it."""
    if d["pipeline"] == "fine-tuned":
        return "rule not applicable"
    return "below" if d["below_rule"] else "not below"


def render(O):
    """The results block (Markdown) and the set of tokens it derives rather than copies."""
    derived = set()
    rep = O["reproduction"]
    n_ok = sum(1 for r in rep if r["ok"])
    derived |= {str(n_ok), str(len(rep))}
    m = O["matching_proxy"]
    L = [HEAD, "",
         "Written by `check_s35.py`'s `render()` from `kaggle/e29_breakeven/e29_breakeven.json` (`774b9f19`) at the "
         "precision `e29_breakeven.md` prints; `check_s35.py` re-renders it and checks every number against that output. "
         "The heading's \"no value below is computed yet\" describes the declaration (`b3ba1253`); the dated note below "
         "(`d876010f`) fixes how the rule reads. Post hoc, report only: nothing here changes a registered verdict.",
         "",
         f"**Reproduction at sigma_O = 0:** {n_ok} of {len(rep)} rows of the output's reproduction table agree "
         "(every registered value the script uses: sections 21, 22 a, 25 and 26).",
         "",
         "**Break-even sigma_O\\* per decision** (dB; sigma_O\\* by bisection, the closed form beside it where one "
         "exists; the 4-decimal column rounds the bisection value; the rule's reading per section 35's dated note):",
         "",
         "| Decision | Pipeline | k | Standard error | At sigma_O = 0 | sigma_O* | 4 decimals | Closed form | "
         "Matching pooled proxy | sigma_O* / proxy | The rule's reading |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in O["decisions"]:
        at0 = " / ".join(d["at_0"]) if isinstance(d["at_0"], list) else ("holds" if d["at_0"] else "fails")
        ratio = "-" if d["ratio"] is None else f"{d['ratio']:.3f}"
        r4 = f"{d['sigma_star']:.4f}"
        derived.add(r4)
        L.append(f"| {d['decision']} | {d['pipeline']} | {d['k']} | {d['se_form']} | {at0} | {f9(d['sigma_star'])} | "
                 f"{r4} | {f9(d['closed_form'])} | {f9(d['matching_proxy'])} | {ratio} | {reading(d)} |")
    c = O["component"]
    c4 = f"{c['sigma_star']:.4f}"
    derived.add(c4)
    L += ["", f"**Δ_refit's flip point:** {c['decision']}: at sigma_O = 0 it {'holds' if c['at_0'] else 'fails'}, and "
              f"it would fail at sigma_O\\* {f9(c['sigma_star'])} dB ({c4} to 4 decimals). More noise cannot pass the "
              "failed count, so this cannot change Δ_refit's outcome by itself: it can only reinforce \"not superior\".",
          ""]
    L += ["**The proxy** (C3DGS row's j = 0 pair variance minus the OGC row's, dB^2; the proxy in dB, 0 where proxy^2 "
          "<= 0; the sign of each proxy^2 beside):", ""]
    for pipe, groups in O["proxy"].items():
        for g, t in groups.items():
            p = t["pooled"]
            sign = "-" if p["proxy2"] < 0 else "+"
            if "per_scene" not in t:
                L += [f"- {pipe}, {g}, pooled over {p['n_pairs']} scene pairs: mean C3DGS row pair variance "
                      f"{p['mean_c_pair_var']:.3e}, mean OGC row pair variance {p['mean_o_pair_var']:.3e}, proxy^2 "
                      f"{p['proxy2']:+.3e} (sign {sign}), proxy {p['proxy']:.6f} dB.", ""]
                continue
            L += [f"*{pipe}: {g}*", "", "| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | "
                  "Sign of proxy^2 | proxy |", "|---|---|---|---|---|---|"]
            for s, v in t["per_scene"].items():
                L.append(f"| {s} | {v['c_pair_var']:.3e} | {v['o_pair_var']:.3e} | {v['proxy2']:+.3e} | "
                         f"{'-' if v['proxy2'] < 0 else '+'} | {v['proxy']:.6f} |")
            L += [f"| pooled ({p['n_pairs']} scene pairs) | {p['mean_c_pair_var']:.3e} | {p['mean_o_pair_var']:.3e} | "
                  f"{p['proxy2']:+.3e} | {sign} | {p['proxy']:.6f} |", ""]
    L += [f"Matching pooled proxies: unfine-tuned (E5 and E10) {m['unfine-tuned']:.6f} dB; fine-tuned (E6 part (b)) "
          f"{m['fine-tuned']:.6f} dB, reported as 0 because its proxy^2 is not positive, so the rule does not apply to "
          "the fine-tuned decisions (dated note a).", ""]
    L += ["**Count distances** (descriptive: each scene's value in units of its decision's `SD_pool`, and of "
          "sqrt(`SD_pool`^2 + k x proxy^2) with the matching pooled proxy; on the fine-tuned decisions that proxy is the "
          "0 above, so the two columns agree):", ""]
    for tag, cnt in O["counts"].items():
        if tag == "E6 P_FT leave-one-out":
            L += [f"*{tag}* (each case's own `SD_pool`; proxy {m['fine-tuned']:.6f} dB, k = 1)", "",
                  "| Left out | SD_pool | Positive | Needed | Smallest positive scene | its value / SD_pool | "
                  "with the proxy |", "|---|---|---|---|---|---|---|"]
            for left, cc in cnt.items():
                pos = {s: v for s, v in cc["per_scene"].items() if round(v["value"], 9) > 0}
                s_min = min(pos, key=lambda s: pos[s]["value"]) if pos else None
                L.append(f"| {left} | {cc['SD_pool']:.9f} | {cc['n_positive']} | {cc['needed']} | {s_min or '-'} | "
                         + (f"{pos[s_min]['in_SD_pool']:.3f} | {pos[s_min]['in_SD_pool_with_proxy']:.3f} |" if s_min
                            else "- | - |"))
            L.append("")
            continue
        head = (f"Scenes with Δ_bar's sign ({'+' if cnt['sign'] > 0 else '-'}): {cnt['n_sign']} of "
                f"{len(cnt['per_scene'])}, {cnt['needed']} needed" if "sign" in cnt else
                f"Positive: {cnt['n_positive']} of {len(cnt['per_scene'])}, {cnt['needed']} needed")
        L += [f"*{tag}* (`SD_pool` {cnt['SD_pool']:.9f}; proxy {cnt['proxy']:.6f} dB; k = {cnt['k']}). {head}.", "",
              "| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |", "|---|---|---|---|"]
        for s, v in cnt["per_scene"].items():
            L.append(f"| {s} | {v['value']:+.9f} | {v['in_SD_pool']:+.3f} | {v['in_SD_pool_with_proxy']:+.3f} |")
        L.append("")
    L += ["**The rule's readings as the output computed them** (the declaration's three; on the fine-tuned decisions each "
          "compares against the proxy reported as 0, and section 35's dated note records them as \"rule not "
          "applicable\"):", ""]
    for name, r in O["rule"]["readings"].items():
        ratio = "-" if r["ratio"] is None else f"{r['ratio']:.3f}"
        L.append(f"- {name}: {r['decision']} ({r['se_form']}), sigma_O\\* {r['sigma_star']:.9f} dB against 2 x proxy "
                 f"{r['twice_proxy']:.9f} dB (ratio {ratio}): {'below' if r['drafted'] else 'not below'}.")
    L += ["", f"The output's outcome line, \"{O['rule']['outcome']}\", is read through the dated note: \"not below\" on "
              "E5's decisions, \"rule not applicable\" on E6's and E7's.", ""]
    return "\n".join(L), derived


def _norm(s):
    return re.sub(r"\s+", " ", s).strip()


def tokens(text):
    text = re.sub(r"`[^`]*`", " ", text)  # code spans: paths, hashes
    text = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)  # dates
    return NUM.findall(text)


def block(txt):
    s = txt.index("## 35. E29's break-even")
    a = txt.index(HEAD, s)
    b = txt.index(END, a)
    return txt[a:b]


def run():
    fails = []
    for name, pre in SHA.items():
        h = sha256(os.path.join(OUT, name))
        if not (h.startswith(pre) and h.endswith(SHA_END[name])):
            fails.append(f"{name}: sha256 {h} is not the one committed at 774b9f19")
    O = load()
    text, derived = render(O)
    md = open(MD_PATH, encoding="utf-8").read()
    md_tokens = set(tokens(md))
    txt = open(FINDINGS, encoding="utf-8").read().replace("\r\n", "\n")
    try:
        got = block(txt)
    except ValueError:
        return {"fails": ["the results block is not in section 35"], "n_numbers": 0}
    if _norm(got) != _norm(text):
        fails.append("the block in FINDINGS differs from render()")
    toks = tokens(text)
    for t in toks:
        if t in md_tokens or t.lstrip("+-") in {x.lstrip("+-") for x in md_tokens}:
            continue
        if t in derived or t in LABELS:
            continue
        fails.append(f"not in e29_breakeven.md and not derived: {t}")
    # the readings: fine-tuned decisions are "rule not applicable"; unfine-tuned follow the output's comparison
    for d in O["decisions"]:
        if d["pipeline"] == "fine-tuned" and reading(d) != "rule not applicable":
            fails.append(f"{d['decision']}: fine-tuned, but read as {reading(d)}")
        if d["pipeline"] == "unfine-tuned" and reading(d) != ("below" if d["sigma_star"] < 2 * d["matching_proxy"]
                                                               else "not below"):
            fails.append(f"{d['decision']}: reading disagrees with sigma_O* against 2 x proxy")
    if O["proxy"]["fine-tuned"]["E6 part (b)"]["pooled"]["proxy2"] >= 0:
        fails.append("the fine-tuned pooled proxy^2 is not negative: the dated note's premise fails")
    return {"fails": fails, "n_numbers": len(toks), "text": text}


def main() -> int:
    if "--print" in sys.argv:
        print(render(load())[0])
        return 0
    res = run()
    for f in res["fails"]:
        print("FAIL", f)
    print(f"FINDINGS section 35: {res['n_numbers']} numbers in the results block, {len(res['fails'])} failures")
    return 1 if res["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
