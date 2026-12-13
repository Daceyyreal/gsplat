# Both-signs audit, cross-section matches, E13 facts, pinned-entry feasibility (report only, 2026-12-13)

Read-only, at `0bab6285`, by `F:\e11_s2_work\scripts\sign_audit.py`: both checkers imported unchanged, their own number
regexes and comparisons deciding every match (CLAIMS: numeric equality or the source rounded to the printed decimals;
rule 6: the same token, or a more precise source rounding to it). Every matching source of every case (file:line, the
signed token, ~40 characters of context, its kind): `F:\e11_s2_work\audit\both_signs_full.md`. **"Reading" is Claude's
reading; Dace decides.** FINDINGS line numbers are those of `0bab6285` (17 lines below their 2026-12-12 numbers above
section 1, because of `896bda74`).

## 1. Unsigned numbers passing on a non-negative source while an opposite-sign source of the same magnitude also matches

| Checker | Unsigned numbers checked | Both-sign passes | of which accidental (reading) |
|---|---|---|---|
| CLAIMS (`check_claims_numbers`) | 599 | 163: 125 integers 0-10, 21 integers > 10, 15 decimals, 2 exponent parameters | **1: E13's 10.0** |
| paper/tex (rule 6) | 200 | 17: 13 decimals, 4 integers > 10 | 0 |

Of the 163 + 17, the opposite-sign source is an exact token in 45 + 6 and only a rounding match in the rest (an integer
"2" is matched by any -1.5 to -2.49 printed with decimals). Kinds below: [label] a table row label (first cell),
[cell] a table cell, [+] an explicit '+' token, [prose].

### CLAIMS: the 38 that are not integers 0-10

| Row | Number | Passing non-negative source (the one intended, reading) | Opposite-sign match(es) | Reading |
|---|---|---|---|---|
| A1, A2, A4, A5, B1, B3, E8 | 17 | "Amendment 17" mentions (s19, s25, s35, Am17) | -17.21 FINDINGS:4132 [cell], rounding | identifier (the row's "Amendment 17"), no sign |
| A6 | 28 | FINDINGS:4123 "in all 28 processes" [prose] | -28.30 FINDINGS:4133 [cell], rounding | count, non-negative |
| A12 | 16 | "16-probe" / "16 x 16" (s16) | -15.70 FINDINGS:3147 [prose], rounding | count, non-negative |
| A13 | 20 | FINDINGS:4209 "## 20." | -20 FINDINGS:4264 [label]; also +20 FINDINGS:4268 [label][+] | identifier (section 20); the ±20 are s20's per-angle labels (degrees) |
| B1 | 16 | FINDINGS:4097 "the 16 x 16 metric" | -16.09 FINDINGS:4134 [cell], rounding | dimension |
| B5, B6 | 16 | FINDINGS:3685, 3721 "16 x 16" [label] | -16.4 FINDINGS:3608 [cell], rounding | dimension |
| C8 | 11 | "Amendment 11" (s12, FINDINGS:2121 header) | -11.03 FINDINGS:2134 [cell], -11.43 FINDINGS:2142, rounding | identifier |
| D5, E9 | 16 | "Amendment 16" (s16) | -15.70 FINDINGS:3147, rounding | identifier |
| E4 | 19 | FINDINGS:3193 "(Table 19, ..." | -19 FINDINGS:3102 [prose] exact ("features_dc -19 / -7 / -4", a byte delta) | identifier (OGC's Table 19) |
| E4 | 16 | "16-probe" (s16) | -15.70 FINDINGS:3147, rounding | count |
| E15 | 15 | FINDINGS:4426 "15 iterations" | -15.0 FINDINGS:4315 [cell] exact (bonsai's `features_rest`) | count |
| G1 | 19 | "Amendment 19 b" (s23) | -18.76 FINDINGS:4855 [cell], rounding | identifier |
| G8 | 12 | FINDINGS:4972 "in all 12 part (a) processes" | -12.16 FINDINGS:4856, -11.93 FINDINGS:4860 [cell], rounding | count |
| B5 | 0.0013 | FINDINGS:3724 +0.0013 [cell][+] (chain table: `ogc` - `lad_all`, E4q); also FINDINGS:3748 "recover all but 0.0013 dB" [prose] | -0.0013 FINDINGS:3556 [prose] ("The difference is -0.0013 dB (train)", `lad_all` - `ogc`), 3525, 3534 [cell], 3570 | one gap in two sign conventions; "within" states its magnitude; legitimate |
| B5 | 0.0009 | FINDINGS:3748 "0.0009 dB (treehill)" [prose] | -0.0009 FINDINGS:3556 [prose], 3534 [cell] | the treehill gap's magnitude ("within"); legitimate |
| C3 | 0.5 | FINDINGS:1106 "Calibrated (within 0.5-2x)" [label], 1308 | -0.5331 FINDINGS:1224 [cell], rounding | band end, non-negative |
| D6 | 14.42 | FINDINGS:3597 "with 14.42% fewer bytes" [prose] | -14.42 FINDINGS:3590, 3607 [cell], 3754 [prose] (the BD-rate) | the BD-rate -14.42% restated with "fewer"; legitimate |
| D6 | 0.0007 | FINDINGS:3722 +0.0007 [cell][+] (chain table: "the floor", `gnvq_cv` - `gnvq_rho0`, E4p) | -0.0007 FINDINGS:3522, 3527 [cell] (other levers' treehill `D_s`) | positive; the explicit '+' cell is the intended source |
| E3 | 0.020 | FINDINGS:2604 "to within 0.020 dB in PSNR" [prose] | -0.020 FINDINGS:2534 [prose] ("- -0.020 dB PSNR", the difference) | magnitude of a negative difference ("within"); legitimate |
| E11 | 24.9 | FINDINGS:4155 "Note 4's 16.0-24.9 h" | -24.92 FINDINGS:4135 [cell], rounding | hours, non-negative |
| **E13** | **10.0** | **only +10 FINDINGS:4267 [label][+]: the angle label "+10" (degrees) of s20's per-angle fidelity table** | -10.0 FINDINGS:4321 [cell] (playroom, `features_rest` after / before), -10.0 FINDINGS:4328 [prose] ("(-25.9% to -10.0%)"), -10 FINDINGS:4265 [label] | **intended source negative (4321, 4328); "smaller" carries the sign; accidental pass** |
| E14 | 0.007 | FINDINGS:4370 "playroom \| 0.007 (-0.009 to +0.040)" [cell], 4373 [prose] | -0.0069 FINDINGS:4369 [cell], rounding | positive; legitimate (+0.0070 FINDINGS:4399 is bonsai in another table) |
| E20 | 1.0 | FINDINGS:5939 "τ = 1.0%" (and 5943, 5984) | -1 FINDINGS:5966, 5967 [prose] ("j = -1"), numeric equality 1.0 = 1 | tolerance, positive; matched by "1" tokens too |
| F8 | 0.3 | FINDINGS:4694 "at j = -1 0.3% to 7.9% fewer" [prose] | -0.31 FINDINGS:4701 [prose] (`c3dgs`'s `.npz`), rounding | restated with "fewer"; legitimate |
| G4 | 0.001 | FINDINGS:4938 "below 0.001 dB", 5006 "within 0.001 dB" | -0.0010 FINDINGS:4968 [prose] (a range end) | tolerance, positive |
| G6 | 0.1 | FINDINGS:4847, 4853, 4855 "overlap < 0.1 dB" | six table values, rounding | threshold, positive |
| H1, H2 | 0.07 | FINDINGS:5328, 5330, 5334 "δ = 0.07 dB" | -0.065458844 FINDINGS:5272 [cell], rounding | δ, positive |
| B7 | 1e-3 | FINDINGS:3446, 3753 "`lam_cv` is 1e-3" (3441 header) | -0.001 FINDINGS:3645, 3647, -0.0010 3534 [cell] (dB values, equal by value) | parameter, positive |
| C5 | 1e-2 | FINDINGS:1599 "ridge eps = 1e-2" | -0.01 FINDINGS:1741 [cell] ("-0.01%") | parameter, positive |

### CLAIMS: the 125 integers 0-10 (reading, as one class)

Counts ("7 of 7", "n = 7"), indices (j = 0, seed 0, process 1), criteria, amendment, note and item numbers
("criteria 1-3", "Amendment 7 a", "Note 1"), multipliers ("2 x `SE_noise`") and the threshold 0 ("below 0",
"equivalent to 0"): non-negative by nature, none a signed quantity (the checker's own docstring: they pass trivially and
this check says little about them). Their opposite-sign matches are "-1" (j = -1) and the like, or roundings. Each,
with every source, in `both_signs_full.md`.

### paper/tex: all 17

| tex line | Number | Passing source (intended, reading) | Opposite-sign match(es) | Reading |
|---|---|---|---|---|
| abstract.tex:7, sec1_introduction.tex:16 and :24, sec4_dissection.tex:69, sec5_3_e7results.tex:7 | 0.07 | s26 "δ = 0.07 dB" (FINDINGS:5328, 5330, 5334) and H1/H2's "±0.07" | -0.065458844 FINDINGS:5272 [cell], rounding | δ, positive |
| appendix.tex:13 | 17, 20 | "Amendment 17", "Amendment 20" mentions | -17.21 FINDINGS:4132, -19.93 FINDINGS:4137 [cell], rounding | identifiers ("Amendments 17--20") |
| sec2_setup.tex:10 | 0.020 | FINDINGS:2604 "to within 0.020 dB", E3 | -0.020 FINDINGS:2534 [prose] | as CLAIMS E3; legitimate |
| sec2_setup.tex:47 | 0.007 | FINDINGS:4370 (playroom 0.007), 4373, E14 | -0.0069 FINDINGS:4369, rounding | as CLAIMS E14; legitimate |
| sec2_setup.tex:56, sec4_dissection.tex:57 | 14.42 | FINDINGS:3597 "14.42% fewer bytes", D6 | -14.42 FINDINGS:3590, 3607, 3754 | as CLAIMS D6; legitimate |
| sec3_replication.tex:17 | 14 | FINDINGS:4073, 4088 "the 14 values" | -14.23 FINDINGS:4136, rounding | count |
| sec3_replication.tex:39 | 12 | FINDINGS:4972 "all 12 part (a) processes" | -12.16, -11.93, rounding | count (its exact "12" matches also include "6e-12" exponents) |
| sec4_dissection.tex:55 | 0.0013, 0.0009 | FINDINGS:3748 "recover all but 0.0013 dB (train) and 0.0009 dB", B5 | -0.0013, -0.0009 FINDINGS:3556 etc. | as CLAIMS B5; legitimate |
| sec4_dissection.tex:57 | 0.0007 | FINDINGS:3722 +0.0007 [cell][+] ("the floor"), D6 | -0.0007 FINDINGS:3522, 3527 | as CLAIMS D6; legitimate |
| sec5_finetuning.tex:55 | 0.3 | FINDINGS:4694 "0.3% to 7.9% fewer", F8 | -0.31 FINDINGS:4701, rounding | as CLAIMS F8; legitimate |

## 2. CLAIMS numbers whose only matching sources lie outside the row's cited FINDINGS sections

The checker reads only what a row cites (its sections whole, the summary, PREREG amendments), so no match can come from
an uncited section. 6 numbers pass only on a cited non-section source:

| Row | Number | Only matching source(s) | Reading |
|---|---|---|---|
| A12 | 17 | PREREG Amendment 17's blocks: 83 sources (75 exact "17" from PREREG_GN.md:2509 on, 8 roundings such as 16.73) | identifier: the row's own "Amendment 17 b" |
| C1 | -0.10 | FINDINGS:13 "**-0.10%** mean size" (the summary) [prose] | intended, negative, correctly cited (summary "Run 5") |
| D1 | 7 | PREREG Amendment 7 (PREREG_GN.md:575, 767, 769, ...) | identifier: "Amendment 7 a" |
| E8 | 16.39 | PREREG_GN.md:3224, 3232 [cell], 3249 (Amendment 17 Note 3, treehill's npz2ply) | intended, positive, correctly cited ("Amendment 17 Notes 1 and 3") |
| E12 | 18 | PREREG Amendment 18 (PREREG_GN.md:2746, ...) | identifier: "Amendment 18 c" |
| E12 | 1 | PREREG Amendment 18 ("attempt 1", "note 1") | identifier: the row's "§1" of `kaggle/RELATED_WORK_OGC.md` |

## 3. E13

- Row, verbatim: `paper/CLAIMS.md:119` (quoted in the session's report).
- Range ends: "25.9" and "10.0", both unsigned in "compresses 25.9% to 10.0% smaller".
- The +10 label: `kaggle/FINDINGS.md:4267`, `| +10 | +2.998 / +2.617 | +1.657 / +1.420 | +0.215 / +0.167 | +1.126 / +1.030 |`,
  a row label of "Fidelity to the uncompressed model per angle" (column "Angle (degrees)"; rows -40 ... +40;
  -10 at 4265).
- The intended negative value: `kaggle/FINDINGS.md:4321` `| playroom | -10.0% | ...` (`features_rest` bytes after /
  before fine-tuning) and `kaggle/FINDINGS.md:4328` "(-25.9% to -10.0%)"; 25.9's: 4316 (counter) and 4328. (The
  summary's FINDINGS:131 also prints both, but E13 does not cite the summary.)
- Does "an entry that isn't needed fails" block an entry for 10.0? **Yes:** `bench/gn/test_gn.py:4126`, `assert names
  and not cn.matches("", tok, pool) and cn.matches("", tok, pool, magnitude=True)`: the strict match through FINDINGS:4267
  makes `cn.matches("", "10.0", pool)` true (CLAIMS compares numerically, 10.0 = 10).

## 4. Pinned entries (design under consideration, not adopted; nothing changed)

| Entry | Pin (file, anchor, signed value) | Unambiguous? |
|---|---|---|
| CLAIMS E13 25.9 | `kaggle/FINDINGS.md` (s20, cited), anchor "compresses smaller after fine-tuning** (", -25.9 (line 4328) | yes: the anchor occurs once in FINDINGS and -25.9 once on its line. By value alone no (two -25.9 in s20: 4316, 4328); "\| counter \|" no (10 rows in s20) |
| (E13 10.0, if added) | same anchor, -10.0 (line 4328) | yes |
| tex sec4_dissection.tex:66, 10.68 | `kaggle/FINDINGS.md` (s22 e, cited), anchor "**The `.npz`:** `ogc_gram`", -10.68 (line 4701) | yes: anchor once in FINDINGS, -10.68 once in s22; alternative `paper/CLAIMS.md` F9 (line 166), anchor "`.npz` shrinks (", also unique |
| tex sec4_dissection.tex:66, 0.63 | same anchor, -0.63 (line 4701) | yes: -0.63 once in s22 (FINDINGS:3329's -0.6338 is another token, in s16); F9 as above |

What would change (not changed):
- `bench/gn/check_claims_numbers.py`: the docstring's sign paragraph (lines 15-22; "only an entry that needs it stays",
  line 20); `MAGNITUDE` (lines 55-58) gains per entry its pinned source and sign word (and an occurrence key if a row
  holds the number twice); a helper to find the pin in the row's cited text (anchor on one line, the signed value on
  it, negative, magnitude equal) and to check the sign word in the row and one occurrence; `run()` (lines 154-171),
  line 168's `magnitude=not sign and (rid, val) in MAGNITUDE` becomes the pin's verdict, plus entry failures. `matches()`
  (lines 117-136) unchanged. An entry would have to decide before the strict match, or E13's 10.0 would still pass
  through FINDINGS:4267.
- `paper/tex/check_tex.py`: the docstring's `MAGNITUDE` paragraph (lines 53-61, "not needed" in lines 58-59);
  `MAGNITUDE` (lines 197-207) gains the pin; `run()`: the record's `not_needed` (line 360) and its two settings after a
  strict pass (lines 436-444) go; the magnitude branch (lines 446-455) accepts on the pin, not on any negative cited
  source; the entry checks (lines 481-503): the two "matches nothing" reasons (lines 496-498) become pin failures
  (missing, not negative, magnitude differs, outside the cited sources).
- Tests encoding "not needed": `bench/gn/test_gn.py:4122-4126` (CLAIMS: "each entry used ..., and is needed", the
  assertion at 4126; the docstring at 4104-4106 says "every entry used and needed"); `bench/gn/test_gn.py:11486-11488`
  (rule 6 case h: "it matches nothing: a non-negative source number already verifies the occurrence (it is not
  needed)"), and 11489-11491 ("no cited source number of either sign", which a pin would restate). 4127-4132 (E13's
  25.9 fails without its entry) stays true.
