# The both-signs and cross-section audit of the number checks (records, 2026-12-13)

**Records of a completed, report-only audit**, kept as evidence (Dace's step 1, 2026-12-13). The audit changed no file;
its readings were Claude's, for Dace's decision. Each file below is a byte-for-byte copy of its original.

**What was audited.** The two checks that compare a document's numbers with the sources it cites:
`bench/gn/check_claims_numbers.py` (the rows of `paper/CLAIMS.md`, groups A-H) and `paper/tex/check_tex.py` rule 6 (the
cited lines of `paper/tex/`). For each: (1) every unsigned number that passes on a non-negative source while a source of
the same magnitude and the opposite sign also matches, with a reading of whether the pass is accidental; for CLAIMS
also (2) every number whose only matching sources lie outside the row's cited FINDINGS sections (in a cited summary or
PREREG amendment). `audit_readings.md` adds E13's facts and whether per-occurrence pinned entries would be unambiguous
(a design then under consideration, not adopted at the time).

**The heads it ran on.** Read-only at `0bab6285` (`bench/gn-vq`), with both checkers as committed there
(`check_claims_numbers.py` as of `0283b514`, `check_tex.py` as of `387bbb84`), imported unchanged, so that their own
number patterns and comparisons decided every match. FINDINGS line numbers in both files are those of `0bab6285`.

**Totals.**

| Check | Unsigned numbers checked | Both-sign passes | Accidental (reading) |
|---|---|---|---|
| CLAIMS (`check_claims_numbers`) | 599 | 163 | 1: E13's 10.0, whose only passing source was the "+10" angle label of section 20's per-angle fidelity table (`FINDINGS.md:4267`); its intended source is negative (4321, 4328) |
| paper (`check_tex` rule 6) | 200 | 17 | 0 |

CLAIMS numbers passing only on a cited non-section source (the summary or an amendment): 6, all legitimate.

| File | Original path | Bytes | sha256 | Role |
|---|---|---|---|---|
| `audit_readings.md` | `F:\e11_s2_work\audit\audit_readings.md` | 13,331 | `2e6da1b5f80565ff6878f16eb50b2e53ce54dee64e5272daa549265cc83a1069` | the report: the totals, each case's reading, E13's facts, the pinned-entry feasibility |
| `both_signs_full.md` | `F:\e11_s2_work\audit\both_signs_full.md` | 2,870,344 | `91ec8e81462c04e0131ccdacdbe7c64ef99f4f76a42985a04687f9f72f96c1dd` | every matching source of every case (163 + 17 + 6): file:line, the signed token, about 40 characters of context, its kind |

Generated outside the repository by `F:\e11_s2_work\scripts\sign_audit.py` (sha256
`2d4f9a4e999792bae19d6fccba42c0075460f81704a914fdceeb7cf9519c0161`; it writes one JSON) and `sign_audit_report.py`
(sha256 `29940e6cfd61a1cad5170c277209be873376c064c510ba9fbefaf5a0641e9f2e`; that JSON as `both_signs_full.md`); neither
script is committed. `audit_readings.md` was written from their output.

**Not checkers and not gate tests:** nothing imports or reads them. Stored byte for byte (`audits/** -text`,
`.gitattributes`).
