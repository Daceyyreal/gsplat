# CLAIMS number audit records (2026-12-05)

**Records of a completed, report-only audit**, kept as evidence (Dace's step 3 of the follow-up after 4c, and step 5 of
the second follow-up, 2026-12-05). It changed no CLAIMS row; Dace decides the fixes and whether
`test_claims_group_h_restates_section_26` gets tightened. **The script is not a checker and not a gate test:** nothing
imports or runs it, no test covers it, and the paths it names (`F:/s35_followup/`, the session's scratch folder, and
`F:/gsplat/`) are outside this folder; it writes its two tables there, never into the repository.

- `claims_audit.py`: for every number in every CLAIMS row of groups A-H (99 rows), the FINDINGS sections where it occurs
  (as the group H test matches: the token, or the token without its sign, as a substring; `front` is the text before
  section 1, the summary), against the sections the row cites (`s##` tokens in the row). Verdicts: "cited", "ACCIDENTAL"
  (only in sections the row does not cite), "ABSENT" (in no section), "no citation" (the row cites no section). It reads
  `bench/gn/check_s21.py`'s number pattern.
- `claims_audit_full.md`: every number, 760 rows: 737 cited, 11 ACCIDENTAL, 9 ABSENT, 3 no citation.
- `claims_audit_flagged.md`: the 20 ACCIDENTAL and ABSENT rows.

The tables are the run at `d965e5ff`. The first run, at `b0de4dcc` (reported in `kaggle/HANDOFF.md`'s entry "Follow-up
steps 1-8 after 4c"), had 732 cited; the five more are CLAIMS H12's standard errors added in `f114ee04`, all cited, and
the flagged table is byte-identical. **A limit of the script:** a row's citation of the summary (`summary "Run 4"`) is not
read as a cited section, so C1's -0.10%, which its cited summary holds, shows as ACCIDENTAL.

Stored byte for byte (`audits/** -text`, `.gitattributes`).
