# Handoff: gsplat `bench/gn-vq`, live state

For a fresh session. This file holds the current state only; results are in `kaggle/FINDINGS.md`. Everything older is in
`kaggle/HANDOFF_ARCHIVE.md`, word for word (split on 2026-12-23): search it by experiment, commit hash or section title,
don't read it through. The history of every experiment, notebook, session and decision before the last three entries
below is there.

## Status

- **Experiments:** E0 to E7 (E4 itself was withdrawn), E10, E11 and R33 are run, analysed and closed. No experiment is
  running or queued. The results are FINDINGS sections 8-36; sections 1-6 are runs 1-5 on `bench/tilequant`.
- **E11** (Amendment 23): section 36 is written (`5ab77075`) and checked (`bench/gn/check_s36.py`, `d3716aa2`). Its rows
  in `paper/CLAIMS.md` are not written.
- **The paper** (`paper/tex/`): the text is drafted; the pre-broadening state is tagged `paper-v1-analysis`
  (`5bf08604`). arXiv package v4 was prepared outside the repository and not submitted.
- **Not registered, not run:** E9 (draft v7, `kaggle/drafts/E9_DL3DV_DRAFT.md`), the fine-tuned OGC-seed check
  (`kaggle/drafts/OGC_SEED_FT_DRAFT.md`) and the other drafts in `kaggle/drafts/`. R34 is shelved.

## Next action

CLAIMS rows for E11 (incl. 23 e 5's disclosure for readings 7, 9, 19, and the post hoc block's label), then the paper
(QUOTES rows for the statistical methods first: Bartlett, Cochran, Satterthwaite, Fisher's z, the chi-square interval's
exactness).

## Standing rules in force

Dace's list of 2026-12-04, with the older rules that still apply; each applies everywhere, every session.

1. **Notes, declarations and amendments are committed alone, before their code** and before any data they govern. A post
   hoc analysis is declared before it is computed.
2. **Amendment numbers are assigned only at commit** into `kaggle/PREREG_GN.md`, never in a draft's file name or title.
3. **No OGC files committed, pushed or bundled.** OGC's code stays outside the repository (`F:\ogc_restore\ogc-3dgs`,
   `F:\ogc_backups\ogc-3dgs-49ccae72.zip`).
4. **The OGC dataset stays private** (the Kaggle dataset "E5p OGC source 49ccae72").
5. **Never quote the OGC author's email**; paraphrase only (the research-use permission and the public licence).
6. **A `paper/QUOTES.md` row comes before any external claim in the paper** (check_tex rule 5).
7. **Values from a run are seen, not judged,** until its bundles are committed and the declared analysis runs through a
   checker.
8. **Dace's readings go to Claude Code to confirm, never straight into docs.**
9. **Don't touch the identity-list files of R33 (pin `1d7ec069`) or E10 (pin `7a72fded`).** The lists: Amendment 21 k and
   Amendment 22 g in `kaggle/PREREG_GN.md`; the archive's "Thirteenth session" and "Fourteenth session" entries.
10. **R33 is always stated with both numbers and the caveat:** S_between 0.112824 against the threshold 0.112844, and GPU
    runs are not bit-reproducible (FINDINGS section 33 and its closing note), never "uninformative" alone.
11. **Push to `fork` only, fast-forward only, after the ancestor check, never while a Kaggle session runs.** Never rewrite
    pushed history; ask before any destructive git operation.
12. **Bundle zips are evidence, not scratch:** after ingest each zip moves to `F:\bundles_archive\`, is re-hashed there,
    and its sha256 is recorded next to the hash in HANDOFF and FINDINGS. Never delete one.
13. **Gate failures:** at most one retry per commit, logged here (test, timestamp, scratch path). A second failure of any
    gate test means stop, don't commit, and report to Dace with the scratch path.
14. **Numbers** come from result files or actual runs, never from estimates. Numbers Dace reported are labelled as such.
15. **No PRs or comments unless Dace asks.** The `gh` CLI is installed and signed in (Dace, 2026-12-23). In this clone its
    default repository is upstream, nerfstudio-project/gsplat, so a bare `gh pr create` would go there.
16. **No Gram-weighted VQ is proposed upstream to gsplat** (OGC's licence is noncommercial). PR #1063 is unaffected.
17. **Work only on the branch the task names;** commit to feature branches on the fork.

## Commits and the gate

- **Every commit goes through `kaggle/gated_commit.py`:** `.venv/Scripts/python.exe kaggle/gated_commit.py <label> -F
  <message file>`, HANDOFF-only commits included. It refuses unstaged or untracked files, runs `kaggle/gate.sh <label>`,
  checks the log and writes the gate line into the message. Every commit runs the full gate.
- **The gate's log** is kept in `F:\pytest_logs`, its scratch in `F:\pytest_tmp` (C: is nearly full). A skipped OGC or
  C3DGS test means its source was not found (`GN_OGC_SRC`, `GN_C3DGS_SRC`).
- **Never pipe a pytest run without `set -o pipefail`;** pytest's own exit code decides.
- **Memory:** a full gate adds up to about 2.9 GB of commit charge. Near the limit (about 20 GiB) Windows grows the
  pagefile on C:, so check both before a gate.

## Local environment

- venv `F:\gsplat\.venv` (CPU torch 2.11, Python 3.13); no local NVIDIA GPU, so GPU work runs on Kaggle (2x T4) and
  Dace starts it; no Kaggle credentials here.
- Working copies can be CRLF (`autocrlf`): normalize line endings when matching strings. Bundles and audits are stored
  byte for byte (`.gitattributes`).
- Bash heredocs with nested quotes break: write scripts to files. Set `PYTHONIOENCODING=utf-8` for console output.
- Edit a notebook's builder (`kaggle/build_*.py`), never its JSON.

## Branches

Clone `F:\gsplat`; `origin` = nerfstudio-project/gsplat (upstream, never pushed to), `fork` = github.com/Daceyyreal/gsplat.

| Branch | Status |
|---|---|
| `bench/gn-vq` | this work, off `bench/tilequant` (`12f912eb`); never goes upstream |
| `bench/tilequant` | runs 1-5, done; the blog post links its FINDINGS, so its numbers stay as they are |
| `feat/png-weighted-kmeans` (`61cd1baf`) | upstream PR [nerfstudio-project/gsplat#1063](https://github.com/nerfstudio-project/gsplat/pull/1063); don't modify it from here |
| `fix/png-empty-tensor` (`d1632e8c`) | upstream PR [nerfstudio-project/gsplat#1061](https://github.com/nerfstudio-project/gsplat/pull/1061); leave alone unless asked |
| `feat/png-tile-quantization` (`3ff67e85`) | the benchmark said no PR; leave alone |

## File map

| File | Role |
|---|---|
| `kaggle/FINDINGS.md` | the results, every number from committed bundles; dated process notes above section 1 |
| `kaggle/PREREG_GN.md` | the pre-registration, Amendments 1-23 and their notes |
| `kaggle/HANDOFF_ARCHIVE.md` | everything moved out of this file |
| `kaggle/gn_*/` | the Kaggle bundles, byte for byte; `kaggle/run2/` to `run5/` for runs 2-5 |
| `kaggle/e11_analysis/`, `kaggle/e29_breakeven/` | committed analysis outputs, hashed by check_s36 and check_s35 |
| `kaggle/drafts/` | drafts, none registered |
| `kaggle/gate.sh`, `kaggle/gated_commit.py` | the gate and the only way to commit |
| `bench/gn/test_gn.py` | the test suite the gate runs |
| `bench/gn/check_s11.py` to `check_s36.py` | re-check FINDINGS sections 11-33, 35 and 36 (none for 34) |
| `bench/gn/check_claims_numbers.py` | the CLAIMS number test |
| `bench/gn/e11.py`, `e11_posthoc.py` | E11's analysis (`e11.py` is frozen: changed only through a dated note) and its post hoc part |
| `paper/CLAIMS.md`, `paper/QUOTES.md` | the claims ledger; the sources of external claims |
| `paper/tex/`, `paper/figs/` | the paper with `check_tex.py`; figures and tables with `check_figs.py` |
| `paper/make_arxiv.py` | builds the arXiv package outside the repository |
| `audits/` | records of past audits, byte for byte |

## Open items

- **For Dace to decide:** E9 section 7 items 1-3; whether to register and run the fine-tuned OGC-seed check.
- **Before any later run of `gn_e7_scene.py`'s process loop** (E9 if it uses it): `save()` right after the writes at
  `:594`/`:596`, note first (FINDINGS' process note of 2026-12-18, item (a)).
- **FINDINGS:** sections 35 and 36 have no entry in its summary or its Sources list.
- **Open gaps for the paper:** CLAIMS gaps 3, 4, 7, 8, 10-13, and what is not interpreted; see the archive's "Open, not
  scheduled (from the paper-readiness audit, 2026-10-20)".
- **Watch for:** the unexplained npz2ply failure (one dry run, 2026-10-10); `test_e3r_hooks_observe_record` failed once on
  2026-12-04 and passed unchanged (scratch kept at `F:\pytest_tmp\flake_e3r_20261204\`).
- **PR #1063's side:** respond to review only when Dace asks. `benchmarks/compression/results/*.csv` still hold the TorchPQ
  numbers; `lint/format-code.sh` and the tests on a CUDA machine have not been run (locally CPU only).
- **For Dace to delete:** the folders the latest entry lists, and `F:\tmp_findings_bak.md`.

## Last three sessions

When a new entry goes in, the oldest one here moves, word for word, to the end of `kaggle/HANDOFF_ARCHIVE.md`.

### E11's analysis ran: the output location declared, `bench/gn/e11.py` on S1 + S2, its output committed (2026-12-19, Dace's go; steps 0-7)

Dace's prompt was the go for `bench/gn/e11.py` on S1 + S2; Dace confirmed that no Kaggle session was running. Every
commit went through `kaggle/gated_commit.py`, each gate passing on its first try (no retry, 0 skipped). No value of the
output is read into FINDINGS, CLAIMS, the paper or this file (standing rule 7); Dace reviews it first.

| Commit | What | Gate |
|---|---|---|
| `83255417` | FINDINGS' process notes: the dated note of 2026-12-19, alone. (a) The 2026-12-18 note's item (a): drafted 2026-12-14 (HANDOFF at `baaf465f`), its sentence replaced and committed 2026-12-18 (`97f4b885`). (b) `0a9bd70f` also changed `check_s26.py:484` and `:1032` (`%h --abbrev=8` to `%H` cut to `[:8]`), outputs unchanged. (c) E11's analysis output, declared before the run: `kaggle/e11_analysis/` (`e11_analysis.json`, `e11_run.log`), `-text`; the command; the inputs; Python 3.13.14, scipy 1.17.1, numpy 2.2.5; CRLF stored as written; a section-36 check hashes the committed bytes, or compares parsed JSON if it regenerates; a second run checks byte identity. Its FINDINGS lines are those of `8c61d8f2`, each with a quoted anchor; it adds 17 lines after line 332 | 303 |
| `46c03d30` | `.gitattributes`: `kaggle/e11_analysis/** -text` with Dace's comment; `test_gitattributes_byte_exact_and_lf_files` also asserts `-text` on the two output paths, checked by path, existing or not (committed before the run) | 303 |
| `911980a6` | `kaggle/e11_analysis/e11_analysis.json` and `e11_run.log`, data only; the log added with `git add -f` (`.gitignore:64` ignores `*.log`; `.gitignore` unchanged); after the commit both blobs' sha256 equal the files' (`git ls-files --eol`: `i/crlf w/crlf attr/-text`) | 303 |

- **Step 0 (pre-checks), passed but for one point:** the tree clean; local = fork = `8c61d8f2`; `bench/gn/e11.py`'s only
  commit is `58396544`, blob `3abad257e1719e90dc3df5c5025279ebac9d8382` at it, at HEAD and on disk; the 130 files it
  reads (`kaggle/gn_e11/S1/gn11/`, `80a45eb4`: 5 results, 5 metas, 13 call logs; `S2/gn11/`, `0a255293`: 7, 7, 21;
  `kaggle/e29_breakeven/e29_breakeven.json`, `774b9f19`; `kaggle/gn_e6/S1`-`S3/gn6/gn5_results_*.csv`, last `c8ba01f3`;
  `kaggle/gn_e7/S1`-`S7/gn7/` results, last `c8ba01f3`, and `S8`-`S11`, `64fd4494`, `505c2305`, `ccb7a4f9`, `32758a0e`)
  each equal to its committed blob; `kaggle/gn_e11/manifest.json` not read; no note freezes `check_s26.py` (HANDOFF lists
  it only as exempt from the retired code-identity rule). **Stopped before step 1:** the prompt's command lacked
  e11.py's required positional root (`e11.py:436`, no default); Dace gave the command with `kaggle/gn_e11` and the note's
  wording.
- **Step 3 (the run):** `.venv/Scripts/python.exe bench/gn/e11.py kaggle/gn_e11 --out
  kaggle/e11_analysis/e11_analysis.json`, stdout and stderr to `kaggle/e11_analysis/e11_run.log`: exit 0, wall 1.42 s.
  `e11_analysis.json`: 33,771 bytes, 1,199 CRLF line endings, no final newline, sha256
  `6a16b89fcf35d8c6e3ed1df06cece3475eef73d40fb85bbb88fee954cfa2a1fa`. `e11_run.log`: 101 bytes, one CRLF line, sha256
  `c31e02bab4ffba12f910c7c6346bc8a1689b5852b868daa0d20ffad70c4083ff`. The second run (identical but for `--out`, to
  `C:\Users\Dace\AppData\Local\Temp\claude\s\472401971952\scratchpad\e11_run2\`): exit 0, 1.29 s, the JSON's sha256 the
  same (byte-identical); the logs differ only in the "written to <out>" path.
- **Reported to Dace (chat only, no interpretation):** the JSON's top-level keys and types, and every field Amendment 23
  declares (23 e 1-5, note 1 f.1-f.2, the readings), quoted with their JSON paths; each number quoted was checked to
  occur in the file as written.
- **Step 5:** pushed `8c61d8f2..911980a6` (ancestor check against the live fork head; fast-forward).
- **Memory and C::** checked before each gate; C: stayed at 2.37 GiB or more and the commit charge at or under 19.28 of
  20.20 GB (the watcher stopped nothing).
- **This entry** is committed alone through `gated_commit.py` and pushed after the ancestor check.
- **Next action:** see the top summary.
- **Scratch for Dace to delete:** the second run's folder
  `C:\Users\Dace\AppData\Local\Temp\claude\s\472401971952\scratchpad\e11_run2\`; still there from earlier:
  `D:\verify_20261218\`, `F:\e13_eolclone\`, `F:\e13_dryrun\`, `F:\e11_s2_work\`, `F:\e11_s1_work\`,
  `F:\e11_preflight\`, `F:\pytest_tmp\pytest-of-Dace\`, `F:\pytest_tmp\rule6_dev1` to `rule6_dev3`, the `tmp*` folders in
  `F:\pytest_tmp\`, and the Downloads copies of `E11_bundle_S1.zip` and `E11_bundle_S2.zip` (archived in
  `F:\bundles_archive\`).

### E11's review: the post hoc quantities noted, recorded and committed; section 36 drafted (2026-12-20 to 12-22; Dace's steps 1-6)

Dace confirmed that no Kaggle session was running. Every commit went through `kaggle/gated_commit.py`. No value of E11's
output is written into FINDINGS, CLAIMS, the paper or this file: section 36's text is a draft that Dace reviews first.

**The review (2026-12-20, report only).** Claude Code checked Dace's readings of it, R1-R7 (this review's own
numbering), against the committed output (`911980a6`), computed the heterogeneity quantities (B) and the kitchen session
check (C), and looked for a common-variance assumption in PREREG (D: none stated). Dace's rulings (2026-12-21): R1, R2,
R3 and R7 as confirmed; R4 with the qualification that the leave-one-out cases are six-scene means; R5 as confirmed, but
written as "a different VM (RAM totals differ); the GPU's identity is not recorded beyond model and driver", never "not
the same physical GPU"; R6 with both fixes (OGC's spread is seed to seed with GPU noise included, C3DGS's a same-seed
rerun; `c3dgs_ft_g` exists in E7's bundles but E11 does not run it); C: no session signature in the OGC rows, kitchen's
share read as a property of the scene, as far as the data show. B, C and R4's six-scene sigma_R were computed before any
declaration, against FINDINGS' rule; they go into section 36 disclosed as exactly that, never as declared analyses.

| Commit | What | Gate |
|---|---|---|
| `fd581bdc` | FINDINGS' process notes: the dated note of 2026-12-21, after the fact, alone: the post hoc quantities (1)-(4) computed before declaration. Its FINDINGS lines are those of `b37cc8b2`, each with a quoted anchor; it adds 14 lines after line 349 | 303 |
| `4965085d` | `audits/e11_review_20261220/`: the review's `review.py` and `review_out.txt`, byte-equal to the scratch originals, and a README | 303 |
| `802a8a68` | `bench/gn/e11_posthoc.py` and `test_e11_posthoc_equals_the_reviews_record` | 304 |
| `591950ab` | `kaggle/e11_analysis/e11_posthoc.json`, data only: 23,419 bytes, LF, sha256 `83de6e609b269ee2563c7526038e3cfc4e7dabb90c5b0d1efdb06d0b07e19f2c` | 304 |

- **The note's first gate (2026-12-21) was stopped by the memory watcher** (commit charge 19.05 of 19.82 GB), not by a
  test failure; Dace held the work and freed memory, and the one retry passed on 2026-12-22. The other gates passed on
  their first try. Peak commit charge over the gates of 2026-12-22: 14.41 of 20.02 GiB; C: never below 3.80 GiB.
- **The equality test:** 580 values beside the label. 514 equal the review's record as text at full precision (a float
  by its repr, no tolerance). The record printed the other 66 rounded (42 shares to 4 decimals, 24 six-scene values to
  6), so they are compared at the printed digits, and each is also checked exactly against the same arithmetic on
  `e11_analysis.json`'s per-scene variances. In scratch, changing any one of the 581 values by one ulp or one character
  made the test fail. **Dace has not ruled on this two-tier form;** Claude Code proposed it on 2026-12-21.
- **The output:** run once with the venv python (3.13.14); a second run to a scratch path is byte-identical. The
  script's development runs, before its commit, went to scratch only.
- **Section 36, a draft, not committed:** `C:\Users\Dace\AppData\Local\Temp\claude\s\472401971952\scratchpad\s36_draft\`
  (`s36_draft.md`, and `s36_paths.md`, each number's JSON path), rendered from the two JSONs by `make_s36.py` in
  `s36_stage\` beside it. A temp folder: copy it before cleaning. For Dace to settle:
  - FINDINGS already has a section 36 (`7b566f9c`, "in progress"), so the draft replaces its heading and its opening
    paragraph and keeps the three dated notes, unchanged, below the write-up.
  - 23 e 5's disclosure says "the registered standard error", but readings 7, 9 and 19 are read under `SD_pool` /
    sqrt(n), not the registered form; the draft uses the declared words and says so.
  - 23 e 5 asks for the same disclosure in CLAIMS: part of the CLAIMS step.
- **Pushed:** `b37cc8b2..591950ab` to fork (fast-forward, after the ancestor check).
- **This entry** is committed alone through `gated_commit.py` and pushed after the ancestor check.
- **Next action:** see the top summary.
- **Scratch for Dace to delete** (after the section 36 text is committed, the first one):
  `C:\Users\Dace\AppData\Local\Temp\claude\s\472401971952\scratchpad\` (the draft, the review's originals, `e11_run2\`);
  `F:\pytest_tmp\note_posthoc_20261221_130702\` (the stopped gate's folder); still there from earlier:
  `D:\verify_20261218\`, `F:\e13_eolclone\`, `F:\e13_dryrun\`, `F:\e11_s2_work\`, `F:\e11_s1_work\`,
  `F:\e11_preflight\`, `F:\pytest_tmp\pytest-of-Dace\`, `F:\pytest_tmp\rule6_dev1` to `rule6_dev3`, the `tmp*` folders
  in `F:\pytest_tmp\`, and the Downloads copies of `E11_bundle_S1.zip` and `E11_bundle_S2.zip` (archived in
  `F:\bundles_archive\`).

### Section 36 written, check_s36 (2026-12-22; Dace's steps 1-5 after the draft's review)

Dace confirmed that no Kaggle session was running. Every commit went through `kaggle/gated_commit.py`; the two gates
below passed on their first try (0 skipped).

**Dace's rulings on the draft.** The equality test's handling of the 66 rounded values is accepted (the printed digits
plus an exact recomputation); the open item is closed, and the rule stands in the docstring of
`test_e11_posthoc_equals_the_reviews_record` since `802a8a68`. The draft's four points are accepted: section 36's
heading and opening replaced, the disclosure for readings 7, 9 and 19, the same disclosure due in CLAIMS, and the three
additions. QUOTES rows for Bartlett, Cochran, Satterthwaite, Fisher's z and the chi-square interval's exactness are due
at the paper step.

| Commit | What | Gate |
|---|---|---|
| `5ab77075` | FINDINGS section 36: E11's write-up, alone, with Dace's changes C1-C9; it replaces the "in progress" heading and opening paragraph. The three dated notes and everything before the section are byte-identical to `b70c94d8` | 304 |
| `d3716aa2` | `bench/gn/check_s36.py`, `test_section_36_against_the_committed_outputs`, and `paper/figs/out/app_checkers.csv` and `.tex` with check_s36's row (the appendix lists every checker) | 305 |

- **C3, the timing's dated record:** this file's entry "While E11 S1 runs (2026-12-10)" (`6d44ad85`): `bench/gn/e11.py`
  "was committed before any E11 bundle reached this machine and is **frozen**". Section 36 cites it as
  `kaggle/HANDOFF.md:8010-8011` at `b70c94d8`.
- **C5, D's definition:** 23 e 4 (`kaggle/PREREG_GN.md:5166`), `D_{s,v} = x_{s,G,v} - x_{s,R,v}`. **C7:** Dace's two
  values confirmed.
- **Before the text's commit** every listed number was re-read from its path and matched (355 listed: 326 values, 29
  counts or cited records).
- **check_s36:** 388 numbers (table indexes and counts included) against their paths, 0 failures; 21 planted failures,
  each caught by exactly the items it breaks. It allows a later dated note after the three; a number added to the
  write-up, or moved in it, needs its declared path there too.
- **Not changed, for Dace to know:** neither section 35 nor 36 has an entry in FINDINGS' summary or in its Sources list
  (sections 33 and 34 have both).
- **Memory:** WSL came up during the session, and the commit charge started the gates at about 16 GiB: peaks 18.32 and
  18.57 of 20.02 GiB, C: never below 3.72 GiB. This entry's first gate was stopped by the memory watcher at 19.33 GiB
  (WSL had grown from 2.8 to 3.4 GB), not by a test failure; it was committed on its one retry.
- **Pushed:** `b70c94d8..d3716aa2` to fork (fast-forward, after the ancestor check).
- **This entry** is committed alone through `gated_commit.py` and pushed after the ancestor check.
- **Next action:** see the top summary.
- **Scratch for Dace to delete:** `C:\Users\Dace\AppData\Local\Temp\claude\s\472401971952\scratchpad\` (section 36 and
  its records are committed, so nothing in it is needed any more); `F:\pytest_tmp\handoff_wrapup_s36_20261222_074627\`
  (the stopped gate's; `gated_commit.py` removed the older `note_posthoc_20261221_130702`); still there from earlier:
  `D:\verify_20261218\`, `F:\e13_eolclone\`, `F:\e13_dryrun\`, `F:\e11_s2_work\`, `F:\e11_s1_work\`,
  `F:\e11_preflight\`, `F:\pytest_tmp\pytest-of-Dace\`, `F:\pytest_tmp\rule6_dev1` to `rule6_dev3`, the `tmp*` folders
  in `F:\pytest_tmp\`, and the Downloads copies of `E11_bundle_S1.zip` and `E11_bundle_S2.zip` (archived in
  `F:\bundles_archive\`).
