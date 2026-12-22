# Handoff: gsplat `PngCompression` benchmark (`bench/tilequant`, `bench/gn-vq`)

For a fresh session. Results live in `kaggle/FINDINGS.md`; this file covers how the work is organized.
Runs 1-5 are on `bench/tilequant`. E0 (a Gauss-Newton metric for shN), E1 (GN-VQ, G1 failed), E2
(GN-VQ on held-out scenes, G2a passed) and E2b (an isotropic floor on the metric, exploratory; done:
works in fidelity terms, not by the PSNR criterion) are on `bench/gn-vq`: see the E0, E1, E2 and E2b
notebook sections below and `kaggle/PREREG_GN.md`. E2c (GN-VQ with the cross-validated floor, gated by
G2c on bonsai, counter, kitchen, room and truck; Amendment 11) is done: **G2c passed**, and the method is
frozen (FINDINGS section 12, "The method, as frozen"). E3's C3DGS arm has an integration design
(`kaggle/E3_C3DGS_DESIGN.md`, not pre-registered), and its pilot E3r is built (below). **E3p**, an exploratory
engineering pilot on INRIA's bicycle and train 30k checkpoints (Amendment 12), is done: no step ran out of
memory, and its C3DGS build check failed before compiling (FINDINGS section 13). **E3q**, a smoke test of the
C3DGS host on train (Amendment 13): attempt 1 built C3DGS but both runs failed on a cuSOLVER batched-eigen
refusal (`kaggle/gn_e3q/attempt1/`). With the fix (Amendment 13 g: the wrapper chunks `torch.linalg.eigh` and
`torch.Tensor.det`), **attempt 2 ran both C3DGS runs, and E3q is closed** (`kaggle/gn_e3q/attempt2/`, FINDINGS
section 14). **E3r**, a pilot of the C3DGS host on train and bicycle before the C3DGS arm's pre-registration
(Amendment 14, with its notes f, g and h), **ran on Kaggle on 2026-09-30** ("E3r C3DGS pilot", imported at tip
`b27e1421`) **and is closed**: its bundle is committed (`kaggle/gn_e3r/gn3r/`, `9c28cc89`) and FINDINGS section 15
quotes it (`2eb091f9`, checked by `bench/gn/check_s15.py`, `5fda2ea7`). Every step ran; the colour threshold spans
2.49x in bytes, K 1.02x; seeded C3DGS runs are not reproduced on the GPU. Two overlapping preprints were found and read
(`kaggle/RELATED_WORK_OGC.md`), and the C3DGS arm became **E4** (`kaggle/E4_DESIGN.md`), with Dace's final decisions in
"Related work, paper direction and E4 decisions (2026-10-01)" below. **Amendment 15** (E4p and E4) is committed
(`573142ac`); its decisions are in the same entry. Note i (`85b43cff`: the header read, the seven scenes' archive pins,
Deep Blending's feasibility; its scripts `15f263a7`) and note ii (`fcd1914f`: report-only measures) are committed, and
**E4p ran** on Kaggle ("E4p C3DGS fork pilot"); its bundle is committed data only (`kaggle/gn_e4p/gn4p/`, `60c4839b`), and
FINDINGS section 16 quotes it (`75c53e09`, checked by `bench/gn/check_s16.py`, `82d70578`). **E4 is withdrawn** before
any E4 data (**Amendment 16**, `1f0b7e15`), which also registers **E4q**, an exploratory dissection on development scenes
only (train; treehill if it fits and can be fetched); see "E4p results check and the E4q pivot (2026-10-02)" and
"Section 16, check_s16 and Amendment 16 (2026-10-02)" below. **Amendment 16 note i** (`de49bd24`, scripts `e418fd75`)
found that treehill fits with its images on the CPU and can be fetched, so E4q runs on train and treehill. **E4q ran**
on Kaggle on 2026-10-02 ("E4q C3DGS dissection"); its bundle is committed data only (`kaggle/gn_e4q/gn4q/`, `1d986d1a`), and
FINDINGS section 17 quotes it (`290ca395`, checked by `bench/gn/check_s17.py`, `87275d9a`). **Amendment 17** (`b3923bfb`)
retires GN-VQ from any gate and registers a replication and dissection of OGC inside C3DGS: **E5p**, a pilot on train,
and **E5**, a gate on the seven untouched scenes. **E5p is built** (`adaff9be`, `824ef452`, `bdd7ec55`; notebook "E5p OGC dissection
pilot"); see "E5p notebook" and "Section 17, Amendment 17 and the E5p build (2026-10-08)" below. **E5p attempt 1 ran
on 2026-10-08 and produced no data:** OGC's repository was unavailable (HTTP 404), the clone failed and no row ran;
its bundle is committed data only (`kaggle/gn_e5p/attempt1/gn5p/`, `a56a0bcf`). **Amendment 18** (`f13193cb`) records
it, the Kaggle image change, OGC's source chain (the URL, then the private Kaggle dataset "E5p OGC source 49ccae72",
else our derived code), and a report-only row `ogc_gram_ours`; the licence-notice commit is `459f7318`, and E5p
attempt 2 **ran on 2026-10-09; its bundle is committed data only** (`kaggle/gn_e5p/attempt2/gn5p/`, `8eadc81e`; see
"Amendment 18 and E5p attempt 2 (2026-10-09)" and "A stale launch of attempt 2" below). Amendment 18 note 1 (`f32c36d1`,
code `58805307`) fixes the dataset source for a read-only copy owned by another user, and `f428c93f` records only HEAD
and the tree id of OGC's copy. Amendment 18 note 2 (`c9d1dc49`, code `7ca78f4e`) records the fine-tuned rows'
quantizer and codebook. **FINDINGS section 18** reports E5p attempt 2 (`9457b0c9`, checked by `bench/gn/check_s18.py`,
`999f5107`). **E5s**, a source check on Kaggle (notebook "E5s OGC source preflight" at `6f8caaf1`, bundle `631e3c7b`),
found **both OGC sources ok** (the URL and the private dataset; git 2.43.0, the job as uid 0, the attached copy owned by
uid 65534), so Amendment 18 note 1's fix holds on Kaggle; **Amendment 18 note 3** (`9bb5f1b8`) lets E5 use the URL, the
dataset and, if neither verifies, `derived`. **Amendment 17 Note 1** (`8cfbde58`, script `0d82d013`) records the
seven scenes' feasibility: every scene fits, drjohnson starts with its images on the CPU, and E5's build needs no new
chunking for memory. **Amendment 17 Note 2** (`4b92cba6`) settles E5's build (C1-C13), and **E5's build is done**
(`46a4c099` through `7de7f690`; its dry run on all seven stand-in scenes over two sessions passes). **Amendment 17
Note 3** (`4f920bc0`, code `a04628e7`) corrects Note 1's host memory (npz2ply and four other job steps had been left out).
**Amendment 17 Note 4** (`992a2a29`; code `48d01a60`, `3dcf7ae0`, `2e03d98d`) assigns three sessions (plan A: S1
kitchen, room | counter; S2 drjohnson, truck; S3 bonsai, playroom) and adds the deadline's guard and deadline-cut.
**Next: E5 S1** (see "Amendment 17 Note 4 and its code (2026-10-11)"). **E5 S1, S2 and S3 ran** (bundles `9a90dabb`, `1710cc8a`, `88b5ebed`); **E5 passed**: FINDINGS
section 19 (`de8690ca`, checked by `bench/gn/check_s19.py`, `63fe6de0`); section 20 reports its secondaries
(`847e39ee`, `check_s20.py` `8258a0b1`); the claims ledger is `paper/CLAIMS.md`. **Amendment 19** (`f7716485`) registers E6 in two parts: (a) descriptive
fine-tuning curves on flowers, treehill and train; (b) pre-registered P_FT on E5's seven scenes. Its **note 1**
(`0f77b0de`, erratum `8ea6e0c9`) gives covered sizes, memory, start devices and the five-session plan. **E6's code
and dry run are done** (`9f79e414`-`3fb985b4`); note 2 (`b7ad2329`) records flowers' metadata read. **E6 S1 ran and
is ingested** (`87cc6a59`), **and so are S2** (`94551278`) **and S3** (`13a95aa1`). **E6 part (b) is closed:** it
passes (FINDINGS section 21, `6bd340a0`, `check_s21.py` `251c305c`; descriptive section 22, `4686acc0`, `check_s22.py`
`faedf2dd`; CLAIMS group F, `faa99c55`, 59 rows). **E6 S4 and S5 ran and are ingested** (`9ce9b36e`, `6ff4877e`). **E6 is closed**
(parts (a) and (b)): FINDINGS section 23 (`0049d81f`, `check_s23.py` `52b6ab0c`), CLAIMS group G (`eb4d6620`, 67 rows).
**Amendment 20 (E7) `53dde708` and its note 1 `2d8056ec` (every scene split, eleven sessions); E7 built
(`dd483073`-`075d8d5f`) and its dry run passed (`17161955`); E7 S1 ran and is ingested (`b592a57e`, room seed 0,
mechanics clean); S1's output does not mount, so later sessions attach the dataset "E7 S1 bundle" (Amendment 20
note 3, `f4cc49b2`); E7 S2 ingested (`d0d6df8a`, kitchen seed 0, mechanics clean); every later session attaches
"E7 S# bundle" datasets (note 4, `5bf93e0e`); E7 S3 ingested (`30431fc3`, drjohnson seed 0, mechanics clean);
E7 S4 ingested (`04bdf4b6`, bonsai seed 0, mechanics clean; restore log: room from "E7 S1 bundle", kitchen and
drjohnson from "E7 S3 bundle"; S2 attached as its output version, no data effect); E7 S5 ingested (`ddef31f4`, counter seed 0, mechanics
clean); E7 S6 ingested (`75d0209b`, playroom seed 0, mechanics clean); E7 S7 ingested (`a35487ab`, truck seed 0,
mechanics clean): all seven seed-0 halves are in; bundles stored EOL-exact from `c8ba01f3` (`kaggle/gn_*/** -text`:
blobs equal the zip bytes on every clone); E7 S8 ingested (`64fd4494`, kitchen and playroom seed 1, the first note 5
ingest, every check passing): kitchen and playroom complete (2 of 7); Amendment 20 note 6 (`9dbbe860`, checker
`0a639a68`): ingests compare against each scene's latest committed copy; E7 S9 ingested (`505c2305`, bonsai and counter
seed 1, every check passing): 4 of 7 scenes complete; E7 S10 ingested (`ccb7a4f9`, room and truck seed 1, every check
passing; an input departure from 20 l, no data effect): 6 of 7 scenes complete; E7 S11 ingested (`32758a0e`, drjohnson
seed 1, every check passing; a new Kaggle image, so drjohnson's j = 0 pair spans images, Note 2 C6): all 7 scenes
complete, all eleven sessions in; pre-unblinding fixes and the exploratory declaration `c95c369f`; **E7 is closed: both
primaries "equivalent; not superior", neither fragile (FINDINGS section 26, `3ca275bb`, `check_s26.py` `4171a88a`; CLAIMS group H,
`f7f5c035`; see "E7 closed"); the paper's E7 results are in `sec5_3_e7results.tex` (`b277b38a`, see "Paper step 1"); the abstract
and introduction are drafted (see "Paper step 2"); `.claude/commands/` holds `/wrapup` and `/catchup` (`934a0366`); paper step 3 is done (see "Paper step 3"), and so are the shrink wording, the appendix, the email and the `e7.py` fixes, with the code-identity
rule retired (see "Paper step 4"); the email, `ogc_derived.py`'s licence check and `catchup.md` are recorded in "After paper step 4", the licence cleanup
(NOTICE, headers, the appendix's wording) in "Licence cleanup", the redaction of the private-correspondence detail in
"Redaction", and the literature review in "Literature review"; next: Dace's read of the paper.**
Before it: FINDINGS section 24 (`083fb93b`, `check_s24.py` `46695420`) and section 25 (`1b063523`,
`check_s25.py` `3de53fc9`), CLAIMS scoped (`ed39b553`, `9e520001`; 67 rows).
`paper/figs/`: headline-neutral figure/table scripts (`c537071f`), outputs (`1003bdad`, plus the F1 update: scripts
`4075ca17`, outputs `ffe069f8`; F1's two panels now both from E6 part (b); F1's shared y-axis, round ticks and shaded
byte overlap: scripts `aa7b2db0`, outputs `a45f6041`), checker `check_figs.py` (paper figures: 961 checks, 0 failures;
run by pytest). **`paper/tex/` started (2026-10-23):** skeleton and Sections 2, 3, 5.1 (`c7d80e37`; 5.2 a stub until
E7's verdict), checker `paper/tex/check_tex.py` with its pytest test (`2439de4f`; 74 numbers, 0 failures); builds with
MiKTeX's `latexmk -pdf` from `paper/tex/` (set `BIBINPUTS` to that folder when using `-outdir`; 8 pages).
**Paper review (2026-10-23):** T2 split into T2a/T2b (`c72fc1f3`), tex edits and the verified bibliography (`26d411c4`),
`check_tex.py` checks counts (`5384997f`); **Amendment 17 erratum** (`54e26432`: 17 a's "no pixel, splat value, render
or metric" holds for INRIA's checkpoints, not the scenes); **CLAIMS A12** (the estimated metric; 68 rows) cited in the
three metric-caveat lines (`48dc283a`). **Section 4 (Dissection)** written (`e1557b28`); **E7's tables and figures**
(`paper/figs/e7_*.py`: T4, T5, F6, F7, from `bench/gn/e7.py`'s verdict; run with `e7_make_all.py` after all eleven
sessions; tested on stand-in bundles only, no output committed) in `366b7d5c`. CLAIMS E16-E18 from section 24 (71
rows, `debbf41d`); Section 4 fixes citing them (`77905c3f`). **Paper work 2026-10-26** (`ebca45d1`..`ff1f134d`): Related
work and Limitations, verified bibliography (+15 entries), check_tex's explicit citation items, F2/F4 polish; see
"Paper work (2026-10-26)" below. Paper: 16 pages, check_tex 137 numbers, check_figs 1023 checks, 0 failures.
**E7 write-up pre-built (2026-10-29, no E7 value read):** skeleton `kaggle/drafts/FINDINGS_s26_E7_DRAFT.md` (`c000fea8`),
`bench/gn/check_s26.py` (`e887d162`; refuses `kaggle/gn_e7` until S1-S11 are committed), Section 5.2 design only
(`01fcb946`; 17 pages, check_tex 139 numbers, 0 failures); after S11: e7.py `--out` outside the repo, fill, check_s26,
move into FINDINGS (see "E7 write-up skeleton and check_s26 (2026-10-29; no E7 value read)").
**Broadening the paper (2026-11-08):** fallback tag `paper-v1-analysis` on `5bf08604`; Part 0 (`e149bf6e` OGC's equal-size
+0.01 dB as P_FT's closest analogue, `d84720a8` s24 erratum, `0877a6d3` BD monotonicity: 36 of 86 BD values bend, post hoc);
Part A, perceptual secondaries (declaration `cf26643f`, pushed before computing; `88c3e9b2` check_s27, `c72a96e5` FINDINGS
section 27 + CLAIMS A13/F12/H15, `259cbd2e` paper Section 5.4): every mean agrees in sign with PSNR; Part B drafts in
`kaggle/drafts/` (E8, E9, second host, method), nothing in PREREG. 30 pp, check_tex 269 numbers, pytest 245. **Next action:
Dace picks the path: E8 / E9 / second host / method** (see "Broadening the paper toward a top venue (2026-11-08)"). **Second session (2026-11-08):** readings R1-R7 (R1, R2, R6a-c, R7 confirmed; R3a refuted: the fits are parabolas), process note `da0c0444`, R1 reword `7811ff6d`, BD robustness (declared `39d41733`; FINDINGS s28: no registered decision would differ under PCHIP; paper Section 5.5), Part 3 drafts `603563bc` (E8 as a 2 x 2, SH-only check, pilot, wheel cache), arXiv package prepared outside the repository (not submitted); see "Readings, BD robustness and drafts (2026-11-08, second session)". **Third and fourth sessions (2026-11-08):** readings R8-R10 and drafts D1-D4 (third, merged from its uncommitted record), the fourth session's Parts 1-7 (recovery, the split of R8's commit, the gate, drafts, arXiv package); see "Fourth session of 2026-11-08" for its checkpoints and next action. **Fifth to eighth sessions (2026-11-09 to
2026-11-25):** FINDINGS s29-s32 (scene heterogeneity; scene selection, R24; indoor/outdoor, R25; GN-VQ's transfer
ratio against OGC's lead, R29, declared before computing), CLAIMS E22-E24, the paper's scope sentences (R16, R24-R26),
`paper/make_arxiv.py` and arXiv v4 (`bc093ed1...76bb`, from `9b7a41db`, not submitted), `kaggle/gated_commit.py` (every
commit goes through it), R33's training-views-only ratio built in `kaggle/drafts/` (not run; declaration a draft), the
E9 DL3DV redesign v2; 33 pp, check_tex 296 numbers, pytest 255. **Ninth session (2026-11-25):** pushed through the
eighth session's wrap-up, R33's declaration draft v2 (R37a-e), E9 v3 (R38). **Tenth session (2026-11-25):** Amendment 21 (R33)
registered, coded and its notebooks pinned (`1d7ec069`), E9 v4 (design B); **Eleventh session (2026-11-27):** drafts only, not pushed: E10 (R39 rule
cross, R40 Schur diagnostic), R41 in D2, B and C held; **Twelfth session (2026-11-29):** E10 draft v2 (R42-R44), not pushed;
**Thirteenth session (2026-11-29):** Amendment 22 (E10) and note 1
registered (pushed through `2dbc5a36`), E10 code and notebooks local (pin `0197b9b2`); **Sessions 14-19 (2026-11-29 to
12-02):** E10's pin moved to `7a72fded` (smoke logging) and its smoke checklist; gated_commit's scratch cleanup; the
Kaggle run sheet and R33's notebook guards; R33 ran, ingested (`62845f16`) and analysed: FINDINGS section 33 (r_s
uninformative as registered, S_between 0.112824 against the threshold 0.112844; GPU runs are not bit-reproducible, so a
rerun could fall on either side; D_s informative, rho with P1 -0.4061) and its closing note (no rerun; R34 shelved);
E9 draft v5; E10 S1 and S2 ran. **2026-12-04:** check_s30's scope frozen (`5116ab8c`), E10
ingested (`a1a4cc21`) and analysed: FINDINGS section 34 (`abf92ef1`: R39, labels and codeword rule co-adapted; R40, both
drop rules drop), CLAIMS E27-E29; E9 v5's item c withdrawn (v5's Holm design kept), E9 v6 (`81824242`); pushed
`4568e333..8bae0443`, then "Wrap-up after the push (2026-12-04)". The E10 audit table and its records are in the
repository (`audits/e10_ingest_20261204/`, `35be98b8`, stored byte for byte under `0eebf1e3`), so `F:\e10_ingest_scratch\`
can be deleted. **Later on 2026-12-04 Dace's five review items closed** ("Section 34 review, E29 and E9 v7 (2026-12-04, later)"):
section 34's dated note (`e61bf4b1`), E29's scope in CLAIMS with the QUOTES row (`76b22016`), E9 v7 (`ac6448b9`, n = 12);
pushed `dd46f179..7835377a`, then its wrap-up. **Follow-up steps 1-4b (2026-12-04/05):** HANDOFF's escape bytes repaired (`1bf9a326`),
FINDINGS section 35 declared (`b3ba1253`), E29's break-even script and output (`3fead0be`, `774b9f19`); stopped
at 4c, the fine-tuned proxy^2 being below 0; Dace chose B (the 2 x proxy rule does not apply to the fine-tuned
decisions; a fine-tuned OGC-seed check gets drafted, not registered, not run); pushed `100195fb..774b9f19`, then
its wrap-up ("Follow-up steps 1-4b, stopped at 4c (2026-12-04/05)"). **Follow-up steps 1-8 (2026-12-05):** section 35's
dated note (`d876010f`: "rule not applicable" on the fine-tuned decisions, "not below" on E5's), its results block and
checker (`b8bf45c3`, `9bdb9023`), CLAIMS (`b0de4dcc`), the fine-tuned OGC-seed check drafted (`6bb56855`, not registered),
paper wording (`d2f73bc0`), the sqrt(2) consistency (`f114ee04`), E9 item 4 closed (`ef1b595c`); the two gate
interruptions were Start-menu restarts, not crashes ("Follow-up steps 1-8 after 4c"); pushed `2b32df7b..b05391ea`.
**Second follow-up (2026-12-05):** the re-draw wording (`d965e5ff`), the CLAIMS audit's records (`d785d818`,
`audits/claims_numbers_20261205/`), the draft's arm-G cost row (`49c68cc7`) ("Second follow-up after 4c").
**Third follow-up (2026-12-05):** the CLAIMS fixes (`a9217415`) and the sign-aware CLAIMS number test (`1f34c27c`,
`test_claims_numbers_in_their_cited_sources`); check_tex found sign-blind, not changed ("Third follow-up after 4c").
**E11 (2026-12-05):** Amendment 23 (`bc85710f`), the runner (`4b9ce5bb`) and its dry run (`5d739340`, passed);
pushed `705cf0e0..5d739340` ("E11 registered and built").
Pushed `5d739340..0c0d1f2c`. **Dace's review of the E11 build (2026-12-06):** a read-only pre-flight before S1, and
three local-only tasks while S1 runs ("Dace's review of the E11 build").
**E11 before S1 (2026-12-07 to 12-09):** the pre-flight found three faults; **Amendment 23 notes 1-3** (`54b9fc81`,
`9784195c`, `cfa95718`); **the pin `498c2fe2`** (the fixes; both dry runs passed alone); the notebooks with the pin
(`9de115cd`); pushed through this entry's commit ("E11 before S1", with S1's run sheet).
**While E11 S1 runs (2026-12-10), local commits only:** (a) E11's analysis checker `58396544` (`bench/gn/e11.py`, frozen:
changed only through a dated note); (b) check_tex sign-aware `4bec833a` (0 sign mismatches); (c) one unsigned CLAIMS
number matched only by negative sources (E13's 25.9); (d) the allowlist `1127c59e`; (e) this HANDOFF ("While E11 S1
runs").
**E11 S1 ended (2026-12-10):** pushed `af71fe02..6d44ad85` and then that wrap-up ("Wrap-up after E11 S1").
**E11 S1 ingested, S2 ready (2026-12-11):** the mechanics checker (`914e172e`; item h fixed under Amendment 23 note 4,
`aebd9fcd`, `7655c3d9`; S1 277/277); notes 5-6 and S2's carry-over of the scenes S1 never started (`e66e4411`,
`df95b065`, `fa37c9d9`); S1's bundle ingested (`80a45eb4`) and archived; FINDINGS section 36's note (`7b566f9c`); the
CLAIMS unsigned rule (`0283b514`); HANDOFF with S2's run sheet (`b4440973`); pushed `86039f27..b4440973`, then the
wrap-up ("Wrap-up before /clear (2026-12-11)").
**E11 S2 ingested (2026-12-12):** S2's bundle verified (sha256 `5098bd2f...`, 670,552 bytes), the mechanics checker
370/370 with S1's committed copy beside it, the carried files identical (kitchen's S1 parts equal under Amendment 20
note 5 c), ingested data only (`0a255293`) and archived; FINDINGS section 36's S2 note (`d002fbd9`); drjohnson's CPU
device matches E6 and E7 (report only); rule 6's docstring (`9ea0ed66`); the 4b stub's records (`4005d480`); e11.py's
input contract matches the ingested layout and its synthetic smoke completed; pushed `da11f591..4005d480` ("E11 S2
ingested; ...").
**Rule 6 sign-aware, the projection records (2026-12-12/13):** FINDINGS' process note declaring the change (`896bda74`),
the code and tests (`387bbb84`: CLAIMS's sign rule imported unchanged, per-occurrence `MAGNITUDE`; the paper 313
numbers checked, 0 failures, 2 allowlist hits), section 36's note (`d5187ee2`) and `audits/e11_s1_projection/`
(`0bab6285`); pushed `4005d480..0bab6285` ("Rule 6 made sign-aware ...").
**The both-signs audit (2026-12-13), report only:** CLAIMS 163 both-sign passes (one accidental, E13's 10.0,
through s20's "+10" angle label), the paper 17 (none accidental), 6 CLAIMS cross-section-only matches (all legitimate),
E13's facts and the pinned-entry design's feasibility; then the wrap-up ("The both-signs audit ...").
**The audit closed (2026-12-13/14):** its records (`8ed478bf`), FINDINGS' dated process note (a)-(g), alone
(`f8f3ed69`), CLAIMS E13 signed and CLAIMS's `MAGNITUDE` empty, kept so by its test (`9a8fa9b8`), check_tex rule 6's
entries pinned to s22 e (`94f9ac1e`); pushed `26b6d33f..94f9ac1e` ("The both-signs audit closed ...").
**Save order and line endings (2026-12-14), report only:** the drop and stop writes at `gn_e7_scene.py:594` and 596 can
reach a bundle unsaved on an exception path (E11 unaffected; a correction note to item (g) drafted, not committed); a
clone with `core.autocrlf=true` fails `check_s35` on the two E29 outputs, and `kaggle/e29_breakeven/** -text` (proposed, not
committed) fixes it; any fresh clone of the fork also fails three tests, `check_s29`'s and `check_s30`'s `%h` being 7
characters there against their 8-character hashes (report only); then the
wrap-up ("Save order and line endings ...").
**The item (g) correction, E29's line endings, the short hashes (2026-12-18/19):** FINDINGS' dated note, alone
(`97f4b885`); `.gitattributes`' E29 line and its test (`64dd76fb`); `%H` cut to 8 characters in check_s29, check_s30 and
check_s26, with a core.abbrev 7 / 12 test (`0a9bd70f`); a fresh `--no-local` clone with `core.autocrlf=true` and
`core.abbrev=7` passes the whole suite (303 passed, 0 failed); pushed `baaf465f..0a9bd70f` ("The item (g) correction ...").
**E11's analysis ran (2026-12-19, Dace's go):** FINDINGS' dated note declaring the output location and the command,
alone (`83255417`); `kaggle/e11_analysis/** -text` and its test (`46c03d30`); `bench/gn/e11.py` (unchanged since
`58396544`) run once on S1 + S2, exit 0, the second run's JSON byte-identical; its output committed data only
(`911980a6`); pushed `8c61d8f2..911980a6`; no value read into any document ("E11's analysis ran ...").
**E11's review closed, section 36 drafted (2026-12-20 to 12-22):** Dace's rulings on the review of E11's output;
FINDINGS' dated note, after the fact, alone (`fd581bdc`: post hoc quantities computed before declaration); the review's
records (`4965085d`, `audits/e11_review_20261220/`); `bench/gn/e11_posthoc.py` and its test (`802a8a68`) and its output,
data only (`591950ab`, `kaggle/e11_analysis/e11_posthoc.json`); section 36's text a scratch draft, not committed; pushed
`b37cc8b2..591950ab` ("E11's review ...").
**Section 36 written, check_s36 (2026-12-22):** Dace's rulings on the draft (the 66 rounded values' rule accepted, that
open item closed); FINDINGS section 36's text, alone (`5ab77075`); `bench/gn/check_s36.py` and its test (`d3716aa2`: 388
numbers, 21 planted failures); pushed `b70c94d8..d3716aa2` ("Section 36 written, check_s36").
**Next action: CLAIMS rows for E11 (incl. 23 e 5's disclosure for readings 7, 9, 19, and the post hoc block's label),
then the paper (QUOTES rows for the statistical methods first). Open: E9 items 1-3; before any later run of
`gn_e7_scene.py`'s process loop (E9 if it uses it), `save()` right after the writes at `:594`/`:596`, note first.**

## Context and rules

Dace (ICCA 2026 paper "Beyond Naive INT8") is testing whether gsplat's `PngCompression` can be improved
upstream (nerfstudio-project/gsplat). There is no local NVIDIA GPU, so all GPU work runs on Kaggle
(2x T4).

Standing rules from Dace:

- **Numbers:** every number must come from result files or actual runs. Never estimate or fill in values.
  Tables of numbers Dace reported must be labeled as such.
- **History:** never rewrite pushed history (no rebase, amend or force-push on pushed branches). Push
  fast-forward only; check with `git merge-base --is-ancestor fork/<branch> <branch>` first. Ask before
  any destructive git operation.
- **Scope:** commit only to feature branches on the fork. Don't open PRs or post comments unless asked.
  Work only on the branch the current task names.
- **Git access:** there is no `gh` CLI and no Kaggle credentials. The unauthenticated GitHub API
  rate-limits quickly, so read issues and PRs on github.com pages.

## Repository and branches

Clone: `F:\gsplat`. Remotes: `origin` = nerfstudio-project/gsplat, `fork` = github.com/Daceyyreal/gsplat. **Push
target: `fork` only** (the ancestor check is against `fork/bench/gn-vq`).
Upstream main at the time of this work: `28e794c`.

| Branch | Purpose | Status |
|---|---|---|
| `fix/png-empty-tensor` (`d1632e8`) | empty-tensor / `sh_degree=0` fix in `png_compression.py` + tests | upstream PR #1061; leave alone unless asked |
| `feat/png-tile-quantization` (`3ff67e8`) | `PngCompression(tile_size=, bits=)` | benchmark said no PR; leave alone |
| `feat/png-weighted-kmeans` (`61cd1baf`) | `gsplat/compression/kmeans.py` + `kmeans_backend` / `kmeans_weighting` / `kmeans_chunk_size`, off upstream main `28e794c`; `tests/test_kmeans.py`. Commits `9348e32` (backend + options), `a4c31082` (`kmeans_chunk_size`), `61cd1baf` (default flip, droppable) | **upstream PR [#1063](https://github.com/nerfstudio-project/gsplat/pull/1063), open** (opened 2026-09-18), measured by run 5. Keep this branch clean: library only (3 files). Upstream main had not moved on 2026-09-18. |
| `bench/tilequant` | both feat branches merged + benchmark code and results; never goes upstream | runs 1-5 done; head = `git log -1 fork/bench/tilequant`. The blog post links its FINDINGS, so keep those numbers stable. |
| `bench/gn-vq` | off `bench/tilequant` (`12f912eb`): the E0 / E1 / E2 / E2b / E2c pre-registration (Amendments 1-11), `bench/gn/` (GN metric, diagnostics, G0 / G1 / G2 rules, GN-VQ, E2b's and E2c's rules, the BD sensitivity script, smoke tests, scene fixtures), the E0, E1, E2, E2b and E2c jobs and notebooks, and E0's, E1's, E2's and E2b's results; never goes upstream | **E0 done: G0 passed** (2026-09-20, `kaggle/gn_e0/gn/`, FINDINGS section 8). **E1 done: G1 failed** on the size rule (`kaggle/gn_e1/gn1/`, FINDINGS section 9). **E2 done: G2a passed** (`kaggle/gn_e2/gn2/`, FINDINGS section 10). **E2b done** (Amendments 9-10, exploratory): fidelity criterion `works`, garden control held, PSNR criterion `does not work` (`kaggle/gn_e2b/gn2b/`, FINDINGS section 11). **E2c done: G2c passed** (Amendment 11; `kaggle/gn_e2c/gn2c/`, FINDINGS section 12); the method `gn_vq_cvfloor` is frozen. **E3p done** (Amendment 12, exploratory pilot; `kaggle/gn_e3p/gn3p/`, FINDINGS section 13). **E3q done** (Amendment 13, C3DGS smoke test): attempt 1 failed in cuSOLVER (`kaggle/gn_e3q/attempt1/gn3q/`, `59303486`), and attempt 2, with Amendment 13 g's fix, ran both runs (`kaggle/gn_e3q/attempt2/gn3q/`, `a6c6f725`; FINDINGS section 14). **E3r done** (Amendment 14 with notes f, g and h, C3DGS-host pilot; C3DGS steps on train only, bicycle's 16 x 16 GN passes; ran on Kaggle 2026-09-30 from `b27e1421`; `kaggle/gn_e3r/gn3r/`, `9c28cc89`; FINDINGS section 15, `2eb091f9`). E3: the C3DGS arm's integration design is in `kaggle/E3_C3DGS_DESIGN.md`; it became E4 (`kaggle/E4_DESIGN.md`), pre-registered with its pilot E4p by Amendment 15 (`573142ac`, notes i `85b43cff` and ii `fcd1914f`); **E4p built** (`kaggle/gn_e4p_scene.py`, notebook "E4p C3DGS fork pilot") **and ran** (`60c4839b`; FINDINGS section 16,
`75c53e09`). **Amendment 16** (`1f0b7e15`): E4 withdrawn before any E4 data, E4q registered; its note i (`de49bd24`): treehill
runs. **E4q built and ran** (`kaggle/gn_e4q_scene.py`, notebook "E4q C3DGS dissection"; bundle `1d986d1a`; FINDINGS section
17, `290ca395`). **Amendment 17** (`b3923bfb`): GN-VQ retired from any gate; E5p and E5 registered. **E5p built**
(`kaggle/gn_e5p_scene.py`, notebook "E5p OGC dissection pilot") **and ran:** attempt 1 no data (`a56a0bcf`; Amendment
18, `f13193cb`), attempt 2 bundle `8eadc81e` (Amendment 18 notes 1-2; FINDINGS section 18, `9457b0c9`). **E5s** (OGC's
source preflight, `6f8caaf1`; bundle `631e3c7b`): URL and dataset ok. **Amendment 18 note 3** (`9bb5f1b8`): E5's
sources. **Amendment 17 Note 1** (`8cfbde58`, `bench/gn/e5_feasibility.py` `0d82d013`): the seven scenes'
feasibility. **Amendment 17 Note 2** (`4b92cba6`) and **E5's build** (`46a4c099`, `7ee0b66f`, `cc31744f`,
`32c01c58`, `73b4fd1a`, `3b8bd80e`, `30d2aaec`, `7de7f690`; notebooks "E5 OGC replication gate S1" / "S2").
**Amendment 17 Note 3** (`4f920bc0`, `bench/gn/e5_feasibility.py` `a04628e7`): Note 1's host memory corrected.
**Amendment 17 Note 4** (`992a2a29`; `48d01a60`, `3dcf7ae0`, `2e03d98d`): three sessions (plan A), the deadline's guard
and deadline-cut, notebook S3 "E5 OGC replication gate S3". **E5 S1-S3 ran** (`kaggle/gn_e5/S1/gn5/` `9a90dabb`, `S2/` `1710cc8a`, `S3/` `88b5ebed`); **E5 passed** (FINDINGS section 19, `de8690ca`; `check_s19.py`, `63fe6de0`; section 20, `847e39ee`). **Amendment 19** (`f7716485`, notes 1-2 and the erratum): E6. **E6 S1-S5 ran** (`kaggle/gn_e6/S1/gn6/` `87cc6a59`, `S2/` `94551278`, `S3/` `13a95aa1`, `S4/` `9ce9b36e`, `S5/` `6ff4877e`); **part (b) passed** (FINDINGS sections 21-22, `6bd340a0`, `4686acc0`); **part (a)** is FINDINGS section 23 (`0049d81f`); **E6 closed**.
`gsplat/` and `setup.py` are identical to the run-5 commit, so the run-5 wheel's key matches. Do not modify `feat/png-weighted-kmeans` (PR #1063) from here. |

Untracked local drafts (excluded in `.git/info/exclude`, never commit or post): `PR_DRAFT_weighted_kmeans.md`,
`PR_DRAFT_empty_tensor.md`, `ISSUE_566_COMMENT.md`, `ISSUE_787_COMMENT.md`.

## File map (`kaggle/`)

| File | Role |
|---|---|
| `build_tilequant_bench.py` | generates `tilequant_bench.ipynb`. **Edit the builder, never the JSON**; the committed notebook must equal the builder output (`python kaggle/build_tilequant_bench.py`). |
| `tilequant_bench.ipynb` | Kaggle notebook (build output) |
| `tilequant_sweep.py` / `tilequant_analysis.py` | run 1: tile / global / smooth-range PNG params; PLAS sort cache; `build_runner`, `evaluate`, `dir_sizes`, sanity gate, repo-row reader, plot style |
| `tilequant_shn.py` / `tilequant_shn_analysis.py` | run 2: shN codebook (`ShnBenchCompression`, `precomputed_kmeans`, decomposition P/S/F) |
| `tilequant_run3.py` / `tilequant_run3_analysis.py` | run 3: clustering levers (`lloyd`, `torchpq_kmeans`, `cluster_weights`, `decide_run3`) |
| `tilequant_run4.py` | run 4: one job per new MipNeRF360 scene (download, `mcmc.sh` training, uncompressed / baseline / gate / candidates), resumable per step |
| `tilequant_run5.py` | run 5: the same rows produced by **library** code (`PngCompression(kmeans_backend=...)`), Tanks & Temples download / training, clustering timing, peak GPU memory, `--cpu_smoke_json` |
| `tilequant_run5_analysis.py` | run 5: `parse_benchmark_sh` (also `mcmc_tt.sh`), `TANDT_META`, parity gate, `decide_run5` (the run-4 rule), tables (`run5_table` needs `repo_csv=`, the dataset's own results CSV, which also labels the reference row), cost table, estimate, plot |
| `tilequant_run4_analysis.py` | run 4: `parse_mcmc_sh`, `SCENE_META` (zip sizes, image sizes), `scene_plan`, `sanity_gate`, **pre-registered** `decide_run4`, `run4_table`, runtime estimate / session split, `plot_run4` |
| `FINDINGS.md` | results write-up, every number from the committed bundles |
| `E3_SCOUTING.md` | E3 scouting (2026-09-27, not pre-registered): the INRIA pretrained models (13 scenes, splat counts derived from the archive), the candidate hosts (C3DGS, LightGaussian, MesonGS++, POTR: where the SH VQ is, what GN-VQ needs, builds, protocols, published numbers and their MB / MiB units), compute estimates at INRIA scale, cost options, and the recommendation (C3DGS first; E3a feasible) |
| `gn_e3p_scene.py` | E3p, one scene per process (Amendment 12; exploratory, no verdict): INRIA's pinned members fetched and checked, a runner holding the INRIA model (world space not normalized; `cameras.json` frame check; render parity), the uncompressed model under protocols i and ii, the GN passes (moved to host memory), the PLAS sort, `upstream_l1` and `lloyd_wopa_area` at K = 65,536, `gn_vq_cvfloor` at K = 65,536 as E2c ran it with `M` in one GPU copy; every step timed with its peak GPU memory (`Steps`), an out-of-memory step recorded with where it failed and the rest still run; `summarize` writes the notebook's summary |
| `e3p_inria.py` | INRIA's archive for E3p: the pinned members (Amendment 12 a's table), the zip64 directory reader and range-request fetch with size / CRC32 checks and SHA-1s, the `.ply` loader (INRIA's channel-major `f_rest` to gsplat's `shN`), `cfg_args`, the camera-frame and split checks, INRIA's image size rule, 8-bit quantization and protocol ii's evaluation; the published PSNRs with their table |
| `build_gn_e3p_bench.py` / `gn_e3p_bench.ipynb` | E3p notebook, Kaggle title "E3p INRIA pilot" (build output; edit the builder, never the JSON). E0's-E2c's notebooks are left exactly as they ran |
| `gn_e3p/gn3p/` | the E3p results bundle, unpacked as downloaded (27 files, `25f2133a`); FINDINGS section 13 quotes it |
| `gn_e3q_scene.py` | E3q, one process (Amendment 13; no verdicts): E3p's pinned train members laid out as INRIA's model directory, the dataset, C3DGS's build into the session's Python (`e3q_c3dgs.build`), its `compress.py` with 0 and 5,000 fine-tuning iterations and its `npz2ply.py`, then this harness's protocol ii of the uncompressed and decoded models; E3p's `Steps` with every error caught (Amendment 13 f); `summarize` writes the notebook's summary |
| `e3q_c3dgs.py` / `e3q_c3dgs_run.py` | the C3DGS host: the build (pinned commit, `--no-deps`, README deviations, Amendment 13 b's two fallbacks), `layout_model`, `run_compress` (through the wrapper, which runs `compress.py` unchanged and records the process's peak GPU memory), `npz_to_ply`; C3DGS's published train numbers (arXiv 2401.02436v2, Table 9). From attempt 2 on, the wrapper's `ChunkedLinalg` replaces `torch.linalg.eigh` and `torch.Tensor.det` in its own process (Amendment 13 g: `batched.py`'s chunking, 8,192 per call, halving on refusal; the op's own memory layout kept; every call, reduction and float64 check recorded under `linalg_patch`) |
| `build_gn_e3q_bench.py` / `gn_e3q_bench.ipynb` | E3q notebook, Kaggle title "E3q C3DGS smoke" (build output; edit the builder, never the JSON), now attempt 2's (bundle `E3q_bundle_2.zip`). E0's-E3p's notebooks are left exactly as they ran |
| `gn_e3q/attempt1/gn3q/` | E3q attempt 1's bundle (`gn3q_bundle.zip`), unpacked as downloaded (6 files, `59303486`): C3DGS built, both runs failed in cuSOLVER; the uncompressed row is its only result |
| `gn_e3q/attempt2/gn3q/` | E3q attempt 2's bundle (`E3q_bundle_2.zip`), unpacked as downloaded (6 files, `a6c6f725`): all three rows `ok`; FINDINGS section 14 quotes both attempts |
| `gn_e3r_scene.py` | E3r, one scene per process (Amendment 14): `--build_only` builds C3DGS once per session (E3q's build); a scene job runs the probe run (C3DGS at K = 4,096 with its colour VQ recorded), the harness phase (runner, protocol ii of the uncompressed model, the 16 x 16 GN passes, the colour-quantized trace share, the SH-only cross-validation over 7 `rho`, the calibration), the injected run(s) at `rho_cv`, the other K and (train) the thresholds, then protocol ii of every decoded row one `.ply` at a time; an out-of-memory C3DGS run retried once on the CPU data device; a deadline; any error caught (E3q's `Steps`); `summarize` writes the notebook's summary |
| `gn_e3r/gn3r/` | the E3r bundle (`E3r_bundle.zip`, 61,230 bytes, SHA-1 `e108184f480479a475e31feca10220cf5a2e8c57`), unpacked as downloaded (17 files, `9c28cc89`); FINDINGS section 15 quotes it |
| `gn_e3r_memory/e3r_memory.json` | E3r's GPU-memory check (Amendment 14 g), computed locally by `bench/gn/e3r_memory.py` from the pinned train and bicycle checkpoints (SHA-1s equal to E3p's): tile instances per train view by the rasterizer's formulas, the tie to E3q's train peak, the bicycle projections, E3r's step budgets |
| `e3r_hooks.py` | E3r's hooks inside C3DGS's process, installed by E3q's wrapper (`--observe`, `--record`, `--inject`): counts, quantizer state, the geometry SHA-1; the probe record; GN-VQ injected in place of C3DGS's colour codebook after C3DGS's own `vq_features` ran; the save check (labels survive, table drift). Never calls `get_features` (its observers) |
| `build_gn_e3r_bench.py` / `gn_e3r_bench.ipynb` | E3r notebook, Kaggle title "E3r C3DGS pilot" (build output; edit the builder, never the JSON); bundle `E3r_bundle.zip`. E0's-E3q's notebooks are left exactly as they ran |
| `E3_C3DGS_DESIGN.md` | the C3DGS arm's integration design (2026-09-29, docs, **not pre-registered**): what C3DGS quantizes and its rate knobs, where GN-VQ goes in (the wrapper patches, the random streams, `M_i` with DC), `rho`'s cross-validation in the codec, the RD knob and BD-rate, fine-tuning's effect on an injected codebook, the protocol, a per-scene compute estimate, the scene sets, and the unverified items. Each claim is tagged [code] / [measured] / [estimate] / [unverified] |
| `gn_e4p_scene.py` | E4p (Amendment 15 b-f, notes i and ii), train only, two jobs. **`--job fork`**: INRIA's members, the dataset, the OGC clone (HEAD checked); the probe run (seeded 0, `--record`, its evaluation deferred); E3r's harness phase unchanged (`gn_e3r_scene.harness_phase`: runner, 16 x 16 GN passes, the SH-only CV giving `rho_cv`; its rows in `gn4p_cv_<scene>.csv` with E3r's columns); note ii's geometry, orbit reference renders and coverage; three processes (seeds 0, 1, 2) through the wrapper's `--fork`, each row's `.npz` measured (bytes, per-array sizes, index entropy), decoded and evaluated (protocol ii per view, note ii a's orbit fidelity), Amendment 15 d's attempt rules (`e4p.next_action`); the probe evaluated from its `.npz` after the first process. **`--job ogc`**: OGC's dependencies in an isolated `--target` only, their Table 19 rows, their exact Gram against our `M` (recomputed in the job). Every step with time, peak GPU memory and host RSS (process and children). `summarize` writes the notebook's summary (no verdict) |
| `e4p_hooks.py` | E4p's fork inside C3DGS's process (extends `e3r_hooks.Hooks`), installed by the wrapper's `--defer_eval` (the probe), `--fork CONFIG` or `--eval_npz NPZ`: rows 2, 2b, 3, 4, 5 at the colour call; `join_features`' inputs captured; the model, quantizers and RNG copied when `compress_gaussians` returns; at the save, `run_vq`'s frame gives `scene` and the parameters and its global `render_and_eval` is replaced by the fork's phase (every row restored from the copy, installed, checked, hashed and saved; then every row evaluated; then rows 1, 2, 5 fine-tuned from the copy); per-row time, GPU peak and host RSS; the report written after every row |
| `e4p_ogc.py` | OGC at run time from a pinned clone (`49ccae72`; never copied or bundled): `ensure_clone` (HEAD check), `load_vq` (as `ogc_vq`), `ogc_codebook` (rows 2 / 2b, their host's call), `plan_deps` (pip `--dry-run --report` against the session; a replacement skips Table 19, else `--no-deps --target`), `prepare_data`, `run_table19` (their `gram.py`, `shfit.py`, `run_exps.py --stage core`), the `exact_gram` subcommand (their `plugin.observation_gram`, its own process), `compare_gram` (Amendment 15 f's measures) |
| `build_gn_e4p_bench.py` / `gn_e4p_bench.ipynb` | E4p notebook, Kaggle title "E4p C3DGS fork pilot" (build output; edit the builder, never the JSON); bundle `E4p_bundle.zip`, arcname `gn4p/`. E0's-E3r's notebooks are left exactly as they ran |
| `gn_e4_note_i/` | Amendment 15 note i's scripts (`header_read.py`, `feas7.py`, `cost7.py`, `15f263a7`), the recorded header read (`header_read.json`) and their outputs; `feas7.py` and `cost7.py` regenerate their JSONs byte-identical, `header_read.py` re-reads the archive (network) |
| `gn_e4q_scene.py` | E4q (Amendment 16 b-c, note i), one job per scene (train, treehill): INRIA's members (treehill through note i's pins, `INRIA_PINS`), the dataset (E3p's path), the OGC clone (HEAD checked); treehill's `cfg_args` and loaded size checked against note i's 1267 x 832 before any C3DGS run, its runs on the CPU from the start; the probe run, E3r's harness phase (`rho_cv`), `lam_cv` (OGC at six `lam` on the probe's set with the even-view metric, scored on the odd views), note ii (E4p's); two default-point processes with the 13 rows (seed 0 on train with the chunk check), the probe's evaluation after the first; on train the best ladder row and the sweep (j = -2, -1, +1, +2); `summarize` (no verdict) |
| `e4q_hooks.py` | E4q's fork inside C3DGS's process (`E4qHooks`, a subclass of E4p's `ForkHooks`, chosen by `e4p_hooks.install` when the fork config says `"e4q": true`): `gnvq_cv`, the ladder and `lad_all` through `e3r.run_gn_vq` with `e4q.ladder_options`, `ogc` / `ogc_lamcv` at chunk 25,000; each table's range against its grid; `lad_all`'s labels against `ogc`'s; the chunk check; no fine-tuning |
| `build_gn_e4q_bench.py` / `gn_e4q_bench.ipynb` | E4q notebook, Kaggle title "E4q C3DGS dissection" (build output; edit the builder, never the JSON); bundle `E4q_bundle.zip`, arcname `gn4q/`. E0's-E4p's notebooks are left exactly as they ran |
| `gn_e4q_note_i/` | Amendment 16 note i's scripts (`header_read.py`: network, range requests only; `feas.py`: offline, regenerates `feas.json` byte-identical) and their outputs (`e418fd75`) |
| `gn_e4q/gn4q/` | the E4q bundle, unpacked unchanged (14 files; zip 482,024 bytes, SHA-1 `5c01b30d`; `1d986d1a`); FINDINGS section 17 quotes it |
| `gn_e5p_scene.py` | E5p (Amendment 17 c, e, h), train only, one job: INRIA's members (E3p's pins), the dataset (E3p's path), the OGC clone (HEAD checked); no probe run and no cross-validation; E3r's harness phase with the full-train-view GN pass only (`gn_kinds`); note ii (E4p's); four processes from `e5.E5P_PROCESSES` (j = 0 seeds 0 and 1, the second with `--data_device cpu` forced; j = -1 and +1), each through the wrapper's `--fork` and `--eval_device_fix`; one status rule (`e5.row_status`); E4q's attempt rules with a per-process device; `summarize` (no verdict: the j = 0 differences, BD over three points, C3DGS's evaluation per process, the OGC rows' host memory) |
| `e5_hooks.py` | E5's fork inside C3DGS's process (`E5Hooks`, a subclass of E4p's `ForkHooks`, chosen by `e4p_hooks.install` when the fork config says `"e5": true`): `ogc_plain`, `ogc_scalar` and `ogc_gram` through `e4p_ogc.ogc_codebook(..., metric=)` at chunk 25,000, `lam` 1e-3; each table's range against its grid; fine-tuning from each row's own table; no GN-VQ |
| `build_gn_e5p_bench.py` / `gn_e5p_bench.ipynb` | E5p notebook, Kaggle title "E5p OGC dissection pilot" (build output; edit the builder, never the JSON); bundle `E5p_bundle.zip`, arcname `gn5p/`. E0's-E4q's notebooks are left exactly as they ran |
| `build_gn_e5s_preflight.py` / `gn_e5s_preflight.ipynb` | E5s notebook, Kaggle title "E5s OGC source preflight" (build output; edit the builder, never the JSON; `6f8caaf1`): a source check before Amendment 18 note 3, not an experiment. Clones the branch, runs `e4p_ogc.preflight` (with `manifest_path`, the verified copies' file list in `/tmp` for the guard) against the URL and `/kaggle/input`; writes `gn5s_ogc_preflight.json` and `gn5s_env.json` (git's version, the uid, the attached copies' owners); bundle `E5s_bundle.zip`, arcname `gn5s/`, behind E5p's guard plus a refusal of any commit author or committer line. No install, no GPU, no scene data, no OGC row; accelerator None, Internet on, only "E5p OGC source 49ccae72" attached |
| `gn_e5s/gn5s/` | the E5s bundle (`E5s_bundle.zip`, 1,054 bytes, SHA-1 `98a307be`), unpacked unchanged (2 files, `631e3c7b`): url ok, dataset ok (kind `dir`), `first_ok` url; git 2.43.0; uid 0 against the copy's 65534; Amendment 18 note 3 quotes it |
| `e5_scenes.py` | E5's seven gate scenes (Amendment 17 d, Notes 1-2): note i's 21 pins and 7 splat counts, Note 1's start devices (drjohnson on the CPU) and covered loaded sizes and views (with the `-r -1` contingency rows), the data factors (Deep Blending 1, Note 2 C4), Deep Blending's members in tandt_db.zip, `cfg_check` (drop only on `sh_degree` != 3; `eval` = False flagged), `loaded_size_check` (W x H and the view count from `cameras.json` against Note 1), `RERUN_NOTES` (17 i, empty) |
| `e5_data.py` | Deep Blending's download (`db/<scene>/{images,sparse}` of tandt_db.zip by range requests; an injectable opener) and `ensure_data`'s dispatch for the seven scenes |
| `gn_e5_scene.py` | E5's job, one scene per process (E5p's with E5's rules): pins, `cfg_args` and loaded-size checks (dropped before starting), the dataset, OGC's source chain (`derived` allowed, `impl` per row), the harness and note ii, the four processes of `e5.E5_PROCESSES` on the scene's start device with `e5.process_action` (17 d, 17 i, Note 2 C9); the deadline leaves a process unsettled for a later session (C6); Note 4's guard defers a process whose high estimate exceeds the time left, with the scene's later ones, and a run the deadline's timeout ends is `deadline_cut` (deferred whole; its measured values kept report only in its attempt record; `.npz` / `.ply` deleted); every row records its session and image (`e5.image_key`) and its npz2ply call (`npz2ply_log`, report only); a later session recomputes the 16 x 16 metric when its cache is gone (`gn_history`); `summarize` writes per-scene parts only, no verdict (C5) |
| `build_gn_e5_bench.py` / `gn_e5_bench_S1.ipynb` / `gn_e5_bench_S2.ipynb` / `gn_e5_bench_S3.ipynb` | E5's notebooks, one per session (C8: titles "E5 OGC replication gate S1" / "S2" / "S3", bundles `E5_bundle_S1.zip` / `_S2` / `_S3`, `_a<k>` for a 17 i rerun, arcname `gn5/`); build output, edit the builder. Note 4's carry-over: restored scenes with a process not settled run after a one-lane session's own lane. The preflight first; restore (every `wheels/`, earlier E5 outputs of this attempt scene by scene); install; the C3DGS build; the lanes from `kaggle/e5_sessions.json` (Note 4 commits it), one GPU per lane, one scene at a time below Note 1's 33.66 GB of RAM (C11); a summary without verdict; the bundle guard |
| `e5_sessions.json` | Amendment 17 Note 4's session assignment (plan A), read by E5's notebooks |
| `gn_e5p/attempt1/gn5p/`, `gn_e5p/attempt2/gn5p/` | E5p's bundles, unpacked unchanged: attempt 1 (6 files, `a56a0bcf`, no data), attempt 2 (9 files, `8eadc81e`); FINDINGS section 18 quotes attempt 2 |
| `gn_e5/S1/gn5/`, `S2/gn5/`, `S3/gn5/` | E5's three session bundles (15 / 18 / 22 files; `9a90dabb`, `1710cc8a`, `88b5ebed`), cumulative (later sessions carry earlier scenes byte-identical); FINDINGS sections 19-20 quote them |
| `e6_scenes.py` | E6's scenes, processes and rows (Amendment 19, note 1): the two parts' scene sets, INRIA pins (flowers' from `gn_e6_flowers/`), covered sizes, start devices, rows per part |
| `gn_e6_scene.py` | E6's job, one scene per process: `gn_e5_scene.py` with only pinned lines changed (`test_gn_e6_scene_diff_is_pinned`); E5's files byte-identical by test |
| `e6_sessions.json` | Amendment 19 note 1's session plan (S1-S3 part (b), S4-S5 part (a)) |
| `e7_scenes.py` / `e7_hooks.py` / `gn_e7_scene.py` / `e7_sessions.json` / `build_gn_e7_bench.py` / `gn_e7_bench_S1.ipynb` to `S11` | E7 (Amendment 20, note 1): the scenes, processes, halves, rows and arms; the arms inside C3DGS's process through `e4p_hooks`' per-row hook (own grids, guard, logs); the job (E6's, diff pinned; `--halves`); note 1's eleven sessions; the notebooks "E7 OGC FT-dissection S#" (bundles `E7_bundle_S#.zip`, arcname `gn7/`; build output, edit the builder). `bench/gn/e7.py` is the verdict, `bench/gn/e7_estimate.py` note 1's estimate, `bench/gn/dryrun/dryrun_gn_e7.py` the dry run |
| `build_gn_e6_bench.py` / `gn_e6_bench_S1.ipynb` to `gn_e6_bench_S5.ipynb` | E6's notebooks (titles "E6 OGC FT-curves S1"-"S3", "E6 OGC descriptive S4"-"S5"; bundles `E6_bundle_S#.zip`, arcname `gn6/`); build output, edit the builder |
| `gn_e6_flowers/` | flowers' header read (`header_read.py`, `header_read.json`; Amendment 19 note 2) |
| `gn_e6/S1/gn6/` to `gn_e6/S5/gn6/` | E6's five session bundles (15 / 18 / 22 / 12 / 13 files; `87cc6a59`, `94551278`, `13a95aa1`, `9ce9b36e`, `6ff4877e`), unpacked unchanged, file names kept from E5 (`gn5_*`); S1-S3 part (b) (FINDINGS sections 21-22), S4-S5 part (a) (section 23) |
| `../paper/CLAIMS.md` | the claims ledger: 67 rows (groups A-G), the gaps, the conflicts and the candidate headlines; every number FINDINGS' |
| `HANDOFF.md` | this file |
| `run2/tilequant/` ... `run5/tilequant/` | results bundles (`results_bundle.zip` contents); each session restores the previous one, so files repeat (git stores them once). In `run5/`, `run5_tt_table.csv` and `rd_run5.png` were regenerated locally after the label fix `1b4d40f8` (see FINDINGS sources); the downloaded original is `~/Downloads/results_bundle (3).zip` |
| `PREREG_GN.md` | E0 / E1 pre-registration (`bench/gn-vq`): G0 rule, validity checks, exploratory scope, G1 for E1. Amendment 1: the toy check. Amendment 2: G0 over 9 codebooks per scene with tie-exempt pairs, and exact-assignment refines instead of the shortlist one. Amendment 3: the G0 verdict is the ranking alone (the ratio is reported as calibration), the end-to-end exactness check, the lifted-check criterion v2, and a proximal rise invalidating that variant instead of stopping. Amendment 4: the toy and end-to-end scenes are committed fixtures with pinned hashes (a correction: the CUDA toy check would have drawn a different scene from the simulated one), end-to-end preconditions read from gsplat's render, and a report-only probe-noise diagnostic. Amendment 5 (after G0 passed, before any E1 code): E1's GN-VQ variant, the one-sided size matching that G1's last sentence delegates, the reported secondaries and the exploratory ablations. Amendment 6 (2026-09-21, before any E1 run): two more exploratory rows, GN-VQ at ridge `eps` = 1e-3 and 1e-2, seed 0 at K = 65,536 on both scenes, not judged by anything; and the final codebook's own quantizer range logged beside the warm start's. Amendment 7 (2026-09-21, after E1's results, before any E2 code): G1 failed as pre-registered and is not amended; the project's deviation, stated as one (it continues on Amendment 5 d's rate-distortion evidence; garden and bicycle become development scenes); E2's variant (eps = 1e-2, 20 iterations), 9 held-out scenes, 4 configs x 4 K, G2a (gate) and H2b (reported). Amendment 8 (2026-09-21, before any E2 data): G2a's mean is over all 9 held-out scenes, a scene without a defined BD-rate entering with a substitute (a: `gn_vq` reaches the baseline's best PSNR for fewer bytes; b: the reverse; c: 0%), so it is always defined; exploratory `gn_vq_eps1e4` rows on garden and bicycle, not judged. Amendment 9 (2026-09-22, after E2's results, before any E2b code): from E2b on, BD measures are computed with the domain-scaled fit (`g2.bd_rate_scaled` / `bd_psnr_scaled`; the pre-registered quantity is unchanged, E2's values stand); E2b, exploratory with a pre-stated criterion: E2's GN-VQ with `M_i + rho tr(M_i)/15 I` in assignment and update, rho chosen by train-view cross-validation, on treehill, flowers and train with garden as the control (those three become development scenes). Amendment 10 (2026-09-25, before any E2b data): E2b's scenes become treehill, flowers and stump (the largest train-to-test growth of the gn_vq / `lloyd_trace` dMSE ratio; Amendment 9's PSNR ratio mixed in the cross term with the model's own error), train dropped (it stays a development scene); E2b also runs its own rho = 0 full-`M` rows, checked against E2's `gn_vq` rows; a fidelity criterion on test dMSE (R below its own rho = 0 in >= 5 of 6 cells, treehill's R at K = 65,536 below 1; garden within 5%); Amendment 9's PSNR criteria reported alongside with the cross-term caveat; neither gates. Amendment 10 f (2026-09-26, before any E2b data): a claim that the floor works needs both the fidelity verdict and the garden control. Amendment 11 (2026-09-26, after E2b's results, before any E2c code): E2c, `gn_vq_cvfloor` (E2b's floor at `rho_cv` from the grid {0, 1e-3, 1e-2, 1e-1, 3e-1, 1, 3}, final codebook on E2's full `M`) on bonsai, counter, kitchen, room and truck, all gate scenes, K = 1,024-65,536, E2's rows as comparators and E2's warm starts with no fallback; gate G2c (BD-rate < 0 against `lloyd_trace` on all 5, mean BD-rate <= -5% against `lloyd_wopa_area`, BD-PSNR >= -0.01 dB against E2's `gn_vq` on every scene; domain-scaled fit). Amendment 13 (2026-09-28, after E3p's results, before any E3q code): E3q, an engineering smoke test of the C3DGS host on train with no verdicts: C3DGS `2a234af5` into the session's Python (no venv: no `ensurepip`) with `--no-deps`, every README deviation recorded, two pre-registered fallbacks (a current `plyfile`, a `<cstdint>` retry); its own `compress.py` with and without its 5k fine-tuning; sizes in MiB and MB, its own metrics, protocol ii on the decoded model, time and memory; C3DGS's published Table 9 as a sanity check. Amendment 13 g (2026-09-28, a note after E3q's attempt 1, before any attempt-2 code): attempt 1 failed in C3DGS's `extract_rot_scale` (`torch.linalg.eigh`, 3x3 float32, one batch of up to 1,030,604 on train); for attempt 2 the wrapper replaces `torch.linalg.eigh` and `torch.Tensor.det` with `batched.py`'s chunking (8,192 per call, halving on refusal, every reduction recorded), C3DGS unedited, recorded as a deviation, with a report-only float64 CPU check on a sample of the actual inputs; `det` was added by Dace's decision after the diagnosis. Amendment 14 (2026-09-29, after E3q's results, before any E3r code): E3r, an engineering pilot of the C3DGS host on train and bicycle with no verdicts; the planned 16 x 16 metric extension (bands 0-3, floor tr / 16) and how GN-VQ sits in C3DGS (after C3DGS's own vq_features, its int8 table quantizer, SH-only cross-validation, the final codebook inside the injected run); C3DGS's baseline at K = 1,024-65,536, the colour threshold 0.6e-6 x 3^j on train only (by the pre-run estimate), the colour-quantized trace share, GN-VQ injected at K = 4,096, and on train with 5k fine-tuning; failures, an out-of-memory retry, a deadline. Amendment 14 f (note, before any E3r code was committed): every E3r run seeded with 0 as C3DGS's own safe_state seeds, because compress.py seeds nothing. Amendment 14 g (note, after E3r's code was pushed, before any E3r run): a GPU-memory check from the code puts C3DGS's own sensitivity pass on bicycle at 11.80-17.05 GB, so every C3DGS step runs on train only, bicycle measures its 16 x 16 GN passes, and E3r's own steps hold one device copy of the metric. Amendment 14 h (2026-09-30, note, before any E3r run): a report-only pruned-splat trace count on train (C3DGS's prune mask from the probe run against tr(M16) == 0 exactly), bearing on rasterizer visibility agreement, not render parity. Amendment 12 (2026-09-27, after E3's scouting, before any E3p code): E3p, an exploratory engineering pilot with no verdicts, on INRIA's 30k checkpoints of bicycle and train only (Deep Blending and bonsai, counter, kitchen, room, truck untouched), the archive members pinned (offset, sizes, CRC32); two evaluation protocols; one GPU copy of `M`, method-neutral; step costs; a C3DGS build check; the 7-`rho` grid kept for E3; planned with their own pre-registrations: the C3DGS comparison (primary without fine-tuning, secondary with C3DGS's 5k-iteration fine-tuning) and INRIA's protocol for E3's cross-paper comparisons. Amendment 15 (2026-10-01, after E3r's results and the OGC related-work notes, before any E4p or E4 code): E4, a gate inside C3DGS on INRIA's bonsai, counter, kitchen, room, truck, drjohnson and playroom, with one forked C3DGS process sharing warm start, keep mask and geometry VQ across its rows (C3DGS's own VQ, OGC's `gram_kmeans` on our 16 x 16 metric as their host calls it, GN-VQ at rho = 0, the scalar tr(M) weighting, GN-VQ at `rho_cv` from a per-scene probe run, and a report-only OGC row at `lam` 1e-6), 3 processes per scene; co-primary D1 (`rho_cv` minus rho = 0) and D2 (`rho_cv` minus OGC) on protocol-ii test PSNR at K = 4,096, each passing on mean > 0, >= ceil(0.7 n) scenes positive and mean > 2 SE_noise, n >= 5; descriptive secondaries (pre- and post-fine-tuning differences, Gram vs scalar, per-array bytes and index entropy, a later threshold-sweep BD); E4p, the same on train with OGC's Table 19 code check and an exact-Gram comparison; the header-read rule; the order and session rules. Amendment 16 (2026-10-02, after E4p's results, before any E4 code ran on a gate scene and before any E4q code): E4 withdrawn (D1 about 0 on train; D2 compares unequal effective codebooks at equal K); E4q, exploratory, on train and (if it fits and can be fetched) treehill: a one-factor ladder from the frozen GN-VQ toward OGC plus `lad_all`, OGC's `lam` by cross-validation, two default-point processes, a colour-threshold sweep on train with BD; the reserved-memory fix; OGC's chunk 25,000. Amendment 17 (2026-10-06, after E4q's results, before any E5p or E5 code): GN-VQ retired from any gate; a replication and dissection of OGC inside C3DGS with rows `c3dgs`, `ogc_plain`, `ogc_scalar`, `ogc_gram` (their `gram_kmeans` under its three metrics, `lam` 1e-3, chunk 25,000); E5p on train (j = 0 in two processes, the second with its images forced onto the CPU; j = -1 and +1; fine-tuning of `c3dgs` and `ogc_gram`); E5 on the seven untouched scenes, primaries P1 = BD-PSNR(`ogc_gram` vs `c3dgs`) and P2 = BD-PSNR(`ogc_gram` vs `ogc_scalar`) over three points; C3DGS's evaluation on the CPU fixed by a wrapper hook; host-memory rules (h), failures before a gate scene's results (i), the Deep Blending data path exercised only through a stand-in before E5 (j). **Never edit a rule after results exist**; add a dated amendment instead. |
| `gn_e0/gn/` | the E0 results bundle, unpacked as downloaded (22 files); FINDINGS section 8 quotes it |
| `gn_e1/gn1/` | the E1 results bundle, unpacked as downloaded (28 files); FINDINGS section 9 quotes it |
| `gn_e2/gn2/` | the E2 results bundle, unpacked as downloaded (91 files); FINDINGS section 10 quotes it. E2b's analysis cell reads its comparator rows from here |
| `gn_e2c/gn2c/` | the E2c results bundle, unpacked as downloaded (179 files, `b1163f24`); FINDINGS section 12 quotes it |
| `gn_e2b/gn2b/` | the E2b results bundle, unpacked as downloaded (80 files, `a3c0099a`); FINDINGS section 11 quotes it |
| `gn_e2/bd_sensitivity.json` | post-hoc sensitivity of E2's BD measures (`bench/gn/bd_sensitivity.py`, from the bundle only): the reproduction within tolerance, the exact cubic, PCHIP, the shN stream alone, monotonicity and sign-disagreement flags |
| `gn_e2b_scene.py` | E2b, one scene per process (Amendments 9 b and 10): per K, `gn_vq_floor_cv` at the four rho (floored `M` from the even-indexed train views, scored by dMSE on the odd-indexed ones), then `gn_vq_floor` at the four rho (floored full `M`, evaluated like E2's rows; rho = 0 reproduces E2's `gn_vq`); warm starts and `M` from E2's caches with recorded fallbacks; imports E0-E2's modules unchanged; resumable per (config, K, rho) |
| `gn_e2c_scene.py` | E2c, one scene per process (Amendment 11): per K, `gn_vq_cvfloor_cv` at the 7 rho (floored `M_even`, scored by odd-view dMSE), then `gn_vq_cvfloor` on E2's full `M` at `rho_cv` (the CV rows' argmin, read back from the CSV), evaluated like E2's rows; E2's `M` and warm starts only, no fallback; imports E0-E2b's modules unchanged; resumable per (config, K, rho) |
| `build_gn_e2c_bench.py` / `gn_e2c_bench.ipynb` | E2c notebook (build output; edit the builder, never the JSON). E0's-E2b's notebooks are left exactly as they ran |
| `build_gn_e2b_bench.py` / `gn_e2b_bench.ipynb` | E2b notebook (build output; edit the builder, never the JSON). E0's, E1's and E2's notebooks are left exactly as they ran |
| `gn_e2_scene.py` | E2, one scene per process (Amendment 7): `upstream_l1`, `lloyd_wopa_area`, `lloyd_trace` and `gn_vq` (eps 1e-2, 20 iterations) at K = 1,024-65,536, seed 0, plus `uncompressed`; `--configs gn_vq_eps1e4` adds Amendment 8's exploratory rows (garden and bicycle only). Checks the checkpoint's pinned sha1 first, downloads and later deletes its own scene, reuses E0's / E1's modules unchanged; resumable per (config, K) |
| `build_gn_e2_bench.py` / `gn_e2_bench.ipynb` | E2 notebook (build output; edit the builder, never the JSON). E0's and E1's notebooks are left exactly as they ran |
| `gn_e1_scene.py` | E1, one scene per process: the G1 baseline and GN-VQ at K = 65,536 for seeds 0-2, the two secondary weightings, the seed-0 K grid, the two ablations and an `uncompressed` row. Reuses E0's GN cache; resumable per (config, K, seed) |
| `build_gn_e1_bench.py` / `gn_e1_bench.ipynb` | E1 notebook (build output; edit the builder, never the JSON). E0's notebook is left exactly as it ran |
| `gn_e0_scene.py` | E0, one scene per process: render parity, GN pass (`gn_cache/<scene>.pt`), spectrum, Spearman, the 9 G0 codebooks (predicted vs measured, test and train GT metrics, reproduction fields at K = 65,536), the lifted-assignment check (gates only the refines), the ridge / proximal refines (a proximal rise marks that row invalid). Resumable per (scene, config, K, seed). |
| `build_gn_bench.py` / `gn_bench.ipynb` | E0 notebook (build output; edit the builder, never the JSON) |
| `../bench/gn/` | `sh_basis.py`, `gn_metric.py`, `batched.py` (chunked batched linalg and the finite check; the fix for the first Kaggle crash), `diagnostics.py` (spectrum, Spearman, predicted / measured, lifted exact assignment and its check, refines, end-to-end exactness check; since E3r the coefficient count is read from the metric's packed width, 15 or 16, and nothing changed at 15), `e3r.py` (E3r: C3DGS's int8 colour-table quantizer, GN-VQ with the floored 16 x 16 metric, the colour dMSE, the trace shares), `e3r_estimate.py` (Amendment 14 e's pre-run estimate and g's), `e3r_memory.py` (Amendment 14 g's memory check), `dryrun/fake_c3dgs/` (a CPU stand-in with C3DGS's call structure, for E3r's tests and dry run; since E5p its `render_and_eval` has C3DGS's shape, and with `E3R_FAKE_DEVICES=1` its renders and images carry emulated devices, so `--data_device cpu` raises C3DGS's own error without Amendment 17 e.2's fix), `g0.py` / `g1.py` / `g2.py` (the G0, G1 and G2a / H2b rules as code), `gn_vq.py` (E1's variant and the codec's quantizer; `report_metrics` adds reporting only), `e2b.py` (E2b's floored metric, selection, the fidelity and PSNR criteria, the rho = 0 reproduction check and the Spearman), `e2c.py` (E2c's grid, `rho_cv`, G2c and its reported items), `metric_store.py` (E3p's one-GPU-copy layout of `M`, Amendment 12 a: host metrics, one floored device buffer, `HostMetric` reads for `quad_form`; bit-identical to E2c's path on the CPU), `bd_sensitivity.py` (E2's BD measures reproduced, the 50-digit exact cubic, PCHIP, the shN stream), `check_s11.py` to `check_s17.py` (re-check every number in FINDINGS sections 11-17 against the committed E2b, E2c, E2, E3p, E3q, E3r, E4p and E4q bundles), `check_s18.py` (section 18, E5p) and `check_s19.py` (section 19, E5: the three session bundles, the combiner and an independent BD fit), `check_s20.py` (section 20, E5's secondaries), `check_s21.py` (section 21, E6 part (b)'s verdict: the three part (b) bundles, its own `numpy.polyfit` BD beside `e6.py b` and the sessions' `per_scene_parts`), `check_s22.py` (section 22, E6 part (b) descriptive), `check_s23.py` (section 23, E6 part (a): the S4 and S5 bundles and E5p's train rows); exit 0 = no failure; `e6.py` (E6's verdict (part b) and reader (part a), importing `e5.py`'s pieces), `e6_estimate.py` and `e6_feasibility.py` (Amendment 19 note 1's tables, reproduced by test); all run by pytest, `e3p_estimate.py` (FINDINGS section 13's post-hoc cost estimate for the frozen method at 4 K on the 13 INRIA scenes, from E3p's, E2c's and E2's files), `e4p.py` (E4p's pure pieces: the rows and OGC's call, the fork's state copy / restore / hash, the RNG states, row 4's isotropic metric, `.npz` bytes and index entropy, Amendment 15 c's components, note ii's geometry, coverage and power check, `HostRss`, the attempt rules), `e4q.py` (E4q's pure pieces, Amendment 16 b-c: the rows, the ladder's specs and `run_gn_vq` options, OGC's draw and reseeding in GN-VQ's code, the per-part clip, the `lam` and best-ladder selections, the table range against the int8 grid, the pooled-MSE PSNR, labels agreement, the chunk check, BD, the attempt rules), `e4q_estimate.py` (Amendment 16 e's runtime estimate, from E4p's measured parts), `e5.py` (E5p's and E5's pure pieces, Amendment 17: the rows and OGC's three metrics, E5p's and E5's processes, the one status rule, C3DGS's evaluation record, BD over three points, the attempt rules; E5's verdict (Note 2: a missing P enters P_bar as 0 with its reason, every compared value rounded to 9 decimals, incomplete > fail > pass) and secondaries; `process_action` (17 d, 17 i, C9; deadline-cut attempts left out, Note 4); `deadline_guard`, `is_deadline_cut`; `image_key`), `e5_estimate.py` (Amendment 17 g's runtime estimate, from E4q's measured parts; Note 4's `scene_parts`, `cpu_ratio`, `process_high_s` and `lane_times`), `e5_verdict.py` (E5's verdict, computed locally over every session's committed bundle, Note 2 C5: rows merged by (scene, config), a conflicting row in one attempt refused, a higher attempt replacing a scene; drops from the metas; `e5.verdict` plus the per-row measures, fidelity per angle, 18 d per process, where each scene ran), `e5_feasibility.py` (Amendment 17
Note 1's arithmetic: note i's C3DGS model with OGC's chunk at 25,000, the start devices, the contingency `-r -1` sizes,
the job's own steps as per-splat and per-pixel parts solved from E5p train and E4q treehill, the host peaks at the
start device and after a CPU retry with the calibration margin, the pairs under 0.8 x RAM; no data read); `gn_vq.gn_vq` takes E4q's opt-in options (`update`, `clip_bounds`, `after_update`, `final_float_assignment`, `assign_fn` / `update_fn`) and `diagnostics.update_centroids` the `ridge_mean` variant, the frozen path bit-identical, `selftest.py` (the notebook's smoke tests; `--device cpu` is the CPU stand-in), `fixtures/` (the committed toy and end-to-end scenes, `.npz` + `.json`, Amendment 4) and `make_fixtures.py` (wrote them), `toy_render.py` (CPU renderer for tests), `toy_noise.py` / `.json` (Amendment 1), `ogc_derived.py` (every part derived from OGC's `vq.py`, PolyForm Noncommercial with its notices; `gram_kmeans_ours`, Amendment 18 d, e), `test_gn.py` (206 tests at `d3656c39` with `GN_OGC_SRC` set; four, `lad_all` and `gram_kmeans_ours` against OGC's released `gram_kmeans`, OGC's metric modes and the source chain with their copy, need a clone in `GN_OGC_SRC` and skip without it), `dryrun/` (`fake_env.py` with the shared CPU stand-in, the E0, E1, E2, E2b, E2c, E3p, E3q, E3r, E4p, E4q, E5p, E5s and E5 dry runs (E4p's, E4q's, E5p's, E5s's and E5's need OGC's clone, `GN_DRYRUN_OGC_SRC` or GitHub; E5s's takes `GN_DRYRUN_OGC_WRAPPED` for the real upload), the writer-parity check and `check_chunked_distance.py`, E2c's path with the chunked `direct_distance`; `fake_db.py`, the Deep Blending stand-in (tandt_db's `db/<scene>` layout, synthetic images and COLMAP model, an INRIA-style `cameras.json`); not collected by pytest) |
| `.gitignore` | ignores only the 64 run-5 bundle files that were unpacked flat into `kaggle/` by hand (anchored names; nothing deleted; the committed copy is `run5/tilequant/`) |

CPU dry runs are **not in the repo**. They live in the scratchpad of session `51b5c32d`:
`C:\Users\Dace\AppData\Local\Temp\claude\F--\51b5c32d-122a-4650-8d8a-533b96ba5785\scratchpad\ref\dryrun_*.py`
(run with `F:\gsplat\.venv\Scripts\python.exe`, `PYTHONIOENCODING=utf-8`): `dryrun_sweep`, `dryrun_analysis`,
`dryrun_notebook`, `dryrun_shn`, `dryrun_shn_analysis`, `dryrun_notebook_shn`, `dryrun_run3`, `dryrun_notebook_run3`,
`dryrun_run4_analysis`, `dryrun_run4`, `dryrun_notebook_run4`, `dryrun_run5_analysis`, `dryrun_run5`,
`dryrun_notebook_run5` (helpers: `dryrun_run3_rows.py`; the analysis dry runs read `..\r4\zip_listing.json`
and `..\r5\tandt_listing.json`, written by the `zip_listing.py` / `tandt_listing.py` next to them).
One-off checks in `..\r5\`:

- `check_identical.py`: defaults byte-identical to upstream main. Set `GSPLAT_REPO` to a checkout of
  the feat branch; it prints which module it imported and refuses any other.
- `check_parity.py`: library `weighted_kmeans` == the bench `lloyd`.
- `regen_run5_tables.py`: rebuilds `run5_table.csv`, `run5_tt_table.csv`, `run5_costs.csv` and
  `rd_run5.png` from the run-5 bundle with the current code, and recomputes the decision against the
  bundle.
- `run5_numbers.py`, `run5_sidecheck.py`: every run-5 number in FINDINGS and the PR draft.

Library tests:
- bench: `.venv\Scripts\python.exe -m pytest tests/test_compression.py` (52 passed, 1 skipped on CPU).
- feat branch: `tests/test_kmeans.py tests/test_compression.py` in a worktree of
  `feat/png-weighted-kmeans` (16 passed, 1 skipped: the CUDA test). The venv imports gsplat from the
  current directory, so run it from the worktree.

The run-4 / run-5 dry runs were updated for `run5_table(..., repo_csv=)` and now assert the
reference-row labels. Logs: `..\r5\after_fix_*.log`, all OK.

## Notebook

- **Config cell:** `RUN_MODE`, `ALLOW_WHEEL_BUILD`, `INPUT_ROOT`, `NOTEBOOK_T0`, scenes, and the helpers
  `sh`, `record_timing`, `run_on_gpus` (job i of a batch on GPU i, one CSV per scene), `run_gpu_queue`
  (next job on the first free GPU, `can_start` guard, no new job after a failure) and `write_bundle`.
- **Discovery cell (before any install):** walks `/kaggle/input` recursively for the anchors
  `results/`, `tilequant/` and `wheels/`, and restores all of them into `/kaggle/working`, least
  complete first, so the most complete output wins. In a resume mode it raises before any install if
  required inputs (or required rows) are missing, and prints the input tree.
- **Install cell:** uses a restored gsplat wheel whose key matches (gsplat/ tree + setup.py + torch +
  GPU arch). In a resume mode it never builds without `ALLOW_WHEEL_BUILD` (the build takes about
  73 min). Any change under `gsplat/` changes the key.
- **Run cells:** training, current-main gate and the cells of earlier runs are gated by `RUN_MODE`
  (if/else, never `raise SystemExit`).
- **Final cell:** writes `/kaggle/working/results_bundle.zip` (top-level csv/json/png files of
  `tilequant/`, arcname `tilequant/`).
- **Run modes:**
  - `full`: runs everything missing.
  - `run3`: needs the run-2 output.
  - `run4`: needs the run-3 output or a partial run-4 output, with the garden / bicycle rows it reuses.
    It reruns nothing from runs 1–3 and downloads no garden / bicycle data. It runs one queued
    `tilequant_run4.py` job per unfinished new scene of the current session in `run4_plan.json`. The plan
    is computed once and then fixed.
  - `run5` (default): needs the run-4 output or a partial run-5 output. Parity gate first (it raises and
    stops the run if the library does not reproduce the run-3 rows), then MipNeRF360 and Tanks & Temples
    jobs. **It builds the gsplat wheel** (about 73 min): run 5 changes `gsplat/`, so the restored wheel's
    cache key no longer matches. `ALLOW_WHEEL_BUILD` only gates run3 / run4. **Done** on 2026-09-18 in
    one session; no further Kaggle run is planned.
- **Kaggle steps:**
  1. Import the notebook from
     `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/tilequant/kaggle/tilequant_bench.ipynb`.
  2. Attach the previous session's notebook output as input.
  3. Set GPU T4 x2 and Internet on.
  4. Save & Run All.
  5. Bring back `results_bundle.zip`. It has landed in `~/Downloads` (sometimes as
     `results_bundle (1).zip`), not the repo, so search there.

## E0 notebook (`bench/gn-vq`, `kaggle/gn_bench.ipynb`)

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_bench.ipynb`.
2. Attach the **run-5 notebook output** as input. It has the garden / bicycle checkpoints, the seed-0
   sort caches (`tilequant/sweep/<scene>/cache`), the run-3 clustering caches
   (`tilequant/run3/<scene>/kmeans/<name>_s<seed>.pt`), `run3_results.csv` and the gsplat wheel. To
   resume a partial E0 run, also attach that session's output (`gn/`, `gn_cache/`, `gn_work/`).
3. Set GPU T4 x2 and Internet on.
4. Save & Run All.
5. Bring back `/kaggle/working/gn_bundle.zip` (look in `~/Downloads`).

**What it does:**

- **Restore:** copies only the garden / bicycle checkpoints, sort caches, run-3 caches,
  `run3_results.csv` and the wheel. It raises before any install if a checkpoint or sort cache is
  missing, and warns if the run-3 caches are missing; the configs are then re-clustered, and TorchPQ
  reproduces run 3 only to about 0.002 dB.
- **Install:** clones `bench/gn-vq`. It reuses the wheel if the key matches (it should: `gsplat/` and
  `setup.py` are unchanged since run 5), and builds with `MAX_JOBS=2` otherwise
  (`ALLOW_WHEEL_BUILD = True`). It installs torchpq + cupy only in case a TorchPQ clustering must be
  recomputed. PLAS is not needed: E0 uses the cached order with `use_sort=False`.
- **CUDA smoke tests** (`bench/gn/selftest.py --device cuda`) go to `gn/gn_selftest.json`.
  - **First, before anything is rendered:** the committed scene fixtures must hash to their pinned
    values (Amendment 4): `bench/gn/fixtures/toy_scene_seed0` (`gn_metric.TOY_SCENE_SHA256`,
    `1bb442ee...`) and `e2e_scene_seed0` (`diagnostics.E2E_SCENE_SHA256`, `103c99e0...`). On a
    mismatch nothing else runs and the script exits with `FIXTURE HASH MISMATCH`.
  - The G0 validity checks: `sh_basis` (`sh_basis.cuda_check`, max abs error < 1e-5 against
    gsplat's `spherical_harmonics`); `toy_exactness` (`gn_metric.toy_exactness`, Amendment 1, on its
    fixture); `e2e_exactness` (`diagnostics.e2e_exactness`, Amendments 3-4: on the 48 non-overlapping
    fixture splats with exact `s_iv` and the fixture's +-0.1 shN perturbation, predicted = measured
    unclamped dMSE to 1e-4; the overlapping variants are reported only).
  - `e2e_exactness` first checks its preconditions on gsplat's own renders: one splat per pixel;
    each splat's rendered colour (SH-render value / identity weight at a pixel only it covers) in
    (0, 1); covered pixels in (0, 1), uncovered exactly 0. If one fails, its `status` is
    `preconditions_failed`, nothing is compared, and the run stops with "the exactness claim does not
    apply ... not a prediction mismatch". Otherwise `status` is `pass` or `mismatch`.
  - If anything fails, the script exits non-zero and the notebook stops before the data download
    and the scene jobs.
  - `linalg_scale`, an **engineering check** that also stops the run but is **not** a G0 validity
    entry: the job's own batched linalg at the job's sizes and dtypes (`eigen_stats` over 1,000,000
    packed PSD float64 matrices, `update_centroids` over 65,536 systems for both variants), the path
    that crashed the first run. It reports any batch reductions the helper had to make.
  - Report-only, outside every verdict: the toy check's `noise_diagnostic` (exact `sigma_rel` of the
    64-probe estimate of the sum and the normal-approximation false-fail probability of the 5% rule),
    logged before the check is judged; `lifted_random`, the lifted fp32 vs direct float64 assignment
    on random data (criterion v2).
- **Jobs:** garden on GPU 0 and bicycle on GPU 1 in parallel (`run_on_gpus`), each running
  `kaggle/gn_e0_scene.py`. Each job:
  - checks **render parity** first: the direct `rasterization` call against `Runner.rasterize_splats`
    with the eval's keyword arguments; it raises if the max abs difference is above 1e-6;
  - runs the GN pass and caches it;
  - writes the spectrum and Spearman files;
  - runs the **9 G0 codebooks** (Amendment 2): `upstream_l1`, `plain_l2` and `lloyd_wopa_area` at
    K = 4,096, 16,384 and 65,536. The run-3 caches cover K = 65,536; the other K are clustered here
    and cached in `gn_work/<scene>/clusters/<config>_k<K>_s<seed>.pt`;
  - checks the **lifted assignment** (Amendment 3, criterion version 2): 10,000 random splats, evaluated
    over those with `tr(M_i) > 0`; excess = direct distance at the lifted fp32 argmin minus the
    exhaustive float64 minimum; pass needs `sum excess / sum d_min <= 1e-4` and
    `excess_i <= 1e-4 * scale_i` per splat, `scale_i = |c_i - m|^2_{M_i} + tr(M_i) max_k |q_k - m|^2`
    (`m` = the codebook mean of the fp32 shift). If it fails, **only the refines are skipped**
    (`refines_skipped` in the meta); the job goes on to the `uncompressed` row, and the notebook to G0
    and the bundle. The G0 rows are already written by then;
  - runs the two **exact-assignment refines** of `lloyd_wopa_area` K = 65,536 (`gn_refine_ridge`,
    `gn_refine_prox`; excluded from G0). If the proximal objective rises by more than 1e-6 relative at
    any step, the rise is logged and that row gets `valid` = False (the variant still runs its 3
    iterations and is written); everything else continues;
  - adds an `uncompressed` reference row.
- **After the jobs,** in the same cell's `finally`: each job's exit code and the last 200 lines of its
  log go into `gn/gn_e0_<scene>_log_tail.json`, and then the bundle is written. This happens whether
  or not a job failed, so a crash can be read from the bundle without the working directory.
- **G0 cell:** `bench/gn/g0.py` (Amendment 3) on the rows, with the validity dict (`sh_basis`,
  `toy_exactness`, `e2e_exactness`, parity per scene, reproduction of the run-3 `lloyd_wopa_area`
  K = 65,536 seed-0 row when that row exists). It writes `gn/gn_g0.json`, prints the calibration
  summary and the refines' lifted-check / validity state, and plots `gn/gn_g0.png`.

**G0 rule (Amendment 3; the ratio was part of the verdict in Amendment 2 and no longer is):**

- Within each K, the 3 config pairs on train and test views of both scenes (36 pair checks). A pair
  whose clamped measured errors differ by less than 5% relative is a tie and exempt; every other pair
  must be ordered by P as by D (equal P counts as misordered).
- Verdicts: `incomplete` > `invalid` > `fail` (any misordered non-tied pair) > `inconclusive` (fewer
  than 6 non-tied pairs) > `pass`.
- Reported, not judged (`calibration` in `gn_g0.json`): per codebook `P / D` on train and test views,
  clamped and unclamped, the train ratios flagged `calibrated` within 0.5-2x (inclusive), and the
  cross/diagonal term ratio `D_train_unclamped / P - 1`. The ranking on unclamped measurements is
  reported too (`raw`).
- If `inconclusive`: G0 is re-judged in E1 over the non-GN rungs only (upstream L1, `lloyd_w1`,
  `lloyd_wopa_area`, C3DGS-style weights), same rule (`g0.judge_g0(..., configs=...)`).

**Outputs** (`gn_bundle.zip`, arcname `gn/`):

- `gn_results_<scene>.csv`: one row per (config, K, seed): the 9 G0 codebooks, `gn_refine_ridge`,
  `gn_refine_prox` and `uncompressed`. Columns:
  - `valid` / `invalid_reason` (False only for a proximal variant whose objective rose);
  - P and, for the refines, `objective_unquantized`;
  - D train / test (clamped and raw) and the ratios;
  - full-pipeline test metrics and train metrics (`train_PSNR` / `SSIM` / `LPIPS`), and shN-only GT
    metrics;
  - bytes per file (`file_bytes` JSON) and the `shN.npz` members (`shN_centroids_bytes`,
    `shN_labels_bytes`);
  - the clustering source, timings, and the run-3 reproduction fields (K = 65,536 only);
- `gn_meta_<scene>.json`:
  - settings, render parity, and the GN pass (views, pixels, clamp fraction, visible splats,
    zero-trace splats);
  - `render_range`: per view set and channel, the fraction of pixels of the original eval render
    below 0 / above 1 before clamping;
  - `finite_check`: the non-finite entry counts of `M` (the guard before any linalg);
  - `lifted_check`: `criterion_version` (2), `n_sample`, `n_zero_trace_in_sample`, `n` (evaluated),
    `sum_excess_over_sum_dmin`, `max_excess_over_scale` (the worst per-splat relative excess),
    `n_excess_over_tol_scale`, `n_dmin_below_1e-3_scale`, `n_dmin_zero`, `max_excess_over_dmin` (the
    Amendment-2 measure, for reference), `same_index_fraction`, `pass`, `time_s`;
  - `refines_skipped`, only when a failed lifted check skipped the refines;
  - `metric_parity`: the train-metric code run on the test views vs `Runner.eval`;
  - timings;
- `gn_spectrum_<scene>.csv`, `gn_spectrum_hist_<scene>.csv`, `gn_spectrum_<scene>.png`;
- `gn_spearman_<scene>.csv`;
- `gn_refine_ridge_<scene>.json`, `gn_refine_prox_<scene>.json` (absent if the refines were skipped):
  - the objective after every assignment and update step;
  - per assignment: labels changed, splats kept by the guard, and the top-64 L2 share (all splats and
    `tr(M) > 0`);
  - `valid`, `invalid_reason`, `objective_rises` (each rise: iteration, step, before, after) and
    `monotone_rtol`;
  - the final unquantized and quantized objective, and times;
- `gn_selftest.json` (`device`, `fixtures`, `sh_basis`, `toy_exactness` with `noise_diagnostic`,
  `linalg_scale`,
  `e2e_exactness` with `status` and its `non_overlapping` / `overlapping` /
  `overlapping_shared_delta` cases, `pass`, `lifted_random`),
  `gn_g0.json` (verdict, `clamped` and `raw` pairs, `calibration`), `gn_g0.png`, `timings.json`.

**Bundle contents** (`/kaggle/working/gn_bundle.zip`; the top-level csv / json / png files of `gn/`,
22 files for the two scenes when both jobs finish, 18 if both skip the refines):

- `gn/gn_g0.json`, `gn/gn_g0.png`, `gn/gn_selftest.json`, `gn/timings.json`
- per scene (`garden`, `bicycle`): `gn/gn_results_<scene>.csv`, `gn/gn_meta_<scene>.json`,
  `gn/gn_refine_ridge_<scene>.json`, `gn/gn_refine_prox_<scene>.json`, `gn/gn_spectrum_<scene>.csv`,
  `gn/gn_spectrum_hist_<scene>.csv`, `gn/gn_spectrum_<scene>.png`, `gn/gn_spearman_<scene>.csv`,
  `gn/gn_e0_<scene>_log_tail.json` (the job's exit code and the last 200 lines of its log, written in
  cell 6's `finally` whether or not the job failed, so a crash is readable from the bundle alone)

**Not bundled** (`gn_cache/` and `gn_work/` are siblings of `gn/`, and the bundle takes only files at
the top level of `gn/`): `gn_cache/<scene>.pt` (M is 1,000,000 x 120 fp32 = 480 MB per scene) and
`gn_work/` (runner stats, E0 clustering cache, job logs). Nothing deletes them (the final cell removes
only `/tmp/gn_runs`), so they stay in `/kaggle/working` and a later notebook can attach this output to
resume. The dry run checks that the bundle holds no `gn_cache/` entry and that the caches are still
there after the bundle cell.

**Local checks** (no GPU):

- `.venv\Scripts\python.exe -m pytest bench/gn/test_gn.py`: 41 CPU tests, among them the chunked
  batched linalg helper against the unchunked call (eigvalsh / solve / cholesky / inv / inv_ex, zero
  and rank-deficient matrices, a batch that never divides evenly), its halving retry, the finite
  check, the routed call sites; the lifted
  argmin on N = 2,000, K = 256 with rank-deficient and zero M_i against brute force; the v2 lifted
  criterion (passes fp32 near-tie rounding on rank-deficient M_i where d_min = 0, fails a wrong
  assignment, both branches, the version re-run rule); the end-to-end exactness check on the CPU
  renderer, its failure on a 0.1% render mismatch, and a failed precondition reported as such and
  not as a mismatch; the fixtures (pinned hashes, provenance against a fresh CPU draw, both
  provenance modes, a hash mismatch or a tampered file stopping everything before any render);
  `sigma_rel` against Monte Carlo; the CPU selftest and its non-zero exits; clusters with
  `tr(sum M) = 0` keeping `q_old`; a proximal rise recorded, not raised; every G0 verdict path and
  degenerate case under Amendment 3. The suite also passes with `ATEN_CPU_CAPABILITY=default`
  (the provenance test then compares within 1e-5 and warns with the capability difference).
- `PYTHONPATH=F:\gsplat .venv\Scripts\python.exe bench/gn/selftest.py --device cpu --out <file>`: the
  smoke tests on the CPU stand-in (the venv has no installed gsplat; the script never puts the source
  tree ahead of an installed wheel, which matters on Kaggle).
- In the repo, `bench/gn/dryrun/`. Run them with the venv python from any directory; they find the
  repo from their own location.
  - `python bench/gn/dryrun/dryrun_gn_e0.py`: the whole job on a 4,096-splat toy with a fake runner
    and the CPU renderer (K = 16 / 32 / 64, TorchPQ stand-in). Stages: (0) `selftest.py --device cpu`
    as a subprocess, including the end-to-end check; (1) both scenes, bicycle with an injected
    proximal rise (row marked invalid, job finishes); (2) resume; (3) a parity failure; (4) the
    notebook's G0 and bundle cells (smoke cell before the data and job cells, `e2e_exactness` in the
    validity dict, no `gn_cache/` in the bundle, the invalid variant bundled with its flag); (5) the
    lifted check: a wrong assignment skips only the refines, a failed or other-version record is
    re-run on resume, a current pass is reused. It reads `kaggle/gn_bench.ipynb`, so rebuild the
    notebook first after builder changes.
  - `python bench/gn/dryrun/check_writer_parity.py`: E0's writer produces byte-identical files to the
    run-3 writer for the same codebook.

  Both pass. Scratch files go to a fresh system temp directory that is deleted on exit;
  `GN_DRYRUN_KEEP=1` keeps the dry run's directory for debugging.

**After the run:**

1. Unpack `gn_bundle.zip` into `kaggle/gn_e0/` and check the files against the zip, CR-insensitively.
2. Read `gn_g0.json` first. Its verdict is `pass` / `fail` / `inconclusive` / `invalid` /
   `incomplete`, from the ranking alone; `calibration` holds the ratios and cross/diagonal ratios.
3. Check `gn_meta_<scene>.json` (`lifted_check`, `refines_skipped`) and the refine rows' `valid` before
   quoting any refine number.
4. Then fill FINDINGS section 8 from the files.

G1 is not judged in E0. **Done for E0:** the bundle is committed under `kaggle/gn_e0/gn/`, the
verdict was `pass`, and FINDINGS section 8 quotes the files. Nothing in E0 is left to run.

## E1 notebook (`bench/gn-vq`, `kaggle/gn_e1_bench.ipynb`)

**Done (run 2026-09-20, bundle committed 2026-09-21): G1 failed, on the size rule, on all six seeds.**
The bundle is unpacked unchanged in `kaggle/gn_e1/gn1/` (28 files) and FINDINGS section 9 quotes it.
Nothing in E1 is left to run; the notebook stays as it ran. What follows is how it was run.

E1 judges **G1**: does GN-VQ beat `lloyd_wopa_area` at equal size? The variant, the size matching, the
secondaries and the ablations were fixed in `PREREG_GN.md` **Amendment 5**, after G0 passed and before
any E1 code; **Amendment 6** (2026-09-21, before any E1 run) adds two more exploratory rows and one
logging field. E0's notebook, builder and job are untouched.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e1_bench.ipynb`.
2. Attach the inputs in the table below.
3. GPU T4 x2, Internet on. Save & Run All.
4. Bring back `/kaggle/working/gn1_bundle.zip` (look in `~/Downloads`).

**Inputs to attach, and what each is for.** Nothing else is needed, and nothing else is read: the
restore cell copies only these.

| Attach | Required | What E1 takes from it, and why |
|---|---|---|
| the **run-5 notebook output** | yes | the garden / bicycle checkpoints (`results/benchmark_mcmc_1M_png_compression/<scene>/ckpts/ckpt_29999_rank0.pt`), the seed-0 PLAS sort caches (`tilequant/sweep/<scene>/cache`), the run-3 `lloyd_wopa_area` clustering caches for seeds 0-2 at K = 65,536 (`tilequant/run3/<scene>/kmeans`) and the gsplat wheel (`wheels/`). The restore cell raises before any install if a checkpoint or sort cache is missing; a missing run-3 cache only warns, and those configs are re-clustered with the source recorded per row |
| the **E0 notebook output** | no, but attach it | **`gn_cache/<scene>.pt` only** - the GN metric, so E1 skips the GN pass (`gm.CACHE_VERSION` is unchanged, so the key matches). Without it each job recomputes the metric, about 12 s per scene. **No E0 result row is taken from it:** E0 writes its rows into `gn/`, and its work into `gn_work/`, neither of which E1 restores |
| **this notebook's own earlier output** | only to resume | `gn1/` (the rows already measured, the GN-VQ reports, the meta) and `gn1_work/` (the E1 clustering cache and the job logs). Every row resumes on its own |

**E0's rows cannot reach E1's results,** although `gn_cache/` is shared and E0's whole output is
attached. Five independent layers, each covered by the dry run's stage (4):

1. `discover` matches only the directory names `gn_cache`, `gn1` and `gn1_work`. E0's results are in
   `gn/` and its work in `gn_work/`, which match nothing, so they are never copied;
2. for the `gn1` and `gn1_work` slots it additionally refuses any directory holding E0 result files
   (`gn_g0.json`, `gn_selftest.json`, `gn_results_<scene>.csv`), and says so;
3. after restoring, the cell raises **before any install** if an E0 result file is sitting in `gn1/`;
4. `gn_e1_scene.assert_e1_csv` refuses a `gn1_results_<scene>.csv` whose header is not E1's own (E0's
   header has `refine_variant` and the `run3_*` columns), **before any GPU work**, so a foreign file
   can never reach the resume set or the CSV;
5. the G1 cell calls `g1.check_rows`, which refuses any scene or config that is not E1's, and
   `write_bundle` bundles only E1's own file names (`gn1_*`, `gn_e1_*_log_tail.json`,
   `timings.json`), warning about anything else rather than raising - it runs in the jobs cell's
   `finally` and must not hide a job failure.

None of these deletes anything. `gn_cache/` is the one deliberately shared input and holds the GN
metric, not rows.

**What it does:** the same smoke tests as E0 (`bench/gn/selftest.py`: fixture hashes, SH, toy,
end-to-end, and `linalg_scale`), then one job per scene in parallel (`kaggle/gn_e1_scene.py`), then the
G1 cell.

**Rows per scene** (`gn1_results_<scene>.csv`, 21):

- `lloyd_wopa_area` at K = 65,536, seeds 0-2: G1's baseline, from the run-3 caches (a missing seed is
  reclustered and the row records `recomputed`);
- `gn_vq` at K = 65,536, seeds 0-2: the variant G1 judges;
- `lloyd_trace`, `lloyd_c3dgs` at K = 65,536, seeds 0-2: the secondary weightings, reported only;
- `lloyd_wopa_area` and `gn_vq` at K = 4,096 and 16,384, seed 0: the rate-distortion grid;
- `gn_vq_noclip`, `gn_vq_noqassign`: the exploratory ablations, seed 0 (Amendment 5 e);
- `gn_vq_eps1e3`, `gn_vq_eps1e2`: GN-VQ at ridge `eps` = 1e-3 and 1e-2, seed 0 (Amendment 6). They
  differ from `gn_vq` in that one number only; `VQ_CONFIGS` names the ridge per config and the job
  passes it instead of `--eps`, so the pre-registered row keeps `vq.RIDGE_EPS` = 1e-4;
- `uncompressed`.

The four exploratory rows are reported only. `g1.py` picks G1's rows, the secondary comparisons and
the rate-distortion curves by config name, so none of them can enter a verdict; a test adds them with
absurd numbers and asserts the whole verdict object is unchanged.

Every row logs predicted vs measured error on train and test, the quantizer's range and step, the
fraction of centroid coordinates outside the warm-start range, the objective before and after
quantization, and `writer_codes_equal` (the job raises if the writer's codes differ from the ones
GN-VQ quantized). Train-view SSIM and LPIPS are **not** computed; train PSNR is.

Two quantizer ranges per GN-VQ row (Amendment 6): `quant_mins` / `quant_maxs` / `quant_step` are the
**final** codebook's own - the range the codec uses when that row is written - and `warm_quant_*` the
**warm start's**, so the two read side by side. With the clip on the first is inside the second by
construction, which the dry run asserts. `ridge_eps` records the ridge the row used, and
`gn1_meta_<scene>.json` carries `gn_vq.ridge_eps_by_config`.

**G1 cell** (`bench/gn/g1.py` -> `gn1_g1.json`): the verdict (`incomplete` > `fail` > `pass`), the
per-seed size rule and PSNR differences, the dominance flags, the two secondary comparisons and the
rate-distortion curves with BD-rate (`gn1_rd.png`). Only the GN-VQ vs `lloyd_wopa_area` comparison at
K = 65,536 over seeds 0-2 can pass or fail G1.

**Outputs** (`gn1_bundle.zip`, arcname `gn1/`): `gn1_results_<scene>.csv`, `gn1_meta_<scene>.json`,
one `gn1_<config>_k<K>_s<seed>_<scene>.json` per GN-VQ row (its history, the clip's rejections, the
quantizer range and both objectives), `gn1_g1.json`, `gn1_rd.png`, `gn1_selftest.json`,
`gn_e1_<scene>_log_tail.json` and `timings.json`. `gn_cache/` and `gn1_work/` stay in
`/kaggle/working`.

**Cost:** the secondary weightings are two fresh Lloyd clusterings per seed at K = 65,536, which in E0
took 400-640 s each, so they dominate the run; everything else is the 19 evaluations and the GN-VQ
iterations (E0's refines were about 10 s per iteration at K = 65,536).

**Local checks:** `pytest bench/gn/test_gn.py` (56 tests) and
`python bench/gn/dryrun/dryrun_gn_e1.py` (the whole job on the toy: all 21 rows, a reclustered seed,
the writer codes, the GN-VQ reports with each row's ridge and both quantizer ranges, resume, the
notebook's G1 and bundle cells, and stage (4), the E0/E1 output isolation on a fake `/kaggle/input`
holding both outputs). Rebuild the notebook with `python kaggle/build_gn_e1_bench.py` before the dry
run.

## E2 notebook (`bench/gn-vq`, `kaggle/gn_e2_bench.ipynb`)

**Done (rows timestamped 2026-09-21T23:03 to 2026-09-22T03:49; bundle committed 2026-09-22): G2a
passed**, 9 of 9 held-out wins, mean BD-rate -5.37%; H2b passed as computed and is counted 8 of 9
(treehill's win is a cubic-fit artifact). The bundle is unpacked unchanged in `kaggle/gn_e2/gn2/`
(91 files), FINDINGS section 10 quotes it, and the per-scene runtime is in the decision index below.
Nothing in E2 is left to run; the notebook stays as it ran. What follows is how it was run.

E2 is **pre-registered in `PREREG_GN.md` Amendment 7** (after E1's results, before any E2 code). G1
failed and is not amended; the project continues on the rate-distortion evidence Amendment 5 d
pre-registered for that case, which is a deviation and is stated as one. Garden and bicycle are now
development scenes; the gate is on **9 held-out scenes**. **Amendment 8** (before any E2 data) makes
G2a's mean always defined and adds exploratory eps = 1e-4 rows on the development scenes. E0's and
E1's notebooks, builders and jobs are untouched.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e2_bench.ipynb`.
2. Attach the inputs in the table below.
3. GPU T4 x2, Internet on. Save & Run All.
4. Bring back `/kaggle/working/gn2_bundle.zip` (look in `~/Downloads`).

**Inputs to attach, and what each is for.** The restore cell copies only these.

| Attach | Required | What E2 takes from it, and why |
|---|---|---|
| the **run-5 notebook output** | yes | the 11 MCMC-1M checkpoints: `results/benchmark_mcmc_1M_png_compression/<scene>/ckpts/ckpt_29999_rank0.pt` for the 9 MipNeRF360 scenes and `results/benchmark_tt_mcmc_1M_png_compression/<scene>/ckpts/ckpt_29999_rank0.pt` for train and truck; the 11 seed-0 PLAS sort caches (`tilequant/sweep/<scene>/cache`); the K = 65,536 clustering caches `tilequant/run3/<scene>/kmeans` (garden, bicycle) and `tilequant/run4/<scene>/kmeans` (the 7 other MipNeRF360 scenes), of which only `lloyd_wopa_area_s0.pt` and `manhattan_log_s0.pt` are copied; the gsplat wheel (`wheels/`). **Every checkpoint's sha1 is checked against Amendment 7's pin, and a missing checkpoint or sort cache or a wrong sha1 stops the notebook before any install** |
| the **E0 or E1 notebook output** | no | `gn_cache/garden.pt`, `gn_cache/bicycle.pt`: the GN metric, so those two jobs skip a GN pass of about 12 s each. No E0 or E1 result row is read: their rows are in `gn/` and `gn1/`, which match no restore slot, and an E2-named directory holding E0 / E1 result files is refused |
| **this notebook's own earlier output** | only to resume | `gn2/` (the rows measured so far, the GN-VQ reports) and `gn2_work/` (the E2 clustering cache, the job logs). Every (config, K) row resumes on its own. Only the first `gn_cache/` found is restored, so with several outputs attached a scene may redo its GN pass (about 12 s on garden); the cache key makes any mix safe |

**What it does:**

- **Restore** (above), then **install**: the restored run-5 wheel when its key matches, TorchPQ + cupy
  (for `upstream_l1`), the example dependencies.
- **CUDA smoke tests** (`bench/gn/selftest.py`, as in E0 and E1) -> `gn2_selftest.json`; a failure
  stops the notebook before any scene job.
- **Scene jobs** (`kaggle/gn_e2_scene.py`), each on the first free GPU in this order: train, truck
  (the longest jobs first), stump, bonsai, counter, kitchen, room, treehill, flowers, then garden and
  bicycle. Each job:
  - checks the checkpoint's sha1 and loads the cached sort order before any download or GPU work;
  - downloads its own scene (run 4's MipNeRF360 downloader, run 5's Tanks & Temples one; one download
    at a time) with the data factor of `mcmc.sh` / `mcmc_tt.sh` (4 outdoor, 2 indoor, 1 for T&T);
  - checks render parity, computes or reuses the GN metric, checks the lifted assignment once;
  - writes 17 rows, per K the G2a pair (`lloyd_wopa_area`, then `gn_vq` warm-started from it) first,
    then `lloyd_trace` and `upstream_l1`, then `uncompressed`;
  - deletes the scene's data at the end (garden and bicycle keep theirs for the exploratory phase).
  A failed job does not stop the others. No job starts after 9.5 h of notebook time, so a started
  Tanks & Temples job still ends inside Kaggle's 12 h. Each job's exit code and last 200 log lines are
  bundled.
- **Exploratory phase** (Amendment 8 b), a second queue that starts only after every scene job has
  finished, under the same start cutoff: `gn_vq_eps1e4` (E2's variant with eps = 1e-4) at the four K
  on garden and bicycle, 8 rows, then those two scenes' data is deleted. No verdict reads them.
- **G2 cell** (`bench/gn/g2.py` -> `gn2_g2.json`, `gn2_rd.png`): G2a (the gate), H2b (reported), and the
  reported extras, including the eps 1e-4 curves. Then the **bundle cell**, which raises last if a
  scene job failed.

**The verdicts (Amendment 7 f-g, `g2.py`):** per held-out scene, the BD-rate of `gn_vq` against the
comparator over the four points (degree-3 Bjontegaard, defined only if the curves share a PSNR
range): a win if below 0; if undefined, the BD-PSNR over the shared byte range decides (a win if above
0); if neither is defined, a loss; a missing row makes the scene incomplete. **G2a** (against
`lloyd_wopa_area`) passes with at least 8 of 9 wins and a **mean of at most -5% over all 9 held-out
scenes** (Amendment 8 a): a scene enters with its BD-rate, or, where that is undefined, with a
substitute: (a) the cheapest `gn_vq` point reaching the baseline's best PSNR at fewer bytes than the
baseline's best point, `-(1 - bytes_gn / bytes_base) x 100%`; (b) the cheapest baseline point
reaching `gn_vq`'s best PSNR at fewer bytes than `gn_vq`'s best point, `+(bytes_gn / bytes_base - 1)
x 100%`; (c) otherwise 0%. The substitutes feed only the mean, never the win count. On E1's garden
points (a) gives -9.77%. **H2b** (against `lloyd_trace`) holds with at least 7 of 9 wins; its reported
mean uses the same terms. Verdict order `incomplete` > `fail` > `pass`. Garden and bicycle are reported
and never read. `gn2_g2.json` records each scene's `mean_term` and `mean_term_source` (`bd_rate` or
`substitute_a` / `_b` / `_c`) and G2a's `n_substituted`.

**Outputs** (`gn2_bundle.zip`, arcname `gn2/`): `gn2_results_<scene>.csv` (E1's columns plus `dataset`,
`scene_set`, `data_factor`, `vq_max_iters`), `gn2_meta_<scene>.json` (`missing_rows` always counts the
full pre-registered set; the development scenes also have `missing_exploratory`),
`gn2_gn_vq_k<K>_s0_<scene>.json` and `gn2_gn_vq_eps1e4_k<K>_s0_<scene>.json`, `gn2_g2.json`, `gn2_rd.png`,
`gn2_selftest.json`, `gn_e2_<scene>_log_tail.json` and `gn_e2_<scene>_eps1e4_log_tail.json`,
`timings.json`. Not
bundled, left in `/kaggle/working` for a resume: the copied checkpoints and caches, `gn_cache/` (480 MB
per scene, 11 scenes) and `gn2_work/`.

**Cost, from measured parts:** per scene, 12 clusterings, 4 GN-VQ runs and 17 evaluations. Measured
so far: TorchPQ `upstream_l1` 99.0-105.4 s at K = 4,096 and 16,384 and 419.1-432.1 s at K = 65,536
(E0, FINDINGS section 8); library Lloyd 37.7-39.8 s at K = 4,096, 158.4-165.2 s at K = 16,384 and
266.6-655.7 s at K = 65,536 (E1); GN-VQ 61.8-62.7 s at K = 4,096, 78.8-80.8 s at K = 16,384 and
138.9-156.7 s at K = 65,536 for 9-10 iterations (E1); downloads 40.5-141.1 s per MipNeRF360 scene and
234.8 / 508.4 s for truck / train (run 5). The `lloyd_wopa_area` K = 65,536 clustering is cached for
the 9 MipNeRF360 scenes. By those numbers a MipNeRF360 scene takes on the order of an hour and a Tanks
& Temples scene more, so the queue should fit one session on two GPUs; **that is an estimate, not a
measurement**: nothing has run at K = 1,024, at data factor 1 for the GN pass and train PSNR, or with
eps = 1e-2 below K = 65,536. The start cutoff and per-row resume cover an overrun. The exploratory
phase adds 4 GN-VQ runs and 4 evaluations per development scene and no clustering: their warm starts
are the `lloyd_wopa_area` codebooks the main phase cached.

**Local checks:** `pytest bench/gn/test_gn.py` (71 tests; the G2 rules on every verdict path, every
Amendment 8 substitute branch, and E1's garden example) and `python bench/gn/dryrun/dryrun_gn_e2.py`
(8 stages: notebook structure, pins and the two-phase jobs cell; three scenes with all 17 rows; the
exploratory rows (refused on a held-out scene, after garden's 17, an exploratory-only run never
marking a scene done); resume; four refusals before GPU work; the G2 and bundle cells; the queue; the
restore cell on a fake `/kaggle/input`). Rebuild the notebook with `python kaggle/build_gn_e2_bench.py` first.

**After the run:** unpack `gn2_bundle.zip` into `kaggle/gn_e2/` (arcname `gn2/`) and check the files
against the zip; read `gn2_g2.json` first (`g2a.verdict`, then `h2b.verdict`); check `writer_codes_equal`,
`valid` and each meta's `missing_rows` before quoting a row; then write FINDINGS section 10 from the
files.

## E2b notebook (`bench/gn-vq`, `kaggle/gn_e2b_bench.ipynb`)

**Done (rows timestamped 2026-09-25T19:02 to 20:28; bundle committed 2026-09-26): fidelity criterion
`works` and garden control held, so under Amendment 10 f the floor may be described as working in
fidelity terms; PSNR criterion `does not work`** (treehill stays below `lloyd_trace` at both K). All 8
`rho = 0` cells reproduce E2's `gn_vq` rows `identical`. The bundle is unpacked unchanged in
`kaggle/gn_e2b/gn2b/` (80 files, `a3c0099a`), FINDINGS section 11 quotes it, and the measured runtime is
below. Nothing in E2b is left to run; the notebook stays as it ran. What follows is how it was run.

E2b is **pre-registered in `PREREG_GN.md` Amendments 9 and 10** (after E2's results, before any E2b code
or data). It is exploratory: its criteria are stated in advance but neither is a gate, and nothing about
E2's verdicts changes.

- **Variant:** E2's GN-VQ (ridge eps 1e-2, at most 20 iterations) with `M_i` replaced everywhere inside
  GN-VQ by `M_i + rho * tr(M_i) / 15 * I`, rho in {0, 1e-3, 1e-2, 1e-1}.
- **Selection:** `M_even` from the even-indexed train views; each codebook scored by its render-vs-render
  dMSE on the odd-indexed train views; `rho_cv` is the minimizer (ties to the smaller rho). No test view.
- **Full-`M` rows:** every rho, 0 included (Amendment 10 c), run with E2's full `M` and evaluated on the
  test views like E2's rows. The rho = 0 row is checked against E2's `gn_vq` row: `identical`,
  `within_tolerance` (|dPSNR| <= 1e-3 dB and relative test-dMSE difference <= 1e-3), `not_reproduced`
  (**flagged**), or `inputs_differ` when that row did not use E2's `M` and warm start.
- **Scenes (Amendment 10 b):** treehill, flowers and stump, the three held-out scenes whose dMSE ratio of
  GN-VQ to `lloyd_trace` grows most from train to test views in E2, and garden, the control; K = 4,096
  and 65,536; seed 0. Train is not used (Amendment 9 had chosen it by a PSNR ratio).
- **Fidelity criterion (Amendment 10 d), on test dMSE:** R = test dMSE of the full-`M` codebook at
  `rho_cv` / test dMSE of E2's `lloyd_trace` row. The floor works if R is below E2b's own rho = 0 R in
  at least 5 of the 6 cells of treehill, flowers and stump, and treehill's R at K = 65,536 is below 1.
  Garden control, reported with it: test dMSE at `rho_cv` at most 5% above garden's own rho = 0.
- **PSNR criteria (Amendment 9 b.e), reported alongside with the cross-term caveat:** treehill beats
  E2's `lloyd_trace` at both K; garden within 0.02 dB of E2's `gn_vq`. Computed as Amendment 9 wrote them,
  with E2's `gn_vq` row as the rho = 0 codebook; Amendment 10's items use E2b's own rho = 0 row.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e2b_bench.ipynb`.
2. Attach **both** inputs in the table below.
3. GPU T4 x2, Internet on. Save & Run All.
4. Bring back `/kaggle/working/gn2b_bundle.zip` (look in `~/Downloads`).

**Inputs to attach. Both are required.**

| Attach | Required | What E2b takes from it, and why |
|---|---|---|
| **E2's notebook output** (the session that produced `gn2_bundle.zip`) | yes | `gn_cache/<scene>.pt` for treehill, flowers, stump and garden: E2's full `M`, so the full-`M` rows use the same `M` as E2's rows and the rho = 0 reproduction check applies. E2's warm starts: `gn2_work/<scene>/clusters/lloyd_wopa_area_k4096_s0.pt` and `tilequant/e2_kmeans/<scene>/lloyd_wopa_area_s0.pt` (K = 65,536, the run-3 / run-4 cache E2 copied), for all four scenes. It also holds copies of the checkpoints, sort caches and the wheel. **Nothing in its `gn2/` is read:** E2's comparator rows come from the committed `kaggle/gn_e2/gn2/` in the cloned repo |
| the **run-5 notebook output** | yes | the four checkpoints (`results/benchmark_mcmc_1M_png_compression/<scene>/ckpts/`), their seed-0 sort caches (`tilequant/sweep/<scene>/cache`), the run-3 / run-4 K = 65,536 `lloyd_wopa_area` caches (`tilequant/run4/<scene>/kmeans` for treehill, flowers, stump; `tilequant/run3/garden/kmeans`; the warm-start fallback) and the gsplat wheel |
| this notebook's own earlier output | only to resume | `gn2b/` (rows, reports, metas), `gn2b_work/` (logs, any reclustered warm start) and `gn_cache_even/` (`M_even`); every (config, K, rho) row resumes on its own |

The restore cell raises **before any install** if a checkpoint or a sort cache is missing, a checkpoint's
sha1 is not Amendment 7's pin, E2's `M` or warm starts are missing, or no run-5 cache is found. The last
two have override flags in the config cell, `ALLOW_WITHOUT_E2_OUTPUT` and `ALLOW_WITHOUT_RUN5_OUTPUT`,
both False; set one only to run without that input on purpose. Without E2's output the full `M` is
recomputed (a new realization of the probe noise, not E2's `M`) and the warm starts come from the
run-5 caches or a reclustering; every row records its `m_source` and `warm_start_source`, and the
reproduction check then reports `inputs_differ`. Whether Kaggle still keeps E2's notebook output could
not be checked from here (no Kaggle credentials); E2's working directory held about 11 checkpoints,
11 GN caches of 480 MB and the clustering caches, so it should be within Kaggle's output limit.

**What it does:** restore, install (the restored run-5 wheel; no TorchPQ, E2b clusters nothing with it),
the CUDA smoke tests, one job per scene on the first free GPU in the order treehill, garden, flowers,
stump, with the 9.5 h start cutoff; then the E2b cell and the bundle cell. Each job
(`kaggle/gn_e2b_scene.py`):

- refuses a scene that is not E2b's, a wrong sha1, a missing sort cache or a results CSV that is not
  its own, before any download or GPU work;
- downloads its scene and deletes it at the end; checks render parity;
- loads E2's full `M` (key-checked, and compared with the key in E2's committed meta) or recomputes it;
  computes `M_even` with E0's GN pass over the even-indexed train views (cached in `gn_cache_even/`);
- runs the lifted-assignment check once per metric the pending rows use: `M_even` at the four rho and the
  full `M` at the four rho, 8 per scene;
- writes per K the four CV rows, then the four full-`M` rows (`gn2b_results_<scene>.csv`, 16 rows). CV
  rows carry the odd-view dMSE (`measured_odd_*`, the selection), the test-view dMSE (reported), `P` on
  `M_even` and the bytes; full-`M` rows carry E2's whole measurement (`P`, `D` on train and test views,
  test PSNR / SSIM / LPIPS, train PSNR, bytes). Every row also has the floored objective GN-VQ minimized
  and the unfloored one (`objective_M_*`), and its warm start's and `M`'s sources.

**E2b cell** (`bench/gn/e2b.py` -> `gn2b_e2b.json`, `gn2b_rho.png`): `rho_cv` per scene and K;
`verdicts` = `{fidelity, garden_control, psnr}` (`fidelity` and `psnr` are `works` / `does not work` /
`incomplete`); `criterion_fidelity` (R per cell, the count, treehill's R); `criterion_psnr` (with the
cross-term caveat); `reproduction_rho0` (the status per scene and K, and the `flagged` cells); the
Spearman correlations. The plot shows R and test PSNR against rho. `e2b.check_rows` and `g2.check_rows`
refuse any row that is not E2b's or E2's own.

**Outputs** (`gn2b_bundle.zip`, arcname `gn2b/`): `gn2b_results_<scene>.csv`, `gn2b_meta_<scene>.json`
(sources, lifted checks, `gn_full` / `gn_even`, `missing_rows`, timings), one
`gn2b_<config>_rho<rho>_k<K>_s0_<scene>.json` per row (64), `gn2b_e2b.json`, `gn2b_rho.png`,
`gn2b_selftest.json`, `gn_e2b_<scene>_log_tail.json`, `timings.json`.

**Cost, an estimate from E2's measured parts, not a measurement:** per scene, 16 GN-VQ runs (E2 measured
112.6-120.7 s at K = 4,096 and 134.6-155.2 s at K = 65,536 on these four scenes, about 1,980-2,210 s for
8 of each; the floor may change the iteration counts), 8 lifted checks (27.0-28.2 s each in E2), 16
evaluations (E2's job time not spent on clustering, GN-VQ, the lifted check, the download or the GN pass
came to 37.2-51.2 s per row on these scenes; CV rows skip the full-pipeline evaluation), a GN pass over
half the train views (E2's full pass took 8.4-12.8 s on the three scenes that ran one) and the download
(38.4-73.5 s). That is roughly 2,800-3,300 s per scene, so the four jobs, two rounds of two, should take
about 1.6-1.9 h on two GPUs.

**Measured E2b runtime per scene** (`kaggle/gn_e2b/gn2b/timings.json`, `gn2b_meta_<scene>.json`; the same
numbers are tabulated in FINDINGS section 11):

| Scene | Queue wall time `gn_e2b_<scene>_s` | `timings_s.job` (meta) | Download | GN pass, even views |
|---|---|---|---|---|
| treehill | 2,760.5 | 2,750.0 | 85.5 | 4.8 |
| garden | 3,090.5 | 3,073.7 | 164.8 | 5.9 |
| flowers | 2,790.5 | 2,777.4 | 90.6 | 6.8 |
| stump | 2,730.5 | 2,714.5 | 72.6 | 4.3 |

Seconds; the queue time is measured at the queue's 15 s poll, so up to 15 s late. Per session:
`checkpoint_sha1_s` 9.9, `restore_s` 28.8, `install_s` 158.4 (a restored wheel; no
`gsplat_wheel_build_s`), `selftest_s` 15.3. The per-scene estimate above was 2,800-3,300 s; the jobs took
2,730.5-3,090.5 s, the longest being garden, whose download took 164.8 s against 73.5 s in E2. The full `M`
came from E2's cache on all four scenes, so no full GN pass ran. GN-VQ took 91.0-119.5 s per row at
K = 4,096 and 136.4-154.7 s at K = 65,536, and each of the 32 lifted checks 27.0-28.8 s. All 4 jobs
exited with code 0 and none was skipped by the start cutoff.

**Local checks:** `pytest bench/gn/test_gn.py` (82 tests) and `python bench/gn/dryrun/dryrun_gn_e2b.py`
(8 stages: the notebook's structure and pins; E2 on the toy for the four scenes; the restore cell on a
fake `/kaggle/input` with an E2 and a run-5 output, including both refusals and their flags; all 16 rows
on 4 scenes with the fallbacks on flowers; resume; rho = 0 reproducing E2's toy GN-VQ report exactly and
E2b's own rho = 0 rows equal to E2's toy rows; refusals before GPU work; the E2b and bundle cells).
Rebuild the notebook with `python kaggle/build_gn_e2b_bench.py` first.

**After the run:** unpack `gn2b_bundle.zip` into `kaggle/gn_e2b/` (arcname `gn2b/`), check every file
against its zip entry, and make a data-only commit. Read `gn2b_e2b.json` first: `reproduction_rho0`
(anything `flagged`, or `inputs_differ`, qualifies every comparison with E2), then `verdicts`, then
`criterion_fidelity` and `criterion_psnr`; then each meta's `missing_rows`, `lifted_checks`,
`gn_full.source` and `warm_starts`, every row's `writer_codes_equal`, and each log tail's `exit_code` /
`skipped_by_cutoff`, before quoting a row. Then FINDINGS section 11 from the files, checked
mechanically, post-hoc items labelled.

## E2c notebook (`bench/gn-vq`, `kaggle/gn_e2c_bench.ipynb`)

**Done (rows timestamped 2026-09-26T17:57 to 21:45; bundle committed 2026-09-27): G2c passed**, all three
conditions. The floor was selected in all 20 cells (`rho_cv` 1e-3 to 1e-1, never the top of the grid); the
reproduction check is `not_applicable` everywhere, because no `rho_cv` was 0. The bundle is unpacked unchanged
in `kaggle/gn_e2c/gn2c/` (179 files, `b1163f24`), FINDINGS section 12 quotes it, and the measured runtime is
below. Nothing in E2c is left to run; the notebook stays as it ran. What follows is how it was run.

**The frozen method, `gn_vq_cvfloor`,** is stated in one place in FINDINGS section 12 ("The method, as
frozen"), and defined in `PREREG_GN.md` Amendment 11 b. E3 starts from it.

E2c is **pre-registered in `PREREG_GN.md` Amendment 11** (`14145093`, after E2b's results, before any E2c
code). It is a **gated** run: G2c.

- **Method `gn_vq_cvfloor`:** E2's GN-VQ (ridge eps 1e-2, at most 20 iterations, clip, final quantized
  assignment) with `M_i + rho * tr(M_i) / 15 * I` in the assignment and the update (E2b's
  `e2b.floored_metric`).
- **Selection, per scene and K:** `M_even` (E0's GN pass over the even-indexed train views, its own probe
  draws); one cross-validation codebook (`gn_vq_cvfloor_cv`) per `rho` in {0, 1e-3, 1e-2, 1e-1, 3e-1, 1, 3},
  scored by render-vs-render dMSE on the odd-indexed train views; `rho_cv` is the argmin, ties to the
  smaller `rho`. CV codebooks also get the test-view dMSE (reported), never the full evaluation.
- **Final codebook (`gn_vq_cvfloor`):** E2's full `M` at `rho_cv`, from E2's warm start, evaluated like
  E2's rows. Run at every `rho_cv`, 0 included; at 0 it is E2's `gn_vq` again and its reproduction is
  reported (Amendment 10 c's statuses).
- **Scenes:** bonsai, counter, kitchen, room (MipNeRF360, data factor 2) and truck (Tanks & Temples, data
  factor 1), all gate scenes; K = 1,024 / 4,096 / 16,384 / 65,536; seed 0. 32 GN-VQ rows per scene.
- **G2c** (`bench/gn/e2c.py`, domain-scaled BD fit, 9-decimal rounding): (1) BD-rate against E2's
  `lloyd_trace` below 0 on all 5 scenes by G2a's rule; (2) mean BD-rate against E2's `lloyd_wopa_area` at
  most -5% with Amendment 8's substitutes; (3) BD-PSNR against E2's `gn_vq` at least -0.01 dB on every
  scene, an undefined BD-PSNR failing. `incomplete` > `fail` > `pass`. **Read Amendment 11 f before quoting
  a pass:** E2's own `gn_vq` rows already meet (1) and (2), so a pass with few `rho_cv > 0` cells says little
  about the floor.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e2c_bench.ipynb`.
2. Attach **both** inputs in the table below.
3. GPU T4 x2, Internet on. Save & Run All.
4. Bring back `/kaggle/working/gn2c_bundle.zip` (look in `~/Downloads`).

**Inputs to attach. Both are required, and there is no override flag** (Amendment 11 c): the restore cell
raises before any install if either is missing.

| Attach | Required | What E2c takes from it, and why |
|---|---|---|
| **E2's notebook output** (the session that produced `gn2_bundle.zip`; E2b used it on 2026-09-25) | yes | `gn_cache/<scene>.pt` for the 5 scenes (E2's full `M`); E2's warm starts `gn2_work/<scene>/clusters/lloyd_wopa_area_k<K>_s0.pt` for K = 1,024, 4,096 and 16,384 on all 5 scenes and for K = 65,536 on truck (E2 reclustered it), and `tilequant/e2_kmeans/<scene>/lloyd_wopa_area_s0.pt` for K = 65,536 on the 4 MipNeRF360 scenes. **Nothing in its `gn2/` is read:** the comparators are the committed `kaggle/gn_e2/gn2/` |
| the **run-5 notebook output** | yes | the 5 checkpoints (sha1 pinned by Amendment 7; the first copy found is used, E2's output holds copies too), their seed-0 sort caches, the gsplat wheel, and `tilequant/run4/<scene>/kmeans/lloyd_wopa_area_s0.pt` for the 4 MipNeRF360 scenes: its presence is how the cell recognizes this output, and each job records whether E2's K = 65,536 copy equals it (`warm_start_equals_run5_cache`, reported) |
| this notebook's own earlier output | only to resume | `gn2c/` (rows, reports, metas), `gn2c_work/` (logs) and `gn2c_cache_even/` (`M_even`); every (config, K, rho) row resumes on its own, and a final row is rerun from the CV rows already written |

**What it does:** restore, install (the restored wheel; no TorchPQ), the CUDA smoke tests, one job per scene
on the first free GPU in the order room, bonsai, kitchen, counter, truck (longest first by E2's measured
per-row cost), with the 9.5 h start cutoff; then the G2c cell and the bundle cell. Each job
(`kaggle/gn_e2c_scene.py`):

- refuses a scene that is not E2c's, a wrong sha1, a missing sort cache, a results CSV that is not its own
  (E2's and E2b's headers differ), and a missing E2 `M` or warm-start file, before any download;
- downloads its scene and deletes it at the end; checks render parity;
- loads E2's full `M` only if its key matches this checkpoint's and E2's committed meta (otherwise it stops
  before any GN-VQ run: there is no recomputation) and E2's warm starts, key-checked (no fallback);
  computes `M_even` (cached in `gn2c_cache_even/`);
- per K, writes the 7 CV rows, reads their odd-view scores back from its CSV, selects `rho_cv`
  (`e2c.select_rho_cv`) and writes the final row with `rho_cv` and the 7 scores in it;
- runs the lifted check once per metric: `M_even` at the 7 `rho`, and the full `M` at each distinct `rho_cv`
  (8-11 per scene). A failed check skips the rows using that metric, which leaves G2c `incomplete`.

**G2c cell** (`bench/gn/e2c.py` -> `gn2c_g2c.json`, `gn2c_rd.png`): the verdict, the three conditions with
their per-scene values, `rho_cv` per cell, the counts of cells with `rho_cv > 0` and at the top of the grid,
the reproduction statuses, and per cell and scene everything Amendment 11 e reports (dMSE ratios against
`lloyd_trace` and `gn_vq`, LPIPS / SSIM / bytes against `gn_vq`, the CV Spearman, the BD measures against all
four E2 curves, the monotonicity and sign-disagreement flags). `e2c.check_rows` and `g2.check_rows` refuse
anything that is not E2c's or E2's own; a final row whose `rho` is not its CV rows' argmin counts as missing.

**Outputs** (`gn2c_bundle.zip`, arcname `gn2c/`): `gn2c_results_<scene>.csv`, `gn2c_meta_<scene>.json`
(sources, lifted checks, `gn_full` / `gn_even`, `rho_cv`, `missing_rows`, timings), one
`gn2c_<config>_rho<rho>_k<K>_s0_<scene>.json` per row (160), `gn2c_g2c.json`, `gn2c_rd.png`,
`gn2c_selftest.json`, `gn_e2c_<scene>_log_tail.json`, `timings.json`.

**Runtime, an estimate from E2's and E2b's measured parts, not a measurement:**

- **GN-VQ:** E2 measured `gn_vq` on these scenes at 109.9-112.5 s (K = 1,024), 92.9-115.1 s (4,096),
  94.3-107.0 s (16,384) and 135.2-161.6 s (65,536). Eight runs per K give 3,620-3,846 s per scene. The floor
  shortened E2b's runs at K = 4,096, and `rho` above 1e-1 has never run, so this may be high or low.
- **Evaluation:** E2's per-row time outside clustering, GN-VQ, the lifted check, the download and the GN pass
  (with each cached clustering's recorded time left out) was 94.1-114.3 s on the four MipNeRF360 scenes and
  34.2 s on truck. On E2b's scenes a CV row cost 0.36-0.54 of that (derived from E2b's job times), so 28 CV
  rows and 4 final rows per scene.
- **Other:** lifted checks 25.9-28.5 s each in E2 on these scenes (8-11 per scene), half a GN pass for
  `M_even` (E2's full pass: 15.8-32.8 s), and the download (53.5-89.3 s MipNeRF360, 233.2 s truck).
- **Total:** about 5,330-6,230 s per MipNeRF360 scene and 4,800-5,050 s for truck. With five jobs on two GPUs
  in queue order, about 15,500-16,950 s (4.3-4.7 h) plus the session steps (E2b's took 212 s). That is well
  inside the 9.5 h start cutoff. Truck's CV evaluation at data factor 1 has no measured E2b counterpart.

**Measured E2c runtime per scene** (`kaggle/gn_e2c/gn2c/timings.json`, `gn2c_meta_<scene>.json`; the same
numbers are tabulated in FINDINGS section 12):

| Scene | Queue wall time `gn_e2c_<scene>_s` | `timings_s.job` (meta) | Download | GN pass, even views | Estimate (this build's, from the parts above) |
|---|---|---|---|---|---|
| room | 5,281.0 | 5,265.2 | 458.2 | 15.1 | 5,586-6,234 |
| bonsai | 5,821.1 | 5,811.0 | 911.2 | 16.2 | 5,385-5,986 |
| kitchen | 5,266.1 | 5,246.4 | 434.9 | 16.8 | 5,334-5,911 |
| counter | 5,161.1 | 5,145.4 | 371.7 | 16.2 | 5,349-5,898 |
| truck | 4,290.5 | 4,283.8 | 36.9 | 8.0 | 4,795-5,051 |

Seconds; the queue time is measured at the queue's 15 s poll, so up to 15 s late. Per session:
`checkpoint_sha1_s` 7.9, `restore_s` 41.1, `install_s` 168.5 (a restored wheel; no `gsplat_wheel_build_s`),
`selftest_s` 15.6.

- **Against the estimate:** four jobs came in at or below its low end; bonsai was inside it.
- **Downloads:** the MipNeRF360 downloads took 371.7-911.2 s, against 53.5-89.3 s for the same scenes in E2.
  Without them the jobs would have been well below the estimate.
- **GN-VQ:** 75.9-167.4 s per row. The floor shortened the CV runs, as in E2b.
- **Lifted checks:** 43 in all, 8-10 per scene, 25.9-29.8 s each.

All 5 jobs exited with code 0 and none was skipped by the start cutoff.

**Local checks:** `pytest bench/gn/test_gn.py` (88 tests: G2c on every condition and boundary, incomplete
cases, a final row at the wrong `rho`, the reported items, the job's constants, pins against run 5 and
Amendment 11's table, the refusals, and `check_s11.py`) and `python bench/gn/dryrun/dryrun_gn_e2c.py` (8
stages, see its docstring; 549 s on this machine). The dry run replaces the real downloaders with a function that raises, so a job whose fake data marker is missing fails instead of fetching the scene. Rebuild the notebook with
`python kaggle/build_gn_e2c_bench.py` first.

**After the run:** unpack `gn2c_bundle.zip` into `kaggle/gn_e2c/` (arcname `gn2c/`), check every file
against its zip entry, and make a data-only commit. Read `gn2c_g2c.json` first: `missing`, then `verdict`
and `conditions`, then `n_cells_rho_cv_above_0` (Amendment 11 f) and `reproduction_rho0`; then each meta's
`missing_rows`, `lifted_checks`, `gn_full`, `warm_starts` and `warm_start_equals_run5_cache`, every row's
`writer_codes_equal`, and each log tail's `exit_code` / `skipped_by_cutoff`, before quoting a row. Then
FINDINGS section 12 from the files, checked mechanically as `check_s11.py` does, post-hoc items labelled.

## E3p notebook (`bench/gn-vq`, `kaggle/gn_e3p_bench.ipynb`, Kaggle title "E3p INRIA pilot")

**Done (rows timestamped 2026-09-27T21:11 to 2026-09-28T02:32; bundle committed 2026-09-28): no step ran out of
memory; no verdict (none exists).** The bundle is unpacked unchanged in `kaggle/gn_e3p/gn3p/` (27 files,
`25f2133a`), FINDINGS section 13 quotes it (`08902af2`, re-checked by `bench/gn/check_s13.py`), and the measured
runtime is under "After the run" below. Nothing in E3p is left to run; the notebook stays as it ran. What follows
is how it was run.

E3p is **pre-registered in `PREREG_GN.md` Amendment 12** (`aa67e21e`, docs only, before any
E3p code). It is an **exploratory engineering pilot and produces no verdicts**: it measures whether the frozen
pipeline runs at INRIA scale and what each step costs, so that E3 can be designed and pre-registered from
measured parts. Its numbers inform E3's design; no claim about the method rests on them.

- **Scenes:** bicycle and train, both already development scenes, with **INRIA's 30k checkpoints** (not the
  gsplat MCMC checkpoints of runs 4-5). Deep Blending and bonsai, counter, kitchen, room and truck are not
  touched; neither are garden, stump, treehill and flowers.
- **The method:** `gn_vq_cvfloor` exactly as E2c ran it (Amendment 11 b), at K = 65,536 only, with the 7-`rho`
  grid (Amendment 12 b keeps it for E3).
- **One method-neutral change:** `M` lives in one GPU copy (`bench/gn/metric_store.py`); pytest checks on the
  CPU that codebooks, labels, reports, `P` and the lifted check are bit-identical to E2c's code path.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e3p_bench.ipynb` and title it
   **E3p INRIA pilot**.
2. Attach the input in the table below (optional, but it saves the wheel build).
3. GPU T4 x2, Internet on. Save & Run All.
4. Bring back `/kaggle/working/gn3p_bundle.zip` (look in `~/Downloads`).

**Inputs.** E3p needs no checkpoint and no earlier result: its models come from INRIA's archive, fetched and
checked by each job, and its datasets from runs 4-5's downloaders.

| Attach | Required | What E3p takes from it, and why |
|---|---|---|
| **"R5 tilequant"** (the run-5 notebook output) | no, but attach it | **`wheels/` only**: the gsplat wheel is reused when its key matches (`gsplat/` and `setup.py` are unchanged since run 5; E2c reused it on 2026-09-26, install 168.5 s). Without it the install cell builds the wheel (4,404 s in run 5). Nothing else in it is read: no checkpoint, sort cache or clustering |
| this notebook's own earlier output | only to resume | `gn3p/` (rows, metas, reports), `gn3p_work/` (the sort orders, the clusterings, the job logs), `e3p_inria/` (the fetched members; each is re-checked by size and CRC32 before it is reused). Every row resumes on its own; the `M` caches live in `/tmp` and are recomputed |

**What it does:** restore (the wheel, a resume), install (the wheel, TorchPQ + cupy, PLAS from its GitHub head as
run 4 installed it, the example dependencies, `remotezip`), `gn3p_env.json` (torch, CUDA, cuDNN, the GPU, the
driver from `nvidia-smi`, `nvcc`, package versions), the CUDA smoke tests (`bench/gn/selftest.py`), the C3DGS
build check, then one job per scene (bicycle on the first GPU, train on the second, 9.5 h start cutoff), the
summary cell and the bundle cell. Each job (`kaggle/gn_e3p_scene.py`):

- refuses a scene that is not bicycle or train and a results CSV that is not its own, before anything else;
- **INRIA members:** reads the archive's zip directory (13,708 bytes) by range requests and compares it with
  Amendment 12 a's pins (archive size, entry count, directory offset and size; per member the local-header
  offset, sizes, CRC32 and method), **before anything is fetched**; then fetches `point_cloud.ply`,
  `cameras.json` and `cfg_args` (bicycle: 1,353,363,151 compressed bytes; train: 219,441,845), checks each
  local header's name and method, inflates, checks size and CRC32 before keeping the file, and records its
  SHA-1 (`meta["inria"]`). `cfg_args` must say what the pins say (bicycle `images_4`, train `images`, both
  `resolution=1`, `sh_degree=3`, `eval=True`); the `.ply` must hold the pinned vertex count (6,131,954 /
  1,026,508) and exactly INRIA's 62 properties;
- downloads the dataset (bicycle from `360_v2.zip` with `images/`, `images_4/`, `sparse/`; train from
  `tandt_db.zip`) and builds a runner holding the INRIA model with **`normalize_world_space` off** (INRIA's
  splats are in COLMAP's frame). The runner's cameras must equal `cameras.json` to 1e-4
  (`camera_frame_check`, a stop condition; checked here on bicycle's real COLMAP model against the fetched
  `cameras.json`: 194 of 194 matched, largest differences 8.9e-16 in position and 3.3e-16 in rotation). The
  test split is compared with INRIA's (reported; on bicycle it matched, 25 test views). Render parity as in
  E0-E2c (a stop condition);
- **`uncompressed`** under both protocols: (i) `Runner.eval` on gsplat's own downscaled images (bicycle's
  `images_4_png`, resized by gsplat from the full-resolution JPEGs), float renders clamped; (ii) INRIA's:
  `cfg_args`'s image folder loaded directly (bicycle's `images_4` JPEGs, train's `images`), the size INRIA's
  `loadCam` gives it, INRIA's camera (focal `fx * w / W` from `cameras.json`, principal point at the centre),
  the render quantized as `save_image` does, the runner's PSNR / SSIM / LPIPS-VGG modules. The summary puts
  protocol ii's PSNR next to INRIA's published number (bicycle 25.246, train 21.097: arXiv 2308.04079v1,
  Tables 5 and 8, row Ours-30k), a sanity check only: INRIA's README says the released models were made with
  the release codebase and differ from the paper's;
- the GN passes, `M_even` then `M` (E0's `compute_gn`), each moved to host memory as it finishes and cached in
  `/tmp/gn3p_cache` (the file size is recorded next to `M`'s 480 bytes per splat);
- the PLAS sort (run 4's `load_or_build_sort_order`, seed 0). The codec keeps the largest square number of
  splats (bicycle 2,476^2 = 6,130,576, dropping 1,378; train 1,013^2 = 1,026,169, dropping 339); in the
  shN-only renders a dropped splat keeps its own shN. If the sort runs out of memory the job continues with
  the crop alone (`order_source` says so);
- `upstream_l1` (TorchPQ) and `lloyd_wopa_area` (the library's weighted Lloyd) at K = 65,536 through E2's
  `get_codebook`, each written with `PngCompression`, decoded and evaluated under both protocols;
- `gn_vq_cvfloor` at K = 65,536: per `rho` the metric buffer filled, the lifted check, GN-VQ on `M_even`, the
  write, the odd- and test-view dMSE; then `rho_cv` (read back from the CSV, `e2c.select_rho_cv`) and the final
  codebook on `M`, measured as E2c's final rows (`P`, D train / test, protocol i, train PSNR, shN-only) plus
  protocol ii.

**Every step is a record in `meta["steps"]`** (`Steps`): status, wall time, the device memory held at its start,
free and total device memory, the peak allocated and reserved memory during the step (reset at its start) and
the host's peak RSS. **A step that runs out of memory** (CUDA's OOM, an allocation failure in cuBLAS / cuSOLVER
/ cuDNN, or host `MemoryError`) is recorded with its message, the innermost frames where it was raised and the
memory at that point; the device cache is emptied and the job continues. Steps that need its product are
recorded as `skipped` with the reason (no `lloyd_wopa_area` means no GN-VQ rows; no `M_even` means no CV rows).
An OOM leaves the job's exit code 0 and its rows missing (`missing_rows`, `oom_steps`, `skipped_steps` in the
meta); any other error stops the job and the notebook's bundle cell raises at the end.

**C3DGS build check** (`gn3p_c3dgs_build.json`, never stops the notebook, capped at 3,600 s): clone
`KeKsBoTer/c3dgs`, check out `2a234af55fbe8b90c8829c1436ce80088c4b622b` (the commit E3_SCOUTING.md read) with its
glm submodule; a venv with `--system-site-packages` over the session's torch; `plyfile==0.8.1` and `tqdm`
(environment.yml's pins), `torch-scatter` from the PyG wheel index for this torch and CUDA, then
`submodules/diff-gaussian-rasterization` and `submodules/weighted_distance` built with
`--no-build-isolation`; then only imports: `torch`, `torchvision`, `torch_scatter`, `plyfile`, `tqdm`,
`diff_gaussian_rasterization` (and `._C`), `weighted_distance._C`, and C3DGS's own `compression.vq` and
`gaussian_renderer` (the modules that load them). The README's own route is a conda environment (python 3.8,
pytorch-cuda 12.1, cuda-toolkit 12.1); the JSON lists the deviations (the session's python, torch and CUDA
toolkit) and records whether `conda` was on the path, each step's command, return code, time and last 60
lines, `build_time_s` (the three builds), `total_time_s` and the first failed step.

**Outputs** (`gn3p_bundle.zip`, arcname `gn3p/`): `gn3p_results_<scene>.csv` (11 rows: `uncompressed`,
`upstream_l1`, `lloyd_wopa_area`, 7 `gn_vq_cvfloor_cv`, `gn_vq_cvfloor`; E2c's columns plus `PSNR_ii` /
`SSIM_ii` / `LPIPS_ii`, both resolutions, the encode / decode / evaluation times, sizes in bytes, MB and MiB,
the crop), `gn3p_meta_<scene>.json` (the INRIA members with SHA-1s, `cfg_args`, the frame and split checks,
`env`, `steps`, `gn`, `order`, `lifted_checks`, `metric_store`, `rho_cv`, `phases`, `missing_rows`,
`oom_steps`, `skipped_steps`), one `gn3p_<config>_rho<rho>_k65536_s0_<scene>.json` per GN-VQ row (16),
`gn3p_env.json`, `gn3p_selftest.json`, `gn3p_c3dgs_build.json`, `gn3p_summary.json`,
`gn_e3p_<scene>_log_tail.json`, `timings.json`. Not bundled: `e3p_inria/` (1.77 GB of members) and
`gn3p_work/` stay in `/kaggle/working` for a resume; the `M` caches and run directories are in `/tmp`.

**Runtime, an estimate, not a measurement.** Every input is a number this repository already records: the
parts at 1,000,000 splats (E3_SCOUTING.md c; the E2 and E2c tables above), scaled linearly by the splat count
(6.13x for bicycle, 1.03x for train), which is itself unverified above 1M:

| Part | bicycle (s) | train (s) |
|---|---|---|
| GN-VQ, 8 runs at K = 65,536 | 6,817-7,618 (E3_SCOUTING.md c) | 1,141-1,275 (E2c: 1,112-1,242 at 1M) |
| TorchPQ `upstream_l1` (E2: 398.2-425.7 at 1M) | 2,442-2,610 | 409-437 |
| `lloyd_wopa_area` (E2 / run 5: 276.0-646.0 at 1M) | 1,692-3,961 | 283-663 |
| PLAS sort (run 4: 69-83 at 1M) | 423-509 | 71-85 |
| GN passes, 1.5 full passes (E2: 8.4-12.8 outdoor, 16.2 train) | 77-118 | 25 |
| Lifted checks, 8 x 25.9-29.8 (E2c) | 207-238 | 207-238 |
| Evaluations: bicycle 7 CV rows (E2b 13.0-20.6 at 1M) and 4 full ones (E2 36.2-44.4 at 1M); train 11 rows at E2c truck's 373 s / 32 rows | 1,446-1,973 | 132 |
| **Job, before downloads** | **13,105-17,028 (3.6-4.7 h)** | **2,268-2,855 (0.6-0.8 h)** |

Downloads come on top: the datasets took 63.0 s (bicycle) and 500.0 s (train) in E2, while E2c's MipNeRF360
downloads took 371.7-911.2 s; the INRIA fetches (1.35 GB and 0.22 GB compressed) are unmeasured. The two jobs run
in parallel, so the session is about bicycle's job plus the session steps: install 168.5 s with the restored
wheel (E2c; 4,404 s more without it), smoke tests about 16 s, and the C3DGS check, unmeasured and capped at
3,600 s. **About 4-6 h in all, inside the 9.5 h start cutoff.** Not covered by the estimate: protocol ii's cost
(assumed within the full evaluations' figure), the extra GN-VQ memory traffic from host to device (2.94 GB per
metric fill at bicycle), and any step that runs out of memory, which would shorten the run.

**Memory, what to expect (an estimate):** during GN-VQ on bicycle the device holds the runner's model (1.45 GB),
the sorted copy the writer needs (1.45 GB) and the one metric buffer (2.94 GB), 5.84 GB in all, plus GN-VQ's
transients, each now about 1 GB at most: `direct_distance` per chunk of 262,144 splats (chunked on 2026-09-28,
below; before, it built three `[N, 15, 3]` float64 tensors, 6.6 GB at once), `update_centroids` per chunk
(about 0.9 GB), `share_in_l2_topk`'s scores at iteration 1 (4,096 x 65,536 float32, 1.07 GB), the lifted
assignment's (0.5 GB). That puts GN-VQ near 7-8 GB of a T4's 15 GB, against about 12-13 GB before the change.
The final row's evaluation adds the decoded model (1.45 GB) and its full shN (1.1 GB). Unmeasured until the run.

**Also recorded, report only:** `meta["direct_distance_check"]`, `diagnostics.direct_distance` against the form
E0-E2c ran, on the GPU, on the first 787,432 sorted splats (four chunks). See "`direct_distance` chunked over
splats" under the session decisions.

**Local checks:** `pytest bench/gn/test_gn.py` (100 tests; the chunked `direct_distance` and `P`'s chunked
difference bit-identical to E0-E2c's forms, and E3p's: the metric layout bit-identical to E2c's path
for every `rho` and both metrics, `HostMetric`'s slice-only reads, the zip64 directory reader against
`zipfile`, the fetch's refusals (a changed pin before anything is fetched, a CRC32 mismatch, a wrong local
header), INRIA's `.ply` layout, `cfg_args`, `loadCam`'s sizes, `save_image`'s rounding, the frame and split
checks, the pins against Amendment 12's table, the job's constants and refusals, `Steps` on an OOM, and the timed
writer byte-identical to E0's) and `python bench/gn/dryrun/dryrun_gn_e3p.py` (6 stages, see its docstring: a
local archive laid out like INRIA's with zip64 records, 4,133-splat models, fake datasets with reduced JPEGs,
both scenes end to end with protocol ii recomputed independently, resume, two injected OOMs, six refusals, and
the notebook's restore, C3DGS (stubbed), summary and bundle cells; 95 s on this machine) and
`python bench/gn/dryrun/check_chunked_distance.py` (E2 and E2c on the toy with the old and the new
`direct_distance`: identical; 151-269 s on this machine). Rebuild the notebook with
`python kaggle/build_gn_e3p_bench.py` first.

**After the run:** unpack `gn3p_bundle.zip` into `kaggle/gn_e3p/` (arcname `gn3p/`), check every file against its
zip entry, and make a data-only commit. Read `gn3p_summary.json` first, then each meta's `oom_steps`,
`skipped_steps`, `missing_rows`, `camera_frame_check`, `split_check` and `inria.members`, then `steps` for the
times and peaks, and `gn3p_c3dgs_build.json`. No verdict exists to read. Then write E3's design (its own
amendment) from these measured parts; any number quoted from E3p comes from these files.

**Measured E3p runtime** (`kaggle/gn_e3p/gn3p/timings.json`, `gn3p_meta_<scene>.json`; FINDINGS section 13 has
the per-step table):

| Scene | Queue wall time `gn_e3p_<scene>_s` | `timings_s.job` (meta) | Dataset download | INRIA fetch | `gn_vq_cvfloor` phase |
|---|---|---|---|---|---|
| bicycle | 19,710.7 | 19,699.0 | 256.8 | 141.2 | 11,857.7 |
| train | 3,435.2 | 3,427.5 | 351.7 | 28.7 | 1,595.2 |

Seconds. Per session: restore 1.7 s, install 167.8 s (the restored wheel; no build), smoke tests 15.2 s, the C3DGS
check 7.9 s (it failed at the venv). Both jobs exited 0; neither was skipped by the cutoff.

- **Against the estimate above:** bicycle's job took 19,699.0 s against 13,105-17,028 s before downloads. GN-VQ
  took 11,287.0 s against 6,817-7,618 s (14-17 iterations per run, where E2c's runs at K = 65,536 took 8-10),
  and the PLAS sort 947.0 s against 423-509 s. The two clusterings fell inside their estimates.
- **Memory:** bicycle peaked at 11.51 GB allocated (the final row's protocol-i evaluation); its GN-VQ runs at
  8.49 GB, above the 7-8 GB estimate; the allocator reserved 15.18 GB of the T4's 15.64 GB. Train peaked at 3.30 GB.

## E3q notebook (`bench/gn-vq`, `kaggle/gn_e3q_bench.ipynb`, Kaggle title "E3q C3DGS smoke")

**Closed (2026-09-29): attempt 1 failed; attempt 2 ran every step and all three rows** (FINDINGS section 14;
the measured runtime is below). The notebook at the branch head is attempt 2's; nothing in E3q is left to run.
E3q is **pre-registered in `PREREG_GN.md`
Amendment 13** (`b1e8725b`, docs only, before any E3q code), with **note g** (`0b11f7ab`, docs only, before any
attempt-2 code). It is an **engineering smoke test of the C3DGS host and has no verdicts.** GN-VQ does not run
here; E3's C3DGS comparison (Amendment 12 c) still gets its own pre-registration.

- **Scene:** train only (a development scene), INRIA's 30k checkpoint through E3p's pins, the Tanks & Temples
  dataset through run 5's downloader. Nothing else is fetched.
- **Why now:** E3p's C3DGS check failed at `python -m venv` (the session's Python 3.12.13 has no `ensurepip`),
  before compiling anything (FINDINGS section 13).

**Attempt 1 (2026-09-28; `kaggle/gn_e3q/attempt1/gn3q/`, `59303486`).** Every figure below is from those files.

- **What worked:**
  - **The build.** C3DGS built and imported (all 10 imports ok, head `2a234af5`). It took 204.9 s: the two CUDA
    extensions 112.8 s and 70.4 s, and `torch-scatter` 2.2 s from a PyG wheel, not a source build. Neither fallback
    was needed; the deviations are the six fixed ones.
  - **The inputs.** The restored gsplat wheel matched (install 163.7 s), and the attached E3p output's members
    were reused.
  - **The uncompressed row.** Protocol ii gave 21.293174743652344 dB, the same value as E3p's train row. The frame
    and split checks passed.
- **What failed:** both `compress.py` runs, after 270.8 s (`c3dgs_ft0`) and 273.3 s (`c3dgs_ft5000`).
  - **Where:** in `compress_gaussians` -> `compress_covariance` (`compression/vq.py`, line 231) ->
    `extract_rot_scale` (`utils/splats.py`, line 29). There, `torch.linalg.eigh(cov + eye * 1e-8, UPLO="U")` on
    one float32 batch of 3x3 matrices was refused: `CUSOLVER_STATUS_INVALID_VALUE` from
    `cusolverDnXsyevBatched_bufferSize`.
  - **Memory:** the runs peaked at 3,418,784,768 and 3,419,284,992 bytes allocated.
  - **Output:** no `.npz` was written, so neither run has a row.
- **Session time:** the job took 885.0 s in the queue (`timings.json`), 871.3 s by its own clock.

**Kaggle steps (attempt 2):**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e3q_bench.ipynb` and title it
   **E3q C3DGS smoke**. Its first cell has an "Attempt 2" paragraph; if it does not, the import is stale.
2. Attach "R5 tilequant" and the E3p output, as in attempt 1. **Do not attach attempt 1's output.** Attempt 2
   must be a fresh run, so that all three rows come from one session with the patched wrapper; the uncompressed
   row is re-measured by design.
3. GPU T4 x2 (one is used), Internet on. Save & Run All.
4. Bring back `/kaggle/working/E3q_bundle_2.zip` (look in `~/Downloads`). Its arcname is still `gn3q/`.

| Attach | Required | What E3q takes from it, and why |
|---|---|---|
| **"R5 tilequant"** (the run-5 notebook output) | no, but attach it | **`wheels/` only**: the gsplat wheel, reused when its key matches (E3p reused it on 2026-09-27: torch 2.10.0+cu128, install 167.8 s). Without it the wheel is built (4,404 s in run 5). The harness needs gsplat for protocol ii; C3DGS does not |
| the **E3p notebook output** | no | `e3p_inria/` only: train's three fetched members, so the job skips its 219 MB fetch (28.7 s in E3p). Each member is re-checked by size and CRC32 before it is reused. Nothing else in it is read |
| this notebook's own earlier output | only to resume attempt 2; **never attempt 1's** | `gn3q/` (rows with status `ok` are not rerun) and `gn3q_work/` |

**What it does:** restore, install (the gsplat wheel and the example dependencies; no TorchPQ, no PLAS; no
smoke tests, since nothing in E3q uses the GN code), `gn3q_env.json`, then one job (`kaggle/gn_e3q_scene.py`) on
the first GPU, then the summary and the bundle. The job:

- **fetches** train's three members through E3p's pins (or re-checks an attached copy) and lays them out as INRIA's
  model directory (`cfg_args`, `cameras.json`, `point_cloud/iteration_30000/point_cloud.ply`); downloads the dataset;
- **builds C3DGS** into the session's Python (`e3q_c3dgs.build`): clone at `2a234af55fbe8b90c8829c1436ce80088c4b622b`
  with the glm submodule; `plyfile==0.8.1`, `tqdm` if missing, `torch-scatter` from
  `https://data.pyg.org/whl/torch-<torch>+<cuda>.html`, the two CUDA extensions with `--no-build-isolation`, **all
  with `--no-deps`**; an import check (the packages, both extensions, and C3DGS's `compression.vq` and
  `gaussian_renderer`). Every deviation from the README is written to `meta["c3dgs_build"]["deviations"]`: the
  fixed ones of Amendment 13 b, and any of these when they happen: `plyfile` upgraded (0.8.1 failed to write or read
  a `.ply`), `torch-scatter` built from source (no wheel), an extension rebuilt with `<cstdint>` force-included
  (its log named a missing fixed-width integer type). The build stops at its first failed step;
- **runs C3DGS's `compress.py`** twice, `--finetune_iterations 0` and `5000`, through `e3q_c3dgs_run.py` (it runs
  `compress.py` unchanged as `__main__` and records wall time and the process's peak allocated and reserved GPU
  memory), with `--source_path` pointing at the downloaded dataset (the checkpoint's `cfg_args` names its authors'
  paths); then decodes each `point_cloud.npz` with C3DGS's `npz2ply.py`. The C3DGS runs come before the harness's
  runner, so C3DGS has the GPU to itself. **From attempt 2 on** (Amendment 13 g), the wrapper first installs
  `ChunkedLinalg`: in its process, `torch.linalg.eigh` and `torch.Tensor.det` on a batch `[N, n, n]` run through
  `batched.py`'s `batched_linalg` (8,192 per call, halved on a backend refusal), with the op's own memory layout
  kept; anything else passes through. Its record, `wrapper.linalg_patch` in each `c3dgs_runs` entry, lists every
  call (op, batch size `n`, start batch, reductions, time, and the report-only float64 CPU check on up to 4,096 of
  the call's own matrices), every reduction (`fallbacks`) and the deviation text;
- **evaluates with this project's harness:** a runner holding the INRIA model (E3p's `build_runner`, camera-frame
  and split checks), protocol ii of the uncompressed model and of each decoded `.ply` (read by E3p's loader).
  The `.ply` carries the decoded attributes but not C3DGS's render-time fake quantization;
- **records every failure and goes on** (Amendment 13 f): each step is an E3p `Steps` record, with any error caught
  (status `error`, message and where); rows that could not be produced are written with status `failed` and a
  `reason`. The job exits 0; the bundle cell raises only if the job itself crashed.

**Outputs** (`E3q_bundle_2.zip` from attempt 2; attempt 1's was `gn3q_bundle.zip`; arcname `gn3q/` in both):
- `gn3q_results_train.csv`: rows `uncompressed`, `c3dgs_ft0` and `c3dgs_ft5000`. Each has its status and reason,
  C3DGS's PSNR / SSIM / LPIPS and its own size figure, the `.npz` in bytes, MiB and MB, protocol ii, the `.ply`'s
  splat count, C3DGS's `times.json` parts, wall time and peak GPU memory. The columns are unchanged from attempt 1.
- `gn3q_meta_train.json`: the members; the build, with every command's return code, time and last 60 lines; the
  deviations and the imports; both runs, with the wrapper's `linalg_patch` from attempt 2 on; the frame and split
  checks; `env` and `steps`.
- `gn3q_env.json`.
- `gn3q_summary.json`: the rows next to C3DGS's published train numbers. From attempt 2 on, it also has
  `c3dgs_runs` (per run: the wrapper's status, error, deviations and `linalg_patch`) and `run_deviations`.
- `gn_e3q_train_log_tail.json` and `timings.json`.

Not bundled: the C3DGS checkout (`/tmp/c3dgs`), its outputs and the model directory (`gn3q_work/`).

**Measured runtime, attempt 2** (`kaggle/gn_e3q/attempt2/gn3q/`, rows timestamped 2026-09-28T20:08):
- **Session:** restore 20.1 s; install 160.7 s (restored wheel).
- **The job:** 1,695.0 s in the queue, 1,676.4 s by its own clock. Within it:
  - the INRIA members (E3p's copies re-checked) 4.3 s;
  - the dataset download 352.0 s (66.6 s in attempt 1);
  - the C3DGS build 204.3 s;
  - `c3dgs_ft0` 351.6 s in the wrapper: sensitivity 16.0, clustering 257.7, encode 1.7;
  - `c3dgs_ft5000` 666.4 s: sensitivity 16.6, clustering 257.1, fine-tuning 317.9, encode 1.7;
  - `npz2ply.py` 11.9 / 11.8 s;
  - the harness's runner 42.5 s;
  - protocol ii 8.4 / 7.9 / 8.1 s.
- **Peak memory of the C3DGS runs:** 4.55 GB allocated.
- **The chunked calls:** one `eigh` and one `det` per run, on 281,237 matrices, with no refusal at 8,192.
- **Attempt 1, for comparison:** install 163.7 s; the job 885.0 s in the queue, both runs failing at 270.8 s and
  273.3 s.
- The job still caps the build at 5,400 s and each run at 7,200 s.

**Local checks:**
- `pytest bench/gn/test_gn.py` (107 tests). The E3q tests cover:
  - the build, with a stubbed command runner: every pip install with `--no-deps`, the README deviations, both
    fallbacks used only on their triggers, and a failed step stopping the build;
  - the wrapper running a `compress.py` as `__main__` and recording a raised error;
  - the model layout, and a run's parsing, with sizes in MiB and MB;
  - the job's constants, Amendment 13's published numbers and commit, and `Steps` catching any error;
  - **Amendment 13 g:**
    - the chunked `eigh` and `det` equal the unpatched ops, bitwise, on random symmetric float32 and float64
      batches of 1,000 (chunk 64) and 20,037 (chunk 8,192), with the eigenvector layout and `R.det()` on it
      included;
    - non-batch shapes pass through, and the global RNG is untouched;
    - a refusing backend halves 16 -> 8 -> 4, records both reductions, and remembers 4;
    - the real wrapper chunks a stand-in `compress.py`'s `eigh` and `R.det()` and keeps its record when the script
      raises.
- `python bench/gn/dryrun/dryrun_gn_e3q.py` (6 stages; see its docstring). It uses a local INRIA-like archive and
  stubs every command except `compress.py`, which the **real wrapper** runs as a stand-in for C3DGS's `eigh` /
  `R.det()` on 20,037 matrices; the results equal the unpatched ops. Both runs are decoded and evaluated, with
  protocol ii recomputed independently. It also covers resume, three failures that do not stop the job (the
  failed run keeps its `linalg_patch`), refusals, and the notebook's restore, summary and bundle cells.

Rebuild the notebook with `python kaggle/build_gn_e3q_bench.py` first.

**After attempt 2 (done, 2026-09-29):**
- The bundle is unpacked unchanged into `kaggle/gn_e3q/attempt2/gn3q/` (`a6c6f725`), and FINDINGS section 14
  quotes it (`6568cf25`).
- No verdict exists. Anything quoted from E3q comes from the two bundles; the published numbers are a sanity
  check only (Amendment 13 e).

## E3r notebook (`bench/gn-vq`, `kaggle/gn_e3r_bench.ipynb`, Kaggle title "E3r C3DGS pilot")

**Done: ran on Kaggle on 2026-09-30** (imported at tip `b27e1421`) **and committed.** The bundle
`~/Downloads/E3r_bundle.zip` (61,230 bytes, SHA-1 `e108184f480479a475e31feca10220cf5a2e8c57`) is unpacked unchanged
in `kaggle/gn_e3r/gn3r/` (17 files, `9c28cc89`); FINDINGS section 15 quotes it (`2eb091f9`), re-checked by
`bench/gn/check_s15.py` (`5fda2ea7`). Nothing in E3r is left to run; the notebook stays as it ran.

**Measured runtime** (`timings.json`, the metas' `timings_s`):
- setup: restore 45.0 s, install 149.9 s (the restored wheel), C3DGS build 201.1 s;
- train job: 7,483.6 s by its own clock, 7,500.3 s in the queue, inside the estimate's 5,362-8,309 s;
- bicycle job: 594.7 s, 600.0 s in the queue, above the estimate's 492-498 s. Its download (290.9 s against E3p's
  256.8 s) and runner (208.0 s against 182.6 s) were slower, and the estimate counted neither the two GN cache writes
  (20.4 s) nor the member re-check (5.0 s);
- setup plus the train job: 7,896.3 s (2.2 h), inside the session estimate of 5,747-8,694 s.

What follows is how it was run. E3r is **pre-registered in `PREREG_GN.md` Amendment 14** (`693a6a4b`, docs only, before any E3r
code) with **note f** (`a850c4ea`: every run seeded as C3DGS's own `safe_state` seeds) and **note g** (`b06f9293`: a
memory check restricts every C3DGS step to train). It is an **engineering pilot of the C3DGS host with no verdicts**:
what the C3DGS arm's pre-registration needs to know. Train and bicycle (development scenes), INRIA's 30k checkpoints;
the gate scenes untouched.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e3r_bench.ipynb` and title it
   **E3r C3DGS pilot**.
2. Attach **"R5 tilequant"** (the run-5 output) and **"E3p INRIA pilot"** (the E3p notebook output).
3. GPU T4 x2 (both are used), Internet on. Save & Run All.
4. Bring back `/kaggle/working/E3r_bundle.zip` (look in `~/Downloads`); its arcname is `gn3r/`.

| Attach | Required | What E3r takes from it, and why |
|---|---|---|
| **"R5 tilequant"** | no, but attach it | **`wheels/` only**: the gsplat wheel, reused when its key matches (E3q attempt 2 reused it: install 160.7 s). Without it the wheel is built (4,404 s in run 5) |
| **"E3p INRIA pilot"** | no, but attach it | **`e3p_inria/` only**: bicycle's and train's three pinned members (1.52 GB and 0.25 GB `.ply`), re-checked by size and CRC32 before reuse; without it they are fetched (141.2 s and 28.7 s in E3p) |
| this notebook's own earlier output | only to resume | `gn3r/` (rows with status `ok` are not rerun) and `gn3r_work/` (the probe records and C3DGS's `.npz` files) |

**What it does:** restore; install (as E3q); **build C3DGS once** (`gn_e3r_scene.py --build_only`,
`gn3r_c3dgs_build.json`); then **two jobs in parallel**, bicycle on GPU 0 and train on GPU 1
(`kaggle/gn_e3r_scene.py`, Amendment 14 d's order). **Bicycle runs no C3DGS step** (Amendment 14 g): it measures the
runner, the uncompressed model's protocol ii and the two 16 x 16 GN passes, and ends. **Train** runs everything:

1. **Probe run:** C3DGS at K = 4,096 and the default threshold, no fine-tuning. The hooks record its colour VQ:
   input, masks, codebook, labels, quantizer.
2. **Harness phase:**
   - the runner, with the frame and split checks;
   - protocol ii of the uncompressed model;
   - the **16 x 16 GN passes** (even views and all train views, cached in `/tmp/gn3r_cache`);
   - the colour-quantized splats' **trace share**;
   - the **SH-only cross-validation**: 7 GN-VQ runs on the even-view metric, scored by odd-view dMSE, giving
     `rho_cv`;
   - the **calibration**.
3. **Injected runs:** GN-VQ at `rho_cv` inside C3DGS's own run, with the lifted check and the set against the
   probe's; then the same with 5,000 fine-tuning iterations, plus the label-survival check.
4. **The other K** (1,024, 16,384, 65,536) and the thresholds 0.6e-6 x 3^j.
5. **Protocol ii of every decoded row,** one `.ply` at a time.

The cross-validation and the injection hold **one device copy** of the floored metric (`metric_store`, as E3p;
bit-identical to the full-copy path, a CPU test), the reference colours stay in host memory, and the metric's buffer
is released during the scoring renders (Amendment 14 g).

Every C3DGS run is seeded with 0 (`--seed 0`) and goes through E3q's wrapper. A run out of GPU memory is retried once
with `--data_device cpu`, recorded as a deviation. No new C3DGS run starts after 11.5 h minus the job's 1,800 s
reserve. Everything else is recorded and continues.

**Outputs** (`E3r_bundle.zip`, arcname `gn3r/`):
- `gn3r_results_<scene>.csv`: `uncompressed`, the 7 `gnvq_cv_rho*` rows, `c3dgs_k<K>`, `gnvq_k4096`,
  `gnvq_k4096_ft5000` and `c3dgs_k4096_j<j>`. Each row has its status and reason, the counts, sizes, both
  evaluations, times, memory, the data device, the injection's checks, the quantizer states and the geometry SHA-1.
- `gn3r_meta_<scene>.json`: the steps, the runs with their wrapper records, the GN metrics, the colour share,
  `pruned_trace_check` (Amendment 14 h), `rho_cv`, the CV scores and the calibration.
  - `pruned_trace_check` is `{status, n_splats, n_pruned, n_pruned_tr0, n_tr0_all, mask_source: "probe"}`.
  - Its status is `ok`, `not_computed` with a reason, or on bicycle `not_applicable`.
  - It is also in `gn3r_summary.json`, and it is no CSV column.
- `gn3r_cv_rho<rho>_<scene>.json`: the GN-VQ reports.
- `gn3r_c3dgs_build.json`, `gn3r_env.json`, `gn3r_summary.json` (each knob's byte and PSNR ranges and the rest,
  no verdict), the log tails and `timings.json`.

Not bundled: `gn3r_work/` (the probe records, `.npz` files and model directories), `/tmp/gn3r_cache` and the C3DGS
checkout.

**Runtime, an estimate, not a measurement** (`bench/gn/e3r_estimate.py`, `estimate_g`, Amendment 14 g, from E3q's,
E3p's and E2c's files):

| Part | Estimate |
|---|---|
| train job | 5,362-8,309 s |
| bicycle job, GN passes only | 492-498 s |
| setup (restore, install, build) | 385 s |
| **session, both jobs in parallel** | **5,747-8,694 s (1.6-2.4 h)** |

The upper end assumes C3DGS's colour clustering grows linearly with K; nothing at K other than 4,096 has been measured.
Amendment 14 e's earlier table (bicycle with C3DGS: up to 13.0 h) is superseded by g.

**GPU memory, computed from the code** (`bench/gn/e3r_memory.py`; the numbers are in
`kaggle/gn_e3r_memory/e3r_memory.json`; GB = 10^9 bytes; the T4 has 15.64 GB):

- **The 16 x 16 metric** is 544 bytes per splat as stored (float32, 136 packed values). The GN pass accumulates it
  for every splat, at 628 bytes per splat with its sums. The splats that need the metric in C3DGS are the
  colour-quantized ones. Their count is known only after C3DGS runs, and the checkpoint bounds it only by the model:
  6,131,774 of bicycle's 6,131,954 splats touch a tile in some train view. So one device copy is at most 3.34 GB on
  bicycle and 0.56 GB on train.
- **C3DGS's own peak** is the backward pass of its sensitivity computation at its worst train view. The code gives:
  - 1,850 bytes per splat: its parameters and gradients, the fake-quantized features, the rasterizer's per-splat
    state and 75-float backward buffers, the hooks' temporaries;
  - the images, which are on the GPU with `--data_device cuda`;
  - 36 bytes per tile instance. The instances were counted with the rasterizer's own formulas on the pinned
    checkpoints: at most 6,254,053 per view on train and 11,798,558 on bicycle.

  | | From the code | With train's unexplained rest (470 bytes per splat) | Measured |
  |---|---|---|---|
  | train (1,026,508 splats, images on the GPU) | 4.068 GB | 4.551 GB | 4.551 GB (E3q), 89.4% explained |
  | bicycle, images on the GPU | 14.16 GB | 17.05 GB | - |
  | bicycle, images on the CPU | 11.80 GB | 14.68 GB | - |

- **E3r's steps, at their largest** (bicycle; train's are all below 5 GB):

  | Step | As coded at `290e62f5` | Now (one metric copy, host colours) |
  |---|---|---|
  | GN pass, 16 x 16 (E3p's measured 7.99 GB plus the width) | 8.41 GB | 8.41 GB |
  | cross-validation, GN-VQ | 12.57 GB, plus a 6.67 GB float64 transient in `floored_metric` | 8.06 GB |
  | cross-validation, scoring renders | 11.51 GB | 5.82 GB |
  | injected run's colour step (C3DGS's state included), images on GPU / CPU | 15.11 / 12.75 GB | 11.78 / 9.41 GB |

  C3DGS's sensitivity pass precedes the colour step in every C3DGS run. At 11.80-17.05 GB, before two CUDA
  contexts and fragmentation, it is the step that does not fit. Hence Amendment 14 g: the C3DGS steps run on
  train only, and bicycle measures the GN passes (8.41 GB).

**Local checks:**
- `pytest bench/gn/test_gn.py` (116 tests). E3r's cover:
  - the 16 x 16 metric's AC block being the frozen metric;
  - the generic floor, update and assignment at 16;
  - the quantizer against C3DGS's fake quantizers and `save_npz`;
  - GN-VQ at 16;
  - the hooks in the CPU stand-in: observe and record change nothing and never call `get_features`, the probe
    record, injection paired (the same geometry SHA-1), labels surviving a fine-tune, a missing metric an error;
  - the job's constants and both estimates against Amendment 14's text;
  - the one-device-copy layout at 16, bit for bit against the full-copy path;
  - the tile formula on a splat whose footprint is known by hand, and the committed memory check reproducing
    Amendment 14 g's numbers.
- `python bench/gn/dryrun/dryrun_gn_e3r.py` (8 stages, about 90 s). It covers:
  - the notebook and the build;
  - train end to end through the **real wrapper and hooks** on the stand-in, including an out-of-memory retry;
  - bicycle's GN passes with no C3DGS run;
  - resume, a failed build, a passed deadline and refusals;
  - the restore, summary and bundle cells.

Rebuild the notebook with `python kaggle/build_gn_e3r_bench.py` first.

**After the run:**
1. Unpack `E3r_bundle.zip` into `kaggle/gn_e3r/` (arcname `gn3r/`), check every file against its zip entry, and
   make a data-only commit.
2. Read `gn3r_summary.json`:
   - `build`;
   - train's `knob_K` and `knob_threshold` (bytes and PSNR ranges: which knob spans enough rate for BD-rate);
   - bicycle's `gn` (the 16 x 16 passes' time and size; their peaks are in the meta's steps);
   - `colour_share`;
   - `pruned_trace_check` (train; report-only, Amendment 14 h): `n_pruned_tr0` against `n_pruned` is how many of
     C3DGS's pruned splats gsplat also sees with zero weight, and `n_tr0_all` how many it sees so in all. This is
     visibility agreement between the two rasterizers, not render parity;
   - `rho_cv` and `cv_odd_scores`;
   - `calibration`;
   - `injected`: `set_same_as_probe`, the geometry SHA-1 against `probe_geometry_sha1`, `lifted_check_pass`,
     `labels_survived`;
   - `missing_or_failed`.
3. Then read the meta's steps and runs.

No verdict exists. The injected row against the probe row is an engineering number, not a comparison
(Amendment 14 a). Then write the C3DGS arm's pre-registration.

**Done (2026-09-30):** steps 1-3 above, then FINDINGS section 15. See "E3r results, section 15 and check_s15" under
Session decisions.

## E4p notebook (`bench/gn-vq`, `kaggle/gn_e4p_bench.ipynb`, Kaggle title "E4p C3DGS fork pilot")

**Ran on Kaggle; bundle committed data only** (`kaggle/gn_e4p/gn4p/`, 11 files, `60c4839b`; zip 298,965 bytes, SHA-1
`7641a3cdc980e08a2b80cfa726bad68805a9af5a`). FINDINGS section 16 quotes it (`75c53e09`). What follows is how it
was built and run. E4p is **pre-registered in `PREREG_GN.md` Amendment 15** (`573142ac`) with
**note i** (`85b43cff`) and **note ii** (`fcd1914f`). It is **exploratory, with no verdict**: E4's rows, measurements and
fine-tuning on **train** (a development scene), before E4. It may only raise E4's process count or fix bugs.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e4p_bench.ipynb` and title it
   **E4p C3DGS fork pilot**.
2. Attach **"R5 tilequant"** (the run-5 output) and **"E3p INRIA pilot"** (the E3p notebook output).
3. GPU T4 x2 (both are used), Internet on (the OGC clone, the dataset). Save & Run All.
4. Bring back `/kaggle/working/E4p_bundle.zip` (look in `~/Downloads`); its arcname is `gn4p/`.

| Attach | Required | What E4p takes from it |
|---|---|---|
| **"R5 tilequant"** | no, but attach it | **`wheels/` only**: the gsplat wheel, reused when its key matches |
| **"E3p INRIA pilot"** | no, but attach it | **`e3p_inria/` only**: train's three pinned members, re-checked by size and CRC32 |
| this notebook's own earlier output | only to resume | `gn4p/` and `gn4p_work/` |

**What it does:** restore; install (as E3r, plus `psutil`); **build C3DGS once** (`gn_e4p_scene.py --build_only`,
`gn4p_c3dgs_build.json`); then **two jobs in parallel**, both with `--keep_data`:
- **GPU 0, `gn_e4p_fork_train`:** the OGC clone (`/tmp/ogc_fork`, HEAD `49ccae72` or the job stops with exit 3 before
  any row); the probe run; E3r's harness phase (`rho_cv`); note ii's geometry, the uncompressed model's renders at
  the orbit cameras and the coverage; processes seeded 0, 1 and 2, each one C3DGS run with the fork, then every row's
  `.npz` measured, decoded and evaluated; the probe evaluated from its `.npz` after process 0.
- **GPU 1, `gn_e4p_ogc_train`:** its own clone (`/tmp/ogc_ogc`); OGC's dependencies (only missing ones, only into
  `/tmp/ogc_deps`); their Table 19 commands; their exact Gram (`/tmp/gn4p_cache/train_ogc_A.pt`, about 1 GB); our
  16 x 16 `M` recomputed and compared; whether job fork's cached `M` is bit-identical to it.

Rules as Amendment 15 d: images on the GPU first; a C3DGS run out of GPU memory retried with `--data_device cpu`, and
the scene's later runs on the CPU; one whole rerun when a primary row (2, 3, 5) is lost, a failed check included;
secondary failures recorded only; no new C3DGS run after 11.5 h minus the 1,800 s reserve.

**Outputs** (`E4p_bundle.zip`, arcname `gn4p/`; nothing of OGC's, no `.npz` / `.ply` / `.pt`):
- `gn4p_results_train.csv`: `uncompressed`, `probe`, and `p<seed>_<row>` for rows `c3dgs`, `ogc`, `ogc_lam1e6`,
  `gnvq_rho0`, `scalar`, `gnvq_cv` and `c3dgs_ft`, `ogc_ft`, `gnvq_cv_ft` (status, reason, attempt, data device,
  C3DGS's and protocol ii's metrics, the per-view PSNR, bytes, per-array sizes, index entropy and distinct indices,
  fidelity per angle, GN-VQ iterations and stopping, per-row time / GPU peak / host RSS, checks, geometry SHA-1).
- `gn4p_cv_train.csv`: the 7 CV rows (E3r's columns).
- `gn4p_meta_fork_train.json` and `gn4p_meta_ogc_train.json`: steps (each with `host_rss`), runs with the wrappers'
  records (`e4p.fork`: rows, costs, checks, state hashes), processes and attempts, note ii, `session_ram`.
- `gn4p_ogc_train.json`: the clone, `deps`, `table19` (against the published row), `exact_gram`, `comparison`,
  `fork_job_cache`.
- `gn4p_summary.json`, `gn4p_c3dgs_build.json`, `gn4p_env.json`, `timings.json`, the two log tails.

**Estimate (before the run; from E3r's measured train parts, kaggle/E4_DESIGN.md section 7's method; an estimate):**
- **job fork, about 8,700 s (2.4 h) without note ii's renders:** download 219.9 s, runner 46.1 s, protocol ii 8.1 s,
  GN passes 28.5 s, CV 719.9 s, the probe about 366 s, then about 2,440 s per process (about 1,240 s for the six
  rows, about 1,200 s for the three fine-tunes). OGC's two rows are taken at our per-iteration rate (about 74 s
  each); their update runs on the CPU, so that is an assumption.
- **note ii's orbit renders:** at most six times protocol ii's per-row time (E3r: 7.7-7.8 s for 38 views) per row:
  up to about 1,260 s over the 27 rows, plus about 55 s for the reference renders. So job fork is about 8,700-10,000 s.
- **setup:** about 396 s (E3r: restore, install, build).
- **job ogc:** not estimable: their PyTorch renderer has not run on a T4 here (two statistics passes over 263 views,
  7 evaluations of 38 views). Our GN pass (18.2 s) and runner (46.1 s) are E3r's. The deadline caps it.
- **GPU memory:** C3DGS peaked at 4.71-4.74 GB on train in E3r; at the colour step about 4.27 GB of C3DGS's state
  (Amendment 14 g's check) plus OGC's assignment chunk (1.76 GB), so about 6.0 GB; job ogc: their accumulator
  (1.05 GB) plus their renderer.
- **host RAM: never measured** (that is what E4p's `host_rss` records are for); roughly 12-14 GB for both jobs, a guess
  from the arrays they hold.

**After the run:**
1. Commit the bundle unchanged, data only, in `kaggle/gn_e4p/gn4p/` (check each file against its zip entry; CSVs
   CR-insensitively, as before).
2. Check Dace's reading against the files before anything is written. Reading order in `gn4p_summary.json`:
   1. `build`, then `scenes.train`: `dropped`, `scene_device`, `processes` (each attempt: device, kind, oom,
      lost rows, checks), `deviations`, `missing_or_failed`, `failed_steps`;
   2. `ogc_clone` (HEAD), and every row's `status` / `reason` / `checks_ok` in `rows`;
   3. `primary_components` D1 and D2 (`D_sp`, `D_s`, `v_s`, `SD_pool`, `SE_noise`; no verdict), then `secondaries`
      and `per_row_over_processes`;
   4. `note_ii`: `geometry.conditioning`, `coverage`, `fidelity_per_angle`, `terciles`, `power_check` (a proposed
      process count is for a dated note before any E4 code), `cost_per_row`, `fidelity_render_time_total_s`;
   5. `gn_vq_runs` (iterations, stopping), `ogc_row_times`;
   6. `ogc_job`: `deps` (installed or skipped, why), `table19` (each row minus the published), `exact_gram`,
      `comparison`, `fork_job_cache`;
   7. `steps` and `ogc_job_steps` (time, GPU peak, `host_rss_peak_bytes`) and `session_ram`.
3. FINDINGS section 16 (E4p) and its checker; then **the E4 session-assignment note** (Amendment 15 g), from note i's
   estimates corrected by E4p's measured times and host RSS.

## E4q notebook (`bench/gn-vq`, `kaggle/gn_e4q_bench.ipynb`, Kaggle title "E4q C3DGS dissection")

**Built, not run** (Amendment 16 b-c, `1f0b7e15`, with note i, `de49bd24`). E4q is **exploratory: no verdict, no bar, no
gate**. It runs on development scenes only: **train** and **treehill**, which note i found fits with its images on the
CPU and can be fetched. Its findings choose the gate hypothesis of a later amendment; train and treehill can never be
gate scenes. No gate scene is read.

**Kaggle steps:**

1. Import the notebook from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e4q_bench.ipynb` and title it
   **E4q C3DGS dissection**.
2. Attach **"R5 tilequant"** (the run-5 output) and **"E3p INRIA pilot"** (the E3p notebook output).
3. GPU T4 x2 (both are used), Internet on (the OGC clones, treehill's INRIA members and both datasets). Save & Run All.
4. Bring back `/kaggle/working/E4q_bundle.zip` (look in `~/Downloads`); its arcname is `gn4q/`.

| Attach | Required | What E4q takes from it |
|---|---|---|
| **"R5 tilequant"** | no, but attach it | **`wheels/` only**: the gsplat wheel, reused when its key matches |
| **"E3p INRIA pilot"** | no, but attach it | **`e3p_inria/` only**: train's three pinned members, re-checked by size and CRC32 (treehill's are fetched by its job through note i's pins) |
| this notebook's own earlier output | only to resume | `gn4q/` and `gn4q_work/` |

**What it does:** restore; install (as E4p); **build C3DGS once** (`gn_e4q_scene.py --build_only`,
`gn4q_c3dgs_build.json`); then **two jobs in parallel**, both with `--keep_data`, each with its own OGC clone:
- **GPU 0, `gn_e4q_train`** (images on the GPU first): the probe run; E3r's harness phase (`rho_cv`, compared with E4p's
  1e-2); `lam_cv` (OGC at each of six `lam` on the probe's set with the even-view metric, scored on the odd views,
  `gn4q_lamcv_train.csv`); note ii's geometry and coverage; **two default-point processes** (seeds 0 and 1) with the 13
  rows (`c3dgs`, `gnvq_cv`, the eight ladder rows, `lad_all`, `ogc`, `ogc_lamcv`), the seed-0 one with the chunk check
  (OGC at 100,000 against 25,000); the probe evaluated from its `.npz` after the first; then the best ladder row and
  **the sweep** (j = -2, -1, +1, +2, one process each, five rows).
- **GPU 1, `gn_e4q_treehill`**: INRIA's members through note i's pins, the dataset through E3p's path; `cfg_args` and the
  loaded size checked against note i's `images_4` 1267 x 832 before any C3DGS run (any other size: not started); its
  runs **start with the images on the CPU** (note i); the same harness, `lam_cv`, note ii and two default-point
  processes; no sweep, no chunk check.

Failures (Amendment 16 b): one CPU retry on running out of GPU memory (the scene's later runs then on the CPU); a scene
dropped if its first process runs out of memory on the CPU before any result; a failed row recorded and the rest run; no
rerun; no new C3DGS run after 11.5 h less the 1,800 s reserve.

**Outputs** (`E4q_bundle.zip`, arcname `gn4q/`; nothing of OGC's, no `.npz` / `.ply` / `.pt`):
- `gn4q_results_<scene>.csv`: `uncompressed`, `probe`, `p<seed>_<row>` at the default point and `j<+-j>_p0_<row>` at the
  sweep's points (status, reason, alias, data device, `rho_cv`, `lam_cv`, C3DGS's and protocol ii's metrics with the
  per-view PSNR, bytes, per-array sizes, index entropy, codewords used, the fidelity per angle as mean PSNR and as the
  PSNR of the pooled MSE, GN-VQ's iterations, stop, last relative drop and reseedings, the row's spec, its table range
  against the int8 grid, the quantizer state at its save, per-row time / GPU peaks / host RSS, checks, geometry SHA-1,
  the process's peaks with the reserved one folded).
- `gn4q_cv_<scene>.csv` (E3r's columns) and `gn4q_lamcv_<scene>.csv` (the six `lam`).
- `gn4q_meta_<scene>.json`: steps (each with `host_rss`), runs with the wrappers' records (`e4p.fork`: rows, costs,
  checks, `lad_all_vs_ogc`, `chunk_check`), processes and attempts, `best_ladder`, `loaded_size_check`, note ii,
  `session_ram`.
- `gn4q_summary.json`, `gn4q_c3dgs_build.json`, `gn4q_env.json`, `timings.json`, the two log tails.

**Estimate (Amendment 16 e, `bench/gn/e4q_estimate.py`; an estimate):** train 10,432-11,263 s, treehill 6,575-24,247 s
(flat to linear in the splat count), one session of 10,861-24,676 s (3.0-6.9 h) with setup. Not included: treehill's
CPU images' cost, which note i made the start (no E4p run measured C3DGS with `--data_device cpu`), and chunk 25,000's
own speed.

**After the run:**
1. Commit the bundle unchanged, data only, in `kaggle/gn_e4q/gn4q/` (check each file against its zip entry; CSVs
   CR-insensitively).
2. Check Dace's reading against the files before anything is written. Reading order in `gn4q_summary.json`, per scene:
   1. `build`; `loaded_size_check` (treehill); `scene_device`, `dropped`, `deviations`, `missing_or_failed`,
      `failed_steps`, and `processes` (each attempt: device, kind, oom, checks failed);
   2. `ogc_clone` (HEAD); every row's `status` / `reason` / `checks_ok` in `rows`, and the aliases;
   3. `rho_cv` with `cv_odd_scores` and, on train, `rho_cv_equals_e4p`; `lam_cv` with `lam_cv_scores` and `lam_cv_rows`;
   4. `lad_all_vs_ogc` (labels agreeing, codewords both use) and `differences.lad_all_minus_ogc`: the residual the
      ladder's factors do not explain; then `chunk_check` (train);
   5. `differences`: every ladder row minus `gnvq_cv`, then `gnvq_cv` against `c3dgs`, `ogc` and `ogc_lamcv`, and
      `ogc_lamcv` minus `ogc`, each with `D_sp`, `D_s`, `v_s`, `SE_noise` (1 degree of freedom) in protocol ii, C3DGS's
      evaluation and bytes; `per_row_default` (codewords used, table ranges against the grid, quantizer states);
   6. `best_ladder`, `sweep` and `bd` (train);
   7. `fidelity_per_angle` (mean PSNR and pooled-MSE PSNR), `terciles`, `note_ii` (geometry, coverage);
   8. `steps` (time, GPU peaks allocated and reserved, `host_rss_peak_bytes`) and `session_ram`.
3. FINDINGS section 17 (E4q) and its checker; then the gate amendment, written after E4q's findings.

## E5p notebook (`bench/gn-vq`, `kaggle/gn_e5p_bench.ipynb`, Kaggle title "E5p OGC dissection pilot")

**Attempt 1 ran on 2026-10-08 and produced no data** (`kaggle/gn_e5p/attempt1/gn5p/`, `a56a0bcf`; Amendment 18 a).
**Attempt 2: run, bundle committed (`8eadc81e`)** (Amendment 17 c, e, h, `b3923bfb`; Amendment 18, `f13193cb`). E5p is a **pilot on
train: mechanics and timing, no verdict.** It runs no gate scene and reads none. GN-VQ runs in neither E5p nor E5
(Amendment 17 a).

**Kaggle steps (attempt 2):**

**Gotcha:** re-import the notebook before every attempt. Its first output must be the `OGC PREFLIGHT` lines; if it
starts with discover's dict instead, it is a stale notebook: cancel it.

0. **Upload the private dataset once** (Kaggle, Datasets, New Dataset): file `F:\ogc_backups\E5p_ogc_src_wrapped.zip`
   (3,738,955 bytes, SHA-1 `17e3fd7e`; it holds only `ogc-3dgs-49ccae72.zip`, stored, which holds `ogc-3dgs/` with its
   `.git`), title **"E5p OGC source 49ccae72"**, visibility **Private**. Never make it public. Kaggle unpacks the
   wrapper and keeps the inner zip (and its `.git`) intact; the job also reads the wrapper itself if it is not unpacked.
1. Open the notebook "E5p OGC dissection pilot" and re-import it from
   `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e5p_bench.ipynb` (8 cells; the markdown
   names Amendment 18 and `ogc_gram_ours`).
2. Attach **"E3p INRIA pilot"**, **E5p attempt 1's output** (its `wheels/` holds the torch 2.11.0+cu128 wheel) and the
   private dataset **"E5p OGC source 49ccae72"**. "R5 tilequant" is optional (every attached `wheels/` is merged).
   Step 1b's output, before any install, has one `OGC PREFLIGHT` line per source (the URL and every dataset copy: ok /
   FAIL, HEAD, tree, reason) and the source the chain will use; it is also in `gn5p_ogc_preflight.json` and the job's
   meta (`ogc_preflight`).
3. GPU T4 x2 (the job uses one), Internet on (OGC's URL and the dataset). Save & Run All.
4. Bring back `/kaggle/working/E5p_bundle_2.zip` (look in `~/Downloads`); its arcname is `gn5p/`.

| Attach | Required | What E5p takes from it |
|---|---|---|
| **"E3p INRIA pilot"** | no, but attach it | **`e3p_inria/` only**: train's three pinned members, re-checked by size and CRC32 |
| **E5p attempt 1's output** | no, but attach it | **`wheels/` only** (key `33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5` if the image is unchanged; otherwise a rebuild, about 66 min). Its `gn5p/` and `gn5p_work/` are **not** restored (no `gn5p_attempt.json`) |
| **"E5p OGC source 49ccae72"** (private) | no, but attach it | uploaded as `E5p_ogc_src_wrapped.zip`; found anywhere under `/kaggle/input` as the inner `ogc-3dgs-49ccae72.zip`, the wrapper, or an unpacked copy with `.git` (every path found is logged): OGC's code if the URL fails (Amendment 18 c) |
| "R5 tilequant" | no | `wheels/` only |
| this notebook's own attempt-2 output | only to resume | `gn5p/` and `gn5p_work/`, restored only when `gn5p/gn5p_attempt.json` says attempt 2 |

**OGC's source (Amendment 18 c, e):** the job tries the URL, then the dataset under `/kaggle/input` (the zip, or an
unpacked `ogc-3dgs*` directory with its `.git`, or without one by its files' tree), each verified by HEAD `49ccae72`,
tree `9feebced` and a clean working copy; the dataset's copy is cloned out of its `.git` with `core.autocrlf` off (the
zip's own files have Windows line endings and no executable bits, so they would not hash to the tree). If neither
verifies, OGC's rows are computed by `bench/gn/ogc_derived.gram_kmeans_ours` (`impl` `ogc_derived`) and `ogc_gram_ours`
is not computed. `ogc_source`, every attempt's hashes and git's output are in `gn5p_meta_train.json` (`ogc_clone`).
OGC's copies (`/tmp/ogc_train`, `/tmp/ogc_train_dataset`) and their file list (`/tmp/ogc_train_manifest.json`) never go
under `/kaggle/working`; the bundle step refuses any file matching one of OGC's paths or hashes.

**What it does:** restore; install (as E4q); **build C3DGS once** (`gn5p_c3dgs_build.json`); then **one job**,
`gn_e5p_train`, with `--keep_data`:
- INRIA's members and the dataset; the OGC clone (HEAD checked); **no probe run, no cross-validation**; the runner,
  protocol ii of the uncompressed model, **the full-train-view 16 x 16 GN pass only**; note ii's geometry and coverage;
- **four processes**, each one C3DGS run with E5's fork (`kaggle/e5_hooks.py`) and the wrapper's `--eval_device_fix`:
  1. j = 0, seed 0, images on the GPU: `c3dgs`, `ogc_plain`, `ogc_scalar`, `ogc_gram`, then fine-tuning of `c3dgs` and
     `ogc_gram` (5,000 iterations);
  2. j = 0, seed 1, **images forced onto the CPU** (Amendment 17 c: exercises e.2): the same;
  3. j = -1 and j = +1 (colour threshold 0.2e-6 and 1.8e-6), seed 0: the four rows;
  in every process, while OGC's rows come from their code, **`ogc_gram_ours`** (Amendment 18 d, report only, not
  fine-tuned): our `gram_kmeans_ours` with `ogc_gram`'s settings from the same inputs and metric.

Failures (Amendment 15 d, as E4q): one CPU retry on running out of GPU memory (the scene's later runs on the CPU); the
scene dropped if its first process runs out of memory on the CPU before any result; a failed row recorded and the rest
run; no rerun; no new C3DGS run after 11.5 h less the 1,800 s reserve. One status rule: a row is `ok` when protocol ii
measured it and its process's checks held; C3DGS's evaluation is recorded beside it.

**Outputs** (`E5p_bundle_2.zip`, arcname `gn5p/`; nothing of OGC's, no `.npz` / `.ply` / `.pt`; `gn5p_attempt.json`):
- `gn5p_results_train.csv`: `uncompressed`, `p<seed>_<row>` at j = 0 (fine-tuned rows `*_ft`), `j<+-j>_p0_<row>` at
  j = -1 and +1 (status, reason, data device, OGC's metric, `impl`, `ogc_source`, C3DGS's evaluation or its error, protocol ii per view,
  bytes, per-array sizes, index entropy, codewords used, fidelity as mean PSNR and pooled-MSE PSNR, OGC's time, the
  table range against the int8 grid, the quantizer state at the save, labels surviving fine-tuning, per-row time, GPU
  peaks, host RSS at start and peak, OGC's second metric copy in bytes, checks, geometry SHA-1, the process's peaks);
- `gn5p_meta_train.json`: steps (each with `host_rss`), runs with the wrappers' records (`e4p.fork`: rows, costs,
  checks; `eval_device_fix`: the names replaced, calls, moved calls), processes and attempts (each with `c3dgs_eval`:
  rows evaluated, raised, the errors), `gn`, note ii, `session_ram`;
- `gn5p_summary.json`, `gn5p_c3dgs_build.json`, `gn5p_env.json`, `timings.json`, the log tail.

**Estimate (`bench/gn/e5_estimate.py`, an estimate):** with `ogc_gram_ours` (`estimate(1)`, Amendment 18 d)
4,832-5,776 s, 1.34-1.60 h, plus setup (about 420 s with the wheel restored; attempt 1's install took 4,120 s with a
rebuild); Amendment 17 g's four rows were 4,411-5,292 s. E5 with the row: 66,193-101,091 GPU-seconds (18.4-28.1
GPU-hours; Amendment 17 g: 59,873-93,859). Not included: the CPU images' cost in fine-tuning and in C3DGS's evaluation
(process 2), a retry.

**After the run:**
1. Commit the bundle unchanged, data only, in `kaggle/gn_e5p/attempt2/gn5p/` (check each file against its zip entry;
   CSVs CR-insensitively).
2. Check Dace's reading against the files before anything is written. Reading order in `gn5p_summary.json`:
   1. `build`; `scene_device`, `dropped`, `deviations`, `missing_or_failed`, `failed_steps`, `skipped_steps`, and
      `processes` (each attempt: device, kind, oom, checks failed; process `j0_p1` on the CPU);
   2. `ogc_source` and `ogc_clone` (each attempt: source, verified, hashes, error, git's output); `gn` (the full
      pass only); every row's `status` / `reason` / `checks_ok` / `impl` in `rows`;
   3. **e.2:** `c3dgs_eval_per_process` (every row evaluated in every process, `j0_p1` included) and
      `eval_device_fix_per_process` (moved calls only in `j0_p1`); `per_row` `c3dgs_eval_error` empty;
   4. **h:** `ogc_rows_host_memory` (each OGC row's time, GPU peaks, host RSS at start and peak, and the second metric
      copy for `ogc_plain` and `ogc_scalar`);
   5. `differences_j0`: `ogc_gram` against `c3dgs` and `ogc_scalar`, `ogc_scalar` against `ogc_plain`, `ogc_plain`
      against `c3dgs`, and after fine-tuning `ogc_gram_ft` against `c3dgs_ft`, each with `D_sp`, `D_s`, `v_s`,
      `SE_noise` (1 degree of freedom) in protocol ii, C3DGS's evaluation and bytes;
   6. `bd_points`, `bd` (degree 2 over three points) and `primaries_values` (P1, P2: values only, no verdict);
   7. `fidelity_per_angle_j0` (mean PSNR and pooled-MSE PSNR), `note_ii`;
   7a. **Amendment 18 d:** `ogc_gram_ours_vs_ogc_gram` per process (label agreement, codebook max abs diff, per-array
      bytes, `.npz` bytes, PSNR_ii), `differences_j0.ogc_gram_ours_minus_ogc_gram` (with `SE_noise`), and
      `ogc_gram_vs_e4q_ogc` (report only; an exact match is not expected);
   8. `steps` (time, GPU peaks allocated and reserved, `host_rss_peak_bytes`) and `session_ram`; job time against
      Amendment 17 g.
3. FINDINGS section 18 (E5p) and its checker. Then, by Amendment 17 c, any bug fix or process-count change as a dated
   note before any E5 code; then E5's build (the Deep Blending data path, the seven scenes' constants, the verdict, the
   multi-session notebook), the seven-scene feasibility note (e.3, with h's host memory) and the session-assignment
   note (e.4).

## Session decisions (E0, 2026-09-19)

These are the decisions from building E0 whose reasons `PREREG_GN.md` and the code comments don't
give. Where PREREG or the code already records *what* was decided, the entry says so and adds the
*why*. Every decision below was made before E0 ran, so none was made or changed after a result
existed.

### The seven choices flagged at the end of the build

1. **Verdict order: `incomplete` > `invalid` > `fail` > `inconclusive` > `pass`.** The order itself
   is in PREREG Amendments 2-3 and `g0.py`. A misordered non-tied pair means `fail` even when fewer
   than 6 pairs are non-tied. (Under Amendment 2 a ratio outside 0.5-2x was a `fail` too; since
   Amendment 3 the ratio is reported as calibration and never decides the verdict.)
   - `fail` beats `inconclusive` because each failure is evidence against the metric, and a shortage
     of informative pairs can't cancel it. `inconclusive` means "too little evidence either way", so
     it applies only when nothing disagrees.
   - `invalid` outranks `fail` because a failed validity check means the measurement can't be trusted.
   - `incomplete` outranks everything because a missing row makes every count meaningless.
2. **Equal predictions on a non-tied pair count as disagreeing.** This is in PREREG and `g0.py`. The
   rule asks whether P orders the pair the way D does. If P can't separate two codebooks whose
   measured errors differ by 5% or more, P has not ordered them. Counting that as agreement would
   reward a degenerate predictor such as a constant P. Exact float equality is not expected with real
   data; this is a guard.
3. **Assignment guard: a splat keeps its current centroid unless the new one is strictly closer by the
   direct formula.** What it does is in PREREG and in `assign_exact`'s docstring.
   - The lifted argmin is an fp32 matrix product. On near-ties it can pick a centroid that is
     marginally farther by the exact float64 direct distance.
   - Without the guard, an assignment step could raise the objective by rounding. That would mark the
     proximal variant invalid (Amendment 3; before it, the monotonicity assertion stopped the job) for
     a numerical reason rather than a real one.
   - With it, assignment never raises the objective. The number of splats it keeps is logged
     (`kept_current_by_guard`).
4. **Codebook-mean shift before the fp32 product.** What it does, and its precision reason, are in
   PREREG and `lifted_argmin`'s docstring.
   - `d = const + u . v` cancels a large per-splat constant. The fp32 error in `u . v` grows with the
     magnitudes of c and q, not with the distance itself.
   - Shifting both by the same vector leaves every distance unchanged but keeps c and q small, so the
     cancellation error stays small relative to the distances being compared.
   - I chose this over a float64 product because T4 float64 throughput is a small fraction of fp32.
     The 10k-real-splat check shows whether it is enough.
5. **Splats with `tr(M_i) = 0` take their L2-nearest centroid.** This is in PREREG and the code.
   - These splats are seen in no train view, so every centroid is at distance 0 and the exact argmin
     is undefined; an fp32 argmin over all-equal scores would return index 0 by accident.
   - L2-nearest is what plain k-means gives them, which keeps them reasonable in test views, where
     some of them may be visible. They add nothing to the GN objective either way.
   - The top-64 share is reported over all splats and over `tr(M) > 0`, so their effect on it is
     visible.
6. **Train-view metrics for every row, not only the refines.** PREREG Amendment 2 ("Also logged")
   states it.
   - The refines are fit on train-view `M`, so their train/test gap is the number of interest. That
     gap needs the same numbers for the G0 codebooks as a reference.
   - They are computed with the eval's render call and the runner's own PSNR / SSIM / LPIPS modules,
     averaged per image as `Runner.eval` does.
   - `metric_parity` in `gn_meta_<scene>.json` records that code on the test views against
     `Runner.eval`, once per scene. It is recorded, not gated, because a mismatch would affect only the
     new train columns, not G0.
   - It costs one extra pass over the train views per row, not timed yet.
7. **The random-data smoke check is informational.** `selftest.py`'s docstring says so; the reasons:
   - The lifted-vs-direct check on random data in the smoke cell catches a CUDA-specific break of the
     lifted assignment early.
   - It doesn't stop the run because only the exploratory refines use the lifted assignment. Stopping
     there would also lose G0, which doesn't depend on it.
   - The gating check is the one on 10,000 real splats inside each job, placed after the G0 rows, and
     it gates only the refines.

### Other decisions not written elsewhere

- **`plain_l2` is run 3's `lloyd_w1` (the library's Lloyd without weights), not run 3's `euclid`
  (TorchPQ euclidean).** It is the same algorithm and code as `lloyd_wopa_area` without the weights,
  so the `plain_l2` / `lloyd_wopa_area` pair isolates the weighting. PREREG has the mapping but not
  this reason.
- **Failed validity checks stop the run early instead of letting it finish as `invalid`.** The smoke
  cell raises if the SH, toy or end-to-end check fails, and each job raises on a render-parity failure
  before any GN work. G0 would be invalid anyway, and stopping saves the GPU session.
  - The reproduction check is the exception: it can only be judged from the rows, so the G0 cell
    evaluates it and it never stops anything.
  - **Superseded on 2026-09-19 (Amendment 3), for variant-local checks only.** A proximal-objective
    rise used to raise and stop the job (and with it the notebook, before G0). Now it is logged, that
    variant's row gets `valid` = False, and the job continues with the remaining rows and the notebook
    with G0 and the bundle. The 10k lifted check stops only the refines: the job used to raise there
    too, which also lost the `uncompressed` row and the in-session G0 cell; now it records the failure
    (`refines_skipped`) and continues. The pipeline-wide checks above (render parity, the SH, toy and
    end-to-end checks) still stop the run early.
- **Nothing later from `feat/png-weighted-kmeans` was merged into `bench/gn-vq`.** `bench/tilequant`
  already contains the weighted k-means backend (`9348e32`). The later commits add
  `kmeans_chunk_size`, which E0 doesn't need because it calls `weighted_kmeans` directly. They also
  flip `PngCompression`'s defaults, which would silently change any default-constructed
  `PngCompression` in the harness. E0 passes the backend explicitly, but some older harness code
  relies on the defaults.
- **The lifted check is not repeated on resume once it has passed under the current criterion
  version** (`lifted_check.pass` and `lifted_check.criterion_version` in `gn_meta_<scene>.json`;
  `diagnostics.lifted_check_needed`). It depends only on the GN cache and the warm-start codebook, and
  a resume reuses both. A failed record, or one without the current version (an Amendment-2 record has
  none), is re-run. The check only runs while a refine row is still missing.
- **The top-64 share at each assignment step uses the codebook of that assignment**, before that
  step's update. It asks whether an L2 shortlist of the current codebook would have contained the
  exact argmin.
- **An `uncompressed` reference row per scene** (test and train metrics of the checkpoint itself) gives
  the loss of each compressed codebook without depending on earlier bundles.
- **Degenerate cases in `g0.py`,** none expected with real data; re-derived under Amendment 3 (which
  now states them) and each tested in `test_g0_degenerate_cases` and
  `test_g0_inconclusive_invalid_incomplete_and_tie_boundary`:
  - an empty validity dict counts as `invalid`, because it means the selftest results were never
    recorded (`incomplete` still outranks it);
  - a pair with `min(D) = 0` is a tie only if both are 0, because the relative difference is
    undefined; a pair with one zero is non-tied and judged like any other. Zero measured errors
    everywhere therefore give 0 non-tied pairs and `inconclusive`, never `pass`;
  - `D_train = 0` gives a ratio of +inf (NaN when `P = 0` too), which is not calibrated. Under
    Amendment 2 that failed the range and made the verdict `fail`; now it does not affect the
    verdict. The cross/diagonal ratio is -1 when `D_unclamped = 0 < P`, +inf when `P = 0 < D`, and NaN
    when both are 0.

### Amendment 3 session (2026-09-19)

Choices made while implementing Amendment 3 whose reasons PREREG and the code don't give. As before,
no E0 result exists, so none was made after a result.

- **The lifted check samples 10,000 splats from the whole scene, then evaluates those with
  `tr(M_i) > 0`** (Amendment 2 drew the 10,000 from `tr(M_i) > 0` splats only). This is what makes the
  logged "count of `tr(M_i) = 0` splats in the sample" meaningful: with the old sampling it would
  always be 0. The cost is that fewer than 10,000 splats are evaluated, short by the number of unseen
  splats in the sample, which is logged.
- **The end-to-end check runs in the smoke-test cell**, the first cell that does E0 work. It can't run
  earlier because it needs the installed CUDA gsplat, and it runs before the data download and the
  scene jobs, as required. The cell's inline script moved into `bench/gn/selftest.py`, so the dry run
  and pytest execute the same code on the CPU stand-in; the notebook only calls it.
- **`e2e_exactness` is also in the G0 validity dict,** like the SH and toy checks: it gates the run the
  same way, and listing it makes `gn_g0.json` self-describing.
- **The e2e scene is drawn with a CPU generator and moved to the device.** The CPU test then checks
  the exact scene the CUDA check renders, preconditions included. 48 splats because gsplat renders an
  identity image in chunks of 32 channels, and the remainder (16) must be a compiled channel count.
- **An extra reported case, `overlapping_shared_delta`:** the overlapping scene with one perturbation
  for all splats. The requested overlapping case uses independent per-splat perturbations, whose cross
  terms average out; the shared one is the fully correlated case that Amendment 3's reason describes.
  Nothing asserts on either.
- **After a proximal rise the variant still runs its 3 iterations** and its row is written with the
  flag, so the output has the same shape either way and the rise is visible in context. Only the
  proximal variant is held to monotonicity; the ridge variant pulls toward 0 and may legitimately
  raise the GN objective.
- **`calibrated` flags only the train ratios** (clamped and unclamped). `P` is accumulated over the
  train views, so only there is it a prediction of the same pixels; the test ratios are reported
  without a flag.
- **`g0.judge_g0(..., configs=...)`** exists so that E1 can re-judge an inconclusive G0 over its
  non-GN rungs with the same code.
- **`selftest.py` never adds the repo to `sys.path`.** On Kaggle that would import the source tree
  instead of the installed wheel; locally the CPU stand-in is run with `PYTHONPATH`.
- **Commit split as for Amendment 2:** the builder with the code, the rebuilt notebook with the docs.

### Amendment 4 session (2026-09-20)

Dace decided the toy-scene RNG item: fix it, as a correction (Amendment 1 already says the simulated
scene is the scene the CUDA check uses). Re-deriving it showed that drawing on the CPU is not enough,
and Dace chose committed fixtures over a fresh draw on Kaggle (bitwise or with a tolerance). As
before, no E0 result exists.

- **Why fixtures:** torch's CPU `randn` (float32, 16 or more values) uses an AVX2 SIMD approximation
  of log/sin/cos under AVX2 dispatch and scalar libm calls under DEFAULT or AVX512 dispatch
  (`ATen/native/cpu/DistributionTemplates.h`). On this machine (torch 2.11.0+cpu, Windows, AVX2 by
  default), `ATEN_CPU_CAPABILITY=default` changes 5,037 of the toy scene's 15,104 values (max abs
  1.76e-6) and both scene hashes (toy `f01d6b50...`, e2e `68934fd2...`). Kaggle's CPU and torch build
  are not known in advance, so a bitwise hash of a draw made there would most likely have stopped the
  run.
- **What was verified:** `make_fixtures.py --verify-commit c69ba388` re-derives the toy scene with
  `c69ba388`'s own `gn_metric.py` in a separate process: same hash as the current code's draw
  (`1bb442ee...`). The scene-only fields of `toy_noise.json` (blending fraction 0.8680054926192928,
  256 visible splats) reproduce exactly, but also from the DEFAULT-dispatch draw, so they cannot pin
  the dispatch; the simulation ran with this machine's default (AVX2), and no override was recorded.
  The probe simulation was not re-run.
- **Format:** `.npz` of float32 little-endian arrays plus a `.json` (hash, hash definition, shapes,
  CPU capability, torch version, platform, provenance). `fixtures/.gitattributes` marks `*.npz`
  binary, so `autocrlf` never touches them; the committed blobs equal the files byte for byte.
- **Hash:** SHA-256 over the sorted keys, each as `"<key>:<shape>:float32-le;"` then its bytes, so
  the hash does not depend on the file format. `load_fixture` checks it (and the one in the `.json`)
  before the tensors are moved to the device.
- **The e2e fixture includes the perturbation** (`delta`). The perturbation comes from the CPU
  generator too: `torch.rand` is exact integer-to-float, but committing it removes the question. The
  overlapping variants are derived on the device from the fixture (scales x5), as before; they are
  report-only.
- **E2E colour precondition reads (0, 1), not only > 0.** Dace's list says `SH + 0.5 > 0`; Amendment 3
  already pre-registered (0, 1), and the stricter range keeps both true. It is read from gsplat's own
  render: in a pixel covered by one splat, SH render / identity render = that splat's
  `max(SH + 0.5, 0)`. On the CPU stand-in it matches the basis value to 1e-5.
- **"All rendered values in (0, 1)" is read as:** covered pixels in (0, 1), uncovered pixels exactly
  0. With a background of 0 an uncovered pixel can't be in (0, 1); it contributes nothing to either
  side, so clamping changes nothing. That is Amendment 3's wording, kept.
- **Report-only diagnostic:** `hutchinson_rel_std` and `false_fail_probability` in `gn_metric`,
  stored in `toy_exactness["noise_diagnostic"]` and logged before the check is judged. On the CPU
  stand-in (the same fixture scene) `sigma_rel` is 0.01481 and the false-fail probability 0.000733
  (the dry run's stage 0 prints them). The CUDA value is the one the run will log.
- **A pre-existing test was fixed:** `test_predicted_dmse_matches_loop` compared a float32 reference
  loop to 1e-9 absolute and failed under DEFAULT dispatch; the reference is now float64.
- **Risk:** if a future torch changes its CPU RNG algorithm, the provenance test (tolerance mode)
  would fail on that machine. The CUDA checks are unaffected, because they read the files.

### Batched-linalg session (2026-09-20, after E0's first run crashed)

The crash and the fix are in the open items below and in `bench/gn/batched.py`'s module docstring.
These are the choices around them that neither records.

- **The default batch is 32,768, not the 65,536 Dace asked for.** `eigen_stats` already looped in
  chunks of 65,536, so 65,536 *was* the batch cuSOLVER refused: a helper defaulting to it would have
  left the failing call unchanged and crashed again. 32,768 is half of it and below the 65,535 grid
  limit. E0's run then measured the rest (see `OP_MAX_BATCH` below).
- **The helper also halves on demand,** because the real limit could not be checked without a GPU. It
  retries only when the backend's message names a batch or memory problem (`_RETRY_MARKERS`); a
  matrix that fails to converge is raised unchanged, so a genuine numerical failure is never buried
  under a ladder of retries.
- **Every batched linalg call goes through it, including the small ones** (`sh_basis.cuda_check`'s
  qr / det / inv at batch 3, `gn_metric.viewmat_of`'s inv_ex at batch 1). Uniformity means no call
  site is forgotten later; a call below the batch limit is a pass-through that returns the op's own
  result object, so values are bitwise unchanged. That is why the GN cache stayed valid across the
  fix, and a test pins `viewmat_of` against the unrouted call.
- **`linalg_scale` is an engineering check, not a G0 validity entry.** It is not pre-registered, so it
  must not enter the validity dict that `gn_g0.json` records; but a failure means the job cannot run,
  so it still stops the notebook. `selftest.py` keeps it in `ENGINEERING`, separate from `VALIDITY`.
- **It runs the job's own functions at the job's sizes** (`eigen_stats` over 1,000,000 packed float64
  matrices, `update_centroids` over 65,536 systems, both refine variants) rather than synthetic
  `torch.linalg` calls, so it exercises the same call path, dtypes and allocation pattern that
  crashed. It reports only the reductions made during its own run, not the process's whole history.
- **A backend failure inside it is caught and recorded,** so `gn_selftest.json` is still written and
  the run stops with a readable message instead of a bare traceback.
- **The finite check runs right after `M` is loaded or computed,** before `trace_packed` and before
  any linalg, and the job writes the meta file (with the counts) before raising. cuSOLVER reports
  non-finite input as an opaque backend error, which would have looked like another batch problem.
- **The per-job log tails** are written in cell 6's `finally`, before the bundle, from exit codes that
  `run_on_gpus` records in `JOB_EXITS` as each job ends. 200 lines was enough to hold E0's whole
  refine phase; a job that never wrote a log gets `exit_code: null` and an empty tail rather than
  being skipped.

### E0 results and E1 build (2026-09-20)

E0 ran, G0 passed, and E1 was pre-registered and built in the same session. Amendment 5 carries the
rules; `gn_vq.py`, `g1.py` and `gn_e1_scene.py` carry the mechanics. These are the choices behind
them.

- **The bundle is committed exactly as downloaded** (`kaggle/gn_e0/gn/`), each file checked byte for
  byte against its zip entry before committing. The CSVs keep the writer's CRLF on disk and `autocrlf`
  stores them as LF, as for the run 2-5 bundles; the PNGs are stored binary. Nothing was regenerated.
- **FINDINGS section 8's numbers were checked mechanically:** a script regenerated every table row,
  range and timing from the bundle and asserted each string appears in the section (0 failures). That
  is how the "every number from result files" rule is enforced when a section has this many.
- **The quantizer hypothesis is labelled a hypothesis** because the bundle cannot test it: it holds no
  centroids, so the two supporting observations (the quantized objective worsening while the
  unquantized one improves, and `centroids.npy` shrinking 13-45%) are consistent with it but do not
  establish it. E1's clip is the test.
- **Amendment 5's one-sided size rule was Dace's call.** G1's parenthetical is two-sided and the rule
  Dace specified is not; the work stopped there and Dace chose the one-sided form, plus the dominance
  flag and the rate-distortion reporting. The reason is recorded in Amendment 5 b.
- **The 19 rows per scene** follow from Amendment 5 and nothing else: G1 needs the baseline and GN-VQ
  at K = 65,536 for seeds 0, 1, 2 (6 rows); the two secondary weightings are "same K, same seeds"
  (6); the rate-distortion grid is seed 0 at K = 4,096 and 16,384 for both the baseline and GN-VQ (4);
  the two ablations are seed 0 at K = 65,536 (2); plus an `uncompressed` reference (1). The grid and
  the ablations are seed 0 only because Amendment 5 says so, which also keeps the run affordable.
- **E1 reuses E0's GN cache.** `gm.CACHE_VERSION` is unchanged and nothing on the GN path changed, so
  the key matches and the GN pass is skipped; the restore cell warns if no `gn_cache/` was attached
  and each job recomputes it (about 12 s per scene). Attaching E0's output is the documented step.
- **Train-view SSIM and LPIPS are dropped, train PSNR is kept.** No rule uses SSIM or LPIPS on train
  views, and computing them meant LPIPS-VGG over every train view (161 on garden, 169 on bicycle) for
  every row, the most expensive part of E0's per-row cost. Train PSNR stays because the train/test gap is the number of interest for
  a codebook fitted on train-view `M`.
- **The top-64 shortlist diagnostic runs at iteration 1 only.** In E0 it cost 12.4-13.0 s per
  iteration against 9.4-9.5 s for the assignment it checks, and the question it answers - would a
  plain-L2 shortlist have contained the exact argmin - only matters at the warm start, where a
  shortlist implementation would begin. E0's answer was 0.43 (garden) and 0.51 (bicycle) at iteration
  1, falling after that.
- **`OP_MAX_BATCH["linalg_eigvalsh"] = 8192` and a working batch is remembered.** E0 measured it:
  32,768 refused, 16,384 wanted 9.49 GiB, 8,192 ran; and the helper rediscovered that ladder on every
  chunk, 15 times per job. `LINALG_MAX_BATCH` stays 32,768 for everything else, because the
  65,536-system centroid solve was never a problem and chunking it smaller would only cost time.
- **One `dryrun/fake_env.py` for both dry runs.** E1 needed the same toy checkpoint, sort cache,
  run-3 caches and fake runner; a second copy would have drifted from E0's. Extracting it changed the
  toy's random permutation (the order now comes from its own generator), which changes the numbers the
  E0 dry run prints but none of its assertions, since those are structural.
- **The writer round-trip test pins `gn_vq`'s quantizer against the real one.** GN-VQ has to quantize
  the codebook itself, to measure the objective after quantization and to run the final assignment
  against the dequantized codebook, so its arithmetic must be the codec's. The test writes a codebook
  through gsplat's own writer and asserts the stored codes equal `quantize_codebook`'s and the decoded
  values equal `dequantize_codebook`'s bit for bit. The job repeats the code comparison for every row
  (`writer_codes_equal`) and raises on a difference, which is Amendment 5's "assert that re-quantizing
  gives the same codes".
- **The quantizer mirrors the codec's dtypes, not just its formula.** A float64 version of
  `mins = min + 1e-6` differed from the codec's float32 sum by 4.6e-8, enough to move a code at a
  boundary, so `_codec_bounds` adds the epsilon in float32 and the decode uses the float32 span the
  metadata stores. The reported `quant_step` is therefore the codec's float32 arithmetic, which agrees
  with a float64 recomputation from the stored range only to float32 precision.
- **`g1.py`: the size rule lives in `compare_seed`,** as `size_ratio = bytes / baseline_bytes - 1`,
  `size_ok = size_ratio <= 0.005` and `negative = dPSNR < 0 or not size_ok`, so a seed that breaks the
  size rule is negative whatever its PSNR did. The per-scene mean is the mean of the **measured**
  PSNR differences even then: the verdict already fails through the negative seed, and a mean that
  silently rewrote one seed's number would be harder to read. `dominates` is `bytes <= baseline` and
  `PSNR >= baseline`, computed per seed, reported and never read by the verdict. `judge_pair` is
  shared by G1 and the two secondary comparisons, so they cannot drift apart; only the GN-VQ vs
  `lloyd_wopa_area` call is the verdict.
- **BD-rate returns NaN when the two curves do not overlap in PSNR,** rather than extrapolating. The
  E1 dry run asserts NaN exactly when there is no overlap, which is what the toy produces.
- **G1 has no validity dict.** G0's validity checks are pre-registered and G1's are not, so inventing
  an `invalid` verdict would be adding a rule after results. Instead the E1 job stops on a render-parity
  failure or a writer-code mismatch, and a failed lifted check skips the GN-VQ rows, which leaves G1
  `incomplete` rather than wrong.
- **E1 got its own builder and notebook, and imports E0's job module** for the writer, the renderers
  and the clustering cache. E0's notebook has to stay byte-identical to the version that ran, and
  sharing the writer keeps E1's rows comparable with E0's.

### Amendment 6 session (2026-09-21, before any E1 run)

Dace asked for two more exploratory GN-VQ rows and for a check that attaching E0's output cannot leak
E0 rows into E1. The amendment was committed first, docs only, before any code. E1 has not run, so
again nothing here was decided after a result.

- **Two rows, not a sweep.** Amendment 6 fixes `eps` = 1e-3 and 1e-2 at seed 0 and K = 65,536 on both
  scenes, one and two orders of magnitude above the pre-registered 1e-4. Dace named the values and the
  scope; the reason recorded in the amendment is that the ridge is the knob for two risks at once
  (overfitting to train-view directions, and centroid extrapolation widening the quantizer's global
  range), with E0's train/test gap and E0's reading of the codec's quantizer as the evidence for each.
  Both numbers in that rationale come from `kaggle/gn_e0/gn/gn_results_bicycle.csv`, recomputed from
  the file: 34.51% on train views, 23.16% on test.
- **The ridge lives in `VQ_CONFIGS`, not in a new flag.** `gn_vq()` already took `eps`; the job passed
  `--eps` to every row. Now a config may name its own `eps`, the loop pops it, and `--eps` is the
  default for the rows that do not. So the pre-registered row keeps `vq.RIDGE_EPS` and the two new
  rows differ from it in one dict entry, which is what "identical otherwise" has to mean in code. A
  test asserts each new config equals `gn_vq`'s once `eps` is removed.
- **`wanted()` was not touched.** It already gave every GN-VQ variant except `gn_vq` seed 0 at G1's K,
  which is exactly Amendment 6's scope, so the two rows needed no scheduling code. That is why E1 goes
  from 19 to 21 rows and no other row moved.
- **Exploratory means picked by nothing, and that is now pinned by a test.** `g1.py` selects rows by
  config name, so the four exploratory rows were already invisible to G1, to the secondaries and to
  the rate-distortion curves. The test adds all four on both scenes at every K with PSNR 99 and 1 byte
  and asserts the entire verdict object is unchanged - a stronger statement than checking the verdict
  string, and it would catch a future comparison that globbed configs instead of naming them.
- **Both quantizer ranges were already computed; only the reporting was missing.** `report["quantizer"]`
  is the final codebook's own range and `report["warm_start"]["quantizer"]` the warm start's, but the
  CSV carried only the first. Amendment 6's logging item is therefore four new columns
  (`warm_quant_mins` / `_maxs` / `_step`, `ridge_eps`), not new arithmetic, and the dry run asserts the
  CSV's warm columns equal the report's dict.
- **The isolation was already true, and is now checked.** E0 writes `gn/` and `gn_work/`; E1 writes
  `gn1/` and `gn1_work/`; `discover` matches exact directory names, so no E0 result was ever going to
  be restored. Nothing *verified* that, so a rename or a hand-copied file would have broken it
  silently. The five layers listed under "E1 notebook" make it a checked property at every stage the
  rows pass through - restore, resume, CSV, verdict, bundle - and stage (4) of the E1 dry run exercises
  each on a fake `/kaggle/input` holding both outputs.
  - **`write_bundle` warns instead of raising** because it runs in the jobs cell's `finally`; raising
    there would replace a real job failure with a packaging error. Every other layer raises.
  - **`assert_e1_csv` compares the whole header** rather than looking for a marker column: E0's header
    differs by several columns in both directions, and an exact comparison also catches a CSV from a
    future E1 whose columns changed, which is the case that would silently misalign `DictWriter`.
  - **Nothing deletes anything,** here or in the restore cell. A refused file is reported and left
    where it is.
- **The stray `gn_bundle (1).zip` is ignored, not deleted,** by an anchored pattern in the root
  `.gitignore` matching that one name. Its contents are committed unpacked in `kaggle/gn_e0/gn/`, and
  no bundle zip is ever committed.

### E1 results and E2 build (2026-09-21)

E1's bundle was committed, FINDINGS section 9 written, and E2 pre-registered (Amendment 7) and built
in one session. No E2 result exists, so every E2 choice below was made before one.

- **The bundle is committed exactly as downloaded,** 28 files, each checked byte for byte against the
  zip on disk and again as a staged blob (the PNG exactly, the text files CR-insensitively).
- **FINDINGS section 9 was checked mechanically,** as section 8 was: a script recomputed every number
  from the bundle, and every numeric token in the section was matched against its output (the only
  unmatched tokens were range dashes and commit hashes). That check caught one wrong sentence before
  commit: the secondary clusterings were "most of each job's time" on garden (60.9%) but not on bicycle
  (44.9%).
- **Post-hoc material in section 9 is labelled as such:** the scalar weightings against
  `lloyd_wopa_area` (computed with the same `judge_pair`, not pre-registered) and the cross-K
  comparisons. Nothing in section 9 re-judges G1.
- **A logging quirk worth knowing:** `quant_step` (the written codebook, computed on the CPU) and
  `warm_quant_step` (the warm start, on the GPU) can differ by a float32 ulp (up to 3.73e-09) at
  identical min and max. Compare the min and max, or `quant_step` against the `lloyd_wopa_area` row's.
- **Do the 11 checkpoints exist?** Dace asked for this before any E2 code, and to stop if one is
  missing. There are no Kaggle credentials here, so the run-5 output cannot be listed directly. What
  the committed bundles show, per scene:

  | Scenes | Trained | Sort cache built | Evidence it is in the run-5 output |
  |---|---|---|---|
  | garden, bicycle | training #2 (runs 1-3) | runs 1-2 | E0 and E1 restored both checkpoints and sort caches from the run-5 output; E1's meta records the same sha1s |
  | stump, bonsai, counter, kitchen, room, treehill, flowers | run 4 (`run4_train_<scene>_s`) | run 4 (`run4_sort_<scene>_s`) | run 5's discovery cell raises unless all 9 MipNeRF360 checkpoints are restored into `/kaggle/working/results/`; run 5 evaluated each (`run5_results.csv`, one sha1 per scene) and did not re-sort them (no `run5_sort_` timing), so their caches were restored too |
  | train, truck | run 5 (`run5_train_<scene>_s`), into `results/benchmark_tt_mcmc_1M_png_compression/` | run 5 (`run5_sort_<scene>_s`) | written into `/kaggle/working` by run 5 itself |

  Nothing in the tilequant notebook deletes a final checkpoint or a sort cache (its cleanups remove
  `/tmp` data, run directories and `renders/`). So no checkpoint is known to be missing, and none was
  designed around; but for 9 of the 11 the only direct confirmation will be E2's restore cell, which
  lists every missing checkpoint or sort cache and checks every sha1 before any install.
- **Checkpoints are pinned by sha1** (Amendment 7 d), in both the notebook and each job, because E2's
  scenes are only comparable with runs 4-5 and with each other if they are the same checkpoints.
- **Amendment 7's reasons were recorded from the files, not restated.** "eps = 1e-2 had the best dev
  RD" rests on single points at K = 65,536 (the ridge rows have no curve), so the amendment says that
  and gives the numbers; "seed spread <= 0.006 dB" is true of G1's paired difference (0.0058 / 0.0040
  dB) but not of every config's PSNR (up to 0.0087 dB for `lloyd_trace` on garden), so the amendment
  gives both. Also recorded as not measured: eps = 1e-2 below K = 65,536.
- **Choices Amendment 7 makes that Dace's outline left open:**
  - **degree 3 for both BD measures** (the classic Bjontegaard cubic, exact on four points; E1's
    reported BD-rate was degree 2 on three points, also exact). `g2.bd_rate` is `g1.bd_rate` at degree
    3, so E1's function is reused, not rewritten;
  - **BD-PSNR's definition** (PSNR as a cubic in log10 bytes, averaged over the common byte range);
  - **"mean BD-rate over the scenes where it is defined" with no scene defined is "not met"**, so G2a
    fails. This is the conservative reading of an unstated case. It matters: garden in E1 was exactly
    this case (GN-VQ entirely above), so if every held-out scene looked like garden, G2a would fail on
    magnitude with 9 wins. **Superseded by Amendment 8** (below), before any E2 data;
  - a non-finite BD value counts as undefined; a BD-rate of exactly 0 is not a win; a missing row
    makes the scene `incomplete`, and any incomplete held-out scene makes the verdict `incomplete`.
- **E2 imports E0's and E1's job modules and changes neither.** The per-row measurement in E1 is a
  closure inside `gn_e1_scene.main`, so E2 carries its own copy (`evaluate_row` in `gn_e2_scene.main`)
  rather than refactoring code that produced E1's results; the clustering caches, the writer, the
  renderers and `train_psnr` are called from E0 and E1 directly.
- **Row order is the G2a pair first at each K** (`lloyd_wopa_area`, then `gn_vq` warm-started from
  it), so a scene cut short still has its gate rows; the lifted check needs the K = 65,536 warm start,
  which comes from a cache on 9 scenes.
- **The queue is first-free-GPU, not E1's paired batches,** because 11 jobs of different lengths would
  leave a GPU idle behind every long one; the Tanks & Temples scenes go first because they are the
  longest (larger downloads, data factor 1). **A failed scene does not stop the queue** (E1 raised
  after the batch): scenes are independent and a missing one only makes the verdicts incomplete, so the
  G2 cell still runs and the bundle cell raises at the end instead. **The 9.5 h start cutoff** exists
  because a Kaggle run killed at 12 h may not keep its output.
- **Each job downloads and deletes its own scene,** as run 4 and run 5 did (with their downloaders and
  their lock), instead of E1's notebook-level download: 11 scenes of data would not fit `/tmp` at once.
- **Only the two usable cache files are copied** from the run-3 / run-4 clustering directories, not
  the whole directories, to keep `/kaggle/working` small next to 11 checkpoints and 11 GN caches.
- **`gn1_bundle.zip` is ignored, not deleted,** by an anchored line in the root `.gitignore` next to
  E0's, following the procedure the previous session recorded for E1's bundle.

### Amendment 8 session (2026-09-21, before any E2 data)

Dace fixed G2a's mean so that it always exists, and asked for exploratory eps = 1e-4 rows. No E2 row,
bundle or log existed; the amendment says so and was committed before the code.

- **The exploratory rows went into Amendment 8 too** (part b), not only into code, because the rule
  is to pre-register before results; E1's ridge rows were handled the same way (Amendment 6).
- **Formulas as given, with three details fixed in writing:** a curve's best point is its highest PSNR
  with a tie going to fewer bytes (not expected with measured PSNRs); "fewer bytes" is strict and
  "PSNR >=" inclusive; and a non-finite BD-rate takes a substitute like an undefined one. With no PSNR
  overlap only one of a and b can apply, so their order matters only in those degenerate cases.
- **The worked example was recomputed from the bundle,** not taken from the request: -9.7654% for
  garden (`gn_vq` K = 4,096, 14,803,113 B, against `lloyd_wopa_area` K = 65,536, 16,405,132 B); bicycle
  has a defined BD-rate and would enter with it.
- **"Same construction elsewhere":** H2b's output already carried a (reported) mean, so it now uses
  the substitutes; its verdict is still the win count. The `upstream_l1` comparison never had a mean,
  so none was added; its per-scene substitute is reported.
- **"Queued after everything else" is a second queue,** started only when the scene queue has
  returned, rather than extra rows at the end of garden's and bicycle's jobs. Inside the dev jobs they
  could have run while other scenes' pre-registered rows were still running, could not be stopped by
  the start cutoff, and a separate job for the same scene running concurrently would share its CSV and
  meta. The main dev jobs keep their data (`--keep_data`) so the phase does not download again; the
  exploratory jobs delete it.
- **An exploratory-only invocation cannot mark a scene done:** it skips the `uncompressed` row, and
  the meta's `done` / `missing_rows` are now counted over the full pre-registered set whatever
  `--configs` asked for. Before this, `missing_rows` covered only the requested configs.
- **`g2.check_rows` refuses an exploratory row on a held-out scene,** and the job refuses to run one
  there, before any work.
- **Two tests encoded Amendment 7's mean rule** and were replaced, not loosened; the all-undefined case
  is now tested both ways (it failed with 9 of 9 wins under Amendment 7; it passes under Amendment 8,
  and its mirror image fails).

### E2 build and Amendment 8: decision index (2026-09-22)

Every decision from the E2 build and the Amendment 8 session, each with its reason and where it is
recorded. Where the two subsections above already give the reason, the entry says so and adds only
what they leave out. All of these were made before any E2 data existed.

**Scheduling**

- **The exploratory rows run in a second queue** (`run_gpu_queue(explore_jobs, ...)`, called only
  after `run_gpu_queue(jobs, ...)` has returned). Recorded: PREREG Amendment 8 b ("queued after
  everything else ... they never delay a pre-registered row"), the builder's jobs-cell comment, and
  "Amendment 8 session" above (why not rows inside the dev jobs, why not a concurrent job).
- **Why exploratory work cannot delay a gate row:** the 9 held-out jobs are the first 9 entries of the
  first queue, which starts jobs strictly in list order on the first free GPU; the exploratory jobs are
  not in that queue at all; and the second queue is only called once the first has returned, which
  `run_gpu_queue` does only when every one of its jobs has exited or been skipped by the cutoff. So an
  exploratory job never holds a GPU while a pre-registered row of this session is still pending.
  Inside one invocation the job also writes exploratory rows after every pre-registered row
  (`todo_x` after `todo` and `uncompressed` in `gn_e2_scene.main`). What they can still do is extend
  the session's wall time after the gate work; the start cutoff bounds that, next item.
- **The 9.5 h start cutoff** (`START_CUTOFF_S`, builder config cell, with its comment; the reason, that
  a Kaggle run killed at 12 h may not keep its output, is in "E1 results and E2 build"). Why 9.5 h: it
  leaves 2.5 h (9,000 s) for a job that starts just before it, against E1's longest measured job,
  garden at 6,450.4 s (21 rows including six ~650 s clusterings, FINDINGS section 9). E2's Tanks &
  Temples jobs at data factor 1 are not measured, which is the residual risk; the cutoff applies to
  both queues, so the exploratory jobs (4 GN-VQ runs and 4 evaluations per scene; E1 measured single
  GN-VQ runs at 61.8-156.7 s) cannot start late either.
- **Garden and bicycle keep their data until the exploratory jobs finish** (`--keep_data` on their
  main jobs; the exploratory jobs run without it and delete it). Recorded: the builder's jobs-cell
  comment, "Amendment 8 session" above. Reasons it is right and safe: it avoids a second download of
  each (run 5 measured 141.1 s for garden and 69.0 s for bicycle); nothing else touches those
  directories, because the exploratory jobs start only after the main queue has returned; the extra
  `/tmp` use is at most the two dev scenes plus the one scene still running on the other GPU, and
  run 4's downloader checks for 1.5x the download's size in free space before every download
  (`r4.MIN_FREE_FACTOR`), so a shortage fails loudly rather than filling `/tmp`; and if the cutoff skips
  the exploratory phase, the kept data simply dies with the session.
- **A cutoff skip is not a failure; a crash is.** `JOB_SKIPPED` is printed with a resume hint and the
  notebook ends normally, because a skip is the planned way to split E2 across sessions; `JOB_FAILED`
  makes the bundle cell raise, last, after the bundle is written, so the failure is visible and nothing
  is lost. **This includes an exploratory job:** its failure also ends the notebook in an error, on
  purpose (a silent exploratory failure would hide a bug), and it cannot affect a gate row, which ran
  first. Recorded: the builder's bundle cell; not written elsewhere until now.
- **Each log tail records `skipped_by_cutoff`** (`write_log_tails`). Both a job the cutoff never
  started and a job still running when the notebook itself stopped have `exit_code: null`; the flag
  tells them apart. A job that crashed has its exit code.
- **A job whose rows all exist returns before downloading anything** (`gn_e2_scene.main`), so a
  resumed session does not re-download finished scenes (run 5 measured 508.4 s for train's download).

**Guards and completeness**

- **The job refuses exploratory configs on a held-out scene** (`ValueError`, before the checkpoint is
  hashed or anything is downloaded) and **`g2.check_rows` refuses an exploratory row on a held-out
  scene.** Recorded: the job's module docstring and `EXPLORATORY` comment, `g2.py`'s docstring,
  PREREG Amendment 8 b ("on garden and bicycle only"). Reasons: Amendment 8 b restricts them to the
  development scenes, and a row of a dev-tuned variant sitting next to a gate result invites exactly
  the post-hoc comparison the held-out design exists to prevent; refusing in the job means a wrong
  `--configs` costs no GPU time; refusing in `g2` means the verdict's input is checked however the rows
  got there (a hand-edited CSV, another notebook version), as `g1.check_rows` does for E1.
- **Completeness is counted over the pre-registered rows only, whatever `--configs` asked for**
  (`done`, `missing_rows` in `gn2_meta_<scene>.json`; `missing_exploratory` separately on garden and
  bicycle). Recorded: the code comment above that block, "Amendment 8 session" above. Reason: `g2`
  derives completeness from the rows, not from the meta, so this is about the reader. "After the run"
  tells the next session to check `missing_rows` before quoting a row, and an exploratory-only run that
  judged completeness by its own configs would have written `done: true` on a scene with gate rows
  missing.

**Comparison rules**

- **Degree 3 for BD-rate and BD-PSNR.** Recorded: PREREG Amendment 7 f, `g2.py`'s module docstring,
  and the reason in "E1 results and E2 build" (the classic Bjontegaard cubic, exact on four points;
  E1's degree 2 on three points was the same exact construction; `g2.bd_rate` is `g1.bd_rate` at
  degree 3, so E1's function is reused).
- **BD-PSNR's definition** (PSNR as a cubic in `log10(bytes)`, averaged over the common byte range).
  Recorded: PREREG Amendment 7 f, `g2.bd_psnr`'s docstring. Reason, not written before: it is BD-rate's
  Bjontegaard dual, the same construction with the axes swapped, so the fallback measures the same gap
  in the other direction. It suits the fallback because curves that share no PSNR range, one lying
  entirely above the other, usually still share a byte range when both come from the same K grid:
  garden's did in E1 (14,778,950-16,405,132 B against 14,803,113-16,793,118 B). Where they do not,
  the scene is a loss (Amendment 7 f). Degree 3 for symmetry with BD-rate.
- **The tie rule** (a curve's best point is the highest PSNR, a tie going to fewer bytes). Recorded:
  PREREG Amendment 8 a ("Definitions"), `g2._best`'s docstring. Reason: the substitute needs exactly one
  best point, and a deterministic one; ties are not expected with measured float PSNRs. It is **not**
  uniformly conservative, and should not be read as a conservatism argument: for substitute a it picks
  the cheaper baseline point (a smaller claimed saving); for b it picks the cheaper `gn_vq` point (a
  smaller penalty). One simple rule was preferred over two because the case should not occur.
- **"PSNR >=" inclusive, "fewer bytes" strict.** Recorded: PREREG Amendment 8 a (Dace's wording, made
  explicit), `g2.mean_substitute`. Reasons: the substitute's claim is "reaches at least the other
  curve's best quality", which equality satisfies; strictness on bytes never changes a substitute's
  value when the curves share no PSNR range, the case the substitute is for (an equal-bytes point would
  give 0%, as c does); it only makes a and b mean an actual byte difference and labels that case c.
- **A non-finite BD-rate takes a substitute, like an undefined one.** Recorded: PREREG Amendment 8 a.
  Reason: the mean has to exist for every complete scene, and a non-finite value cannot be averaged.
- **`g1.bd_rate`'s numerical noise is left alone.** It fits on raw PSNR (about 25 dB) without
  centring, which leaves about 1e-7 percentage points of rounding in a cubic fit (the G2 tests allow
  1e-6 for that, and say so). That is far below both thresholds (0 and -5%), and the function produced
  E1's reported BD-rate, so it is not changed; `g2` wraps it instead.
  **Correction (2026-09-22), measured on E2's curves:** "about 1e-7 percentage points" held for the
  tests' synthetic curves, not for real ones. On E2's 39 comparisons, against the exact interpolating
  cubic in 50-digit arithmetic, the bundle's BD-rates (computed on Kaggle) are off by up to 6.09e-4 pp
  and this machine's recomputation by up to 1.16e-3 pp, both at H2b treehill, whose two curves lie
  within a few hundredths of a dB of each other; BD-PSNR is off by up to 1.46e-7 dB (bundle) and
  1.13e-7 dB (here). Recomputing on another machine therefore differs from the bundle by up to
  1.77e-3 pp and 1.60e-7 dB: E2's values reproduce within a tolerance, not bit for bit
  (`bench/gn/bd_sensitivity.py`, `kaggle/gn_e2/bd_sensitivity.json`). No sign, win or verdict changes,
  and the bundle's values stand as the verdict of record. **From E2b on** (Amendment 9 a), BD measures
  use `g2.bd_rate_scaled` / `g2.bd_psnr_scaled` (`numpy.polynomial.Polynomial.fit`): the same
  degree-3 quantity, better conditioned. On all 148 ordered pairs of E2's curves they are within
  5.6e-9 pp and 8.6e-13 dB of the exact cubic (the test allows 1e-8).

**Inputs**

- **The checkpoint sha1 check runs before any install, and again in each job.** Recorded: PREREG
  Amendment 7 d (the pins, and the job's refusal), the builder's restore-cell comment, the job's
  docstring, and why checkpoints are pinned at all in "E1 results and E2 build". Why before install:
  the install step can include a wheel build (4,404 s in run 5) and precedes the smoke tests, so a
  wrong or missing checkpoint found afterwards wastes the session, while found before it costs only the
  hashing (recorded as `checkpoint_sha1_s` in `timings.json`). Why again in the job: a resumed session
  or a hand-launched job need not go through the notebook's restore cell. Both raise with the found and
  the pinned sha1; the job writes both into its meta first, so a mismatch is readable in the bundle.
- **Checkpoints, sort caches and the wheel are copied into `/kaggle/working`,** as in E1, rather than
  read in place from `/kaggle/input`, so that E2's own output carries them into a resumed session. The
  run-3 / run-4 cluster files are copied to `tilequant/e2_kmeans/<scene>/`, a path the restore cell does
  not search, so a resume should still attach the run-5 output (the inputs table says so); without it,
  anything that still needs a K = 65,536 cache would be reclustered, with its source recorded.

**Measured E2 runtime per scene** (`kaggle/gn_e2/gn2/timings.json`, `gn2_meta_<scene>.json`; the
same numbers are tabulated in FINDINGS section 10):

| Scene | Data factor | Queue wall time `gn_e2_<scene>_s` | `timings_s.job` (meta) | Download | GN pass |
|---|---|---|---|---|---|
| train | 1 | 2,985.3 | 2,975.0 | 500.0 | 16.2 |
| truck | 1 | 2,940.3 | 2,923.0 | 233.2 | 15.8 |
| stump | 4 | 2,475.3 | 2,458.4 | 38.4 | 8.4 |
| bonsai | 2 | 3,465.4 | 3,456.8 | 67.6 | 30.5 |
| counter | 2 | 3,525.3 | 3,506.7 | 53.5 | 31.6 |
| kitchen | 2 | 3,600.3 | 3,586.9 | 78.1 | 32.8 |
| room | 2 | 3,780.3 | 3,766.3 | 89.3 | 29.7 |
| treehill | 4 | 2,325.2 | 2,318.4 | 62.1 | 9.5 |
| flowers | 4 | 2,580.3 | 2,573.1 | 72.7 | 12.8 |
| garden | 4 | 2,640.3 (+ 690.1 exploratory) | 3,315.9 (both jobs) | 73.5 | reused cache |
| bicycle | 4 | 2,190.1 (+ 720.1 exploratory) | 2,877.8 (both jobs) | 63.0 | reused cache |

Seconds. The queue time is measured at the queue's 15 s poll, so up to 15 s late; the meta's job time
adds up over invocations, so for garden and bicycle it covers the main and the exploratory job. The
longest job was room; the Tanks & Temples jobs took 2,940.3 s (truck) and 2,985.3 s (train), below the
MipNeRF360 indoor scenes (data factor 2), although train's download alone took 500.0 s. Per session:
`checkpoint_sha1_s` 21.4, `restore_s` 24.5, `install_s` 169.3 (the restored run-5 wheel; no
`gsplat_wheel_build_s`), `selftest_s` 15.7. No job was skipped by the start cutoff, and all 13 exited
with code 0.

### E2 results and E2b build (2026-09-22)

E2's bundle was committed, its BD measures checked, FINDINGS section 10 written, and E2b pre-registered
(Amendment 9) and built in one session. No E2b result exists, so every E2b choice below was made before
one.

- **The bundle is committed exactly as downloaded** (91 files), each checked byte for byte against the zip
  on disk and again as a staged blob (the PNG exactly, the text files CR-insensitively; the 11 CSVs carry
  the writer's CRLF, the JSON files are LF). It was unpacked straight from `~/Downloads`, so nothing
  needed ignoring.
- **E2's BD values reproduce within a tolerance, not exactly.** Dace asked for exact reproduction; on
  this machine only 4 of `gn2_g2.json`'s 120 BD fields came out bit for bit, because `np.polyfit` on
  uncentred PSNR is badly conditioned and its last digits depend on LAPACK. The work stopped there and
  Dace chose the rule `bd_sensitivity.py` now enforces: every sign, win, deciding measure, mean-term
  source, count and verdict identical, values within 2e-3 pp and 1e-6 dB, and the 50-digit exact cubic
  reported beside both. The bundle's values are the verdict of record.
- **The exact cubic** is the Lagrange form in Python's `decimal` at 50 digits on the floats' exact binary
  values (`Decimal(float)`), with `Decimal.log10` for the bytes: the same pre-registered quantity, with
  no fitting at all. It is a reference, not a replacement.
- **"Disagree in sign"** means BD-rate and BD-PSNR name different curves as better, which is the raw
  signs being equal (BD-rate < 0 favours the new curve, BD-PSNR > 0 does). Only H2b treehill is flagged
  under the cubic, and only G2a treehill under PCHIP.
- **PCHIP** is `scipy`'s `PchipInterpolator` on the same axes as the cubic, integrated exactly, with the
  same per-scene rule and Amendment 8's substitute; the shN-stream BD-rate is the same computation with
  the `shN_bytes` column as the rate. Both are post hoc and labelled so in FINDINGS.
- **Dace's corrections to the first reading were adopted in FINDINGS section 10:** treehill's
  `lloyd_trace` is higher in PSNR at all four K but cheaper at only three; the shN-stream BD-rate is
  quoted by both methods (the "about 0 on treehill" holds only for PCHIP); the fewest-train-views pattern
  was dropped (stump's ratio is above train's), replaced by the three lowest ratios.
- **FINDINGS section 10 was checked mechanically,** as sections 8 and 9 were. The check caught one wrong
  figure before commit: `meta.json` differs by up to 2 bytes between a GN-VQ row and `lloyd_wopa_area`,
  not 1.
- **E2b's scenes (superseded by Amendment 10, below), and the four readings of Amendment 9, are Dace's** (treehill, flowers and train with
  garden as the control; `rho_cv`'s codebook is the full-`M` codebook; the Spearman pairs the CV
  codebooks' odd-view dMSE with the full-`M` codebooks' test dMSE; warm starts from E2's notebook output;
  the full `M` from E2's `gn_cache`). The caveat in Amendment 9 b.e (dMSE and PSNR can disagree; E2's
  treehill at K = 4,096 is the example) was found in E2's rows while writing it, and recorded before any
  E2b code.
- **The CV codebooks are also measured on the test views,** reported only (the second Spearman). It costs
  one render pass per row and shows whether the selection score tracks the test error for the same
  codebook, separately from whether it tracks the full-`M` codebooks'.
- **One lifted check per floored metric, 7 per scene.** The floor changes the metric the lifted fp32
  assignment works with, so E2's single check on the unfloored `M` does not cover it; each check costs
  about 27 s at K = 65,536. **(Superseded by Amendment 10 c: 8 per scene, the unfloored full `M`
  included.)**
- **`gn_vq` gained an optional `report_metrics` argument** (reporting only) rather than E2b recomputing
  the unfloored objective afterwards: the objective before quantization needs the labels from before the
  final quantized assignment, which `gn_vq` does not return. The default path is unchanged; a test and
  the dry run's stage 5 pin that (rho = 0 reproduces E2's toy report exactly, and `report_metrics`
  changes neither the codebook nor the labels).
- **The rho grid is fixed in the job** (`e2b.RHOS`), with no command-line override, because Amendment 9
  fixes it; the K grid stays an argument so the dry run can shrink it.
- **E2b has its own configs, CSV and `rho` column** (`gn_vq_floor_cv`, `gn_vq_floor`), so `g2`'s
  functions and E2's rows can never pick an E2b row up, and `e2b.check_rows` refuses a full-`M` row at
  rho = 0 (that codebook is E2's row). **(The rho = 0 refusal was removed with Amendment 10 c, which makes
  E2b run that row; the rest stands.)**
- **Both inputs are required, each behind a flag rather than silently optional:** without E2's output the
  rho > 0 rows would use a different realization of `M` than E2's rho = 0 row, which the comparison
  should not do by accident. Without the run-5 output nothing breaks if E2's output is complete, but it
  is the documented source of the fallback caches.
- **E2's comparator rows come from the cloned repo** (`kaggle/gn_e2/gn2/`), the committed verdict of
  record, not from the attached E2 output, whose `gn2/` the restore cell never reads.
- **Queue order train, treehill, garden, flowers:** train is the longest job (data factor 1, a 500 s
  download in E2), and the two criterion scenes come next so that a short session still has them.
  **(Superseded by Amendment 10: train left E2b; see "Amendment 10 session".)**
- **Commit split as for E2:** the builder with the code, the rebuilt notebook with the docs.

### Amendment 10 session (2026-09-25, before any E2b data)

Dace re-derived E2b's scene choice from fidelity (dMSE) instead of PSNR and added a fidelity criterion and
a reproduction check. No E2b row, bundle or log existed; the amendment was committed before the code.

- **Dace's numbers were checked against E2's rows before writing the amendment,** and all held. Two
  things came out that the amendment records rather than hides: the selection measure is the difference
  (test ratio minus train ratio), because with the quotient room (1.624) ranks above flowers (1.596) at
  K = 65,536; and "outdoor 360-degree scenes" is not a clean separation (room, indoor, grows 0.3150 ->
  0.5115 at K = 65,536, and garden, outdoor, barely moves), so the amendment names the scenes by the
  measure only.
- **Train stays a development scene** although E2b no longer uses it: Amendment 9 declared it one after
  E2's results were seen, and dropping it from E2b does not make it unseen. This is the conservative
  reading of a case the request left open.
- **E2b now runs its own rho = 0 full-`M` rows,** which Amendment 9 b.c had excluded ("not recomputed").
  Both the reproduction check and "E2b's own rho = 0 value" need them. Amendment 9's items keep E2's
  `gn_vq` row as their rho = 0 codebook (the PSNR criteria and the Spearman as written); Amendment 10's
  items use E2b's own row, which shares the run and the realization of `M` with the other E2b rows. The
  Spearman is reported both ways.
- **The reproduction tolerances (1e-3 dB, 1e-3 relative test dMSE) are this session's choice**, stated
  in Amendment 10 c before any data: GN-VQ's update uses float64 `index_add_` on the GPU, whose atomic
  order is not fixed, so a bit-for-bit match is not guaranteed; 1e-3 dB is well under every gain E2
  measured at these K and half of TorchPQ's cross-session spread. `identical` is reported separately, and
  `inputs_differ` keeps a comparison with a recomputed `M` or warm start from being read as a failure.
- **The garden control is reported with the fidelity verdict, not part of it** (Amendment 10 d's
  wording), so a missing garden row leaves the fidelity verdict alone; a test pins that.
- **"At rho_cv = 0 a cell is not below its own rho = 0 value"** follows from R being the same number; it
  is written into the amendment so the case is not argued later.
- **Queue order treehill, garden, flowers, stump:** all four are MipNeRF360 at data factor 4 with similar
  E2 job times, so no longest-first reason remains; treehill and garden come first because both criteria
  need them.
- **One more lifted check per scene** (8): the rho = 0 full-`M` rows use the unfloored full `M`, which
  E2 checked, but E2b checks every metric it uses in its own session rather than rely on E2's record,
  which would not cover a recomputed `M`.

### Amendments 9-10 and the E2b build: decision index (2026-09-26)

Every decision from the Amendment 9 session, the E2b build and the Amendment 10 session, each with its
reason and where it is recorded. Where "E2 results and E2b build" or "Amendment 10 session" above
already gives the reason, the entry says so and adds only what they leave out. All were made before any
E2b data existed.

**E2's numbers of record and the BD computation**

- **E2's BD values reproduce within a tolerance, not bit for bit** (every sign, win, deciding measure,
  mean-term source, count and verdict identical; values within 2e-3 pp and 1e-6 dB). Dace's rule.
  Recorded: "E2 results and E2b build", `bd_sensitivity.py`'s docstring, its `reproduction` block.
  Measured here: at most 1.77e-3 pp (H2b treehill) and 1.60e-7 dB.
- **The old cubic's rounding, measured:** against the 50-digit exact cubic, E2's bundle (Kaggle) is off by
  up to 6.09e-4 pp in BD-rate and 1.46e-7 dB in BD-PSNR, a recomputation on this machine by up to
  1.16e-3 pp and 1.13e-7 dB, the worst BD-rate at H2b treehill in both; only 4 of `gn2_g2.json`'s 120 BD
  fields came out bit for bit here. Cause: `np.polyfit` on uncentred PSNR (21.59-32.31 dB) and log10
  bytes (7.13-7.23). Recorded: `kaggle/gn_e2/bd_sensitivity.json` (`exact_cubic`), PREREG Amendment 9 a,
  and the correction under "Comparison rules" in the E2 decision index (which had said "about 1e-7 pp").
- **From E2b on, BD-rate and BD-PSNR use the domain-scaled fit** (`numpy.polynomial.Polynomial.fit`,
  which maps the abscissa onto [-1, 1]); the pre-registered quantity, the degree-3 polynomial through
  the four points, is unchanged, and E2's recorded values stand. Recorded: Amendment 9 a;
  `g2.bd_rate_scaled` / `g2.bd_psnr_scaled` docstrings; `test_bd_scaled_matches_the_exact_cubic_on_all_of_e2s_curves`
  (all 148 ordered pairs of E2's curves, measured within 5.6e-9 pp and 8.6e-13 dB, allowed 1e-8). Not
  recorded before: **they are new functions beside the old ones, not replacements,** so neither E2's code
  path nor any value E2 recorded can change, and the same degree rule (`min(3, n - 1)`) and NaN cases
  apply, so a later caller swaps one name for the other. E2b itself computes no BD measure (two K per
  curve).
- **The exact cubic is a reference, not a replacement** (Lagrange form in `decimal` at 50 digits on the
  floats' exact binary values). Recorded: "E2 results and E2b build".
- **`bd_sensitivity.json` sits next to the bundle, not inside `gn2/`** (not recorded before): `gn2/` must
  stay byte-identical to the zip it was unpacked from.
- **Its input hashes are of the CR-normalized files** (`_sha256_lf`, not recorded before in prose):
  `autocrlf` rewrites the CSVs' line endings on checkout, so a raw hash would depend on the machine.
- **`held_out_without_flagged_scenes_post_hoc`** (not recorded before): the post-hoc count that FINDINGS
  section 10 quotes for H2b (8 of 9) and its mean over the other 8 (-4.47%) are fields of a committed
  file, not arithmetic in the text, so the mechanical number check can match them.

**E2b's scenes**

- **Treehill, flowers and stump, with garden as the control; train dropped.** Recorded: Amendment 10 a-b
  (the dMSE-ratio table, the selection by the difference test ratio minus train ratio, and why
  Amendment 9's PSNR ratio was the wrong measure); "Amendment 10 session" (the quotient ranks room above
  flowers at K = 65,536; "outdoor" is not a clean separation).
- **Train stays a development scene although E2b dropped it.** Recorded: Amendment 10 b; reason in
  "Amendment 10 session": Amendment 9 declared it one after E2's results had been seen, and removing it
  from E2b does not make those results unseen, so treating it as held out again could let a later claim
  use a scene that already shaped a decision. The conservative reading of a case the request left open.
- **A label quirk to know when reading E2's rows** (not recorded before): E2's `source` column says
  `run3_cache` for the K = 65,536 `lloyd_wopa_area` codebook on the seven run-4 scenes (stump, treehill,
  flowers among them), because E2's notebook passes its copy of the run-3 or run-4 cache as
  `--run3_kmeans_dir` and `gn_e1_scene.get_lloyd` labels any hit there `run3_cache`. In E2 it means "a
  runs 3-4 cache", not "run 3". E2b's own labels (`e2_kmeans_cache`, `run5_kmeans_cache`) say where the
  file came from instead.

**E2b's rho = 0 rows and which criteria use them**

- **E2b reruns rho = 0 with E2's full `M`** (Amendment 10 c), which Amendment 9 b.c had excluded: the
  reproduction check needs a row to compare with E2's, and the fidelity criterion's "E2b's own rho = 0
  value" needs a codebook from the same run and the same realization of `M` as the rho > 0 rows.
  Recorded: Amendment 10 c; "Amendment 10 session".
- **Which row each item uses** (Amendment 10 c; `e2b.py`'s docstring; `judge_scene_k`):
  - Amendment 9's PSNR criteria: **E2's `gn_vq` row** is the rho = 0 codebook (it is `rho_cv`'s codebook
    when `rho_cv = 0`) and garden's reference;
  - Amendment 9's Spearman (odd-view dMSE against full-`M` test dMSE): **E2's row** at rho = 0, as
    written; also reported with **E2b's own row** (`spearman_odd_vs_full_test_own_rho0`);
  - Amendment 10's fidelity criterion (R at `rho_cv = 0`, and each cell's own rho = 0 R): **E2b's own row**;
  - the garden control's denominator: **E2b's own row**;
  - the reproduction check: E2b's own row against E2's.
  Reason for the split: Amendment 9's items were pre-registered with E2's row and are kept exactly as
  written; Amendment 10's items compare codebooks that share one run and one `M`, so a difference between
  E2's run and E2b's cannot masquerade as an effect of the floor.

**The reproduction check**

- **Tolerances 1e-3 dB in test PSNR and 1e-3 relative in test dMSE**, with `identical` reported
  separately and only `not_reproduced` flagged. This session's choice, in Amendment 10 c before any data;
  reason in "Amendment 10 session" (GN-VQ's float64 `index_add_` on the GPU has no fixed atomic order;
  1e-3 dB is below every gain E2 measured at these K and half of TorchPQ's cross-session spread).
- **`inputs_differ`** (Amendment 10 c; `e2b.reproduction`): the row did not use E2's `M` (`m_source` is not
  `restored_cache`) or E2's own warm start (`warm_start_source` is not `e2_work_cache` / `e2_kmeans_cache`).
  The differences are still reported; the status only stops a comparison with different inputs from being
  read as a failure to reproduce. Not recorded before:
  - `run5_kmeans_cache` counts as differing although on these scenes it holds the same clustering E2 used:
    the status keeps to what the row records rather than inferring provenance; read `warm_start_source`.
  - The status uses `m_source`, not `m_key_equals_e2`: the cache key encodes the checkpoint, the render
    settings, the number of views and the probe seed (`gm.cache_key`), so a recomputed `M` has the same key
    as E2's without being bitwise E2's `M` (the GPU backward accumulates in no fixed order).
  - `m_source` is `restored_cache` when the cache loaded and the scene's meta has no record of E2b computing
    it; once E2b recomputes it, the meta says `recomputed` and a resume keeps that (`gn_e2b_scene.py`).

**The two criteria**

- **The garden control is reported beside the fidelity verdict, not inside it** (Amendment 10 d's wording,
  "reported with it"; `e2b._fidelity_criterion` keeps a missing garden row out of the verdict's `missing`,
  and `test_e2b_fidelity_criterion_every_path` pins that). The verdict answers Amendment 10 d's two
  conditions as written; **Amendment 10 f then governs what may be claimed:** that the floor works only if
  both the fidelity verdict and the garden control hold, and nothing of the kind if the garden row is
  missing. The fields stay as implemented; see the open item below.
- **`judge_e2b` returns `verdicts` = {`fidelity`, `garden_control`, `psnr`} and no single `verdict`**
  (not recorded before): there are two criteria, neither a gate, and a control that Amendment 10 f needs
  for any claim; one top-level field would suggest a single verdict.
- **Differences rounded to 9 decimals, "below" strict, "at most" inclusive; at `rho_cv = 0` a cell is not
  below its own rho = 0.** Recorded: Amendment 10 d; "Amendment 10 session".
- **The PSNR criteria carry the cross-term caveat** in their output (`CROSS_TERM_CAVEAT`). Recorded:
  Amendment 10 a and e.

**The build**

- **`M_even` is its own GN pass, with its own probe draws** (not recorded before): `compute_gn` over the
  even-indexed views starts the seed-0 probe generator afresh, so the even views are probed differently
  than in E2's full pass and `M_even` is not a sub-sum of E2's `M`. That is Amendment 9 b.b's definition
  ("E0's GN pass (probe seed 0) over the even-indexed train views only"), it costs a few seconds, and it
  needs nothing from how E2's pass was ordered.
- **`M_even`'s cache key has a suffix and its own directory** (`|train_views=even_indexed`,
  `gn_cache_even/`; not recorded before): `gm.cache_key` records only the number of views, not which, so
  without them an even-view `M` could be taken for a full `M` of the same view count.
- **CV rows skip the full-pipeline evaluation** (no test PSNR / SSIM / LPIPS, no train PSNR; not recorded
  before): the selection uses the odd-view dMSE only and both criteria use full-`M` rows, and LPIPS over
  the test views plus a pass over the train views is the costliest part of E2's per-row measurement. They
  keep the test dMSE (the second Spearman), `P` on `M_even` and the bytes.
- **Eight lifted checks per scene**, one per metric used: `M_even` at the four rho, the full `M` at the four
  rho. Recorded: Amendment 9 b.g, Amendment 10 c, "Amendment 10 session".
- **Warm-start order: E2's own caches, then the run-5 cache, then this job's cache, then a reclustering,**
  each key-checked. Recorded: `gn_e2b_scene.py`'s docstring and `get_warm_start`. Reason: the first is the
  exact codebook E2 warm-started from, so the rho = 0 row can reproduce E2's.
- **The restore cell copies only the four scenes' `M`** (about 4 x 480 MB rather than E2's 11 files).
  Recorded: the builder's restore cell comment.
- **Both inputs required, each behind an explicit flag; E2's comparator rows from the cloned repo; the rho
  grid fixed in the job; E2b's own configs and CSV; `report_metrics` in `gn_vq`; the CV codebooks also
  measured on the test views.** Recorded with reasons: "E2 results and E2b build".
- **Queue order treehill, garden, flowers, stump.** Recorded: "Amendment 10 session".
- **The dry run first runs E2's own job on the toy** (not recorded before in prose; the dry run's
  docstring lists the stages), so the restore cell and the E2b job read a real E2 output layout
  (`gn_cache/`, `gn2_work/`, `tilequant/e2_kmeans/`) instead of hand-made files, and the reproduction check
  can compare E2b's rho = 0 rows with real E2 rows (on the CPU they come out `identical`). Stump's toy E2
  run reclusters its K = 64 codebook into `gn2_work/`, so the restore path for a K = 65,536 file there
  (which E2's train had) stays covered after train left; flowers deliberately loses E2's warm starts and
  `M`, to exercise the fallbacks and the `inputs_differ` status.
- **Bit-identity of rho = 0 is shown on the CPU only** (the dry run's stage 5 and a test). On a GPU the
  reproduction check decides, with the tolerances above.

### E2b results (2026-09-26)

E2b's bundle was committed and FINDINGS section 11 written. No rule, code or notebook changed.

- **The bundle is committed exactly as downloaded** (80 files, `a3c0099a`, data only). It was unpacked
  straight from `~/Downloads/gn2b_bundle.zip` into `kaggle/gn_e2b/`, and each file was checked byte for byte
  against its zip entry on disk and again as a staged blob (the PNG exactly, the text files
  CR-insensitively). The 4 CSVs carry the writer's CRLF; the JSON files are LF. Nothing needed ignoring.
- **The run used `0d180360`** (`gsplat_commit` in every meta), the Amendment 10 f commit. The branch tip
  then was `25664131`, which changed only this file, so the code that ran is the code on the branch.
- **Section 11 follows Amendment 10 f.** It says the floor works only "in fidelity terms", and only
  because `verdicts.fidelity` is `works` and `verdicts.garden_control` is true in `gn2b_e2b.json`. The PSNR
  criterion is reported beside it with the cross-term caveat, and its failure is stated as plainly as the
  fidelity result.
- **Dace's reading of the bundle was checked against the files before anything was written.** All points
  held except one, which section 11 states in its measured form. "The floor changes bytes by at most about
  0.15%" is true at `rho_cv`: -0.148% to +0.013% on the six cells of treehill, flowers and stump. Over all
  24 rows with `rho` > 0 the change runs from -0.437% (garden, K = 65,536, `rho = 1e-1`) to +0.435%
  (treehill, K = 65,536, `rho = 1e-3`). Section 11 gives both.
- **The limit note is labelled post hoc and carries its caveats.** As `rho` grows, the floored distance
  divided by `rho` tends to `lloyd_trace`'s `tr(M_i)`-weighted Euclidean objective, so the floor interpolates
  between the full matrix and the scalar weighting. The limit is not E2's `lloyd_trace` row, though. E2's
  ridge stays in the update (it scales the weighted mean by 1 / (1 + eps) = 1 / 1.01), as do GN-VQ's warm
  start, clip, iteration cap and quantized final assignment.
- **Other post-hoc observations in section 11, each read from the rows:** at `rho_cv` the train-view
  dMSE rises while the test-view dMSE falls, in all six cells; LPIPS rises slightly in all six; on
  treehill no `rho` in the grid beats `lloyd_trace` in test PSNR; and at `rho = 1e-1` garden's test dMSE
  would have been 1.0704 times its `rho = 0` value at K = 65,536, outside the control's 5%.
- **Section 11 was checked mechanically,** as sections 8-10 were. A script recomputed every number from
  `kaggle/gn_e2b/gn2b/` and E2's committed rows and asserted each appears in the text. Every numeric token
  in the section was matched against its output: 0 failures, and the only unmatched tokens were
  punctuation and commit-hash fragments. **The script is now `bench/gn/check_s11.py`**
  (`python bench/gn/check_s11.py` from any directory): it reads only the committed bundles and FINDINGS,
  counts a quoted number missing from the text, a claim the files contradict, or a numeric token it did
  not recompute as a failure (commit hashes are listed; all-digit hashes such as `25664131` are
  tokenized too), and exits 1 on any failure. It reports 0 failures; changing one quoted number makes it
  fail.

### Amendment 11 and the E2c build (2026-09-26, before any E2c data)

Dace specified E2c; the amendment was committed (`14145093`) before any E2c code. These are the choices
this session made that the request left open, and why. Each is either in Amendment 11 or in code with a
comment.

- **Three rules the request did not state, written into Amendment 11 before any code** (Dace can amend
  them before any E2c data):
  - condition 3 with an **undefined BD-PSNR** (no shared byte range with E2's `gn_vq`) **fails**, because
    "no harm" cannot be shown without an overlap. G2a's rule has a fallback for the win count; a
    no-harm bound has none;
  - the **final codebook runs at every `rho_cv`, 0 included**, and at 0 its reproduction of E2's row is
    reported with Amendment 10 c's statuses. G2c always uses E2c's own row, so condition 3 compares two
    runs even when the floor is not selected;
  - **reported flags**: per curve, whether PSNR rises with K, and per comparison, whether BD-rate and
    BD-PSNR name different curves. E2's treehill H2b win was a cubic artifact of exactly this kind, and
    the flags change no verdict.
- **Amendment 11 f states that E2's `gn_vq` already meets conditions 1 and 2 on these scenes** (domain-scaled
  fit: -3.10% to -6.61% against `lloyd_trace`, mean -5.93% against `lloyd_wopa_area`, computed from
  `kaggle/gn_e2/gn2/` before the amendment). A pass is therefore mostly about "no harm", and
  `n_cells_rho_cv_above_0` says how much of a pass is the floor. This fact comes from E2's committed
  results, not from E2c.
- **No fallback, no override** (Amendment 11 c): the job refuses a missing E2 `M` or warm start before any
  download and a key-mismatched `M` before any GN-VQ run; the notebook has no `ALLOW_WITHOUT_*` flags. E2b
  had fallbacks because it was exploratory. For a gate, a recomputed `M` or reclustered warm start would
  make condition 3 compare different inputs.
- **What "the run-5 output is attached" means to the restore cell:** its `tilequant/run4/<scene>/kmeans`
  caches for the 4 MipNeRF360 scenes, which E2's output does not hold under that path (E2 copied them to
  `tilequant/e2_kmeans/`). They are also used: each job records whether E2's copy equals them
  (`warm_start_equals_run5_cache`). Truck has no run-4 cache; its K = 65,536 warm start is E2's own
  clustering in `gn2_work/`.
- **The final row reads the CV scores back from the CSV** instead of keeping them in memory, so a resumed
  job selects `rho_cv` from exactly the rows G2c will re-judge, and a final row whose `rho` is not its CV
  rows' argmin is treated as missing by `e2c.judge_cell`. The dry run's stage (4) deletes one final row and
  checks it is rerun alone with the same result.
- **E2c's CSV header is E2b's plus `rho_cv` and `cv_odd_scores`,** so neither job can read the other's file.
  E2c's resume directory for `M_even` is `gn2c_cache_even/`, not E2b's `gn_cache_even/`.
- **Rounding:** every comparison in G2c is on values rounded to 9 decimals (win as BD-rate < 0 too), as
  Amendment 11 d says; G2a's own code compared the raw BD-rate. With the domain-scaled fit this matters
  only at exact boundaries.
- **Queue order room, bonsai, kitchen, counter, truck:** longest first by E2's per-row evaluation cost
  (94.1-114.3 s on the MipNeRF360 scenes, 34.2 s on truck). All five are gate scenes, so no scene has to
  come first for a partial session to be useful.
- **`bench/gn/check_s11.py` is in the repo** (`fa768af5`), and pytest runs it, so an edit to FINDINGS
  section 11 that breaks a number fails the suite.
- **The E2c dry run takes 549 s on this machine.** Its first version took 87 minutes because three reruns
  (stages 4-6) found their fake data marker deleted by stage 3 and downloaded the real `360_v2.zip`
  (1.31 GB) into the temp directory. They now recreate the marker, and the dry run replaces
  `tilequant_run4.download_scene` and `tilequant_run5.download_tandt_scene` with a function that raises, so
  a missing marker fails loudly. E2b's dry run has the same structure, but its reruns all stop before any
  download (every row exists, or a refusal), and it took 245 s.

### E2c results (2026-09-27)

E2c's bundle was committed and FINDINGS section 12 written. No rule, code or notebook changed, except the
section-11 checker (below).

- **The bundle is committed exactly as downloaded** (179 files, `b1163f24`, data only). Dace left it in the
  repo root as `gn2c_bundle.zip`, byte-identical to `~/Downloads/gn2c_bundle.zip`. Each file was checked
  byte for byte against its zip entry on disk and again as a staged blob. The 5 CSVs carry the writer's
  CRLF, and the PNG contains `\r\n` only in its signature, so it is compared exactly. The zip stays in the
  repo root, not deleted; since the scouting session (2026-09-27) the root `.gitignore` ignores that one
  name (`/gn2c_bundle.zip`, anchored), as for E0's and E1's bundles.
- **Dace's reading was checked against the files before anything was written.** Two points differed, and
  section 12 states both in their measured form:
  - the test-dMSE ratio against E2's `gn_vq` on bonsai, counter, kitchen and truck is 0.9754-1.0058, not
    0.96-1.006. The 0.96 is room's (0.9636 and 0.9682 at K = 4,096 and 1,024);
  - the BD-rate and BD-PSNR against `lloyd_trace` (-3.21% to -6.95%, +0.0783 to +0.3762 dB) are in
    `gn2c_g2c.json`: they are condition 1's own quantities, so section 12 quotes them from the verdict file,
    not as post hoc.
  Everything else held.
- **What section 12 adds beyond the reading**, each from the files:
  - truck against `gn_vq` is the one comparison whose BD-rate and BD-PSNR disagree in sign (-0.142%,
    -0.0013 dB);
  - four cells have test dMSE above `gn_vq`'s (counter K = 65,536; kitchen K = 1,024, 4,096, 65,536);
  - the MipNeRF360 downloads took 5.1-13.5 times as long as in E2, per scene.
  - Post hoc, labelled: the change in the `lloyd_trace` BD-rate from E2's `gn_vq`, and E1's seed spread
    (0.0075 dB, Amendment 7 e) as the scale for the BD-PSNRs against `gn_vq`.
- **Section 12 was checked mechanically:** 83 recomputed numbers and 220 numeric tokens, 0 failures. The
  check caught one wrong figure before commit (bonsai's BD-rate shift is -0.30 percentage points, not
  -0.31). The script is now `bench/gn/check_s12.py` (`python bench/gn/check_s12.py`, 0 failures; pytest runs
  it), built like `check_s11.py`, with its summary and Sources slices bounded from the start.
- **`bench/gn/check_s11.py` had to be fixed** (`4ec8ab50`): its summary and Sources slices ran to the next
  heading, so they took in section 12's paragraph and entry. They are now bounded to section 11's own. The
  script gives the same 175 tokens and 0 failures as before, and pytest passes.

### Amendment 12 and the E3p build (2026-09-27/28, before any E3p data)

Dace specified E3p. Amendment 12 was committed first, docs only (`aa67e21e`), before any E3p code. These are the
choices this session made that the request left open, and why. No E3p row, bundle or log exists.

- **Amendment 12's one factual claim was checked from the files before it was written:** in all six E2b gap
  cells (treehill, flowers, stump at K = 4,096 and 65,536) both the odd-view score and the full-`M` codebook's
  test dMSE are lowest at `rho` = 1e-1 (`kaggle/gn_e2b/gn2b/gn2b_results_<scene>.csv`). Garden's are not, which
  is why the amendment names the gap cells.
- **The pins were read from the archive, twice.** The zip directory (zip64: 117 entries, directory at
  14,660,617,193, 13,708 bytes) was read by range requests on 2026-09-27; then `e3p_inria.py`'s own reader
  checked it against the pins (no mismatch), fetched both scenes' `cfg_args` and `cameras.json` through
  `fetch_member` (sizes and CRC32 matched), and inflated the first 64 KB of both `.ply` members: 62 INRIA
  properties, 1,532-byte headers, 6,131,954 and 1,026,508 vertices, each file exactly header + 248 bytes per
  splat. Nothing larger than those 64 KB was downloaded here, so the `.ply` SHA-1s will first exist in E3p's
  meta.
- **E3p's own zip reader, not `remotezip`,** for the INRIA members: the directory has to be compared with the
  pins before anything is fetched, the local header's name checked at the pinned offset, and a 1.35 GB member
  streamed with resume; the same code reads a `file://` archive, so pytest and the dry run exercise every
  check. The datasets still use runs 4-5's `remotezip` downloaders.
- **`normalize_world_space` off, and the camera-frame check a stop condition.** INRIA's splats are in COLMAP's
  world frame; gsplat's parser normalizes by default, which would put every camera elsewhere. Checked on real
  data: bicycle's `sparse/0/images.bin` (range-read from `360_v2.zip`) against the fetched `cameras.json`, 194 of
  194 matched, largest differences 8.9e-16 (position) and 3.3e-16 (rotation): `cameras.json`'s `position` and
  `rotation` are the camera-to-world translation and rotation, which is what the check compares.
- **The test-split check is reported, not a stop:** it relies on `cameras.json` listing the test cameras first,
  which the release codebase does and bicycle's file confirms (its first 25 names are every 8th image), but a
  report should not end a session. gsplat's parser and INRIA's reader both take every 8th image by sorted name.
- **Protocol ii, as implemented** (the request fixed the images, the resolution and the 8-bit quantization):
  INRIA's camera, built from `cameras.json` (focal `fx * w / W`, principal point at the image centre, which in
  gsplat's pixel convention is INRIA's `ndc2Pix` centre); `loadCam`'s size rule; PIL, with a resize only when
  `loadCam` changes the size (not for these two scenes); `save_image`'s rounding (`mul(255).add_(0.5)`, clamp,
  uint8). **The metric modules are the runner's** (torchmetrics PSNR, SSIM, LPIPS-VGG as gsplat configures it),
  not INRIA's `ssim` and `lpipsPyTorch`; PSNR is the same formula, SSIM's border handling differs. E3's own
  amendment should say which it uses.
- **The crop.** `PngCompression` keeps the largest square number of splats, dropping the lowest-opacity ones
  (bicycle 1,378, train 339). In the shN-only renders (dMSE) and in `P` a dropped splat keeps its own shN, so
  those measure the codebook alone; the full-pipeline evaluations use the decoded, cropped model, as the codec
  delivers it. With E0-E2c's 1,000,000-splat checkpoints nothing is dropped and this is E2c's arithmetic.
- **The one-copy layout (Amendment 12 a) keeps GN-VQ's code unchanged.** `gn_vq` takes the floored buffer as
  its metric; the unfloored metric it reports on (`report_metrics`) and `predicted_dmse` read through
  `HostMetric`, which answers `quad_form`'s row slices from host memory. The floor is filled slice by slice with
  `e2b.floored_metric` itself. Bit-identity is shown on the CPU (pytest, all 7 `rho`, both metrics, slices
  that do not divide the problem). On the GPU the per-row arithmetic and kernels are the same; that the GPU's
  per-row reductions do not depend on the number of rows in a slice is assumed, not shown.
- **Also not a copy, beyond the request:** the job's `splats_raw` are the runner's own tensors (E2c cloned
  them); the runner is pointed back at them after every swap. Values are unchanged; it saves one model copy
  (1.45 GB at bicycle).
- ~~**`diagnostics.direct_distance` is left as it is**~~ **Superseded on 2026-09-28** (Dace): it is now chunked
  over splats, before any E3p run; see the next subsection.
- **Only out-of-memory errors are caught** (CUDA's OOM, cuBLAS / cuSOLVER / cuDNN allocation failures, host
  `MemoryError`); a job with an OOM exits 0 with its rows missing, because an OOM is a result of the pilot. Any
  other error is recorded and stops the job, and the bundle cell raises at the end.
- **If the PLAS sort runs out of memory,** the job continues with the crop's opacity order (`order_source`
  `crop_only_unsorted`), so the later steps are still measured; their sizes would then not be comparable.
- **The `M` caches go to `/tmp`,** not the output: at bicycle each is about 3 GB, and the output keeps the
  INRIA members (1.77 GB) for a resume instead.
- **The C3DGS check uses pip in a venv over the session's torch,** not the README's conda environment
  (python 3.8, pytorch-cuda 12.1): that is how E3 would run C3DGS next to gsplat on Kaggle, it installs no
  second torch, and it leaves the jobs' environment untouched. The deviations are listed in the JSON, as is
  whether `conda` was on the path. It runs **before the jobs**, so it cannot disturb their timings and runs even
  if a job overruns; it is capped at 3,600 s and never raises. It imports C3DGS's `compression.vq` and
  `gaussian_renderer` as well as the packages, because those are the imports C3DGS itself makes
  (`from weighted_distance._C import weightedDistance`); nothing is called.
- **The published PSNRs** (bicycle 25.246, train 21.097) were read from arXiv 2308.04079v1's HTML, Tables 5 and 8
  (`A4.T5`, `A4.T8`), row Ours-30k. A first table parser attached each caption to the wrong table (the SSIM table
  came out labelled PSNR); the captions were then matched by figure id. Only PSNR is carried, as the request
  asked.
- **"R5 tilequant" is attached for the wheel only.** E3p uses no run-5 checkpoint, sort cache or clustering;
  without it the notebook builds the wheel (`ALLOW_WHEEL_BUILD` is True).
- **Queue:** bicycle on the first GPU, train on the second, as E0 ran two scenes; one job each, so the order only
  matters for the start cutoff.
- **Commit split:** Amendment 12 alone (docs), then the code and tests, then the notebook and the docs.

### `direct_distance` chunked over splats (2026-09-28, before any E3p run)

Dace asked for it before E3p runs. `bench/gn/diagnostics.py` changed; no rule, method or result did.

- **What changed.** `diagnostics.direct_distance` builds the float64 difference `c_i - q_label(i)` one chunk of
  splats at a time and hands each chunk to `quad_form`, instead of building it for all splats first. At
  bicycle's 6.13M splats the old form held three `[N, 15, 3]` float64 tensors at once (2.2 GB each: the
  splats in float64, the gathered centroids, their difference); now each chunk of 262,144 splats needs about
  1 GB (those three at 94 MB each, the chunk's metric in float64, 252 MB, and unpacked, 472 MB). It is called by
  `assign_exact`, `accept_by_cluster` (`cluster_objectives`), `gn_objective` and `lifted_check`.
- **It is method-neutral:** it computes the same quantity, the direct-formula distance of every splat to its
  centroid, from the same inputs; only the order in which memory is used changes.
- **Why it is bit-identical.** A splat's distance depends only on its own row. The difference is element-wise, so
  each chunk holds exactly the values the same rows of the full difference held. And the chunks are
  `quad_form`'s own (the same `chunk` argument, default 262,144, whose boundaries `quad_form` already used), so
  every einsum receives the same values in the same shapes and positions as before. That last part is needed:
  on this machine `quad_form`'s einsum can move a distance by 1 ulp with the splat's position inside its chunk
  (chunks of 1, 3, 7 and 333 splats differ from one chunk of 2,003 by up to 2.05e-16 relative, in the old code
  exactly as in the new), so bit-identity holds for equal chunks and is not claimed for different ones.
- **Checked on the CPU:** `test_direct_distance_chunked_over_splats_is_bit_identical` (2,003 splats, M_i of every
  rank 0-15 with zero ones, chunks from 1 to above N, none but 1 and 2,003 dividing N, both input layouts,
  through `HostMetric`); `test_direct_distance_chunking_changes_nothing_downstream` (GN-VQ's codebook, labels and
  report, the lifted check, `gn_objective`, the cluster objectives and the exact assignment, at the default
  chunk and at 333); and `bench/gn/dryrun/check_chunked_distance.py`, E2c's dry-run path: E2's and E2c's real
  jobs on the toy with the old and the new function give identical rows (25), GN-VQ reports (18) and lifted
  checks, at the default chunk (one chunk, as E2c's 1M-splat scenes) and at 1,000 splats per chunk.
- **Confirmed on the GPU by the E3p run, not before:** CUDA kernels are not the CPU's, so the CPU tests do not
  settle it. E3p's job records `direct_distance_check` once, on the first metric it fills: both forms on the GPU
  over the first 787,432 sorted splats (three full chunks and a partial one), with `identical` and the largest
  difference. It is report only. If it is not identical, the pilot's GN-VQ numbers differ from what the old
  form would have given by that much, and that is the thing to read before quoting them.
- **The rest of the GN-VQ step at 6.13M, checked for the same problem** (per-splat float64 intermediates,
  full-N copies):
  - changed: E3p's `P` (`predicted_dmse`) took a full `[N, 15, 3]` float32 difference of the model's and the
    decoded shN (1.1 GB). It now reads it through `metric_store.ChunkedDifference`, one `quad_form` chunk at a
    time: element-wise, the same values, `P` bit-identical (`test_chunked_difference_keeps_p_bit_identical`).
    E2c's job is not changed;
  - left, under about 1 GB: `quad_form` and `update_centroids` (already chunked at 262,144: about 0.9 GB per
    chunk), the lifted assignment (2,048 splats per chunk, 0.5 GB of scores), `share_in_l2_topk` and
    `shortlist_l2` (4,096 per chunk, 1.07 GB of float32 scores at K = 65,536), `trace_packed` of the metric
    (a `[N, 15]` float32 gather, 368 MB), full-N distances and labels (49 MB each), and `assign_exact`'s
    `x[zero]` (the splats no train view sees; at most 61,407 of 1M in E2's metas, so about 0.07 GB at 6.13M);
  - outside the GN-VQ step and not changed: the writer's input copy of the sorted splats (1.45 GB, float32:
    `PngCompression.compress` edits its input dict in place) and the decoded model's full shN (1.1 GB), which
    the renders need.

### E3p results, Amendment 13 and the E3q build (2026-09-28)

E3p's bundle was committed, FINDINGS section 13 written, E3q pre-registered (Amendment 13) and built, in that
order. No E3q result exists.

- **The bundle is committed exactly as downloaded** (27 files, `25f2133a`, data only). Dace left it in the repo
  root as `gn3p_bundle.zip`, byte-identical to `~/Downloads/gn3p_bundle.zip`; each file was checked byte for byte
  against its zip entry on disk and again as a staged blob (CR-insensitively: the 2 CSVs carry the writer's
  CRLF). The zip stays in the repo root, ignored by an anchored `/gn3p_bundle.zip` line in the root `.gitignore`.
- **Dace's reading was checked against the files before anything was written.** Everything held, with one
  correction and some precision, both carried into section 13 in their measured form:
  - the 11,858 s "CV phase" is the whole `gn_vq_cvfloor` phase (11,857.7 s): the 7 CV rows' steps took
    10,370.7 s and the final row's 1,446.7 s;
  - "11.5 GB" is 10^9-byte GB (11,505,812,480 bytes); bytes +0.12% is +0.117% (bicycle), and train's +0.43% is
    +0.433%.
  - Added from the files: the dMSE steps peaked at 9.00 GB, above GN-VQ; the allocator reserved 15.18 GB of the
    T4's 15.64 GB; the PLAS sort grew 10.4 times from train to bicycle for 6.0 times the splats; GN-VQ ran
    14-17 iterations per run on bicycle against 8-9 on train, so the per-splat GN-VQ rate differs between them.
- **Section 13 was checked mechanically** (`bench/gn/check_s13.py`, run by pytest: 113 recomputed numbers, 276
  numeric tokens, 0 failures). It caught two errors before commit: the text quoted `M_even`'s cache-file size as
  the full `M`'s, and "480 bytes per splat" was not recomputed. The quoted pre-run estimates are checked against
  this file's text.
- **The post-hoc 4-K estimate** is code (`bench/gn/e3p_estimate.py`), so its numbers are recomputed like the rest.
  It takes each part per million splats with the range over bicycle and train, and E2c's and E2's measured
  ratios for the three smaller K; the 13 scenes' splat counts are E3_SCOUTING.md a's. The lower end applies
  train's GN-VQ rate to every scene, the upper bicycle's.
- **Amendment 13's choices the request left open:**
  - **Two fallbacks fixed in advance** (a current `plyfile` if 0.8.1 cannot write and read a `.ply` under the
    session's numpy; one rebuild with `<cstdint>` force-included if an extension's log names a missing
    fixed-width integer type), because both are known ways an old INRIA-era build breaks on a new toolchain, and
    a smoke test that stops on either tells nothing about the rest. Each is recorded as a deviation when used; the
    source is never edited.
  - **The published numbers are Table 9's train row** (per scene), not Table 1's dataset means; their "MB" is MiB,
    shown by the 3DGS column's 242.782 = the pinned `.ply`'s bytes / 2^20.
  - **Protocol ii through `npz2ply.py`**, C3DGS's own decoder, so the harness reads what C3DGS writes rather than a
    reimplementation of its `.npz` format; the amendment states what that loses (the render-time fake quantization).
- **The build lives in the job, not the notebook,** so that every command, deviation and failure lands in the
  meta and the dry run exercises it with a stubbed command runner; E3p's check was a notebook cell.
- **Peak memory through a wrapper** (`e3q_c3dgs_run.py`) that runs `compress.py` unchanged with `runpy`, because
  C3DGS runs in its own process and its code must not change; the allocator's peak is the same measure E3p's steps
  used.
- **Any error is caught in E3q** (a `Steps` subclass), where E3p caught only running out of memory: Amendment 13 f
  asks for every failure to be recorded and the rest to run. Rows that could not be produced are written with
  status `failed` and a `reason`, and a resumed job reruns only those.
- **No smoke tests in E3q:** nothing in it uses the GN code they check.

**Further decisions from the E3p close-out and the E3q build** (added 2026-09-28, before this session was
cleared). Each gives its reason, or where the decision is recorded.

*The C3DGS comparison*

- **C3DGS's published train numbers are Table 9 of arXiv 2401.02436v2** ("Tanks&Temples results", row train),
  not Table 1: Table 1 averages whole datasets, and E3q runs one scene. Recorded: Amendment 13 e,
  `e3q_c3dgs.PUBLISHED_TRAIN`, and a test that compares both with each other.
- **C3DGS's "MB" is MiB.** Shown on its own table: the "3D Gaussian Splatting" column's 242.782 equals the pinned
  train `.ply`'s 254,575,516 bytes / 2^20 (a test asserts it to three decimals). E3_SCOUTING.md b had already found
  the same for Table 1. So every E3q size is reported in bytes, MiB and MB, and C3DGS's own `size` field (MiB of
  the `.npz` alone) is kept beside ours under its own column (`c3dgs_size_MiB_reported`).
- **Their 3DGS train PSNR differs from INRIA's and from ours, and nothing here explains it.** Table 9's "3D
  Gaussian Splatting" train PSNR is 21.770 dB; INRIA's own paper gives 21.097 dB (arXiv 2308.04079v1, Table 8); E3p's
  protocol ii reads the released model at 21.293 dB (`kaggle/gn_e3p/gn3p/`). C3DGS's evaluation
  (`compress.py`'s `render_and_eval`: float renders, its own `ssim` and `lpipsPyTorch`, INRIA's reader) is not
  E3p's protocol ii (8-bit renders, the harness's metric modules), and whether C3DGS evaluated the same released
  checkpoints with the same images is not verified. **Consequence:** E3q's C3DGS-reported PSNR and its protocol-ii
  PSNR are two protocols; only protocol ii compares with the harness and with E3p. Recorded as context in
  Amendment 13 e; the reason for keeping both columns is this one.
- **The published comparison is a sanity check with no criterion** (Amendment 13 e), because C3DGS's numbers come
  from its own evaluation and a different session, and E3q has no pre-stated tolerance to hold them to.

*The build*

- **Into the session's Python environment, not a venv.** E3p's check showed `python -m venv` failing on
  `ensurepip` (Python 3.12.13) and `conda` absent (`conda_on_path` false in `kaggle/gn_e3p/gn3p/gn3p_c3dgs_build.json`),
  so neither the README's conda route nor a venv is available. Recorded: Amendment 13 b. **Consequences** (not
  recorded before): C3DGS's packages stay installed in the session for everything after the build, the harness's
  runner included; the job therefore runs C3DGS before it builds the runner, and installs nothing that gsplat or
  the harness imports (`diff_gaussian_rasterization`, `weighted_distance`, `torch_scatter`, `plyfile`, and `tqdm`
  only if missing). The job takes the interpreter as `--python`, and the notebook passes its own, so pip, C3DGS and
  the job share one environment.
- **`--no-deps` on every pip install** so that pip cannot replace the session's torch (a `torch-scatter` or
  `plyfile` resolution could pull another torch or numpy). Recorded: Amendment 13 b; `e3q_c3dgs.build`.
- **The two fallbacks** (a current `plyfile`; one `<cstdint>` rebuild): see above. Their triggers are checked, not
  guessed: `plyfile` must write and read back a small `.ply` in the session (`PLYFILE_CHECK`), and the rebuild
  happens only if the failed log matches `INT_TYPE_ERROR`. Recorded: Amendment 13 b; `e3q_c3dgs.py`.
- **`torch-scatter` built from source is detected, not assumed** (pip's log names the wheel build), and recorded as
  a deviation when it happens. Recorded: `e3q_c3dgs.build`.
- **The build and each run have timeouts** (5,400 s for the build, 7,200 s per `compress.py` run): nothing about
  either had been measured, and a hung compile must not take the session. Recorded: the job's arguments; the
  reason is this entry.

*The runs and the harness*

- **Protocol ii through C3DGS's own `npz2ply.py`**, so the harness reads what C3DGS's decoder writes rather than a
  reimplementation of its `.npz` format. **What the decoded `.ply` lacks:** C3DGS renders through fake-quantization
  modules applied at render time, and `save_ply` skips two of them: `get_opacity` applies `opacity_qa` after the
  sigmoid and `get_xyz` applies `xyz_qa`, while `save_ply` writes the stored `_opacity` and `_xyz` without them
  (features, scales and rotations are written after their quantizers). So the `.ply` renders without those two. Protocol ii therefore evaluates the decoded model as `npz2ply.py` writes it, which
  is close to, and not identical with, what C3DGS itself renders. Recorded: Amendment 13 d; `e3q_c3dgs.py`.
  **Corrected 2026-09-29 (read from C3DGS's code, not run; FINDINGS section 14):** this holds for a model saved
  straight from training, not for `npz2ply.py`'s output. After the `.npz` round trip, `load_npz` sets `_xyz` to the
  stored float16 values and `_opacity` to the logit of the int8-dequantized opacity, so `save_ply` writes the
  quantized values. What the `.ply` can lack is at most a second application of the quantizers at render time.
- **The peak-memory wrapper runs `compress.py` unchanged** (`e3q_c3dgs_run.py`: `runpy` as `__main__` in C3DGS's
  directory, the arguments after `--`), because C3DGS runs in its own process and its source must not change; it
  resets and reads torch's allocator peak, the same measure as E3p's `Steps`, and records a raised error and its
  traceback instead of losing them. Recorded: Amendment 13 c; the wrapper's docstring.
- **The model directory is hard links to E3p's members** where the filesystem allows (copies otherwise), laid out
  as INRIA's (`point_cloud/iteration_30000/`), because C3DGS's `Scene` searches for the highest iteration and reads
  `cfg_args` from the model path. `--source_path` is given because that `cfg_args` names its authors' paths.
  Recorded: `e3q_c3dgs.layout_model`; Amendment 13 b.
- **A `cfg_args` mismatch is recorded, not a stop, in E3q** (`cfg_args_mismatch` in the meta), where E3p stopped:
  Amendment 13 f asks to record and continue, and C3DGS reads `cfg_args` itself.
- **The uncompressed model's protocol ii is measured again in E3q's session** (7.9 s in E3p), so the decoded models
  have a same-session, same-code reference rather than a number from another run.
- **An attached E3p output's `e3p_inria/` is reused** only after `fetch_member` re-checks each file's size and
  CRC32 (`e3p_inria.py`); nothing else in E3p's output is read.
- **Rows are append-only on resume.** A row with status `failed` is not rewritten: a resumed job appends a new row
  for that config, and the latest row per config is the one to read (`read_rows` returns them all; the summary
  lists them all). Not recorded elsewhere.

*Section 13's checking and estimate*

- **`bench/gn/check_s13.py`** recomputes every number of FINDINGS section 13, its summary paragraph and its
  Sources entry from `kaggle/gn_e3p/gn3p/`, E2b's and E2c's verdict files, E2c's rows and `e3p_estimate.py`, and
  fails on any numeric token it did not recompute; pytest runs it (`test_findings_section_13_numbers_recheck_from_the_repo`).
  **It also reads this file:** section 13 quotes the pre-run estimates of "E3p notebook" (13,105-17,028,
  6,817-7,618, 423-509), and the checker asserts they are still here, so editing that passage breaks pytest.
- **`bench/gn/e3p_estimate.py`** is the post-hoc 4-K cost estimate as code: its construction (per-million-splat
  rates over bicycle and train, E2c's and E2's per-K ratios, the 13 splat counts from E3_SCOUTING.md a), its
  exclusions (downloads, comparators, session steps) and its caveats (linear scaling, which PLAS and the iteration
  counts contradict) are in its docstring. Not recorded before: the two-GPU figure is a lower bound,
  `max(total / 2, longest scene)`, and "sessions" is that bound divided by the 9.5 h start cutoff, rounded up, so
  both are floors, not schedules.
- **Commit order:** the FINDINGS commit (`08902af2`) was docs only, as asked; the checker and the estimate script
  it names came in the code commit (`4ea99729`), so between those two commits section 13's Sources entry names
  files that do not yet exist.
- **Section 13's reading of the protocol gap is labelled post hoc and hedged** ("suggests"): the files show the
  0.598 dB gap on bicycle and 0.001 dB on train, not how the gap splits between gsplat's resize and the extra pixel
  column.

### E3q attempt 1 and the attempt-2 fix (2026-09-28/29, Amendment 13 g)

Order, as asked:
1. the bundle, data only (`59303486`);
2. the diagnosis, read-only, from a scratch clone of C3DGS at `2a234af5` (not in the repo);
3. Amendment 13 g, docs only (`0b11f7ab`);
4. the code and tests;
5. the notebook and this file.

Nothing below was changed after an attempt-2 result: none exists.

- **The bundle is committed exactly as downloaded.** Dace's copy is `~/Downloads/gn3q_bundle.zip`, 13,836 bytes,
  SHA-1 `b93f2975e60153708df0de693ed38b2ce946092c`, and it is the only `gn3q_bundle*.zip` there. It was unpacked
  into `kaggle/gn_e3q/attempt1/` with its arcname `gn3q/` kept, not into `kaggle/gn_e3q/` as the old "After the
  run" said: the attempts are kept apart.
  - Each of the 6 files was checked byte for byte against its zip entry, on disk and as a staged blob. The blob
    check is CR-insensitive for the CSV, whose writer's CRLF `autocrlf` normalizes, as with E3p's bundle.
  - The zip stayed in `~/Downloads`, so nothing needed ignoring.
- **Dace's report was checked against the files first, and it held.** Both runs failed with the reported error;
  the traceback names the call. The bundle adds the location (`utils/splats.py:29`, `extract_rot_scale`), the build's
  and runs' times, and the peak memory.
- **The diagnosis:**
  - **The batch.** `compress_covariance` passes `to_full_cov(compressed_cov)`, where `compressed_cov` is the
    4,096-entry Gaussian codebook joined with every splat kept above `gaussian_importance_include` (3e-6, after the
    `prune_threshold` = 0 prune). So the batch grows with the splat count, up to 1,030,604 on train.
  - **The dtype** is float32: `to_full_cov` allocates with torch's default dtype, and the error names `CUDA_R_32F`.
  - **The kept count is not in attempt 1's files.** The "gaussians keep" line fell outside the 60-line tails, which
    tqdm filled. That is why the wrapper now records every call's `n`.
  - **What else runs batched linear algebra:** `R.det()` on line 34, on the same batch; for batched 3x3 CUDA input,
    torch's LU goes to cuBLAS `getrfBatched`. Nothing else on the compress, fine-tuning (`finetune.py`), save
    (`save_npz`), evaluation or `npz2ply.py` paths does: only single 4x4 `torch.inverse` calls per camera
    (`scene/cameras.py`), which ran fine at scene load, and NumPy on the host.
- **`det` is covered because Dace chose it.** Asked after the diagnosis whether the note and patch should cover
  `eigh` only (as the request wrote) or also `det`, Dace chose both. The reason: `det` never ran in attempt 1, and
  a refusal there would cost another attempt.
- **The patch lives in the wrapper, and `batched.py` is unchanged.** `batched.py` is E0-E3p's code, and its
  behaviour there must not move.
  - The wrapper imports `batched.py` by path and then restores `sys.path`, because C3DGS imports by bare module
    names.
  - It passes `max_batch` = the smaller of 8,192 and the batch that already worked for that op, so `batched.py`'s
    remembered batch is reused. `det`'s name in `batched.py` is `det`, which has no `OP_MAX_BATCH` entry; the
    explicit 8,192 covers it.
- **Why `_like_layout`:** chunked output must keep the op's own memory layout. The first local probe (C3DGS's
  `extract_rot_scale` pattern on CPU) showed:
  - the chunked `eigh`'s values were bitwise equal, but its eigenvectors came back row-major from `torch.cat`,
    where the op returns them column-major;
  - `R.det()` on them then factored the transpose, and the rotations differed by about 1 ulp.

  So the wrapper restores the first chunk's strides (`.mT.contiguous().mT`), and the tests assert bitwise equality
  of the values, the strides and `det` on the result. The claim "chunking does not change what is computed" holds
  bitwise on the CPU. On the GPU it rests on each matrix being independent; the float64 check reports, and a chunk
  of one matrix may take torch's unbatched path (noted in Amendment 13 g).
- **`torch.Tensor.det` is replaced by a plain function**, not a bound method, so that `R.det()` binds `R` as the
  method does.
- **Only a single batch `[N, n, n]` is chunked.** A matrix, two batch dimensions, or `out=` go to the original
  op, and those calls are counted as pass-through. C3DGS's calls are all single batches.
- **The float64 check never touches C3DGS's random stream.** It draws from its own `torch.Generator` (seed 0),
  and a test asserts the global RNG state is unchanged: C3DGS's VQ uses `torch.randint`, and the fine-tuning
  draws cameras afterwards.
  - It samples up to 4,096 matrices per call and runs the original op in float64 on the CPU.
  - For `eigh` it reports the largest eigenvalue difference with the sample's largest eigenvalue for scale, plus
    the reconstruction residual (sign-invariant, unlike comparing eigenvectors). For `det` it reports the largest
    determinant difference.
  - No threshold applies; a failing check is recorded, never raised.
- **The CSV's columns did not change.** The patch record lives in the meta, and the summary adds `c3dgs_runs` and
  `run_deviations`. A new column would have made `assert_e3q_csv` refuse an attempt-1-headed CSV. Attempt 2 should
  not resume from attempt 1 anyway: the uncompressed row is re-measured in the same session by design (decision
  above).
- **The bundle is renamed to `E3q_bundle_2.zip`** in the notebook (`BUNDLE`), as asked, so attempt 2's download
  cannot be confused with attempt 1's `gn3q_bundle.zip` or a browser's `(1)` copy. The arcname stays `gn3q/`.
- **The dry run now runs the real wrapper**, a subprocess around a stand-in `compress.py`, where it used to stub
  it. Only the wrapper's GPU-memory fields are stood in for on the CPU. So the patch, its record and its failure
  path are exercised as they will be on Kaggle.

### E3q attempt 2, section 14 and the C3DGS design (2026-09-29)

The work went in this order:
1. the bundle, data only (`a6c6f725`);
2. FINDINGS section 14, docs only (`6568cf25`);
3. `kaggle/E3_C3DGS_DESIGN.md` and this file.

- **The bundle is committed exactly as downloaded.** It is `~/Downloads/E3q_bundle_2.zip` (15,866 bytes, SHA-1
  `fffbdfbb9963fc3346a4ea57b9b00244239921a4`), the only `E3q_bundle_2*.zip` there.
  - Each of the 6 files was checked byte for byte against its zip entry, on disk and as a staged blob; the CSV
    check was CR-insensitive, as before.
  - The arcname `gn3q/` is kept, under `kaggle/gn_e3q/attempt2/`.
- **Dace's reading was checked against the files before anything was written. Every number held.** The text
  qualifies three of Dace's readings:
  - **"A protocol offset, present with and without compression":** the files do not show it. The uncompressed
    side is C3DGS's *published* 21.770 dB from another session: E3q never ran C3DGS's evaluation on the
    uncompressed model. And the two compressed offsets differ by 0.113 dB (0.523 and 0.410). Section 14 says the
    numbers are compatible with such an offset, lists what the files cannot separate (rasterizer, metric code, the
    8-bit step, the `.npz` round trip), and notes that E3p measured this project's two protocols 0.001 dB apart on
    this checkpoint.
  - **"Ending 0.141 dB above the uncompressed model":** correct. Section 14 adds that fine-tuning is 5,000 more
    training iterations, so this is not like-for-like.
  - **E3p's GN-VQ row:** it is context only, and section 14 says why the codecs are not comparable.
- **A number check caught one error.** A scratch script (not committed; this session's scratchpad,
  `check_s14.py`) recomputes every numeric token in section 14, its summary paragraph and its Sources entry from
  the bundles, E3p's rows and the published row, and fails on any token it did not recompute. It caught one
  error before commit: the `torch-scatter` step was written as 2.0 s, but it took 1.945 s, so 1.9. The checks of
  sections 11-13 still pass (pytest).
  - A committed `bench/gn/check_s14.py` would need a code commit, which this request's commit order did not
    have: an open item.
- **The `.ply` caveat is corrected, not deleted.** Amendment 13 d and the E3q-build decision said the decoded
  `.ply` lacks the `xyz` / opacity quantization. C3DGS's `load_npz` shows it carries the stored quantized values.
  Section 14 and the decision above carry the correction; Amendment 13 d, a pre-registration, is not edited.
- **The design doc is design input, not a pre-registration.** It recommends, with reasons in the doc:
  - the wrapper-patch injection that runs C3DGS's own `vq_features` first, which keeps the random streams paired
    and gives the warm start;
  - `M_i` extended to DC (16x16), because the default quantizes DC with the AC coefficients and
    `color_compress_non_dir = False` looks broken at `2a234af5`;
  - SH-only cross-validation, as frozen;
  - K in {1,024, 4,096, 16,384, 65,536}, after a pilot of the baseline's rate range;
  - no-fine-tuning primary, as Amendment 12 c has it.

  Its compute table was computed by a scratch script (`c3dgs_estimate.py`, not committed) from
  `bench/gn/e3p_estimate.py`'s rates and E3q's train times. It carries the doc's own [estimate] label and is
  not in FINDINGS.

### check_s14, Amendment 14 and the E3r build (2026-09-29)

The work went in this order:
1. `check_s14.py` and its test (`9de1c993`);
2. Amendment 14, docs only (`693a6a4b`);
3. its note f, docs only (`a850c4ea`);
4. the code and tests;
5. the notebook and this file.

No E3r data exists.

- **`check_s14.py`** is the scratch check, rebuilt in `check_s13.py`'s form: recomputed strings must appear in the
  text, claims are re-asserted, and every numeric token is accounted for. It gives 50 recomputed numbers, 132
  tokens, 0 failures. Three planted errors were each caught before it was committed.
- **The threshold grid was Dace's decision.** The request said "values as the design doc recommends", but the
  design doc named the knob without values. Asked, Dace chose "0.2-1.8e-6, x3 steps". That option's label and its
  description disagreed (the description listed {0.2/3, 0.2, 0.6, 1.8, 5.4} x 1e-6); **the amendment follows the
  description, 0.6e-6 x 3^j, j = -2..2**. If the three-point label was meant, a note before any E3r run can
  narrow it.
- **Rule (e) was applied from the estimate.** `bench/gn/e3r_estimate.py` was written before the amendment and is
  quoted by it; the amendment commit precedes the script's commit, like `check_s13` before. With (ii) on both
  scenes, bicycle's upper end is 13.0 h, above Kaggle's 12 h, so (ii) runs on train only. A test asserts the
  amendment's numbers against the script.
- **The GN code was generalized, not copied.**
  - `gn_metric`'s packed helpers read the dimension from the width.
  - `diagnostics._x3` reads the coefficient count, and `update_centroids` its `d`.
  - `e2b.floored_metric` divides by `d`.
  - `gn_vq` takes an optional `quantizer`; None is gsplat's, and every earlier caller passes None.

  At 15 the arithmetic is identical. Every earlier test, the E0-E3q dry runs, `check_chunked_distance` (E2c's path)
  and writer parity pass unchanged, and the notebooks rebuild byte-identical.
- **Why run C3DGS's own `vq_features` first and inject after it:** the random streams stay as in its own run, and
  its codebook is the warm start (Amendment 14 b). **Building E3r showed this pairs nothing across runs:**
  `compress.py` seeds nothing, and torch's default seed differs per process. Hence note f: every run is seeded
  with 0 as `safe_state` seeds. The CPU stand-in then gives identical output across processes, and identical
  output with and without the hooks.
- **The hooks never call `get_features`.** Its `FakeQuantize` observers update on each call, so an extra call
  would change C3DGS's quantizer. The hooks read masks, parameters and quantizer buffers only; a test counts the
  calls.
- **An injection that fails is an error, never C3DGS's own codebook passed off as an injected one.** If the hooks
  cannot install, or the codebook is never injected, the wrapper marks the run an error.
- **The final GN-VQ runs inside the injected C3DGS process** (the metric rows loaded from the harness's cache, by
  the run's own quantized set), not in the harness with the result replayed. The keep threshold reads a
  sensitivity computed with GPU atomics, so the injected run's set may differ from the probe's; running inside
  makes it always right, and the difference is recorded.
- **The two trace shares (16 x 16 and 15 x 15) are equal by construction.** Per band, the sum of squared real SH
  basis values is `(2l + 1) / 4 pi` for any direction (the addition theorem). So `tr(M16_i) = (16 / 15)
  tr(M15_i)` for every splat, and the shares, a ratio, agree. This is known before any data; reporting both is
  then a check. It also means the floor's per-coefficient size, `tr / d`, is the same under both metrics. The dry
  run shows both at 0.256.
- **`gn_vq`'s top-64 shortlist diagnostic is capped at K** in `e3r.run_gn_vq`. It is a diagnostic only; at the
  real K (4,096) it is unchanged.
- **The C3DGS quantizer's `step`** is the AC scale, for `gn_vq`'s log line. Both scales are recorded.
- **The build is a notebook step before the jobs,** because the two jobs share one Python environment and two
  concurrent pip builds could collide. The jobs read its record; a missing record is recorded, not fatal.
- **The GN caches live in `/tmp`** (up to 3.3 GB each on bicycle, recomputable in about 44 s); the probe records,
  which cannot be recomputed without rerunning the probe, live in `gn3r_work/`. The decoded `.ply` files are
  written and deleted one at a time.
- **The dry run shrinks K to the stand-in** (8-64, default 16); every other constant is the job's.

**The memory check and Amendment 14 g** (asked for "before you push"; the request arrived after the push of
`290e62f5`, so g follows the code it constrains; nothing had run):
- **Computed, not estimated.** C3DGS's per-splat allocations are listed from its source with line references. The
  binning buffers depend on the scene, so the tile instances were counted by re-implementing the rasterizer's own
  formulas on the pinned checkpoints, fetched locally (386.6 s for bicycle, 68.5 s for train). A unit test pins
  the formula on a splat whose footprint is known by hand.
- **The accounting is tied to E3q's measured train peak, and the gap is reported, not hidden.** It explains 89.4%.
  The rest, 0.482 GB, is carried to bicycle per splat as the upper end.
- **Bicycle is restricted, by Dace's rule.** Its C3DGS sensitivity pass needs 11.80-14.68 GB even with images on
  the CPU, and 14.16-17.05 GB with them on the GPU, before the CUDA contexts. No method-neutral mitigation touches
  C3DGS's own allocations while its source stays unedited, so the rule ("if none is enough, restrict that step to
  train") applied. Bicycle keeps what fits and measures something the arm needs: the 16 x 16 GN pass at 6.13M.
- **The one-device-copy layout was a real fix, not only a margin.** As coded, the floor's float64 trace alone was
  a 6.67 GB transient at bicycle's size. `metric_store` (E3p's, tested bit-identical) floors slice by slice, and a
  new CPU test pins E3r's path at 16.
- **The splats needing the metric are bounded only by the model.** Every train splat touches a tile, yet C3DGS
  pruned 115,907 of them (E3q), so pruning comes from zero blending weight, not from geometry. The checkpoint
  alone cannot bound the colour-quantized set any tighter, and the check uses the whole model.

**Amendment 14 h, the pruned-splat trace count (2026-09-30, before any E3r run).** Commits: the note `e1e0309e`,
then the code `8d3390c9`. No E3r data existed: no `kaggle/gn_e3r/`, no `gn3r` file in the repo, no E3r bundle in
`~/Downloads`.
- **Why.** C3DGS prunes on zero colour sensitivity. With `clamp_color=False`, DC's gradient is the basis constant
  times the sum of the blending weights, so C3DGS prunes exactly the splats that INRIA's rasterizer gives zero
  weight in every train view. gsplat's GN pass gives the same splats `tr(M) = 0`. The count therefore measures
  whether the two rasterizers agree on which splats are seen at all: the first measurement touching the design
  doc's item 9.2, and only visibility, not render parity.
- **The order check, before any code:**
  - **The prune mask** is C3DGS's `color_importance_n > prune_threshold` over the model as `load_ply` built it
    (`kaggle/e3r_hooks.py:108-110`). `Scene` loads the `.ply` through `GaussianModel.load` ->
    `load_ply` (C3DGS `scene/gaussian_model.py:346-353`, `:355-440`), which builds every tensor from the vertex
    arrays in file order, and `calc_importance` does not reorder.
  - **The `.ply` C3DGS reads is the pinned member,** hard-linked into its model directory (`kaggle/e3q_c3dgs.py:197-205`).
  - **The harness reads the same file in vertex order** (`kaggle/e3p_inria.py:348`, `np.fromfile` then slices).
    `build_runner` assigns those tensors unchanged (`kaggle/gn_e3p_scene.py:286`), and `GaussianScene.put` keeps
    the first component's dict as it is (`gsplat/scene/components/gaussian_scene.py:47-48`).
  - **`compute_gn` runs on those runner tensors** (`kaggle/gn_e3r_scene.py:486, 504`).

  So the mask's index and M's row are the same vertex: no crop, no reorder, no remap.
- **Exact zero on the float32 trace.** Every diagonal entry of `M16_i` is `sum_v s_iv y_k^2 >= 0`, so the trace
  is zero exactly when every entry is. A tolerance would mix in splats that are merely faint.
- **The two limits the note adds**, both beyond the request's text:
  - C3DGS's sensitivity pass renders its **int8-fake-quantized opacity and scales** (`compress.py`
    `calc_importance`), not the stored checkpoint that gsplat's GN pass renders. The two rasterizers therefore see
    slightly different geometry.
  - gsplat's per-view weight `s_iv` is a **16-probe Hutchinson estimate**. It is zero whenever every weight is
    zero, but a zero trace can in principle also come from a cancellation across all 16 probes, or from float32
    underflow of tiny weights.
- **The probe's mask, not the injected run's** (Amendment 14 f: atomics may separate them). It is computed from
  the host copy of the metric in the harness phase, after the full-view GN pass, as its own `Steps` record, with
  errors caught. It is never a CSV column, so `assert_e3r_csv` and the header are unchanged, and a test asserts
  that. `pruned_trace_record` is a pure helper, so pytest covers `ok`, `not_applicable` and `not_computed`.

### E3r results, section 15 and check_s15 (2026-09-30)

The work went in this order:
1. the bundle, data only (`9c28cc89`);
2. Dace's readings checked against the files, and the geometry diagnosis, both read-only and reported in chat;
3. FINDINGS section 15, docs only (`2eb091f9`);
4. `bench/gn/check_s15.py` and its test (`5fda2ea7`);
5. this file.

- **The bundle is committed exactly as downloaded.** `~/Downloads/E3r_bundle.zip` was the only E3r bundle there (no
  `(1)` copy): 61,230 bytes, SHA-1 `e108184f480479a475e31feca10220cf5a2e8c57`. It was unpacked into `kaggle/gn_e3r/`
  with its arcname `gn3r/` kept (17 files).
  - Each file was checked byte for byte against its zip entry, on disk and as a staged blob.
  - The 15 JSONs match exactly. The 2 CSVs carry the writer's CRLF, which `autocrlf` normalizes, so they were compared
    CR-insensitively, as with E3p's and E3q's bundles.
  - The zip stayed in `~/Downloads`, so nothing needed ignoring.
- **Dace's readings (a-g) all held against the files.** Precision the files added, carried into section 15:
  - the 16/15 trace ratio holds to about 8e-9 (float32 sums), not exactly; the two shares differ by 4.4e-11;
  - at save, the fine-tuned run's zero points moved too (DC -81 to -60, AC -4 to -25), and its kept rows moved by up
    to 1.1345;
  - every GN-VQ run was still falling when it stopped at 20 iterations: last relative drops 1.50e-3 to 2.93e-3;
  - bicycle's 594.7 s: the estimate does include the download (E3p's 256.8 s). The excess is a slower download and
    runner, plus two steps it did not count (the cache writes, the member re-check) and 15.4 s outside any step.
- **The geometry SHA-1 diagnosis: (ii), nondeterminism on the GPU, not the injection.** Read from the code, not run.
  C3DGS's source was read at `2a234af5` from a scratch clone outside the repo (session `d4632a74`'s scratchpad).
  - **What the SHA-1 hashes** (`kaggle/e3r_hooks.py:150-160`): the raw bytes of `_gaussian_indices`, `_rotation` and
    `_scaling`, concatenated, as C3DGS's `compress_covariance` returns. That is after `set_gaussian_indexed`
    (C3DGS `compression/vq.py:233-237`), before fine-tuning (`compress.py:178-188` against `:207-221`) and before
    `save_npz`'s Morton sort.
  - **C3DGS's VQ draws from global streams** at `vq.py:27` (`kaiming_uniform_`, CPU), `:35` (`rand_like`, CUDA) and
    `:98` (`randint`, CPU).
  - **Between the colour VQ's return (`vq.py:116`) and the geometry VQ (`:210`), nothing draws:**
    - C3DGS itself: `:108-116`, `:187-192` (`set_color_indexed` only wraps parameters), `:200-206`;
    - the hooks: `e3r_hooks.py:137-148` and `:130-134` only read state;
    - the injection (`:195-239`): GN-VQ, the table quantizer, `torch.load`. The lifted check uses a private generator
      (`bench/gn/diagnostics.py:442-443`), and a grep of every module on the path finds no call without `generator=`;
    - the wrapper seeds after installing the hooks (`kaggle/e3q_c3dgs_run.py:227-243`); its float64 check is private
      (`:165-166`) and runs after the geometry VQ.
  - **The data agrees.** The three K = 4,096 runs have equal draw counts (803,076 colour splats; a geometry batch of
    281,237 in each). The two injected runs run identical code up to the hash, and their SHA-1s still differ. And
    C3DGS's own colour codebook already differs from a bit-identical input (`features_equal`), before any hook computes
    anything.
  - **Not separable from the files:** `torch_scatter`'s atomic sums in the codebook update (`vq.py:40-52`) against the
    sensitivity backward's atomics. The importance values are not recorded.
- **What went into section 15, beyond the request's outline:**
  - train's GN pass against the memory check (1.65 GB measured, 1.41 GB predicted), post hoc; the check scaled
    bicycle's peak by the splat count;
  - C3DGS's peak (4.71-4.74 GB) against E3q's 4.55 GB, post hoc;
  - the injected runs' warm-start objectives, which differ under the same metric, as further evidence that the warm
    starts differ;
  - the statement that only the three K = 4,096 default-threshold runs are shape-paired, so "all 10 SHA-1s differ" is
    not read as evidence for the other seven.
- **Dace's four edits to the draft, before commit:**
  1. The summary's "That is not GN-VQ's effect" became "It cannot be read as GN-VQ's effect". The files show the
     confound, not the absence of an effect.
  2. The zero-trace bullet became post hoc and gained train's figure (102,318 of 1,026,508, 9.97%). A sentence was
     added on why it does not contradict Amendment 14 g's tile count (6,131,774 of 6,131,954): touching a tile is not a
     non-zero blending weight. Without that sentence a reader could take the two counts as inconsistent.
  3. The C3DGS-peak comparison says E3q's run was also unseeded and in another session, and that the files do not
     attribute the difference. The hooks are not the only difference between the runs.
  4. "The two injected runs execute identical code" became "identical code up to the point the SHA-1 is taken
     (fine-tuning comes after it)". The fine-tuned run's code does differ, but only after the hash.
- **`check_s15.py`** is built in `check_s14.py`'s form: 142 recomputed numbers, 406 numeric tokens, 0 failures.
  - It also re-reads this repository's cited lines (the hooks, the wrapper, `diagnostics.py`), so a moved line breaks
    it. It greps the GN modules for a global draw.
  - C3DGS's line numbers are listed constants, because its source is not in the repo.
  - Three planted errors were each caught before commit: a baseline byte count, the bicycle zero-trace percentage
    (post hoc), and `gnvq_k4096`'s geometry SHA-1.
  - pytest: 118 passed.

### Related work, paper direction and E4 decisions (2026-10-01)

Docs only: no code, rule or result. Commits: `04577841` (the related-work notes), `7a954b0d` (the E4 design), then this
flush.

1. **Overlap found.** Two preprints overlap GN-VQ:
   - arXiv **2609.28997** ("OGC", K. Pietroszek, 24 Sep 2026; code `github.com/moholo-founder/ogc-3dgs` at
     `49ccae72`, PolyForm Noncommercial 1.0.0);
   - arXiv **2609.15735** (T. T. Do, P. A. Chou, G. Cheung, 14 Sep 2026).

   Details, with page and file:line for every item, are in `kaggle/RELATED_WORK_OGC.md` (`04577841`). The equivalence
   check found that our `M_i` equals their S2 observation Gram in expectation: the 16-probe Rademacher estimate is
   unbiased for sum_p w_ip^2. The PDFs and the clone stay outside the repository.
2. **Paper direction (Dace's decision).**
   - A pre-registered replication and extension, journal first.
   - Headline: the observation metric's failure on test views, with the cross-validated floor as the fix.
   - The venue is decided after reproducing OGC.
   - **E3a** (gsplat PNG on the 13 INRIA scenes) is **deferred**.
3. **E4: the C3DGS arm, as designed in `kaggle/E4_DESIGN.md` (`7a954b0d`).** The decisions below are final and
   **supersede the design doc's recommendations where they differ.**
   - **a. Co-primary; both must pass:**
     - D1 = `rho_cv` minus ρ = 0;
     - D2 = `rho_cv` minus OGC.

     Both on protocol-ii test-view PSNR, at K = 4,096, the default threshold and no fine-tuning; paired within a
     forked C3DGS process; per-scene mean of 3 processes.
   - **b. The bar, for each difference:**
     - the mean over scenes > 0;
     - positive on at least ceil(0.7 n) scenes (5 of 7);
     - the mean > 2 x SE_noise, where SE_noise = (the pooled within-scene SD of the difference across processes) /
       sqrt(3 n).

     If `rho_cv` = 0 on a scene, D1 there is 0, which does not count as positive.
   - **c. Rows** (one forked process each):
     1. C3DGS's own VQ;
     2. OGC's `vq.gram_kmeans` on our 16 x 16 metric with its defaults (`lam` 1e-3, 15 iterations, its own init);
     3. GN-VQ at ρ = 0;
     4. the scalar tr(M) weighting;
     5. GN-VQ at `rho_cv`, chosen once per scene from a probe run.
   - **d. Scenes and failures:**
     - the INRIA checkpoints of bonsai, counter, kitchen, room, truck, drjohnson and playroom. Disclose that G2c used
       the first five's test views, with this project's own checkpoints;
     - a run out of memory is retried with the images on the CPU; if it still runs out, the scene is dropped before
       any result and n shrinks;
     - a header read (camera count, image sizes, splat count only) is **not touching**; the rule is written before
       the read.
   - **e. Secondaries:**
     - fine-tuning on all 3 processes for C3DGS's own row, OGC and `rho_cv` (OGC minus C3DGS, against the noise
       SE);
     - Gram against scalar;
     - per-array bytes and the index entropy;
     - the threshold-sweep BD in a later session.
   - **f. E4p, a pilot on train first:**
     - the fork end to end, 3 processes, with fine-tuning;
     - OGC's full pipeline against their published train row;
     - the exact S2 Gram against our 16-probe `M` (relative error).

     E4p may only raise the number of repeats or fix bugs.
   - **g. Order:**
     1. Amendment 15 alone (docs);
     2. Deep Blending's header read and a dated note;
     3. E4p code, tests and dry run;
     4. the E4p run and its findings;
     5. E4.

     Kaggle titles: **"E4p C3DGS fork pilot"** and **"E4 C3DGS gate"**.
- **Where the doc's recommendations changed:**
  - its single primary (R5 − R3) became the co-primary D1 and D2;
  - its "pooled mean above C3DGS's own spread" became the 2 x SE_noise rule;
  - fine-tuning moved from one process per scene to all 3 processes for three rows;
  - its scenes-that-do-not-fit options became "retry on the CPU, else drop before results".

  Not stated here, so the doc's recommendations stand as inputs to Amendment 15, not as decisions:
  - the OGC context rows (512 entries; `lam` 1e-6);
  - the arc protocol (left out);
  - R2's statistic (our M16);
  - the ridge-to-mean variant (left out);
  - the licence handling (fetch and import at run time, never vendor).

  **Settled since, in Amendment 15** (below): the arc protocol and the ridge-to-mean variant are out, the licence
  handling and R2's statistic are decided, and of the context rows only `lam` 1e-6 runs.

**Amendment 15 (`573142ac`, 2026-10-01): decisions.** Docs only. Amendment 15 pre-registers E4p and E4 from the
decisions above; nothing of E4 exists beyond it. Dace checked a first draft, asked for edits, then approved it with one
more addition.

- **Dace's decisions (2026-10-01), recorded as decisions, not inputs:**
  - no 90-degree arc protocol in E4;
  - no ridge-toward-the-mean variant of GN-VQ;
  - OGC's code is fetched at run time from a clone pinned at `49ccae72`, imported from there, and never copied into
    the repository or a bundle (PolyForm Noncommercial; noncommercial academic research);
  - OGC's row runs on our 16 x 16 metric, not on their `A_i`;
  - `rho_cv` is chosen once per scene from a separate probe run.
- **The calls made on the draft:**
  - **OGC's settings are their C3DGS host's call** (`hosts/c3dgs_run.py:61`): `iters=15` (`--lloyd_iters`),
    `device="cuda"`, `chunk=100000`. `lam` 1e-3 and `seed` 0 are the function's own defaults. The function's other
    defaults differ (`iters=20`, `device="mps"`, `chunk=150000`, `vq.py:17`), so "its defaults, 15 iterations" was
    read as the host's call. Checked in the scratch clone at `49ccae72`.
  - **Table 19 is E4p's check of OGC's code.** OGC publishes no per-scene train row for its full pipeline: only
    dataset means (Table 4 for Mip-NeRF 360; Table 6 for Tanks & Temples, the mean of train and truck, and truck is a
    gate scene). Its C3DGS host's per-scene Table 12 is Mip-NeRF 360 only. Table 19 (p. 22, uniform degree reduction,
    `run_exps.py` stage `core`) is the only per-scene train row. The replication of their VQ claim is E4's
    pre-fine-tuning `ogc` minus `c3dgs`, not E4p.
  - **Row 2b `ogc_lam1e6`**, report only: row 2 with `lam` 1e-6, the paper's stated value, because which ridge
    produced their tables is unknown (`kaggle/RELATED_WORK_OGC.md`, open question 1). No 512-entry row.
  - **Two pre-fine-tuning secondaries**, each with its `SE_noise`: `ogc` minus `c3dgs` (the replication of OGC's
    +0.49 dB host gain) and `gnvq_cv` minus `c3dgs`; also `ogc_lam1e6` minus `ogc`. **A correction to the request's
    "on new scenes":** bonsai, counter, kitchen and room are among the 9 scenes of OGC's Table 12, on the same INRIA
    checkpoints; only truck, drjohnson and playroom are new to that claim. The amendment says so.
  - **At least 5 scenes:** with n < 5, E4 is `incomplete`, never `pass`.
  - **Failure scope:** only a failure that loses a primary row (rows 2, 3 and 5, measured with protocol ii) reruns
    its process once, whole, with the same seed, and then makes E4 `incomplete`. A secondary failure (fine-tuning,
    row 1, row 4, row 2b, bytes, C3DGS's own evaluation) is recorded, not rerun, and changes no verdict. Row 1 is on
    the secondary list because it enters no primary difference.
  - **The probe run's evaluations are deferred** until the first process's colour steps and saves are done, so a
    memory drop precedes every result. The probe is then evaluated from its decoded `.npz` (C3DGS's evaluation of the
    loaded `.npz`, and protocol ii), unlike E3r's in-memory evaluation of its probe; context only. **A consequence for
    the code:** `compress.py` evaluates in memory straight after its save, so the wrapper has to stop the probe at
    its save and evaluate later.
  - **Every row of a process is saved before any is evaluated** (b.4). The first draft evaluated row 1 inside C3DGS's
    own flow first, which contradicted the deferral.
  - **E4 may span several Kaggle sessions.** Scenes are assigned to sessions in a dated note before any E4 run;
    a scene's probe run, harness phase and 3 processes run in one session.
- **Choices in the draft that Dace let stand:**
  - processes seeded 0, 1 and 2, and the probe seeded 0;
  - if `rho_cv` = 0, row 5 is row 3 and is not run again;
  - `SD_pool` is the root mean of the per-scene variances, and a scene where D1 is 0 by rule enters with 0 (the
    correct SE of the mean when some scene means are fixed zeros);
  - 9-decimal rounding and the `incomplete` verdict, as in G2c;
  - the threshold sweep's details (one process per point seeded 0, rows 1-5, `rho_cv` reused, the domain-scaled
    fit);
  - the seven scenes' archive pins go in note i with the header read;
  - the number of distinct colour indices is recorded with the index entropy;
  - the Gram relative error's definition in f.

### Notes i and ii, and the E4p build (2026-10-01)

Order, each pushed fast-forward after the ancestor check: `573142ac` (Amendment 15), `8b9221d3` (HANDOFF decisions),
`85b43cff` (note i), `15f263a7` (note i's scripts), `fcd1914f` (note ii), then E4p's code, tests, notebook and this
file. No E4p or E4 data exists.

- **Note i's header read stayed inside Amendment 15 d's rule:** the archive's zip directory (matching E3p's pins),
  then for drjohnson and playroom only their `cameras.json` (count and sizes kept, the file deleted) and their `.ply`
  inflated one byte at a time up to `end_header`; 16 HTTP requests. Every pin's size equals E3_SCOUTING's.
  `cfg_args` was not read, so Deep Blending's loaded size is taken as the `cameras.json` size (both under 1,600 wide).
- **Note i's feasibility reproduces the design's table** except bonsai's and counter's colour-step columns, 0.01 GB lower:
  the design gives OGC's chunk as 1.76 GB without its unrounded value. drjohnson is expected to need the CPU retry.
- **Note i's scripts were committed afterwards** at Dace's request (`15f263a7`), unchanged but for a two-line header;
  re-run, the two offline ones regenerate their JSONs byte-identical and the network one re-reads equal fields.
- **Note ii (Dace's design, with two additions of Dace's):** the centre's conditioning, and item e covering note ii a's
  render cost. The draft's references to the amendment's sections were disambiguated from the note's own items.
- **Dace's two conditions for the build, both implemented and tested:**
  1. rows are installed only into a restore of the copy taken when `compress_gaussians` returns. The fork hashes each
     row's installed state just before its save (`e4p.state_sha1`), and
     `test_e4p_fork_installs_rows_into_the_pre_save_copy` shows each hash equals the same row installed into a deep
     copy of the untouched model, in pre-sort order (and that row 1's saved state differs);
  2. OGC's dependencies only into an isolated `--target` (`e4p_ogc.plan_deps`): pip resolves the missing ones against
     the session with `--dry-run --report` first; any replacement of a session package installs nothing and skips
     Table 19 with the reason; otherwise `--no-deps --target` of exactly the report's distributions, and a target that
     would shadow a session module is not used. Never the session's site-packages (a test and dry-run stage 5f).
- **How the fork reaches C3DGS without editing it:** `compress.py` evaluates through its module-global
  `render_and_eval`, looked up at call time (`compress.py:242`), after its save (`:231`), and `scene` and the parameters
  are `run_vq`'s locals. The save hook reads them from `run_vq`'s frame and replaces that global in `run_vq`'s
  globals; `join_features`, called through `compression.vq`'s globals (`vq.py:188`), is wrapped to capture its exact
  inputs. The probe's evaluation from its `.npz` replaces `scene.Scene` with a subclass before `compress.py` imports it
  (C3DGS's own `Scene` and `load_npz`, then `render_and_eval`, then a `Stop` the wrapper records as a success).
- **Choices the request left open:**
  - job ogc **recomputes our `M`** rather than reading job fork's cache: independent of the other GPU's timing and of
    its failures, about 65 s; whether job fork's cache is bit-identical is then reported (a free check of the GN pass's
    reproducibility on the GPU);
  - E3r's harness phase is **reused unchanged** (its CV rows in their own CSV with E3r's columns), with the colour
    share, calibration and pruned-trace count switched off;
  - per-step host RSS through `Steps` subclassing E3q's with a sampler (`psutil`, process and children, 0.25 s), and
    per-row costs inside the fork; the wrapper folds the hooks' per-row GPU-peak resets into the process's peak;
  - the probe's own measurements are a `probe` row (context, `reason` says so);
  - a primary row's failed protocol ii (job side) counts as a primary loss; `results_exist` for the drop rule is any
    row evaluated in the scene.
- **The CPU stand-in now has C3DGS's shape** (`run_vq` with its locals, the global `render_and_eval`, `finetune.py`
  drawing cameras with Python's `random`, `Scene`, `load_npz`, `training_setup`). E3r's tests and dry run pass
  unchanged; its saved arrays are byte-identical (the hooks test compares them).
- **Two checks needed fixing, neither touching what they check:** `test_e3p_pins_and_amendment_12` read every pin row in
  `PREREG_GN.md`, so note i's 21 pins (since `85b43cff`) broke it; it now reads Amendment 12's section only.
  `check_s15.py` re-read the wrapper's cited lines from the working tree; E4p's flags moved them, so it now reads the
  cited lines at `2eb091f9` (section 15's commit; the cited files are identical at E3r's `b27e1421`).
- **Checked:** pytest 130 passed; the E4p dry run (every stage, OGC's real clone, `gram_kmeans` and
  `plugin.observation_gram` on the CPU); E3q's and E3r's dry runs; E0-E3r notebooks rebuild byte-identical.

### E4p results check and the E4q pivot (2026-10-02)

Docs only (this flush). No FINDINGS section, amendment or code changed in this session after the bundle commit.

1. **The E4p bundle is committed data only** (`60c4839b`): `~/Downloads/E4p_bundle.zip`, the only copy (no "(1)"), 298,965
   bytes, SHA-1 `7641a3cdc980e08a2b80cfa726bad68805a9af5a`; 11 files under `kaggle/gn_e4p/gn4p/`, each byte-checked against
   its zip entry on disk and as a staged blob (CSVs CR-insensitively); pytest 130 passed before the commit. **Dace's
   readings were checked against the files in chat** (Claude Code's confirmation report, with three read-only
   diagnoses: the fine-tuned OGC row's smaller `features_rest`, OGC's GPU peak and the gate scenes' feasibility, and
   every difference between the GN-VQ rows and OGC's row). None of it is written up yet; FINDINGS section 16 is next.
2. **Decisions (Dace, via chat):**
   - **a. E4 will be withdrawn before any E4 data**, by Amendment 16 (not yet drafted). The reasons, to be stated there,
     from train (a development scene):
     - D1 is about 0 on the standard test views;
     - D2 compares unequal effective codebooks at equal K: OGC reseeds empty clusters (`vq.py:74-84` at `49ccae72`),
       while GN-VQ keeps the empty ones of C3DGS's warm start. So equal-K PSNR is the wrong primary.
   - **b. Next: E4q**, exploratory, **development scenes only** (train; treehill if it fits after a header read under
     Amendment 15 d's rule). Its contents, to be pre-registered in Amendment 16:
     - a dissection ladder from the frozen GN-VQ toward OGC, one factor at a time: reseed empty clusters; init in
       proportion to tr(G); clip per part (DC, AC) or none; ridge toward the cluster mean in place of the floor;
       iterations 15 and 50; the final int8 assignment off;
     - OGC's `lam` chosen by held-out-train-view cross-validation over {1e-6 .. 1};
     - an equal-rate comparison by the colour-threshold sweep (BD);
     - note ii's measures, plus fidelity as the PSNR of the pooled MSE, the quantizer state at every save, each table's
       range against its int8 grid, and the codewords used per row.

     The new gate hypothesis is written only after E4q's findings. **Train and treehill can never be gate scenes.**
   - **c. The global clip is not patched into the frozen method.** `gn_vq.py:179` clips to one min / max over all 48
     values, DC included, so in C3DGS's layout the AC bound is effectively the DC maximum. A per-part clip is a ladder
     variant in E4q, not a bug fix.
   - **d. Engineering:** fix the reserved-memory recording bug (the wrapper folds the hooks' per-row resets into the
     allocated peak but not the reserved one); OGC's chunk is 25,000 for any gate run, and E4q checks on train that the
     labels equal those at chunk 100,000 (or reports how many differ).
   - **e. Rule (Dace): pytest before every commit, docs-only commits included.**

### Section 16, check_s16 and Amendment 16 (2026-10-02)

Order, each with pytest first (131 passed) and pushed fast-forward after the ancestor check: `75c53e09` (FINDINGS section
16, its summary paragraph and Sources entry; docs only), `82d70578` (`bench/gn/check_s16.py` and its pytest hook),
`1f0b7e15` (Amendment 16, alone), then this flush.

- **Section 16 was written from the bundle, not from the chat readings.** Every number was recomputed from
  `kaggle/gn_e4p/gn4p/`'s CSV and metas; the summary's precomputed fields are only cross-checked (to 1e-12) by the checker.
- **Corrections caught before Dace saw the drafts:**
  1. **The uncompressed row is not E3p's and E3r's in every digit.** E4p's CSV holds 21.293174241718493, E3p's and
     E3r's 21.293174743652344 (SSIM and LPIPS differ by 1.8e-8). The first draft said "equal in every digit"; the section
     gives the differences instead.
  2. **9,114.3 s was 9,114.4 s** (setup plus the fork job's queue time): check_s16 caught it.
  3. **Treehill's pre-phase in the Amendment 16 draft** was first written as 1,707-5,385 s without running the script;
     the script gives 1,794-5,522 s, and that went in.
  4. **Every test camera's angle** to its nearest training camera was added to section 16; the first draft gave only the
     range and terciles.
- **Found in the files and written into section 16, beyond the request's outline:**
  - the probe-evaluation run's `ok` is false by `kaggle/e3q_c3dgs.py:247`'s definition (no `.npz` or `results.json` in an
    evaluation-only run), not a failure;
  - OGC's three colour arrays have the same compressed sizes in all three processes, and their index entropies agree in
    every digit: consistent with identical inputs and OGC's own seeded generator (post hoc; not compared byte for byte);
  - the fine-tuned rows are farther from the uncompressed model in fidelity (28.16-29.71 dB) than the unfine-tuned
    (32.83-37.25 dB) while higher in protocol ii (post hoc);
  - OGC's peak decomposes as 4 chunk x K float32 buffers plus inputs from `vq.py:47-49`, within 7.1 MB of the measured
    rise; note i's 1.76 GB counted one buffer.
- **check_s16** is in check_s15's form: 200 recomputed numbers, 724 numeric tokens, 0 failures. It re-reads 11 cited
  lines of this repository at `24950320` (the commit E4p ran at), lists OGC's and C3DGS's line numbers as constants, and
  asserts that "E4p notebook"'s pre-run estimate passage still says what section 16 quotes, so editing that passage
  breaks pytest. Three planted errors were each caught: D2's `SE_noise` (a number), the `ogc` / `gnvq_cv` codebook ratio
  (post hoc), process 1's geometry SHA-1 (a hash). An audit for tokens matched only as substrings found two
  (`lpips==0.1.4`'s 0.1 and OGC's literal 2.0) and closed both.
- **Amendment 16: Dace's two changes to the draft:**
  - **`lad_all`,** every OGC choice at once in GN-VQ's code. It validates the ladder: `lad_all` minus `ogc` is the
    residual the listed factors do not explain (implementation arithmetic). It is reported with the labels that agree
    between the two, and it is excluded from the best-ladder selection.
  - **Treehill's condition:** train only if treehill does not fit even with images on the CPU, or cannot be fetched
    through E3p's download path; the note checks the path and records why.
- **Amendment 16: choices made in the draft that Dace let stand:**
  - `lad_all` ends with one exact assignment against the float codebook (OGC's `vq.py:87`), so it follows OGC's
    sequence (15 times assign, update, reseed, then assign); `lad_no_final_int8` keeps the draft's definition (no final
    assignment: the last iteration's labels). The two differ on purpose; `lad_all` is about OGC's sequence, the single
    row about switching off the int8 assignment;
  - `lad_ridge_mean` replaces both the floor and the eps ridge (toward zero) by OGC's ridge toward the cluster mean at
    `lam` 1e-3, and counts as two changes in the tie-break; ties then go to the ladder's order;
  - `lad_init_tr` keeps the clip range of C3DGS's codebook, so only the start changes;
  - the threshold sweep runs on train only; `rho_cv` is selected again on train and compared with E4p's 1e-2;
  - OGC's `lam` cross-validation scores each codebook after C3DGS's int8 table quantizer, as the `rho` one does; ties go
    to the smaller `lam`; `ogc_lamcv` is `ogc` when `lam_cv` = 1e-3;
  - C3DGS's own evaluation of every row is kept (dropping it saves about 2.4 ks on train, e's table);
  - the second default-point process is seeded 1, and with two processes `SE_noise` has 1 degree of freedom;
  - note ii's a, b, c and e apply (d was E4's power check);
  - e's estimate comes from a script to be committed with E4q's code as `bench/gn/e4q_estimate.py`.

### Note i and the E4q build (2026-10-02)

Order, pytest before each commit, each pushed fast-forward after the ancestor check: `de49bd24` (Amendment 16 note i,
alone), `e418fd75` (its scripts and outputs), `8293223f` (GN-VQ's ladder options, `bench/gn/e4q.py`, the estimate
script), `9db4cf8b` (the hooks, the job, tests), `058b12c5` (the dry run, the builder and the notebook), then this flush.
No E4q data exists.

- **Note i read counts and sizes only** (10 requests to INRIA's archive; E3p's six pins and note i's 21 still match).
  - **Treehill's `cameras.json` records the full 5068 x 3326, not the loaded size,** which INRIA's loader takes from
    `cfg_args` (outside the header-read rule). The feasibility assumes `images_4` at `-r 1`, as bicycle's pinned
    `cfg_args` gives, at ceil(full / 4) = 1267 x 832, with `images_2` as a sensitivity. The job checks treehill's
    `cfg_args` and its first image's header against 1267 x 832 before any C3DGS run and does not start treehill
    otherwise: the note's reading of Amendment 16 b.4 (a fit not shown), not a new rule.
  - **The download path** was checked from the code (`ensure_data` to run 4's `download_scene`, `SCENE_META`,
    `MIPNERF360_ZIPS`, `mcmc.sh`'s factor 4) and against `360_extra_scenes.zip`'s central directory (286 members, sizes
    equal to `SCENE_META`'s).
  - **Feasibility:** CPU upper end 14.39 GB, GPU upper end 16.42 GB (x 1.14): treehill runs, its images on the CPU.
- **The build's choices:**
  - **E4p's hooks generalized, not copied:** a row list (`fork_rows`), the quantizer state at every save (in `_check`),
    the reserved peak folded per row (Amendment 16 c, also in the wrapper), and `install` choosing `E4qHooks` when the
    fork config says `"e4q": true`. E4p's behaviour is unchanged apart from the extra records (its dry run passes).
  - **A bug found by E4q's dry run and fixed:** E4p's per-row check reshaped the kept rows with `-1`, which fails when no
    splat keeps its own colour (the stand-in at j = +2). Train kept 9,058 at j = +2 in E3r, so E4p never met it; the
    reshape now uses the table's width.
  - **GN-VQ's options are opt-in arguments of `gn_vq`** with the frozen defaults; a test shows the defaults and the
    frozen options given explicitly are bit-identical, and E2c's chunked-distance parity, writer parity and every
    earlier test pass. `ridge_mean` is a new `update_centroids` variant (`UPDATE_VARIANTS`; E0's `REFINE_VARIANTS`
    unchanged).
  - **OGC's draw is computed as their code computes it** (the einsum of the unpacked float32 metric, the same generator),
    so `lad_init_tr` and `lad_all` start where OGC starts.
  - **`lad_all` checked against OGC's released `gram_kmeans`:** with OGC's arithmetic swapped in (`gn_vq`'s `assign_fn` /
    `update_fn` and the reseed's distance), labels and codebook are bit-identical on a case with 4 reseedings and 5
    zero-trace splats (`test_e4q_lad_all_with_ogcs_arithmetic_reproduces_their_gram_kmeans`, needs `GN_OGC_SRC`; the dry
    run always runs it with the real clone). So the listed factors account for the whole algorithm, and `lad_all` minus
    `ogc` measures the arithmetic alone. With GN-VQ's own arithmetic, 388 of 400 labels agree on that case. The
    OGC-arithmetic functions are re-expressed in the test file only; nothing of OGC's is copied.
  - **`lam_cv` lives in E4q's job,** not in E3r's harness (unchanged): it loads the even-view metric from the harness's
    cache by its recorded key and reuses E3r's `colour_dmse` and table quantizer.
  - **Treehill's pins live in `gn_e4q_scene.INRIA_PINS`** (a test checks them against note i's `header_read.json`);
    E3p's `MEMBERS` and `N_SPLATS` are untouched (a test pins them). `gn_e4p_scene.get_runner` takes the splat count
    from the context.
  - **Attempts:** `e4q.next_action`: the CPU retry, the drop, otherwise done (no primary row, no rerun).
  - **Names:** the default point keeps E4p's `p<seed>_<row>`; the sweep's processes are `j<+-j>_p0_<row>`.
  - **The pooled-MSE PSNR** is computed from each view's PSNR (data range 1), weighted by its pixels.
- **What the code could not follow, or only in part:**
  - the reserved-memory fold runs only on a GPU; on the CPU stand-in only the record's presence is tested. Its first real
    check is E4q's run;
  - chunk 25,000's own speed is not measured (the estimate takes chunk 100,000's);
  - treehill's CPU-images cost is not in the estimate: no C3DGS run with `--data_device cpu` has been measured;
  - treehill's loaded size is an assumption, checked at run time.
- **Checked:** pytest 140 (139 passed, 1 skipped without `GN_OGC_SRC`; 9 of 9 E4q tests pass with it); the E4q dry run
  (stages 0-8, 454 s), E4p's and E3r's dry runs unchanged; every earlier notebook rebuilds byte-identical.

### Section 17, Amendment 17 and the E5p build (2026-10-08)

Order, pytest before each commit, each pushed fast-forward after the ancestor check: `1d986d1a` (the E4q bundle, data
only), `290ca395` (FINDINGS section 17), `87275d9a` (check_s17 and its pytest hook), `b3923bfb` (Amendment 17, alone,
with Dace's additions h, i and j), then `adaff9be`, `824ef452`, `bdd7ec55` (E5p's code), then this flush. No E5p or E5 data exists.

- **Dace's decisions:** GN-VQ retired from any gate; the study continues as a replication and dissection of OGC (arXiv
  2609.28997) inside C3DGS; the four choices in the draft (no probe run; BD over three points at degree 2; a loaded size
  the feasibility note does not cover counts as a drop; the fine-tuning interval with t(0.975, n - 1)); h (host RSS per
  OGC row in E5p, host RAM in the seven-scene note, pairs below 0.8 x the session's RAM), i (a non-memory failure before
  a gate scene's results allows a rerun after a dated bug-fix note), j (Deep Blending's data path only through a
  stand-in before E5). The E5p Kaggle title is "E5p OGC dissection pilot"; Amendment 17's dated notes are titled
  "Note 1", "Note 2", since i is a rule there.
- **The build (Amendment 17 c, e, h; conflicts 1-6, 9 and 10 resolved for E5p):**
  - **OGC's metric** is an argument of `kaggle/e4p_ogc.ogc_codebook` (`"gram"`, `"scalar"`, `"plain"`; anything else is
    refused); the info records the second `[n, 16, 16]` copy that `"scalar"` and `"plain"` build. A test with OGC's clone
    shows `"scalar"` and `"plain"` give the same labels as passing tr(G)/16 I and I through `"gram"`.
  - **E5's rows and fine-tuning rows** are `kaggle/e5_hooks.py`'s `E5Hooks`; E4p's fine-tuning loop asks the class for a
    fine-tuned row's source table and label (E4p's and E4q's behaviour unchanged).
  - **No probe, no cross-validation, no even pass:** E3r's harness takes `gn_kinds` (default both passes, so E3r-E4q are
    unchanged).
  - **Per-process device:** `e5.E5P_PROCESSES` gives process 2 `device="cpu"`; the scene's device otherwise.
  - **The CPU-evaluation fix (e.2):** the wrapper's `--eval_device_fix` has the hooks replace `ssim`, `psnr` and `lpips`
    in `compress.py`'s namespace at the save (and before an `--eval_npz` evaluation) by calls that move the ground truth
    to the render's device; recorded as a deviation and in the report (`eval_device_fix`).
  - **A bug found and fixed:** E4p's fine-tuning loop evaluated a fine-tuned row inside the same `try` as the fine-tuning,
    so a C3DGS evaluation error marked the fine-tuned row failed and lost its `.npz`. The evaluation now has its own
    `try`, its error recorded beside the row as for every other row. E4p's run had no such error.
  - **The stand-in is device-aware** with `E3R_FAKE_DEVICES=1` (`fake_c3dgs/utils/fake_devices.py`): its
    `render_and_eval` has C3DGS's shape (ground truth as loaded against a render on emulated "cuda", through module-level
    `ssim`, `psnr`, `lpips` that raise C3DGS's own error on a device mismatch). Off by default, so E3r's, E4p's and E4q's
    dry runs are unchanged; with it on, E3r's CPU retry and E4q's treehill would show the real failure, as E4q's run did.
  - **BD over three points** (`e5.bd`, degree 2; no shared byte range: not computed); **one status rule**
    (`e5.row_status`).
  - **Not built now (E5's build, after E5p):** the Deep Blending data path and its stand-in (j), the seven scenes'
    constants, E5's verdict, the multi-session notebook (conflicts 7, 8, 11).
- **Checked:** pytest 148 (146 passed, 2 skipped without `GN_OGC_SRC`; with it, all pass); the E5p dry run (stages 0-7);
  E3r's, E4p's and E4q's dry runs unchanged; every earlier notebook rebuilds byte-identical.
- **The estimate:** `bench/gn/e5_estimate.py` reproduces Amendment 17 g's table row for row; its E5 lower total is 59,873
  s against the amendment's 59,872 (the amendment's scratch script used rounded constants for the download, runner and
  GN-pass times; the test allows 1.5 s).

### Amendment 18 and E5p attempt 2 (2026-10-09)

Order, pytest before each commit, each pushed fast-forward after the ancestor check: `459f7318` (the licence notice),
`f13193cb` (Amendment 18 and RELATED_WORK_OGC's dated lines, alone, approved by Dace with edits), then `8b486e3d` (the
source chain and the derived fallback), `35d54b6c` (`ogc_gram_ours`), `854672e6` (discover merges every `wheels/`),
`cb6005b1` (the bundle guard), `ae36618c` (attempt 2's notebook), `98d54d6a` (the dry run per source, the estimate), the flush `a0953fc4`, then `7d2b3618` (the guard ignores the empty file's hashes: OGC's empty `tests/__init__.py` is git's empty blob, the only blob of their tree also in this repository).

- **What happened:** E5p attempt 1 (2026-10-08) stopped before any row: OGC's repository was unavailable (HTTP 404), and
  `ensure_clone` dropped git's output, so the bundle shows only "cannot change to '/tmp/ogc_train'". The image had
  changed (Python 3.13.15, torch 2.11.0+cu128, cuDNN 91900, driver 580.178.04 as before); the wheel was rebuilt
  (3,974 s), and C3DGS's build needed Amendment 13 b's `<cstdint>` retry for the first time. On 2026-10-09 the repository
  was reachable again at the same commit (`git ls-remote` HEAD `49ccae72`; a fresh clone's tree `9feebced`), and OGC's
  author confirmed that the code may be used for research (paraphrase only; never quote the email).
- **Dace's decisions:** Amendment 18 as drafted, with (c) an explicit chain (URL, then the private Kaggle dataset "E5p
  OGC source 49ccae72", then `ogc_derived`, each verified by tree and HEAD, the source logged) and (e) stating that
  `ogc_derived`'s `"plain"` and `"scalar"` are validated at full scale only through the `"gram"` path.
- **Standing rule (Dace, 2026-10-09): Gram-weighted VQ is not proposed upstream to gsplat** (OGC's licence is
  noncommercial). PR #1063 (scalar k-means, `feat/png-weighted-kmeans`) is unaffected.
- **OGC's code, outside the repository only:** the backup copy `F:\ogc_restore\ogc-3dgs` (restored from its own git
  pack; HEAD and tree verified, files identical to a fresh clone) and its zip `F:\ogc_backups\ogc-3dgs-49ccae72.zip`
  (with `.git`; verified: HEAD, tree, `fsck`, clean). The zip's working files are CRLF without executable bits (this
  machine's `core.autocrlf`), so only its `.git` verifies; the job clones out of it. **The private Kaggle dataset "E5p
  OGC source 49ccae72"** holds that zip: private, never made public, research use only. Nothing of OGC's is ever
  committed, pushed or bundled.
- **Licence notice (`459f7318`):** every part derived from reading their `vq.py` carries PolyForm Noncommercial 1.0.0's
  URL, both Required Notice lines and a statement since removed (`3d07de3a`): `bench/gn/ogc_derived.py` (moved there: `ogc_init_probs`,
  `ogc_init`, `make_reseed`, `ogc_arith`, `ogc_layout`; since `8b486e3d` also `gram_kmeans_ours`), and in place, comments
  only, `diagnostics.update_centroids`' `ridge_mean` branches and `gn_vq`'s `final_float_assignment` (the frozen GN-VQ
  path unchanged).
- **The build:**
  - `kaggle/e4p_ogc.ensure_source`: the URL, then `find_dataset` under `--ogc_dataset_root` (the zip first, then
    unpacked copies), each verified (`verify_copy`: HEAD, tree from `cat-file -p HEAD`, `status --porcelain` empty;
    without `.git`, the files' tree); else `derived`. `write_manifest` lists the verified copy's files (path, SHA-1,
    git blob id) for the guard. Paths are double-quoted for a Windows shell; read-only git objects are removed.
    `ensure_clone` (E4p, E4q) now raises with git clone's output.
  - `bench/gn/ogc_derived.gram_kmeans_ours`: OGC's VQ as one chunked function in our layout; on the CPU it equals
    their `gram_kmeans` exactly (three metrics, whole and chunked, reseeding, padding).
  - E5's rows: `e5.fork_rows(impl)` adds `ogc_gram_ours` when OGC's rows are theirs; `e5.compare_tables`,
    `e5.array_bytes`, `SECONDARY_DIFFERENCES`; the summary's `ogc_gram_ours_vs_ogc_gram` and `ogc_gram_vs_e4q_ogc`.
  - The notebook: `ATTEMPT = 2`, `E5p_bundle_2.zip`, `gn5p_attempt.json`; restores every `wheels/` and `e3p_inria/`,
    and `gn5p/` / `gn5p_work/` only from an attempt-2 output; passes `--ogc_dataset_root /kaggle/input` and
    `--output_root /kaggle/working`; the bundle guard (`ogc_matches`).
  - `e5_estimate.estimate(extra_rows)`: 0 is Amendment 17 g's; 1 adds `ogc_gram_ours`.
- **The preflight and the wrapped upload (Dace, 2026-10-09, after the report):** Kaggle unpacks an uploaded zip and the
  `.git` might not survive, so the dataset is uploaded as `F:\ogc_backups\E5p_ogc_src_wrapped.zip` (only the zip of
  the copy, stored); `find_dataset` searches the whole input tree for the inner zip, the wrapper and unpacked copies;
  the notebook's step 1b checks every source before the install and prints one line each (`og.preflight`), and the
  job records it. The chain's order is unchanged. Commit: `98d109fe`.
- **Checked:** pytest `bench/gn/test_gn.py` 154 passed (155 after the preflight commit; its dry run in dataset mode with the real wrapper: every stage ok, 330 s) with `GN_OGC_SRC` (a local clone at the pin); the E5p dry run, one mode at a time (`GN_DRYRUN_OGC_MODE`): url (325 s), dataset (309 s), derived (262 s), every stage ok; in url and dataset `ogc_gram_ours` equals `ogc_gram` exactly on the CPU in every process. The estimate: `98d54d6a`.

### A stale launch of attempt 2 (2026-10-09, about 18:50)

- **What ran:** attempt 1's notebook cells (built at `bdd7ec55`; the notebook had not been re-imported) against the job
  code of `27c7731b` (the notebook clones the branch at run time). So attempt 1's `gn5p/` and `gn5p_work/` were
  restored (no attempt gate), only the first `wheels/` found was kept (`e3p-inria-pilot`'s, torch 2.10 keys), and
  there was no preflight, no `--ogc_dataset_root` (the chain would have gone URL, then derived), no `--output_root`,
  no `--ogc_preflight` and no bundle guard; the bundle would have been named `E5p_bundle.zip`.
- **Dace cancelled it** during the gsplat wheel build, before any row: no data, no bundle, **not counted as an
  attempt**.
- **The relaunch with HEAD's notebook (attempt 2):** its preflight printed `url ok` (the chain uses the URL) and
  `dataset FAIL` ("detected dubious ownership" on the copy Kaggle had unpacked; Amendment 18 note 1). The attempt gate
  refused attempt 1's `gn5p/` and `gn5p_work/`. Both `wheels/` were merged, but neither held a torch 2.11.0+cu128 key,
  so the wheel was rebuilt (cost only, 3,922.0 s; `timings.json`).
- **Attempt 2's bundle** is committed data only (`8eadc81e`). Its `gn5p_meta_train.json` holds OGC's public commit
  metadata (author, committer, message), which the `cat-file -p HEAD` step logged; it is kept unchanged by the bundle
  convention, and `f428c93f` stops it for future runs (only HEAD and the tree id are recorded).
- **Commits after the bundle:** `f32c36d1` (Amendment 18 note 1, alone; pushed after a pytest run with one failure
  that did not reproduce in three reruns, 155 passed each: a flaky test, not identified; every later commit is gated
  on pytest's exit code), `58805307` (the note's code, tests and dry-run change), `f428c93f` (HEAD and the tree id
  only), then this HANDOFF.
- **Amendment 18 note 1, checked:** pytest `bench/gn/test_gn.py` 160 passed with `GN_OGC_SRC` (5 fail against
  `27c7731b`'s `e4p_ogc.py`: the tests of the fix); the E5p dry run, one mode at a time: url (402 s), dataset with the
  zipped wrapper (381 s), dataset with the unpacked copy read-only, as Kaggle gave it (`GN_DRYRUN_OGC_DATASET_ROOT`,
  kind `dir`; 528 s: cloned from the scratch copy, `scratch_files_n` 83, manifest 166 files, the attached folder
  unchanged, the scratch copy removed), derived (338 s); every stage ok, and in url and both dataset runs
  `ogc_gram_ours` equals `ogc_gram` exactly on the CPU in every process.

### Amendment 18 notes 1-2 and FINDINGS section 18 (2026-10-09/10)

- **Commits, in order:** `8eadc81e` (E5p attempt 2's bundle, data only), `f32c36d1` (Amendment 18 note 1, alone),
  `58805307` (its code, tests and dry-run change), `f428c93f` (OGC's source records: HEAD and the tree id only),
  `8340f124` (HANDOFF), `3f7dcdfb` (HANDOFF: the pytest gate), `c9d1dc49` (Amendment 18 note 2, alone), `7ca78f4e`
  (its code and tests), `29819b12` (HANDOFF), `9457b0c9` (FINDINGS section 18, alone), `999f5107` (`check_s18` and its pytest
  hook), then this flush.
- **Dace's decisions:**
  - the stale launch of 2026-10-09 (attempt 1's notebook cells against `27c7731b`, cancelled during the wheel build) is
    not an attempt;
  - `8eadc81e` is kept unchanged, with OGC's public commit metadata from `cat-file` in its `gn5p_meta_train.json`;
    `f428c93f` stops it for future runs;
  - no process-count change (Amendment 17 c allows one, upward only);
  - the pytest gate: pytest's exit code decides, with `set -o pipefail` and a kept log (see "Conventions");
  - section 18 approved with four edits: the BD-PSNR headline (+0.1292 dB, with +0.1690 dB at j = 0 and 3.48% more
    bytes), "OGC's Lloyd with the identity metric (its init, reseeding and full-batch update, against C3DGS's minibatch
    moving averages)", the two fine-tuned processes bracketing the paper's +0.09 dB (no interval with one scene), and
    the `SE_noise` 0.00005.
- **Checked:** `bench/gn/check_s18.py`: 117 recomputed numbers, 361 numeric tokens, 0 failures; 6 mutations of the
  text caught (a changed number, an added number, the title's byte share, the 0.00005, a bracket value, "Lloyd update"
  restored). pytest 166 before each of `9457b0c9` and `999f5107`.

### E5s and Amendment 18 note 3 (2026-10-10)

- **Commits, in order** (pytest before each, the ancestor check, fast-forward pushes): `6f8caaf1` (E5s: the builder,
  the notebook, its dry run and test, and `e4p_ogc.preflight`'s optional `manifest_path`), `631e3c7b` (the E5s bundle,
  data only), `9bb5f1b8` (Amendment 18 note 3, alone), then this flush.
- **E5s** ("E5s OGC source preflight", accelerator None, only "E5p OGC source 49ccae72" attached; run from `6f8caaf1`):
  a source check, not an experiment; it read no data. `E5s_bundle.zip` (1,054 bytes, SHA-1 `98a307be`), each file
  equal to its zip entry; no OGC file name or hash (the clone's 83 files and the zip's 83 CRLF working files), no author
  or committer line.
  - **Result:** url ok and **dataset ok** (kind `dir`, `/kaggle/input/datasets/daceyy/e5p-ogc-source-49ccae72/
    ogc-3dgs-49ccae72/ogc-3dgs`), both HEAD `49ccae72` and tree `9feebced`; `first_ok` url; manifest 249 files (outside
    the bundle); notebook time 8.94 s.
  - **Environment:** git 2.43.0, Python 3.13.15, gsplat `6f8caaf1`; the job ran as **uid 0**, the attached copy is
    owned by **uid 65534** (gid 65534, mode 0755): the ownership mismatch Amendment 18 note 1 addressed. Its fix (the
    clone from a scratch copy the job owns) holds on Kaggle; git's internal mechanism stays inferred.
  - **Checked before the run:** pytest 167; the E5s dry run (url ok with the dataset unpacked read-only; the URL
    missing; no dataset; the guard), 10-12 s, once from a local clone and once from the real upload; the E5p dry run in
    url mode (615 s) with `preflight` changed; E5p's notebook rebuilds byte-identical.
- **Amendment 18 note 3** (`9bb5f1b8`): E5 may use the URL and the dataset (the uploaded wrapper's SHA-1 `17e3fd7e`, the
  inner zip's `ee954d99`, recomputed 2026-10-10; the chain checks HEAD and tree); `derived` may compute E5's three OGC
  rows if neither verifies at a session's start (the `impl` column per row; no `ogc_gram_ours` then). No row, point,
  primary, bar or verdict changed.
- **Dace's decisions:** dataset "ok", `derived` allowed (the bracketed option to forbid it removed); the HANDOFF's two
  stale descriptions fixed in this flush.

### Amendment 17 Note 1, the seven scenes' feasibility (2026-10-10)

- **Commits, in order** (pytest before each, 171 passed with `GN_OGC_SRC`; the ancestor check, fast-forward pushes):
  `8cfbde58` (Amendment 17 Note 1, alone, appended after Amendment 18 note 3; it cites the script by path only),
  `0d82d013` (`bench/gn/e5_feasibility.py` and its four tests), then this flush.
- **The order was wrong in this file:** 17 e.3 asks for the feasibility note "before any E5 code", and 17 e.4 for the
  session-assignment note "before any E5 run". The open items had put E5's build first; the order is now Note 1 (done),
  E5's build, Note 2, E5. Amendment 17's own notes are "Note 1", "Note 2" (17 j); this one is titled "Amendment 17
  Note 1" because it follows Amendment 18's notes in the file.
- **Dace's decisions:** keep the `-r -1` contingency size (up to 1600 x 1067) for the four indoor scenes, only so that
  17 d's loaded-size rule does not drop a scene needlessly (note i's header read expects the smaller size); model the
  job's own GPU steps per scene; give each scene two host peaks (start device, and CPU images after a retry) for Note
  2; the script is cited by path only.
- **The result:**
  - every scene fits at every covered size, and none is predicted to drop;
  - **drjohnson starts with its images on the CPU** (16.00 GB x 1.14 with them on the GPU against the T4's 15.64;
    11.80 on the CPU); the six others start on the GPU, the tightest kitchen and room at the contingency size (14.20,
    14.25 GB);
  - the GPU model is above every measured peak (no margin); the host model under-predicts by up to 11.92%, the stated
    margin;
  - **E5's build needs no new chunking for memory (Note 1):** no job step is flagged; the largest is note ii's coverage
    on drjohnson, 7.18 GB x 1.14 (chunked at 65,536 splats, `bench/gn/e4p.py:384`); every render step works one view
    at a time;
  - host pairs under 0.8 x 33.66 GB: 14 of 21 at the start devices; 4 if either scene falls back to its CPU images
    (bonsai-counter, bonsai-room, counter-kitchen, counter-room); none if both do.
- **A correction:** "9.83 GB reserved for note ii's coverage" was this model's earlier prediction (treehill's 7.37 GB x
  train's reserved ratio), not a measurement. Train measured 5.71 GB allocated and 7.61 GB reserved for coverage.

### Amendment 17 Notes 2-3 and E5's build (2026-10-10)

- **Commits, in order** (pytest before each with pipefail and a kept log, never alongside a dry run; the ancestor check;
  fast-forward pushes): `4b92cba6` (Amendment 17 Note 2, alone: E5's build clarifications C1-C13), `46a4c099` (the
  seven scenes' constants, Deep Blending's data path and its stand-in), `7ee0b66f` (the verdict and secondaries),
  `cc31744f` (a missing P with its reason), `32c01c58` (the Deep Blending stand-in through gsplat's real parser),
  `73b4fd1a` (the job and its attempt rules), `3b8bd80e` (the combiner `e5_verdict.py`), `30d2aaec` (the session
  notebooks and the job-level dry run, with the GN-cache fix), `7de7f690` (npz2ply logged per row), `6931dd9a`
  (HANDOFF), `4f920bc0` (Amendment 17 Note 3, alone: a correction to Note 1's host memory; its citations of
  `e5_feasibility.py` pinned to `0d82d013`), `a04628e7` (`e5_feasibility.py` with Note 3's five job steps and a test that
  reproduces Note 3's table from `PREREG_GN.md`), then this flush. pytest 189 at `a04628e7`.
- **Dace's decisions:**
  - C1-C13 as Note 2 (below);
  - a missing P's reason reported apart ("no shared byte range", Note 2 C2; "row missing after rerun", 17 d), the
    outcome logic unchanged;
  - npz2ply logged per row (report only, `7de7f690`);
  - Note 3 approved as drafted;
  - no dry run alongside the pytest gate on this machine (17 GB of RAM; together they raised MemoryError).
- **Dace's decisions (Note 2):** C1 no forced device (seed 0 and 1 no longer confounded with the images' device); C2 a
  missing P enters P_bar as 0 (a 0 cannot flip its sign); C3 dropped only on `sh_degree` != 3 or a loaded size Note 1
  does not cover, `eval` = False flagged; C4 Deep Blending's factor 1, checked at run time; C5 the verdict locally over
  the bundles; C6 deferred processes in a later session, the image recorded per process; C7 every compared value
  rounded to 9 decimals; C8 the titles and bundle names above; C9 an OOM after results takes the CPU retry as 17 i's
  one rerun (drjohnson: a rerun on the CPU), then incomplete; C10 the clarifications as Note 2, the session assignment
  later; C11 one scene at a time below 33.66 GB of RAM; C12 sessions whose source chains differ are allowed; C13 the
  evaluation fix on everywhere. The verdict reports a missing P's reason ("no shared byte range", Note 2 C2; "row
  missing after rerun", 17 d); the outcome logic is unchanged.
- **Deep Blending's parser:** pycolmap 4.2.1 (E5p's image's version), opencv-python-headless and piexif are installed in
  the local venv (`.venv`), so gsplat's real COLMAP parser (`examples/datasets/colmap.py`) runs locally: on the stand-in
  it loads every image and one PINHOLE camera; the camera-frame and split checks pass (`test_e5_db_stand_in_through_
  gsplats_real_parser`, skipped where pycolmap is missing). **Assumed, not read from the archive:** `db/<scene>` has
  `tandt/<scene>`'s layout (`images/`, `sparse/0/`); a PINHOLE camera (INRIA's loader accepts PINHOLE or SIMPLE_PINHOLE);
  image names `IMG_<i>.jpg`. The real sizes and counts are note i's; the job checks the loaded size at run time.
- **The job-level dry run** (`bench/gn/dryrun/dryrun_gn_e5.py`, run alone; 794-1,095 s): all seven scenes as stand-ins
  (no gate data; Deep Blending from a local `db/` zip through E5's download path), session S1 with two lanes (bonsai,
  counter, playroom | kitchen, room), session S2 with two lanes on another image (truck, drjohnson | playroom). room's
  j = -1 process runs out of GPU memory after the scene's results: its CPU retry is 17 i's one rerun and its later
  process runs on the CPU. playroom's j = +1 process is deferred by the deadline in S1 and runs in S2 after the restore
  (its curves flagged as spanning two images). drjohnson runs on the CPU throughout. Every primary row present; the
  combined verdict over the two bundles is computed (FAIL on the stand-ins, whose seven scenes are one toy model, so it
  says nothing about the method). Failure stages: dropped on `sh_degree` 2 and on a loaded size not covered; drjohnson
  dropped (OOM on the CPU before any result) and rerun on the CPU (after results, then rows missing); a 17 i stop; a
  rerun after results; a resume that runs nothing.
- **Bugs found by the dry run:** (1) **the GN cache** is per session (`/tmp`), but a later session's restored meta listed
  the GN pass as done, so the harness skipped it (`gn_e3r_scene.py:521`) and the deferred process had no metric: the
  job now recomputes it when the cache is gone and keeps the earlier record in `gn_history` (`30d2aaec`); (2) the dry
  run's OOM injection matched "room" inside "playroom" (fixed to a path component).
- **One unexplained failure:** in one dry run, one row's npz2ply (room, j = -1, the rerun's `ogc_gram`) failed without
  a record; its step ran 11.06 s and peaked at 0.48 GB like the rows that passed, and it ran at about 19:23, 14 minutes
  after the pytest gate's MemoryError (19:08:46-19:09:18, with that dry run started at 19:08:45). The same `.npz`
  converts by hand; alone the dry run passed twice; with another process holding all but 0.31-0.43 GB of free RAM the
  decode passed 3 times of 3 (0.22 GB). Cause not found; `7de7f690` logs every call's return code and output tail.
  **Run the dry runs and the pytest gate one at a time:** this machine has 17 GB, and together they raised MemoryError.
- **Host memory, checked after the build:** Note 1's host model left out five of the job's steps (npz2ply, the `.ply`
  load, the runner's build, a row's protocol ii, the fidelity renders). npz2ply peaked at 7.06-7.30 GB on train (E5p)
  and 15.95-16.39 GB on treehill (E4q). With them, the start-device host peaks rise for kitchen (11.27 -> 12.10 GB),
  room (10.42 -> 10.87), truck (13.54 -> 15.36) and playroom (13.55 -> 15.39); 12 of 21 pairs fit at the start devices
  (Note 1: 14); the retry-safe pairs are the same 4. **Amendment 17 Note 3** (`4f920bc0`, code `a04628e7`) records this;
  the session assignment becomes **Note 4**.
- **drjohnson's CPU images, timed on train (E5p j0_p1 against j0_p0):** process wall time x1.005 (1,453.8 / 1,446.8 s),
  C3DGS's evaluation x1.012 (413.7 / 408.6 s, 7 rows), fine-tuning x1.007 (651.0 / 646.4 s, 2 rows); the seed differs
  too. `e5_estimate.estimate(1)` per scene (s): bonsai 10,909-14,377; counter 9,937-12,885; kitchen 11,028-16,874; room
  11,384-16,422; truck 5,572-8,770; drjohnson 9,434-18,316 (x1.0125: 9,552-18,545); playroom 7,930-13,447. Input for
  Note 4.
- ~~**PENDING**~~ **Resolved (2026-10-11): plan A** (Note 4, `992a2a29`). Kept for the record (Dace, verbatim): "Note 4 (the session assignment, 17 e.4), draft only. Two options; Dace chooses.
  A. Strict retry-safe pairing: pair only bonsai-counter, bonsai-room, counter-kitchen, counter-room; truck, drjohnson
  and playroom run alone.
  B. Pair at the start devices (Note 3's 12 pairs under 0.8 x 33.66 GB), plus a queue rule: a scene needing 17 d's CPU
  retry waits until the other lane's scene has finished (a lane lock), so two scenes' CPU-image host peaks never
  overlap; a retry the deadline cuts off runs in a later session (Note 2 C6). No protocol rule changes. Dace leans to B.
  For each option:
  - sessions and per-lane scene order (longest-processing-time first or better);
  - each lane's predicted time (lower and upper estimate) against 11.5 h less setup (~420 s with the wheel restored)
    and the 1,800 s reserve;
  - the host peak at every overlap;
  - the number of sessions and session-hours against a 30 h/week Kaggle GPU budget;
  - which scenes risk the deadline.
  For B also: the code change (the lane lock), a dry-run test (an injected GPU OOM in one lane while the other runs;
  the retry starts only after the other finishes), and whether Note 4 must state it as a rule. No code until Dace
  chooses; show both plans side by side."
- **Inputs for Note 4:**
  - the estimates per scene (s, `e5_estimate.estimate(1)`): bonsai 10,909-14,377; counter 9,937-12,885; kitchen
    11,028-16,874; room 11,384-16,422; truck 5,572-8,770; drjohnson 9,552-18,545 (with the CPU ratio x1.0125); playroom
    7,930-13,447;
  - the corrected host peaks (Note 3; GB, start device / after a CPU retry): bonsai 9.27 / 15.96; counter 9.20 /
    14.70; kitchen 12.10 / 17.67; room 10.87 / 17.54; truck 15.36 / 15.36; drjohnson 20.50 / 20.50; playroom 15.39 /
    16.73 (`e5_feasibility.feasibility()`: `host_at_start`, `host_cpu`, each pair's `retry_safe`).

### Amendment 17 Note 4 and its code (2026-10-11)

- **Commits, in order** (pytest before each with pipefail, a kept log and `GN_OGC_SRC` set, never alongside a dry run;
  the ancestor check; fast-forward pushes): `992a2a29` (Amendment 17 Note 4, alone: the session assignment, plan A, and
  the deadline's guard (a) and deadline-cut (b)), `48d01a60` (`kaggle/e5_sessions.json` and the per-process estimate),
  `3dcf7ae0` (the guard and the deadline-cut), `2e03d98d` (the three notebooks with the carry-over, and the dry run on
  plan A), then this flush. pytest: 189 at `992a2a29`, 190 at `48d01a60`, 193 at `3dcf7ae0` and `2e03d98d`.
- **Dace's decisions:**
  - **plan A** (strict retry-safe pairing, Note 1's rule as Note 3 restates it, unchanged), no lane lock: S1 lane 0
    kitchen, room and lane 1 counter; S2 drjohnson, truck; S3 bonsai, playroom;
  - the deadline: (a) no process starts whose high estimate exceeds the time left (deferred, Note 2 C6), the scene's
    later processes deferred with it (17 d's order); (b) a run the deadline's timeout ends is `deadline_cut`: deferred
    whole to a later session, same seed and device, no 17 i rerun used, never a stop or a drop; a run ended by the 4 h
    run timeout stays a 17 i failure. (b) reads C6 against 17 i; no protocol rule changes;
  - the choices 1-6 of the draft (the whole process's high estimate with its decoded rows, x 1.01255 on CPU images;
    17 d's order; the carry-over into the next session after its own lane, by the notebook, an S4 only if S3 leaves
    one; (b) only for the deadline's timeout; the cut attempt's kind carries over; leftover processes killed);
  - Dace's addition to (b): rows a cut attempt had already measured (protocol ii or C3DGS's evaluation) are kept,
    report only, in its attempt record, marked `deadline_cut`, and excluded from the verdict; the verdict uses only the
    rerun's rows; its `.npz` and `.ply` files are deleted after their paths and bytes are listed.
- **Facts read for the note** (all in Note 4): the CPU ratio is 1.01255 (C3DGS's evaluation, 413.65 / 408.52 s; the
  HANDOFF's earlier 1.0125 was rounded), so drjohnson's high end is 18,546 s; the per-process split brackets E5p's
  measured train processes (1,609 and 1,616 s against 1,586-1,708 s at j = 0; 791 and 816 s against 785-874 s); a wheel
  rebuild made E5p's setup 4,366.7 s (attempt 1) and 4,339.0 s (attempt 2), up to 3,946 s above the 420 s planned,
  leaving about 1,938 s of S1 lane 0's 5,884 s spare.
- **One error in the committed note:** Note 4 prints S2's session-hours as 4.32-7.71 h; the code gives 7.70 h
  (7.7048). The total (16.0-24.9 h) and every lane figure are right. `test_e5_sessions_reproduce_amendment_17_note_4`
  checks the hours against the code, not that line. **Corrected (2026-10-12):** "Amendment 17 Note 4, erratum"
  (`1b532e40`, alone): 7.70 h; the total, every lane figure and the assignment unchanged.
- **Dace approved (2026-10-12)** the rewording of Note 4's rule (b): "the job measures nothing more after the cut",
  followed by Dace's addition verbatim. **E5 S1 is next.**
- **What the code does** (`3dcf7ae0`): each C3DGS run records `timeout_s` and `deadline_bound`; before every attempt the
  guard compares `e5_estimate.process_high_s` with the deadline less the reserve less now; on a cut, `deadline_cut()`
  keeps each row's C3DGS evaluation from the fork's report and moves any results rows of that attempt out of the CSV
  into the attempt record (`kept`, `n_measured`), lists the attempt's files, deletes `.npz` and `.ply`, kills any
  process naming the fork config, and defers the process with its next kind, device and 17 i state unchanged;
  `e5.process_action` leaves cut attempts out (`counted_attempts`); `e5.scene_data` ignores a row marked
  `deadline_cut`; `summarize` reports `deadline_cut` and `n_measured` per attempt and the scene's `deadline_cuts`.
  **The carry-over** (`2e03d98d`): the notebook's step 5 appends restored scenes that are neither dropped nor stopped
  and have a process not settled to a one-lane session's lane; a two-lane session runs none and prints them.
  **In the real code a process's rows reach the results CSV only when it settles,** so a cut attempt's kept values are
  in practice C3DGS's evaluations from the fork's report; the CSV move is there for completeness and is tested with a
  hand-written row.
- **The dry run** (`bench/gn/dryrun/dryrun_gn_e5.py`, run alone, 732 s, every stage ok; log
  `F:\pytest_logs\dryrun_20261011_215403_e5_note4.log`), three sessions on three images, the lanes read from
  `kaggle/e5_sessions.json`:

  | Scene | Sessions | Processes (device, session, kind) | Rows ok | Deferrals and cuts |
  |---|---|---|---|---|
  | kitchen | S1, S2 | j0_p0, j0_p1, j-1_p0: cuda S1 first; j+1_p0: cuda S1 first **deadline-cut** (5 C3DGS evaluations kept, 5 large files deleted), then cuda S2 first | 20 of 20 (S1), 25 of 25 (S2) | j+1_p0 deadline-cut in S1, carried into S2 and settled (attempt 1) |
  | room | S1, S2 | j0_p0, j0_p1: cuda S1 first; j-1_p0: cuda S1 first (OOM after results), cpu S1 rerun; j+1_p0: cpu S2 first | 20 of 20 (S1), 25 of 25 (S2) | j+1_p0 deferred by the guard in S1 (an estimate patched above the time left), carried into S2 |
  | counter | S1 | all four cuda S1 first | 25 of 25 | none |
  | drjohnson | S2 | all four cpu S2 first | 25 of 25 | none |
  | truck | S2 | all four cuda S2 first | 25 of 25 | none |
  | bonsai | S3 | all four cuda S3 first | 25 of 25 | none |
  | playroom | S3 | all four cuda S3 first | 25 of 25 | none |

  The combined verdict over `E5_bundle_S1`, `_S2` and `_S3`: **FAIL** on the stand-ins (P1 passes, P2 fails; the seven
  scenes are one toy model, so it says nothing about the method), n = 7, every primary row present, kitchen's and
  room's curves spanning two images. The failure stages (4a-4c) are unchanged and pass.
- **E5 S1 on Kaggle:**
  1. Kaggle, New Notebook, import from `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e5_bench_S1.ipynb`;
     title **"E5 OGC replication gate S1"**.
  2. Attach **"E5p OGC dissection pilot", attempt 2's version, pinned to that version** (not the latest: its `wheels/`
     holds the torch 2.11.0+cu128 wheel) and the private dataset **"E5p OGC source 49ccae72"**. No earlier E5 output
     (S1 is the first session).
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines** (step 1b, one per source, and the source the chain uses).
     Step 5 prints `session S1: lanes [['kitchen', 'room'], ['counter']]; RAM ...`: with RAM below 33,658,318,848 bytes
     it runs one scene at a time (Note 2 C11).
  5. Bring back `/kaggle/working/E5_bundle_S1.zip` (arcname `gn5/`), and keep the session's output version: S2 attaches
     it (`gn5/`, `gn5_work/`, `e5_inria/`), and S3 attaches it with S2's.
- **After S1:** commit the bundle unchanged (data only, `kaggle/gn_e5/S1/`); check the meta's `deadline_cuts`, every
  process's `deferred` and the summary; then S2 (attach S1's output too), then S3 (attach S1's and S2's).

### E5 S1 (2026-10-12)

- **S1 done:** `E5_bundle_S1.zip` (SHA-1 `e27f1101b87ef4a2114f6a69085f247d77c5cc90`) committed unchanged, data only, in
  `kaggle/gn_e5/S1/gn5/` (`9a90dabb`). **No verdict yet** (Note 2 C5: only over all sessions' bundles).
- **S1 ran one scene at a time on GPU 0, not two lanes.** The session's RAM (33,658,310,656 bytes) was 8,192 bytes below
  Note 1's 33,658,318,848, so Note 2 C11 applied as written. Scenes ran in sequence: kitchen 7,965 s, room 7,470 s,
  counter 6,735 s; 22,170 s in all, within 39,180 s. Each scene came in under the low end of Note 4's estimate. No
  result is affected. S2 and S3 have one lane each and are unaffected.
- **Host memory:** the C3DGS step's peak host RSS (job plus C3DGS) was 9.17 / 12.30 / 10.31 GB (counter / kitchen /
  room), against Note 3's 9.20 / 12.10 / 10.87. kitchen exceeded its prediction by 0.20 GB (1.7%); nothing ran
  alongside it. For FINDINGS; no rule changes.
- **`gn5_attempt.json`'s "amendment" string** reads "Notes 1-3", a stale label (Note 4 governs the sessions). Left
  unchanged so that S1-S3 run the same code (`d5a86840`). No code changes between E5 sessions unless a bug forces one.
- **Dace's correction:** reading h assumed two lanes; reading g compared the C3DGS process alone with Note 3's
  job+C3DGS model.
- **Attach the private dataset "E5p OGC source 49ccae72" to S2 and S3** (S1 ran without it: its preflight line for the
  dataset is FAIL, "no ... under /kaggle/input"; the URL verified).
- **E5 S2 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e5_bench_S2.ipynb`; title
     **"E5 OGC replication gate S2"**.
  2. Attach **S1's output ("E5 OGC replication gate S1"), pinned to its version**; **"E5p OGC dissection pilot",
     attempt 2's version, pinned** (the wheel); and the private dataset **"E5p OGC source 49ccae72"**.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines.**
  5. Bring back `/kaggle/working/E5_bundle_S2.zip` (arcname `gn5/`), and keep the session's output version (S3 attaches
     it with S1's).

### E5 S2 (2026-10-12)

- **S2 done:** `E5_bundle_S2.zip` (SHA-1 `2e7730c6a861b49ab1296fa3a6b907c68fde4a99`) committed unchanged, data only, in
  `kaggle/gn_e5/S2/gn5/` (`1710cc8a`); the six S1 files it carried (counter's, kitchen's and room's meta and results)
  are byte-identical to S1's bundle. **No verdict yet** (Note 2 C5).
- **Code identity:** S1 ran gsplat `d5a86840`, S2 ran `30b096fc`. `git diff --stat d5a86840 30b096fc` changes only
  `kaggle/HANDOFF.md` and S1's 15 data files in `kaggle/gn_e5/S1/gn5/`: no code, notebook or PREREG change. The commits
  in between: `9a90dabb` (S1's bundle), `cd0ba776` and `30b096fc` (HANDOFF).
- **E5 S3 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e5_bench_S3.ipynb`; title
     **"E5 OGC replication gate S3"**.
  2. Attach **S1's output ("E5 OGC replication gate S1") and S2's output ("E5 OGC replication gate S2"), each pinned to
     its version**; **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel); and the private dataset
     **"E5p OGC source 49ccae72"**.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. Bring back `/kaggle/working/E5_bundle_S3.zip` (arcname `gn5/`).

### E5 S3 (2026-10-13)

- **S3 done:** `E5_bundle_S3.zip` (SHA-1 `52d45d15c641424f50f4797461354573fdc0e41d`) committed unchanged, data only, in
  `kaggle/gn_e5/S3/gn5/` (`88b5ebed`); 22 files, each checked against its zip entry (CSVs CR-insensitively), no OGC file
  name or hash, no author or committer line. The ten S1 and S2 files it carried are byte-identical to the committed
  S1 and S2 copies. S3 ran gsplat `cfedaeaa`; `30b096fc..cfedaeaa` touches only `kaggle/HANDOFF.md` and S2's data.
- **Dace's readings (a-k) of S3** checked against the bundle's files: all confirmed. Not yet in FINDINGS (Dace).
- **The verdict was run, not recorded:** `bench/gn/e5_verdict.py kaggle/gn_e5 --out <scratch>` over the three
  committed bundles (S1, S2, S3; carried rows merged as the code does: an identical row in bundles of the same attempt
  kept once, a different one refused). It ran without error. Its output is not committed and is not in PREREG or
  FINDINGS.
- **Next:** Dace's reading of the verdict; then FINDINGS section 19 (E5) and `bench/gn/check_s19.py`.

### FINDINGS section 19 and check_s19 (2026-10-13)

- **Commits, in order** (pytest before each with pipefail, a kept log and `GN_OGC_SRC` set; the ancestor check;
  fast-forward pushes): `de8690ca` (FINDINGS section 19, E5, alone, with its summary paragraph and Sources entry),
  `63fe6de0` (`bench/gn/check_s19.py` and its pytest test), then this flush. pytest 193 at `de8690ca`, 194 at
  `63fe6de0`.
- **Dace's reading of the verdict (a-g)** was checked against the files and confirmed in full before anything was
  written: an independent recompute (a scratch script importing none of `e5.py`, `e5_verdict.py` or `g2.py`;
  `numpy.polyfit` of degree 2) reproduced all 14 per-scene P1 and P2 values, both `P_bar`, both `SD_pool` and both
  `SE_noise` to 9 decimals. Of the secondaries' BD-PSNR values one differs in the ninth decimal (drjohnson `ogc_plain`
  against `c3dgs`, 0.113849736 against the combiner's 0.113849737); the section quotes secondaries to 4 decimals.
- **`check_s19.py`:** "FINDINGS section 19: 73 recomputed numbers, 263 numeric tokens checked, 0 failures" (exit 0). It
  recomputes every number from the three committed bundles through the combiner and its own `numpy.polyfit` BD, checks
  every numeric token of the section, its summary and its Sources entry, and failed each of three deliberate edits of
  the text (a P1 digit, the session-hours total, a host excess).
- **Next: the paper.**

### Paper prep: CLAIMS.md, E6's scope and draft, FINDINGS section 20 (2026-10-13)

- **Commits, in order** (pytest before each with pipefail, a kept log and `GN_OGC_SRC` set; the ancestor check;
  fast-forward pushes): `ab2e808e` (`paper/CLAIMS.md`, the claims ledger), `847e39ee` (FINDINGS section 20, alone),
  `8258a0b1` (`bench/gn/check_s20.py` and its pytest test), `67470710` (`paper/CLAIMS.md` updated from section 20), then
  this flush. pytest 194 at `ab2e808e` and `847e39ee`, 195 at `8258a0b1` and `67470710`.
- **FINDINGS section 20** reports, from E5's committed bundles and no new run: the pre-registered secondaries section 19
  left out (codewords used, index entropy, per-array bytes, fidelity per angle), bytes after fine-tuning, the quantizer
  records, the paper's Table 12 values `RELATED_WORK_OGC.md` holds, C3DGS's own evaluation, SSIM and LPIPS, and time per
  row. **`check_s20.py`:** "FINDINGS section 20: 100 recomputed numbers, 478 numeric tokens checked, 0 failures"; it
  failed each of three deliberate edits. E5's code (`e5.py`, `e5_verdict.py`, the job) is unchanged.
- **What it found:**
  - after fine-tuning OGC's `.npz` is still larger on five scenes and smaller on counter and kitchen, so section 19's
    after-fine-tuning lead is at unequal bytes;
  - fine-tuning re-fits OGC's AC int8 grid to its codebook (scale x 1.58-2.84);
  - the protocol gap is scene-dependent (kitchen 0.429 dB, bonsai 0.167, the rest 0.007-0.035), not train's;
  - note ii's fidelity at +40 degrees is infinite in every drjohnson row.
- **CLAIMS.md:** 48 rows (A 11, B 8, C 8, D 6, E 15). Gaps 1, 5, 6, 9 closed; 2 and 3 closed as far as the data go; 4
  still open.
- **E6 (read-only scope, then a draft):** a descriptive E6 on flowers and treehill, citing E5p's train rows with caveats.
  Amendment 19 is **drafted, not committed**: `F:\amendment19_draft.md`. **PENDING (Dace):** review of the draft and its
  eight flagged conflicts (flowers a declared development scene, Amendment 10; Amendment 17 c's "no claim rests on
  E5p"; train's forced-CPU j = 0 pair against Note 2 C1; treehill's start device against Amendment 16 note i; covered
  sizes at data factor 4; the "section 20's set" wording; the Kaggle title rule; the E6 job versus E5's unedited
  files). No E6 code, pins or run.
- **Next:** superseded by "Session 2026-10-13 (E5 verdict, s19, s20, CLAIMS, E6 plan)".

### Session 2026-10-13 (E5 verdict, s19, s20, CLAIMS, E6 plan)

- **E5:** S3's bundle `88b5ebed`; the verdict, by the combiner over S1-S3, **PASS**. FINDINGS section 19 `de8690ca`,
  `check_s19.py` `63fe6de0`; section 20 `847e39ee`, `check_s20.py` `8258a0b1`. `paper/CLAIMS.md` `ab2e808e`, then
  `67470710`: 48 rows; gaps 1, 5, 6 and 9 closed, 2 and 3 closed as far as the data go, 4 open, 13 new.
- **Scope check for more scenes (read-only, done):** only flowers is both untouched by E5's design and feasible under E5's
  memory model. treehill and train are design scenes (E5's settings come from them, Amendment 17 d). bicycle, garden and
  stump are excluded as infeasible under the model; bicycle's INRIA checkpoint was also rendered (E3p, E3r).
- **Decision (Dace): E6 has two parts,** pending a rework of the amendment:
  - **(a) descriptive:** flowers, treehill and train (**train rerun; E5p not cited**), E5's protocol plus fine-tuning at
    j = -1 and j = +1;
  - **(b) pre-registered:** fine-tuning curves on E5's seven scenes, with a primary P_FT = BD-PSNR(`ogc_gram_ft` against
    `c3dgs_ft`) in the form of E5's criteria. It is motivated by section 20 (bytes after fine-tuning): the
    after-fine-tuning lead is at unequal bytes.
- **The Amendment 19 draft:** `F:\amendment19_draft.md`, uncommitted. The next prompt reworks it to the two-part design;
  then a feasibility note (note 1), committed alone; then E6's code.
- **Settled from the draft review:**
  - flowers is a development scene (no "clean" label);
  - a separate `kaggle/gn_e6_scene.py`, with a test that pins its diff against E5's job;
  - E5's files stay byte-identical;
  - Kaggle titles "E6 OGC <part> S#", bundles `E6_bundle_S#.zip`, arcname `gn6/`.
- **Standing rules (unchanged):**
  - Dace's readings are confirmed against the files before anything enters the docs;
  - every amendment or note is committed alone, before its code;
  - the pytest gate before every commit: pytest's exit code with pipefail, a kept log, `GN_OGC_SRC` set, never alongside
    a dry run;
  - the ancestor check, then fast-forward pushes only; never rewrite pushed history;
  - no code changes between the sessions of one experiment unless a bug forces one;
  - never commit, push or bundle OGC's files; OGC's dataset stays private; paraphrase the author's email, never quote it;
  - no Gram-weighted VQ is proposed upstream (OGC's licence is noncommercial);
  - Kaggle titles "<ID> <name>", bundles "<ID>_bundle_S#.zip";
  - every number from result files or actual runs, never estimated or filled in.

### Amendment 19 and its note 1 (2026-10-13)

- **Commits, in order** (pytest before each with pipefail, a kept log and `GN_OGC_SRC=F:/ogc_restore/ogc-3dgs`, via
  `.venv/Scripts/python.exe -m pytest bench/gn/test_gn.py -q`; the ancestor check; fast-forward pushes):
  - `f7716485`: Amendment 19, alone. Gate log `F:\pytest_logs\gate_20261013_223518_amendment19.log`, 195 passed.
  - `0f77b0de`: Amendment 19 note 1, alone. Gate log `F:\pytest_logs\gate_20261013_224033_amendment19_note1.log`,
    195 passed.
  - then this flush.
- **Two gate runs failed before those, and nothing was committed on them:**
  - `gate_20261013_223444_amendment19.log`: the system Python lacks the `pytest_check` plugin that the repository's
    `pytest.ini` loads (`addopts = -p pytest_check`). Use `.venv`'s Python.
  - `gate_20261013_223852_amendment19_note1.log`: 1 failed. `test_e5_sessions_reproduce_amendment_17_note_4` reads
    every `| S<digit> |` table row from "### Amendment 17 Note 4" to the end of the file, so note 1's session table
    was read as Note 4's. The fix was in note 1's text, not the test: its first column reads "S1, (b)" and so on. Any
    later PREREG table must not start a row with `| S<digit> |`.
- **Amendment 19 (E6):**
  - **(a) descriptive,** on flowers, treehill and train (train rerun, E5p not cited): E5's protocol unchanged, plus
    fine-tuning of `c3dgs` and `ogc_gram` at j = -1 and j = +1. Three predictions, checked after the run: P1 > 0,
    P2 > 0, and BD-PSNR after fine-tuning below P1.
  - **(b) pre-registered,** on E5's seven scenes, in fresh processes (E5's j = 0 rows are not reused). Each process
    runs `c3dgs`, `ogc_gram` and both fine-tuned rows (no `ogc_plain`, `ogc_scalar` or `ogc_gram_ours`).
  - **(b)'s primary:** P_FT = BD-PSNR(`ogc_gram_ft` against `c3dgs_ft`), computed as E5's P1, with E5's three criteria
    and its verdict order.
  - **(b)'s disclosure:** the hypothesis was formed after seeing E5's results, and (b) makes no held-out claim.
  - **Section i:** no rule in 17 d or 18 treats E5's scenes as used up.
- **Note 1:**
  - **Covered sizes:** flowers 1257 x 828, 173 views (E2's 1256 x 828 plus one pixel of rounding; `images` at `-r -1`
    not covered, so it would be a drop); treehill 1267 x 832, 141 (E4q); train 980 x 545, 301 (E5p).
  - **Start devices:** all three start on the GPU. flowers and treehill read 14.93 GB of 15.64; Note 1's gap check
    would read 16.43 and 16.49, which is a stated risk.
  - **Host:** times the 1.094 miss, every pair is above 26.93 GB, so every session has one lane.
  - **Plan:** S1-S3 "E6 OGC FT-curves" (S1 playroom, counter, truck, 1,560 s spare at the high end; S2 drjohnson,
    room; S3 kitchen, bonsai), then S4-S5 "E6 OGC descriptive" (S4 flowers, train; S5 treehill). 25.20-42.98
    session-hours: at the high end, at least two weeks of Kaggle quota.
- **The draft file** `F:\amendment19_draft.md` now holds Amendment 19 as committed (without note 1). It is
  uncommitted, as before.
- **Next: E6's code** (Amendment 19 g):
  - `kaggle/gn_e6_scene.py`, with its pinned diff against `gn_e5_scene.py`;
  - `kaggle/e6_scenes.py`, with flowers' pins read from the archive's directory;
  - part (b)'s verdict module, importing `e5.py`;
  - part (a)'s reader;
  - E6's estimate and feasibility module, reproducing note 1's tables by test;
  - the notebook builder;
  - the dry run, alone.

### E6's code and dry run (2026-10-13)

- **flowers' header read, before any code** (Dace's step 0):
  - **The rule:** Amendment 15 d's header-read rule ("reading a scene's camera count, image sizes and splat count (from
    `cameras.json` and the `.ply` header), with no pixel, splat value, render or metric, does not count as touching
    the scene"). Amendments 16 a and 17 a protect only the seven gate scenes, and flowers is not one.
  - **`cfg_args`:** not named by the rule. It holds INRIA's training options, with no pixel, splat value, render or
    metric. Dace's step 0 asked for it.
  - **What was read** (`kaggle/gn_e6_flowers/header_read.py` and `.json`, 13 requests to INRIA's archive and 4 to the
    dataset zip's directory):
    - the archive's directory, matching E3p's, note i's and Amendment 16 note i's pins;
    - flowers' pins;
    - `cfg_args`: `images_4`, `resolution` 1, `sh_degree` 3, `eval` True, `white_background` False;
    - `cameras.json`: 173 cameras, all 5025 x 3312;
    - the `.ply` header: 3,636,448 splats, 62 properties.
  - **It matches note 1** (covered size up to 1257 x 828, not a drop). The compressed `.ply`
    member is 810,228,197 bytes (note 1 bounded the fetch by the uncompressed 901,840,636).
  - **Not in Amendment 19 g's words:** g said the pins come from the directory "with no member fetched". This read
    fetched `cameras.json` and `cfg_args` whole. **Recorded by Amendment 19 note 2** (`b7ad2329`, 2026-10-13, alone,
    before any E6 run; gate `gate_20261014_150744_a19_note2.log`, 203 passed): allowed by Amendment 15 d's rule, the
    values and pins, and note 1's covered size and start device stand.
- **Amendment 19 note 1, erratum** (`8ea6e0c9`, alone, before code). Note 1's part (a) pair sums for flowers used its
  peak at the uncovered `-r -1` size. The correct sums: flowers-treehill 41.81 GB (45.74 x 1.094), flowers-train 29.11
  (31.85). Every pair is still above 26.93 GB.
- **Commits, in order** (pytest before each through `.venv`'s Python with pipefail, a kept log in `F:\pytest_logs\` and
  `GN_OGC_SRC`; each commit's working tree held only its own files and tests; the ancestor check; fast-forward
  pushes):

  | Commit | What | Gate log | pytest |
  |---|---|---|---|
  | `8ea6e0c9` | Amendment 19 note 1, erratum | `gate_20261013_225537_a19_note1_erratum.log` | 195 |
  | `9f79e414` | `kaggle/e6_scenes.py`; `kaggle/gn_e6_flowers/` | `gate_20261013_230244_e6_scenes.log` | 197 |
  | `33e578fe` | `bench/gn/e6.py`, `e6_estimate.py`, `e6_feasibility.py`; `kaggle/e6_sessions.json` | `gate_20261013_230409_e6_verdict_estimate.log` | 201 |
  | `72e2efa7` | `kaggle/gn_e6_scene.py` | `gate_20261013_230532_e6_job.log` | 202 |
  | `0381f089` | `kaggle/build_gn_e6_bench.py`; `kaggle/gn_e6_bench_S1.ipynb` to `S5` | `gate_20261013_230706_e6_notebooks.log` | 203 |
  | `3fb985b4` | `bench/gn/dryrun/dryrun_gn_e6.py` | `gate_20261013_231558_e6_dryrun.log` | 203 |

- **The code:**
  - **E5's files are byte-identical to `f7716485`**, by test, with sha256: `e5_scenes`, `e5`, `e5_verdict`,
    `gn_e5_scene`, `e5_estimate`, `e5_feasibility`, `build_gn_e5_bench`, the three E5 notebooks, `e5_hooks` and
    `e5_data`. `check_s19` and `check_s20` pass.
  - **`gn_e6_scene.py` differs from `gn_e5_scene.py` only in pinned lines** (`test_gn_e6_scene_diff_is_pinned`):
    - the docstring's first sentence;
    - the two imports (`e6_estimate`, `e6_scenes`);
    - the meta's `scene_set` label, `processes_planned`, `rows` and `secondary_rows`;
    - the process loop, `wanted`, the process's rows, the fork config's rows, the primary rows of the attempt rule;
    - the summary's `scene_data` and pairs.
  - **E6's files keep E5's names** (`gn5_meta_*`, `gn5_results_*`, `gn5_attempt.json` with `"e6": true` and the
    part) inside `gn6/`.
  - **`bench/gn/e6.py`** reuses `e5.py`'s `pair_parts`, `criteria`, `curve`, `bd`, `j0_diffs`, `noise` and
    `per_scene_j0_mean` by import. Like E5's combiner, it enters every part (b) scene that is not dropped.
  - **The notebooks** are E5's cells by import, through counted exact substitutions.
- **The dry run** (`F:\pytest_logs\dryrun_20261013_231307_e6.log`, alone; exit 0, 154 s):
  - (0) the five notebooks are right;
  - (1) part (b) on a stand-in counter: 16 rows plus `uncompressed`, all ok, with no `ogc_plain`, `ogc_scalar` or
    `ogc_gram_ours`. The j = +-1 fine-tuned rows have `qa_at_save`, `codebook_int8` and `table_range`. `e6.py b`
    reads INCOMPLETE (n = 7, six scenes without stand-in rows) and computes counter's P_FT and SE_noise;
  - (2) part (a) on a stand-in flowers at `images_4`: 28 rows plus `uncompressed`. `e6.py a` gives P1, P2, P_FT and
    the predictions. The guard's estimates are `e6_estimate`'s.
  - The stand-in values (K 16, a toy model) mean nothing.
- **E6 S1 on Kaggle:**
  0. **Before the run:** Amendment 19, note 1, its erratum and note 2 are committed (`f7716485`, `0f77b0de`,
     `8ea6e0c9`, `b7ad2329`). The branch head must include `b7ad2329`.
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e6_bench_S1.ipynb`; title
     **"E6 OGC FT-curves S1"**.
  2. Attach **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel), and the private dataset **"E5p
     OGC source 49ccae72"**. There is no earlier E6 output, and S1 needs no E3p output (no train).
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. S1 runs playroom, counter, truck, one at a time (note 1: 22,812-37,620 s, 1,560 s spare at the high end).
  6. Bring back `/kaggle/working/E6_bundle_S1.zip` (arcname `gn6/`), and keep the session's output version: S2 ("E6
     OGC FT-curves S2") attaches it.

### E6 S1 (2026-10-14)

- **S1 done and ingested:** `E6_bundle_S1.zip` (sha256 `0433033223e77fa7effee69ed577283ca461f463adebf2fb0c992a66efbd97e9`,
  264,672 bytes): its 15 `gn6/` files committed unchanged, data only, in `kaggle/gn_e6/S1/gn6/` (`87cc6a59`). It ran
  gsplat `8f8295d5` (C3DGS `2a234af5`, OGC `49ccae72` from the URL); playroom, counter, truck, one at a time.
- **Bundle storage:**
  - the bundle's CSVs are stored with LF through `core.autocrlf`, as E5's are;
  - the 12 JSONs are byte-identical to the zip's entries, the 3 CSVs equal once CRLF is read as LF;
  - **the integrity reference is the zip's sha256,** not git's blob hashes.
- **Mechanics clean:**
  - 3 scenes x 17 rows (16 and `uncompressed`), all `ok`;
  - every process settled on its first attempt (attempt 0);
  - no OOM, deadline guard or cut, retry, NaN, deviation, failed or skipped step;
  - all on the GPU.
- **No P_FT yet.** S2 and S3 are pending. P_FT, BD and the verdict are read only after S1-S3, over all three bundles
  (Amendment 17 Note 2 C5, through Amendment 19 c). `per_scene_parts` in `gn5_summary_S1.json` was not opened.
- **Parked for E6's write-up (not findings yet;** checked against the bundle 2026-10-14, nothing in FINDINGS, CLAIMS or
  PREREG):
  a. **j = 0 rows against E5's:** `geometry_sha1` differs on all 24 rows (seeded C3DGS runs do not reproduce on the
     GPU, FINDINGS section 15). PSNR and bytes are within E5's own seed spread, except b.
  b. **truck's `ogc_gram_ft` bytes:** +145,273 (seed 0) and +147,929 (seed 1) against E5 (about 0.64%), almost all
     in `features_rest`. After fine-tuning `rest_scale` is 0.01856 against E5's 0.02180 (zero point -8 against -22);
     the quantizer state before fine-tuning is identical. This exceeds E5's seed spread for that row (7,990 bytes).
  c. **Fine-tuning re-fits the int8 AC quantizer:** `ogc_gram_ft`'s `rest_scale` grows much more than `c3dgs_ft`'s
     (counter j = -1: 0.00603 to 0.01694, against 0.00603 to 0.00673). `ogc_gram_ft`'s `.npz` changes by -1.2% to
     -10.7%, `c3dgs_ft`'s by -0.3% to +0.8%. This is a direct record of the mechanism sections 18 and 20 inferred.
  d. **playroom's `ogc_gram` PSNR is not monotone in j:** before fine-tuning j = 0 (29.8254) is below j = +1
     (29.8269); after it j = +1 (30.0429) is above j = 0 (30.0174) and j = -1 (30.0252).
  e. **Stale labels, kept unchanged** (Amendment 19 g): the summary's note cites `e5_verdict.py` (E6's tool is
     `bench/gn/e6.py b`), and the attempt file's amendment label omits note 2.
- **Next action: run E6 S2 on Kaggle.**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e6_bench_S2.ipynb`; title
     **"E6 OGC FT-curves S2"**.
  2. Attach:
     - **S1's output ("E6 OGC FT-curves S1"), pinned to its version;**
     - **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel);
     - the private dataset **"E5p OGC source 49ccae72"**.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. S2 runs drjohnson (images on the CPU, Note 1), then room: note 1's 19,176-35,149 s, 4,031 s spare at the high
     end.
  6. Bring back `/kaggle/working/E6_bundle_S2.zip` (arcname `gn6/`), and keep the session's output version: S3
     attaches S1's and S2's.

### E6 S2 (2026-10-15)

- **S2 done and ingested:** `E6_bundle_S2.zip` (sha256 `cc6403e7ffa34f3f6cfe5c7029d58e7f49628eae25b7a0d975bb4452cf43814f`,
  448,598 bytes): its 18 `gn6/` files committed unchanged, data only, in `kaggle/gn_e6/S2/gn6/` (`94551278`). It ran
  gsplat `9371e81f`. `8f8295d5..9371e81f` touches no code, notebook or `e6_sessions.json`, only HANDOFF and S1's data.
- **The bundle is cumulative, as E5's later sessions' were:**
  - S1's three scenes are carried: their results and metas are byte-identical to S1's zip;
  - `gn5_ogc_preflight.json` equals S1's apart from times;
  - `gn5_c3dgs_build.json` differs from S1's only in times and in build-log tail lines (pip's temporary directory
    names, one download-speed line). The build is ok with the same 7 deviations.
- **OGC text:** only the clone URL (in logged git commands and the source records' `url` / `path` fields, as in S1),
  with no source file and no author or committer line.
- **Mechanics clean:**
  - drjohnson and room have 17 rows each, all `ok`;
  - every process settled on its first attempt (attempt 0);
  - no OOM, deadline guard or cut, NaN, deviation, failed or skipped step;
  - drjohnson ran with its images on the CPU (Note 1), room on the GPU;
  - protocol ii used 33 and 39 test views;
  - the bytes fall with j for every row kind;
  - jobs: drjohnson 8,805 s, room 8,850 s.
- **No P_FT yet.** S3 is pending; P_FT, BD and the verdict are read only after S1-S3 (Amendment 17 Note 2 C5, through
  Amendment 19 c). `per_scene_parts` in `gn5_summary_S2.json` was not opened.
- **Parked for E6's write-up (not findings yet;** numbers only, checked against the bundles 2026-10-15):
  f. **`ogc_gram_ft` PSNR not monotone in j:**
     - drjohnson, protocol ii: j = -1 28.876079, j = 0 28.907097, j = +1 28.922992 (C3DGS's evaluation: 28.926117,
       28.929922, 28.951080);
     - room, protocol ii: j = 0 31.223841, j = +1 31.222271 (C3DGS's evaluation: 31.229155, 31.236128).
  g. **j = 0 seed spread (seed 0 minus seed 1), PSNR dB / bytes:**

     | Scene | `c3dgs` | `ogc_gram` | `c3dgs_ft` | `ogc_gram_ft` |
     |---|---|---|---|---|
     | E6 playroom | +0.01014 / +43,649 | +0.00244 / +4,104 | +0.01269 / +64,044 | +0.01881 / -1,656 |
     | E6 counter | +0.01440 / +9,719 | -0.00263 / +2,202 | +0.01743 / +2,152 | +0.09339 / +2,643 |
     | E6 truck | +0.01579 / +65,247 | +0.00056 / +8,915 | -0.00081 / +56,433 | -0.00011 / +5,334 |
     | E6 drjohnson | +0.01549 / +60,074 | -0.00433 / +4,194 | -0.03665 / +57,576 | -0.00167 / +15,914 |
     | E6 room | +0.00685 / +12,607 | -0.00302 / +3,363 | +0.02925 / +23,795 | +0.09010 / +5,411 |
     | E5 drjohnson | +0.02503 / +67,791 | +0.00277 / +11,867 | +0.01106 / +71,232 | -0.04282 / +19,383 |
     | E5 room | +0.00873 / +15,512 | -0.00031 / +6,142 | +0.05936 / +24,207 | +0.03104 / +20,065 |

  h. **PSNR_ii against C3DGS's evaluation, max |diff|:** E6 drjohnson 0.0500 (j = -1 `ogc_gram_ft`), room 0.0563 (j = -1
     `c3dgs`); E5 drjohnson 0.0601 (j = 0 seed 0 `ogc_gram_ft`), room 0.0623 (j = -1 `ogc_plain`).
  i. **"[scene] GN: N views, t s"** is `bench/gn/gn_metric.py:361` (`compute_gn`, every 20 views), run by E5's harness
     step `gn_pass16_full` (`kaggle/gn_e3r_scene.py`, `harness_phase` with `gn_kinds=("full",)` from `gn_e6_scene.py`).
     It accumulates the per-splat 16 x 16 metric that becomes OGC's `G` (Amendment 17 b) and note ii's coverage input;
     no GN-VQ code runs. E5's room and drjohnson logs print the same lines.
  j. **j = 0 against E5 (E6 minus E5):** `geometry_sha1` differs on all 16 rows. Outside E5's seed spread:
     - **bytes:** drjohnson `ogc_gram_ft` +29,308 (seed 0) and +32,777 (seed 1) against a spread of 19,383, mostly
       `features_rest` (+40,070 / +40,105). After fine-tuning `rest_scale` is 0.009288 / 0.009267 (zero point 17 / 18)
       against E5's 0.009701 / 0.009690 (23 / 23); before fine-tuning the quantizer state is identical;
     - **PSNR:**
       - drjohnson `ogc_gram` seed 0: -0.00739 against 0.00277;
       - drjohnson `c3dgs_ft`: -0.02932 and +0.01839 against 0.01106;
       - room `ogc_gram`: +0.00583 and +0.00854 against 0.00031.

       On these rows the quantizer state before fine-tuning is identical, and the arrays differ only by small amounts
       (`gaussian_indices` by up to 4,261 bytes).
     - All other rows are inside E5's spread.
  k. **Fine-tuning's per-array changes (seed 0), `.npz` and `rest_scale` before to after:**
     - **`ogc_gram`:**
       - drjohnson: -5.87% / -2.28% / -0.63% at j = -1 / 0 / +1; `features_rest` -2,299,547 / -704,249 / -161,913;
         `rest_scale` 0.00376 to 0.01027 / 0.00929 / 0.00754;
       - room: -7.51% / -4.55% / -1.26%; `features_rest` -1,567,646 / -743,951 / -165,912; `rest_scale` 0.00715 to
         0.01618 / 0.01712 / 0.01262;
     - **`c3dgs`:**
       - drjohnson: +0.66% / +0.07% / -0.10%; `features_rest` +255,417 / +89,934 / +44,240; `rest_scale` 0.00376 to
         0.00381 / 0.00382 / 0.00366;
       - room: +0.50% / +1.01% / +0.16%; `features_rest` +137,144 / +177,180 / +56,713; `rest_scale` 0.00715 to
         0.00760 / 0.00669 / 0.00688;
     - **both:** `scaling` shrinks by 94k-181k bytes, `rotation` grows by 110k-236k, `opacity` shrinks;
       `feature_indices`, `gaussian_indices` and `xyz` are unchanged.
- **Next action: run E6 S3 on Kaggle.**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e6_bench_S3.ipynb`; title
     **"E6 OGC FT-curves S3"**.
  2. Attach:
     - **S1's and S2's outputs ("E6 OGC FT-curves S1", "E6 OGC FT-curves S2"), each pinned to its version;**
     - **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel);
     - the private dataset **"E5p OGC source 49ccae72"**.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. S3 runs kitchen, then bonsai, both with images on the GPU: note 1's 20,479-31,876 s, 7,304 s spare at the high
     end.
  6. Bring back `/kaggle/working/E6_bundle_S3.zip` (arcname `gn6/`).
- **S3 readiness (checked 2026-10-15):**
  - the notebook `kaggle/gn_e6_bench_S3.ipynb` (sha256 `a8bdaa6f85d7f8d4ebf5ef911a9480727dc7c65b8feb726a62e69b3f7297e43e`)
    is unchanged since the dry run (last changed in `0381f089`; equal at `3fb985b4`), and the builder rebuilds it
    byte-identical;
  - `git diff --stat 8f8295d5..HEAD -- bench/ kaggle/*.ipynb kaggle/*.py kaggle/e6_sessions.json` is empty;
  - the notebook checks out the branch head at run time, so S3 runs this commit or a later one.

### E6 S3 (2026-10-18)

- **S3 done and ingested:** `E6_bundle_S3.zip` (sha256 `07ef79a8513a2ca11504706ea6dc4558e12bc78b1d95d0ec7a11a3ac0577eee3`,
  633,140 bytes): its 22 `gn6/` files committed unchanged, data only, in `kaggle/gn_e6/S3/gn6/` (`13a95aa1`). It ran
  gsplat `aaf7560b`; `8f8295d5..aaf7560b` touches no code, notebook or `e6_sessions.json`.
- **Cumulative, as S2:**
  - the five carried scenes' results and metas are byte-identical to S2's zip;
  - the preflight equals S2's apart from times;
  - the build record differs only in times, pip's temporary directory names and a download-speed line.
- **OGC text:** only the clone URL (logged git commands, the source records' `url` / `path`), with no source file and
  no author or committer line.
- **Mechanics clean:**
  - kitchen and bonsai have 17 rows each, all `ok`;
  - every process settled on attempt 0;
  - no OOM, deadline guard or cut, NaN, deviation, failed or skipped step;
  - both on the GPU;
  - protocol ii used 35 and 37 test views;
  - bytes and PSNR_ii fall with j for all four row kinds on both scenes;
  - jobs: kitchen 10,095 s, bonsai 8,115 s.
- **Parked for E6's write-up (not findings yet;** numbers only, checked against the bundles 2026-10-18):
  l. **PSNR_ii against C3DGS's evaluation** (`c3dgs_PSNR` minus `PSNR_ii`, median / min / max):

     | Scene | E6 S3 | E5 |
     |---|---|---|
     | kitchen | 0.4614 / 0.3213 / 0.4723 (max at j = +1 `ogc_gram`) | 0.4434 / 0.2965 / 0.4709 |
     | bonsai | 0.1907 / 0.1423 / 0.2589 (max at j = -1 `c3dgs_ft`) | 0.1578 / 0.1428 / 0.2406 |

     Bonsai's gap is not new: E5 had it, and section 20 reports it.
  m. **j = 0 seed spread (seed 0 minus seed 1), PSNR dB / bytes:**

     | Scene | `c3dgs` | `ogc_gram` | `c3dgs_ft` | `ogc_gram_ft` |
     |---|---|---|---|---|
     | E6 kitchen | +0.02535 / +64,278 | -0.00046 / +3,259 | -0.07142 / +70,761 | -0.00857 / +2,034 |
     | E6 bonsai | +0.01445 / +10,085 | +0.00750 / +4,509 | -0.00150 / +25,156 | -0.01395 / +7,252 |
     | E5 kitchen | +0.06756 / +73,174 | +0.03813 / +5,965 | +0.08568 / +73,412 | +0.03783 / +8,416 |
     | E5 bonsai | +0.01049 / +10,180 | +0.00430 / +5,209 | -0.02738 / +13,425 | -0.06501 / -445 |

  n. **j = 0 against E5 (E6 minus E5):** `geometry_sha1` differs on all 16 rows. Outside E5's seed spread:
     - **kitchen:**
       - `ogc_gram` seed 0: PSNR -0.04692 against 0.03813;
       - `c3dgs_ft` seed 0: -0.12635 against 0.08568;
       - `ogc_gram_ft`: PSNR -0.09288 / -0.04648 against 0.03783, bytes -19,239 / -12,857 against 8,416 (largest arrays
         `scaling_factor` -14,908 / -9,493);
       - `rest_scale` after fine-tuning 0.014752 / 0.014703 (zero point -15) against E5's 0.014702 / 0.014682 (-14);
     - **bonsai:**
       - `ogc_gram_ft` bytes +20,749 / +13,052 against 445, from `features_rest` (+20,908 / +15,531);
       - `rest_scale` after fine-tuning 0.012045 / 0.012059 (zero point -13) against E5's 0.012344 / 0.012286 (-10);
     - before fine-tuning the quantizer state is identical on every row; all other rows are inside E5's spread.
  o. **Fine-tuning's per-array changes (seed 0), `.npz` and `rest_scale` before to after (j = -1 / 0 / +1):**
     - **`ogc_gram`:**
       - kitchen: -6.41% / -3.70% / -1.01%; `features_rest` -1,932,543 / -757,070 / -172,092; `rest_scale` 0.00602 to
         0.01182 / 0.01475 / 0.01587;
       - bonsai: -7.83% / -3.11% / -1.68%; `features_rest` -1,570,963 / -429,803 / -184,516; `rest_scale` 0.00674 to
         0.01443 / 0.01205 / 0.01362;
     - **`c3dgs`:**
       - kitchen: -0.07% / -0.05% / -0.11%; `features_rest` -10,049 / +11,518 / +7,319; `rest_scale` 0.00602 to
         0.00657 / 0.00659 / 0.00665;
       - bonsai: +0.13% / -0.04% / +0.13%; `features_rest` +11,104 / +11,954 / +43,297; `rest_scale` 0.00674 to
         0.00740 / 0.00743 / 0.00656;
     - **both:** `scaling` shrinks by 51k-81k bytes, `rotation` grows by 51k-88k, `opacity` shrinks.
- **Part (b)'s verdict: computed, awaiting Dace's reading; not yet in FINDINGS, CLAIMS or PREREG.**
  - **How:** `bench/gn/e6.py b kaggle/gn_e6` over the three bundles S1-S3 (rows merged as E5's combiner does: an
    identical carried row kept once). The JSON went to the session's scratchpad, not the repository.
  - **The tool's line:** "E6 part (b): PASS (n = 7; dropped -; no incomplete reason)":
    - `P_bar` 0.04249073118821539;
    - positive 6 of 7 (need 5);
    - `SE_noise` 0.008700929983529681 (`SD_pool` 0.0325558989446767);
    - criteria 1-3 all True.
  - **Per-scene P_FT:** bonsai 0.062187712, counter 0.105805442, drjohnson -0.004616264, kitchen 0.012493186,
    playroom 0.048257314, room 0.056026648, truck 0.017281080.
  - **Independent check:** the sessions' `per_scene_parts` and a separate `numpy.polyfit` recompute from the CSVs
    agree with the tool to at most 2.7e-12 per scene, and `D_sp`, `P_bar` and `SE_noise` exactly.
  - **P1 replicated (report only):** `P_bar` 0.35560294352698846, positive 7 of 7.
- **Next:** Dace's reading of part (b)'s verdict; then FINDINGS (E6 part (b)) and its checker; then S4-S5 (part (a)).

### E6 part (b) closed (2026-10-18)

- **Dace's reading of part (b)'s verdict** was checked against the bundles before anything was written (the R0-R6
  report, read-only).
- **Commits, in order** (pytest before each through `.venv`'s Python with pipefail, a kept log in `F:\pytest_logs\` and
  `GN_OGC_SRC`; the ancestor check; fast-forward pushes to `fork`):

  | Commit | What | Gate log | pytest |
  |---|---|---|---|
  | `6bd340a0` | FINDINGS section 21, alone, with its summary paragraph and Sources entry | `gate_20261018_190434_findings_s21.log` | 203 |
  | `251c305c` | `bench/gn/check_s21.py` and its pytest test | `gate_20261018_190623_check_s21.log` | 204 |
  | `4686acc0` | FINDINGS section 22, alone, with its summary paragraph and Sources entry | `gate_20261018_190936_findings_s22.log` | 204 |
  | `faedf2dd` | `bench/gn/check_s22.py` and its pytest test | `gate_20261018_191111_check_s22.log` | 205 |
  | `faa99c55` | `paper/CLAIMS.md`: group F (F1-F11), Gap 2 closed, conflict 3 extended; 59 rows | `gate_20261018_191353_claims_s21_s22.log` | 205 |

- **The checkers' results:**
  - **`check_s21.py`:** "52 recomputed numbers, 176 numeric tokens checked, 0 failures". It recomputes P_FT, P1 and every
    BD with its own `numpy.polyfit` fit (not `e6.py`'s or `g2`'s), checks the tool's output and the sessions'
    `per_scene_parts` against that, and reads each scene from the session that ran it (later copies byte-identical).
    It failed a deliberate one-digit edit of the text.
  - **`check_s22.py`:** "88 recomputed numbers, 221 numeric tokens checked, 0 failures".
- **Section 21 (pre-registered):** part (b) passes:
  - P_FT `P_bar` 0.0425 dB, positive on 6 of 7 (drjohnson -0.0046), `P_bar` = 4.9 x `SE_noise` (seed noise only);
  - not a held-out claim (19 c's disclosure);
  - secondaries: P1 replicated 0.3556 dB (7 of 7; E5 0.3558); bytes after fine-tuning and BD-rate, which is not
    interpretable on room, truck, drjohnson and playroom (shared PSNR range below 0.1 dB); quantizer records on all 56
    fine-tuned rows.
- **Section 22 (descriptive, not pre-registered):**
  - leave-one-out: all pass, 6 of 7 at exactly 5;
  - SD across scenes 0.0373, t = 3.0;
  - P_FT / P1 replicated 0.1195 as a ratio of means, over different byte ranges;
  - the same-bytes counterfactual: +0.0458 against +0.0425;
  - the per-j PSNR difference rises with j on all seven scenes;
  - the AC grid re-fit: `ogc_gram_ft` x 1.59 to 3.16, `c3dgs_ft` x 0.80 to 1.13;
  - cross-run SD 0.0085 against `SD_pool` 0.0326;
  - mechanics notes.
- **Corrections to the parked items above** (found while writing section 22; the documents carry the corrected values):
  - **S1's item a** said S1's j = 0 rows were within E5's seed spread except truck's `ogc_gram_ft` bytes. Against each
    row kind's own E5 spread, playroom's `ogc_gram_ft` bytes (seed 0, -14,300 against 10,939) and four S1 PSNR rows
    (counter `ogc_gram` seed 1; playroom `ogc_gram` seeds 0 and 1) are also outside it. Section 22 f lists every row.
  - **S3's item l** gave the evaluator gap's "median" as the upper middle of 16 values. The medians are kitchen 0.4597 (E5
    0.4414) and bonsai 0.1777 (E5 0.1575). The ranges were right.
  - **Item e (S1)** gave `ogc_gram_ft`'s `.npz` change as -1.2% to -10.7% on S1's scenes. Over all seven scenes and four
    processes it is -10.68% to -0.63%, and its AC scale x 1.59 to 3.16 (not "x 2-3").
- **Next action: run E6 S4 on Kaggle** (part (a), descriptive).
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e6_bench_S4.ipynb`; title
     **"E6 OGC descriptive S4"**.
  2. Attach:
     - **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel);
     - the private dataset **"E5p OGC source 49ccae72"**;
     - **"E3p INRIA pilot"** (the E3p notebook output; `e3p_inria/train/`, train's three members, each re-checked by
       size and CRC32).

     No part (b) output is attached: S4 restores only part (a) outputs.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. S4 runs flowers (`images_4`, at most 1257 x 828 and 173 views covered; note 1 and note 2), then train, both with
     images on the GPU: note 1's 16,518-28,386 s, 10,794 s spare at the high end.
  6. Bring back `/kaggle/working/E6_bundle_S4.zip` (arcname `gn6/`), and keep the session's output version: S5 attaches
     it.
- **S4 and S5 readiness (checked 2026-10-18):**
  - **S4:** "E6 OGC descriptive S4", `kaggle/gn_e6_bench_S4.ipynb` (sha256
    `7e8667adb1986621c7a8bf20a2fea05ba8a8e2543a7a36157b2ab411e6bf6f57`); flowers, then train.
  - **S5:** "E6 OGC descriptive S5", `kaggle/gn_e6_bench_S5.ipynb` (sha256
    `cbf16e3a457ea1389895afb44ed46607475e08644f3db3ae24a8addbb457434f`); treehill, on the GPU (note 1's 9,649-19,587 s,
    19,593 s spare). It attaches S4's output (pinned), the E5p attempt 2 output and the private dataset.
  - **Both notebooks** are unchanged since the dry run (last changed in `0381f089`; equal at `3fb985b4`).
  - **Code diff:** `git diff --stat 8f8295d5..HEAD -- bench/gn/e6*.py bench/gn/e5*.py kaggle/*.ipynb kaggle/*.py
    kaggle/e6_sessions.json` is empty. Since `8f8295d5`, `bench/` gained only `check_s21.py`, `check_s22.py` and their
    tests, which the job does not import.
  - **Part (a)'s predictions** are committed before any part (a) data: PREREG_GN.md Amendment 19 b (the
    "**Predictions**" list: P1 > 0, P2 > 0, the BD-PSNR after fine-tuning below P1), in `f7716485`.

### Before E6 S4: rules for part (a)'s ingest (2026-10-18)

- **The code-identity rule for S4 and S5, narrowed.** At ingest,
  `git diff --stat 8f8295d5..<the session's gsplat commit> -- bench/ kaggle/*.ipynb kaggle/*.py kaggle/e6_sessions.json`
  may list only `bench/gn/check_s21.py`, `bench/gn/check_s22.py` and their two tests in `bench/gn/test_gn.py`. **Anything
  else: STOP.** The run path does not import them (checked 2026-10-18, below).
  - **grep:** the only references to `check_s21` / `check_s22` in the repository's `.py` and `.ipynb` files are the two
    scripts themselves (`check_s22` imports `check_s21`) and their two tests in `test_gn.py`. The one other module that
    imports `test_gn` is `bench/gn/dryrun/dryrun_gn_e4q.py`, E4q's dry run, which no E6 path runs.
  - **Import trace** (`.venv`'s Python, the repository root, `kaggle/` and `bench/gn/` on the path):
    - what was imported: `gn_e6_scene`, `e6`, `e6_scenes`, `e6_estimate`, `build_gn_e6_bench`, the job's own imports, the
      C3DGS wrapper (`e3q_c3dgs_run`) and hooks (`e3r_hooks`, `e4p_hooks`, `e4q_hooks`, `e5_hooks`), `ogc_derived`, and
      every module the S4 and S5 notebooks' code cells import (`e4p_ogc`, `e5`, `e6_scenes`, `gn_e6_scene` and the
      standard library);
    - the result: 1,631 modules loaded and none of `check_s21`, `check_s22` or `test_gn`;
    - `python -X importtime` of `gn_e6_scene`, `e6` and `build_gn_e6_bench` lists neither either
      (`F:\pytest_logs\importtime_e6_runpath.log`).
- **Part (a), per bundle: mechanics only.** Each of S4's and S5's bundles gets an ingest and a mechanics check, like
  S1-S3's. **Part (a)'s three predictions** (PREREG_GN.md Amendment 19 b, the "**Predictions**" list at L3472-3480, in
  `f7716485`: P1 > 0, P2 > 0, the BD-PSNR after fine-tuning below P1) **are checked only after both S4 and S5 are
  in**, by `bench/gn/e6.py a`. They are not criteria, and part (a) has no verdict.
- **Housekeeping (Dace):** delete `F:\tmp_findings_bak.md`, a scratch copy of FINDINGS made during section 21's checker
  test; a safety check kept the session from deleting it.
- **Expected wall time** (setup included):
  - **S4 (flowers, train):** note 1 gives 4.71-8.00 h. Scaled by E6's observed jobs (each S1-S3 job at 0.792-1.072 of
    the model's low end) and S1-S3's setups (442-500 s), 3.76-5.06 h.
  - **S5 (treehill):** note 1 gives 2.80-5.56 h; scaled the same way, 2.25-3.01 h.

### E6 S4 (2026-10-19)

- **S4 done and ingested:** `E6_bundle_S4.zip` (sha256 `043bfaf3d2a0102fcacd880fcbf13ebc5c8610497a143d008581531767c54fee`,
  271,477 bytes): its 12 `gn6/` files committed unchanged, data only, in `kaggle/gn_e6/S4/gn6/` (`9ce9b36e`; gate
  `gate_20261019_141951_e6_s4_bundle.log`, 205 passed). Part (a), not cumulative (no part (b) scene carried).
- **Code identity (the narrowed rule):** S4 ran gsplat `bef7ef60`; `git diff --stat 8f8295d5..bef7ef60 -- bench/
  kaggle/*.ipynb kaggle/*.py kaggle/e6_sessions.json` lists only `check_s21.py`, `check_s22.py` and their two tests.
- **OGC text:** only the clone URL (logged git commands, the source records' `url` / `path`), no source file, no author
  or committer line. OGC's code came from the URL (`49ccae72`).
- **Mechanics clean:**
  - flowers and train have 29 rows each (7 row kinds x 4 processes, and `uncompressed`), all `ok`;
  - every process settled on attempt 0, on the GPU (both scenes start and stay on `cuda`);
  - no OOM, deadline guard or cut, retry, NaN, deviation, C3DGS evaluation error, failed or skipped step (165 steps per
    scene, all ok); labels survived in every fine-tuned row;
  - `cfg_args`: `sh_degree` 3, `eval` True, `white_background` False on both; loaded sizes flowers 1256 x 828 (173
    views, inside note 1's 1257 x 828), train 980 x 545 (301); camera-frame and split checks passed; protocol ii used
    22 and 38 test views;
  - one Kaggle image (Python 3.13.15, torch 2.11.0+cu128, cuDNN 91900, driver 580.178.04), the wheel restored;
  - jobs: flowers 9,600 s, train 6,810 s; setup (preflight, restore, install, C3DGS build) 400.7 s.
- **Not read:** `per_scene_parts` in `gn5_summary_S4.json`; no P1, P2, P_FT or BD value. Part (a)'s predictions are
  checked only after S5, by `bench/gn/e6.py a`.
- **Parked for E6 part (a)'s write-up (not findings yet;** numbers only, checked against the bundle 2026-10-19):
  p. **Monotone in j (seed 0):** `.npz` bytes fall with j for all 7 row kinds on both scenes. flowers: protocol ii
     and C3DGS's PSNR fall with j for all 7. train: C3DGS's PSNR falls for all 7; protocol ii falls for the 5
     unfine-tuned kinds but not for `c3dgs_ft` (21.1845 / 21.3464 / 21.2993) or `ogc_gram_ft` (21.3044 / 21.3218 /
     21.1508).
  q. **`ogc_gram_ours` equals `ogc_gram`** in all 4 processes of both scenes: `.npz` bytes, every array's bytes,
     protocol ii and C3DGS's PSNR identical (as in E5p and E5, Amendment 18 d).
  r. **Evaluator gap** (`c3dgs_PSNR` minus `PSNR_ii`, 28 compressed rows): flowers median 0.0110 (-0.0094 to
     +0.0190); train median 0.4834 (0.3098 to 0.5292). train's unfine-tuned rows 0.4642-0.5119; fine-tuned rows
     j = -1 / 0 seed 0 / 0 seed 1 / +1: `c3dgs_ft` 0.5292 / 0.3513 / 0.3865 / 0.3098, `ogc_gram_ft` 0.4719 / 0.3635 /
     0.4783 / 0.5156. E5p train (`8eadc81e`): median 0.4829 (0.3670 to 0.5116).
  s. **Fine-tuning gain** (ft minus pre-FT, same j and seed), protocol ii / C3DGS's, j = -1 / 0 seed 0 / 0 seed 1 / +1:
     - flowers `c3dgs`: +0.1427 / +0.2424 / +0.2494 / +0.2883 and +0.1359 / +0.2259 / +0.2379 / +0.2724;
     - flowers `ogc_gram`: +0.0890 / +0.0945 / +0.0884 / +0.1149 and +0.0838 / +0.0859 / +0.0959 / +0.0943;
     - train `c3dgs`: +0.0374 / +0.3434 / +0.3600 / +0.4552 and +0.0623 / +0.1828 / +0.2417 / +0.2741;
     - train `ogc_gram`: +0.1017 / +0.1544 / +0.1060 / +0.0192 and +0.0916 / +0.0306 / +0.1088 / +0.0514.
     Per test view, train's fine-tuning moves protocol ii by up to -2.135 / +3.389 dB (views 31 and 33 in most
     rows); flowers' by -0.219 / +0.510. E5p's train fine-tuned rows show the same per-view swings (-2.310 / +3.470).
  t. **j = 0 seed spread** (seed 0 minus seed 1), PSNR_ii dB / bytes:
     - flowers: `c3dgs` +0.00502 / +67,853; `ogc_plain` -0.00012 / +18,751; `ogc_scalar` +0.00020 / +18,751; `ogc_gram`
       and `ogc_gram_ours` -0.00017 / +18,751; `c3dgs_ft` -0.00207 / +65,979; `ogc_gram_ft` +0.00590 / +16,563;
     - train: `c3dgs` +0.00806 / +21,498; `ogc_plain` -0.00264 / +1,675; `ogc_scalar` -0.00294 / +1,675; `ogc_gram` and
       `ogc_gram_ours` -0.00257 / +1,675; `c3dgs_ft` -0.00847 / +42,265; `ogc_gram_ft` +0.04579 / +1,591;
     - E5p train (seed 1 on the CPU, so seed and device differ): `c3dgs_ft` -0.12808 / +26,597, `ogc_gram_ft` +0.10997 /
       +4,363; the unfine-tuned kinds -0.00213 to +0.00845.
  u. **train against E5p attempt 2** (`8eadc81e`; E6 minus E5p, same config): `uncompressed` protocol ii identical
     (21.293174643265573); the 20 unfine-tuned rows within 0.00146 dB and 659 bytes; fine-tuned rows `p0_c3dgs_ft`
     +0.18995 dB / +6,972, `p0_ogc_gram_ft` -0.09386 / -7,126, `p1_c3dgs_ft` +0.07033 / -8,696, `p1_ogc_gram_ft`
     -0.02968 / -4,354 (E5p's p1 on the CPU). flowers has no earlier C3DGS run.
  v. **Fine-tuning's per-array changes (seed 0), `.npz` and `rest_scale` before to after (j = -1 / 0 / +1):**
     - flowers `ogc_gram`: -1.32% / -0.63% / -0.10%; `features_rest` -661,019 / -257,848 / -71,975; `rest_scale`
       0.00767 to 0.01060 / 0.01231 / 0.01231; `c3dgs`: +0.52% / +0.49% / +0.24%; `features_rest` +146,150 / +128,708 /
       +51,346; `rest_scale` 0.00767 to 0.00803 / 0.00703 / 0.00664;
     - train `ogc_gram`: -11.57% / -7.57% / -2.53%; `features_rest` -2,296,807 / -1,066,839 / -272,238; `rest_scale`
       0.00688 to 0.02058 / 0.02443 / 0.01913 (x2.99 / 3.55 / 2.78); `c3dgs`: +0.38% / +0.48% / +0.16%; `features_rest`
       +78,690 / +79,471 / +43,160; `rest_scale` 0.00688 to 0.00751 / 0.00713 / 0.00668;
     - both: `scaling` -188k to -195k bytes, `rotation` +162k to +231k; `xyz`, `feature_indices`, `gaussian_indices`
       unchanged.
  w. **`ogc_gram_ft` / `c3dgs_ft` bytes**, j = -1 / 0 seed 0 / 0 seed 1 / +1: flowers 1.0206 / 1.0422 / 1.0438 /
     1.0538 (before 1.0396 / 1.0539 / 1.0555 / 1.0574); train 0.8992 / 0.9512 / 0.9540 / 1.0177 (before 1.0206 /
     1.0341 / 1.0355 / 1.0458). train's j = -1 and j = 0 are below the gate scenes' j = -1 minimum (0.9209, section 21).
     train's AC scale x 3.54-3.55 at j = 0 is above the gate scenes' maximum (x 3.16, section 22 e).
  x. **A stale label, kept:** `gn5_attempt.json` names "Amendment 19; note 1 and its erratum" (no note 2), as S1-S3.
- **Next action: run E6 S5 on Kaggle** (part (a), descriptive).
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e6_bench_S5.ipynb`; title
     **"E6 OGC descriptive S5"**.
  2. Attach:
     - **S4's output ("E6 OGC descriptive S4"), pinned to its version;**
     - **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel);
     - the private dataset **"E5p OGC source 49ccae72"**.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. S5 runs treehill (`images_4`, 1267 x 832, 141 views), images on the GPU: note 1's 9,649-19,587 s.
  6. Bring back `/kaggle/working/E6_bundle_S5.zip` (arcname `gn6/`).
- **S5 readiness (checked 2026-10-19):** `kaggle/gn_e6_bench_S5.ipynb` sha256
  `cbf16e3a457ea1389895afb44ed46607475e08644f3db3ae24a8addbb457434f`, unchanged since `0381f089`; the narrowed
  code-identity rule holds at this commit (only the S4 data and this file changed since `bef7ef60`). At S5's ingest, the
  rule applies to S5's gsplat commit, and part (a)'s predictions are checked after it with `bench/gn/e6.py a`.

### E6 S5 (2026-10-20)

- **S5 done and ingested:** `E6_bundle_S5.zip` (sha256 `a2fa86040a64c35976cc71ea47d936122cc1801faa758089e97c325024f762df`,
  375,002 bytes): its 13 `gn6/` files committed unchanged, data only, in `kaggle/gn_e6/S5/gn6/` (`6ff4877e`; gate
  `gate_20261020_163503_e6_s5_bundle.log`, 205 passed). The prompt expected 15 files: earlier sessions' log tails are
  never carried (S2 18 files, S3 22 on the same rule), so 13 is the pattern. flowers' and train's results and metas are
  byte-identical to S4's zip.
- **Code identity (the narrowed rule):** S5 ran gsplat `eb0e0189`; `8f8295d5..eb0e0189` over the rule's paths lists
  only `check_s21.py`, `check_s22.py` and their two tests.
- **OGC text:** only the clone URL and the dataset's source paths; no source file, no author or committer line. OGC's
  code came from the URL.
- **Mechanics clean (treehill):**
  - 29 rows, all `ok`; every process settled on attempt 0, on `cuda`; no OOM, deadline guard or cut, retry, NaN,
    deviation, C3DGS evaluation error, failed or skipped step (165 steps, all ok); labels survived in every fine-tuned
    row;
  - `cfg_args` `images_4`, `sh_degree` 3, `eval` True, `white_background` False; loaded 1267 x 832, 141 views (note 1's
    covered size); camera-frame and split checks passed; protocol ii used 18 test views;
  - one image, as S4; job 9,990 s; setup (preflight, restore, install, C3DGS build) 486.4 s;
  - protocol ii of the uncompressed model 22.312633832295734, E4q's treehill row to 4 decimals (22.3126).
- **Parked for E6 part (a)'s write-up (not findings yet;** numbers only, checked against the bundle 2026-10-20):
  y. **Monotone in j (seed 0):** bytes, protocol ii and C3DGS's PSNR all fall with j for all 7 row kinds.
     `ogc_gram_ours` equals `ogc_gram` in all 4 processes (bytes, every array, both PSNRs).
  z. **Evaluator gap** (`c3dgs_PSNR` minus `PSNR_ii`) is negative on all 28 compressed rows: median -0.0245, -0.0489 to
     -0.0010; fine-tuned rows -0.0489 to -0.0344, unfine-tuned -0.0343 to -0.0010. Every other E6 scene's median is
     positive (flowers 0.0110, train 0.4834; part (b) section 21/22).
  aa. **Fine-tuning gain**, protocol ii / C3DGS's, j = -1 / 0 seed 0 / 0 seed 1 / +1: `c3dgs` +0.1091 / +0.2001 /
     +0.2290 / +0.2722 and +0.0871 / +0.1699 / +0.2059 / +0.2430; `ogc_gram` +0.0859 / +0.0746 / +0.0902 / +0.0894 and
     +0.0606 / +0.0570 / +0.0778 / +0.0705.
  ab. **j = 0 seed spread** (seed 0 minus seed 1), PSNR_ii / bytes: `c3dgs` +0.00427 / +60,863; `ogc_plain` +0.00047,
     `ogc_scalar` +0.00029, `ogc_gram` and `ogc_gram_ours` +0.00095 (all +8,357); `c3dgs_ft` -0.02459 / +70,864;
     `ogc_gram_ft` -0.01458 / -2,258.
  ac. **Fine-tuning's per-array changes (seed 0), j = -1 / 0 / +1:** `ogc_gram` `.npz` -4.90% / -1.09% / -0.26%,
     `features_rest` -2,342,584 / -400,794 / -101,703, `rest_scale` 0.00742 to 0.01681 / 0.01398 / 0.01376 (x2.27 /
     1.89 / 1.86); `c3dgs` +0.57% / +0.43% / +0.22%, `features_rest` +143,209 / +101,826 / +54,555, `rest_scale` 0.00742
     to 0.00793 / 0.00725 / 0.00641. `ogc_gram_ft` / `c3dgs_ft` bytes 0.9853 / 1.0401 (seed 1 1.0423) / 1.0548, before
     1.0420 / 1.0561 (1.0577) / 1.0598.
- **Part (a) computed, awaiting Dace's reading; not yet in FINDINGS, CLAIMS or PREREG.**
  - **How:** `bench/gn/e6.py a` over a scratch root holding only `S4/` and `S5/` (bundles S4, S5); the same over
    `kaggle/gn_e6` (S1-S5) gives identical per-scene output. JSON in the session's scratchpad, not the repository.
  - **The tool's lines:** flowers P1 0.1239132064489453, P2 0.06924976954330893, P_FT 0.034106008276629615; treehill
    P1 0.02506197418038251, P2 0.002488066754541963, P_FT -0.026188422564282634; train P1 0.129723405087498, P2
    0.06493792256322709, P_FT -0.006561561332006164. All three predictions hold on all three scenes (prediction 3 as
    r(P_FT) < r(P1), so it holds with P_FT negative on treehill and train). No value missing.
  - **The secondaries' BD-PSNR:** `ogc_scalar` vs `ogc_plain` flowers +0.0688, treehill +0.1027, train +0.0088;
    `ogc_plain` vs `c3dgs` -0.0137, -0.0779, +0.0573.
  - **Independent check:** a separate `numpy.polyfit` script (no `e5` / `e6` / `g2` import) reproduces every BD-PSNR
    against the tool and the sessions' `per_scene_parts` (S4 for flowers and train, S5 for treehill) to at most 6.5e-12
    (flowers 6.4e-12, train 2.2e-12, treehill 6.5e-12), and every BD-rate to at most 2.3e-7 percentage points.
  - **Descriptive, computed for the reading:** P_FT with j = 0 seed 1 in place of seed 0: flowers +0.0232, train
    -0.0481, treehill -0.0423. The fine-tuned pair's PSNR difference at j = -1 / 0 / +1 rises with j on flowers only
    (+0.0352 / +0.0795 / +0.1203); train +0.1199 / -0.0246 / -0.1485; treehill -0.0141 / -0.0200 / -0.0081. The same-bytes
    counterfactual: flowers +0.0544, train +0.0019, treehill -0.0222. Train against E5p (`8eadc81e`): P1 +0.1292 (E6
    -E5p +0.0005), P2 +0.0641 (+0.0008); P_FT not computable for E5p (no fine-tuned rows at j = +-1); with E5p's seed-0
    fine-tuned rows at j = 0 in place of E6's, train's P_FT reads +0.2209.
- **Next:** Dace's reading of part (a); then FINDINGS (E6 part (a), descriptive) and its checker; then CLAIMS.
  **Done:** see "E6 closed (2026-10-20)".

### E6 closed (2026-10-20)

- **Dace's reading of part (a)** (R1-R7) was checked against the files before anything was written. R6 and the opening
  paragraph were disputed and corrected first (the work stopped after step 1, as asked); Dace accepted the corrections.
- **Commits, in order** (pytest before each through `.venv`'s Python with pipefail, a kept log in `F:\pytest_logs\` and
  `GN_OGC_SRC`; the ancestor check; fast-forward pushes to `fork`):

  | Commit | What | Gate log | pytest |
  |---|---|---|---|
  | `0049d81f` | FINDINGS section 23, alone, with its summary paragraph and Sources entry | `gate_20261020_165057_findings_s23.log` | 205 |
  | `52b6ab0c` | `bench/gn/check_s23.py` and its pytest test | `gate_20261020_165247_check_s23.log` | 206 |
  | `eb4d6620` | `paper/CLAIMS.md`: group G (G1-G8), F8 scoped to the gate scenes, conflict 3 extended; 67 rows | `gate_20261020_165500_claims_s23.log` | 206 |

- **The checkers:** `check_s23.py`: "90 recomputed numbers, 226 numeric tokens checked, 0 failures". It recomputes every
  BD with `check_s21.py`'s polyfit fit beside the tool (`bench/gn/e6.py a`) and the sessions' `per_scene_parts`, checks
  S5's carried copies against S4's, asserts the quoted PREREG lines (L3472-3480, L3434-3435), and failed each of three
  deliberate edits (a seed-1 P_FT digit, an added number, a per-j difference). `check_s19` to `check_s22` pass unchanged
  (73 / 100 / 52 / 88 recomputed numbers, 0 failures each).
- **Section 23 (descriptive, no criterion):** all three predictions held on flowers, treehill and train; P_FT +0.0341 /
  -0.0262 / -0.0066 (prediction 3 held on treehill and train with P_FT below 0); train's P_FT not interpreted (its
  fine-tuned points move by up to 0.19 dB across runs; E5p's j = 0 point moves it by +0.2274); treehill's stays negative
  with j = 0 seed 1; train's unfine-tuned BDs within 0.001 dB of E5p's; 8 of 21 BD-rates interpretable; the per-j
  difference after fine-tuning rises with j on flowers only.
- **Section 22 d was not edited.** FINDINGS sections are not rewritten after they are checked; section 23 e states that
  22 d's pattern held on flowers but not on train or treehill, and CLAIMS F8's scope column now limits it to the gate
  scenes (G5).
- **Numbers corrected between the reports in chat and the documents:**
  - R6's count: 8 of 21 BD-rates are interpretable, not 9 (the step 1 report miscounted its own list of 3 + 4 + 1);
  - R2's change: +0.2274 (Dace's +0.2275);
  - **S4's parked item s** gave train's per-view fine-tuning swing as up to -2.135 / +3.389 dB; the maximum is +3.477
    (`p1_ogc_gram`, view 33). Section 23 a has the corrected range;
  - **S4's parked item w** said train's j = 0 byte ratios (0.9512, 0.9540) are below the gate scenes' j = -1 minimum
    (0.9209); they are not. Train's j = -1 ratio (0.8992) is below the gate scenes' j = -1 minimum, and its j = 0 ratios
    are below the gate scenes' j = 0 minimum (0.9851). Section 23 has the corrected comparison.
- **E6 is closed.** Part (b) passed (section 21) with its descriptive section 22; part (a) is described in section 23.
  Nothing in PREREG changed.
- **Next action: none queued; awaiting Dace.**

### Amendment 20 note 1 and E7's build (2026-10-20)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `c493dfd4`, as expected.
- **Dace's decision (2026-10-20), before note 1:** E5's model (through E6's estimate) with E7's rows puts every
  scene's whole high estimate above the 39,180 s budget. So 20 j's rule, applied as written, splits all seven scenes:
  **eleven sessions, not nine.** Dace chose this over keeping 20 j's nine sessions or amending j first.
  - A correction to the question as it was put: it said E6 part (b)'s measured jobs ran at "about 0.6 to 0.8" of
    the model's high end. The computed figure, now in note 1, is 0.47-0.61 of the high end (0.79-1.07 of the low).
- **Commits, in order** (pytest before each through `.venv`'s Python with pipefail, a kept log in `F:\pytest_logs\`
  and `GN_OGC_SRC`, never alongside a dry run; the ancestor check; fast-forward pushes to `fork`):

  | Commit | What | Gate log | pytest |
  |---|---|---|---|
  | `2d8056ec` | Amendment 20 note 1, alone: the estimate, the split (all seven), eleven sessions, the erratum to 20's heading | `gate_20261020_225014_a20_note1.log` | 209 |
  | `dd483073` | `kaggle/e4p_hooks.py`: the opt-in per-row hook (no-op by default); test: E4p's, E5's, E6's forks bit-identical against `2d8056ec`'s file, the diff pinned | `gate_20261020_230013_e7_hook.log` | 210 |
  | `433ec4db` | `kaggle/e7_hooks.py`, `kaggle/e7_scenes.py`, install's `"e7"` branch, the stand-in's opt-in gradient fine-tuning; tests | `gate_20261020_231316_e7_hooks_scenes.log` | 216 |
  | `b7a8e84f` | `bench/gn/e7_estimate.py`, `kaggle/e7_sessions.json`; test reproducing note 1 | `gate_20261020_231831_e7_estimate.log` | 217 |
  | `37836004` | `kaggle/gn_e7_scene.py` (diff pinned) and `bench/gn/e7.py` (the verdict); tests | `gate_20261020_232828_e7_job_verdict.log` | 220 |
  | `318d50cc` | `kaggle/build_gn_e7_bench.py`, `kaggle/gn_e7_bench_S1.ipynb` to `S11`; tests | `gate_20261020_233352_e7_notebooks.log` | 222 |
  | `ffde8bca` | the byte-identity test of E5's and E6's files (sha256 at `53dde708`) | `gate_20261020_233722_e7_byte_identity.log` | 223 |
  | `52785c26` | `bench/gn/e7.py`: per-scene image spans (Note 2 C6); test | `gate_20261020_234119_e7_spans_images.log` | 223 |
  | `075d8d5f` | the guard test on `j0_p0` (the replicate passing), the K-restore check by row | `gate_20261021_000642_e7_guard_replicate.log` | 223 |
  | `17161955` | `bench/gn/dryrun/dryrun_gn_e7.py` | `gate_20261021_002846_e7_dryrun.log` | 223 |

  Step 2's order was a, b, d, c, e, f: the estimate (d) went before the job (c) because the job imports it for Note 4
  (a)'s guard. Tests added: 14 (209 at note 1, 223 now; the dry run is not collected by pytest).
- **The code, and the choices the amendment left open:**
  - **`kaggle/e4p_hooks.py`** gains `ft_before_finetune` (after the row's restore, install and `pre_finetune_sha1`) and
    `ft_before_save` (after Amendment 18 note 2's record, before `save_npz`), both doing nothing, and `install`'s
    `"e7"` branch (before `"e5"`, since E7's config carries both). The test runs E4p's, E5's and E6's forks on the
    stand-in with `2d8056ec`'s `e4p_hooks.py` (via `git show`) and with the current one: the saved arrays and the
    reports (times, host RSS and paths left out) are equal. FINDINGS section 24 cites `e4p_hooks.py` line numbers at
    its own commit; they have moved by two lines and section 24 is not edited.
  - **`kaggle/e7_hooks.py`** (`E7Hooks`, a subclass of E5's) takes E7's fine-tuned rows by full name. The fork's loop
    names a row `self.e4p.ft_name(row)`, so E7 wraps `e4p` (`_Names`) instead of changing the shared file again.
  - **The own grid** is torch's min/max qparams for qint8 (`MinMaxObserver`'s, computed in `own_qparams`; a test shows
    it equal to the observer's). One end of the range can then lie up to half a step past the end code, where it rounds
    to that code. So "no value outside it" is read as **no value clamped**, which a test and every `*_own` row's log
    check (`max_steps_beyond` <= 0.5). `own_grid` also writes the observer's minimum and maximum, so C3DGS's evaluation
    of an `*_own` row (observer on) keeps the row's grid.
  - **`j-1_p1` and `j+1_p1` have no primary rows** (they serve g.5 only): a failure there is recorded, not rerun.
  - **One complete primary:** if the other is incomplete, it is tested alone at the first position's critical value
    (conservative; 20 f does not say).
  - **Note 1's packing rule ties:** two packings of the seed-1 halves leave 2,355 s in the tightest session. Note 1's
    table has the one with more spare in the next-tightest session (5,213 s against 5,122). The test pins both facts.
  - **The restore** (E7's notebooks) takes each scene's result files and INRIA members and **no work directory**: a
    later process re-lays out its model and reruns the harness, and a work directory keeps every row's `.npz` (66 rows
    a scene).
  - **The stand-in** (`bench/gn/dryrun/fake_c3dgs/`) fine-tunes by gradients through its fake quantizers with C3DGS's
    seven Adam groups when `E7_FAKE_FINETUNE=1`; off by default, so every earlier dry run and test is unchanged.
  - **E5's and E6's files are byte-identical** to `53dde708` (24 files, sha256, LF): E6's list (E5's twelve, with
    `e5_hooks.py` and `e5_data.py`) plus E6's six modules, `e6_sessions.json` and five notebooks. `check_s19` to
    `check_s25` pass unchanged in every gate.
- **The dry run** (`bench/gn/dryrun/dryrun_gn_e7.py`, alone): `F:\pytest_logs\dryrun_20261021_001002_e7.log`, exit 0, 1,101 s, from `075d8d5f`'s code (the script committed in `17161955`):
  - (0) the eleven notebooks: titles, halves, attachments, 8 code cells in order, all compiling; `e7_sessions.json` as note 1;
  - (1) **room split**: its seed-0 half in a session run with S1's notebook (44 rows, every arm, the replicate and the `*_own` rows ok, every guard passing), its seed-1 half in one run with S10's notebook on another image (22 rows); the harness reran in S10 (`gn_history`); S1's result files and INRIA members restored, no work directory;
  - (2) **counter unsplit**: both halves in one session, one GN pass and one note ii, 66 rows ok;
  - (3) **the inverted guards** in a throwaway copy whose save hook moves one frozen value: every G, CG, K and O row of kitchen's seed-0 half failed with `frozen_changed` (G and O `colour grids`, CG `_features_dc[:16]`, K `_opacity`), R's and the replicate's ok; each process lost its primary rows, was rerun once (17 i), then done;
  - (4) the bundles `E7_bundle_S1.zip` (8 files), `_S5` (9), `_S10` (10, carrying room's and counter's files), all under `gn7/`, no `.npz` / `.ply` / `.pt` / `.py`; `bench/gn/e7.py` over them: both primaries `incomplete` (n = 7, five scenes without stand-in rows), room's and counter's BD per arm and noise computed, room's seed pair spanning two images; the guard's estimates are `e7_estimate`'s. The stand-in values mean nothing.
  - **One fix, in the dry run only:** the first attempt (`dryrun_20261020_234729_e7.log`) passed stages 0-3 and failed stage 4 on its own expectation of `gn5_env_S1.json`, which the install cell writes and the dry run does not run (as E6's). No run-path file changed.
- **The code-identity rule for E7's ingest.** At each session's ingest,
  `git diff --stat `17161955`..<the session's gsplat commit> -- kaggle/*.py kaggle/gn_e7_bench_S*.ipynb kaggle/e7_sessions.json bench/gn/*.py bench/gn/dryrun/fake_c3dgs/`
  **must list no run-path file.** The run-path files are every file under those paths except `bench/gn/test_gn.py`
  and `bench/gn/check_s*.py`, which the run path does not import (checked 2026-10-21: importing the job, the verdict, the scenes, the estimate, the builder, the wrapper and the hooks loads 1,703 modules, 87 from the repository, none of them `check_s*` or `test_gn` (`F:\pytest_logs\importtrace_e7_runpath.log`; `python -X importtime` lists neither, `F:\pytest_logs\importtime_e7_runpath.log`); the run path's other mentions of those names are comments and the wrapper's `check_sample` / `check_seed`). If anything else is listed: STOP. A
  checker or test added before a session is listed, and its import trace is checked against this rule first, as for
  E6 S4. **From 2026-10-29 on (`e887d162`), the raw diff lists two files, `bench/gn/test_gn.py` and
  `bench/gn/check_s26.py`, both exempt** (import trace re-checked that day: 1,702 modules, 86 from the repository, no
  `check_s*`, no `test_gn`). Expect both at every later ingest. The rule is unchanged: no file outside the two
  exemptions may be listed.
- **E7 S1 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e7_bench_S1.ipynb`; title
     **"E7 OGC FT-dissection S1"**.
  2. Attach **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel), and the private dataset **"E5p OGC
     source 49ccae72"**. There is no earlier E7 output.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. S1 runs **room's seed-0 half** (`j-1_p0`, `j0_p0` with the replicate pair, `j+1_p0`; 44 rows and `uncompressed`)
     on the GPU: note 1's 24,288-38,180 s, 1,000 s spare at the high end.
  6. Bring back `/kaggle/working/E7_bundle_S1.zip` (arcname `gn7/`), and keep the session's output version: S2 ("E7 OGC
     FT-dissection S2", kitchen's seed-0 half) attaches it, and every later session attaches every earlier one.
- **S1 readiness:** `kaggle/gn_e7_bench_S1.ipynb`, sha256 `e55560f014c105447f089c6d64810e2a767bd4b62ed47de3983985ae909d1f26`
  (LF), unchanged since `318d50cc` and equal at `17161955`; the builder rebuilds it byte-identical (pytest).
- **Amendment 20 note 2** (`710e7f88`, 2026-10-21, text only, alone, before any E7 run) records the readings the code implements that
  Amendment 20 and note 1 do not state; no code changed, and S1's readiness above is unchanged.
- **Next action: run E7 S1 on Kaggle.** **Done:** see "E7 S1 (2026-10-22)".

### E7 S1 (2026-10-22)

- **S1 done and ingested:** `E7_bundle_S1.zip` (sha256 `cd25fba9c666924520e5cd3c07f808dbebbd208c0b3d732f55f26ef57b37e729`,
  254,046 bytes): its 9 `gn7/` files committed unchanged, data only, in `kaggle/gn_e7/S1/gn7/` (`b592a57e`; gate
  `gate_20261022_200517_e7_s1_bundle.log`, 223 passed). The working copies are byte-identical to the zip; the CSV's
  writer CRLF was LF-normalized by `autocrlf` in the blob until `c8ba01f3`, as for every earlier
  bundle; zip bytes from `c8ba01f3` on (see "EOL-exact bundle storage").
- **Code identity (E7's rule):** S1 ran gsplat `f029da7a` (every row and `gn5_env_S1.json`); `17161955..f029da7a` over
  the rule's paths lists nothing.
- **Contents:** no `.npz`, `.ply`, `.pt` or `.py`, no `ogc-3dgs` tree. OGC text: only the clone URL and the dataset's
  source paths (meta, preflight) and our own source record's licence line (as in E6's metas); no source file, no author
  or committer line. OGC's code came from the URL (`49ccae72`, every row).
- **Mechanics clean (room, seed-0 half):**
  - 45 rows (44 and `uncompressed`), all `ok`; `j-1_p0`, `j0_p0`, `j+1_p0` each settled on attempt 0 on `cuda`, OOM
    false, C3DGS's evaluation of all 14 rows per process with no error; no deadline guard or cut, deviation, failed or
    skipped step (242 steps, all ok), NaN or infinite value; labels survived in every fine-tuned row;
  - `frozen_changed` empty on all 30 fine-tuned rows (the unfine-tuned and `*_own` rows carry no guard);
  - `missing_or_failed` is exactly the 22 seed-1-half rows (14 `p1`, 4 `j-1_p1`, 4 `j+1_p1`), planned for S10;
    `unsettled_processes` empty;
  - `cfg_args` `sh_degree` 3, `eval` True, `white_background` False; loaded 1557 x 1038, 311 views (Note 1's covered
    size); camera-frame and split checks passed; protocol ii used 39 test views;
  - one image (Python 3.13.15, torch 2.11.0+cu128, cuDNN 91900, driver 580.178.04), the wheel restored;
  - job 26,405.0 s (note 1: 24,288-38,180; 1.087 of the low end, 0.692 of the high); processes 7,619.4 / 8,768.4 /
    7,113.2 s (`j-1_p0` / `j0_p0` / `j+1_p0`; note 1's high 11,286 / 14,878 / 11,286); process GPU peaks
    9,630,105,088-9,759,313,920 bytes allocated; setup (preflight, restore, install, C3DGS build) 465.3 s.
- **A stale label, kept:** `gn5_attempt.json` names "Amendment 20; note 1" (no note 2; the notebook predates it).
- **Not read:** `per_scene_parts` in `gn5_summary_S1.json`; no BD, Delta or arm comparison. E7's verdict waits for all
  eleven sessions (20 f), by `bench/gn/e7.py`.
- **Parked (mechanics, numbers only; checked against the bundle 2026-10-22; not findings):**
  - **Monotone in j (seed 0):** `.npz` bytes fall with j for all 14 row kinds; protocol ii falls with j for 13, not for
    `ogc_gram_ft_o` (31.2019 / 31.2209 / 31.1951).
  - **Bytes after over before fine-tuning,** j = -1 / 0 / +1: `ogc_gram_ft_g` 1.0083 / 1.0040 / 1.0005,
    `ogc_gram_ft` (R) 0.9243 / 0.9550 / 0.9878; `c3dgs_ft_g` 1.0087 / 1.0039 / 0.9999, `c3dgs_ft` 1.0050 / 1.0093 /
    1.0016.
  - **The replicate (`j0_p0`):** `c3dgs_ft_r2` minus `c3dgs_ft` +0.00237 dB / +446 bytes; `ogc_gram_ft_r2` minus
    `ogc_gram_ft` -0.00829 dB / +410 bytes.
  - **Grids:** the pre-fine-tuning grid (`qa_pre`) is the same in every row of all three processes and equals the
    unfine-tuned rows' `qa_at_save` (DC scale 0.03567638620734215, zero point -59; AC 0.007152874022722244, -15). G,
    CG and K rows are saved with it bit-identically (scale ratio 1.0000, observers off); every O row is saved with its
    own grid, equal to its `own_grid` record; R and R2 move (observers on). CG zeroes the codewords' gradient, K the
    kept rows' with 5 groups frozen.
  - **Scale after over before (DC, AC), j = -1 / 0 / +1:** `c3dgs_ft` (1.0185, 1.0618) / (0.7785, 0.9430) / (0.7621,
    0.9618); `ogc_gram_ft` (1.0394, 2.2606) / (0.8986, 2.3884) / (0.7664, 1.7435); `c3dgs_ft_r2` (0.7775, 0.9446),
    `ogc_gram_ft_r2` (0.9089, 2.3926).
  - **OGC's AC codewords beyond the pre-fine-tuning grid** (count / largest steps, trained table), j = -1 / 0 / +1:
    R 65 / 177.40, 58 / 185.08, 25 / 122.14; G 66 / 176.14, 58 / 187.86, 25 / 122.44; CG 64 / 176.14, 59 / 187.86,
    24 / 122.44; K 73 / 176.14, 65 / 187.86, 26 / 122.44; O 64 / 177.37, 58 / 186.21, 25 / 122.46. C3DGS's codewords:
    0 in every arm and point, AC and DC; OGC's DC codewords: 0. Kept rows against the pre-fine-tuning grid: DC 0-1
    values, AC 0-5 values, up to 15.54 steps in R and O, up to 0.885 in G and CG, 0.000 in K.
  - **Against the saved grid:** R, R2 and O 0-3 codeword values and 0-16 kept values beyond it, the largest 1.018 steps
    (`j+1_p0_ogc_gram_ft_o`, kept DC); in O the own grid is frozen while the table trains, so values can pass its
    half-step end. G, CG, K: identical to the pre-grid counts (same grid).
  - **`*_own` rows, own step over shared step (DC, AC):** `c3dgs_own` (0.9843, 0.9961) / (0.7216, 0.8745) / (0.7176,
    0.8745); `ogc_gram_own` (0.9843, 2.2568) / (0.8926, 2.4054) / (0.7289, 1.7482). Their tables against their own grid:
    0-2 values beyond, at most 0.441 steps (`max_steps_beyond` <= 0.5 in all six: no value clamped, note 2 b).
- **Test-only commit after the ingest:** `a803a1c5`, `test_e7_single_primary_equivalence_at_the_first_positions_critical_value`
  (note 2 a's equivalence half: Delta_cb with m between c_eq,2 and c_eq,1 is equivalent second, and alone at c_eq,1 =
  t(1 - 0.025, 7) is not; a mutant using c_eq,2 alone fails it); gate `gate_20261022_201106_e7_note2a_eq_test.log`, 224
  passed. `17161955..a803a1c5` over the rule's paths lists only `bench/gn/test_gn.py` (exempt).
- **E7 S2 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e7_bench_S2.ipynb`; title
     **"E7 OGC FT-dissection S2"**.
  2. Attach **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel); the private dataset **"E5p OGC
     source 49ccae72"**; and the private dataset **"E7 S1 bundle"** (`E7_bundle_S1.zip` unchanged; Amendment 20 note 3),
     **not** S1's output version, which does not mount (see "E7 S2: S1's output does not mount; note 3 (2026-10-23)").
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset).
  5. S2 runs **kitchen's seed-0 half** (`j-1_p0`, `j0_p0` with the replicate pair, `j+1_p0`; 44 rows and
     `uncompressed`) on the GPU: note 1's 23,457-37,666 s, 1,514 s spare at the high end, 6.63-10.58 session hours.
     room's seed-1 half is planned for S10, so it is not carried into S2.
  6. Bring back `/kaggle/working/E7_bundle_S2.zip` (arcname `gn7/`) and keep
     the session's output version.
- **S2 readiness:** `kaggle/gn_e7_bench_S2.ipynb`, sha256 `0c4c544d7eab8c8869c8c0eaca391453e20bbf9fd268deef7e5e2b83b68916a5`
  (LF), unchanged since `318d50cc`; the builder rebuilds it byte-identical (pytest). At S2's ingest the code-identity
  rule applies to S2's gsplat commit and may list only `bench/gn/test_gn.py`.
- **Next action: run E7 S2 on Kaggle.**

### E7 S2: S1's output does not mount; note 3 (2026-10-23)

- **Two S2 attempts, no data.** Both stopped at input mounting with `ERRORED_MOUNTING_DATASET` on S1's output version
  (`gs://kaggle-script-versions/360810926/output`, at `/kaggle/input/notebooks/daceyy/e7-ogc-ft-dissection-s1`; "retry
  budget exhausted (30 attempts) ... dataset loading failed"). No cell ran: no row, no bundle; not an attempt in 17 i's
  sense.
- **Read-only diagnosis (2026-10-23):** S1's output holds nothing E6's outputs did not (E6's restore copied every work
  directory, so E6 S3's output carried about 2.4 GB of `.npz` and seven hard-linked model folders, and mounted fine; E7
  restores no work directory). Most likely a Kaggle-side storage failure; not verifiable from here. The restore finds
  earlier outputs by contents (cell 3, `discover`: any `gn7/` whose `gn5_attempt.json` says `"e7": true` and attempt 1),
  so a dataset holding the bundle is found with no code change. Without any S1 input, S2 would still run kitchen, but
  room's files would not reach S10, whose fresh `(room, uncompressed)` row would make `bench/gn/e7.py`'s `load` raise
  `BundleConflict`.
- **Amendment 20 note 3** (`f4cc49b2`, alone, text only; gate `gate_20261023_021359_a20_note3.log`, 224 passed): for an
  earlier session whose output version does not mount, a private Kaggle dataset "E7 S# bundle" holding `E7_bundle_S#.zip`
  unchanged (sha256 equal to the committed bundle's) meets 20 l; members not restored are re-fetched through their pins;
  attaching both is harmless; at every ingest from now on the carried scenes' result files must be byte-identical to the
  bundle that first committed them. Applied to S1: **"E7 S1 bundle"**, `E7_bundle_S1.zip`, 254,046 bytes, sha256
  `cd25fba9c666924520e5cd3c07f808dbebbd208c0b3d732f55f26ef57b37e729` (`~/Downloads/E7_bundle_S1.zip`, checked
  2026-10-23), its `gn7/` as committed in `b592a57e`.
- **Attach lists, S2-S11:** every later session attaches **"E7 S1 bundle"** in place of "E7 OGC FT-dissection S1"
  (the notebooks' markdown still names S1's output; no notebook changes), plus every other earlier session's output
  version (or its "E7 S# bundle" if that one does not mount either), "E5p OGC dissection pilot" attempt 2's version
  pinned, and "E5p OGC source 49ccae72".
- **Added to S2's ingest checklist:**
  - room's carried `gn5_meta_room.json` and `gn5_results_room.csv` in S2's bundle must be byte-identical to
    `kaggle/gn_e7/S1/gn7/` as the zip holds them (the working copies, CRLF in the CSV; not git's LF blobs);
  - the restore's log must show `restoring room from <dir>` with `<dir>` under the "E7 S1 bundle" dataset's mount path;
  - room's INRIA members are not in the dataset: S2 does not run room, so it fetches none; they are fetched by room's
    seed-1 half in S10;
  - the rest as before: zip sha256 and size, every `gn7/` file against its zip entry, the code-identity rule
    (`17161955..<S2's gsplat commit>` lists only `bench/gn/test_gn.py`), no `.npz` / `.ply` / `.pt` / `.py`, no OGC file
    or author / committer line, kitchen's mechanics only; no `per_scene_parts`, BD or arm comparison until all eleven
    sessions are in.
- **Next action: run E7 S2 on Kaggle** with "E7 S1 bundle" attached.

### E7 S2 (2026-10-23)

- **S2 done and ingested:** `E7_bundle_S2.zip` (sha256 `ce580220afa1abb9e14f67974a52cad4652c87b04b7423fb638e6dcc200d1a1e`,
  480,434 bytes): its 11 `gn7/` files committed unchanged, data only, in `kaggle/gn_e7/S2/gn7/` (`d0d6df8a`; gate
  `gate_20261023_140442_e7_s2_bundle.log`, 224 passed). The working copies are byte-identical to the zip; its
  CSV blobs were LF-normalized until `c8ba01f3`, zip bytes from it on (see "EOL-exact bundle storage"). It ran with
  "E7 S1 bundle" attached (Amendment 20 note 3).
- **Code identity:** S2 ran gsplat `5418fec3` (every row and `gn5_env_S2.json`); `17161955..5418fec3` over the rule's
  paths lists only `bench/gn/test_gn.py` (exempt).
- **Note 3's verification:** room's carried `gn5_meta_room.json` and `gn5_results_room.csv` are byte-identical to
  `kaggle/gn_e7/S1/gn7/` (the zip copies). The bundle does not record the restore's source path (the `restoring room
  from <dir>` line is in Kaggle's notebook log only; `timings_S2.json` has `restore_s` 5.79); the dataset was S2's only
  E7 input, so room can only have come from it.
- **Contents:** no `.npz`, `.ply`, `.pt` or `.py`, no `ogc-3dgs` tree, no author or committer line. OGC text: the clone
  URL, the preflight lines and the dataset's source paths, as S1. OGC's code came from the URL (`49ccae72`).
- **Mechanics clean (kitchen, seed-0 half):**
  - 45 rows (44 and `uncompressed`), all `ok`; `j-1_p0`, `j0_p0`, `j+1_p0` each settled on attempt 0 on `cuda`, OOM
    false; no C3DGS evaluation error, deadline guard or cut, deviation, failed or skipped step (242 steps, all ok), NaN
    or infinite value; labels survived in every fine-tuned row; `frozen_changed` empty on all 30 fine-tuned rows;
  - `missing_or_failed` is exactly the 22 seed-1-half rows (planned for S8); `unsettled_processes` empty;
  - `cfg_args` `sh_degree` 3, `eval` True, `white_background` False; loaded 1558 x 1039 (`images_2`), 279 views (Note
    1's covered size); protocol ii used 35 test views;
  - one image (Python 3.13.15, torch 2.11.0+cu128, cuDNN 91900, driver 580.178.04), the wheel restored;
  - **job 32,205.6 s** in the queue (`timings_s.job` 32,186.1): note 1's kitchen seed-0 half 23,457-37,666 s, so 1.373 of
    the low end and 0.855 of the high (S1: 1.087 / 0.692); processes 9,522.4 / 10,858.9 / 9,083.9 s (note 1's high
    10,956 / 15,012 / 10,956); process GPU peaks 9,274,402,304-9,482,844,672 bytes allocated; setup (preflight, restore,
    install, C3DGS build) 385.1 s.
- **A stale label, kept:** `gn5_attempt.json` names "Amendment 20; note 1", as S1.
- **Not read:** `per_scene_parts`; no BD, Delta or arm comparison (20 f: after all eleven sessions, by `bench/gn/e7.py`).
- **Parked (mechanics, numbers only; checked against the bundle 2026-10-23; not findings):**
  - **Monotone in j (seed 0):** `.npz` bytes and protocol ii both fall with j for all 14 row kinds (in S1, protocol ii
    for 13).
  - **Bytes after over before fine-tuning,** j = -1 / 0 / +1: `ogc_gram_ft_g` 1.0071 / 1.0034 / 1.0006, `ogc_gram_ft`
    (R) 0.9353 / 0.9632 / 0.9895, `ogc_gram_ft_cg` 1.0076 / 1.0027 / 1.0002, `ogc_gram_ft_k` 1.0036 / 1.0052 / 1.0061,
    `ogc_gram_ft_o` 0.9367 / 0.9638 / 0.9893; `c3dgs_ft_g` 1.0074 / 1.0028 / 0.9995, `c3dgs_ft` 0.9991 / 0.9999 / 0.9987,
    `c3dgs_ft_cg` 1.0082 / 1.0027 / 0.9985, `c3dgs_ft_k` 1.0039 / 1.0058 / 1.0069, `c3dgs_ft_o` 1.0084 / 1.0042 / 0.9996.
  - **The replicate (`j0_p0`):** `c3dgs_ft_r2` minus `c3dgs_ft` +0.03084 dB / +5,241 bytes; `ogc_gram_ft_r2` minus
    `ogc_gram_ft` +0.01922 dB / +11,267 bytes.
  - **Grids:** `qa_pre` is the same in every row of the three processes and equals the unfine-tuned rows' `qa_at_save`
    (DC scale 0.038276806473731995, zero point -63; AC 0.006016124971210957, 9). G, CG and K rows are saved with it
    (`qa_at_save` equal, observers off); every O row with its own grid (observers off); R and R2 move (observers on).
  - **Scale after over before (DC, AC), j = -1 / 0 / +1:** `c3dgs_ft` (0.9064, 1.0941) / (0.7764, 1.0996) / (0.7535,
    1.1038); `ogc_gram_ft` (0.8949, 1.9780) / (0.7398, 2.4354) / (0.7443, 2.6427); `c3dgs_ft_r2` (0.7709, 1.0985),
    `ogc_gram_ft_r2` (0.7445, 2.4312).
  - **OGC's AC codewords beyond the pre-fine-tuning grid** (count / largest steps, trained table), j = -1 / 0 / +1:
    R 96 / 142.83, 102 / 224.15, 161 / 218.56; R2 (j = 0) 102 / 223.43; G 100 / 138.10, 104 / 223.40, 161 / 215.36; CG
    100 / 138.10, 100 / 223.40, 157 / 215.36; K 107 / 138.10, 106 / 223.40, 164 / 215.36; O 96 / 139.59, 102 / 224.19,
    161 / 217.17. C3DGS's codewords: 0 in every arm and point, AC and DC; OGC's DC codewords: 0. Kept rows against the
    pre-fine-tuning grid: DC 0-1 values, AC 1-32 values; up to 15.37 steps in R, R2 and O, up to 0.955 in G and CG,
    0.000 in K.
  - **Against the saved grid:** R, R2 and O 0-2 codeword values and 0-2 kept values beyond it in each part. **Arm O's
    largest drift beyond its frozen own grid: 1.019 steps** (`j+1_p0_ogc_gram_ft_o`, a DC codeword; S1: 1.018, a kept
    DC value): the own grid is frozen while the table trains, as in S1. G, CG, K: identical to the pre-grid counts (the
    same grid).
  - **`*_own` rows, own step over shared step (DC, AC),** j = -1 / 0 / +1: `c3dgs_own` (0.8588, 1.0000) / (0.7229,
    1.0000) / (0.7036, 1.0000); `ogc_gram_own` (0.8588, 1.9584) / (0.7136, 2.4228) / (0.7130, 2.6328). Their tables
    against their own grid: 1-2 values beyond, at most 0.377 steps (`max_steps_beyond` <= 0.5 in all six: none clamped,
    note 2 b). C3DGS's AC own step equals the shared one at every j (S1: 0.8745-0.9961).
- **Amendment 20 note 4** (`5bf93e0e`, alone, text only; gate `gate_20261023_140702_a20_note4.log`, 224 passed): for
  every earlier E7 session, mounted output or not, the private dataset "E7 S# bundle" (`E7_bundle_S#.zip` unchanged,
  sha256 equal to the committed bundle's) meets 20 l, in place of the output version or beside it; verification
  unchanged (carried scenes' files byte-identical to the bundle that first committed them).
- **The attach rule for S3-S11 (note 4):** "E5p OGC dissection pilot", attempt 2's version, pinned (the wheel); the
  private dataset "E5p OGC source 49ccae72"; and **"E7 S# bundle" for every earlier session** (created by Dace, private,
  from the committed `E7_bundle_S#.zip` after checking its sha256). Output versions are not needed. The notebooks'
  markdown still names the output versions; no notebook changes.
- **E7 S3 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/5bf93e0e/kaggle/gn_e7_bench_S3.ipynb` (pinned; the
     notebook is unchanged since `318d50cc`, and at run time it checks out the branch head of `bench/gn-vq`); title
     **"E7 OGC FT-dissection S3"**.
  2. Attach **"E5p OGC dissection pilot", attempt 2's version, pinned**; the private dataset **"E5p OGC source
     49ccae72"**; **"E7 S1 bundle"** (`E7_bundle_S1.zip`, sha256 `cd25fba9...`); **"E7 S2 bundle"**, to be created from
     `~/Downloads/E7_bundle_S2.zip` (480,434 bytes, sha256 `ce580220...`), private.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset); the restore must print
     `restoring kitchen from ...` and `restoring room from ...` under the two bundle datasets.
  5. S3 runs **drjohnson's seed-0 half** (`j-1_p0`, `j0_p0` with the replicate pair, `j+1_p0`; 44 rows and
     `uncompressed`), **images on the CPU from the start** (`e5_scenes.START_DEVICE`, Amendment 17 Note 1): note 1's
     21,228-36,988 s, 2,192 s spare at the high end.
  6. Bring back `/kaggle/working/E7_bundle_S3.zip` (arcname `gn7/`).
- **S3 readiness:** `kaggle/gn_e7_bench_S3.ipynb`, sha256 `1349daedf04c95d2d2b0428078d7220b3ad49bbf2a43539e01f0da9cda9f2599`,
  unchanged since `318d50cc`; the builder rebuilds it byte-identical (pytest). At S3's ingest: the code-identity rule
  on S3's gsplat commit (only `bench/gn/test_gn.py`); room's and kitchen's carried files byte-identical to S1's and S2's
  zip copies (note 3).
- **Quota needed per session** (Kaggle GPU hours; note 1's lane end at the high end plus setup at 420 s, its "session
  hours" high column; S1 and S2 measured 465.3 s and 385.1 s of setup): S3 10.39, S4 10.30, S5 9.68, S6 9.22, S7 8.11,
  S8 10.35, S9 10.19, S10 9.55, S11 5.68. The measured jobs so far ran at 0.692 (S1) and 0.855 (S2) of the high end.
- **Next action: create "E7 S2 bundle", then run E7 S3 on Kaggle.** **Done:** see "E7 S3 (2026-10-24)".

### E7 S3 (2026-10-24)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `2334728c`, as expected.
- **S3 done and ingested:** `E7_bundle_S3.zip` (sha256 `b134e19493b107f5b727d893950ac4dc36cce653071ec6b9813debe6c3fda761`,
  697,690 bytes): its 13 `gn7/` files committed unchanged, data only, in `kaggle/gn_e7/S3/gn7/` (`30431fc3`; gate
  `gate_20261024_215632_e7_s3_bundle.log`, 226 passed). Unzipped outside the repository; the working copies are
  byte-identical to the zip, and its CSV blobs were LF-normalized until `c8ba01f3`, zip bytes from it on (see
  "EOL-exact bundle storage"). It ran with "E7 S1 bundle" and "E7 S2 bundle" attached (note 4).
- **Code identity:** S3 ran gsplat `2334728c` (every row and `gn5_env_S3.json`); `17161955..2334728c` over the rule's
  paths lists only `bench/gn/test_gn.py` (exempt).
- **Notes 3-4 verification:** room's carried `gn5_meta_room.json` and `gn5_results_room.csv` are byte-identical to
  `E7_bundle_S1.zip`'s copies, and kitchen's to `E7_bundle_S2.zip`'s (both zips re-checked by sha256 in
  `~/Downloads`). The bundle does not record the restore's source paths (`timings_S3.json` `restore_s` 9.06); the two
  bundle datasets were S3's only E7 inputs.
- **Contents:** no `.npz`, `.ply`, `.pt` or `.py`, no `ogc-3dgs` tree, no author or committer line (the one "authors"
  match is `gn5_c3dgs_build.json`'s note on `cfg_args`' local paths, as in S1 and S2). OGC's code came from the URL
  (`49ccae72`); the preflight's URL and dataset both ok.
- **Mechanics clean (drjohnson, seed-0 half):**
  - 45 rows (44 and `uncompressed`), all `ok`; `j-1_p0`, `j0_p0`, `j+1_p0` each settled on attempt 0 on **`cpu`**
    (`start_device` and `scene_device` `cpu`, Amendment 17 Note 1, as planned), OOM false; C3DGS's evaluation of all
    rows per process (14, 16 with the replicate) with no error; no deadline guard or cut, deviation, failed or skipped
    step (242 steps, all ok); labels survived in every fine-tuned row; `frozen_changed` empty on all 32 fine-tuned rows
    (30 and the replicate pair);
  - no NaN or infinite value in any metric column; `fidelity_psnr`'s `"40"` entry is `Infinity` in all 44 rows, as in
    every drjohnson row of E5 (S2, S3) and E6 (S2, S3): a property of the scene's fidelity bins, not new;
  - `missing_or_failed` is exactly the 22 seed-1-half rows (planned for S11); `unsettled_processes` empty;
  - `cfg_args` `sh_degree` 3, `eval` True, `white_background` False; loaded 1332 x 876 (`images`, factor 1), 263 views
    (Note 1's covered size); camera-frame and split checks passed; protocol ii used 33 test views;
  - one image (Python 3.13.15, torch 2.11.0+cu128, cuDNN 91900, driver 580.178.04), the wheel restored;
  - **job 26,010.5 s** in the queue (`timings_s.job` 25,994.9): note 1's drjohnson seed-0 half 21,228-36,988 s, so
    **1.225 of the low end and 0.703 of the high** (S1 1.087 / 0.692, S2 1.373 / 0.855); processes 7,495.4 / 8,556.3 /
    7,128.2 s (`j-1_p0` / `j0_p0` / `j+1_p0`; note 1's high 10,320 / 15,510 / 10,320, so 0.726 / 0.552 / 0.691);
    process GPU peaks 4,690,738,176 bytes allocated in all three (images on the CPU), 5,364,514,816-6,010,437,632
    reserved; host RSS peaks 12,577,099,776-13,594,230,784 bytes; setup (preflight 38.8, restore 9.1, install 128.4,
    C3DGS build 217.3) 393.6 s.
- **A stale label, kept:** `gn5_attempt.json` names "Amendment 20; note 1", as S1 and S2.
- **Not read:** `per_scene_parts` (`gn5_summary_S3.json`'s `scenes`); no BD, Delta or arm comparison (20 f: after all
  eleven sessions, by `bench/gn/e7.py`).
- **Parked (mechanics, numbers only; checked against the bundle 2026-10-24; not findings):**
  - **Monotone in j (seed 0):** `.npz` bytes fall with j for all 14 row kinds; protocol ii falls with j for 10, not for
    `ogc_gram_ft` (28.9027 / 28.9241 / 28.9025), `ogc_gram_ft_g` (28.8690 / 28.9239 / 28.9443, rising),
    `ogc_gram_ft_cg` (28.9158 / 28.9092 / 28.9236) and `ogc_gram_ft_o` (28.9227 / 28.8871 / 28.9159): nearly flat
    curves. E6's drjohnson (arm R only, `kaggle/gn_e6/S3/gn6/`, seed 0) had `ogc_gram_ft` rising too (28.8760 /
    28.9070 / 28.9229).
  - **Bytes after over before fine-tuning,** j = -1 / 0 / +1: `ogc_gram_ft_g` 1.0042 / 1.0012 / 1.0000, `ogc_gram_ft`
    (R) 0.9412 / 0.9762 / 0.9936, `ogc_gram_ft_cg` 1.0043 / 1.0012 / 0.9993, `ogc_gram_ft_k` 1.0068 / 1.0083 / 1.0090,
    `ogc_gram_ft_o` 0.9411 / 0.9759 / 0.9935; `c3dgs_ft_g` 1.0045 / 0.9995 / 0.9982, `c3dgs_ft` 1.0061 / 1.0010 / 0.9986,
    `c3dgs_ft_cg` 1.0040 / 1.0001 / 0.9974, `c3dgs_ft_k` 1.0073 / 1.0090 / 1.0098, `c3dgs_ft_o` 1.0115 / 1.0032 / 0.9999.
  - **The replicate (`j0_p0`):** `c3dgs_ft_r2` minus `c3dgs_ft` +0.01467 dB / -12,035 bytes; `ogc_gram_ft_r2` minus
    `ogc_gram_ft` -0.04313 dB / +2,651 bytes (S1 +0.00237 / -0.00829, S2 +0.03084 / +0.01922 dB).
  - **Grids:** `qa_pre` is the same in every row of the three processes and equals the unfine-tuned rows' `qa_at_save`
    (DC scale 0.03545273095369339, zero point -63; AC 0.0037639830261468887, 2). G, CG and K rows are saved with it
    (`qa_at_save` equal, observers off); every O row with its own grid (observers off), equal to its `own_grid` record
    and to the same j's `*_own` row's grid; R and R2 move (observers on). CG zeroes the codewords' gradient, K the kept
    rows' with 5 groups frozen.
  - **Scale after over before (DC, AC), j = -1 / 0 / +1:** `c3dgs_ft` (0.7425, 1.0193) / (0.7112, 1.0208) / (0.6944,
    0.9746); `ogc_gram_ft` (0.8537, 2.7316) / (0.8767, 2.5742) / (0.7478, 1.9895); `c3dgs_ft_r2` (0.7093, 1.0167),
    `ogc_gram_ft_r2` (0.8555, 2.5747).
  - **OGC's AC codewords beyond the pre-fine-tuning grid** (count / largest steps, trained table), j = -1 / 0 / +1:
    R 129 / 245.75, 94 / 256.63, 56 / 186.95; R2 (j = 0) 95 / 256.72; G 132 / 245.50, 95 / 260.95, 56 / 188.45; CG
    123 / 245.50, 87 / 260.95, 47 / 188.45; K 162 / 245.50, 111 / 260.95, 62 / 188.45; O 130 / 246.24, 95 / 257.86,
    56 / 186.43. C3DGS's codewords: 0 in every arm and point, AC and DC. **OGC's DC codewords: 0 except one value in
    `j-1_p0_ogc_gram_ft_k`, 0.089 steps beyond** (S1 and S2: 0 everywhere). Kept rows against the pre-fine-tuning
    grid: DC 0 values, AC 0-3 values; up to 8.654 steps in R, R2 and O, up to 0.805 in G and CG, 0.000 in K.
  - **Against the saved grid:** R, R2 and O 0-3 codeword values and 0-24 kept values beyond it in each part (24: the
    kept AC values of `j-1_p0_c3dgs_ft_o`, at most 1.028 steps). **Arm O's largest drift beyond its frozen own grid:
    1.164 steps** (`j+1_p0_c3dgs_ft_o`, a DC codeword); OGC's O 1.120 (`j+1_p0_ogc_gram_ft_o`, a DC codeword; S1
    1.018, S2 1.019, both OGC). G, CG, K: identical to the pre-grid counts (the same grid).
  - **`*_own` rows, own step over shared step (DC, AC),** j = -1 / 0 / +1: `c3dgs_own` (0.7412, 0.9176) / (0.7176,
    0.9098) / (0.6756, 0.9098); `ogc_gram_own` (0.8239, 2.7055) / (0.8437, 2.5867) / (0.7512, 2.0078). Their tables
    against their own grid: 0-5 values beyond, at most 0.488 steps (`max_steps_beyond` <= 0.5 in all six: none
    clamped, note 2 b). C3DGS's AC own step is below the shared one at every j (S1 0.8745-0.9961, S2 1.0000).
- **E7 S4 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/30431fc3abe3349dc54134663865c219038bc87a/kaggle/gn_e7_bench_S4.ipynb`
     (pinned; the notebook is unchanged since `318d50cc`, and at run time it checks out the branch head of
     `bench/gn-vq`); title **"E7 OGC FT-dissection S4"**.
  2. Attach **"E5p OGC dissection pilot", attempt 2's version, pinned** (the wheel); the private dataset **"E5p OGC
     source 49ccae72"**; **"E7 S1 bundle"** (`E7_bundle_S1.zip`, sha256 `cd25fba9...`); **"E7 S2 bundle"**
     (`E7_bundle_S2.zip`, sha256 `ce580220...`); **"E7 S3 bundle"**, to be created from `~/Downloads/E7_bundle_S3.zip`
     (697,690 bytes, sha256 `b134e194...`), private.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All.
  4. **The first output must be the `OGC PREFLIGHT` lines, both ok** (url and dataset); the restore must print
     `restoring drjohnson from ...`, `restoring kitchen from ...` and `restoring room from ...` under the three bundle
     datasets.
  5. S4 runs **bonsai's seed-0 half** (`j-1_p0`, `j0_p0` with the replicate pair, `j+1_p0`; 44 rows and
     `uncompressed`) on the GPU (`cuda`): note 1's 23,636-36,645 s, 2,535 s spare at the high end, 6.68-10.30 session
     hours.
  6. Bring back `/kaggle/working/E7_bundle_S4.zip` (arcname `gn7/`).
- **S4 readiness:** `kaggle/gn_e7_bench_S4.ipynb`, sha256 `881e4c458e863c6bd16d324fe6bc384d246921f8b84ee6be3a9d59d5cdf8bced`
  (LF), unchanged since `318d50cc`; the builder rebuilds it byte-identical (pytest). **Quota needed: 10.30 h.** At S4's
  ingest: the code-identity rule on S4's gsplat commit (only `bench/gn/test_gn.py`); room's, kitchen's and drjohnson's
  carried files byte-identical to S1's, S2's and S3's zip copies (notes 3-4).
- **Next action: create "E7 S3 bundle", then run E7 S4 on Kaggle.** **Done:** see "E7 S4 (2026-10-25)".

### E7 S4 (2026-10-25)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `43751390`. Dace reported attempt 1 finished with
  exit 0 and no Kaggle session running (S5 not started).
- **S4 done and ingested:** `E7_bundle_S4.zip` (sha256 `1646f4acd318936e5303cf05b477d34917f41f781ecf2a8c7f48aabfa867fbd4`,
  930,946 bytes): its 15 `gn7/` files committed unchanged, data only, in `kaggle/gn_e7/S4/gn7/` (`04bdf4b6`; gate
  `gate_20261025_140358_e7_s4_bundle.log`, 226 passed). Unzipped outside the repository; no `.npz`, `.ply`, `.pt` or
  `.py`, no `ogc-3dgs` tree. The working copies are byte-identical to the zip; its CSV blobs were LF-normalized until
  `c8ba01f3`, zip bytes from it on (see "EOL-exact bundle storage").
- **Code identity:** S4 ran gsplat `43751390` (every row and `gn5_env_S4.json`); `17161955..43751390` over the rule's
  paths lists only `bench/gn/test_gn.py` (exempt). Each session runs the branch head at its start, so the commits
  differ by session (S1 `f029da7a`, S2 `5418fec3`, S3 `2334728c`, S4 `43751390`); the rule holds for each.
- **Notes 3-4 verification:** the carried `gn5_meta_<scene>.json` and `gn5_results_<scene>.csv` are byte-identical
  (sha256) to the bundle that first committed them: room to `kaggle/gn_e7/S1/gn7/`, kitchen to `S2/`, drjohnson to `S3/`.
- **Restore provenance (S4's Kaggle notebook log, lines 55-57, and its Input panel, both from Dace 2026-10-25; the
  bundle does not record restore paths, `timings_S4.json` `restore_s` 7.08):**
  - `restoring drjohnson from /kaggle/input/datasets/daceyy/e7-s3-bundle (session S3, 3 settled processes)`;
  - `restoring kitchen from /kaggle/input/datasets/daceyy/e7-s3-bundle (session S3, 3 settled processes)`;
  - `restoring room from /kaggle/input/datasets/daceyy/e7-s1-bundle (session S1, 3 settled processes)`.
  - **S4's inputs:** "E5p OGC source 49ccae72", "E7 S1 bundle", "E7 S3 Bundle", "E5p OGC dissection pilot" and **"E7
    OGC FT-dissection S2", S2's notebook output version**; no "E7 S2 bundle" dataset. "E7 S1 bundle" mounted and room
    came from it. This entry's first version (`444c79d3`) said, from an earlier report, that it had not mounted, and
    inferred room came "most likely" from "E7 S2 bundle"; both were wrong.
  - **An input departure, no data effect:** the S3 entry's attach list for S4 named "E7 S2 bundle" and said output
    versions are not needed; S4 attached S2's output version instead. Amendment 20 l ("each session attaches every
    earlier E7 session's output") and note 4 (the bundle dataset meets it "in place of the output version or beside
    it") both allow an output version, so this is a departure from this file's attach list, not from 20 l or note 4.
    S2's output mounted (a failed mount stops the session before any cell, note 3; S4 ran).
  - **The rule** (`kaggle/build_gn_e5_bench.py:306-352`, cell 3 of every E7 notebook through
    `kaggle/build_gn_e7_bench.py`'s substitutions, `:102-115`, which change `gn5` to `gn7` and `"e5"` to `"e7"`; the
    line numbers below are E5's source): `discover` walks `/kaggle/input` top-down with `os.walk`, each
    level's subdirectories sorted by name (`:310`); a `gn7/` whose parent's `gn7/gn5_attempt.json` says `"e7"` and this
    attempt is appended to `outputs` in walk order (`:317-319`). `restore_scenes` goes through `outputs` in that order
    and replaces a scene's source only if its meta has strictly more settled processes (`:340`, `n > best[scene][1]`),
    so on a tie **the first output in the sorted walk wins**. The `restoring` lines print in scene-name order
    (`sorted(best.items())`, `:342`), not walk order.
  - **Why kitchen came from S3, not S2:** S2's output does hold an unpacked `gn7/`. Its `/kaggle/working/gn7` is
    `GN5_OUT` (`build_gn_e7_bench.py:91-92`), the attempt file is written there in step 2 (`build_gn_e5_bench.py:104`,
    `:362-363`; S2's says `"e7": true`, session S2, attempt 1, as committed in `kaggle/gn_e7/S2/gn7/`), the zip is
    written beside it, not in place of it (`:106`, `:242-261`, `:544`), and nothing removes `gn7/`. So the attempt
    filter (`:295-303`, `:318`) would keep it. But notebook outputs mount under `/kaggle/input/notebooks/` (S1's at
    `/kaggle/input/notebooks/daceyy/e7-ogc-ft-dissection-s1`, note 3) and datasets under `/kaggle/input/datasets/`;
    `datasets` sorts first, so e7-s1-bundle and e7-s3-bundle come before S2's output in the walk, and kitchen's
    3-3 tie goes to e7-s3-bundle. The log is what the rule predicts whether or not `discover` found S2's output;
    which it did is in the log's `FOUND` dump (`:357`), not needed for the data. This entry's second version
    (`ac8d0629`) concluded that S2's bundle "was not found"; that assumed an "E7 S2 bundle" dataset, which S4 did not
    have.
  - **What was read from S2's output:** at most its `gn5_attempt.json` and its two metas' settled counts (`:298`,
    `:326-331`, `:339`); no result file or INRIA member was copied from it (only the chosen output's, `:343-351`). Its
    `wheels/` (S2's restored copy of the pilot's wheel, `wheel_restored` true in `gn5_env_S2.json`) was merged into
    `/kaggle/working/wheels` with every attached `wheels/` (`:312-313`, `:358-359`); the wheel key is the same in S1-S4.
  - The data are unaffected: room, kitchen and drjohnson are byte-identical to S1's, S2's and S3's bundles (above).
- **Mechanics clean (bonsai, seed-0 half), each as in S1-S3:**
  - 45 rows (44 and `uncompressed`) in `rows_ok`, all `ok`; `j-1_p0`, `j0_p0`, `j+1_p0` each settled on attempt 0 on
    `cuda`, phase `done`, OOM false; C3DGS's evaluation of every row with no error; no deviation, deadline guard or
    cut, unsettled process, failed or skipped step (242 steps, all ok); labels survived; `frozen_changed` empty on all
    32 fine-tuned rows; the meta's `done` is false, as in S1-S3 (the seed-1 half is pending);
  - `missing_or_failed` is exactly the 22 seed-1-half rows (planned for S9);
  - `cfg_args` `sh_degree` 3, `eval` True, `white_background` False; `loaded_size_check` ok: 1559 x 1039 (`images_2`),
    292 views (Note 1's covered size); protocol ii used 37 test views;
  - OGC preflight: url and dataset both ok at HEAD `49ccae72`, tree `9feebced`; `first_ok` url; every row from the URL;
  - C3DGS build ok at `2a234af5`, its 7 deviations (Amendment 13 b) identical to S1's, S2's and S3's;
  - the image string identical to S1-S3 (`py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04`), the wheel
    restored;
  - **job 23,250.4 s** in the queue (`timings_s.job` 23,234.4): note 1's bonsai seed-0 half 23,636-36,645 s, so **0.984
    of the low end and 0.634 of the high** (S1 1.087 / 0.692, S2 1.373 / 0.855, S3 1.225 / 0.703); processes 6,768.8 /
    7,693.1 / 6,435.0 s (note 1's high 11,018 / 13,909 / 11,018); process GPU peaks 9,066,395,136-9,206,942,720 bytes
    allocated; setup (preflight 48.5, restore 7.1, install 172.4, C3DGS build 274.1) 502.1 s; **session 23,752.5 s =
    6.60 h** against note 1's 6.68-10.30 session hours (0.988 of the low, 0.641 of the high).
- **Not read:** `per_scene_parts`; no BD, P1, Delta or arm comparison (20 f).
- **E7 S5 on Kaggle:** import
  `https://raw.githubusercontent.com/Daceyyreal/gsplat/04bdf4b6/kaggle/gn_e7_bench_S5.ipynb` (pinned; unchanged since
  `318d50cc`, sha256 `eb1320b7e2877b46214f13d61534fc21646d88c45854f3c711f38c8c113d08cd`, LF); title **"E7 OGC
  FT-dissection S5"**; attach exactly six inputs: "E5p OGC dissection pilot" attempt 2's version, pinned (the wheel);
  the private dataset "E5p OGC source 49ccae72"; and the four private datasets "E7 S1 bundle", "E7 S2 bundle", "E7 S3
  bundle", "E7 S4 bundle". **No "E7 OGC FT-dissection S#" output version.** "E7 S2 bundle" may not exist yet (S4 had
  S2's output instead, above): if not, create it from `~/Downloads/E7_bundle_S2.zip` (480,434 bytes, sha256
  `ce580220...`); "E7 S4 bundle" from `~/Downloads/E7_bundle_S4.zip` (930,946 bytes, sha256 `1646f4ac...`). Check
  the Input panel lists the six before Save & Run All. Runs **counter's seed-0 half** on `cuda`: note 1's
  21,880-34,430 s, quota 9.68 h.
- **At-ingest checks from S5 on (added 2026-10-25):** the code-identity rule and the carried scenes byte-identical to
  the bundle that first committed them (room S1, kitchen S2, drjohnson S3, bonsai S4) are binding. **Optional:** if
  Dace pastes the restore log's `restoring <scene> from <dir>` lines (the bundle does not record them), they should name
  only `/kaggle/input/datasets/daceyy/e7-s#-bundle` directories; byte identity is the binding check.
- **Next action: create "E7 S2 bundle" (if missing) and "E7 S4 bundle", then run E7 S5 on Kaggle.** **Done:** see
  "E7 S5 (2026-10-25)".

### E7 S5 (2026-10-25)

- **Orientation:** the tree was clean; local HEAD `9551fa9e` held two unpushed HANDOFF commits (`ac8d0629`, `9551fa9e`)
  on `fork/bench/gn-vq` = `444c79d3`. Dace reported S5 finished, S6 not started, no Kaggle session running.
- **S5 done and ingested:** `E7_bundle_S5.zip` (sha256 `41f377fd630ae1f334c8e15a43297c02a1ff0b0b867e36a0b73c969bccb3c8b1`,
  1,136,984 bytes): its **17** `gn7/` files (7 per-session files and each of five scenes' meta and results; the request
  said 18, a miscount: S4 had 15 with four scenes) committed unchanged, data only, in `kaggle/gn_e7/S5/gn7/`
  (`ddef31f4`; gate `gate_20261025_223730_e7_s5_bundle.log`, 226 passed). Unzipped outside the repository; no `.npz`,
  `.ply`, `.pt` or `.py`, no `ogc-3dgs` tree. Working copies byte-identical to the zip; its CSV blobs were LF-normalized
  until `c8ba01f3`, zip bytes from it on (see "EOL-exact bundle storage").
- **Code identity:** S5 ran gsplat `444c79d3` (every row, `gn5_env_S5.json` and the meta's session record), the
  pushed head when it started; the held `ac8d0629` and `9551fa9e` are not ancestors of it. `17161955..444c79d3` over the
  rule's paths lists only `bench/gn/test_gn.py` (exempt).
- **Carried scenes:** `gn5_meta_<scene>.json` and `gn5_results_<scene>.csv` byte-identical (sha256) to the bundle that
  first committed them: room S1, kitchen S2, drjohnson S3, bonsai S4. S5's inputs and restore lines were not reported
  (the restore-line check is optional).
- **Mechanics clean (counter, seed-0 half), each as in S1-S4:**
  - 45 rows in `rows_ok`, all `ok`; `j-1_p0`, `j0_p0`, `j+1_p0` each settled on attempt 0 on `cuda`, phase `done`, OOM
    false; C3DGS's evaluation of every row with no error; no deviation, deadline guard or cut, unsettled process,
    failed or skipped step (242 steps, all ok); labels survived; `frozen_changed` empty on all 32 fine-tuned rows; the
    meta's `done` false (seed-1 half pending); the job log's exit code 0, not skipped by the cutoff;
  - `missing_or_failed` is exactly the 22 seed-1-half rows (planned for S9);
  - `cfg_args` `sh_degree` 3, `eval` True, `white_background` False; `loaded_size_check` ok: 1558 x 1038 (`images_2`),
    240 views (Note 1's covered size); protocol ii used 30 test views;
  - OGC preflight: url and dataset both ok at HEAD `49ccae72`, tree `9feebced`; `first_ok` url; every row from the URL;
  - C3DGS build ok at `2a234af5`, its 7 deviations (Amendment 13 b) identical to S1-S4's;
  - image string (`py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04`) and wheel key
    (`33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5`, restored) identical to S1-S4;
  - **job 26,175.5 s** in the queue (`timings_s.job` 26,168.5): note 1's counter seed-0 half 21,880-34,430 s, so **1.196
    of the low end and 0.760 of the high** (S1 1.087 / 0.692, S2 1.373 / 0.855, S3 1.225 / 0.703, S4 0.984 / 0.634);
    processes 7,587.4 / 8,757.9 / 7,226.5 s (note 1's high 10,328 / 13,087 / 10,328); process GPU peaks
    8,049,231,360-8,189,470,208 bytes allocated; setup (preflight 20.7, restore 3.0, install 132.0, C3DGS build 218.4)
    374.0 s; **session 26,549.5 s = 7.37 h, 0.762 of the 9.68 h quota** (note 1's 6.19-9.68 session hours).
- **Not read:** `per_scene_parts`; no BD, P1, Delta or arm comparison (20 f).
- **E7 S6 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/ddef31f4f2cd21ebb49ef6eac6b91c0835829383/kaggle/gn_e7_bench_S6.ipynb`
     (pinned; unchanged since `318d50cc`, sha256 `57f19cd3220b43fdbbee8442c7670bdb18220015d6e64f8d077b0f6c4a18d492`,
     LF); title **"E7 OGC FT-dissection S6"**.
  2. Attach exactly seven inputs, datasets and the pilot only: "E5p OGC dissection pilot" attempt 2's version, pinned
     (the wheel); the private dataset "E5p OGC source 49ccae72"; and the private datasets "E7 S1 bundle" to "E7 S5
     bundle" ("E7 S5 bundle" created from `~/Downloads/E7_bundle_S5.zip`, 1,136,984 bytes, sha256 `41f377fd...`). **No
     "E7 OGC FT-dissection S#" output version.**
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All; the first output must be the `OGC PREFLIGHT` lines,
     both ok.
  4. S6 runs **playroom's seed-0 half** (`j-1_p0`, `j0_p0` with the replicate pair, `j+1_p0`) on `cuda`: note 1's
     19,148-32,789 s, 6,391 s spare at the high end; **quota needed 9.22 h** (note 1's 5.44-9.22 session hours).
  5. Bring back `/kaggle/working/E7_bundle_S6.zip` (arcname `gn7/`).
  - At S6's ingest: the code-identity rule on S6's gsplat commit; room, kitchen, drjohnson, bonsai and counter
    byte-identical to S1-S5.
- **Next action: create "E7 S5 bundle", then run E7 S6 on Kaggle.** **Done:** see "E7 S6 (2026-10-26)".

### E7 S6 (2026-10-26)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `33a4bdfd`. Dace reported no Kaggle session
  running (S7 not started).
- **S6 done and ingested:** `E7_bundle_S6.zip` (sha256 `07921d8080dbcc4507d312c0dab6db27f6237f320c642d44b31d04b8a8dc78b4`,
  1,342,340 bytes): its 19 `gn7/` files (7 per-session files and six scenes' meta and results) committed unchanged,
  data only, in `kaggle/gn_e7/S6/gn7/` (`75d0209b`; gate `gate_20261026_122807_e7_s6_bundle.log`, 226 passed).
  Unzipped outside the repository; no `.npz`, `.ply`, `.pt` or `.py`, no `ogc-3dgs` tree. Working copies byte-identical
  to the zip; its CSV blobs were LF-normalized until `c8ba01f3`, zip bytes from it on (see "EOL-exact bundle storage").
- **Code identity:** S6 ran gsplat `33a4bdfd` (every row, `gn5_env_S6.json` and the meta's session record), the pushed
  head when it started; `17161955..33a4bdfd` over the rule's paths lists only `bench/gn/test_gn.py` (exempt).
- **Carried scenes:** `gn5_meta_<scene>.json` and `gn5_results_<scene>.csv` byte-identical (sha256) to the bundle that
  first committed them: room S1, kitchen S2, drjohnson S3, bonsai S4, counter S5. Restore lines not reported (optional).
- **Mechanics clean (playroom, seed-0 half), each as in S1-S5:**
  - 45 rows in `rows_ok`, all `ok`; `j-1_p0`, `j0_p0`, `j+1_p0` each settled on attempt 0 on `cuda`, phase `done`, OOM
    false; C3DGS's evaluation of every row with no error; no deviation, deadline guard or cut, unsettled process,
    failed or skipped step (242 steps, all ok); labels survived; `frozen_changed` empty on all 32 fine-tuned rows; the
    meta's `done` false (seed-1 half pending); the job log's exit code 0, not skipped by the cutoff;
  - `missing_or_failed` is exactly the 22 seed-1-half rows (planned for S8);
  - `cfg_args` `sh_degree` 3, `eval` True, `white_background` False; `loaded_size_check` ok: 1264 x 832 (`images`,
    factor 1), 225 views (Note 1's covered size); protocol ii used 29 test views;
  - OGC preflight: url and dataset both ok at HEAD `49ccae72`, tree `9feebced`; `first_ok` url; every row from the URL;
  - C3DGS build ok at `2a234af5`, its 7 deviations (Amendment 13 b) identical to S1-S5's;
  - image string (`py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04`) and wheel key
    (`33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5`, restored) identical to S1-S5;
  - **job 22,755.5 s** in the queue (`timings_s.job` 22,745.1): note 1's playroom seed-0 half 19,148-32,789 s, so
    **1.188 of the low end and 0.694 of the high** (S1 1.087 / 0.692, S2 1.373 / 0.855, S3 1.225 / 0.703, S4 0.984 /
    0.634, S5 1.196 / 0.760); processes 6,621.9 / 7,554.4 / 6,277.9 s (note 1's high 9,514 / 13,008 / 9,514); process
    GPU peaks 6,829,320,192-6,833,246,720 bytes allocated; setup (preflight 39.6, restore 10.7, install 130.4, C3DGS
    build 222.0) 402.7 s; **session 23,158.2 s = 6.43 h, 0.698 of note 1's 9.22 h** (5.44-9.22 session hours).
  - **Quota:** Dace reports S6 started with 8:40 h of Kaggle quota left, below the planned 9.22 h; the session used
    0.742 of it.
- **Not read:** `per_scene_parts`; no BD, P1, Delta or arm comparison (20 f).
- **E7 S7 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/75d0209b0e43a0fe7f335865464e9233c3121cd8/kaggle/gn_e7_bench_S7.ipynb`
     (pinned; unchanged since `318d50cc`, sha256 `cc89de7e9ba28dd95305f99b0559ea707ca9c6aecf9753eab4a05e6232008242`,
     LF); title **"E7 OGC FT-dissection S7"**.
  2. Attach exactly eight inputs, datasets and the pilot only: "E5p OGC dissection pilot" attempt 2's version, pinned
     (the wheel); the private dataset "E5p OGC source 49ccae72"; and the private datasets "E7 S1 bundle" to "E7 S6
     bundle" ("E7 S6 bundle" created from `~/Downloads/E7_bundle_S6.zip`, 1,342,340 bytes, sha256 `07921d80...`). **No
     "E7 OGC FT-dissection S#" output version.**
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All; the first output must be the `OGC PREFLIGHT` lines,
     both ok.
  4. S7 runs **truck's seed-0 half** (`j-1_p0`, `j0_p0` with the replicate pair, `j+1_p0`) on `cuda`: note 1's
     16,483-28,759 s, 10,421 s spare at the high end; **quota needed 8.11 h** (note 1's 4.70-8.11 session hours).
  5. Bring back `/kaggle/working/E7_bundle_S7.zip` (arcname `gn7/`).
  - At S7's ingest: the code-identity rule on S7's gsplat commit (the raw diff now lists `bench/gn/test_gn.py` and
    `bench/gn/check_s26.py`, both exempt; see the rule in "Amendment 20 note 1 and E7's build");
    `bench/check_e7_ingest.py` on the unzipped `gn7/`
    (room, kitchen, drjohnson, bonsai, counter and playroom carried, byte-identical to S1-S6; see "Amendment 20 note 5
    and the ingest checker (2026-10-26)").
- **Next action: create "E7 S6 bundle", then run E7 S7 on Kaggle.** **Done:** see "E7 S7 (2026-11-01)".

### E7 S7 (2026-11-01)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `5e189d0d`. Dace reported no Kaggle session
  running. Between S6's ingest and S7 only paper tooling, the E7 write-up pre-build and this file changed (see "E7
  write-up skeleton and check_s26 (2026-10-29; no E7 value read)", below).
- **S7 done and ingested:**
  - **The bundle:** `E7_bundle_S7.zip` (sha256 `9cda99c89e60067778fb3d6efd89f0500dd2e3e4f9f86480cbb03a1e2adfcec2`,
    1,555,336 bytes, from `~/Downloads`). Its 21 `gn7/` files (7 per-session files and seven scenes' meta and results)
    are committed unchanged, data only, in `kaggle/gn_e7/S7/gn7/` (`a35487ab`; gate
    `gate_20261101_000527_e7_s7_bundle.log`, 230 passed).
  - **Unzipped outside the repository** (`F:\tmp_e7s7_unzip`): no `.npz`, `.ply`, `.pt` or `.py`, and no OGC file
    (`gn5_ogc_preflight.json` is the preflight record).
  - **Working copies** are byte-identical to the zip; its CSV blobs were LF-normalized until `c8ba01f3`, zip bytes from
    it on (see "EOL-exact bundle storage").
- **Ingest checker:** `.venv/Scripts/python.exe -I bench/check_e7_ingest.py F:/tmp_e7s7_unzip/gn7`: **pass**, exit 0.
  - Bonsai, counter, drjohnson, kitchen, playroom and room are carried: CSV and meta byte-identical to the bundles that
    first committed them.
  - Truck is new in this session. No scene was extended (no seed-1 half ran), so note 5 did not apply.
- **Code identity:** S7 ran gsplat `5e189d0d` (every row, `gn5_env_S7.json` and the meta's session record).
  - `5e189d0d` was the pushed head when S7 started: pushed 2026-10-29 at about 22:47 (+0600), nothing pushed after it,
    and S7 started at 2026-10-31T10:42:50.
  - `17161955..5e189d0d` over the rule's paths lists `bench/gn/test_gn.py` and `bench/gn/check_s26.py`, both exempt,
    so no run-path file.
- **Mechanics clean (truck, seed-0 half), each as in S1-S6:**
  - **Processes:** `j-1_p0`, `j0_p0` and `j+1_p0` each settled on attempt 0 on `cuda`, phase `done`, OOM false, no
    failed check or error.
  - **Rows:** 45 in `rows_ok`, all `ok`; `missing_or_failed` is exactly the 22 seed-1-half rows (planned for S10).
    `frozen_changed` is empty on all 32 fine-tuned rows; labels survived; no C3DGS evaluation error.
  - **No deviation, deadline cut, unsettled process, failed or skipped step** (242 steps), no drop, no `stopped_17i`.
    The meta's `done` is false (seed-1 half pending); the job log's exit code is 0, not skipped by the cutoff.
  - **Sizes:** `cfg_args` `sh_degree` 3, `eval` True, `white_background` False. `loaded_size_check` ok: 979 x 546
    (`images`, factor 1), 251 views, identical to truck's in E5 (`kaggle/gn_e5/S2/gn5/`).
  - **OGC preflight:** url and dataset both ok at HEAD `49ccae72`, tree `9feebced`; `first_ok` url; every row from the
    URL.
  - **C3DGS build** ok at `2a234af5`; its 7 deviations (Amendment 13 b) are identical to S1-S6's.
  - **Image string** (`py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04`) and **wheel key**
    (`33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5`, restored) identical to S1-S6.
- **Timing:**
  - **Job** 16,305.3 s in the queue (`timings_s.job` 16,289.6). Note 1's truck seed-0 half is 16,483-28,759 s, so
    **0.989 of the low end and 0.567 of the high** (S1 1.087 / 0.692, S2 1.373 / 0.855, S3 1.225 / 0.703, S4 0.984 /
    0.634, S5 1.196 / 0.760, S6 1.188 / 0.694).
  - **Processes** 4,741.1 / 5,276.8 / 4,384.1 s (note 1's high 8,734 / 10,551 / 8,734). Process GPU peaks
    5,493,222,400-5,497,475,072 bytes allocated.
  - **Setup** (preflight 30.2, restore 5.8, install 128.6, C3DGS build 216.9) 381.6 s.
  - **Session** 16,686.9 s = **4.64 h**, 0.986 of note 1's low end and 0.572 of its high (4.70-8.11 session hours).
    Dace's figures, 381.5 and 16,686.8 s, are the same sums truncated (381.557 and 16,686.868).
- **Not read:** `per_scene_parts`; no BD, P1, Delta or arm comparison (20 f).
- **All seven seed-0 halves are in** (S1 room, S2 kitchen, S3 drjohnson, S4 bonsai, S5 counter, S6 playroom, S7
  truck). The seed-1 halves follow in S8-S11.
- **E7 S8 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/a35487ab94043a0aec8dff9ca478a209d1764a8a/kaggle/gn_e7_bench_S8.ipynb`
     (pinned at the S7 bundle commit; unchanged since `318d50cc`, sha256
     `1729e6046b67bee81fd8bc7f586af01e9c53a021f96e81bf94fcbe5d16e72398`, LF); title **"E7 OGC FT-dissection S8"**.
  2. Attach exactly nine inputs, datasets and the pilot only:
     - "E5p OGC dissection pilot" attempt 2's version, pinned (the wheel);
     - the private dataset "E5p OGC source 49ccae72";
     - the private datasets "E7 S1 bundle" to "E7 S7 bundle" ("E7 S7 bundle" created from
       `~/Downloads/E7_bundle_S7.zip`, 1,555,336 bytes, sha256 `9cda99c8...`).

     **No "E7 OGC FT-dissection S#" output version.**
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All; the first output must be the `OGC PREFLIGHT` lines,
     both ok.
  4. **What S8 runs:** kitchen's seed-1 half (`j0_p1`, `j-1_p1`, `j+1_p1`), then playroom's, in one lane. Note 1:
     playroom starts at 12,169-19,873 s, the lane ends at 21,869-36,825 s, 2,355 s spare at the high end (S8 is one of
     the tight sessions). **Quota needed 10.35 h** (note 1's 6.19-10.35 session hours).
  5. Bring back `/kaggle/working/E7_bundle_S8.zip` (arcname `gn7/`).
  - **At S8's ingest:**
    - the code-identity rule on S8's gsplat commit (expected raw diff: `test_gn.py` and `check_s26.py`, both exempt);
    - `bench/check_e7_ingest.py` on the unzipped `gn7/`. **Note 5 applies for the first time:** kitchen and playroom
      are extended scenes (the first bundle's CSV a byte prefix; the meta checked key by key; report-only differences
      and any new `stopped_17i` written into the S8 entry). Room, drjohnson, bonsai, counter and truck must be
      byte-identical to S1, S3, S4, S5 and S7.
- **Next action: create "E7 S7 bundle", then run E7 S8 on Kaggle.** **Done:** see "E7 S8 (2026-11-01)".

### EOL-exact bundle storage (2026-11-01; data and git attributes only)

- **What was wrong:** the system git config (`C:/Program Files/Git/etc/gitconfig`) sets `core.autocrlf=true`, and no
  attribute covered `kaggle/`.
  - So every bundle CSV (CRLF, Python's `csv` writer) was stored LF-normalized; the JSONs (LF) were stored as they
    are.
  - In E5-E7, 63 of 240 committed files had blob != zip bytes. All were CSVs, each blob the zip bytes with CRs removed,
    none with mixed endings.
  - The working copies in `F:\gsplat` equal the zips because they were copied in from them, and the checks read
    working copies (`bench/check_e7_ingest.py:67-69`, `:235-236`).
  - A fresh clone broke that equivalence:
    - with `autocrlf=false` (as on Linux), CSVs are LF, so S2-S7's ingest checks failed on every carried scene's CSV,
      note 5's byte prefix failed, and so did `test_gn.py:7610`;
    - with `autocrlf=true` (a fresh Windows checkout), the JSONs become CRLF, so every carried meta's check failed.
  - Value parsers were unaffected: `check_s19`-`s25`, and `e7.py` / `check_s26` on CRLF and LF stand-ins, give
    identical results.
- **The fix, `c8ba01f3`:**
  - **What changed:** a repo-root `.gitattributes` with `kaggle/gn_*/** -text`, plus `git add --renormalize
    kaggle/gn_*/`. 115 blobs now hold their working-tree bytes:
    - 108 result CSVs: E0 8, E1 2, E2 11, E2b 4, E2c 5, E3p 2, E3q 2, E3r 2, E4p 2, E4q 6, E5 15, E5p 1, E6 20, E7 28;
    - 7 local JSONs written with CRLF on Windows: `gn_e3r_memory` 1, `gn_e4_note_i` 3, `gn_e4q_note_i` 2,
      `gn_e6_flowers` 1.
  - **Gate:** `gate_20261101_130714_eol_exact_bundles.log`, 230 passed.
- **Checked before committing:**
  - each new blob equals its working-tree bytes, and with CRs removed equals its old blob exactly (115 of 115; only line
    endings changed);
  - all 240 E5-E7 blobs equal their zip entries in `~/Downloads` byte for byte;
  - none of the 52 changed files outside E5-E7 was rewritten on disk after its one commit (mtime before it). Git's
    `--follow` shows a copy for `gn_e6_flowers/header_read.json`, but `9f79e414` added it new (flowers' header read,
    above);
  - **no `.py` or `.ipynb` blob changed:** the six scripts inside `gn_*` directories (`gn_e4_note_i/cost7.py`,
    `feas7.py`, `header_read.py`; `gn_e4q_note_i/feas.py`, `header_read.py`; `gn_e6_flowers/header_read.py`) are now
    `-text`, but their blobs are unchanged.
- **Acceptance at `c8ba01f3`**, in fresh scratch worktrees (removed afterwards):

  | | `core.autocrlf=false` | `core.autocrlf=true` |
  |---|---|---|
  | E5-E7 working files equal to their zip | 240 / 240 | 240 / 240 |
  | `check_e7_ingest.py`, S2-S7, each against its own zip | all pass | all pass |
  | `check_s19`-`s25` | identical counts, 0 failures | identical counts, 0 failures |
  | gate | 229 passed, 1 failed | 228 passed, 2 failed |
  | `test_e7_ingest_check_note5...` (`:7610`) | passes (failed at `26ff3cfe`) | passes |

  The gate's failures predate this change: the same tests fail in a fresh worktree at `26ff3cfe`.
  - **`test_e5s_bundle_holds_no_ogc_file_and_no_commit_header`** (both settings) is a worktree artifact. The notebook's
    step 1b clones the fork when `{SRC_DIR}/.git` is not a directory (`kaggle/build_gn_e5s_preflight.py:162-163`), and
    in a git worktree `.git` is a file. A real clone has a directory.
  - **`test_e5_notebooks_are_the_builders_output`** (`autocrlf=true` only) is an EOL artifact outside `kaggle/gn_*/`:
    a fresh Windows checkout writes the committed notebooks as CRLF, and the builder writes LF. **Fixed** by
    `kaggle/*.ipynb text eol=lf` in the root `.gitattributes` (the commit after `0581a17d`; no notebook blob changed):
    in a fresh `autocrlf=true` worktree all 32 notebooks check out LF and the test passes.
  - Gate logs: `gate_20261101_131152_eol_accept_autocrlf_false.log`, `gate_20261101_131446_eol_accept_autocrlf_true.log`.
- **No PREREG note is needed.** Note 3's "compared as the zip's bytes" (`kaggle/PREREG_GN.md:4447-4449`) is unchanged.
  Its "(the working copies)" now holds on every clone, since the blobs are the zip bytes.
- **Run path:** `17161955..HEAD` over the rule's paths still lists only `bench/gn/test_gn.py` and
  `bench/gn/check_s26.py`. Neither `.gitattributes` nor any file of `c8ba01f3` is under those pathspecs.
- **From `c8ba01f3` on,** a bundle copied in unchanged is stored byte for byte. At each ingest, check that each new
  blob equals its zip entry (`git cat-file blob HEAD:<path>` against the zip), which replaces "each blob equals its
  file with CRs removed".

### E7 S8 (2026-11-01): the first note 5 ingest

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `8c1d6d16`. Dace reported no Kaggle session
  running.
- **S8 done and ingested:**
  - **The bundle:** `E7_bundle_S8.zip` (sha256 `3c1ea5dff835dcb1c24e478b0ed54d481ba9966a3730c72bcfc12953bc676f65`,
    1,781,142 bytes). Its 22 `gn7/` files (8 per-session files and seven scenes' meta and results) are committed
    unchanged, data only, in `kaggle/gn_e7/S8/gn7/` (`64fd4494`; gate `gate_20261101_235119_e7_s8_bundle.log`, 230
    passed).
  - **Unzipped outside the repository** (`F:\tmp_e7s8_unzip`): no `.npz`, `.ply`, `.pt` or `.py`, no OGC file.
  - **Byte for byte, under the EOL rule:** all 22 new blobs equal their zip entries (`kaggle/gn_*/** -text`, from
    `c8ba01f3`).
- **Ingest checker (`bench/check_e7_ingest.py`): pass, exit 0.** Every check passes.
  - **Carried, byte-identical** (notes 3-4): room, drjohnson, bonsai, counter, truck.
  - **Extended** (note 5, against the bundles that first committed them): kitchen (S2) and playroom (S6).
    - the session check: the processes run belong to halves planned for S8;
    - b.1-b.3: the earlier CSV is a byte prefix, its rows parse unchanged, the appended configs are S8's processes',
      they carry S8's name, and no (scene, config) appears twice;
    - c: every meta key classified;
    - c.1: 31 keys equal, `c3dgs_build`'s `ok` / `failed_step` / `missing`, and the seed-0 process records;
    - c.2: grow-only `sessions`, `ogc_sources`, `steps`, `deviations`, `failed_steps`, `skipped_steps`,
      `deadline_cuts`, `gn_history`, `processes` and `runs`, with only S8's additions;
    - c.3: the `rows_ok` superset, the `missing_or_failed` subset, `unsettled_processes`;
    - c.4: `results_exist`, `done`, `scene_device`, `timings_s`, `dropped`, `stopped_17i`;
    - c.5: INRIA members, the OGC clone pins, `gn.full` against the new `gn_history` entry, `note_ii.angles`.
  - **Report-only (c.6),** identical for both scenes:
    - `deadline` **differs**: each session's own epoch deadline;
    - `ogc_preflight` **differs**, only in its three `time_s` fields;
    - `note_ii.coverage` **differs**: 8 summary statistics under `all` (`max`, `p10`, `low_tercile.*`, ...) recomputed
      by S8's own harness pass;
    - equal: `c3dgs_build.path`, `data_deleted`, `ogc_source`, `note_ii.geometry`, `note_ii.orbit_reference`.
  - No new `stopped_17i`.
- **Dace's reading, confirmed independently of the checker:**
  - **CSVs:** for both, S7's copy (equal to S2's / S6's) is an exact byte prefix: kitchen 292,795 of 432,410 bytes,
    playroom 287,039 of 423,999. 22 rows were appended, exactly the 22 p1 configs S7 listed as missing, all session
    S8, all `ok`, no duplicate config.
  - **Metas:** the `j-1_p0`, `j0_p0` and `j+1_p0` records are equal. The new `j0_p1`, `j-1_p1` and `j+1_p1` are each
    settled on attempt 0 on `cuda`, phase `done`, OOM false. `sessions` are [S2, S8] and [S6, S8].
  - **Changed keys** are exactly `deadline`, `done`, `gn`, `gn_history`, `inria`, `missing_or_failed`, `note_ii`,
    `ogc_clone`, `ogc_preflight`, `ogc_sources`, `processes`, `rows_ok`, `runs`, `sessions`, `steps`, `timings_s`.
  - **Completeness:** `rows_ok` 67 and `missing_or_failed` empty for both; `done` false -> true.
- **Code identity:** S8 ran gsplat `8c1d6d16` (every appended row, `gn5_env_S8.json` and the meta's session record).
  - It was the pushed head when S8 started: the notebook clones the branch head, pushed 2026-11-01 13:29 +0600 (07:29
    UTC), and S8 started at 07:41:15. Nothing was pushed after it.
  - `17161955..8c1d6d16` over the rule's paths lists only `bench/gn/test_gn.py` and `bench/gn/check_s26.py`, both
    exempt.
- **Mechanics clean (seed-1 halves):**
  - **Rows:** `frozen_changed` empty on all 14 fine-tuned p1 rows of each scene; labels survived; no C3DGS evaluation
    error.
  - **No deviation, deadline cut, unsettled process, failed or skipped step;** both job logs exit 0, not skipped by the
    cutoff.
  - **OGC preflight:** url and dataset both ok at `49ccae72` / `9feebced`; `first_ok` url; both scenes from the URL.
  - **C3DGS build** ok at `2a234af5`, its 7 deviations identical to S1-S7's.
  - **Image string and wheel key** (`33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5`, restored) identical to S1-S7, so
    neither scene's j = 0 seed pair spans images.
- **Timing:**
  - **Kitchen h1** 14,205.3 s against note 1's 12,169-19,873 s (1.167 of the low end, 0.715 of the high). Processes
    `j0_p1` / `j-1_p1` / `j+1_p1` 8,388.3 / 2,147.0 / 2,063.0 s (note 1's high 13,142 / 2,995 / 2,995). GPU peaks
    9,273,108,992-9,481,847,808 bytes allocated.
  - **Playroom h1** 10,095.2 s against 9,700-16,952 s (1.041 / 0.596). Processes 5,737.7 / 1,562.8 / 1,506.8 s (note
    1's high 11,317 / 2,442 / 2,442). GPU peaks 6,829,626,880-6,833,108,480 bytes.
  - **Setup** (preflight 39.5, restore 14.6, install 137.5, C3DGS build 232.5) 424.0 s.
  - **Session** 24,724.5 s = **6.87 h**, 1.110 of note 1's low end and 0.664 of its high (6.19-10.35 h).
  - Each meta's `timings_s.job` is now cumulative over the scene's two sessions (46,380.7 and 32,825.6 s), the "only
    job, not smaller" transition of note 5 c.4.
- **Not read:** `per_scene_parts`; no BD, P1, Delta or arm comparison (20 f).
- **Scenes complete (all six processes): kitchen and playroom, 2 of 7.** Bonsai and counter follow in S9, room and
  truck in S10, drjohnson in S11.
- **E7 S9 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/64fd449486e117637cdafb7a9126ad023283725c/kaggle/gn_e7_bench_S9.ipynb`
     (pinned at the S8 bundle commit; unchanged since `318d50cc`, sha256
     `c25c820ce3dba5ee8cf45cfcf7f65ab0537230d572ae2fdac7c047bc3fbc1c45`, LF); title **"E7 OGC FT-dissection S9"**.
  2. Attach exactly ten inputs, datasets and the pilot only:
     - "E5p OGC dissection pilot" attempt 2's version, pinned (the wheel);
     - the private dataset "E5p OGC source 49ccae72";
     - the private datasets "E7 S1 bundle" to "E7 S8 bundle" ("E7 S8 bundle" created from
       `~/Downloads/E7_bundle_S8.zip`, 1,781,142 bytes, sha256 `3c1ea5df...`).

     **No "E7 OGC FT-dissection S#" output version.**
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All; the first output must be the `OGC PREFLIGHT` lines,
     both ok.
  4. **What S9 runs:** bonsai's seed-1 half (`j0_p1`, `j-1_p1`, `j+1_p1`), then counter's, in one lane. Note 1: counter
     starts at 12,231-18,760 s, the lane ends at 23,579-36,253 s, 2,927 s spare at the high end (a tight session).
     **Quota needed 10.19 h** (note 1's 6.67-10.19 session hours).
  5. Bring back `/kaggle/working/E7_bundle_S9.zip` (arcname `gn7/`).
  - **At S9's ingest:**
    - the code-identity rule (expected raw diff: `test_gn.py` and `check_s26.py`, both exempt);
    - `bench/check_e7_ingest.py`, against each scene's reference copy (note 6: the latest committed bundle holding it,
      S8 for all seven):
      - **bonsai and counter extended** under note 5;
      - **kitchen, playroom, room, drjohnson and truck carried**, byte-identical to their S8 copies (kitchen's and
        playroom's are S8's extended copies);
    - every new blob must equal its zip entry.
- **Resolved 2026-11-02 (Dace's decision), was open and blocking S9's ingest:** Amendment 20 note 6 (`9dbbe860`) and the
  checker change (`0a639a68`); see "Amendment 20 note 6 and the reference copy (2026-11-02)" below. The analysis as
  first recorded: kitchen and playroom, extended in S8, are *carried* in S9.
  - **The checker:** it compares every carried scene against the **earliest** committed bundle holding it (`first`,
    `bench/check_e7_ingest.py:217-222`, read at `:235-236`), i.e. kitchen against S2 and playroom against S6, not
    their extended S8 copies. So an honest S9 bundle fails.
  - **Shown on a stand-in:** S8's own bundle relabeled S9, all scenes carried unchanged from S8, gives `kitchen:
    byte-identical results CSV: FAIL` and `meta: FAIL`, the same for playroom, and `E7 INGEST CHECK: FAIL`.
  - **PREREG has the same gap:** notes 3-4 compare "the copies in the bundle that first committed them"
    (`kaggle/PREREG_GN.md:4449`, `:4496`).
  - **The run is unaffected:** S9's restore takes each scene's copy with the most settled processes
    (`kaggle/build_gn_e5_bench.py:334-341`, strict `>`), so it restores kitchen's and playroom's S8 copies (6 settled
    against 3) and carries them.
  - **Proposed, smallest:**
    1. A dated **Amendment 20 note 6**, alone: a carried scene is compared byte for byte against the copy in the
       latest committed bundle that holds it (its last extension, which itself passed note 5); note 5's "first
       bundle" reads the same way. It changes no rule for a scene never extended (all carried copies are identical).
    2. The checker: `first` becomes the latest earlier bundle per scene, plus a test (a scene extended in one session
       and carried in the next passes; a planted byte change against the extended copy fails).
       `bench/check_e7_ingest.py` is outside the code-identity paths.
- **Next action: create "E7 S8 bundle", then run E7 S9 on Kaggle** (note 6 and the checker change are in, so S9's
  ingest can proceed as above). **Done:** see "E7 S9 (2026-11-02)".

### Amendment 20 note 6 and the reference copy (2026-11-02; text and ingest tooling only, no run-path file)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `f1886f6c`. Dace reported no Kaggle session
  running; S9 starts after this push.
- **Commits** (each gated: `.venv`, pipefail, kept log, `GN_OGC_SRC`):

  | Commit | What | Gate log | pytest |
  |---|---|---|---|
  | `9dbbe860` | Amendment 20 note 6, alone (dated 2026-11-02, after S8's bundle `64fd4494`, before S9's run) | `gate_20261102_005037_a20_note6.log` | 230 |
  | `0a639a68` | `bench/check_e7_ingest.py`: the reference copy is the latest committed bundle holding the scene; tests | `gate_20261102_005711_check_e7_ingest_note6.log` | 231 |

- **Note 6:** at an ingest, a scene's reference copy is its meta and CSV in the latest committed E7 bundle that holds
  it, latest by session number among the bundles before the ingested session.
  - Notes 3-4's byte identity and note 5's extension check (b, c) compare against it, and note 5's "first bundle" reads
    "reference copy".
  - Why: a scene extended in session k is carried afterwards as session k left it. Every copy in the chain passed its
    own ingest check, so the latest copy carries the whole chain. A scene never extended has every copy identical to
    its first, so no earlier ingest reads differently.
  - It changes no verdict rule, scene, process, row or session.
- **The checker:**
  - `ref` replaces `first` (`bench/check_e7_ingest.py`, in `check`), so the latest earlier bundle per scene wins.
  - Each scene's line names its reference session ("carried (notes 3-4; reference copy S8, note 6)"); b.1 now reads
    "the reference copy is a byte prefix".
  - It stays standard library only and outside the code-identity paths.
- **The tests** (`test_e7_ingest_check_note6_reference_copy_is_the_latest_bundle`, plus the existing note 5 test, now
  sharing the room-extension builder `_e7_room_extension`):
  - on copies of the real S1-S8 bundles (bytes only, no value read), S8's bundle relabeled as S9 passes, with kitchen
    and playroom referenced to S8;
  - kitchen's CSV changed by one byte, or carried stale from S2, fails with exactly `kitchen: byte-identical results
    CSV: FAIL`;
  - an S10 extension of room built on a later committed copy (a planted "S5" copy differing in one CSV byte and in
    `reserve_s`) passes against it, and the same extension built on S1's copy fails b.1 and `c.1 equal: reserve_s`;
  - the existing planted failures (CSV prefix byte, foreign config, changed `j0_p0`, shrunk sessions, carried byte
    change) still fail.
- **The real S2-S8 ingests, re-checked with the new checker**, each against the committed bundles before it: all pass
  (exit 0, 0 FAIL lines).
  - Every scene's reference is the previous session's bundle.
  - S8 shows the same 6 report-only differences as at its ingest (kitchen and playroom: `deadline`, `ogc_preflight`,
    `note_ii.coverage`).
- **Run path:** `17161955..HEAD` still lists only `bench/gn/test_gn.py` and `bench/gn/check_s26.py`.
- **A later wording fix, `25c35cc1`** (test only; gate `gate_20261102_032652_test_note6_wording.log`, 231 passed):
  the test's comment and docstring now say its later room copy ("S5") is planted and synthetic, since no real scene has
  two different committed copies before an extension, and it asserts that premise on the committed S1 and S8 bundles.
  What the test checks is unchanged. Committed while S9 ran; held, and pushed before S9's ingest.

### E7 S9 (2026-11-02)

- **Orientation:** the tree was clean; HEAD `25c35cc1`, one commit ahead of `fork/bench/gn-vq` = `425dad52` (the held
  wording fix). Dace reported no Kaggle session running, so `25c35cc1` was pushed first (`425dad52..25c35cc1`).
- **S9 done and ingested:**
  - **The bundle:** `E7_bundle_S9.zip` (sha256 `760a706278c32b1aaf471dc15500cb6d71dbcb010848642842c5d8a4f664d5d5`,
    2,009,552 bytes). Its 22 `gn7/` files are committed unchanged, data only, in `kaggle/gn_e7/S9/gn7/` (`505c2305`; gate
    `gate_20261102_153739_e7_s9_bundle.log`, 231 passed).
  - **Unzipped outside the repository** (`F:\tmp_e7s9_unzip`): no `.npz`, `.ply`, `.pt` or `.py`, no OGC file.
  - **All 22 new blobs** equal their zip entries byte for byte.
- **Ingest checker (`bench/check_e7_ingest.py`): pass, exit 0.** The first ingest under note 6; every scene's reference
  copy is **S8**, the latest committed bundle holding it.
  - **Carried, byte-identical:** drjohnson, kitchen, playroom, room, truck (kitchen and playroom as S8 extended them).
  - **Extended** (note 5): bonsai and counter. Every check passes: the session check, b.1-b.3 and c, c.1-c.5, as listed
    in "E7 S8". S8's copies of both scenes are byte-identical to S4's and S5's, where they were first committed.
  - **Report-only (c.6),** identical for both scenes and in the same fields as S8:
    - `deadline` **differs**: each session's own;
    - `ogc_preflight` **differs**, only in its three `time_s` fields;
    - `note_ii.coverage` **differs**: the 8 statistics under `all` (`max`, `p10`, `p25`, `p50`, `p75`, `p90`,
      `low_tercile.rank_max`, `low_tercile.trace_share`), recomputed by S9's own harness pass;
    - equal: `c3dgs_build.path`, `data_deleted`, `ogc_source`, `note_ii.geometry`, `note_ii.orbit_reference`.
  - No new `stopped_17i`.
- **Dace's reading, confirmed independently of the checker:**
  - **CSVs:** S8's copy is an exact byte prefix: bonsai 293,989 of 434,294 bytes, counter 287,727 of 424,950. 22 rows
    appended, exactly the 22 p1 configs S8 listed as missing, all session S9, all `ok`, no duplicate config.
  - **Metas:** the p0 records are equal; `j0_p1`, `j-1_p1` and `j+1_p1` each settled on attempt 0 on `cuda`, phase
    `done`, OOM false; `sessions` are [S4, S9] and [S5, S9]; the changed keys are the same 16 as S8's.
  - **Completeness:** `rows_ok` 67 and `missing_or_failed` empty for both; `done` false -> true.
- **Code identity:** S9 ran gsplat `425dad52` (every appended row, `gn5_env_S9.json` and the meta's session record).
  - It was the pushed head when S9 started: pushed 2026-11-02 at about 01:06 +0600, and S9 started at 2026-11-01T21:28:16
    (03:28 +0600). `25c35cc1` was committed two minutes later and held.
  - `17161955..425dad52` over the rule's paths lists only `bench/gn/test_gn.py` and `bench/gn/check_s26.py`, both
    exempt.
- **Mechanics clean (seed-1 halves):**
  - **Rows:** `frozen_changed` empty on all 14 fine-tuned p1 rows of each scene; labels survived; no C3DGS evaluation
    error.
  - **No deviation, deadline cut, unsettled process, failed or skipped step;** both job logs exit 0, not skipped by the
    cutoff.
  - **OGC preflight:** url and dataset both ok at `49ccae72` / `9feebced`; `first_ok` url.
  - **C3DGS build** ok at `2a234af5`, its 7 deviations identical to S1-S8's.
  - **Image string and wheel key** (`33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5`, restored) identical to S1-S8.
- **Timing** (all three figures below note 1's low end, which is an estimate):
  - **Bonsai h1** 10,380.2 s against note 1's 12,231-18,760 s (0.849 of the low end, 0.553 of the high). Processes
    `j0_p1` / `j-1_p1` / `j+1_p1` 5,949.1 / 1,573.9 / 1,517.2 s (note 1's high 12,030 / 3,015 / 3,015). GPU peaks
    9,064,557,056-9,206,990,848 bytes allocated.
  - **Counter h1** 11,175.2 s against 11,348-17,493 s (0.985 / 0.639). Processes 6,662.0 / 1,695.1 / 1,643.8 s (note 1's
    high 11,295 / 2,757 / 2,757). GPU peaks 8,046,541,824-8,186,921,984 bytes.
  - **Setup** (preflight 29.9, restore 8.3, install 127.8, C3DGS build 215.7) 381.8 s.
  - **Session** 21,937.2 s = **6.09 h**, 0.914 of note 1's low end and 0.598 of its high (6.67-10.19 h).
- **Not read:** `per_scene_parts`; no BD, P1, Delta or arm comparison (20 f).
- **Scenes complete (all six processes): kitchen, playroom, bonsai, counter, 4 of 7.** Room and truck follow in S10,
  drjohnson in S11.
- **E7 S10 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/505c230596955b8047d1a327a67678865ef62d0c/kaggle/gn_e7_bench_S10.ipynb`
     (pinned at the S9 bundle commit; unchanged since `318d50cc`, sha256
     `7219ad092e67ad0c88344a0770a13f78a0e445dba81fc15140f846cd2d7e2fdb`, LF); title **"E7 OGC FT-dissection S10"**.
  2. Attach exactly eleven inputs, datasets and the pilot only:
     - "E5p OGC dissection pilot" attempt 2's version, pinned (the wheel);
     - the private dataset "E5p OGC source 49ccae72";
     - the private datasets "E7 S1 bundle" to "E7 S9 bundle" ("E7 S9 bundle" created from
       `~/Downloads/E7_bundle_S9.zip`, 2,009,552 bytes, sha256 `760a7062...`).

     **No "E7 OGC FT-dissection S#" output version.**
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All; the first output must be the `OGC PREFLIGHT` lines,
     both ok.
  4. **What S10 runs:** room's seed-1 half (`j0_p1`, `j-1_p1`, `j+1_p1`), then truck's, in one lane. Note 1: truck starts
     at 12,571-19,937 s, the lane ends at 20,627-33,967 s, 5,213 s spare at the high end. **Quota needed 9.55 h** (note
     1's 5.85-9.55 session hours).
  5. Bring back `/kaggle/working/E7_bundle_S10.zip` (arcname `gn7/`).
  - **At S10's ingest:**
    - the code-identity rule (expected raw diff: `test_gn.py` and `check_s26.py`, both exempt);
    - `bench/check_e7_ingest.py`, against each scene's reference copy, which is **S9** for all seven under note 6:
      **room and truck extended** under note 5 (room was first committed in S1, truck in S7; their S9 copies are
      byte-identical to those), and bonsai, counter, drjohnson, kitchen and playroom carried byte-identical to S9;
    - every new blob must equal its zip entry.
- **Next action: create "E7 S9 bundle", then run E7 S10 on Kaggle.**

### E7 S10 (2026-11-03)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `7fb734a7`. Dace reported no Kaggle session
  running.
- **S10 done and ingested:**
  - **The bundle:** `E7_bundle_S10.zip` (sha256 `e6649904c55e715d438ed9ea8e05b6883605387de309f336ed44c20b4c519f00`,
    2,243,391 bytes). Its 22 `gn7/` files are committed unchanged, data only, in `kaggle/gn_e7/S10/gn7/` (`ccb7a4f9`; gate
    `gate_20261103_003509_e7_s10_bundle.log`, 231 passed).
  - **Unzipped outside the repository** (`F:\tmp_e7s10_unzip`): only `gn7/*.json` and `gn7/*.csv`.
  - **All 22 new blobs** equal their zip entries byte for byte (checked in the index and at the commit).
- **Ingest checker (`bench/check_e7_ingest.py`): pass, exit 0, no FAIL line.** Every scene's reference copy is **S9**
  (note 6).
  - **Carried, byte-identical:** bonsai, counter, drjohnson, kitchen, playroom.
  - **Extended** (note 5): room and truck. Every check passes: the session check, b.1-b.3 and c, c.1-c.5, as listed in "E7
    S8". S9's copies of both scenes are byte-identical to S1's and S7's, where they were first committed.
  - **Report-only (c.6),** in the same fields as S8 and S9:
    - `deadline` **differs**: each session's own;
    - `ogc_preflight` **differs**, only in its three `time_s` fields;
    - `note_ii.coverage` **differs**, recomputed by S10's own harness pass: room in the 8 statistics under `all` (`max`,
      `p10`, `p25`, `p50`, `p75`, `p90`, `low_tercile.rank_max`, `low_tercile.trace_share`); truck in 7 of them (its `p25`
      is equal);
    - equal: `c3dgs_build.path`, `data_deleted`, `ogc_source`, `note_ii.geometry`, `note_ii.orbit_reference`.
  - No new `stopped_17i`.
- **Dace's reading, confirmed independently of the checker:**
  - **CSVs:** S9's copy is an exact byte prefix: room 295,000 of 435,829 bytes, truck 289,197 of 427,383. 22 rows
    appended, exactly the 22 p1 configs S9 listed as missing, all session S10, all `ok`, no duplicate config. One image
    string, in the appended rows and the session record.
  - **Metas:** the p0 records are equal; `j0_p1`, `j-1_p1` and `j+1_p1` each settled on attempt 0 on `cuda`, phase
    `done`, OOM false; `sessions` are [S1, S10] and [S7, S10]; the changed keys are the same 16 as S8's and S9's.
  - **Completeness:** `rows_ok` 67 and `missing_or_failed` empty for both; `done` false -> true.
- **Code identity:** S10 ran gsplat `7fb734a7` (every appended row, `gn5_env_S10.json` and the meta's session record).
  - It was the pushed head when S10 started: pushed 2026-11-02 at 15:43:22 +0600 (09:43:22 UTC), and room's job started at
    2026-11-02T11:05:08. Nothing was pushed after it until this ingest.
  - `17161955..7fb734a7` over the rule's paths lists only `bench/gn/test_gn.py` and `bench/gn/check_s26.py`, both
    exempt.
- **Mechanics clean (seed-1 halves):**
  - **Rows:** `frozen_changed` empty on all 14 fine-tuned p1 rows of each scene; labels survived; no C3DGS evaluation
    error.
  - **No deviation, deadline cut, unsettled process, failed or skipped step;** both job logs exit 0, not skipped by the
    cutoff.
  - **OGC preflight:** url and dataset both ok at `49ccae72` / `9feebced`; `first_ok` url.
  - **C3DGS build** ok at `2a234af5`, its 7 deviations identical to S1-S9's.
  - **Image string and wheel key** (`33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5`, restored) identical to S1-S9.
- **Timing** (all three figures inside note 1's ranges, unlike S9's, which were below the low end):
  - **Room h1** 13,020.2 s against note 1's 12,571-19,937 s (1.036 of the low end, 0.653 of the high). Processes
    `j0_p1` / `j-1_p1` / `j+1_p1` 7,684.9 / 1,897.3 / 1,891.9 s (note 1's high 12,967 / 3,120 / 3,120). GPU peaks
    9,628,125,696-9,757,920,768 bytes allocated.
  - **Truck h1** 8,430.2 s against 8,056-14,030 s (1.046 / 0.601). Processes 4,665.3 / 1,348.1 / 1,283.2 s (note 1's high
    8,960 / 2,164 / 2,164). GPU peaks 5,492,533,248-5,496,721,408 bytes.
  - **Setup** (preflight 31.8, restore 8.1, install 125.9, C3DGS build 218.1) 383.9 s.
  - **Session** 21,834.3 s = **6.07 h**, 1.037 of note 1's low end and 0.635 of its high (5.85-9.55 h).
- **Not read:** `per_scene_parts`; no BD, P1, Delta or arm comparison (20 f).
- **An input departure, from Amendment 20 l itself, no data effect:**
  - **What happened** (S10's Kaggle log, pasted by Dace; the bundle holds no list of inputs, so this entry is the record):
    the `discover` dump at 40.6 s lists only the e7-s2, s3, s5, s7 and s9 bundles. Dace added S1, S4, S6 and S8 about 14
    minutes into the run, after the restore. The restore lines:

    ```
    restoring bonsai from .../e7-s9-bundle (session S9, 6 settled processes)
    restoring counter from .../e7-s9-bundle (session S9, 6 settled processes)
    restoring drjohnson from .../e7-s3-bundle (session S3, 3 settled processes)
    restoring kitchen from .../e7-s9-bundle (session S9, 6 settled processes)
    restoring playroom from .../e7-s9-bundle (session S9, 6 settled processes)
    restoring room from .../e7-s2-bundle (session S2, 3 settled processes)
    restoring truck from .../e7-s7-bundle (session S7, 3 settled processes)
    ```

  - **Why it is a departure from 20 l, unlike S4's:** 20 l says "each session attaches every earlier E7 session's
    output", and note 4 meets that with each session's bundle dataset. Four of the nine were absent when the restore read
    the inputs. S4's departure was only from this file's attach list.
  - **No data effect, from the committed bundles:**
    - each restored copy is byte-identical to its S9 reference copy, and S10's carried scenes are byte-identical to S9;
    - the restore rule (sorted walk, strict `>`), re-run on the committed bundles, gives exactly these seven lines with
      the five. With all nine it picks room from S1 and kitchen and playroom from S8, each byte-identical to the copy
      restored, and the other four the same;
    - S9, the latest bundle, was attached from the start. That is why the restore lost nothing.
  - **The late additions could not reach the data:** `discover` and the restore run once, in cell 3
    (`kaggle/build_gn_e5_bench.py:356`, `:360`; 40.6 s, restore 8.1 s). After that the jobs read `/kaggle/input` only
    for OGC's source (`--ogc_dataset_root`, `:498`); both scenes' `ogc_source` is url, and the E7 bundles hold no OGC
    file. The timing of the additions is Dace's account: no file in the bundle records it.
  - **What PREREG requires: nothing beyond this record. No note.**
    - Its header asks for a dated section for a later *change* to a rule. S10 changes no rule, and S11 meets 20 l as
      written.
    - 20 l, note 1 and notes 3-4 set no procedure for a missed attachment, and no verdict rule reads the inputs.
    - Note 3 was needed because S2 could not meet 20 l and a substitute had to be stated. Nothing here needs a new
      reading.
    - The meta's `deviations` are a different thing (a job's departures from the method, 17 d); S10 added none.
  - **Open, Dace's choice, after S11:** whether FINDINGS section 26 carries one sentence on this. PREREG does not require
    it, but this file is the only place it is recorded, and a reader of PREREG and FINDINGS alone would assume 20 l held in
    every session.
- **Scenes complete (all six processes): kitchen, playroom, bonsai, counter, room, truck, 6 of 7.** Drjohnson follows in
  S11. No process was deferred.
- **E7 S11 on Kaggle:**
  1. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/ccb7a4f99d73dafc722a6781eacbaa4a6897e13f/kaggle/gn_e7_bench_S11.ipynb`
     (pinned at the S10 bundle commit; unchanged since `318d50cc`, sha256
     `8ca6f1ce27643cc5b08bf0ba5489bc8b8372e97b925c2bc38a42774e9c5bf1b9`, LF); title **"E7 OGC FT-dissection S11"**.
  2. **Before the run starts,** attach exactly twelve inputs, datasets and the pilot only:
     - "E5p OGC dissection pilot" attempt 2's version, pinned (the wheel);
     - the private dataset "E5p OGC source 49ccae72";
     - the private datasets "E7 S1 bundle" to "E7 S10 bundle", **all ten** ("E7 S10 bundle" created from
       `~/Downloads/E7_bundle_S10.zip`, 2,243,391 bytes, sha256 `e6649904...`).

     **No "E7 OGC FT-dissection S#" output version.** Check the `discover` dump in the log: it must list all ten bundles.
  3. Accelerator **GPU T4 x2**, Internet **on**. Save & Run All; the first output must be the `OGC PREFLIGHT` lines,
     both ok.
  4. **What S11 runs:** drjohnson's seed-1 half (`j0_p1`, `j-1_p1`, `j+1_p1`), alone in one lane, images on the CPU
     (Amendment 17 Note 1). Note 1: the lane ends at 10,855-20,028 s, 19,152 s spare at the high end. **Quota needed
     5.68 h** (note 1's 3.13-5.68 session hours).
  5. Bring back `/kaggle/working/E7_bundle_S11.zip` (arcname `gn7/`).
  - **At S11's ingest:**
    - the code-identity rule (expected raw diff: `test_gn.py` and `check_s26.py`, both exempt);
    - `bench/check_e7_ingest.py`, against each scene's reference copy, which is **S10** for all seven under note 6:
      **drjohnson extended** under note 5 (first committed in S3; its S10 copy is byte-identical to that), and bonsai,
      counter, kitchen, playroom, room and truck carried byte-identical to S10;
    - every new blob must equal its zip entry;
    - then "After S11, the E7 write-up", in "E7 write-up skeleton and check_s26".
- **Next action: create "E7 S10 bundle", then run E7 S11 on Kaggle with all ten bundles attached from the start.**

### E7 S11 (2026-11-03): the last session; all seven scenes complete; the blind rule still in force

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `82725251`. Dace reported no Kaggle session
  running.
- **THE BLIND RULE IS STILL IN FORCE, pending Dace's decision.** No `per_scene_parts`, BD, P1, Delta, arm value,
  `d_s` / `SD_pool` or verdict has been read, printed or written, and neither `e7.py` nor `check_s26.py` has run on the
  real root.
  - **Nothing in the tooling enforces this any more.** From `32758a0e` all eleven `S#/gn7` folders are tracked, so
    `check_s26.py`'s refusal (`refusal`, `bench/gn/check_s26.py:87-98`) no longer fires. `e7.py` never had one. Until Dace
    decides, do not run either on `kaggle/gn_e7`, not even with `--print`.
  - **The gate stays blind:** with eleven folders present, the test skips its real-root calls
    (`bench/gn/test_gn.py:7780`), with `load` and `tool` patched to fail in any case (`:7778-7779`), and the refusal is
    still exercised on a ten-folder fake root (`:7782-7786`). The other tests that touch `kaggle/gn_e7` copy bytes or use
    stand-ins.
  - **The log tail was read with digits masked;** S11's other reads took named mechanics fields only.
- **S11 done and ingested:**
  - **The bundle:** `E7_bundle_S11.zip` (sha256 `42c068bc5a5c8fc500025416a5ee76101ca6f6d07f17c7ad3c24754b38b4a850`,
    2,354,475 bytes). Its 21 `gn7/` files are committed unchanged, data only, in `kaggle/gn_e7/S11/gn7/` (`32758a0e`; gate
    `gate_20261103_191159_e7_s11_bundle.log`, 231 passed).
  - **Unzipped outside the repository** (`F:\tmp_e7s11_unzip`): only `gn7/*.json` and `gn7/*.csv`.
  - **All 21 new blobs** equal their zip entries byte for byte (checked in the index and at the commit).
- **Ingest checker (`bench/check_e7_ingest.py`): pass, exit 0, no FAIL line.** Every scene's reference copy is **S10**
  (note 6).
  - **Carried, byte-identical:** bonsai, counter, kitchen, playroom, room, truck.
  - **Extended** (note 5): drjohnson. Every check passes: the session check, b.1-b.3 and c, c.1-c.5, as listed in "E7
    S8". S10's copy is byte-identical to S3's, where it was first committed.
  - **Report-only (c.6),** in the same fields as S8-S10:
    - `deadline` **differs**: the session's own;
    - `ogc_preflight` **differs**, only in its three `time_s` fields;
    - `note_ii.coverage` **differs** in the 8 statistics under `all`, recomputed by S11's own harness pass;
    - equal: `c3dgs_build.path`, `data_deleted`, `ogc_source`, `note_ii.geometry`, `note_ii.orbit_reference`.
  - No new `stopped_17i`.
  - **The checker does not compare images:** `image` is in no class of note 5 c, and a session's `env` sits inside the
    grow-only `sessions`. So exit 0 says nothing about the change below.
- **Dace's reading, confirmed independently of the checker:**
  - **CSV:** S10's copy is an exact byte prefix, 289,733 of 427,851 bytes. 22 rows appended, exactly the 22 p1 configs
    S10 listed as missing, all session S11, all `ok`, no duplicate config.
  - **Meta:** the p0 records are equal; `j0_p1`, `j-1_p1` and `j+1_p1` each settled on attempt 0 on `cpu`, phase `done`,
    OOM false; `sessions` are [S3, S11]; the changed keys are the same 16 as S8-S10's.
  - **Completeness:** `rows_ok` 67 and `missing_or_failed` empty; `done` false -> true; job log exit 0.
- **Code identity:** S11 ran gsplat `82725251` (every appended row, `gn5_env_S11.json` and the meta's session record).
  - It was the pushed head when S11 started: pushed 2026-11-03 at 00:42:52 +0600 (18:42:52 UTC on 11-02). The notebook
    started at about 18:46:40 UTC (the meta's `deadline` less `DEADLINE_S`, 11.5 h; the job's start 20:01:13 less
    setup agrees to about 10 s). Nothing was pushed after it until this ingest.
  - `17161955..82725251` over the rule's paths lists only `bench/gn/test_gn.py` and `bench/gn/check_s26.py`, both
    exempt. `7fb734a7..82725251` is S10's data and this file.
- **Mechanics clean (seed-1 half):**
  - **Rows:** `frozen_changed` empty on all 14 fine-tuned p1 rows; labels survived; no C3DGS evaluation error.
  - **No deviation, deadline cut, unsettled process, failed or skipped step** (130 new steps, none failed); the job log
    exit 0, not skipped by the cutoff.
  - **OGC preflight:** url and dataset both ok at `49ccae72` / `9feebced`; `first_ok` url.
  - **C3DGS build** ok at `2a234af5`, with `<cstdint>`'s retry as before; 7 deviations, differing from S10's only in the
    torch / CUDA line.
- **Timing:**
  - **Drjohnson h1** 13,440.3 s against note 1's 10,855-20,028 s (1.238 of the low end, 0.671 of the high). Processes
    `j0_p1` / `j-1_p1` / `j+1_p1` 7,542.2 / 2,010.9 / 1,934.4 s (note 1's high 13,713 / 2,739 / 2,739). GPU peak
    4,690,517,504 bytes allocated, 12.5-13.2 GB host RSS.
  - **Setup** (preflight 48.5, restore 22.2, install 4,166.9 with the wheel build's 4,034.8 inside it, C3DGS build 226.7)
    4,464.3 s, against note 1's assumed 420 s; a rebuild is the case Note 4 and note 1 name (`kaggle/PREREG_GN.md:3388-3391`,
    `:4345`).
  - **Session** 17,904.6 s = **4.97 h**, 1.589 of note 1's low end and 0.876 of its high (3.13-5.68 h).
- **Not verified:** S11's own `discover` dump and restore lines were not given at this ingest, and the bundle holds no
  input list. That all ten bundles were attached rests on Dace's account. The checker confirms the data: every scene is
  byte-identical to, or a note 5 extension of, its S10 copy.
- **The image change (S1-S10 -> S11).** Every S1-S10 row has one image string, every S11 row the other:
  `py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04` ->
  `py3.13.16|torch2.11.0+cu130|cuda13.0|cudnn92700|driver580.178.04`.

  | Field | S10 | S11 |
  |---|---|---|
  | Python | 3.13.15 | 3.13.16 |
  | torch | 2.11.0+cu128 | 2.11.0+cu130 |
  | torch's CUDA | 12.8 | 13.0 |
  | cuDNN | 91900 | 92700 |
  | nvcc | `Build cuda_12.8.r12.8/compiler.35583870_0` | `Build cuda_13.0.r13.0/compiler.36424714_0` |
  | `cupy-cuda12x` | 14.0.1 | absent |
  | gsplat wheel key | `33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5` | `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5` |
  | `wheel_restored` | true | false (built, 4,034.8 s) |
  | torchvision | 0.26.0+cu128 | 0.26.0+cu130 |
  | torch_scatter | 2.1.2+pt211cu128 (wheel 10.9 MB) | 2.1.2+pt211cu130 (wheel 8.3 MB) |
  | `diff_gaussian_rasterization` wheel | 697,538 B, `de8a9d04...` | 575,096 B, `5d576f49...` |
  | `weighted_distance` wheel | 3,079,454 B, `ad026429...` | 3,080,733 B, `26900d28...` |

  - **Unchanged:** the driver 580.178.04; two Tesla T4s (capability 7.5, 15,636,037,632 B); gsplat 1.6.0 (version
    string); torchpq and PLAS absent; torchmetrics 1.8.2; numpy 2.1.3; pycolmap 4.2.1; remotezip 0.12.6.
  - **Host RAM:** 33,658,159,104 B total, 159,744 B under Note 2 C11's figure. C11 changes nothing with one scene in one
    lane.
- **The image rules: what PREREG says** (quotes from `kaggle/PREREG_GN.md`). `image_key` and `spans_images` are code
  names and appear nowhere in PREREG; the rule is Amendment 17 Note 2 C6, which E7 inherits (20 i).
  - `:3183-3185` (C6): "Each process records the Kaggle image it ran on (Python, torch, CUDA, cuDNN, driver). Any BD curve
    (one process per point) or j = 0 pair (two processes) whose processes ran on different images is reported as spanning
    images; nothing else changes (18 b)."
  - `:2783-2785` (18 b): "**No primary compares across images:** E5's P1 and P2 and their `SE_noise` compare rows inside
    one forked process (Amendment 17 b, d). Every session records its image (`*_env.json`), and any comparison across
    sessions or with E4p or E4q is reported with both images named."
  - `:2781-2782` (18 b, C3DGS's `<cstdint>` retry): "This is recorded as a deviation for every run on this image."
  - `:3595-3596` (19, part (b)): "each process records its Kaggle image, and any curve or j = 0 pair spanning images is
    reported so (18 b)."
  - `:4164-4165` (20 i): the protocol includes "Note 2 C6, C9, C11 and C12".
  - `:4188-4192` (20 j): the first session's seed-0 processes run "so that every arm's curve comes from one session and
    one image"; "The j = 0 seed pair and the seed-1 curve then span two sessions, which Note 2 C6 reports if the images
    differ."
  - `:4249-4250` (20 m, limits): "a split scene's seed pair can span two images (j)."
  - `:4318-4320` (note 1): "each scene's j = 0 seed pair (`p0` against `p1`) spans two sessions, and its seed-1 curve and
    arm R's seed-1 points come from one session. Note 2 C6 reports a pair that spans two Kaggle images."
  - `:4411-4412` (note 2 c.11): "each primary's per-scene part reports whether its seed-0 curve or its j = 0 seed pair
    spans Kaggle images".
  - `:3387-3388` (Note 4, the wheel): "If the image's key changed, the wheel is rebuilt."
  - **20 f and 20 h, and the fragile reading (`:4100-4101`),** name no image. Notes 3-6 name no Kaggle image in this sense.
  - **The code** (at `82725251`):
    - each row carries the job's image string (`kaggle/gn_e7_scene.py:213`, `e5.image_key`, `bench/gn/e5.py:478-484`);
    - `e7.scene_data` keeps it by (j, seed) (`bench/gn/e7.py:100-101`);
    - `e5.spans_images` (`bench/gn/e5.py:275-280`) returns two booleans: more than one image among the seed-0 curve's
      processes, and between the j = 0 seed-0 and seed-1 processes. It ignores its arm arguments, so all arms read alike;
    - `e7.py` calls it once, to put the result in the primary's per-scene part (`bench/gn/e7.py:175`), and lists each
      scene's sessions and images under `where` (`:435-436`);
    - nothing else reads either. `noise_n` (`:159-164`), `sd_bd` (`:259-268`), `run_tests` (`:248`) and `verdict_e7`
      (`:272`) take no image;
    - `check_s26.py` prints the two booleans and a count (`:371-373`, `:667-672`).
  - **a. Is a seed pair spanning two images allowed? Yes.** `:4191-4192` and `:4249-4250` foresee it. **It changes no
    computation:** C6 says "nothing else changes", and in the code it is a reported flag. It enters no noise estimate,
    SE, exclusion or fragile reading.
  - **b. Does anything require a re-run when the image changes? No line does.** Reruns are for failures (`:3590-3591`,
    `:4105`, 17 i), and no S11 process failed. The one image-driven action named is the wheel rebuild (`:3388`).
  - **c. Which scenes span images? Drjohnson only,** its j = 0 pair only: seed-0 curve one image (S3), j = 0 pair two
    (S3, S11), seed-1 curve one (S11). The other six ran both halves on the first image. What that touches, as defined:
    - **not touched:** drjohnson's BD values from the seed-0 curve, so its `Δ_s` (`:4051`), and g.6's replicate (`p0`);
    - **computed from both images:** drjohnson's `d_sp` pair, so its `d_s` and `v_s`, and through `v_s` the pooled
      `SD_pool` and `SE` (`:4048-4051`) of both primaries, so their statistics, margins and Holm order;
    - **also:** drjohnson's seed-0 against seed-1 `BD_R` difference, so the pooled `SD_BD` and `SE_BD` (`:4093`) and the
      fragile reading; and the secondaries using the j = 0 pair or the seed-1 curve (g.1, g.3 and g.4's noise, g.5).
    - `spans_images` does not test the seed-1 curve; in E7 each of those runs in one session.
- **cupy** (git grep over the repository; C3DGS's 51 text files read at `2a234af5` from GitHub, in memory; OGC's 77 at
  `49ccae72` from `F:\ogc_restore\ogc-3dgs`):
  - **No code imports cupy:** no `import cupy` or `from cupy` in our tracked Python, in C3DGS or in OGC. C3DGS and OGC
    have no mention of it at all.
  - **Every mention in our repository:**
    - `kaggle/gn_e3p_scene.py:250`: the one on S11's run path. It records `cupy-cuda12x`'s installed version in the env
      report and imports nothing. It names only that package, so "absent" does not show that no other cupy
      distribution was installed;
    - `setup.py:61-126`, `:187`: the `dev` extra; the wheel is built and installed without it (`pip wheel --no-deps`,
      `kaggle/build_gn_e5_bench.py:408`, and `{PIP} {wheel}`, `:412`, neither asks for an extra);
    - `gsplat/compression/png_compression.py:51`, `:636`: a docstring, and the error text raised if TorchPQ is missing.
      That `try` (`:632-637`) raises, it does not fall back. E3p's `PngCompression` call (`kaggle/gn_e3p_scene.py:304`) is
      `kmeans_backend="builtin"`, which needs neither;
    - `kaggle/build_gn_bench.py:346`, `build_gn_e2_bench.py:420`, `build_gn_e3p_bench.py:322`, `build_tilequant_bench.py:480`:
      earlier experiments' installs. E7's notebooks and builders (`build_gn_e5_bench.py`, `build_gn_e7_bench.py`) never
      name it, so in S1-S10 it came with Kaggle's image and sat unused. TorchPQ, the one library that would load it, was
      absent from all eleven sessions.
  - **Guarded imports, none of them cupy.** C3DGS: none. OGC: `make_figs.py:112`, `make_tables.py:639`, both off the run
    path. Ours, in code the run path can reach: `psutil` (`bench/gn/e4p.py:429`, `:448`; `kaggle/gn_e7_scene.py:423`),
    `resource` (`kaggle/gn_e3p_scene.py:157`), `plas` (`gsplat/compression/sort.py:37`), `fused_ssim`
    (`gsplat/losses.py:182`), `nvtx` (`gsplat/trace.py:51`).
  - **The one alternative-kernel path in reach is unrelated to cupy:** `gsplat/cuda/_backend.py:31` tries the compiled
    `csrc` and otherwise JIT-builds it. S11 shows no sign of that: its log has no such line, and the GN pass took 22.7 s at
    4.82 GB allocated, where S3's took 22.0 s at about the same peak. The GN pass is the part E7 uses gsplat's kernels for.
  - **S11's records:** the 71-line log tail (all lines kept), 130 new steps and the deviations hold no mention of cupy or
    torchpq, no ImportError, no fallback, no warning. The build record's only `cupy` is the env key.
  - **Not read:** third-party packages at Kaggle's versions. Locally, torch, numpy and pandas have no cupy import. scipy's
    has only its array-API adapters, for cupy arrays, and no code of ours creates one. The local import trace (`F:\pytest_logs\importtrace_e7_runpath.log`, `importtime_e7_runpath.log`) has no
    cupy module, but cupy is not installed locally, so that trace could not show a failed guarded attempt.
- **The wheel:**
  - **No file in the bundle names the wheel's commit.** `gsplat_build.log` stays in the work directory. The chain, from the
    code: the notebook checks out the branch head (`kaggle/build_gn_e5_bench.py:386-387`), records that `COMMIT` (`:388`),
    builds the wheel from that checkout (`:408`) with nothing in between that changes it, installs it (`:411-412`) and
    passes `COMMIT[:12]` to the job (`:497`, `kaggle/gn_e7_scene.py:226`).
  - **The key pins the source:** it is `HEAD:gsplat`'s tree and `HEAD:setup.py`'s blob (`:400`). `git rev-parse` at
    `82725251` gives `33734f894b0a...` and `95f8de51...`, as in `gn5_env_S11.json`. The glm submodule's gitlink is inside
    that tree.
  - **So S11's wheel has the same `gsplat/` source and `setup.py` as S1-S10's** (same two hashes at `17161955`, `7fb734a7`,
    `82725251`), compiled by CUDA 13.0 against torch 2.11.0+cu130 where theirs was by 12.8 against cu128. No run-path file
    changed (above).
- **The after-S11 procedure, once Dace lifts the blind rule** (replaces steps 2-6 of "After S11, the E7 write-up"; from a
  clean tree):
  1. `.venv/Scripts/python.exe bench/gn/e7.py kaggle/gn_e7 --out <outside the repo>/gn7_verdict.json > <outside the
     repo>/e7_stdout.txt`. `--out` always (its default writes into `kaggle/gn_e7`), stdout always redirected (it prints
     `Delta_bar` and `SE`, `bench/gn/e7.py:450-455`).
  2. Fill the skeleton: `check_s26.py --fill kaggle/drafts/FINDINGS_s26_E7_DRAFT.md --out <outside the repo>/s26_filled.md`.
  3. `check_s26.py --findings <outside the repo>/s26_filled.md` must print 0 failures; rerun after each edit.
  4. Move it into FINDINGS section 26 (summary paragraph after section 25's, Sources entry, the section at the end);
     `check_s26.py` with no arguments must print 0 failures; add `test_findings_section_26_numbers_recheck_from_the_repo`;
     `git rm` the draft; gate; commit.
  5. **FINDINGS section 26 carries one sentence on S10's late input attachment** ("E7 S10", the departure from 20 l) **and
     one on S11's image change.**
  6. **E7's results go in their own paper section, NOT in `paper/tex/sec5_2_e7design.tex`.** That file stays design only: it
     is the one `DESIGN_FILES` entry (`paper/tex/check_tex.py`), where Am20 items verify numbers. Result lines need CLAIMS
     rows first.
  7. Then the deferred `e7.py` fixes (`--out` required, `open` with `with` / `encoding`), allowed now that no session remains.
- **Open before step 2, flagged and not changed (no value involved):**
  1. **`check_s26.py:656` double-counts the wheel build in S11's setup.** `setup` sums every non-job timing, and
     `install_s` already contains `gsplat_wheel_build_s` (`kaggle/build_gn_e5_bench.py:385`, `:409`, `:422`), so S11's row
     would read 8,499.1 s, not 4,464.3 s. The tool and the text would agree, so the check would not catch it. S1-S10 have
     no such key. `check_s*.py` is exempt from the code-identity rule.
  2. **18 b asks for both images named** (`:2784-2785`) in any comparison across sessions. The skeleton gives only counts
     (`:279-305`; `check_s26.py:658`, `:667-672`). The S11 sentence should name both image strings.
  3. **The two new sentences must pass the numeric-token check** (`check_s26.py:818-820`: every token a filled string or
     listed constant). Image strings hold tokens outside `CONSTANTS`, so they need a filled string from the rows.
- **Scenes complete (all six processes): all 7.** No process was deferred, no added session is needed, and every
  `missing_or_failed` is empty.
- **Next action: Dace's decision on the blind rule.** Nothing runs `e7.py` or `check_s26.py` on the real root before it.

### Pre-unblinding fixes and the exploratory declaration (2026-11-03; `c95c369f`; no E7 value read)

- **Dace's decision:** these fixes first, pushed; then the unblinding. The three items open under "E7 S11" are closed by
  `c95c369f` (gate `gate_20261103_215625_e7_s26_preunblind.log`, 234 passed). `bench/gn/e7.py` and every other run-path
  file are untouched; only `check_s26.py`, the skeleton and `test_gn.py` changed.
- **1. Setup counts a built wheel once** (`session_seconds`, `bench/gn/check_s26.py`). S11's row now reads 4,464.3 s and
  17,904.6 s. Tested with S11's and S10's timing shapes.
- **2. Both images named (18 b):**
  - `⟨image_S1_S10⟩` and `⟨image_S11⟩` are filled from the rows' `image` strings. `image_facts` checks one image per
    session, each session's env file against its rows, and the tool's `where` and spans against the rows. On the real root it
    also requires all eleven sessions, one image before S11 and another in S11, and only drjohnson's j = 0 pair spanning.
  - The placeholder pattern now allows capitals. The strings pass the numeric-token check as filled strings.
  - The skeleton's "How the sessions ran" holds the S11 image sentence (`⟨image_change⟩`, `⟨image_span⟩`) and S10's
    late-attachment sentence. `SENTENCES` makes `check_s26.py` fail if either is removed.
  - Blind check of the strings (only the `session`, `image` and `kind` columns and the env files): every S1-S10 row holds
    the first image and every S11 row the second, each matching its session's env file.
- **3. THE DECLARATION: an exploratory sensitivity, declared at `c95c369f`, before unblinding.** It is not pre-registered.
  - **What:** both primaries with drjohnson's j = 0 seed pair left out of the noise pooling. Why: it is the one comparison
    inside `SD_pool` that spans Kaggle's two images.
  - **`SD_pool`** = sqrt(mean `v_s` over the other six scenes), with **six degrees of freedom** in the t quantiles and
    p-values.
  - **`SE` = that `SD_pool` / sqrt(7).** Dace's wording: "n for the noise drops by one; the per-scene Delta parts unchanged".
    `Δ_bar` still averages seven values, so the divisor stays 7, as `:4051` defines `SE` ("a mean of n single-process
    values"). Dividing by sqrt(6) instead would make `SE` 1.080 times larger; that is **not** the declared computation. This
    reading was Claude's, made blind, and is flagged to Dace.
  - **Unchanged:** every per-scene Δ, `Δ_bar`, criterion 2's count (5 of 7), `SD_BD` and the fragile reading. Holm's order is
    each test's own under this `SE`.
  - **Where:** `exploratory` and `df_tests` in `check_s26.py` only. With the full noise `df_tests` must reproduce `e7.py`'s
    tests exactly, and that is a check. The label's commit comes from git (`declaration_commit`, the first commit with
    `EXPLORATORY_LEFT_OUT`), and on the real root must follow S11's ingest.
  - **Reported only beside the pre-registered result,** with the label "exploratory, declared at `c95c369f` before
    unblinding; the verdict is the pre-registered computation". It is in no summary or headline, and changes no outcome,
    fragile flag or reading.
- **Still not verified:** S11's `discover` dump (see "E7 S11").
- **Phase B followed** (`12200d17`, the filled draft): see "E7 closed".

### E7 closed (2026-11-03): FINDINGS section 26, CLAIMS group H, Gap 3

- **The verdict (Amendment 20 f, h), n = 7, no scene dropped: Δ_refit and Δ_cb are both "equivalent; not superior" at
  δ = 0.07 dB, neither fragile.** Δ_refit `Δ_bar` -0.020086807 (`SE` 0.005561656, interval [-0.033238, -0.006936]); Δ_cb
  +0.008438079 (`SE` 0.011134979, [-0.012658, +0.029534]). The declared sensitivity (`c95c369f`) gives the same outcomes.
- **Commits:** `4171a88a` (post-hoc block in `check_s26.py`, skeleton, source commits), `3ca275bb` (FINDINGS section 26; section
  24's pointer), `f7f5c035` (CLAIMS group H, H1-H13; Gap 3; `check_tex.py` reads `[A-H]`). `check_s26.py` on `FINDINGS.md`: 272
  recomputed numbers (261 pre-registered and reported, 11 post hoc), 897 numeric tokens, 0 failures. Pytest 237.
- **Dace's reading (R1-R5), as checked; the docs use the corrected forms:**
  - **R1 confirmed.**
  - **R2 confirmed on size, corrected on sign.** P1 0.3540 minus P_FT 0.0467 = 0.3073 dB; 6.5%, 2.7%, δ 22.8%. Δ_refit's mean is
    negative, but it is positive on 4 of 7 scenes and the other six average +0.001579 without kitchen, and under `SE_BD` its
    interval holds 0. So the docs claim the size and not the sign.
  - **R3 corrected.** What K freezes and neither primary holds fixed includes the **kept splats' colours**, so it is not "the
    non-colour parameters" (`kaggle/PREREG_GN.md:4154`; `:4005-4007`). No arm separates them. K's +0.438 dB is C3DGS's evaluation
    at one point and unequal bytes; protocol ii reads +0.4360. CG is the other half of the reading: K loses 17.2% of the shrink,
    CG 103.8%.
  - **R4 confirmed but one.** Under the scene-spread `SE` Δ_refit's m 2.201 misses the first position's 2.447, but the TOST's
    own order puts Δ_cb first (m 4.965), so Δ_refit is tested second, at 1.943, and passes. The block reports both. All
    the others hold as stated (kitchen; `SE_BD`; replicate 0.012846400; the sensitivity; g.5's 7 of 7; g.6's 2.310).
  - **R5 holds narrowed.** Δ_refit freezes the AC and DC grids together, so E7 speaks for the two grids' re-fit, not AC alone. It
    is the lead at equal rate in the mean, not PSNR alone. The byte effect stands (E5, E13, F9; g.8, R against G). Gap 3 is closed for
    what E7 tested, and what stays open is stated there. E16 needs no change; E17 and E18 are rescoped, with E5, E13, F9 and
    headline 2.
- **The arms:** `kaggle/PREREG_GN.md:3987-3994`, `:3996-4007`; `kaggle/e7_scenes.py:59-68`; `kaggle/e7_hooks.py:229-242`.
- **What C3DGS's fine-tuning trains,** at `2a234af5`: seven Adam groups, `scene/gaussian_model.py:228-266`, built by
  `finetune.py:24`; learning rates `arguments/__init__.py:102`, `:106-109`. `_features_dc` 0.0025 (`:235-237`), `_features_rest`
  0.000125 (`:240-242`), `_opacity` 0.05 (`:245-247`), `_scaling` 0.005 (`:250-252`), `_scaling_factor` 0.005 (`:255-257`),
  `_rotation` 0.001 (`:260-262`), `_xyz` 0 (`:230-232`; `spatial_lr_scale` 0 at `:69`). Indices do not train (`:797`, `:805`).
  The colour table is the K codewords followed by the kept rows. Read, not run.
- **Changed from the older procedure:** the skeleton `kaggle/drafts/FINDINGS_s26_E7_DRAFT.md` stays, as the fixture of
  `check_s26.py`'s tests; only the filled copy was removed. `test_paper_tex_amendment_items_verify_design_lines_only` now uses
  `1.415` and `0.066`, since section 26 quotes `2.841` and `0.3131`.
- **Stale paper lines, left for the paper step:** `paper/tex/sec4_dissection.tex:68-69`, `sec6_limits.tex:25-27`, `:39` say the re-fit's
  effect is untested or that E7's results are not reported. The paper's prose says H1 and H2 for its hypotheses, which are not
  CLAIMS rows H1 and H2; `check_tex` still passes.
- **Left open, Dace's call:** CLAIMS Gap 8 (H9 bears on it; its status was not changed); section 25's "E7 (planned)" (true when
  written; no pointer added); S11's `discover` dump, not checked; why P1's seed-0 curve reads below seed-1 on all seven scenes.
- **Next action (done, see below): the paper's results section for E7, in its own file, not `sec5_2_e7design.tex` (that file
  stays the one `DESIGN_FILES` entry).**

### Paper step 1: E7's results (2026-11-04)

- **Commits:** `85c212f8` (hypotheses renamed), `38fe8856` (figures, `check_figs`), `b277b38a` (`sec5_3_e7results.tex`), `be7cda63`
  (stale lines). `check_tex`: 334 lines, 82 result lines, 189 numbers, 0 failures. `check_figs`: 1482 checks, 0 failures. Pytest 238.
- **The build:** 20 pages, no undefined reference or citation, no overfull line (`latexmk -pdf -g`, `BIBINPUTS` set, `-outdir`
  outside the repository). The PDF numbers Section 5.3 as 6.3, because Related work is numbered.
- **The rename:** the paper had only H1 and H2, in `sec3_replication.tex` (`:1`, `:61`) and `sec5_finetuning.tex:1`; **no H3**, and no
  label or ref. They are now Q1 and Q2. `test_paper_tex_h_tokens_are_only_claims_rows` holds it. Neither Q is defined in prose yet;
  the introduction should do that.
- **The figures:** `paper/figs/out/e7_t4_primaries.{tex,csv}`, `e7_t4_tests.tex`, `e7_t5_secondaries.{tex,csv}`,
  `e7_f6_deltas.{pdf,png,csv}`, `e7_f7_arm_curves_{room,kitchen}.{pdf,png,csv}`. `e7_make_all.py` draws F7 for both scenes.
  F7's ticks now span each panel's range (they were cut at six from the left).
- **`check_figs` had not covered E7:** it now checks these outputs against `check_s26.py`'s independent recompute (`load`,
  `independent`, `df_tests`; no `e7.py`) and section 26. Planted errors in a CSV and a `.tex` each failed.
- **Choices in 5.3:**
  - `check_tex` needs a number at its source's rounding, so the shrink reads 0.3073 dB and δ 22.8%, not "about 0.31".
  - "Carried mostly by", as 20 h and H5 say, not "comes from".
  - The parameter list includes the scaling factor, as H5 does.
- **Also fixed:** `sec6_limits.tex:11` said one image per experiment, no longer true of E7 (H13). The `sec6_limits.tex` paragraph is
  retitled "The colour grids' re-fit."; `sec4_dissection.tex`'s subsection title "The AC colour grid: bytes only" stays.
- **Open for the paper:**
  - **Figures land after the references:** F1 (`fig:f1`, `sec3_replication.tex:57`) is 500 pt too tall for a page ("Float too large"),
    and float order then holds every later figure, F6 and F7 included, to the end. It predates this step.
  - Gap 8 is unchanged, as Dace asked.
- **Next action (done, see below): the abstract and introduction.**

### Paper step 2: readability, layout, abstract and introduction (2026-11-04)

- **Counts at the end:** `check_tex` 370 lines, 92 result lines, 208 numbers (27 by rounding), 0 failures. `check_figs` 1482 checks, 0
  failures. `check_s26` 272 numbers, 0 failures. Pytest 240. **22 pages,** no undefined reference, no overfull line, no oversized float.
- **`check_tex` rounding** (`rounded_match`): a prose number on a cited line may equal a more precise cited number rounded to its own
  decimals, with at least 2 significant digits, the cited rows looked at before the cited sections; two different numbers rounding to
  it fail as ambiguous, unless one is a rounding of the other. Uncited lines, design lines and counts stay exact, and tables are not read.
- **Section 5.3:** about 3 significant digits in the prose. Critical values stay at 3 decimals (2.841, 2.365, 1.943, 2.447), as in 5.2. The
  source already used `\ref` for every section; `test_paper_tex_references_use_ref` now holds that.
- **Layout:** F1 at 8.3 in, one legend per column, labels once (`paper/figs/f1_rd_curves.py`; the per-scene panels are unchanged).
  `placeins` with its `section` option, and `\FloatBarrier` before the references. Pages: Figures 1-6 on 8, 10, 11, 12, 17, 18; Tables 1-7 on 6,
  13, 13, 14, 16, 16, 17; the appendix on 20; the references after it.
- **The blind rule had no source in FINDINGS or CLAIMS,** and it is not in PREREG. FINDINGS section 26 now says what it was, a working
  rule recorded here, not part of Amendment 20, and enforced by `check_s26.py`'s refusal only until S11; CLAIMS H14 restates it. It covers
  E7 only.
- **Q1 and Q2:** defined in the introduction, tagged in `sec3_replication.tex` and `sec5_finetuning.tex`. **Q3 was proposed to Dace and
  not added:** E7's question stays in words until Dace decides.
- **Still `\TODO`:** the title, the authors and the appendix.
- **Next action (superseded by "Wrap-up"): Dace's reading of the abstract, the introduction and Q3.**

### Wrap-up of the E7 session, and the session commands (2026-11-05)

- **`.claude/commands/` (`934a0366`):** `/wrapup` flushes a session's state here before `/clear`, and `/catchup` reads the state after
  `/clear` and changes nothing. They may not load until a restart. They are outside the code-identity pathspecs.
- **The raw run-path diff `17161955..HEAD` lists three files:** `bench/gn/test_gn.py`, `bench/gn/check_s26.py` and, since `3ca275bb`,
  `bench/gn/check_s24.py` (one constant, for section 24's forward pointer). All three are exempt, and no run-path file is listed.
- **Paper step 2, by commit:**
  - `b51a317b`: `check_tex` accepts a rounded number on a cited line, with the ambiguity rule and its tests;
  - `b6a2e5cf`: section 5.3 at about 3 significant digits, the reference test, the `sec2_setup.tex` image line;
  - `fcacde41`: F1 on one page, `placeins`, `\FloatBarrier` before the references;
  - `26321f6b`, `6e458b01`: `abstract.tex` and the introduction, Q1 and Q2 defined and tagged, CLAIMS H14 and FINDINGS section 26's blind-rule
    sentence;
  - `1ce7ee28`: this file.
- **Standing rules, as Dace states them in `/catchup`:** no OGC files committed, pushed or bundled; the OGC dataset stays private; the
  author's email is paraphrased, never quoted; every amendment or note is committed alone before its code; no run-path code changes between
  sessions unless a bug forces one; the gate before each commit; ancestor check and fast-forward push only; no push while a Kaggle
  session runs; Dace's readings are confirmed before they go into docs.
- **Open, not started:**
  - **Dace's step 3 edits are pending:** the abstract, the Q2 sentence, Q3 (proposed: what carries the shrink between Q1's and Q2's answers;
    not added), the title, the authors and the appendix. The last three are still `\TODO`, and nothing here has been edited since Dace read them.
  - The deferred `e7.py` fixes (`--out` required, `open` with `with` / `encoding`).
  - CLAIMS Gap 8 is unchanged, as Dace asked; H9 bears on it. S11's `discover` dump was never checked. Why P1's seed-0 curve reads below seed-1
    on all seven scenes was not looked into.
- **The heads:** the fork head is the commit holding this entry, whose parent is `934a0366`.
- **Next action (superseded by "Paper step 3"): Dace's step 3 edits to the abstract, the Q2 sentence, Q3, the title, the authors and the
  appendix; then the deferred `e7.py` fixes.**

### Paper step 3: Dace's edits, Q3, title and author (2026-11-05)

- **Counts at the end:** `check_tex` 377 lines, 94 result lines, 211 numbers (28 by rounding), 0 failures. `check_figs` 1482 checks, 0
  failures. `check_s26` 272 numbers, 0 failures. Pytest 241. **22 pages,** no undefined reference, no overfull line.
- **Commits:**
  - `db4bd3ea`: Dace's abstract sentence on E7 (lead-in joined with ", and" so that the sentence has one colon); the introduction's Q2 margin
    sentence, with F1's threshold (2 x `SE_noise`, 0.0174 dB). The matching SE's threshold, 0.0246 dB, is in FINDINGS section 25 and not in
    F1, so it is not quoted.
  - `3a12dadc`: Q3, E7's pre-registered part only; its wording follows Amendment 20 h's reading. Defined in the introduction's Questions
    paragraph (plus one sentence defining the shrink and delta), tagged in 5.2's Question paragraph, the `sec5_finetuning.tex` header comment and
    5.3's first paragraph. "Outside Q3's answer" in the introduction and a sentence opening 5.3's report-only paragraph keep the K and CG
    reading out of it. `test_paper_tex_q_tokens_are_only_the_three_questions` holds the tokens, the tags and those sentences. CLAIMS' naming line
    now says Q1, Q2 and Q3.
  - `6d1dd5d1`: title, author, affiliation. The email stays `\TODO`, Dace's to decide; "independent" stays in the contributions.
- **The count pin:** `test_paper_tex_amendment_items_verify_design_lines_only` pins `check_tex`'s number count, so a prose edit that adds a
  number fails the gate until the pin follows (208 to 210 to 211 here).
- **What the appendix's `\TODO` was meant to hold, two sources that differ:** the stub's text (`c7d80e37`) says the full amendment history, the
  session records, per-scene F1 panels, the checkers and how to rerun them. The stub's comment points at the paper-readiness audit's outline
  (2026-10-20, in that session's transcript only, session `0f7c2801`), whose item 7 is C1-C8 and D1-D3, the PNG-codec work, without
  checkers for FINDINGS sections 1-10. The per-scene F1 panels are already in the body's Figure on all seven scenes. **Not written; Dace decides.**
- **Not changed, for Dace:** the abstract's 0.307 dB is E7's own rows (H4, post hoc), and the same abstract's 0.3558 and 0.0425 subtract to 0.3133.
- **Build note:** with `-outdir`, `BIBINPUTS` must be the folder's absolute path; `.` leaves every citation undefined while latexmk exits 0.
- **The heads:** the fork head is the commit holding this entry, whose parent is `6d1dd5d1`.
- **Next action (done, see "Paper step 4"): Dace's decision on the appendix's contents and on the email; then the deferred `e7.py` fixes.**

### Paper step 4: the shrink wording, the appendix, the email and the `e7.py` fixes (2026-11-05)

- **Counts at the end:** `check_tex` 423 lines, 98 result lines, 215 numbers (28 by rounding), 0 failures. `check_figs` 1482 checks, 0
  failures. `check_s26` 272 numbers, 0 failures. Pytest 243. **25 pages,** no undefined reference, no overfull line. The appendix is on
  pages 20-23. No `\TODO` is left in the paper's text.
- **Commits:**
  - `10550619`: the shrink. The abstract is Dace's sentence, with "(E7)" added after "A third experiment" so that the name is defined. The
    introduction's Q3 answer is in dB, followed by a separate labelled sentence, with `H4` in the citation because no H token may be in the prose
    (`test_paper_tex_h_tokens_are_only_claims_rows`). "Neither is fragile" stays in the answer. In 5.3 "about a quarter" followed from the
    outcomes inside "What the outcomes bound"; it now has its own paragraph, "Against the shrink (post hoc; not an additive split)".
  - `ca5b722f`: `paper/figs/appendix_tables.py` and `test_paper_appendix_tables_recompute_every_cell`. The history table has every heading of
    Amendments 17-20, so 22 rows: Amendment 20's notes 1-6 and also the notes and errata of 17, 18 and 19. A third generated table, the checker
    map, keeps that table's cells untyped too.
  - `81689d8e`: `paper/tex/appendix.tex`, with `array` and `longtable` in `main.tex`, and Dace's email in place of its `\TODO`.
  - `6a871193`: the `e7.py` fixes.
- **Written narrower than first drafted, for what is checkable:** "each amendment before the data it governs" is false for the Amendment 17 erratum,
  dated after E5 ran, so the appendix says each experiment's registering amendment came before its first bundle, and the test checks that
  (git ancestry, for 17, 19 and 20). `check_s26.py` does import `e7.py` as its tool of record, so it "runs that tool and recomputes independently".
- **OGC's code, as the appendix states it:** not redistributed, no file in the repository or any bundle (E12); all 110 scene records across
  E5, E6 and E7 name `url` as their source, so the private dataset is not mentioned. `bench/gn/ogc_derived.py` is named as derived code under
  the same licence.
- **The appendix's commands were run without `GN_OGC_SRC`:** all 16 section checkers exit 0, as do `e7.py`, `check_figs` and `check_tex`.
  `make_all.py` and `e7_make_all.py` were not rerun here (they rewrite committed PDFs); no script in `paper/figs/` names OGC.
- **The `e7.py` fixes:** `--out` required, each `open()` in a `with` with `encoding="utf-8"` (`newline=""` for the CSVs). The JSON write keeps
  text mode, so its bytes do not change on Windows. Over `kaggle/gn_e7`, before and after: the verdict is byte-identical (sha256
  `8e8ed21389883bdd0172ce1fb0843c7b4b15ee3ae8a6a1e7a86d89bdc126cbe6`, 1,760,088 bytes) and `check_s26`'s output is identical.
- **The code-identity rule is retired, E7 being closed:** no session is left to protect, so run-path files may change under the gate alone, and the
  raw run-path diff need no longer be checked. It stands as the record of how sessions S1-S11 ran. `.claude/commands/catchup.md` still lists "no run-path code
  changes between sessions" among the standing rules; it was not edited, Dace's to decide.
- **Build note:** latexmk stops with exit 12 on a LaTeX error and then reports every reference as undefined, so read the first `^! ` in the log.
- **Still open:** CLAIMS Gap 8 is unchanged, as Dace asked; S11's `discover` dump was never checked; why P1's seed-0 curve reads below seed-1 on all
  seven scenes was not looked into.
- **The heads:** the fork head is the commit holding this entry, whose parent is `6a871193`.
- **Next action (superseded by "After paper step 4"): none queued; Dace's reading of the whole paper.**

### After paper step 4: the email, `ogc_derived.py`'s licence check and `catchup.md` (2026-11-05)

- **The email:** `81689d8e` put `taifurrahman0606@gmail.com` at `paper/tex/main.tex:27`. Dace's request carried the decision line with its
  template unfilled, so the file is unchanged and no commit was made; Dace's earlier instruction was that this address stays.
- **`bench/gn/ogc_derived.py` is derived, not independent** (compared with `vq.py` at `49ccae72`, `F:\ogc_restore\ogc-3dgs`). Ours to theirs:
  `ogc_init_probs` :40-48 to :30, 32; `ogc_init` :51-60 to :21, 33-36; `make_reseed` :63-82 to :74-84; `metric_matrices` :128-137 to :22-29;
  `ogc_arith` :89-122 to :39, 42-53, 59-62, 69-73, 79-82; `gram_kmeans_ours` :140-209 to `gram_kmeans` :17-88 (for example :168-170 equal
  :37-39 token for token). `ogc_layout` :85-86 has no counterpart. `test_gram_kmeans_ours_reproduces_their_gram_kmeans` and CLAIMS A6 hold the result identical.
- **Its header already does what the licence asks, and is unchanged:** the terms' URL and both `Required Notice:` lines, verbatim. The licence asks for copies of
  those lines, so the licensor's "Copyright (c) 2026 Krzysztof Pietroszek" stays rather than a shortened form. The notice is also beside the derived parts in
  `diagnostics.py` and `gn_vq.py`.
- **No Apache-2.0 claim names it:** no SPDX or Apache line in the file; `setup.py`, `pyproject.toml` and `pytest.ini` have SPDX lines for themselves only; `README.md` states no licence;
  `bench/` is no package (no `__init__.py`, `find_packages` lists only `gsplat`) and `MANIFEST.in` omits it, so it ships in no wheel or sdist. The root `LICENSE` is Apache-2.0
  with no carve-out and does not name it. There is no NOTICE file, so none was added. Not changed; for Dace.
- **History:** the derived code entered on 2026-10-02 inside `e4q.py` (`8293223f`) and `test_gn.py` (`9db4cf8b`). Neither carried a notice then. Amendment 17 (2026-10-06, `PREREG_GN.md:2569`), written after that, says OGC's code "is never copied or vendored". The notice and
  the file itself came with `459f7318` (2026-10-09), `gram_kmeans_ours` with `8b486e3d`. PREREG first names the file in Amendment 18 (`f13193cb`, committed after `459f7318`), item c on the
  notice and item d on the row. History was not rewritten.
- **Open for Dace:** the appendix says "OGC's code is not redistributed", while the file's header says "these parts are distributed" under the licence. No file of OGC's is in the repository,
  but adapted lines are. The appendix's "own code" and "for the report-only row" are also narrower than the header's uses (E4q's ladder, the tests, the unused fallback). Not reworded: the
  request's derived branch did not ask for it.
- **`.claude/commands/catchup.md` (`1b934e97`):** the run-path rule removed and "code-identity rule retired with E7 (HANDOFF)" added, every other rule kept. `wrapup.md` never stated the rule, so it is unchanged.
- **The PDF:** `F:\gsplat_paper_draft.pdf`, outside the repository, built from this head's sources.
- **The heads:** this entry was first committed as `ba93a49d` (parent `1b934e97`); the fork head is the commit correcting its Amendment 17 line, whose parent is `ba93a49d`.
- **Next action (superseded by "Licence cleanup"): Dace's read of the paper.**

### Licence cleanup: the appendix's wording, NOTICE and the derived-code headers (2026-11-07)

- **The email:** Dace kept `taifurrahman0606@gmail.com` (`paper/tex/main.tex:27`); no commit.
- **`93086e21`, the appendix:** Dace's wording replaces "not redistributed". No file of OGC's is in the repository or any bundle;
  `bench/gn/ogc_derived.py` holds code adapted from it, used for `ogc_gram_ours`, E4q's ladder and the tests. The sentence names that file
  only; NOTICE lists the other parts.
- **`3d07de3a`, comment headers only.** Each edited file's AST is identical to HEAD's, and `ogc_derived.py`'s differs only in its module
  docstring. It also adds NOTICE (new) and a License section in README naming NOTICE. The derived parts, ours (lines after the commit) to OGC's
  `vq.py` at `49ccae72`:
  - `bench/gn/ogc_derived.py`, the whole file: `ogc_init_probs` :39-47 to :30, 32; `ogc_init` :50-59 to :21, 33-36; `make_reseed` :62-81 to
    :74-84; `ogc_arith` :88-121 to :39, 42-53, 59-62, 69-73, 79-82; `metric_matrices` :127-136 to :22-29; `gram_kmeans_ours` :139-208 to
    `gram_kmeans` :17-88. `ogc_layout` :84-85 is ours, and the file is listed whole.
  - `bench/gn/diagnostics.py`: the `"ridge_mean"` branches of `update_centroids` (:577-579, :588-590, :600-602, and the docstring line :564)
    to :69-73 (the members' mean, the ridge, the solve). Adapted into the existing update; no line is near-verbatim. Our ridge is `eps * tr / d`,
    without OGC's `1e-20`.
  - `bench/gn/gn_vq.py`: the `final_float_assignment` step (:281-284; the option :173, its docstring :200-202) to :87, one more assignment
    against the returned float codebook.
  - `bench/gn/test_gn.py`: `_FAKE_OGC_VQ`'s `gram_kmeans` signature (:4057, verbatim :17; the body is a stand-in of ours) and the metric
    matrices in `test_e5_ogc_metric_modes_are_their_whole_algorithm` (:4915-4917 to :26-29). Listed to be safe: an interface and a two-line formula.
  - **Not listed:** `kaggle/E4_DESIGN.md:30` quotes the signature in prose. `kaggle/e4p_ogc.py`, `bench/gn/e4q.py`, `kaggle/e4q_hooks.py` and
    `kaggle/e5_hooks.py` call or import OGC's code or `ogc_derived` at run time and hold no derived logic.
  - **How the search ran:** every tracked `.py`/`.md`/`.tex`/`.sh` outside `gsplat/`, `tests/`, `examples/`, `docs/`, `third_party/` and
    `profiling/` (524 files), token-normalized lines of 24+ characters against `vq.py`'s, with a ratio of 0.86 or more. The same
    distinctive tokens were grepped in the notebooks and in those folders. A rewrite in other words would not show.
- **The correspondence sentence is removed** from `ogc_derived.py`'s header and from the inline notices in `diagnostics.py` and
  `gn_vq.py`. None of OGC's public sources states it: not README.md (at `49ccae72` and live on GitHub, 2026-11-05: only the licence
  paragraph), not LICENSE, not docs/paper.pdf at `49ccae72`, not arXiv 2609.28997v1 (HTML full text). Its only source is private
  correspondence. The removed text stays in the history.
- **Other mentions of the correspondence beyond the research permission, not changed then (redacted since, see "Redaction"):** `kaggle/PREREG_GN.md:2811-2812` (Amendment 18 c);
  `paper/CLAIMS.md:109` (E12) and :24 (the correspondence column); `kaggle/RELATED_WORK_OGC.md:27-28`; `kaggle/build_gn_e5p_bench.py:56` and
  `kaggle/gn_e5p_bench.ipynb` (generated from it, compared byte for byte by a test); `kaggle/build_gn_e5s_preflight.py:49` and
  `kaggle/gn_e5s_preflight.ipynb`; this file at its Amendment 18 entry, the standing rule on upstream proposals and the "OGC" conventions.
  The paper's text has none (`7c345e1d`).
- **Checks:** `check_tex` 215 numbers (28 by rounding), 0 failures; `check_figs` 1482, 0 failures; 25 pages, no undefined reference, no
  overfull line; pytest 243 before each commit.
- **The PDF:** `F:\gsplat_paper_draft.pdf` was rebuilt at `3d07de3a` and replaced, after checking it was still the copy made on 2026-11-05.
- **The heads:** the fork head is the commit holding this entry, whose parent is `3d07de3a`.
- **Next action (superseded by "Redaction"): Dace's read of the paper.**

### Redaction: the private-correspondence detail removed from every public file (2026-11-08)

- **Kept:** OGC's author confirmed that the code may be used for research (paraphrased, never quoted), and the public PolyForm
  Noncommercial License 1.0.0. The rest of the correspondence is redacted. The original text remains in git history (the redaction
  cannot remove it from pushed commits, by rule).
- **`595edb12`, PREREG alone:** in Amendment 18 c (`kaggle/PREREG_GN.md:2812`), the one sentence about the correspondence now reads "[redacted:
  private correspondence; see the redaction note of 2026-11-08]". A dated "Redaction note (2026-11-08)" closes the file: no rule, design,
  analysis or result depends on that detail; the permission and the licence are unchanged; the item's "that statement" refers to text
  the headers no longer carry (`3d07de3a`). The note is a `##` heading, so it ends Amendment 20 note 6's item in `check_tex` and the
  appendix generator without changing either.
- **`cec905ea`:** `paper/CLAIMS.md` E12 (permission and licence; the licence statement, `check_tex`'s source for Section 2's licence line,
  unchanged) and the correspondence column (now: the research-use permission only); `kaggle/RELATED_WORK_OGC.md:27-28`; this file's
  Amendment 18 entry, the licence-notice bullet, the conventions, the standing rule (its reason now "OGC's licence is noncommercial", in
  both places) and the "Licence cleanup" and paper-review entries. No CLAIMS row or `check_*` script reads that text: `check_s20.py`
  reads RELATED_WORK_OGC.md's Table 12 values only, and `test_gn.py` needs "1.0" in Am18 c and E12's licence statement, both kept.
- **`d2a33039`:** both builders' first markdown cell reworded the same way; `gn_e5p_bench.ipynb` and `gn_e5s_preflight.ipynb` regenerated
  (one markdown source line each, no code cell changed); the builder-equals-notebook tests pass. **No finished session's record
  depends on it:** E5p's and E5s's bundles hold no notebook text or hash, their gsplat commits are recorded as they ran, and the dry runs
  read only code cells. The notebook versions that ran on Kaggle keep the old markdown, outside this repository.
- **This commit:** the same redaction in this file's file map (`ogc_derived.py`'s entry) and its Related-work convention, missed by
  `cec905ea` and found by the final grep.
- **The final grep** (every tracked text file, notebooks, bundles and upstream folders included; "patent", "patented", "commercial use",
  "by email", "the author states", "states/stated that the method"): no mention of the correspondence beyond the research permission.
  What is left: the root `LICENSE` (Apache-2.0's own patent clauses) and `PREREG_GN.md:2811` ("confirmed by email ... available for
  research purposes", the permission itself). Commit messages already pushed (for example `459f7318`'s) cannot be changed.
- **Checks:** every `check_s11`-`check_s26` exit 0, 0 failures; `check_tex` 215 numbers (28 by rounding), 0 failures; `check_figs` 1482,
  0 failures; 25 pages, no undefined reference, no overfull line; pytest 243 before each commit.
- **The heads:** the fork head is the commit holding this entry, whose parent is `d2a33039`.
- **Next action (superseded by "Literature review"): Dace's read of the paper.**

### Literature review integrated (2026-11-08)

- **Commits:** `0df89128` bib and Related work; `ab6d5040` the E7 discussion with `check_tex` rule 5 and `paper/QUOTES.md`;
  `25e886bf` methodology in Setup; `308deab6` facts and limits. `0df89128`'s message says 27 entries; it added 28 (22 to 50).
- **Counts:** `check_tex` 448 lines, 106 result lines, 231 numbers (28 by rounding), 0 failures; `check_figs` 1482, 0 failures;
  29 pages, no undefined citation or reference, no overfull line; pytest 244.
- **Verification:** every arXiv ID through the arXiv API (titles and authors matched Dace's list); venues through Crossref,
  PMLR's volume pages, ICLR's proceedings page and CVF's open-access page; each entry's sources are in its comment.
  - LoftQ's author order differs between arXiv and ICLR's proceedings; the entry uses ICLR's.
  - **Not verified, not added:** the SPIE paper's volume number (the paper itself is verified by DOI, cited without a
    volume); the ICCV 2019 workshop's organizers (no readable page named them; cited by title and CVF URL). MHV '22
    "Revisiting BD-BR" was verified (Barman, Martini and Reznik) and added.
- **Corrections to the request's framing, as written:**
  - Van hauwermeiren et al.'s abstract says "importance-weighted quantisation"; "weighted Lloyd-Max" is in its Sec. 3.2.
  - Instant Colorization solves a visibility-weighted least-squares problem per Gaussian for relighting and segmentation,
    not compression; described so.
  - **Novelty:** Budgeted-GS (arXiv 2610.03162, 2026-10-02) uses "a preregistered protocol" for its own method, so the
    sentence claims only a pre-registered replication of a published method, as of 8 November 2026, and cites it.
  - **E7 framing:** Nagel et al.'s Table 8 erases a large starting gap (0.12% against 18.58% after PTQ), so the paragraph
    says erasure is expected "at moderate precision" rather than "when the starting error is small".
  - **OGC's own equal-rate result:** Table 1's 512-entry rows (size 100%) give +0.32 dB before fine-tuning and +0.01 dB after
    it; Section 5.1 quotes both.
- **OGC anchors:** +0.49 dB: abstract, Sec. 4.1, Table 1 row "our matrix A_i in generalised Lloyd" before fine-tuning; +0.09 dB:
  Sec. 4.1 and the same row after fine-tuning (also Table 6); +0.32 dB: abstract, Sec. 4.1, Table 1 "512-entry codebook" before
  fine-tuning. All read in arXiv 2609.28997v1 HTML.
- **Positions:** C3DGS's paper (Sec. 4.2) says fine-tuning optimises position; at `2a234af5` the position learning rate is
  `position_lr_init * spatial_lr_scale` (`scene/gaussian_model.py:231`, `:268-269`), and `spatial_lr_scale` is 0 (`:69`) unless
  `restore` runs (`:136`), which only `compress.py:135-137` does, for a non-empty `start_checkpoint` (default "", `arguments/__init__.py:95`);
  nothing in this repository passes one. FINDINGS section 24 item 4 says `:69` is the only assignment, which overlooks `restore`;
  not changed (FINDINGS), for Dace.
- **Quoted numbers:** `check_tex` rule 5 checks a `quoted <bibkey>` line against `paper/QUOTES.md`'s Number cells (Nagel et al.
  Table 8, EfficientQAT's abstract, OGC's Table 1); the hard-coded-reference test reads past a citation's optional argument
  (`\citep[Table~8]{...}`); `\code{}` file:line pointers are not read for numbers.
- **The PDF:** `F:\gsplat_paper_draft.pdf` (outside the repository) was built at `3d07de3a` and predates this entry's commits;
  rebuild it before attaching it (latexmk from `paper/tex/`, `BIBINPUTS` the folder's absolute path).
- **The heads:** the fork head is the commit holding this entry's first version (`7c99cff6`, parent `308deab6`); the wrap-up
  commit after it adds only the PDF line above.
- **Next action (superseded by "Broadening the paper"): Dace's read of the paper.**

### Broadening the paper toward a top venue (2026-11-08)

Dace's plan: aim at a top venue (CVPR/ICCV/3DV main, or TCSVT/TVCG/CGF), fallback venues later. Step 0 housekeeping,
Part 0 (follow-ups from the literature review), Part A (perceptual metrics, no reruns), Part B (drafts only, in
`kaggle/drafts/`, nothing in PREREG).

- **Step 0, the fallback tag:** `paper-v1-analysis`, an annotated tag (object `60278c9f`) on `5bf08604`, message "E5–E7
  analysis paper, fallback version before E8/E9/method work", pushed to fork 2026-11-08. `git checkout paper-v1-analysis`
  restores the 29-page E5-E7 paper as it stood after the literature review.
- **Step 0', HANDOFF's stale summary:** the "Open items" bullet near the end said "next: E7 S2" and "67 rows (groups A-G)",
  and item 18 of the older open-items list said the same; both now state E7 closed, 85 CLAIMS rows (A-H), `check_s11`-`check_s26`,
  and point at the latest dated entry's "Next action".
- **Part A, the declaration (2026-11-08), committed and pushed alone before any perceptual BD was computed:** FINDINGS
  section 27 opens with it. A secondary analysis, "declared after the primary unblinding, before computing these":
  BD-SSIM and BD-LPIPS (E5's BD with SSIM_ii or LPIPS_ii in place of PSNR_ii; same x, rate points, pairs and shared
  range; positive BD-SSIM and negative BD-LPIPS favour OGC) for P1 and P2 (E5), P_FT (E6 part (b)) and E7's Delta_refit
  and Delta_cb, per scene and mean, each with its sign agreement against the PSNR result; missing values reported as
  missing; no verdict, criterion or standard error. **Already known, disclosed in the declaration:** E5's P1 and P2
  perceptual BDs (section 20, exploratory; to be recomputed and required equal) and E7's `j0_p0` paired SSIM/LPIPS
  differences per arm (section 26, g.8); nothing perceptual for E6 part (b) or for E7's BDs and Deltas. Then:
  `check_s27.py` (own `numpy.polyfit` fit beside `e5.bd`), the section's results under the declaration, CLAIMS rows in
  groups A, F and H, and the paper.
- **Commits, in order** (each gated: `.venv`, pipefail, `GN_OGC_SRC=F:/ogc_restore/ogc-3dgs`, logs in `F:\pytest_logs\gate_20261108_*`;
  ancestor check; fast-forward pushes to fork only):
  1. `ae7b2597` HANDOFF: the tag and the stale summary (Step 0, 0').
  2. `e149bf6e` **0a:** Section 5.1's OGC paragraph: "the closest analogue to it is OGC's equal-size result, +0.01 dB after
     fine-tuning with 512 entries at 100% of C3DGS's size, rather than the paired +0.09 dB with 4,096 entries at a larger
     size; P_FT = 0.0425 dB is larger than that equal-size figure" (`paper/tex/sec5_finetuning.tex:49`). The 100 re-read in
     arXiv 2609.28997v1 HTML (Table 1: 28.9 MB, 100%; Sec. 4.1: "100 % of theirs over all nine scenes") and added to
     `paper/QUOTES.md`. The +0.0604 dB sentence (E5's own j = 0 difference as the analogue to OGC's +0.09) kept, on its own line.
  3. `d84720a8` **0b:** FINDINGS s24 item 4, a dated erratum after the original paragraph (unchanged): `restore()`
     (`gaussian_model.py:123-140`) also assigns `spatial_lr_scale` (`:136`), called only by `compress.py:135-137` for a non-empty
     `start_checkpoint` (default "", `arguments/__init__.py:95`); nothing here passes one (grep), so the conclusion stands.
     Verified against `2a234af55fbe8b90c8829c1436ce80088c4b622b` raw files. `check_s24.py` reads every numeric token, so the new
     line numbers are listed as code reading, and the erratum and the kept sentence are asserted.
  4. `0877a6d3` **0c, post hoc:** FINDINGS s25's "Later (2026-11-08, post hoc): the shape of the BD fits" (a fit "bends" when its
     vertex is strictly inside the BD's shared log10-byte range): **36 of 86 BD values** the paper reports (45 of 172 fits; 16 of 172
     measured curves fall): E5 P1 1 of 7 (drjohnson), P2 2 of 7; E6 part (b) P_FT 3 of 7, P1 replicated 3 of 7; E6 part (a) 1 of 3
     each; E7 BD_R 5, BD_G 3, BD_CG 5, BD_K 1, BD_O 5, BD_R seed 1 3, P1 2 of 7; Delta_refit 6 of 7 scenes, Delta_cb 5 of 7. Placed
     in s25 (not a new section) so section 27 stayed free for Part A. `check_s25.py` recomputes it with its own parabola algebra
     (matched a `numpy.polyfit` exploration exactly). CLAIMS E19; a Limitations sentence. **No sensitivity reading with a monotone
     interpolant was run** (the natural follow-up; E2's PCHIP reading is the precedent).
  5. `cf26643f` **Part A declaration alone** (FINDINGS s27's opening + this entry's previous bullet), **pushed before any perceptual
     value was computed** (fork `5bf08604..cf26643f`).
  6. `88c3e9b2` `bench/gn/check_s27.py` + `test_section_27_perceptual_bd_computation` (computation only at that commit); the appendix
     checker table regenerated (17 checkers; pin 16 -> 17). FINDINGS was stashed during that gate, so the commit holds no s27 result.
  7. `c72a96e5` FINDINGS s27 results, summary paragraph, Sources entry; CLAIMS A13, F12, H15; the s27 test extended to the text and
     the three rows; the group H test now keeps H1-H14 on `check_s26.py` and leaves H15 to the s27 test.
  8. `259cbd2e` paper Section 5.4 (`sec5_4_perceptual.tex`, Table t6, printed as Table 8) and a Limitations sentence ("Every verdict
     is in PSNR; SSIM and LPIPS enter as secondaries declared before they were computed ..."); appendix: s27 cited.
  9. This commit: the Part B drafts and this record.
- **Part A results (secondary, no verdict; FINDINGS s27):** means, PSNR / BD-SSIM / BD-LPIPS (agreeing scenes SSIM, LPIPS):
  P1 +0.3558 / +0.007073 / -0.008899 (7, 7 of 7); P2 +0.1874 / +0.003605 / -0.005168 (7, 7); P_FT +0.0425 / +0.000707 /
  -0.002521 (5, 6 of 7: kitchen -0.000049 and playroom -0.000022 in BD-SSIM; drjohnson's LPIPS favours OGC where its PSNR
  P_FT is -0.0046); Delta_refit -0.0201 / -0.000373 / +0.000612 (5, 4 of 7); Delta_cb +0.0084 / +0.000114 / -0.000533 (7, 6 of 7).
  **Every mean agrees in sign with PSNR.** 126 BD values: tool and own fit agree below 1e-9; PSNR values equal the registered ones;
  E5's equal section 20's. Perceptual fits bend less often than PSNR's except BD_CG in BD-SSIM (6 of 7).
- **Part B, drafts only** (`kaggle/drafts/`; nothing in PREREG, no run code):
  - `E8_DRAFT.md` (then named `E8_AMENDMENT21_DRAFT.md`): arms R, G (anchor), N (no colour: `_features_dc`, `_features_rest` frozen; geometry and opacity
    train), C (colour only: `NO_GRAD_K`), K, R2; primaries Δ_geo = BD_N - BD_G and Δ_col = BD_C - BD_G with E7's f unchanged
    (Holm, superiority, TOST δ = 0.07 dB); outcomes table; secondaries incl. Δ_kept = BD_C - BD_K and perceptual; optional part (c)
    K = 512 (capacity, OGC's equal-size row) or j = +2, +3 (rate). Open for Dace: anchor, part (c), δ.
  - `e8_estimate_draft.py` (E7's model by import, E8's rows): 60.3-100.4 h of jobs (68.4 h calibrated by E7's measured/high ratios
    0.55-0.86); 11 sessions + one wheel-build session: **102.9 session-hours high, 70.9 calibrated, 3.4 / 2.4 weeks at an assumed
    30 h/week**. Without a restored cu130 wheel (S11 built it in 4,034.8 s) six of the eleven sessions overrun at the high end, so a
    wheel session comes first. Part (c): +29.1 h high (19.9 calibrated).
  - `E9_FEASIBILITY.md`: the INRIA-checkpoint scene × experiment table; **never an OGC row: bicycle, garden, stump**; bicycle and
    garden do not fit a T4 (Am14 g: C3DGS alone 11.80-14.68 GB with CPU images, plus OGC's metric), stump doubtful; n = 3 too few.
    Recommended: own checkpoints (graphdeco 3DGS at a pinned commit; C3DGS has no `train.py`) on seven DL3DV benchmark scenes chosen
    by a pre-registered rule: one training session (5-8 h, estimated) + 49-73 GPU-h (arms R, G, CG), about 2-2.7 weeks; T&T
    intermediate + COLMAP the fallback. DL3DV's terms and T&T's licence not read in full.
  - `SECOND_HOST_FEASIBILITY.md`: **MesonGS recommended** (its `vq_fe` calls C3DGS-style `vq_features` on `_features_rest`,
    `scene/gaussian_model.py:1299-1301`, then an optional 8,000-iteration fine-tune, `mesongs.py:767-842`; `--iterations 0` for none;
    Inria licence; INRIA `.ply` input): about 1-2 weeks of engineering, 40-50 h for seven scenes at the high end plus a ~6 h pilot.
    Training-free alternative MesonGS++ (MIT; `vq_features` "borrowed from c3dgs", `model.py:926`; no fine-tuning registered,
    `:1749-1756`): about a week, 5-10 h. LightGaussian (VecTree, no post-VQ fine-tuning in its code), CompGS, EAGLES, NSVQ-GS not
    drop-ins; GSICO no code; 3DTurboQuant and KISS-GS (ffsplat) have no clustering to replace.
  - `METHOD_SKETCH.md`: (a) re-assignment under the metric during fine-tuning (indices are the one thing fine-tuning cannot
    change: `_feature_indices` `requires_grad=False`), C3DGS given the same schedule under its own criterion; pilot on train,
    treehill, flowers (~2 sessions); (b) a training-free MesonGS++ pipeline with Gram VQ and metric-chosen kept rows (pilot under a
    session). **(a) first.**
- **Verified:** pytest 245 before each commit (one gate failed on the check_tex count pin, one on the appendix checker table, one
  on an "H15" in a whole-line tex comment; each fixed and re-gated); check_tex 474 lines, 269 numbers (28 by rounding), 0 failures;
  check_s24-check_s27 0 failures; 30 pages, no error, no undefined reference, no overfull line.
- **The PDF:** `F:\gsplat_paper_draft.pdf` rebuilt at `259cbd2e` (30 pages) and replaced.
- **Scratch to delete:** none in the repository; the session's scratchpad holds downloaded C3DGS, MesonGS(++) and LightGaussian
  source files (read only, never in the repository).
- **Next action (kept by "Readings, BD robustness and drafts"): Dace picks the path: E8 / E9 / second host / method.**

### Readings, BD robustness and drafts (2026-11-08, second session)

Dace's prompt superseding earlier ones where they conflict: Part 1 readings R1-R7 (confirm or refute with evidence), Part 2
BD robustness (post hoc, report only), Part 3 drafts, Part 4 arXiv package (prepared, not submitted).

- **Part 2's declaration, committed and pushed alone before any value was computed:** FINDINGS section 28 opens with it:
  a PCHIP BD on the same log10-byte axis and shared range for the 86 BD values of section 25's later note plus E7's two
  primaries; a pointwise, interpolation-free reading at the configs whose byte gap is within τ = 1.0% (justified from
  section 15's slope before computing); per value the registered BD, PCHIP BD, |difference|, sign agreement, pointwise
  mean; and whether any registered decision would differ under PCHIP (E5 P1/P2, E6 P_FT under their criteria; E7's
  primaries under Holm at δ = 0.07 dB). It changes no registered verdict. Disclosed as already known: section 25's count,
  the R3a/R3b recount computed earlier this session, section 27, E2's PCHIP precedent, the published byte gaps.
- **Part 1, the readings (evidence in each line):**
  - **R1 confirmed:** "larger than" compared a BD-PSNR at equal rate (seven scenes, protocol ii, with an SE) with OGC's one
    paired point (nine scenes, its own evaluation, 27.02 against 27.01, two decimals, no spread). Reworded to "same sign and
    same order, hundredths of a dB, but not directly comparable" (`7811ff6d`, `paper/tex/sec5_finetuning.tex:49-50`);
    QUOTES and check_tex needed no change (269 numbers).
  - **R2 confirmed:** `d84720a8` and `0877a6d3` each committed a write-up with its checker, against `6bd340a0`/`251c305c` and
    `1b063523`/`3de53fc9`; s25's note was computed with no prior declaration. Process note in FINDINGS ("## Process
    notes", before "## Sources"), committed and pushed alone (`da0c0444`). No history rewritten.
  - **R3a refuted:** every BD fit here is a parabola (three points; degree min(3, n - 1) = 2; no cubic anywhere), whose
    slope changes sign inside the range exactly when its vertex does, and `check_s25.bends` tests the vertex for maxima and
    minima alike. A numeric slope-sign recount gives the same 36 of 86, value by value (s28, CLAIMS E21).
  - **R3b:** of the 45 bending fits, 32 overshoot rising points and 13 follow non-monotone points (all curves 3 points).
  - **R6a confirmed:** MesonGS VQs `_features_rest` only (`scene/gaussian_model.py:1299-1301`); the DC goes with opacity and
    Euler angles into RAHT (`:716`, `:835`); fine-tuning 8,000 iterations in its script (`scripts/mesongs_block.sh:2`;
    argument default 30,000) against C3DGS's 5,000 (`arguments/__init__.py:72` at `2a234af5`).
  - **R6b confirmed, and the first draft was wrong:** MesonGS++'s driver has an optional fine-tuning loop after the VQ
    (`splatwizard/scripts/train_multi_prune.py:62-120`, called at `:275-276`), off in the released invocations
    (`--iterations 1`, `:10`; `scripts/compress_single_scene.sh:114`; no step when iterations <= 1, `:93`, `:104`); it
    trains DC, opacity, scaling, rotation and the SH codebook (`model.py:490-502`), positions frozen (`:729`). The paper's
    "piecewise" fine-tuning (Sec. I, III-G, VI) is after pruning and after coordinate quantization; the released driver has
    one loop per rate. Draft corrected.
  - **R6c:** stated in the second-host draft: the metric would act on the 15 x 15 AC block only; a null there would not mean
    C3DGS's result fails to replicate, nor speak to DC.
  - **R7 confirmed, with a better estimate:** train, treehill and flowers are not gate scenes. Measured E6 part (a) process
    peaks (not a model): flowers 7.00 GB allocated / 8.02 reserved, treehill 6.74 / 8.25, train 4.92 / 5.38. **This also
    overturned the E9 draft:** its "14.93 GB" was E6 note 1's *prediction* (`PREREG_GN.md:3734-3735`), not a measurement; a
    fit to the nine GPU-start scenes (peak = 2.00 + 1.12 x image GB + 0.70 x M splats; residual <= 0.14 GB allocated) puts
    bicycle at about 9.0 / 10.9 GB with images on the GPU, garden 8.8 / 10.7, stump 7.2 / 8.6: probably fit a T4, an
    extrapolation to 1.6 x the largest model measured. Corrected in the E9 draft.
  - **Further finding:** C3DGS's `color_compress_non_dir=False` path VQs 15 AC coefficients (`compression/vq.py:164-169`)
    but `set_color_indexed` still splits `features[:, :1]` as DC (`:193`, `gaussian_model.py:796-799`); it looks
    inconsistent at `2a234af5`. The SH-only check needs fork code instead (draft).
- **Part 2, commits in order:** `39d41733` declaration alone (pushed, with `7811ff6d`); `019ceaf2` `check_s28.py` + computation
  test (FINDINGS stashed during its gate; appendix checker pin 17 -> 18); `49a77faa` FINDINGS s28 results, summary, Sources,
  CLAIMS E20, E21; `c45f2008` the generated appendix table `app_bd_robust` (100 rows) with an independent recompute and a
  planted error; `882fa7f1` paper Section 5.5 (`sec5_5_robustness.tex`), Limitations (slope-sign wording, PCHIP sentence),
  the appendix table (columns narrowed: no overfull line), check_tex pin 269 -> 279. **Results (post hoc, report only):**
  PCHIP vs the registered parabola over 86 BD values: largest |difference| 0.0429 dB (E7 BD_G kitchen), median 0.0033 dB; sign
  differs on 2 of 86 (E7 BD_R drjohnson -0.0095 -> +0.0031, BD_O kitchen -0.0127 -> +0.0017); **no registered decision would
  differ** (E5 P1, P2 and E6 P_FT pass; E7 Δ_refit and Δ_cb "equivalent; not superior; not fragile"; SD_BD 0.024222 vs
  0.021781 under PCHIP); E6 part (a)'s P_FT mean +0.0005 -> -0.0059 (not interpreted); kitchen's Δ_refit -0.1501 -> -0.1205,
  still the only scene beyond δ; rate-matched configs 18 of 258 (none for P1 or an E7 primary). The PCHIP choice cites
  Barman et al. 2024 (arXiv 2401.04039v1, Sec. VI-C; Sec. IV-B traces PCHIP to COM16-C.404); no QUOTES row, since QUOTES
  holds quoted numbers only (check_tex rule 5) and none is quoted.
- **Part 3 (`603563bc`, drafts only):** E8 as a 2 x 2 (Z, C, N, G; main effects M_col, M_geo; interaction report-only;
  M_col + M_geo = BD_Z - BD_G; power from E7's contrasts, `SE` 0.0056-0.0111, superiority above 0.016-0.032 dB): 4-arm
  71.5 / 49.2 session-hours (high / calibrated), 5-arm (+ opacity-only O) 85.5 / 58.9, first draft 102.9 / 70.9; the
  SH-only check declaration draft (gate scenes exploratory, 9.1-12.9 h, thresholds 0.10 dB training-free and 0.25 dB
  fine-tuned); method (a)'s pilot declaration draft (go at mean >= 0.057 dB and 3 of 3; smallest detectable 0.078 dB;
  **flag:** the development scenes' recoverable lead is only 0.092 dB, so gate scenes labelled exploratory are proposed
  instead); the cu130 wheel cache (`kaggle/drafts/WHEEL_CACHE_CU130.md`: first check E7 S11's output for
  `wheels/33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5/`, the key still matches; else the notebook
  `kaggle/drafts/gn_wheel_cache_cu130.ipynb`, pinned to `882fa7f1`, importable at `603563bc`); the second-host and E9 drafts
  corrected (above).
- **Part 4, arXiv package (prepared only, not submitted):** `F:\arxiv_pkg\gsplat_ogc_v1\` (outside the repository):
  `arxiv_src.tar.gz` (185,634 bytes; 34 files: 15 `.tex`, `main.bbl`, `references.bib`, 7 figure PDFs and 11 generated
  tables under `figs/`), `manifest.json` (every file with its sha256 and the checks), `main_preview.pdf`. Built from the
  paper at `882fa7f1` (unchanged since) by a script in the session's scratchpad: `../figs/out/` rewritten to `figs/`,
  compiled in the package folder (MiKTeX latexmk: 32 pages, no error, no undefined reference, no overfull line, every font
  embedded), build files removed. Checks: the only email is the author's own; no OGC file or code; no "patent",
  "correspondence", "private" or "redact" in any packaged text; the PolyForm licence note present; no `../` path.
  **Not verified:** arXiv's own TeX Live run (only MiKTeX here; every package is standard TeX Live). The sources keep their
  `%` citation comments (internal FINDINGS/CLAIMS pointers, nothing sensitive); strip them if preferred. **Proposed tag**
  (not created): `paper-arxiv-v1` on the commit the posted version is built from.
- **Checks at the end:** pytest 246 before each commit (`F:\pytest_logs\gate_20261108_14*`, `_15*`); check_tex 482 lines,
  279 numbers (28 by rounding), 0 failures; check_figs 1482, 0 failures; check_s24-check_s28 0 failures; 32 pages. The PDF
  `F:\gsplat_paper_draft.pdf` rebuilt from this state.
- **Next action: Dace picks the path: E8 / E9 / second host / method** (and whether to post the arXiv package).

### Third session of 2026-11-08: readings R8-R10, drafts D1-D4 (merged from `kaggle/drafts/handoff_third.md`)

That session hit the usage limit before its wrap-up, so it kept its record in `kaggle/drafts/handoff_third.md` (never
committed); the fourth session merged it here and deleted the file. **The two local commits it names, `8c0ee88f` and
`ae2d16bb`, were not pushed, and `ae2d16bb` was later split** (see "Fourth session of 2026-11-08", Part 2, for the new
hashes); the text below keeps the hashes as that session recorded them.

- **Heads at its end:** fork `bench/gn-vq` at `8abfdecf` (the second session's HANDOFF commit); local ahead by two
  commits, both gated (pytest 247 passed, `GN_OGC_SRC` and `GN_C3DGS_SRC` set): `8c0ee88f` test_gn:
  `test_c3dgs_color_compress_non_dir_false_loses_the_dc` (R9); `ae2d16bb` R8: Limitations sentences, FINDINGS s28's
  listing of the 13 non-monotone fits, `check_s28`, CLAIMS E21, check_tex pin 279 -> 280. Not pushed because the KAGGLE
  STATUS line came blank, not YES ("commit locally, do not push").
- **Left untracked in `kaggle/drafts/`:** `D1_SH_ONLY_DISSECTION_DECLARATION_DRAFT.md`, `D2_E8_SINGLE_PRIMARY_DRAFT.md`,
  `D3_METHOD_A_PILOT_DECLARATION_DRAFT.md`, `D4_MEMORY_PROBE_AND_E9_INRIA_DRAFT.md`, `memory_probe.py` (D4's probe),
  `build_memory_probe.py` (its notebook builder); none gated; the probe notebook `gn_memory_probe.ipynb` not generated
  (to be built with the commit that holds these files).
- **R8 (three rate points), confirmed; nothing to fix in (a):**
  - (a) Every description of E5-E7's BD says degree 2 through three points: PREREG `:2621-2622`, `:3525`, `:4035`;
    FINDINGS `:4008-4011`, `:4135`, `:4432`, `:4535` and section 28; paper `sec2_setup.tex:38`, `sec3_replication.tex:65`,
    `sec5_finetuning.tex:48`, `sec6_limits.tex:17`, `:20`, `sec5_5_robustness.tex`. The cubic and four-point wording in
    PREREG (Amendments 7-9, `:701-711`, `:847`, `:1147`) and FINDINGS (sections 9-12) is E1/E2/E2c's, which had four
    K points: correct there.
  - (b) Barman et al. 2024 (arXiv 2401.04039v1, read 2026-11-08): four rate points are customary (Sec. I, II-C; the
    original tools took exactly four, Sec. IV-B, V-B1; more than four needs a supporting tool, Sec. VI-C); no minimum is
    stated and three points are not discussed. The paper says "customarily four", not "recommends".
  - (c) In `ae2d16bb`: Limitations names the three rate points beside that citation, and the 13 fits on non-rising
    points (playroom, drjohnson, train, room), which feed E6's P_FT on playroom and E7's two primaries on drjohnson and
    playroom (none in E5). Pushback: "ill-posed under any interpolant" is too strong, since BD-PSNR is defined for any
    interpolant but depends on it there, and BD-rate is not single-valued. **Dace accepted the pushback (fourth
    session).** FINDINGS s28 lists the 13 by value and scene (no new value), `check_s28.py` verifies, CLAIMS E21 restates.
- **R9 (C3DGS `color_compress_non_dir=False`), a latent defect, not "broken":** the repro test (in `8c0ee88f`; skipped
  without `GN_C3DGS_SRC`) passes: the decoded model has 15 coefficients and its "DC" is the first AC coefficient; the
  default path keeps kept rows exactly. The branch is unreachable from C3DGS's command line (`store_true` flag,
  `arguments/__init__.py:30-31`, default True `:81`). The paper does not mention it. C3DGS's source for the test is
  `F:\c3dgs_src_2a234af5` (outside the repository, commit `2a234af55fbe8b90c8829c1436ce80088c4b622b`).
- **R10:** natbib + bibtex (`plainnat`, `paper/tex/main.tex`), not biblatex/biber: no `.bbl` version risk.
- **arXiv package: not done (blocked).** Docker Desktop failed to start; its backend log
  (`%LOCALAPPDATA%\Docker\log\host\com.docker.backend.exe.log`) shows an error dialog and a "Reset to factory defaults"
  action at 09:41:52Z, not triggered by that session; the data disk `F:\DockerData\wsl\disk\docker_data.vhdx` (32 GB,
  last modified Nov 2) was still there afterwards. Docker was not touched again (Dace to look at it). Fallback TinyTeX
  `v2026.02` (the last TeX Live 2025 build; arXiv's default is TeX Live 2025, per info.arxiv.org) is downloaded to
  `F:\tinytex_tl2025\TinyTeX-1-v2026.02.zip` (121,758,783 bytes), not unpacked or run (Dace: TINYTEX = NO, fourth
  session). A comment cleaner (an arxiv_latex_cleaner equivalent: comment-only lines removed, trailing comments cut with
  the `%` kept, `verbatim` untouched, `references.bib` dropped for `main.bbl`) was tried on a copy
  (`F:\arxiv_pkg\test_clean`) and worked; the cleaned build, the page-by-page text comparison, the sha256 and the source
  commit were not done. `F:\arxiv_pkg\gsplat_ogc_v1` was built from `882fa7f1` and is stale: `ae2d16bb` changed
  `sec6_limits.tex`.
- **Drafts (key numbers):**
  - **D1** (AC-only dissection, gate scenes, exploratory, before fine-tuning): rows `c3dgs`, `ogc_gram`, `ogc_gram_ac`
    (DC weight flat across splats, cross terms 0, AC block kept; same container, so bytes compare); thresholds for a
    second host: >= 0.10 dB mean and >= 5 of 7 positive (training-free rows), >= 0.25 dB (fine-tuned rows; 0.1195 x 0.25
    = 0.03 dB, about E7's detection floor); 9.1-12.9 h of jobs, two sessions. Supersedes
    `SH_ONLY_CHECK_DECLARATION_DRAFT.md`.
  - **D2** (E8, one primary): H_E8: BD_C - BD_N > 0, one-sided, E7's superiority without Holm; criterion-3 threshold
    0.0105-0.0211 dB, 80% power at 0.0155-0.0311 dB (E7's `SE` 0.0056-0.0111). Session-hours, high / calibrated, cached
    wheel: 4 arms 70.2 / 48.0; + O 84.3 / 57.6; + 4th point 82.5 / 56.6; both 100.0 / 68.8. Supersedes
    `E8_DRAFT.md` (then named `E8_AMENDMENT21_DRAFT.md`).
  - **D3** (method (a) pilot on the gate scenes, exploratory): go at mean recovery >= 0.025 dB with >= 5 of 7 positive;
    smallest detectable 0.037 dB on the gate scenes (0.078 dB was the three-development-scene figure; Dace confirmed,
    fourth session); confirmatory tests only on held-out scenes; 43.0 h of jobs high, 29.4 calibrated. Supersedes
    `METHOD_A_PILOT_DECLARATION_DRAFT.md`.
  - **D4** (memory probe for bicycle, garden, stump): logs only peak GPU bytes per step, splat counts, image bytes and
    size, checkpoint sha1; test cameras, `render_and_eval`, PSNR and LPIPS (including `compress.py`'s own bindings) raise
    if called; never run. E9-INRIA options: a descriptive three-scene criterion; the hybrid sign test (3 INRIA + 8 DL3DV =
    n 11, the smallest with 80% power at a 6/7 positive rate).
- **cu130 wheel: not checked** (no Kaggle CLI; the built-in browser is not signed in to Kaggle). Check the "E7 OGC
  FT-dissection S11" notebook's Output tab for `wheels/33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5/gsplat-*.whl`.
- **Not done there:** HANDOFF (done now), `F:\gsplat_paper_draft.pdf` (predates `ae2d16bb`), memory.
- **Next action as it stood:** Dace picks D1 / D2 / D3 / D4 / second host / arXiv post, after the Kaggle status, the
  Docker dialog and the TinyTeX permission. Superseded by the fourth session's prompt (below).

### Fourth session of 2026-11-08: recovery, history split, gate, drafts, arXiv package (checkpoints)

Dace's prompt: STATUS KAGGLE blank (not YES: commit locally, no push), WHEEL blank (not checked; treated as not found),
PATH blank (= NONE: no declaration lands), TINYTEX = NO; Parts 1-7 in order, a HANDOFF checkpoint committed after each.
Before the prompt Dace also said: do not push; `ae2d16bb` bundles a FINDINGS note with code and paper text and must be
split before it reaches the fork.

- **Part 1 checkpoint:** the third session's record is merged above and `kaggle/drafts/handoff_third.md` deleted (it was
  untracked, so the deletion is not in a commit). Next: Part 2 (R11 split of `ae2d16bb`, R12 gate).
- **Part 2 checkpoint (R11, R12):**
  - **R11, bundled: yes for `ae2d16bb`, no for `8c0ee88f`.** `8c0ee88f` holds one test only (`bench/gn/test_gn.py`, +66
    lines, no note), so it is kept with its hash. `ae2d16bb` held the FINDINGS s28 listing (a note) with
    `check_s28.py`, the CLAIMS E21 text, `sec6_limits.tex` and the check_tex pin. Rebuilt locally (backup branch
    `backup/pre-r11-split` at `d8aac3c3`, local only; `git reset --hard 8c0ee88f`, each file taken byte for byte from
    `ae2d16bb` with `git checkout ae2d16bb -- <file>`), each commit gated (247 passed, 0 skipped):
    `cfb1f701` FINDINGS s28 listing, alone; `47cd844f` `check_s28.py`; `1071fb4a` CLAIMS E21; `9f95d792`
    `sec6_limits.tex` + the test pin 279 -> 280; then `bc876d08`, the Part 1 HANDOFF commit (`d8aac3c3`) replayed.
    **Trees verified:** `9f95d792^{tree}` = `ae2d16bb^{tree}` = `884358cc`; `bc876d08^{tree}` = `d8aac3c3^{tree}` =
    `705dd39c`; `git diff` empty both times. `ae2d16bb` and `d8aac3c3` are no longer on the branch.
  - **R12:** `kaggle/gate.sh <label>` (`89d7fea8`; LF pinned in `.gitattributes`) sets `GN_OGC_SRC` and `GN_C3DGS_SRC`,
    prints both checkouts' HEADs, runs `pytest bench/gn/test_gn.py -q -rs --junitxml`, keeps the log and the XML in
    `F:\pytest_logs`, and ends the log with the test count, the skip count and each skipped test's name and reason.
    **Skip history of the R9 test:** it exists from `8c0ee88f`; it ran in every gate since (`gate_20261108_154714_r9_repro`
    and `_155603_r8_limits`: 247 passed, no skip in the summary, 246 + this test; this session's seven gates: 247, 0
    skipped, by name). It was never skipped. Of all 266 earlier gate logs, two show skips, both before the R9 test
    existed: `gate_20261011_212258_coldstart_note4` (4 skipped) and `gate_20261023_145837_paper_tex_sections` (1
    skipped); those logs were written without `-rs`, so the skipped names are not recorded. **C3DGS's checkout:**
    `F:\c3dgs_src_2a234af5` HEAD `2a234af55fbe8b90c8829c1436ce80088c4b622b`, working tree clean, `git fsck` clean, and
    `git ls-remote` of its origin (`github.com/KeKsBoTer/c3dgs`) gives `refs/heads/master` and `HEAD` =
    `2a234af55fbe...`, so it is upstream's current master. OGC's checkout `F:\ogc_restore\ogc-3dgs` HEAD `49ccae72`.
  - **Noticed, not changed:** `pytest.ini`'s `env =` block is ignored (pytest-env is not installed: "Unknown config
    option: env" in every log); the `.venv` uses the system site-packages (`include-system-site-packages = true`), so
    pytest itself comes from the user's Python 3.13 site-packages.
  - Next: Part 3 (commit the drafts; the wheel pin).
- **Part 3 checkpoint (drafts):** `d19bd885` commits D1-D4, `memory_probe.py` and `build_memory_probe.py` (as the third
  session left them; scanned for e-mail addresses and the redacted terms: none); `582f3739` adds
  `kaggle/drafts/gn_memory_probe.ipynb` (pinned to `d19bd885`) and re-pins `gn_wheel_cache_cu130.ipynb` and
  `WHEEL_CACHE_CU130.md` from `882fa7f1` to `d19bd885` (key unchanged: `33734f894b0a-95f8de51`). WHEEL was blank, so
  S11's output is recorded as not checked and Step 1 (reuse S11's wheel) stays first; the build notebook stays the
  fallback. Both pins are local only until a push. Next: Part 4 (R13-R15, drafts only).
- **Part 4 checkpoint (R13-R15, `c85d75ce`, drafts only):**
  - **R13, with pushback:** D1 never used C3DGS's `False` branch (its draft said so); all three rows keep the default
    container and `ogc_gram_ac` changes the metric only, so "decoded DC is the true DC" cannot hold for D1's rows (their
    DC is quantized with the codeword). Two contracts instead: D1's hook refuses `color_compress_non_dir=False` and
    decodes 16 coefficients, kept splats exact; any AC-only container must decode the true per-splat DC plus 15 AC
    coefficients. `kaggle/drafts/d1_regression_tests_draft.py` (3 tests; run by hand against `F:\c3dgs_src_2a234af5`: 3
    passed; C3DGS's unfixed branch fails contract 2, a reference fork decode passes). Fork files: none of C3DGS's for D1's
    rows; an AC-only container would need `scene/gaussian_model.py` and `compression/vq.py`.
  - **R14:** D1's 0.25 dB fine-tuned threshold is labelled a planning assumption (AC part assumed to shrink like the full
    lead); it might not: 0.1195 is a ratio of means (per scene -0.017 to +0.331, s22 b), and E7 found neither the grid
    re-fit nor codebook training explains the shrink (H1, H2).
  - **R15:** D4 section 4 (`kaggle/drafts/e9_power_draft.py`): paired mean criterion, 80% power, one-sided 0.05: P1 3
    scenes (gate effect), 4 (gate + development), 5 (development); P_FT 7 (gate: 3 INRIA + 4 DL3DV), 5 (E7's BD_R), 13
    (pooled: 3 + 10), none at the development scenes' 0.0005 dB; the sign test needs 11 for P_FT. Flag: INRIA's scenes are
    outdoor like flowers and treehill, where P_FT was +0.034 and -0.026 dB, so a gate-sized design is optimistic.
  - Next: Part 5 (the cleaned arXiv package, prepare only).
- **Part 5 checkpoint (arXiv package, prepared only; not submitted, no tag):** `F:\arxiv_pkg\gsplat_ogc_v2\` (outside
  the repository), built from **`e8badf80`** (its `paper/` equals `9f95d792`'s, the R8 Limitations included) by the
  second session's `make_arxiv.py`, then the comment cleaner on a copy (`src` -> `src_clean`). Both compiled with MiKTeX
  `pdflatex` x3 from the `.bbl` (`build_unclean`, `build_clean`; also `latexmk`'s `main_preview.pdf`): 32 pages each, 0
  errors, 0 undefined, 0 overfull; **page-by-page text identical** (pdftotext, 32 of 32, both against the uncleaned
  pdflatex build and against `main_preview.pdf`). **Removed:** the file `references.bib` (arXiv uses `main.bbl`), and
  47 comment lines / 12,391 bytes of comments over 25 `.tex` files (per file in `manifest_clean.json`); no comment text
  left. **Tarball:** `arxiv_src_clean.tar.gz`, 33 files, 172,961 bytes, **sha256
  `bb56ffec629b4200026b239ffadccf056698493bbe5feb2e90a306486216f80f`** (the uncleaned `arxiv_src.tar.gz`, 34 files:
  `bdaf1457...04d4`). Checks on the cleaned text: one e-mail address (the author's own), none of the redacted terms, no
  OGC file, no `../`, the PolyForm note present; FINDINGS/PREREG/CLAIMS still appear 13 times in visible appendix text
  (the reproducibility pointers), not in comments. The final TeX Live check is Dace's arXiv preview, per
  `F:\arxiv_pkg\gsplat_ogc_v2\INSTRUCTIONS.txt` (5 steps: upload and check the sha256; check the compiled PDF against
  `build_clean/main.pdf`; note any endorsement prompt; fill the metadata; save without submitting).
  `F:\arxiv_pkg\gsplat_ogc_v1` (from `882fa7f1`) is superseded. Next: Part 6 (PATH blank = NONE: skipped), Part 7.
- **Part 6:** skipped (PATH blank = NONE): no declaration, amendment or code; no notebook run.
- **Part 7 checkpoint (final):** `F:\gsplat_paper_draft.pdf` rebuilt from `58f5ac1a` (MiKTeX `latexmk`, out of tree: 32
  pages, 0 errors, 0 undefined, 0 overfull). Checks: check_tex 484 lines, 280 numbers (28 by rounding), 0 failures;
  check_figs 1482, 0 failures; check_s24-check_s28 0 failures; every gate this session 247 passed, 0 skipped.
  **Not pushed** (KAGGLE blank, not YES). The fork is at `8abfdecf`; local `bench/gn-vq` is ahead by 15 commits, the
  oldest first: `8c0ee88f`, `cfb1f701`, `47cd844f`, `1071fb4a`, `9f95d792`, `bc876d08`, `89d7fea8`, `7f5da3f1`,
  `d19bd885`, `582f3739`, `4933f94b`, `c85d75ce`, `e8badf80`, `58f5ac1a`, and this checkpoint; `fork/bench/gn-vq` is
  an ancestor, so the push is a fast-forward. The local branch `backup/pre-r11-split` (`d8aac3c3`, the pre-split
  history) can be deleted once Dace has read the split; it must never be pushed.
- **Next action: Dace:** (1) KAGGLE status (YES: `git fetch fork`, ancestor check, fast-forward push); (2) the arXiv
  preview per `F:\arxiv_pkg\gsplat_ogc_v2\INSTRUCTIONS.txt`; (3) PATH: D1 / D2 / D3 / D4 / second host; (4) WHEEL: check
  E7 S11's output; (5) Docker's reset dialog (not touched).
- **Pushed (after the final checkpoint):** Dace answered "None running, push"; `git fetch fork`, ancestor check, fast-forward
  push `8abfdecf..cae2d7d6`; `git ls-remote fork bench/gn-vq` = `cae2d7d6`. The pins `d19bd885` (memory probe, wheel
  notebook) are now on the fork. `backup/pre-r11-split` stays local. The rest of the next action stands: (2)-(5) above.
- **After the push (2026-11-09):** the split verified once more (`git diff ae2d16bb 9f95d792` empty; the old Part 1 commit
  equal to `bc876d08`; no commit bundles a FINDINGS or PREREG note with code), and the local branch
  `backup/pre-r11-split` (`d8aac3c3`, never pushed) deleted on Dace's instruction.

### Fifth session (2026-11-09): R16-R19 (checkpoints)

Dace's prompt: KAGGLE blank (not YES: commit locally, no push), PATH blank (= NONE: no declaration lands). Acks: R12
refuted (the R9 test never skipped); R13 pushback accepted. A power cut interrupted the R18/R19 gate; the repository
was intact (`git fsck` clean, staged files complete) and the gate was re-run.

- **Part 1 checkpoint (readings):**
  - **R16, partly confirmed.** (a) FINDINGS section 29 (`a70ef037`, note alone) tables the ten scenes with an OGC row
    (dataset, data factor, indoor/outdoor as the datasets describe them, training/test views, splats, P1, P2, P_FT under
    the registered fit and PCHIP); `check_s29.py` (`158e1d36`) recomputes it; CLAIMS E22 (`f7dff29f`). Means: P1 0.3558
    (gate) against 0.0929 dB (development), P2 0.1874 against 0.0456, P_FT 0.0425 against 0.0005; every development P1
    below every gate P1. (b) The split: Amendments 7 (`3e074edd`, 2026-09-21), 9 (`1ae0c05b`, 09-22), 10 (`e580b731`,
    09-25), 11 (`14145093`, 09-26), 12 (`aa67e21e`, 09-27), 15 (`573142ac`, 10-01); the first OGC row on train is
    section 16 (`75c53e09`, 10-02), treehill section 17 (10-06), flowers section 23 (10-20), the gate E5: **fixed before
    any OGC-against-C3DGS value**, but **not a random draw**: Amendment 9 made treehill, flowers and train development
    scenes where GN-VQ's test gain transferred worst. (c) **Refuted in part:** the abstract and introduction already
    scope P1/P_FT to the gate scenes, and the development results are in the main text (Section 5's paragraph, Table 3,
    Limitations), not only the appendix. **Confirmed for one sentence:** Related Work's training-free-codecs sentence
    gave the gate means unscoped. Paper commit `d2c1abd2`: that sentence scoped; one sentence after Q2 in the
    introduction's Findings with the development means; a Limitations line (the means, the non-random split, no cause).
    check_tex 286 (pin 280 -> 286); 32 pages.
  - **R17:** nothing the memory-probe or wheel notebooks import or run changed since `d19bd885` (`kaggle/*.py`,
    `kaggle/drafts/memory_probe.py` and its builder, `bench/gn/ogc_derived.py`, `gn_metric.py`, `gsplat/` tree
    `33734f894b0a`, `setup.py` `95f8de51`); `d19bd885` is on the fork. No regeneration.
  - **R18 and R19** (`c40a291e`, drafts): D1's main arm is a metric dissection in the joint container; an optional
    AC-only pair carries the second-host thresholds; costs main 7.4-10.9 h, main + pair 11.5-15.5 h (two sessions each;
    the first draft's 9.1-12.9 h priced one OGC row too many). D4 section 5: P1 primary on the pooled SD (4 scenes: 3
    INRIA + 1 DL3DV), P_FT estimation-only unless 13 scenes; the 4-scene design fails at a development-like effect
    (0.23 power; 5-7 scenes recommended to cover it).
  - Part 2 skipped (PATH = NONE). Next: Part 3 (paper PDF, arXiv v3, final checkpoint).
- **Part 3 checkpoint (final):** the paper changed under R16, so **arXiv v3** was built (prepared only; not submitted,
  no tag; **superseded by v4, seventh session**): `F:\arxiv_pkg\gsplat_ogc_v3\`, from **`ccc4a956`** (its `paper/` equals `d2c1abd2`'s). Cleaned and uncleaned
  builds 32 pages each, 0 errors, 0 undefined, 0 overfull; **text identical on all 32 pages** (also against latexmk's
  preview). Removed: `references.bib` and 47 comment lines (12,419 bytes). `arxiv_src_clean.tar.gz`: 33 files, 173,260
  bytes, **sha256 `fea1bc6f79fbf60e076c36139c5591f4597ff778a995267e61e3cbfe1e2f1f9f`**; checks as v2 (one e-mail, the
  author's; no redacted term; no OGC file; no `../`; PolyForm note present); `INSTRUCTIONS.txt` names the new sha256. v2
  is superseded. `F:\gsplat_paper_draft.pdf` rebuilt (32 pages). check_tex 286 numbers, 0 failures; check_figs 1482, 0
  failures; check_s28 and check_s29 0 failures; every gate 248 passed, 0 skipped. **Not pushed** (KAGGLE blank): local is
  ahead of the fork (`74da602b`) by `a70ef037`, `158e1d36`, `f7dff29f`, `d2c1abd2`, `c40a291e`, `ccc4a956` and this
  checkpoint, a fast-forward.
- **Next action: Dace:** (1) KAGGLE status, to push; (2) the arXiv preview of v3 per its `INSTRUCTIONS.txt`; (3) PATH:
  D4 and/or D1 (D1's R18 revision is in); (4) WHEEL: check E7 S11's output; (5) Docker's reset dialog (not touched).
- **Pushed (after the final checkpoint):** Dace answered "None running, push"; fetch, ancestor check, fast-forward push
  `74da602b..315035dd`; `git ls-remote fork bench/gn-vq` = `315035dd`. Next action (2)-(5) above unchanged.

### Sixth session (2026-11-14): R24-R28, Part 1 in progress (checkpoint; usage limit reached)

Dace's prompt: KAGGLE line read as "commit locally, no push" (it says both "= yes" and "YES -> commit locally, no push";
not pushed, to be confirmed). Readings R24-R28, E9 redesign (Part 2), arXiv v4 (Part 3).

- **Done (committed, each gated, not pushed):** `d1ee56b0` FINDINGS section 30 (R24, the note alone); `7f8ba6aa` its
  erratum (gn_metric.py line cites :5-6 and :14-16); `dd997723` check_s30 + test + appendix checker table (20 checkers);
  `f071782e` CLAIMS E23. Gate 249 passed, 0 skipped. Gates now take 9-10 min: run them with run_in_background.
- **R24 verdict:** confirmed in part. Five gate scenes (bonsai, counter, kitchen, room, truck) were kept on GN-VQ's E2
  outcomes, none on an OGC outcome; GN-VQ's metric is the AC block of the 16 x 16 metric OGC's VQ ran on (Amendment 17 a
  already says so). **Refuted:** "the paper has no unselected scene": drjohnson and playroom have no GN-VQ row and were
  placed on no outcome (both already gate scenes). The Limitations sentence (not yet written) must say that.
- **R25, verified, not committed:** indoor P1 0.390375 / P_FT 0.046692, outdoor 0.106822 / 0.004659 (PCHIP 0.3979 /
  0.0499 and 0.1119 / 0.0002); every indoor P1 above every outdoor P1 under both fits. **Labels:** Mip-NeRF 360 Table 5
  (p. 17) labels its six; Inside-Out (Hedman et al. 2016, Crossref 10.1145/2980179.2982420, not yet in references.bib)
  gives playroom and Dr Johnson's house as indoor (match by name); **Tanks and Temples labels neither truck nor train**
  (truck not described at all), Deep Blending names none. Indoor/outdoor is the gate/development split except truck.
  Drafts outside the repo: `F:\tmp_dl\r24_r25_wip\` (s31.md, quotes_rows.md, ins_findings.py); source PDFs in
  `F:\tmp_dl\{mipnerf360,tnt,db}`.
- **Next, in order:** QUOTES rows + hedman2016scalable bib entry; FINDINGS s31 alone; check_s31; CLAIMS E24; paper R24
  Limitations + R25 sentence (sec5_finetuning, beside the development values); R26 a-d (abstract word count before/after,
  setup scope sentence, sec5_3:44 scoped as sec_related:33, sec5_finetuning:50 "seven gate scenes"); R26 e conclusion
  draft + venue check; HANDOFF Part 1 checkpoint. Then Part 2 (R27 E9 draft with DL3DV labels/licence; R28 D4 note
  draft) and Part 3 (mark v3 superseded; v4 build: make_arxiv.py is gone, rebuild the steps; paper draft PDF).
- Noticed: paper/QUOTES.md holds five pietroszek2026only rows twice (pre-existing duplicate). **Wrong (corrected 2026-11-24, seventh session): no duplicate exists.**

### Seventh session (2026-11-24): R24-R30, make_arxiv.py, arXiv v4, E9 redesign (final checkpoint)

Dace's STATUS: PUSH_ALLOWED yes; SKIP_GATE_FOR_HANDOFF_ONLY_COMMITS blank (= NO: every commit gated). **C: is full**
(793 MB free): the first R26 gate failed on pytest `tmp_path` setup (9 failed, 30 errors), and that commit had gone in
before the exit code was read; it was reset (`--soft`, unpushed) and re-committed after a passing rerun. Since then every
gate runs with `TMP=TEMP=F:/pytest_tmp` and commits only on exit 0 (`F:\tmp_dl\r24_r25_wip\gc.sh`).

- **Commits, in order (all gated, 249-252 passed, 0 skipped):** `5957a362` QUOTES label rows + bib (hedman2016scalable,
  hanson2025speedy); `b758472d` FINDINGS s31 alone (R25); `11e9297e` check_s31 + CLAIMS E24; `d386e230` paper R24/R25;
  `9b7a41db` paper R26 a-d (**Parts 1-2; pushed** `eeb88cfb..9b7a41db`); `98d1aba8` FINDINGS s32 declaration alone
  (**pushed alone** before computing); `b9fba742` s32 results note alone; `f3885087` check_s32 + `paper/make_arxiv.py`
  (recreated) + tests; `770b2a0b` the drafts (E9_DL3DV_DRAFT, its power script, D4 probe note draft, conclusion draft); this
  entry.
- **R24, done:** the Limitations sentence and the post hoc hint (drjohnson 0.2765 / -0.0046, playroom 0.4644 / 0.0483 dB).
- **R25, done:** truck and train's "outdoor" sourced to Speedy-Splat (Hanson et al., CVPR 2025, Sec. 5.1), since Tanks
  and Temples labels no scene; s31 + check_s31 + E24; the paper sentence names the gate/development overlap and the
  confounds; no cause.
- **R26 a-d, done:** abstract 211 -> 234 words (source and rendered); setup scope sentence; sec5_3:44 and
  sec5_finetuning:50 scoped. check_tex 286 -> 296 numbers; check_figs 1482.
- **R29 (FINDINGS s32), done:** Spearman of GN-VQ's E2 ratio with P1 +0.9524 (exact p 0.0011, n = 8), P2 +0.9286
  (0.0022), P_FT +0.5238 (0.1966); without treehill +0.9286 (0.0067), +0.8929 (0.0123), +0.2857 (0.5560). The ratio chose
  the development scenes, so set membership is not separated.
- **R30 (read only, no commit):** the floor `M_i + rho tr(M_i)/15 I` is Amendment 9 b (`PREREG_GN.md:862, 872`), E2b's
  criteria Amendment 10, frozen as `gn_vq_cvfloor` in Amendment 11 b (`:1096`); code `bench/gn/e2b.py:90-` (and
  `metric_store.py` at INRIA scale). Run with GN-VQ only: E2b (treehill, flowers, stump; garden control; FINDINGS s11:
  fidelity met, PSNR not), E2c (the five gate scenes on own checkpoints; s12: G2c passed), E4p (train; s16: the floor
  +0.0007 dB, `gnvq_cv - gnvq_rho0`), E4q (train, treehill; s17). **Never with OGC's VQ:** E4q's ladder row
  `lad_ridge_mean` removes the floor and takes OGC's ridge (`PREREG_GN.md:2333`), and every OGC row (E4q, E5-E7) gets the
  unfloored G (`kaggle/e5_hooks.py:78`); OGC's only regulariser is the ridge toward the cluster mean in the codeword
  update, `lam` 1e-3 (`e5_hooks.py:83`; `bench/gn/ogc_derived.py:148, 189`), which acts in the update, not on the
  per-splat matrices used for assignment. The floor was a September plan (Amendments 9-11), carried into October's E4p/E4q.
- **Part 4:** QUOTES.md never held duplicates: it is 20 lines, and the sixth session's `head -40` and `tail -5` printed
  the same five rows twice; the checkpoint `298963ec`'s "Noticed" item was wrong and nothing was removed. **make_arxiv.py**
  was never committed (no git history; it lived in the 2026-11-08 second session's scratchpad, which was cleared); it is
  recreated as `paper/make_arxiv.py` (`f3885087`) with a test; a trial at `b758472d` reproduced v3's cleaned sources file
  for file apart from the new checker row.
- **arXiv v3 is superseded.** **v4** (prepared only; not submitted, no tag): `F:\arxiv_pkg\gsplat_ogc_v4\`, from
  **`9b7a41db`** (Parts 1-2), by `paper/make_arxiv.py`: 33 files, 32 pages clean and uncleaned, 0 errors / undefined /
  overfull, **text identical on 32 of 32 pages**, 47 comment lines / 12,595 bytes removed, `arxiv_src_clean.tar.gz` 174,136
  bytes, **sha256 `bc093ed1bd2537ab8d0c05162d4ef90793b63a615414aa7995db9f33b59d76bb`**; one e-mail (the author's), no
  redaction term, no OGC code, no `../`, PolyForm note present; `INSTRUCTIONS.txt` names the sha256 and the commit.
- **Paper draft:** `F:\gsplat_paper_draft.pdf` rebuilt from `f3885087`: **33 pages** (the appendix checker table's
  section 32 row added a page after v4's commit), 0 undefined, 0 overfull.
- **Part 6:** `kaggle/drafts/E9_DL3DV_DRAFT.md`. DL3DV states per-scene indoor/outdoor labels (paper p. 5, README);
  the benchmark repo (revision `9684e838`, 141 scene directories against 140 stated) holds `benchmark-meta.csv`, gated:
  reading it means requesting access, which accepts DL3DV's terms (Dace's step).
- **Next action: Dace:** (1) the arXiv v4 preview per its `INSTRUCTIONS.txt`; (2) whether to request DL3DV access (labels,
  141 vs 140) and E9's n; (3) the venue: the draft is 32-33 pages against CGF's 10 and TVCG's 14, and TMLR is double
  blind; (4) free space on C: (pytest's default temp); (5) earlier items still open: WHEEL (E7 S11's output), Docker's
  reset dialog.

### Eighth session (2026-11-25): gated commits, readings R31-R32, R33 built (not run), drafts R34 and R36 (checkpoint)

Dace's STATUS: PUSH_ALLOWED blank (= commit locally only; nothing pushed this session). C: still full (506 MB free).

- **R35, done (`b868b38d`):** `kaggle/gated_commit.py`, committed through itself; **every commit, HANDOFF-only ones
  included, goes through it** (`.venv/Scripts/python.exe kaggle/gated_commit.py <label> -F <message file>`). It refuses
  unless only staged changes exist (no unstaged or untracked file), runs `kaggle/gate.sh` with TMP/TEMP and pytest's
  `--basetemp` on F:, requires exit 0 and a log with no failed/error, a complete skip list and `exit: 0`, checks the tree
  is unchanged after the gate, and writes `Gate: N passed, M skipped (<log>)` into the message. Its test runs a
  stand-in gate in a throwaway repository: every failure mode blocks the commit. **A bug found by it in use:** the
  first R33 drafts gate failed (2 tests, temp paths) because pytest's `--basetemp` lost its separator (pytest splits
  `PYTEST_ADDOPTS` shell-style, eating the backslash); the script refused the commit (exit 3) as designed. Fixed in
  `cf09ce8f` (forward slashes; the test checks the path pytest receives); the drafts were stashed meanwhile and committed
  after (`f8048cd0`).
- **R31 (read only):** R29's two variables share only the scenes and their view split.

  | | E2 ratio (R29's x) | P1 (R29's y) |
  |---|---|---|
  | Experiment, K | E2, GN-VQ against `lloyd_trace`, K = 65,536, seed 0 (FINDINGS s10) | E5 (gate) or E6 part (a) (development): BD-PSNR of `ogc_gram` against `c3dgs` over j = -1, 0, +1, K = 4,096 |
  | Checkpoints | this project's gsplat MCMC checkpoints (runs 4-5; sha1 pinned in Amendment 7 d) | INRIA's 30k 3DGS checkpoints (Amendment 15 note i's pins) |
  | Codec | gsplat's `PngCompression`, the shN codebook | C3DGS, the colour VQ |
  | Views | test-view PSNR gain / train-view PSNR gain | test-view PSNR only |
  | Test views | gsplat's colmap parser, every 8th image (`examples/datasets/colmap.py:459-461`) | the harness's same parser (`runner.valset`), checked against INRIA's split (`kaggle/gn_e4p_scene.py:316`) |
  | Images | gsplat's own downscale of the full-resolution images (protocol i) | the dataset's reduced JPEGs, renders quantized to 8 bits (protocol ii) |

  **The same test views (identities), not the same checkpoint files** (different models, trained separately), different
  codecs and quantizers. So rho = 0.95 is no mechanical identity; what both share by construction is the scene and how
  well its training views cover its test views, which drives a training-view metric's transfer in either pipeline.
- **R32:** `kaggle/drafts/LENGTH_CUT_PLAN.md`. A two-column 10pt proxy (built in `F:\tmp_dl\twocol`, not committed) puts
  the body at about 14 pages; the plan cuts to 9.8 (CGF, + references) or 12.5 + 1.5 references (TVCG), moving 3.6-3.7,
  4.3-4.5, 5.3-5.5, 6.4-6.5, two tables and two figures and the appendix to a supplement, dropping nothing. Anonymising for
  TMLR needs: the author block, the repository URL and branch, commit hashes (appendix tables and six in the text), repository
  paths with the public fork, third-person self-references, empty PDF metadata; listed, not implemented.
- **R33 (built, not run; declaration not committed):** `kaggle/drafts/r33_cv_ratio.py`, `build_r33_notebook.py`,
  `R33_DECLARATION_DRAFT.md`, tests; commit **A** = `f8048cd0`. The guard: `install_guards` (`r33_cv_ratio.py:87-95`) drops the
  test camera infos before `Scene` decodes any image (`drop_test_infos`, `:74-84`) and makes `getTestCameras`,
  `render_and_eval`, both `psnr` bindings and LPIPS raise; `guard_scene` (`:98-101`) replaces `test_cameras` with
  `RaisingCameras` (`:62-68`). Cost estimate: 0.5-0.9 h per scene, 5-9 h for the ten, one session (sequential). The
  notebook `kaggle/drafts/gn_r33_cv_ratio.ipynb` (commit B, `4a69cf5e`) is pinned to `f8048cd0`, **which is not on the fork** (no push this
  session): push before running it. Not dry-run: no CPU stand-in of C3DGS exists here; the GPU path is untested.
- **R34:** `kaggle/drafts/R34_OGC_CVFLOOR_DRAFT.md` (OGC with `G + rho tr(G)/16 I`, rho_cv from R33's folds, H34: the floor
  helps more on low-ratio scenes; positive = mean BD above 2 SE and the Spearman negative; 20-44 h).
- **R36:** `E9_DL3DV_DRAFT.md` v2: Primary 1 Spearman(R33 ratio, P1) one-sided, Primary 2 P1 > 0, Holm at 0.05; revision
  `9684e838` pinned; a directory is eligible only with exactly one labelled row in `benchmark-meta.csv`; Spearman power
  (`e9_spearman_power_draft.py`): 0.325/0.591/0.923 (n = 8), 0.411/0.721/0.976 (10), 0.492/0.814/0.993 (12) at rho_s
  0.5/0.7/0.9; cost with R33: 35-54 h (8 + 1), 43-66 h (10 + 1), 51-78 h (12 + 1).
- **Part 5: the paper does not change.** R29 (FINDINGS s32) and any R33 result stay out of the paper until R33 runs.
- **Wrap-up (2026-11-25):** Dace said no push. When this wrap-up was committed, local HEAD was the commit that adds
  this bullet (the child of the checkpoint `bb3a0fa6`, committed in the ninth session's Part 0), and the fork stayed at
  `1214e318` (`b868b38d`..that commit unpushed); later entries record the push. Scratch outside the repository: `F:\tmp_dl\` (wip8, r24_r25_wip, r33test_1-4,
  twocol, pdfbuild, papercopy, papercopy2, matest, ma_trial, the downloaded PDFs under mipnerf360/tnt/db/speedy/dl3dv/venues)
  and `F:\pytest_tmp\` (gate temp), all disposable; `F:\arxiv_pkg\gsplat_ogc_v1`-`v3` are superseded by v4.
- **Next action: Dace:** (1) PUSH_ALLOWED, to push commit A and the notebook before any R33 session; (2) go or no-go on R33's
  declaration; (3) the earlier items: the arXiv v4 preview, DL3DV access and E9's n, the venue, C: space.

### Ninth session (2026-11-25): push, R33 declaration draft v2 (R37a-e), E9 v3 (R38) (checkpoint after Part 2)

Dace's STATUS: PUSH_ALLOWED yes (no Kaggle session running); R33_GO blank (= drafts only: no declaration committed to
PREREG, no R33 code change, no notebook regenerated, nothing run). **Code-identity rule: back for R33's sessions** (a new
experiment; the import list is in the declaration draft).

- **Part 0 (`511c7f95`):** the eighth session's staged wrap-up committed alone through `gated_commit.py`; its "local HEAD"
  sentence reworded to name the commit that adds it (the child of `bb3a0fa6`). Gate 255 passed, 0 skipped.
- **Part 1, pushed:** fetch; `1214e318` (fork) is an ancestor of `511c7f95`; fast-forward `1214e318..511c7f95` (six
  commits: `b868b38d`, `cf09ce8f`, `f8048cd0`, `4a69cf5e`, `bb3a0fa6`, `511c7f95`). The R33 notebook's pin `f8048cd0` is
  now on the fork (it will be superseded by a new pin when R37b/R37e are implemented).
- **Part 2 (`4a3fc325`): `kaggle/drafts/R33_DECLARATION_DRAFT.md` v2, draft only.**
  - R37a: per-scene r_f, r_s, SE_naive and the corrected SE_s = sd(r_f) x sqrt(1/k + n_out/n_in) (Nadeau-Bengio; the
    folds share two thirds of their in-fold views, so the naive SE is low). **Uninformative if fewer than 8 scenes have a
    ratio, or 1.4826 x MAD(r_s) < 2 x median SE_s** (reliability < 0.75); applied first; if uninformative no correlation
    of r_s is computed. Same rule for D_s separately.
  - R37b: D_f = sum_i ||Mbar_in,i - Mbar_out,i||_F / sum_i ||Mbar_in,i||_F over the fold's colour-quantized splats,
    Mbar = M / n_views (M is a sum over views, `gn_metric.py:298`: **Dace's unnormalized form would read about 0.67
    everywhere**); full symmetric Frobenius from the packed 136; D_s = mean over folds. Implementation declared: one GN
    pass per fold (probe seed g), M_in(f) = sum of the other folds (one full pass per scene instead of four 75% passes).
    Noise floor beside: D_probe (fold 0, probe seed 100), n_train, Spearman(D_s, n_train). Secondary, one-sided negative.
  - R37c: confirmed with evidence (INRIA `eval=True`, `E3_SCOUTING.md:49`; test = every 8th sorted image,
    `dataset_readers.py:148-150`, gsplat `colmap.py:459-461`); added: the dB arithmetic attenuates a ratio but cannot flip
    its sign, so treehill's E2 -1.06 is a metric effect on model-unseen views; what a flat R33 would and would not mean.
  - R37d: confirmed: `readColmapCameras` `Image.open`s every image (`dataset_readers.py:99`, C3DGS `2a234af`) before the
    split; header only; widths and heights come from COLMAP (`:78-79`).
  - R37e: `SCENES` parameter; session 1 counter alone (mechanics check list), session 2 the nine; same pin; counter
    counts; a code change after the smoke re-runs counter under the new pin.
  - Amendment number on go: **21**, which collided with the unregistered `E8_AMENDMENT21_DRAFT.md`'s name (renamed
    `E8_DRAFT.md` in the tenth session).
- **On R33_GO = YES (not given):** commit the draft's text alone as Amendment 21 (or the next free number), push it alone,
  then implement R37b (per-fold M_g, D_f, D_probe) and R37e (`SCENES`, counter first) in `r33_cv_ratio.py` and
  `build_r33_notebook.py` (today: `SCENES` is a fixed tuple, order largest first, `build_r33_notebook.py:19, :82`) with
  tests, regenerate and pin the notebook, push; the wheel key is computed in the session from the pin's tree
  (`build_r33_notebook.py:42`), so HANDOFF records the pin and the key's inputs, and the key itself from the run's log.
- **Checkpoint after Part 2:** `95359a90`.
- **Part 3 (`609b4e3e`): `kaggle/drafts/E9_DL3DV_DRAFT.md` v3 (R38) and `e9_v3_cost_draft.py`, drafts only.**
  - The predictor is a **validation ratio from E9's own training** (new section 1a): validation block **i % 16 == 4**
    over the sorted images (test stays i % 8 == 0): 1/16 of the images, 1/14 of the training views, each block view
    halfway between two test views with both neighbouring frames in training, as each test view has; floor i % 8 == 4
    when i % 16 == 4 gives fewer than 12 views (under 181 images). Fixed, not seeded (Dace asked for "seeded": the
    interleaving mirrors the test rule, so there is nothing to seed; a seeded variant would break the adjacency match).
  - v_s = gain_val / gain_in (OGC's Gram VQ over C3DGS's, j = 0, colours substituted, on E9's model with the metric on
    the trained views); the MSE-domain ratio and Gram stability beside; delta-method SE; R37a's usefulness rule before
    Primary 1 (if uninformative, Primary 1 is not tested and Holm's family is Primary 2 alone).
  - R33 stays the INRIA first look, not run on DL3DV. Bridge: counter trained with and without the block (P1 shift;
    each P1 against INRIA's +0.3192). rho_s = 0.7 stays the sizing case; R33's rho is optimistic as a planning value.
  - Cost (session-h): n = 8 + 2 bridge models 36-55 (5-6 sessions); 10 + 2: 43-66 (5-7); 12 + 2: 50-77 (6-8). Option B
    (each drawn scene trained twice, P1 on standard-protocol models): 36-57, 44-70, 53-83.
- **Part 4: R34 held.** No work on `R34_OGC_CVFLOOR_DRAFT.md`; **R34 waits for R33's usefulness check (R37a) and its
  correlation**; if R33 is uninformative, R34's H34 (the floor helps more on low-ratio scenes) has no usable ratio and
  is re-thought, not run.
- **Push:** after this checkpoint's commit, fast-forward `511c7f95..` (that commit) if the ancestor check passes; the
  fork head is the record.
- **Next action: Dace:** (1) R33_GO on the v2 declaration draft (then Amendment 21 or the next free number, alone,
  pushed alone; then R37b/R37e code, notebook, pin); (2) E9 v3's block (i % 16 == 4) and design vs option B; (3) the
  earlier items: the arXiv v4 preview, DL3DV access and E9's n, the venue, C: space (still full).

### Tenth session (2026-11-25): amendment numbering, Amendment 21 (R33) registered and built, E9 v4 (design B) (checkpoint after Part 2)

Dace's STATUS: PUSH_ALLOWED yes (no Kaggle session running); R33_GO yes; E9_DESIGN B. **Code-identity rule applies to
R33's sessions** (Amendment 21 k). Dace accepted the ninth session's five corrections (per-view normalisation;
Nadeau-Bengio SE with MAD; the dB-shrink point; the fixed block; option B raised).

- **Part 1 (`eb275a73`, pushed `97e25416..eb275a73`):** the numbering rule under Conventions (numbers only at commit into
  PREREG, never in draft names); `E8_AMENDMENT21_DRAFT.md` renamed `E8_DRAFT.md`; D2's title lost "Amendment 21";
  references updated (historical HANDOFF lines keep the old name in parentheses).
- **Amendment 21 (`c697bcd6`), committed alone and pushed alone (`eb275a73..c697bcd6`) before any R33 code:** R33,
  exploratory, not blind (P1/P2/P_FT and R29 read, disclosed). The dB point Dace asked to add was already in v2's R37c;
  the amendment states it as its own paragraph in g ("A ratio below 1 can come from the model's error alone; a negative
  ratio cannot"). Items a-m; e's rule and f's D_f as in the ninth session; d fixes the GN implementation (M_total once per
  scene as fold sums in host float64, fold f recomputed with its seed, M_in(f) = M_total - M_f, rows with no in-fold
  visible view exactly 0, checksum difference recorded); j: S1 counter alone, S2 the nine largest first, and what forces
  counter to re-run (any change to the pin or k's files, or an environment change of the wheel key or C3DGS's build).
- **Code (`1d7ec069`, the pin):** `r33_cv_ratio.py` (gn_fold, M_total, recomputed M_f, D_f, D_probe; frob_packed,
  gram_stability, fold_se, usefulness; smoke log lines), `build_r33_notebook.py` (two session notebooks; run order as
  listed). **Bug found and fixed:** the builder keyed the wheel `-sm75` (`"".join`), the E5-E7 notebooks `-sm7.5`
  (`".".join`), so R33 would never have restored the cached cu130 wheel and would have spent about 73 min building it;
  now `".".join`, tested. Tests: `test_r33_gram_stability_se_and_usefulness`,
  `test_r33_session_notebooks_order_and_wheel_key`.
- **Notebooks (`5617bd10`):** `kaggle/drafts/gn_r33_s1_counter.ipynb`, `gn_r33_s2_nine.ipynb`, pinned to `1d7ec069`;
  the test checks both equal the builder's output at that pin. `R33_SMOKE_CHECKLIST.md` added; the declaration draft
  marked superseded.
- **Recorded for the R33 sessions:**
  - pin `1d7ec069` (`1d7ec069d393721fb1929c5b8ffa9eef0a048ad0`), on the fork;
  - wheel-key inputs at the pin: gsplat tree `33734f894b0a` (`33734f894b0ae35d94d212a293adff814041bb90`), setup.py blob
    `95f8de51` (`95f8de51f1f430e1d114b14688979142856fe710`), so the key's prefix `33734f894b0a-95f8de51` equals the cached
    cu130 wheel's;
  - expected torch `2.11.0+cu130` (E7 S11's image, 2026-11-03; not re-checked: no Kaggle access here), expected GPU Tesla
    T4 x2 (`sm7.5`); expected key `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5`. **The actual key is read from each
    session's `setup.json`;** attach the dataset holding that wheel (the "E7 OGC FT-dissection S11" output's `wheels/`)
    so it restores; if Kaggle's torch has moved, the wheel builds (about 73 min) and both sessions must share the new key
    (Amendment 21 j).
- **Pushed:** `c697bcd6..5617bd10` (code and notebooks; the pin is on the fork).
- **Checkpoint after Part 2:** `34bfb87a`.
- **Part 3 (`87f0a41a`): E9 v4, design B (drafts only).** Every drawn scene trained twice: the block model (i % 16 == 4
  held out; v_s only) and the standard-protocol model (P1, P_FT), same recipe and seed; v_s committed before any
  test-view row. Two models add independent training noise to the (v_s, P1) pair: rho attenuated toward 0 (conservative
  for false positives, a power loss not in the table; E5's seed noise `SD_pool` 0.0121 dB is a lower bound for
  retraining noise; up to 0.03 dB keeps P1's reliability 0.80-0.97 against between-scene SDs 0.06-0.16). Counter's
  same-model check: standard model (P1 vs INRIA's +0.3192) and block model (v_s and P1); one scene cannot estimate the
  attenuation. rho_s 0.7 stays the planning value; the powers are upper bounds. Cost (`e9_v3_cost_draft.py`): n = 8:
  18 models, 40-63 session-h, 5-7 sessions; 10: 22, 48-76, 5-8; 12: 26, 56-89, 7-9.
- **Push:** after this checkpoint's commit, fast-forward from `5617bd10` if the ancestor check passes; the fork head is
  the record. No push while an R33 session runs.
- **R34:** still held until R33's usefulness check (Amendment 21 e) and its correlation.
- **Next action (Dace):** run S1 (`gn_r33_s1_counter.ipynb`, title "R33 training-view ratio S1", GPU T4 x2, Internet on,
  the wheel dataset attached); check the log against `kaggle/drafts/R33_SMOKE_CHECKLIST.md`; create "R33 S1 bundle"; then
  S2. No push while a session runs. Then: E9's open items (DL3DV access, the block fraction, n), arXiv v4, venue, C:
  space.

### Eleventh session (2026-11-27): E10 draft (R39 rule cross, R40 Schur diagnostic), R41 into D2, B and C held (drafts only, local commits, no push)

Dace's instruction: drafts only; commit locally through `gated_commit.py`; **no push** (a Kaggle session may be
running); no file in R33's identity list at `1d7ec069` modified. Dace accepted the previous read-only session's four
corrections (size changes during fine-tuning; the off-by-one step; few non-quantized attributes in C3DGS; `E8_DRAFT.md`
superseded by D2).

- **Identity-list check (before any edit):** `git diff 1d7ec069 HEAD` and the working tree are empty for all eleven
  paths (`kaggle/drafts/r33_cv_ratio.py` `ad241303fb30`, `kaggle/e3r_hooks.py` `4bdf941b48e7`, `kaggle/e3q_c3dgs_run.py`
  `e489d71bb498`, `kaggle/e3q_c3dgs.py` `a9e9f515f687`, `kaggle/e3p_inria.py` `43ab561f4d9a`, `kaggle/e5_data.py`
  `8df7aa10f1e6`, `kaggle/e6_scenes.py` `1d4a4f2a8362`, `bench/gn/gn_metric.py` `4e64b7a23d39`, `bench/gn/ogc_derived.py`
  `67a63f93cfa1`, `bench/gn/e3r.py` `a1b7e9d25f85`, `gsplat/` tree `33734f894b0a`); this session touched none of them.
- **Parts 1-2 (`4962ef47`): `kaggle/drafts/CROSS_SCHUR_DRAFT.md`, one declaration draft (E10) for a future amendment.**
  - R39 (a) **refuted as stated:** C3DGS's codebook is not its importance-weighted mean given labels; it is an EMA (decay
    0.8) over 100 random batches of 2^18 of the batch means, `eps` 1e-5, empty-in-batch entries decaying toward 0, labels
    recomputed at the end (`compression/vq.py:31, 37-58, 87, 96-100, 112`; `arguments/__init__.py:77-79`); the weighted
    mean is its update's fixed point. OGC's codebook is likewise one half-step from its final labels (final
    reassignment). So all four rule cells are computed; the existing rows are reported beside (the literal-row residual).
  - (b) OGC's rule given labels needs derived code: `ogc_derived.ogc_arith()`'s `update` (`:104-113`), called unchanged.
  - (c) **confirmed:** E5's fork installs each row with C3DGS's own `join_features` / `set_color_indexed` into one
    restored copy, one int8 grid, `save_npz`, `render_and_eval` (`kaggle/e4p_hooks.py:10-30, 374-378, 399-400`).
  - The literal cross rejected (label indices are arbitrary); a literal-codebook assignment-metric swap offered as an
    optional secondary.
  - R40: opacity (sigmoid, int8) and log scaling factor (int8) as the free attributes, xyz (fp16) as a secondary set;
    64 probes; noise-scaled ridge; **B and C dropped if the mean GN-predicted training-view gain g < 0.26 dB**
    (0.0311 / 0.1195); the reading of a small g corrected to exclude the codewords (CLAIMS H5).
  - Cost 4.3-11.3 h, two sessions ("E10 S1 bundle": drjohnson, playroom, truck; "E10 S2 bundle": the other four).
- **Part 3 (`a83ac0cd`): D2 secondary 7 (R41):** PSNR and `.npz` size at iterations 250-3000 in every fine-tuned row of
  the two j = 0 processes, from a copy (`save_npz` sorts in place), off-by-one noted. D2's totals with R41, by
  `e8_estimate_draft.py`'s own packing (scratch script, reproducing D2's rows without R41): **4 arms 74.6 / 52.4
  session-h, 11 sessions** (was 70.2 / 48.0, 10); with O 90.0 / 63.4, 11.
- **Part 4: B and C held.** No work on a compensation-aware metric (B) or closed-form compensation (C) until E10's R40
  has run and its declared threshold (mean g >= 0.26 dB, with the fixed-ridge reading agreeing) is read.
- **Not pushed:** local HEAD is the commit that adds this entry; the fork stays at `ff968f93`. Push when Dace confirms
  no Kaggle session is running (ancestor check, fast-forward).
- **Next action (Dace):** the R33 sessions as before; then go or no-go on E10 (its amendment number at commit), and the
  optional E10 secondaries (literal-codebook swap; R40 with xyz).

### Twelfth session (2026-11-29): E10 draft v2 (R42-R44), local commits only, no push

Dace's STATUS: **PUSH_ALLOWED blank** (= local only; nothing pushed), **E10_GO blank** (= drafts only; nothing in
PREREG). No file in R33's identity list at `1d7ec069` modified: checked before the first edit and after the last
(`git diff 1d7ec069 HEAD` and the working tree empty for all eleven paths). Dace accepted the eleventh session's
corrections (EMA codebook; OGC's final-reassignment half-step; the threshold on g; codewords out of reading (ii) per
H5; R41 saves from a copy; the scoped training-camera context; the xyz secondary; the E10 name overlap).

- **`fd555397`: `kaggle/drafts/CROSS_SCHUR_DRAFT.md` v2.**
  - R42: **B dropped if mean g < 0.26 dB** (unchanged, its assumption stated; g a proxy for B, not B's gain); **C dropped
    if mean g < T_C = max(0.10 dB, 0.25 x FT_gain) = 0.2034 dB**, FT_gain from E6's committed j = 0 rows (`c3dgs` to
    `c3dgs_ft`, seed-pair mean): bonsai +1.0073, counter +0.7327, kitchen +1.2196, room +0.8737, truck +0.3043, drjohnson
    +0.7602, playroom +0.7972, mean +0.8136; f_C = 0.25 from E7's delta = 22% of the gap fine-tuning closes
    (`PREREG_GN.md:4075`), rounded up; both rules drop-only (g is a training-view GN-predicted upper bound; test-view
    transfer varies by scene, R29); undecided per idea; xyz for C only, in neither rule.
  - R43: wrapper `ogc_rule` in a new `kaggle/e10_cells.py` (not yet written) around `ogc_arith()`'s `update`;
    `ogc_derived.py` unedited. (a) Synthetic seeded fixture test against OGC's released `gram_kmeans` with `iters = 1`
    from `GN_OGC_SRC` (no saved labels, codebooks or quantizer inputs exist in the repository); a one-scene real fixture
    would need a ~40 MB private dataset from a Kaggle run, not part of E10. (b) In-job wiring line: oo vs `ogc_gram` and
    cc vs `c3dgs`, d_rel < 0.5 declared (mismatched indices give about 1.41); above it, R39 is not read until explained.
  - R44: I = BD(oo) - BD(oc) - BD(co) + BD(cc) on the common range (BD(X) = A(X) - A(cc)), 90% t-interval over the
    seven scenes; the four simple effects defined.
- **B and C:** still held, now until R40's two rules are read (B at 0.26 dB, C at 0.2034 dB).
- **E10 code:** not written; it waits for R33 S1's checklist result (no pin changes while R33 is between sessions).
- **Not pushed:** local HEAD is the commit that adds this entry; the fork stays at `ff968f93` (`4962ef47`..this commit
  unpushed: the eleventh session's three commits and this session's two).
- **Next action (Dace):** PUSH_ALLOWED (fast-forward `ff968f93..HEAD` after the ancestor check); E10_GO (then the draft's
  text alone into PREREG as Amendment 22, the next free number, pushed alone); R33 S1, its checklist, then S2.

### Thirteenth session (2026-11-29): Amendment 22 (E10) registered and pushed, note 1, E10 code and notebooks (local)

Dace's values: **push allowed this session** (no Kaggle session running) until the push was reported done; **E10_GO
yes**; R33 S1 starts only after the push report, and **from then on no pushes**. No file in R33's identity list at
`1d7ec069` modified (checked before the first edit and after the last: committed and working-tree diffs empty, no
untracked file under them).

- **Part 1 (`a709c671`):** the FT_gain size sentence, **checked against the data**: the `c3dgs` rows' `.npz` change
  through fine-tuning at j = 0 by -0.28% to +0.98% (mean +0.15%; the -7.6% Dace cited was an OGC row), -0.0003 to
  +0.0066 dB at each scene's slope (mean +0.0007 dB): FT_gain very slightly overstated, T_C about 0.0002 dB high, a
  negligible push toward dropping C (Dace's sentence had the direction reversed).
- **Pushes (both fast-forward after ancestor checks; "PUSH DONE" reported):** `ff968f93..a709c671`, then Amendment 22
  alone `a709c671..2dbc5a36`. **Fork head `2dbc5a36`.** Nothing pushed since.
- **Amendment 22 (`2dbc5a36`):** E10 as the draft v2 with the size sentence, plus two corrections made before commit:
  R40 runs in the scene's job right after the j = 0, seed 0 process (from that process's record, on the harness's
  renderer and training views), not inside C3DGS's process; its int8 steps are the opacity and scaling-factor quantizers'
  scales at the `c3dgs` row's save (E3r's record held only the colour grid). The literal-codebook variant is not run.
- **Amendment 22 note 1 (`f127acfc`, alone, before any code):** the declared readings mix two independent estimates
  (H_cc from the 16-probe GN pass, H_cg and H_gg from R40's 64 probes), so e^T S e can be negative per splat; the count is
  reported; beside it, report only, the probe-consistent reading (e^T H_cc e and tr H_cc from the same probes, rho_e in
  [0, 1]); a disagreement between the two on a rule leaves that idea undecided; three implementation records.
- **E10 code (`0197b9b2`), the pin:** new files only: `kaggle/e10_cells.py`, `e10_run.py`, `e10_schur.py`,
  `gn_e10_scene.py` (E5's job copied with the declared differences), `build_gn_e10_bench.py`, `e10_sessions.json`,
  `bench/gn/dryrun/dryrun_gn_e10.py`; eight tests. **CPU dry run ok (96 s):** notebooks, then the job on the stand-in
  counter: 24 rows ok, checks held, the sanity line in every process, R40's mechanics (model unchanged, no test view, the
  record deleted). **The toy renderer detaches its blending weights**, so there R40's primary blocks are zero and g is 0
  by construction; the estimator is checked instead by the probe test on a differentiable stand-in (alpha, u and xyz
  blocks within 10% of exact Jacobians). Fixed during the dry run: the SSE helper read the view size from the image.
- **Notebooks (`7fad84f9`):** `kaggle/gn_e10_bench_S1.ipynb` ("E10 S1": drjohnson, playroom, truck) and `gn_e10_bench_S2.ipynb`
  ("E10 S2": kitchen, room, bonsai, counter), pinned to `0197b9b2` (the cell checks out the pin and asserts it); bundles
  "E10 S1 bundle", "E10 S2 bundle" (`E10_bundle_S#.zip`, arcname `gn10/`, with `gn10_r40_<scene>.json`). **The pin is
  local: E10 cannot run until it is pushed, which waits until R33's sessions are over.** Wheel-key inputs at the pin:
  gsplat tree `33734f894b0a`, `setup.py` blob `95f8de51` (unchanged), so the cached cu130 wheel's key still applies.
- **E10's code-identity list (Amendment 22 g):** every E10 session runs `0197b9b2`; between its sessions none of these may
  change: `kaggle/e10_cells.py`, `e10_run.py`, `e10_schur.py`, `gn_e10_scene.py`, `e10_sessions.json`, `e5_hooks.py`,
  `e4p_hooks.py`, `e3r_hooks.py`, `e3q_c3dgs_run.py`, `e3q_c3dgs.py`, `e3p_inria.py`, `e5_data.py`, `e5_scenes.py`,
  `e5_estimate.py`, `e4p_ogc.py`, `gn_e3p_scene.py`, `gn_e3r_scene.py`, `gn_e4p_scene.py`, `gn_e5p_scene.py`,
  `gn_e5_scene.py` (its source), `tilequant_run4.py`, `tilequant_run5_analysis.py`; `bench/gn/e5.py`, `e4p.py`,
  `e4q.py`, `e3r.py`, `gn_metric.py`, `ogc_derived.py`, `sh_basis.py`; `gsplat/`; and their repository imports.
- **B and C:** held until R40's two rules are read (B at 0.26 dB, C at 0.2034 dB; undecided if the ridges or, per note
  1, the declared and probe-consistent readings disagree).
- **Not pushed:** local HEAD is the commit that adds this entry; the fork stays at `2dbc5a36`
  (`f127acfc`..this commit local).
- **Next action (Dace):** R33 S1 (counter), its checklist, then S2; after R33's sessions, a push window for E10's pin,
  then E10 S1 and S2 (attach the cu130 wheel dataset and "E5p OGC source 49ccae72").

### Fourteenth session (2026-11-29): E10 smoke logging and re-pin (`7a72fded`), smoke checklist, push before R33 S1

Dace's values: **PUSH: YES** (no Kaggle session running, R33 S1 not started); after the push report **no pushes until
Dace reports R33 S1 and S2 finished**. Dace accepted the FT_gain correction (very slightly overstated, negligible),
confirmed note 1 as committed, and accepted flags 2, 5 and 6. Identity lists checked before the first edit and after the
last: R33's (Amendment 21 k, at `1d7ec069`) no committed or working-tree diff and no untracked file; E10's changed only
in the re-pin commit below (`e10_schur.py`, `gn_e10_scene.py`), and nothing since `7a72fded`.

- **The pin moved, `0197b9b2` -> `7a72fded`** (nothing ran at the old pin): the probe pass did not log the opacity and
  log-scale gradient norms, so `7a72fded` adds them, report only: per attribute (colour, opacity, u, xyz) the RMS over
  probe-views of the gradient's norm over all splats and over the colour-quantized rows, and the count of absent
  gradients (`torch.linalg.vector_norm`: no fp64 copy of the gradient, which on drjohnson would have been 1.3 GB per
  probe, no host sync, no random draw); `blocks_check` (primary blocks finite, H_gg's opacity and u diagonal sums,
  zero-trace splats); log lines for the guard, the norms, the blocks, and the negative count, probe-consistent g and
  rho_e, xyz, pass time and CUDA peak on R40's line. No reading, rule, row or output path changes: no PREREG note (as
  the dry run's SSE fix). Test against the exact Jacobians (all splats within 10%; rows equal to the same probes' H_gg
  diagonal within 1e-3); the dry run checks the record and the lines (toy renderer: opacity and scale absent, nonzero
  False, by construction), ok in 85 s (`F:\pytest_logs\dryrun_20261129_191323_e10_gradnorms_final.log`).
  Notebooks re-pinned in `36aab445` (only the pin changes); wheel-key inputs unchanged (`33734f894b0a`, `95f8de51`).
  **E10's identity list now anchors at `7a72fded`.**
- **Smoke checklist (`1ab8ce49`):** `kaggle/drafts/E10_SMOKE_CHECKLIST.md`, drjohnson as the smoke scene: setup, the
  24-row job and the 8 sanity values, R40 on the GPU (gradient norms nonzero, blocks finite and nonzero, g > 0, the
  negative count, both readings, the guard), memory, timing projection, the bundle "E10 S1 bundle", what forces a rerun.
  **Flag (an estimate, not a rule):** Amendment 22 h's 5.3 GB for R40 left out the probe pass's two halves and the
  merged H_cg; the checklist projects about 10-11 GB peak on drjohnson (6.1 GB of accumulators for 2.84 M rows + 2.7 GB
  merged + model and one view's graph), under the T4's 15.6 GB. An OOM after the pass (the merge) has no fallback:
  R40 would fail for the scene, the rows unaffected. **Timing:** S2 binds at T_dj under about 2.9 h.
- **F: filled up** during the re-pin's gate (0 bytes free; the gate died writing its log, nothing committed). Each gate
  leaves about 0.15 GB of pytest scratch in `F:\pytest_tmp`; the 30 label-named gate folders there (2026-11-25 to today,
  4.5 GB) were removed, nothing else touched; 4.1 GB free after. `gated_commit.py` does not clean its basetemp: worth
  a fix later (not in an identity list, but not done now).
- **Part 3, read-only:** the "not redistributed" item (`HANDOFF.md:6193`) was closed on 2026-11-07 by `93086e21`
  (Dace's wording, `paper/tex/appendix.tex:71-72`); the phrase is in no paper file. New since: E10's `ogc_rule` calls
  `ogc_derived.ogc_arith()`, a use the appendix's list does not name. Open for Dace when E10 enters the paper.
- **Push:** `2dbc5a36..` this commit, after the fetch and ancestor check; then no pushes until Dace reports R33 S1 and
  S2 finished.
- **Next action (Dace):** R33 S1 (counter), its checklist, then S2. E10 needs no later push window: its pin `7a72fded`
  is on the fork with this push. After R33's sessions: E10 S1 (attach the cu130 wheel dataset and "E5p OGC source
  49ccae72"), read drjohnson against `kaggle/drafts/E10_SMOKE_CHECKLIST.md`, then S2.

### Fifteenth session (2026-11-30): gated_commit.py scratch cleanup (local only, no push)

Dace's values: **LOCAL ONLY, no push** (R33 or E10 sessions may be running). Dace confirmed the re-pin to `7a72fded`
as the right branch of a self-contradicting prompt. Identity lists checked before the first edit and after the last:
R33's (at `1d7ec069`) and E10's (at `7a72fded`) have no committed or working-tree diff and no untracked file.

- **Appendix decision (Dace, recorded, nothing changed now):** when E10 enters the paper, add "and for E10's OGC
  codeword rule" to `paper/tex/appendix.tex:72` (the list of `ogc_derived.py`'s uses); not before.
- **`d81cf858`, `kaggle/gated_commit.py`:** before the gate, at least 2 GB (2^30 bytes each; `GATE_MIN_FREE_BYTES`
  replaces it) must be free on the scratch root's disk, else refused (exit 2) with the free and needed bytes. After a
  commit, that run's `--basetemp` folder is deleted. After a gate that ran but committed nothing (exits 3-6), its folder
  is kept and marked `GATE_FAILED`, and every other marked folder is deleted (at most one failed run's scratch). Only a
  direct child of `F:/pytest_tmp` (or `GATE_TMP`) named `<label>_YYYYMMDD_HHMMSS` is ever deleted: never a link or
  junction, never anything else. Tests: `test_gated_commit_free_space_refusal` (a fake disk-usage function; in-process
  `main` refuses before the gate), `test_gated_commit_scratch_cleanup` (two failures and a pass; a junction to a marked
  folder outside the root is exercised on this machine (symlinks need privileges, `mklink /J` does not) and refused; the
  tree outside the root unchanged by snapshot). Committed through the new script itself: 267 passed, 0 skipped, and its
  own scratch removed. The three unmarked folders of 2026-11-29's last gates (`s14_e10_repin`, `s14_e10_checklist`,
  `s14_handoff`, about 0.45 GB) predate the change and are left as they are. F: had 4.0 GB free after the run.
- **Not pushed:** the fork stays at `6608ab49`; `d81cf858` and this entry push only after Dace reports R33 S1 and S2
  (and E10's sessions, if running) finished.
- **Next action (Dace):** unchanged: R33 S1 and S2, then E10 S1 with the smoke checklist, then S2; a push window after.

### Sixteenth and seventeenth sessions (2026-12-01): Kaggle run sheet, R33 notebook guards, push before R33 S1

Dace's values: **PUSH: YES** (no Kaggle session running; R33 and E10 not started); after the push report **no pushes
until Dace reports the sessions finished**. Identity lists checked before the first edit and after the last: R33's (at
`1d7ec069`) and E10's (at `7a72fded`) have no committed or working-tree diff and no untracked file; neither pin moved.

- **`2e575746`:** `kaggle/drafts/KAGGLE_RUN_SHEET.md` (one section per session, read from the notebooks and builders);
  the three pre-change gate scratch folders (`s14_*`) deleted, nothing else.
- **Dace's decisions on the three problems it found:** (1) R33 had no deadline guard and zipped only at the end: fixed in
  the notebooks; (2) R33 S2 could not re-run counter: fixed in the notebook; (3) E10's R40 record is not bundled:
  **accepted, no code change**; if a scene ends with `r40` "no record", Dace reports it and a dated note decides.
- **`ac10df33`, R33 notebooks rebuilt at the same pin `1d7ec069`:** **notebook-only under `R33_SMOKE_CHECKLIST.md`
  section 8** (no file of Amendment 21 k's list changed, the pin unchanged; the builder is not in the list, and the run
  cell uses only what the pin already has, `e3q_c3dgs.C3DGS_COMMIT` and the build record's `head`). The builder's
  `HELPERS` are pasted into each run cell and executed by the builder (the tests call the notebook's own code):
  `may_start` (elapsed since the setup cell + 0.9 h + 15 min within 11 h, else `DEFERRED <scene>`), `rewrite_bundle`
  (after every scene, passed or failed, via a temporary name; final names unchanged), `session_scenes` (S2: counter
  first if the key differs from the pasted `EXPECTED_WHEEL_KEY` or C3DGS's checkout is not the pinned commit; prints
  `WHEEL/BUILD CHANGED: counter re-runs (Amendment 21 j)`). S2's first code cell is `EXPECTED_WHEEL_KEY = ""`; empty
  stops before setup. S2 cannot read S1's full C3DGS build record without S1's bundle attached, so it compares the C3DGS
  commit only (torch's version and CUDA build are in the key). A failed download now fails only its scene. Four tests,
  one executing S2's run cell against stand-ins and a fake clock. pytest 271 passed, 0 skipped.
- **`7e332ed2`, the run sheet updated:** the R33 guard and per-scene zip; S1's key (`r33/setup.json` `"wheel_key"`)
  and where to paste it in S2; the E10 R40 gap as accepted, with the report-it instruction; the wheel attachable as the
  output of "E7 OGC FT-dissection S11" (Add Input → Your Work → Notebooks), folder
  `wheels/33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5/gsplat-*.whl`.
- **Push:** `6608ab49..` this commit (with `d81cf858`, `2176665e`, `2e575746`, `ac10df33`, `7e332ed2`), after the fetch
  and ancestor check; then no pushes until Dace reports the sessions finished.
- **Next action (Dace):** R33 S1 per `kaggle/drafts/KAGGLE_RUN_SHEET.md` and its checklist; paste S1's key into S2's
  first cell; R33 S2; then E10 S1 with the smoke checklist, then S2.

### R33 ingest (2026-12-02): both sessions' bundles, data only (`62845f16`), local, no push

Dace's report: both R33 sessions finished; mechanics pass by Dace's check; S2's key equals S1's
(`33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5`, restored in both); C3DGS `2a234af5`; no counter re-run; no deferral.
**LOCAL COMMITS ONLY, no push** until Dace says. Identity lists untouched (R33 `1d7ec069`, E10 `7a72fded`).

- **The bundles:** found at `F:\r33_s1_bundle.zip` and `F:\r33_s2_bundle.zip` (not `F:\kaggle_out\`); sha256 both equal
  Dace's (`22dfd264...45e43`, `29f91f3a...1cf56`). **Archived 2026-12-04** at `F:\bundles_archive\r33_s1_bundle.zip` and
  `F:\bundles_archive\r33_s2_bundle.zip`, re-hashed there: both equal these. **`62845f16`** commits them as data only under `kaggle/gn_r33/S1/` (4
  files) and `kaggle/gn_r33/S2/` (20 files); `kaggle/gn_*/** -text` already covers them; all 24 staged blobs byte-identical
  to their zip entries, the file sets equal.
- **Mechanics, by script** (every row read from the committed bundles; E5's or E6's committed meta for the split; fold
  sizes from the pinned `r33_cv_ratio.folds`; the same checks are `mechanics()` in the section's checker):

  | Scene | Sess. | n_train (E5/E6) | test dropped (E5/E6) | fold sizes (= folds(n)) | test names in fold_of | r_f finite / undefined | D_f range | D_probe | OGC iters (call / reseed list) | guard line / Forbidden / finished | GN checksum rel diff max | peak CUDA alloc / reserved GB | peak host GB |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | counter | S1 | 210 (210) | 30 (30) | 53, 53, 52, 52 | 0 | 4 / none | 0.623-0.697 | 0.2314 | 15 / 15 | yes / no / yes | 1.7e-09 | 6.74 / 8.00 | 8.43 |
  | treehill | S2 | 123 (123) | 18 (18) | 31, 31, 31, 30 | 0 | 4 / none | 0.808-0.849 | 0.2603 | 15 / 15 | yes / no / yes | 2.0e-09 | 8.65 / 10.47 | 23.02 |
  | flowers | S2 | 151 (151) | 22 (22) | 38, 38, 38, 37 | 0 | 4 / none | 0.699-0.886 | 0.2299 | 15 / 15 | yes / no / yes | 1.1e-08 | 8.69 / 10.23 | 22.08 |
  | drjohnson | S2 | 230 (230) | 33 (33) | 58, 58, 57, 57 | 0 | 4 / none | 1.286-1.363 | 0.3326 | 15 / 15 | yes / no / yes | 3.8e-09 | 6.51 / 8.14 | 23.91 |
  | playroom | S2 | 196 (196) | 29 (29) | 49, 49, 49, 49 | 0 | 4 / none | 1.094-1.315 | 0.2971 | 15 / 15 | yes / no / yes | 3.0e-09 | 7.20 / 9.34 | 15.89 |
  | truck | S2 | 219 (219) | 32 (32) | 55, 55, 55, 54 | 0 | 4 / none | 0.599-0.703 | 0.1901 | 15 / 15 | yes / no / yes | 1.2e-09 | 6.08 / 7.60 | 14.88 |
  | kitchen | S2 | 244 (244) | 35 (35) | 61, 61, 61, 61 | 0 | 4 / none | 0.473-0.524 | 0.1925 | 15 / 15 | yes / no / yes | 3.0e-08 | 8.18 / 9.29 | 12.21 |
  | room | S2 | 272 (272) | 39 (39) | 68, 68, 68, 68 | 0 | 4 / none | 0.577-0.633 | 0.1908 | 15 / 15 | yes / no / yes | 3.9e-09 | 8.19 / 10.20 | 10.34 |
  | bonsai | S2 | 255 (255) | 37 (37) | 64, 64, 64, 63 | 0 | 4 / none | 0.448-0.545 | 0.1913 | 15 / 15 | yes / no / yes | 2.6e-08 | 7.56 / 8.31 | 8.57 |
  | train | S2 | 263 (263) | 38 (38) | 66, 66, 66, 65 | 0 | 4 / none | 0.825-0.881 | 0.2567 | 15 / 15 | yes / no / yes | 7.3e-09 | 4.39 / 5.62 | 7.24 |

  Every scene: exit 0, no `Traceback`, D_probe on fold 0 only, `call.iters` 15 and `len(reseeded_per_iteration)` 15 on
  every fold; drjohnson ran with its images on the CPU (`e6_scenes.START_DEVICE`), the others on the GPU. Peak reserved
  10.47 GB of the T4's 15.6; peak host 23.9 GB (drjohnson). D_f above 1 on drjohnson and playroom is possible by the
  statistic's form (a ratio of norms of a difference to a norm), not a fault. **Sessions:** both `setup.json` at commit
  `1d7ec069`, Tesla T4, wheel key `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5` restored in both (**S2 == S1**), C3DGS
  head `2a234af55fbe8b90c8829c1436ce80088c4b622b` and build ok in both; `session_s2.json`: `changed` empty (no counter
  re-run), `deferred` empty in both; S2 ran the nine in the declared order.
- **A log-only field bug, not fixed:** each fold's log line prints `ogc iters None` (all 40 lines) because
  `kaggle/drafts/r33_cv_ratio.py:406` reads `info.get('iters')` while `ogc_derived.gram_kmeans_ours` records the
  iterations under `info["call"]["iters"]`. The JSON records `call.iters` 15 and 15 reseed entries on every fold, so OGC
  ran 15 iterations everywhere and no data is affected. Not fixed: the file is in R33's identity list (Amendment 21 k).

### R33's declared analysis (2026-12-02): FINDINGS section 33, `check_s33.py`, CLAIMS E25-E26 (local, no push)

Amendment 21 as committed (`c697bcd6`), nothing added: the rule first, correlations only behind an informative rule.
Identity lists untouched before and after (R33 `1d7ec069`, E10 `7a72fded`). **No push** until Dace says.

- **Commits, in the declared order:** FINDINGS section 33 **alone** (`3ed43e3f`); then `bench/gn/check_s33.py` and its test
  (`663a8f87`); then CLAIMS E25-E26 (`abc4228e`). pytest 272 passed, 0 skipped.
- **The rule (Amendment 21 e), by the pinned `usefulness` and independently (they agree):**
  - **r_s: uninformative.** 10 scenes with a ratio; S_between (1.4826 x MAD) **0.112824** against 2 x median SE_s
    **0.112844** (median SE_s 0.056422; SD 0.1468, not used): short by **1.95e-05** (0.017% of the threshold). **No
    correlation of r_s is computed** (not with P1, P2, P_FT, E2's ratio or D_s).
  - **D_s: informative.** S_between 0.186816 against 0.050711 (median SE_s 0.025355).
- **f's read (D_s):** Spearman(D_s, P1) **-0.4061**, one-sided (negative) exact p **0.1237** (449,011 of 3,628,800),
  two-sided 0.2475; PCHIP the same (P1's ranks are the same). D_s with n_train -0.3818 (two-sided p 0.2788). Every D_s
  is at least 2.59 x its D_probe. Report only, no criterion, no verdict.
- **Per scene:** k_s = 4 everywhere (every gain_in > 0); r_s 0.5248 (drjohnson) to 0.9811 (truck), every r_s below 1;
  the full table is in section 33.
- **A slip, disclosed in section 33:** the checker's first draft gated Spearman(D_s, r_s) (one of f's reads) on D_s's
  rule alone and printed it once in this session. Amendment 21 e forbids any correlation of r_s when r_s is
  uninformative; the checker now gates it on both rules (the test checks the gate both ways), and the value is in no
  file and is not reported.
- **The appendix's generated checker table:** `paper/figs/appendix_tables.py` globs `bench/gn/check_s*.py`, so
  `663a8f87` also regenerated `paper/figs/out/app_checkers.csv` and `.tex` (one generated row: `check_s33.py`, section
  33, cited "no") and moved `test_paper_appendix_tables_recompute_every_cell`'s pin to (19, 23), as `check_s32`'s commit
  `f3885087` did. No paper prose changed.
- **What the outcome means, by the declarations' own stated readings only:**
  - **Amendment 21 g:** an uninformative R33 counts as flat: at training-level model fit OGC's Gram metric transfers
    about equally well across these scenes' views as far as R33 resolves, so what makes E2's ratio and P1 co-vary
    (section 32) is not shown to be metric transfer at fixed fit; what is left is the model's fit to unseen views and
    set membership. It does not mean R29's correlation is an artefact, that a model-unseen ratio would be flat, that P1
    differences are unpredictable, or that the metric transfers to test views.
  - **E9 (`kaggle/drafts/E9_DL3DV_DRAFT.md` v3/v4, and Amendment 21 a "R33 does not decide E9"):** R33 "can lower the
    planning value (if R33 is flat or uninformative) but should not raise it"; rho_s = 0.7 stays the sizing case
    unless Dace lowers it. R33 is not a predictor on E9's drawn scenes.
  - **R34 (`kaggle/drafts/R34_OGC_CVFLOOR_DRAFT.md`; HANDOFF ninth session, Part 4):** "if R33 is uninformative, R34's
    H34 (the floor helps more on low-ratio scenes) has no usable ratio and is re-thought, not run." R34 is not run as
    drafted.
- **Questions for Dace (mine, not findings):** (1) whether E9's planning value is lowered from 0.7 (the draft allows it,
  does not require it); (2) the r_s margin is 1.95e-05 and seeded C3DGS runs are not bit-reproducible on the GPU
  (section 15), so a rerun could land on either side: the registered outcome stands, but whether that fragility should
  be stated beyond section 33's "not settled" line (paper, E9's registration) is Dace's call; (3) D_s is informative and
  its rho with P1 is -0.41 (p 0.12): whether D_s has any role in E9 or a re-thought R34 is not addressed by any
  declaration; (4) the bundles were found at `F:\`, not `F:\kaggle_out\`.
- **Next action (Dace):** read section 33; decide (1)-(3); E10 S1 and S2 per the run sheet (not started); then a push
  window for `62845f16..` this checkpoint.

### R33 closed, R34 shelved, E9 draft v5 (2026-12-02, later; local, no push)

Dace's decisions: R33 ingest and analysis accepted; the checker slip handled correctly. **LOCAL COMMITS ONLY**: push
only when Dace separately says "push: no session running". Identity lists untouched before and after (R33 `1d7ec069`,
E10 `7a72fded`).

- **`15f77de2`, FINDINGS section 33's closing note (alone, dated 2026-12-02):** r_s stands as registered (uninformative;
  S_between 0.112824 against the threshold 0.112844, short by 1.95e-05). **No rerun of R33**: GPU runs are not
  bit-reproducible (section 15), so a rerun could fall on either side; the registered single run decides. **Reporting
  rule from now:** wherever R33 appears (FINDINGS, CLAIMS, the paper), the two numbers and that caveat, never
  "uninformative" alone; section 33's title and summary entry rewritten to that form (the appendix's generated title is
  the part before the dash, unchanged; `check_s33.py` 0 failures). **R34 shelved**; no D_s-based variant drafted (post
  hoc design). The paper does not mention R33.
- **`815a7106`, CLAIMS:** E25 and E26 take the reporting rule's form (E26's mention of r_s gains the numbers and the
  caveat; E25's limits the no-rerun decision).
- **`a4422d68`, E9 draft v5 (`kaggle/drafts/E9_DL3DV_DRAFT.md`, drafts only):**
  - **Rationale (1a):** R33's outcome as Amendment 21 g reads it, with the two numbers and the caveat: a training-views-
    only proxy is not usable; nothing against R29 or against the model-unseen v_s; R33's ratio has no role in E9.
  - **Power (3):** rho_s = 0.7 kept. The rho_s = 0.5 case explicit (`e9_spearman_power_draft.py --rho05`, its own seed
    20261202, Monte Carlo null over 2,000,000 orderings): power 0.494 at n = 12, 0.622 at 16, 0.724 at 20, 0.767 at 22,
    **0.803 at n = 24** (critical rho 0.3443): **n = 24 costs 115-181 session-h, 12-17 sessions, 3.8-6.0 weeks**.
  - **New declared secondary (2): D_s** (Amendment 21 f's statistic, unchanged) on each drawn scene's standard model,
    before any test-view row; **code: a later pin**, `r33_cv_ratio.py` as at `1d7ec069` plus a `--d_only` flag skipping
    OGC's VQ, the substitution and the renders (to build, with a diff test against `1d7ec069` allowing only the flag's
    lines and the dry run's D_f equal with and without it); R33's `usefulness` first; one-sided Spearman(D_s, P1) < 0,
    exact p; secondary only; dataset-confounded on R33's ten scenes (Deep Blending highest: drjohnson 1.3242, playroom
    1.1847).
  - **What D_s needs (checked):** more than a GN pass: Q_f comes from C3DGS's sensitivity pass and colour VQ on each
    fold's in-fold views; plus about 2.25 GN passes (`M_total`, each fold's `M_f`, D_probe's 25%). No OGC VQ, no render.
    **Cost: 0.4-0.6 session-h per drawn scene** (R33's measured compute without OGC's VQ, 0.34-0.41 h, renders included,
    so an upper bound; plus scene load 0.03-0.15 h), packed with the validation ratios.
  - **Recosted (v5 table, design B with D_s):** n = 8: 43-67 session-h (5-7 sessions); 10: 52-82 (5-8); 12: 61-96 (7-10);
    24: 115-181 (12-17). The v4 and v3 tables are kept and reproduce unchanged.
  - **Dace's item 6:** n (8-12 for rho_s = 0.7, or 24 for 0.5), and D_s's rule form (R33's at least 8 scenes, or v_s's
    n - 2).
- pytest 272 passed, 0 skipped at each commit.
- **Next action (Dace):** E9 item 6; E10 S1 and S2 per the run sheet (not started); a push window when Dace says
  "push: no session running" (`62845f16..` this checkpoint).

### Wrap-up before /clear (2026-12-03): state, E10's bundles, the next session's order, open review items on E9 v5

No code, data or E9 draft changed in this wrap-up; HANDOFF only. Identity lists untouched (R33 `1d7ec069`, E10
`7a72fded`).

- **State:** 10 local commits unpushed (`62845f16`..`bb6d11e3`), plus this entry's; **fork at `08989612`**. The push waits
  for Dace's "no Kaggle session running" (fast-forward after the ancestor check).
- **This conversation's commits (sessions 14-19, 2026-11-29 to 12-02), each detailed in its dated entry above:**
  `7a72fded` E10 smoke logging (the pin), `36aab445` E10 notebooks re-pinned, `1ab8ce49` E10 smoke checklist, `6608ab49`
  HANDOFF 14 (pushed `2dbc5a36..6608ab49`); `d81cf858` gated_commit scratch cleanup + 2 GB free check, `2176665e`
  HANDOFF 15; `2e575746` Kaggle run sheet, `ac10df33` R33 notebook guards (same pin), `7e332ed2` run sheet update,
  `08989612` HANDOFF 16-17 (pushed `6608ab49..08989612`); `62845f16` R33 bundles (data), `d43adec1` HANDOFF R33 ingest,
  `3ed43e3f` FINDINGS s33 (alone), `663a8f87` check_s33 + test, `abc4228e` CLAIMS E25-E26, `848451ee` HANDOFF, `15f77de2`
  s33 closing note (alone), `815a7106` CLAIMS reporting rule, `a4422d68` E9 v5 draft, `bb6d11e3` HANDOFF.
- **E10 ran (Dace's report).** Bundles, as Dace gave them, **not yet hash-verified on F: and not ingested**:
  - E10 S1 bundle: sha256 `4007ab9a44685853ce0320e05f8e9ff44331e81983e24e7786f4b11934caeeb1`;
  - E10 S2 bundle: sha256 `2e653c020ceca3dd0814de0863f13a48274e8f43b327460899872a9abaaf1ee2`, 553,981 bytes.
- **Flags from Dace's look at E10 (recorded, not yet checked by script):**
  - **drjohnson's R40 peaked at 15.35 of the T4's 15.64 GB reserved** (S1 only), well above the smoke checklist's
    10-11 GB projection (`kaggle/drafts/E10_SMOKE_CHECKLIST.md` section 4): it fit, with 0.29 GB to spare.
  - **The diagonal cell `e10_cc` does not reproduce C3DGS's own codewords** (same labels, different codewords), so P1's
    attribution to labels and rule comes **only from the 2 x 2 cell contrasts** (R39's BD_assign, BD_codeword and the
    interaction), not from comparing a cell with the literal `c3dgs` row.
- **Next session's work, in this order:**
  1. verify both E10 bundles' sha256 (stop on a mismatch or a missing file);
  2. the smoke checklist on S2 (as on S1's drjohnson);
  3. confirm OGC's seed is independent of `process_seed` (as in E5);
  4. ingest S1 and S2, data only, EOL-exact (`kaggle/gn_e10/S1/`, `S2/`); then move both zips to
     `F:\bundles_archive\`, re-hash them there and record each sha256 next to the ingest's (standing rule 12);
  5. the Amendment 22 checker: if none exists from before the data, commit its code **before** running it;
  6. FINDINGS section, **alone**;
  7. the checker's output (its commit);
  8. CLAIMS;
  9. HANDOFF;
  10. E9 v6 (the review items below);
  11. push (on Dace's "no Kaggle session running").
- **Review items on E9 v5 (Dace's push-back; corrected 2026-12-04).** Items 1-3 are design and integrity fixes that go
  into **E9 v6 regardless of E10's results**:
  1. **A new wrapper that imports the D_s function unchanged**, instead of a `--d_only` flag inside
     `kaggle/drafts/r33_cv_ratio.py` (an R33 identity-list file, pin `1d7ec069`).
  2. **State that the D_s test's sign (< 0) is pilot-derived** from R33's -0.41 (FINDINGS section 33).
  3. **The primary alone at 0.05 one-sided; D_s a secondary with an exact p; no Holm** (v5's "Holm's 0.025" left the
     primary's alpha unclear). **Withdrawn 2026-12-04** (premise error: Holm is across the two co-primaries, not D_s;
     v5's Holm design kept): see "E10 ingest and analysis (2026-12-04)".
  Also for v6, decided: **D_s's rule is at least n - 2 scenes with a value**, and the confound wording is
  **"between-dataset" only**. **Only n (lean 12) waits for E10's FINDINGS.**
- **Bundle zips are evidence, not scratch (standing rule 12, 2026-12-04):** the R33 zips are archived, not deleted:
  `F:\bundles_archive\r33_s1_bundle.zip` sha256 `22dfd26472288917b2a1f3472627648eb82c5853568601f180bc318009545e43`
  (36,246 bytes) and `F:\bundles_archive\r33_s2_bundle.zip` sha256
  `29f91f3ac84c6c016309dd6bfce2fa0643166412b1a01b7c8a35906b8541cf56` (285,227 bytes), re-hashed after the move: both equal
  the hashes recorded at ingest ("R33 ingest", `62845f16`; FINDINGS section 33's sources). **Scratch:** `F:\tmp_gate\`
  (this conversation's test and dry-run scratch, 7.3 MB) may be deleted; Claude Code's safety check refused the
  removal, so Dace deletes it.
- **Pushed 2026-12-04** (no Kaggle session running): `08989612..ccf65394`, then this correction.
- **Cold start, "Open":** E9 v6 takes items 1-3 (item 3 withdrawn 2026-12-04) and the n - 2 rule and wording regardless of E10; only n (lean 12) waits
  for E10's FINDINGS; the R40 memory margin (15.35 of 15.64 GB on drjohnson).

### E10 ingest and analysis (2026-12-04): bundles, check_s30's scope fix, FINDINGS section 34, CLAIMS E27-E29, E9 v5 item c withdrawn

Dace's merged E10 prompt (preamble A-E, items 1-9) and two later decisions (item c withdrawn; the check_s30 fix with its
audit). Local commits, nothing pushed yet (fork at `4568e333`); the push waits for Dace's "no Kaggle session running".
Identity lists untouched (R33 `1d7ec069`, E10 `7a72fded`).

- **This session's commits:** `5116ab8c` check_s30's scan scope frozen to the thirteen E0-E4q folders (alone, before
  the ingest); `a1a4cc21` E10 bundles, data only (S1, S2, `manifest.json`); `bf693278` `bench/gn/e10.py` (Amendment 22's
  declared analysis) and `bench/gn/e10_mechanics.py` (the smoke checklist scripted), with two tests, committed before
  their first run; `abf92ef1` FINDINGS section 34, alone; `57e1844b` the two tools' output (`kaggle/gn_e10/analysis/`);
  `c0e4dd6c` CLAIMS E27-E29; `63f8f9b2` this entry; `81824242` E9 v6 (items a, b, d, e, f and Primary 1's power
  range; v5's Holm design kept); the wrap-up commit after it (the commit list, the top summary's next action).
- **Session rules Dace set (preamble A-E, 2026-12-04):** the push covers this session's commits only, after the ancestor
  check and Dace's answer that no Kaggle session runs; nothing on F: is deleted by Claude, only listed (the list below);
  after the 02:07 failure, any further gate failure this session meant stop and report (none occurred: every later
  gate passed, 273 then 275 tests).
- **Bundles:** `F:\E10_bundle_S1.zip` (found by its hash, the only match among the zips under F:) sha256
  `4007ab9a44685853ce0320e05f8e9ff44331e81983e24e7786f4b11934caeeb1`, 393,206 bytes, 18 files; `F:\E10_bundle_S2.zip`
  sha256 `2e653c020ceca3dd0814de0863f13a48274e8f43b327460899872a9abaaf1ee2`, 553,981 bytes, 22 files: both equal Dace's.
  Ingested byte-exact (every blob equal to its zip entry, checked before each gate). **Archived (standing rule 12):**
  `F:\bundles_archive\E10_bundle_S1.zip` sha256 `4007ab9a44685853ce0320e05f8e9ff44331e81983e24e7786f4b11934caeeb1` and
  `F:\bundles_archive\E10_bundle_S2.zip` sha256 `2e653c020ceca3dd0814de0863f13a48274e8f43b327460899872a9abaaf1ee2`,
  re-hashed after the move: both equal the ingest's.
- **Mechanics before the ingest (item 2):** every smoke-checklist item scripted on both extracted bundles; every claim
  Dace listed confirmed, none refuted: the pins (gsplat `7a72fded`, C3DGS `2a234af5`, OGC `49ccae72` / tree `9feebced`,
  source url), 4/4 processes settled per scene with no OOM, cut or deviation, 25/25 rows ok, exit 0 everywhere; S2's test
  views 35/39/37/30 = ceil(n / 8) (kitchen, room, bonsai, counter); R40's overlap 0, probe-views 64 x n_train, model
  unchanged, blocks finite and nonzero; the sanity verdict ok in all 16 S2 processes, max d_rel 0.030067 (oo against
  `ogc_gram`) and 0.088803 (cc against `c3dgs`); `labels_survived` and `codebook_int8` empty on every row in S1 and S2
  alike (filled for fine-tuned rows only, `kaggle/e4p_hooks.py:471`); the "(17 d)" messages from E5's summary code
  (`kaggle/gn_e10_scene.py:792-793`, `bench/gn/e5.py:329-330`); no e-mail address, no OGC file. Two precisions: Dace's
  "peak reserved max 10.08 GB (kitchen)" holds for R40's peak; S2's C3DGS runs reserved up to 10.70 GB (room). The C3DGS
  build's first `diff-gaussian-rasterization` step returned 1, then the declared `<cstdint>` retry built it (Amendment
  13 b). FINDINGS section 34 quotes these from `e10_mechanics.py`'s committed output.
- **OGC's seed (item 3, FINDINGS section 34):** independent of the process seed, as in E5: `OGC_CALL` passes no seed
  (`bench/gn/e4p.py:55`), so OGC's `gram_kmeans` runs at its default seed 0 with its own generator (OGC's `vq.py:17`,
  `:21`, draws at `:33`, `:36`; reseeding a deterministic top-k, `:83`); the process seed (`kaggle/gn_e10_scene.py:564`)
  seeds C3DGS's global generators (`kaggle/e3q_c3dgs_run.py:287`). The records agree: OGC's side equal across the j = 0
  seed pair on all seven scenes, C3DGS's side not. Amendment 22 averages no BD over the pair (BDs are seed-0 curves; the
  pair gives only each contrast's j = 0 SE_noise), but that SE_noise holds no OGC colour-VQ seed variation on
  OGC-label contrasts, and E5's P1 SE_noise has the same structure. Reported, not changed (CLAIMS E29).
- **The 02:07 gate failure (Dace's gate accounting):** the ingest's first gate run, 2026-12-04 02:07
  (`F:/pytest_logs/gate_20261204_020741_e10_ingest.log`, scratch `F:/pytest_tmp/e10_ingest_20261204_020741`, kept by
  `gated_commit.py` as the one failed run), failed `test_section_30_scene_selection`: `bench/gn/check_s30.py:86` globbed
  `kaggle/gn_e[0-4]*`, which also matched `kaggle/gn_e10`, so E10's drjohnson and playroom CSVs tripped section 30's
  "no Deep Blending CSV in E0-E4q". Deterministic, diagnosed and fixed (`5116ab8c`), so not a flake retry; no retry was
  made. That failed gate also removed the older failed run `s20_wrapup_fix_20261204_005654`, as `gated_commit.py` does;
  its copy (below) survives. No flake retry was used this session.
- **The audit before the fix (Dace's step 2):** (1) **identity lists:** `check_s30.py` and `test_gn.py` are on neither
  (R33: Amendment 21 k, `kaggle/PREREG_GN.md:4761-4763`; E10: this file's list in the Thirteenth session's entry, anchored at `7a72fded` in the
  Fourteenth's, and the checklist's section 7), nor in either pin's import closure (55 files at `7a72fded`, 36 at `1d7ec069`, by a static
  scan). (2a) **static table**, 328 rows (every glob/iglob/rglob/os.walk/listdir/scandir/fnmatch/Path.glob/iterdir call,
  and every regex/startswith/endswith line touching gn_e, gn5_, gn_ or kaggle, in bench/, kaggle/, paper/, tests/): only
  `check_s30.py:86` could match `kaggle/gn_e10/**`; the regression test reaches dummy gn_e10/gn_e11 folders on its tmp
  fixture on purpose; everything else is a fixed folder, a command-line root, Kaggle-side code or a tmp root. Table:
  `audits/e10_ingest_20261204/E10_ingest_audit_table.md`, with its records in `audit_records/` (`35be98b8`). (2b) **run twice:** every checker and
  number generator (check_s11-s33, e5_verdict, e6 a and b, e7, bd_sensitivity, the eight estimate scripts, four
  drafts generators, the paper's figure and table scripts, appendix_tables, check_figs, check_tex; 51 runs), in two
  worktrees at `4568e333` with the fixed check_s30, without and with the ingest staged: every exit code, stdout,
  stderr, `--out` file and all 1,846 worktree files byte-identical. So E5's P1 and P2 (e5_verdict, check_s19), E6's
  P_FT (e6 b, check_s21), E7 (e7, check_s26) and R29 (check_s32) are unchanged. Hooks on every discovery call: three call
  sites returned the name `kaggle/gn_e10`, all `import torch` lines, where torch's `_pytree.py:182` calls
  `importlib.metadata.version("optree")`, which lists every `sys.path` folder (kaggle/ is on it) for `*.dist-info`; the
  name is listed, never opened. Not repository code; reported to Dace with the outcome.
- **The fix (`5116ab8c`):** `E0_E4Q_DIRS`, the thirteen folders `git ls-tree -d dd997723 kaggle/` lists (dd997723 added
  the checker), with the comment "frozen scope: E0-E4q as of dd997723", each asserted to exist; non-semantic on the
  pre-E10 tree (the checker's output, `gnvq_scenes()`'s return and the 506 scanned files byte-identical, old code against
  new); regression test `test_check_s30_scan_scope_frozen_to_e0_e4q`.
- **E10's analysis (FINDINGS section 34, `abf92ef1`; CLAIMS E27-E29):** no Amendment 22 checker predated the data, so
  `bench/gn/e10.py` was written from Amendment 22 e, f and note 1, committed (`bf693278`) before its first run, and not
  edited after; inputs by explicit path only, with asserts (experiment E10, gsplat `7a72fded` on every row, env and meta
  session). One interpretation stated in the file: the residual row's "carries" is read as the interaction's (the
  interval wholly outside +-0.07 dB), its one-sided reading beside. **R39:** Amendment 22 e's table row 4, labels and
  rule co-adapted (interaction +0.2683 dB, 90% CI [+0.1870, +0.3497], 7 of 7; registered fit and PCHIP alike); OGC's
  labels under C3DGS's rule +0.0255 dB, OGC's rule on C3DGS's labels +0.0526 dB, against P1* +0.3465 dB; the literal-row
  residual does not carry. **R40:** both drop rules drop (mean g 0.1348 dB against 0.26 for B and 0.2034 for C; the
  fixed 1e-3 ridge and the probe-consistent reading agree). The output reproduces byte for byte on a second run.
- **Memory (FINDINGS section 34):** R40's reserved peak on drjohnson 15.35 of the T4's 15.64 GB (S1 only), above the
  checklist's 14 GB bound and its 10-11 GB projection; playroom 13.88 and truck 12.75 GB also above the projection; S2's
  peak 10.08 GB (kitchen). A scene as large as drjohnson needs lighter accumulators before another R40-style pass.
- **E9 v5 review items, correction of `4568e333`:** **item c withdrawn 2026-12-04 (premise error: Holm is across the two
  co-primaries, not D_s); v5 Holm design kept.** Items a, b, d, e, f stand and go into E9 v6 (the next commit). Primary
  1's power at n = 12 is given in v6 as a range, one-sided alpha 0.025 (Holm's first step) to 0.05 (when Primary 2
  rejects first): rho_s 0.7: 0.703 to 0.814; rho_s 0.5: 0.352 to 0.492. The 0.025 figures came from the existing
  `kaggle/drafts/e9_spearman_power_draft.py` in its default mode, file unchanged, with `ALPHA` 0.025 and a new seed
  `default_rng(20261204)` declared before the run and set from a one-line driver (the command is in v6); the 0.05
  figures are v5's (seed 20261125).
- **The flake folder (preamble D):** before any gate this session, `F:\pytest_tmp\s20_wrapup_fix_20261204_005654\` was
  copied to `F:\pytest_tmp\flake_e3r_20261204\` (3,032 files, contents identical; the copy turned one symlink fixture,
  `test_gated_commit_scratch_clea0/scratch/link_20250101_000000`, into a folder with the same contents). Its name is not
  a run id, so `gated_commit.py` never removes it. Not diagnosed (Dace: preserve only).
- **Events:** C: filled to 0 MB mid-session (not by this session: its temp files were about 27 MB); Dace freed it.
- **Open:** n for E9 (lean 12), Dace decides after reading section 34 (pre-stated: at n = 12 a null cannot separate
  rho_s 0.5 from 0); whether CLAIMS group A's common limits take a line on E29 (E5's P1 SE_noise holds no OGC colour-VQ
  seed variation); the R40 memory margin for any further pass; the push (on "no Kaggle session running"). **Update
  (2026-12-04, after the push):** pushed; E29's lines decided (a group A line and per-claim lines, after a
  classification); n at Dace's next prompt: see "Wrap-up after the push (2026-12-04)".
- **For Dace to delete (nothing on F: deleted this session; all of these are this session's):** `F:\tmp_ziplist.txt`
  and `F:\gc_e10_ingest.out` (stray scratch); `F:\e10_ingest_scratch\` (the extracted bundles, two copies of the
  committed output, a hook test folder, the empty `aside\`, and the audit table with its records, **both committed as
  `audits/e10_ingest_20261204/` (`35be98b8`), so the folder can go**);
  `F:\e10_audit\A` and `F:\e10_audit\B` (git worktrees: `git worktree remove --force F:/e10_audit/A`, the same for B,
  then `git worktree prune`); `F:\pytest_tmp\s30fix_probe` and `F:\pytest_tmp\e10code_probe` (targeted pytest runs);
  `F:\pytest_tmp\e10_ingest_20261204_020741` (the 02:07 failed gate's scratch; `gated_commit.py` removes it at the next
  failed gate). Keep `F:\pytest_tmp\flake_e3r_20261204\`. `F:\tmp_gate\` from 2026-12-03 is still Dace's to delete.

### Wrap-up after the push (2026-12-04): pushed through `8bae0443`; Dace's review of section 34, open for the next session

Incremental to `8bae0443`. No code, data, FINDINGS, CLAIMS or E9 draft changed; this entry and its pointers are the only
change.

- **Pushed:** `4568e333..8bae0443` (the nine commits listed in "E10 ingest and analysis (2026-12-04)") to the fork's
  `bench/gn-vq`, fast-forward only, after the ancestor check, on Dace's "No Kaggle session is running"; the fork's head
  read back as `8bae0443`. This entry's commit follows, pushed the same way (check: `git ls-remote fork bench/gn-vq`).
- **Dace's review of FINDINGS section 34 (2026-12-04), open for the next session.** Recorded qualitatively, with no
  value from Dace's readings; by standing rule 8 each item is confirmed before it goes into FINDINGS, CLAIMS or the
  paper.
  1. **E29's scope.** Classify each claim's error term as within-scene seed pair, between-scene, or mixed. Dace expects
     the exposure where effects sit near the noise (E6 part (b)'s P_FT, E7's equivalence margin, the development-scene
     numbers), not in E5's P1 or E10's interaction: to be checked claim by claim, not assumed. Then, in CLAIMS, a line
     in group A's common limits and per-claim lines, and a `paper/QUOTES.md` row for OGC's default-seed code fact
     (`gram_kmeans`'s default `seed=0`, OGC's `vq.py:17` at `49ccae72`) before any paper mention (standing rule 6). A
     seed check (OGC's colour VQ at other seeds): a cost estimate only; Dace decides whether it runs. Starting points:
     the rows that cite SE_noise (by grep: A1, A2, B1, B3, D5, E27, E29, F1, F5) and section 25's SE-convention caveat
     (A1, A2, B1, F1, F5, as CLAIMS' header records).
  2. **A dated note to section 34, committed alone (standing rule 1):** (a) the residual row's reading (its "carries"
     read two-sided, as for the interaction; `bench/gn/e10.py`'s docstring) was fixed after the bundles were extracted
     and before any computation; (b) the residual row under the alternative levels and sidedness, from the committed
     output (`kaggle/gn_e10/analysis/`); (c) the scope of "co-adapted": a swap without re-fit, at fixed points, with
     the claims the 2 x 2 supports set apart from those it does not; (d) E10's intervals carry E29. **Checked against
     this session's record:** for (a), `e10.py` with the reading was written after the mechanics checks on the
     extracted bundles and committed (`bf693278`) before its first run, and no cell contrast existed before that run:
     on all seven scenes the job's summaries hold only E5's pairs, of which P1 (`ogc_gram` against `c3dgs`) alone has
     a value, and the log tails print no BD. What could be seen before it, for the note to list: the mechanics records,
     R40's records (the smoke checklist expects g, f and rho to be seen), the summaries' P1 lines, and one R40 record's
     xyz half-step shares (room), printed while that record's layout was checked. For (d): R39's 90% intervals are
     between-scene t-intervals over the scenes' seed-0 values and do not use SE_noise, which is printed beside them; the
     note should say exactly how E29 bears on them.
  3. **The audit table enters the repository before the scratch folder is deleted (cold start): done 2026-12-04.**
     The table and its supporting records (the scripts that made the table and ran the comparison, the static scan, the
     comparison report, the hook record, the two runs' summaries, the import-closure lists), committed together on
     Dace's call, are in `audits/e10_ingest_20261204/` (`35be98b8`, with a README; stored byte for byte under
     `.gitattributes`' `audits/** -text`, `0eebf1e3`); every reference to their F: path now points there.
  4. **E9 v7:** n per Dace's next prompt (lean 12). Memory: the R40 projection was exceeded on all three S1 scenes
     (confirmed: the smoke checklist projected drjohnson's peak and expected playroom's and truck's to be lower; all
     three peaked above it, section 34), so v7 sizes from R33's measured peaks (each fold's `peak` record, CUDA reserved
     and host RSS, in the per-scene JSONs under `kaggle/gn_r33/S1/` and `S2/`) instead of a projection, plus a memory
     probe on the largest drawn scene. v6's section 5 still sizes the T4 from E9_FEASIBILITY's fitted model.
  5. **Scratch:** deletions are Dace's; the list in "E10 ingest and analysis (2026-12-04)" stands, and
     `F:\e10_ingest_scratch\` no longer waits (item 3 done). Keep `F:\pytest_tmp\flake_e3r_20261204\`.
- **Cold start:** `bench/gn-vq`, local and fork equal at this entry's commit once it is pushed; E10 analysed and written
  up (section 34, CLAIMS E27-E29), E9 at v6; item 3 done (`35be98b8`); then items 1 and 2 (each note alone, before
  what it governs) and E9 v7 at Dace's prompt. Standing rules most in play: 1, 3, 6, 8, 11 and 13.
- **Closed 2026-12-04 (later):** item 1 `76b22016`, item 2 `e61bf4b1`, item 3 `35be98b8`, item 4 `ac6448b9`, item 5 (the list in
  the next entry); see "Section 34 review, E29 and E9 v7 (2026-12-04, later)".

### Section 34 review, E29 and E9 v7 (2026-12-04, later): Dace's five review items closed

Dace's prompt "Section 34 review + E29 + E9 v7" (steps 1-7). Started from fork == local == `dd46f179`. Identity lists
untouched (R33 `1d7ec069`, E10 `7a72fded`); no OGC file committed; no value from Dace's readings entered a document
unconfirmed (the note's statement in a is recorded as Dace's, as given).

- **This session's commits:** `0eebf1e3` `.gitattributes` `audits/** -text` (alone, before the records: six of the
  fifteen record files hold CRLF as written on Windows); `35be98b8` the audit table and its records with a README
  (`audits/e10_ingest_20261204/`); `723df00f` HANDOFF's references repointed (alone); `e61bf4b1` FINDINGS section 34's
  dated note (alone, no new value); `76b22016` CLAIMS' E29 lines and the QUOTES row; `ac6448b9` E9 draft v7; this entry.
  Every gate passed on its first run (275 tests each); no retry was used.
- **Item 3, the audit records (closed, `35be98b8`):** the table and `audit_records/` (14 files) committed together,
  every blob equal to its source file's bytes, plus a README (records of the completed audit; the scripts ran before
  `5116ab8c`; not checkers, not maintained). **The path, `audits/e10_ingest_20261204/`, was checked against all 328
  sites of the static scan** by resolving each site's root: the 250 discovery calls list fixed folders under bench/,
  kaggle/, paper/, tests/ or gsplat/, command-line folders (defaults under kaggle/gn_e5, gn_e6, gn_e7), tmp or test
  roots, the gate's scratch root, OGC clones or stand-ins, or Kaggle runtime paths; none lists the repository root or
  above it, and no statement names any part of the new path; the 78 name filters see only names from those listings,
  CSV and JSON fields or code strings; the three git listings are scoped to kaggle/gn_e7, kaggle/ at dd997723 and
  paper/. Not among the 328: torch's `importlib.metadata` lookup lists sys.path folders by name only. **pytest:** the
  gate collects `bench/gn/test_gn.py` only, `pytest.ini`'s testpaths is tests, and the folder has no test_*.py,
  *_test.py or conftest.py: no exclusion was needed. **Content:** no e-mail address, no Kaggle credential, token or key,
  no OGC source line (4,673 lines of OGC's checkout at `49ccae72` of at least 25 characters, searched verbatim: none;
  at 12 characters only generic Python lines); one "@", a decorator. **`F:\e10_ingest_scratch\` is safe to delete.**
  The audit worktrees `F:\e10_audit\A` and `B` were already gone (Dace); the earlier session's scratchpad
  (`C:\Users\Dace\AppData\Local\Temp\claude\s\680029319314\scratchpad\audit_runs`) still exists and is not needed.
- **Item 2, the dated note (closed, `e61bf4b1`):** what could be seen before `e10.py` first ran (checked on the bundles: the
  summaries hold only E5's pairs, P1 alone valued; no log tail prints a BD; each log tail prints its scene's R40 line),
  with Dace's statement recorded as given; the residual row under each level and side (carries under none; row 4 rests
  on the interaction); R40's choices against Amendment 22 (one undeclared: which probe-consistent reading enters note
  1 b's check; all nine readings drop both ideas); the scope of "co-adapted" (confirmed before it entered FINDINGS:
  matched label-rule pairs beat crossed ones by construction, so a positive interaction is partly expected); E29 and
  R39 (between-scene intervals, not biased; per-scene values and counts conditional on OGC's seed 0).
- **Item 1, E29's scope (closed, `76b22016`):** every claim with a noise, interval or count criterion classified; the
  table is in this session's report and its result is in CLAIMS: within-scene seed-pair noise (E5's criterion 3, E6's
  P_FT criterion 3 and leave-one-out, E7's `SE`, `SE_BD`, the replicate's SE, R33's `SE_s` as the mixed case) lacks
  OGC's colour-VQ seed variation and so is anti-conservative by an unmeasured amount; statistics across scenes (A3, A4,
  A5's intervals, F5's SD, E7's scene-spread SE, R39's intervals, E9's primaries) carry one OGC draw per scene and are
  not biased; counts and per-scene values are conditional on OGC's seed 0, and no count criterion uses `SE_noise`.
  Margins (existing output): E5 P1 109.83 and P2 1117.42 x `SE_noise` against 2 (77.66 and 790.14 corrected); **E6
  P_FT 4.88 (3.45 corrected), the nearest gate, with its count at one scene of slack** (kitchen 0.012493186, truck
  0.017281080); F5's leave-one-out down to 3.88 (2.75); E7's TOST m 8.975 against 2.365 and 5.529 against 1.895
  (`SE_BD`: 4.755 against 2.365, 3.855 against 1.895); Delta_refit's "not superior" rests on its count alone (3 of 7, 5
  needed), conditional on OGC's seed 0. QUOTES row `pietroszek2026ogccode` (`vq.py:17`, `:21` at `49ccae72`). E27 and
  E28 checked against the note: E27 gains the note's scope and E29 line, E28 its one undeclared choice; no other
  overreach found.
- **The non-default-seed search (report only):** every OGC VQ call record in the committed bundles (JSON under
  kaggle/gn_*: E4p 6, E4q 12, E5p 16, E5 240, E6 140, E7 225, E10 28, R33 40; carried copies counted each time)
  records seed 0, released and derived code alike; none lacks the field; no CSV has an OGC seed column. Our code's
  calls pass no seed (`bench/gn/e4p.py:55`, `ogc_derived.gram_kmeans_ours`), and so do OGC's own scripts.
- **The seed check's cost (estimate only, no declaration):** OGC's colour VQ at seeds 1-4, j = 0, geometry fixed,
  the seven gate scenes, costed from E10's recorded j = 0, seed 0 processes (one process per scene, six rows: c3dgs
  and ogc_gram at seeds 0-4): per scene setup 281-490 s + the process 751-913 s + four OGC VQ calls at 27.0-89.7 s +
  six rows' post-processing at 42.3-66.3 s each = 1,567-2,033 s; **seven scenes 3.45 h of jobs** plus about 7 min of
  session setup (E10's: OGC preflight, restore, install, C3DGS build): one session. It reads the unfine-tuned rows only;
  P_FT's exposure would need each seed's row fine-tuned (E6's j = 0 processes took 1,251-2,180 s against E10's
  751-913 s). Dace decides whether it runs.
- **Item 4, E9 v7 (closed, `ac6448b9`):** n = 12 (Dace's decision); memory sized from R33's measured peaks (5.62-10.47 GB
  reserved, 4.39-8.69 GB allocated, host 7.24-23.91 GB, at 1.03-3.78 M splats) with a memory probe on the largest drawn
  scene before the first full session, no projection deciding; one line: E9's primaries are between-scene, so E29 does
  not bias them.
- **Item 5, scratch (Dace's to delete; nothing on F: deleted this session):** `F:\e10_ingest_scratch\` (safe now);
  `F:\pytest_tmp\precheck_d_20261204\` and `F:\pytest_tmp\precheck_e_20261204\` (this session's targeted pre-checks).
  Earlier items stand (`F:\tmp_ziplist.txt`, `F:\gc_e10_ingest.out`, the probes, `F:\tmp_gate\`); keep
  `F:\pytest_tmp\flake_e3r_20261204\`.
- **Open:** whether the OGC-seed check runs (Dace, after reading the classification's margins and the cost above).
- **Pushed:** `dd46f179..7835377a` to the fork's `bench/gn-vq`, fast-forward, after the ancestor check (`dd46f179` an
  ancestor of HEAD), on Dace's "No Kaggle session is running"; the fork's head read back as `7835377a`. This wrap-up's
  commit follows, pushed the same way (check: `git ls-remote fork bench/gn-vq`).
- **Wrap-up checks (2026-12-04):** every gate collected 275 tests, 0 skipped, from `dd46f179` through `7835377a`, so
  `35be98b8` changed no count: pytest collected nothing from `audits/`. The scratch folder against HEAD (sha256 of each
  file against `git show HEAD:<path>`): all 15 files of the table and `audit_records/` equal their committed blobs; of
  the rest, 48 files (the extracted bundles and the two copies of the analysis output) equal committed blobs and two
  2-byte hook-test stand-ins (`hooktest/kaggle/gn_e10_scene.py`, `hooktest/kaggle/gn_e10/S1/a.csv`) have no
  counterpart and hold nothing; the three references to the records (the top summary, "E10 ingest and analysis
  (2026-12-04)" and the wrap-up's item 3) point at `audits/e10_ingest_20261204/`. **`F:\e10_ingest_scratch\` is safe to
  delete** (Dace's to do).

### Follow-up steps 1-4b, stopped at 4c (2026-12-04/05): memory notes, the escape-byte repair, the SE question, E29's break-even

Dace's prompt "Follow-up, steps 1-8" with its preamble A-C (2026-12-04). Started from fork == local == `100195fb`; no GPU,
no Kaggle. The session ended mid-gate on 2026-12-04 (Dace: "Try again") and the PC crashed mid-gate on 2026-12-05
(rebooted 13:01); both times the work resumed from the repository's state. Identity lists untouched (R33 `1d7ec069`, E10
`7a72fded`); no OGC file committed; no value from Dace's readings entered a document.

- **This session's commits:** `1bf9a326` HANDOFF's escape-byte repair (alone, "no content change"); `b3ba1253` FINDINGS
  section 35's declaration (alone, before any value was computed); `3fead0be` `bench/gn/e29_breakeven.py` and its
  synthetic-input test (before its first run; pytest 276); `774b9f19` its output, `kaggle/e29_breakeven/`, data only
  (`e29_breakeven.json` sha256 `284dd551...6f2dba`, `e29_breakeven.md` `c669c6d9...e839cc`; a second run gave both byte
  for byte); this entry. **Pushed** `100195fb..774b9f19` (fast-forward, after the ancestor check, on Dace's "No Kaggle
  session is running"; the fork's head read back as `774b9f19`); this entry's commit follows the same way.
- **State: steps 1-4b are done; work stopped at 4c** (the fine-tuned proxy, below). Steps 4c-8 of that prompt were not
  done; the next session's prompt replaces them.
- **Step 1, memory notes (outside the repository):** they hold no state any more, only pointers to the two lines of work
  (`bench/gn-vq` with this file; `bench/tilequant` with its own `kaggle/HANDOFF.md`) and durable paths and tool quirks.
- **Step 2, control bytes:** a read-only scan of every committed text blob at HEAD (1,854, and the 4 blobs only on
  `bench/tilequant`) found escape damage only at this file's lines 6714-6715 (`F:\tmp_dl\r24_r25_wip\` and
  `F:\tmp_dl\{mipnerf360,tnt,db}`, stored with a TAB for `\t` and a CR for `\r`), repaired in `1bf9a326`: `git ls-files
  --eol` read `i/-text w/-text`, now `i/lf w/lf`, and no lone CR or TAB remains. No byte 0x07, 0x08, 0x0B or 0x0C
  anywhere; the drive-letter-at-line-end matches are prose or Python syntax; the TABs in `audits/`'s `static_audit.tsv`
  are its column separators; no bundle file matched. Nothing is left to fix elsewhere.
- **Step 3, the sqrt(2) question (analysis only, nothing committed):** `SD_pool` is a per-measurement SD (`v_s` of two
  values is d^2/2), and every estimator (E5's P1 and P2, E6's P_FT and its leave-one-out cases, E7's primaries) averages
  one seed-0 BD per scene, so the matching standard error is `SD_pool` / sqrt(n); E5's and E6's registered `SD_pool` /
  sqrt(2 n) (`bench/gn/e5.py:296`; `kaggle/PREREG_GN.md:2631`, `:3538`) does not match its estimator, as Amendment 20 b
  and f (`:3945-3950`, `:4051-4053`) and FINDINGS section 25 already record. Every criterion 3 holds under both. The
  paper's sqrt(2) consistency is on Dace's next step list.
- **Step 4, E29's break-even (FINDINGS section 35; post hoc, report only):** at sigma_O = 0 every registered value it uses
  reproduced. Break-even sigma_O* in dB (registered / sqrt(n) form): E5's P1 0.6656 / 0.4706 and P2 0.2479 / 0.1753;
  E6's P_FT 0.0725 / 0.0458; E6's leave-one-out cases 0.0480-0.0804 / 0.0278-0.0516 (counter out the lowest); E7's tests
  of record 0.0440, robustness reading 0.0423, exploratory sensitivity 0.0416, replicate reading 0.0405 (Δ_refit's
  superiority criterion 3 alone 0.0082, which cannot change its outcome). The proxy (the C3DGS row's j = 0 pair variance
  minus the OGC row's): unfine-tuned 0.0152 dB pooled over E5 and E10 (0.0180 and 0.0119 apart, positive on all 14 scene
  pairs); **fine-tuned (E6 part (b)) proxy^2 -6.927e-04**, non-positive on bonsai, counter, room and playroom (the OGC
  fine-tuned row varies more across the seed pair than C3DGS's), so every fine-tuned decision met the rule's 2 x proxy as
  0, and every declared reading gave "no run, disclosure only".
- **Dace's 4c decision (2026-12-05): B.** The 2 x proxy rule is not applicable to the fine-tuned decisions (fine-tuned
  proxy^2 < 0); a fine-tuned OGC-seed check gets drafted, not registered and not run. The next session's prompt carries
  the full step list: section 35's note alone -> CLAIMS -> the draft -> wording -> the paper's sqrt(2) consistency -> E9
  section 7 item 4 closed -> read-only diagnostics -> HANDOFF -> push.
- **Two gate interruptions; neither counts as a deterministic failure (Dace):**
  - `1bf9a326`'s first gate (started 2026-12-04 19:36:39; log
    `F:\pytest_logs\gate_20261204_193639_handoff_escape_repair.log`; scratch
    `F:\pytest_tmp\handoff_escape_repair_20261204_193639\`, kept): it stopped after 106 tests, recording
    `test_e3q_wrapper_installs_the_chunked_linalg` as failed (its wrapper subprocess wrote no record, and the stand-in
    `compress.py` no `out.pt`); the log has no summary or `exit:` line, the junit ends with an empty test case, and
    `gated_commit.py` printed no refusal and wrote no `GATE_FAILED` marker. The test then passed alone (14.17 s,
    `F:\pytest_tmp\diag_e3q_wrapper_20261205\`), and standing rule 13's one retry passed (275 tests,
    `gate_20261205_010011_handoff_escape_repair_retry.log`).
  - `774b9f19`'s first gate (started 2026-12-05 01:25:51; log `F:\pytest_logs\gate_20261205_012551_e29_output.log`;
    scratch `F:\pytest_tmp\e29_output_20261205_012551\`, kept): 142 passes, then the PC crashed; no junit and no failure
    recorded; the next test in order was `test_paper_figs_recheck_from_the_repo`. The rerun passed (276 tests,
    `gate_20261205_131600_e29_output_rerun.log`).
- **To check next session, read-only: suspected memory starvation.** Two subprocess deaths with no output
  (`test_e3r_hooks_observe_record` on 2026-12-04, standing rule 13's case, and
  `test_e3q_wrapper_installs_the_chunked_linalg` above), plus the crash; C: had 5.2 GB and F: 3.8 GB free, and after the
  reboot 4.8 GB of 15.9 GB RAM was free. A hypothesis, not a finding. **Until the cause is known, run nothing heavy
  alongside a gate.**
- **Open, Dace's:** whether to register and run the seed check; E9 section 7 items 1-3.
- **Scratch (nothing on F: deleted by Claude):** `F:\pytest_tmp\` holds 529 MB: `pytest-of-Dace\` 338 MB,
  `flake_e3r_20261204\` 157 MB (keep), this session's two interrupted gates' folders (keep until the diagnostics are
  read), and for Dace to delete `diag_e3q_wrapper_20261205\`, `precheck_s35decl_20261205\` with its `.log`,
  `precheck_e29_test_20261205\`, `e29_rerun_20261205\` and `e29_run_20261205.txt`; also 135 `tmp*` folders (186 KB in
  all) left by tests' temp files since 2026-11-24, since the gate points `TMP` there and `gated_commit.py` removes only
  its basetemp.

### Follow-up steps 1-8 after 4c: section 35's note, results block and checker, CLAIMS, the seed-check draft, wording, sqrt(2), E9 item 4, diagnostics (2026-12-05)

Dace's prompt (4c decision B and steps 1-8), then option 1 after step 2's first gate failed (the results block, with
conditions a-d, the CLAIMS commit again, a report-only audit, the draft's two cost variants). Started from fork == local
== `2b32df7b`; no GPU, no Kaggle. Identity lists untouched (R33 `1d7ec069`, E10 `7a72fded`); no OGC file committed; every
value in a document comes from committed output or FINDINGS.

- **Dace's 4c decision (2026-12-05), as recorded in FINDINGS section 35's dated note:** the declared 2 x proxy rule needs
  a positive fine-tuned proxy; with the pooled fine-tuned proxy^2 at -6.927e-04 (negative on 4 of 7 scenes) it has no
  input, so for E6's P_FT, its leave-one-out cases and E7's four decisions it reads **"rule not applicable"**, not "no
  run"; on E5's decisions it applied as declared, **"not below"**; substituting the unfine-tuned proxy was not declared
  and decides nothing; OGC's fine-tuned row varies about 0.035 dB per process with its colour-VQ seed fixed, the same
  order as the fine-tuned break-evens, so sigma_O on fine-tuned rows is undetermined, not small. Whether a fine-tuned
  OGC-seed check runs is a separate, openly post hoc decision: drafted, not registered, not run.
- **This session's commits, in order:** `d876010f` FINDINGS section 35's dated note (alone); `b8bf45c3` section 35's
  results block (alone, before its checker, as section 33's `3ed43e3f` then `663a8f87`): written by `render()` from
  `kaggle/e29_breakeven/e29_breakeven.json` at the output's printed precision, no value typed by hand (break-evens per
  decision and form, the rule's reading per decision, Δ_refit's flip point 0.008165252 dB, the proxies with each
  proxy^2's sign, the count distances, the output's readings); `9bdb9023` `bench/gn/check_s35.py` and its test (the
  block equals `render()`, every number in it is in `e29_breakeven.md` or derived or a section label, both output files
  at their sha256, the readings; 452 numbers, 0 failures; a changed digit or a missing block fails), the appendix's
  checker table regenerated, its pinned checker count 23 -> 24; `b0de4dcc` CLAIMS (break-evens, count distances and the
  rule's reading per decision in groups A, F and H and on A1, A2, B1, F1, F5, H1-H3, H6, H8, E29; H1's basis of "not
  superior": its mean criterion fails at sigma_O 0.0082 dB, so E29 can only reinforce it, and the count is what a
  re-draw could change, truck +0.273 and bonsai +0.555 x `SD_pool`); `6bb56855` `kaggle/drafts/OGC_SEED_FT_DRAFT.md`;
  `d2f73bc0` paper wording (sec5_3 :7 and a sentence after :9, abstract :7, introduction :24, sec5_finetuning :15, a
  sentence after sec6_limits :26; check_s35 now "cited" in the appendix's table; check_tex's pin 296 -> 301);
  `f114ee04` the sqrt(2) consistency (captions of Tables 1, 2a and 2b, sec3 :15, sec5 :15 and :37, sec2 :63's
  definition with Amendment 20 b's clause, CLAIMS H12; the generated tables unchanged; check_tex's pin 301 -> 313; the
  paper builds, 33 pages); `ef1b595c` E9 draft section 7 item 4 closed (no design change); this entry.
- **Three gates failed, each deterministic, each fixed and gated anew (no flake retry):**
  - `claims_s35` (`F:\pytest_logs\gate_20261205_145501_claims_s35.log`): `test_claims_group_h_restates_section_26`
    found H1's +0.273 and +0.555 in no FINDINGS section (only in `kaggle/e29_breakeven/`). Stopped and reported; Dace chose
    the results block (option 1). The CLAIMS change was set aside (`F:\s35_followup\CLAIMS_staged.md`, index blob sha256
    `cda81bd4...`), the FINDINGS block and checker gated on their own trees, then the same CLAIMS bytes restored and gated
    again: passed.
  - `paper_wording_s35` (`gate_20261205_161525_paper_wording_s35.log`): check_tex's pinned count (296) against the new 301.
  - `paper_sqrt2` (`gate_20261205_163456_paper_sqrt2.log`): citing s25 on sec5_finetuning.tex:15 let the test's planted
    "5 of 7" pass (s25 holds that count); the line kept its old citations and dropped the 0.0246 dB clause (only "3.45
    matching standard errors", which F1 holds). Lesson: a new citation on a line the tests mutate can weaken a guard.
- **Step 3's audit (report only, no fix, no commit; `F:\s35_followup\claims_audit.py`, tables
  `claims_audit_full.md` and `claims_audit_flagged.md`):** every number in every CLAIMS row (99 rows, groups A-H) against
  the FINDINGS sections it occurs in (substring match, as the group H test does) and the sections the row cites: 732
  cited, 11 ACCIDENTAL (only outside the cited sections: A2 0.0065; C1 +0.111, -0.10%; C2 1063; D4 +0.127; G1 0.0025;
  G2 -0.0262, -0.0423, -0.0066; G3 -0.0066; H8 0.0373), 9 ABSENT (77.7 on A1, A2, B1, F1, F5, where s25 prints 77.66;
  E8 16.39; F1 1.4e-11; G1 6.5e-12; G3 +0.2209), 3 with no citation (E12's 1.0, 18, 1). Several are roundings or
  quotes from amendments, not errors; small integers match almost everywhere, so "cited" says little for them. **Dace
  decides whether the test gets tightened.**
- **The draft** (`kaggle/drafts/OGC_SEED_FT_DRAFT.md`, `6bb56855`; no experiment or amendment number): design (j = 0,
  process seed 0, OGC colour-VQ seeds 0..k-1 plus a repeat of seed 0, fine-tuned as E6, protocol ii, seven gate scenes,
  a new runner binding the seed into the loaded `vq.gram_kmeans`); decision map (reached: E5's P1, E6's P_FT and
  leave-one-out; partly: E5's P2 and E7's Δ_refit readings, arm R only; not reached: Δ_cb, counts, the j = +-1 points);
  the analysis as a declaration (V_s - R_s, Satterthwaite df, 90% interval; sensitivity only); cost from E6's recorded
  timings: session-hours 15.94 (k = 3) and 23.47 (k = 5) one scene at a time; (a) two at a time, one per T4, fits by
  E6's peaks (VRAM 11.00 of 15.64 GB per T4; two largest host peaks 19.00 of 31.69 GB available), 8.19 and 12.37
  session-hours, a lower bound; (b) no repeat control, conservative, 12.24 and 19.63.
- **7a, `1bf9a326`:** `git diff --stat` on `kaggle/HANDOFF.md` gives 2 insertions and 2 deletions, the same with
  `--ignore-cr-at-eol`; neither blob has a CRLF line. **It did not rewrite the line endings, so it is no blame
  boundary.**
- **7b, the interruptions (read-only; Windows and Git Bash share one clock, Bangladesh time, +06:00):**
  - **`774b9f19`'s first gate (2026-12-05 01:25:51) was not a crash:** System event 1074 at 01:28:01, a restart started
    from the Start menu (StartMenuExperienceHost, user Dace, reason "Other"); the gate log was last written at 01:28:03.
    No event 41 or 6008 (no unclean shutdown). The machine was powered off from the Start menu at 03:21:22 and started
    at 13:01:48.
  - **`1bf9a326`'s first gate (2026-12-04 19:36:39), `test_e3q_wrapper_installs_the_chunked_linalg`:** System event 1074
    at 19:37:19, a Start-menu restart; the log was last written at 19:37:18 and the junit at 19:37:20. The test's
    "failure" is the restart killing its subprocess.
  - **The e3r case** (`gate_20261204_005654_s20_wrapup_fix.log`, 00:56:54 to 01:05:48, `FileNotFoundError` for
    `inject_ft.json`; 527 s against the usual 310-380 s): no System or Application error or warning at that time
    besides DCOM 10016 notices; no restart. Unexplained by the logs.
  - **No memory-exhaustion record:** no event 2004 (low virtual memory), 2019 or 2020 since 2026-11-20 (the
    Resource-Exhaustion-Detector's events are only its 1001/1002 at each start and stop). The one unclean shutdown in
    the window is earlier: 2026-12-03 22:48 (event 41 and 6008 at 23:08-23:09; bugcheck 0xCE, minidump
    `C:\WINDOWS\Minidump\120326-24078-01.dmp`).
  - **Pagefile:** `AutomaticManagedPagefile` False; `C:\pagefile.sys` system-managed, 8,565 MB allocated, 1,096 MB in use,
    peak 1,201 MB; `F:\pagefile.sys` is set to 4,096-8,192 MB but has no allocation (F: has less free space than its
    initial size). RAM 15.9 GB; commit limit 24.27 GB; at 17:05 1.72 GB of RAM and 2.93 GB of commit free with no gate
    running.
  - **Disks at 17:05:** C: 0.98 GB free, F: 3.62 GB free (the gate needs 2 GB on F:).
  - **The gate:** one pytest worker (no pytest-xdist installed; `pytest.ini`'s addopts loads only `pytest_check`); the gate
    logs no peak RAM.
  - So the suspected memory starvation is not supported for the two interruptions, which were restarts; the e3r case
    stays unexplained. Dace handles the machine.
- **Open, Dace's:** whether to register and run the fine-tuned OGC-seed check (and k, variant); E9 section 7 items 1-3;
  whether the CLAIMS number test gets tightened (the audit above).
- **Scratch (nothing deleted by Claude):** `F:\s35_followup\` (this session's working folder: the draft's source, the
  set-aside CLAIMS, `check_s35.py`'s first version, edit scripts, commit messages, the audit, `wording_diff.txt`,
  `sqrt2_diff.txt`, a LaTeX build in `texbuild\`), Dace's to delete after reading; `F:\pytest_tmp\paper_sqrt2_20261205_163456\`
  (the last failed gate's scratch, marked `GATE_FAILED`); the earlier items listed in the entry above stay as listed.

### Second follow-up after 4c: push, the re-draw wording, check_tex's added numbers, 3.45's source, the CLAIMS audit's records, the draft's arm-G cost (2026-12-05)

Dace's prompt (steps 1-8; no Kaggle session running). No GPU, no Kaggle; identity lists untouched (R33 `1d7ec069`,
E10 `7a72fded`); no OGC file committed; no CLAIMS number changed.

- **Step 1, push:** fork `2b32df7b` an ancestor of `b05391ea`; pushed `2b32df7b..b05391ea` (no force).
- **Step 2, `d965e5ff`:** the sentence after `sec5_3_e7results.tex:9` separated two things: adding OGC's colour-VQ seed
  variation to the standard error can only reinforce "not superior" (the statistic falls below its critical value from
  a seed SD of 0.0082 dB; FINDINGS section 35, post hoc); a different draw of the seed could still change the count
  (the nearest scenes of the other sign +0.273 and +0.555 `SD_pool` from zero). CLAIMS H1's basis of "not superior"
  mirrors it. Same numbers and citations.
- **Step 3, check_tex's pinned count 296 -> 313 (read-only):** the 17 numbers added, each with the cited source that
  holds it: `sec3_replication.tex` Table 1's caption 0.004581769, 0.000237184, 77.66, 790.14 (s25), `:15` 77.7 (A2);
  `sec5_3_e7results.tex` the re-draw sentence 0.0082, 0.273, 0.555 (s35, H1) and "section 35" (s35);
  `sec5_finetuning.tex` Table 2a's caption 0.012304973 (s25) and 3.45 (s25, F1), Table 2b's caption 2.75 and 3.86 (s25,
  F5), `:37` 2.75 and 3.86 (s25, F5), `:15` 3.45 (F1); `sec6_limits.tex` the new sentence's "section 35" (s35). The
  increase is exactly these 17; none left the set (the dropped 0.0123 and 0.0246 were never committed). The abstract,
  introduction and `sec2_setup.tex:63` clauses add no number. Lists: `F:\s35_followup\nums_old.json`, `nums_new.json`
  (`tex_numbers.py`).
- **Step 4, `sec5_finetuning.tex:15`'s 3.45:** verified against F1 alone (s21 holds no 3.45); both of F1's 3.45s are
  the matching-SE value itself (the sqrt(2) note's "P_FT 3.45 x SE" and E29's "3.45 with `SD_pool` / sqrt(n), s25"), so
  the match is not coincidental. No fix.
- **Step 5a, `d785d818`:** `audits/claims_numbers_20261205/` (`claims_audit.py`, `claims_audit_full.md`,
  `claims_audit_flagged.md`, README): records of a report-only audit, the script not a gate test. Tables as run at
  `d965e5ff`: 760 numbers, 737 cited (the first run's 732 plus H12's five), 11 ACCIDENTAL, 9 ABSENT, 3 no citation; the
  flagged table byte-identical to the first run. Checks as E10's (`35be98b8`): outside the four scanned trees, no code
  names `audits`, no discovery call added since `35be98b8`; pytest collects nothing there; no "@", no credential, no OGC
  source line (4,673 lines, 0 hits).
- **Step 5b, the classification (report only; Dace decides the fixes and the test):**
  - (i) roundings of a value in a cited section: 77.7 on A1, A2, B1, F1, F5 (s25 77.66); A2 0.0065 (s19 0.006479600);
    C1 +0.111 (s5 +0.1109); D4 +0.127 (s15 0.1268); G1 0.0025 (s23 0.002488); G2 -0.0262 (s23 -0.026188), -0.0423
    (s23 -0.042281), -0.0066 (s23 -0.006562); G3 -0.0066 (the same) and +0.2209 (s23 0.220875).
  - (i), a limit of the audit: C1 -0.10% is in its cited summary "Run 4" (FINDINGS:13); the script reads no summary
    citation.
  - (ii) identifiers, confirmed: E12's 1.0 and 1 (PolyForm Noncommercial 1.0.0, Amendment 18, `PREREG_GN.md:2813`) and 18
    (Amendment 18 c); E12 is the provenance row and cites no FINDINGS section by design.
  - (iii) unsourced in the cited sections: C2 1063 (an identifier, the PR number; source s7 "Open items", not cited);
    E8 16.39 (Amendment 17 Note 3, `PREREG_GN.md:3224`, 3232: "15.95-16.39 GB on treehill"; not in FINDINGS); F1 1.4e-11
    (s21's agreement table prints at most 1e-11, check_s21 prints none; nowhere else in the repository); G1 6.5e-12
    (s23's table prints 6e-12 for BD-PSNR; nowhere else); H8 0.0373 (Amendment 20 f's power table, `PREREG_GN.md:4082`,
    from s22 a, `kaggle/FINDINGS.md:4602`; H8 cites s26 and s35).
- **Step 6, `49c68cc7`:** the draft's section 4: (a) and (b) together, already a row, gains its paragraph (6.29 and 10.09
  session-hours, saving 9.65 and 13.38); a new row, (a) and (b) with E7's arm G, the cheapest variant that reaches
  Δ_refit in full (both arms' OGC rows and their correlation): k = 3, 1 session, 8.29 session-hours; k = 5, 2 sessions,
  13.74 (+2.00 and +3.65). Added row per process from E7's recorded `ogc_gram_ft_g` at `j0_p0`, 434-890 s; fits by E7's
  peaks (VRAM 11.00 of 15.64 GB; two host peaks 19.79 of 31.69 GB). A lower bound; new runner code. Script:
  `F:\s35_followup\cost_g.py` (reproduces every existing row).
- **7b, checked:** `b05391ea`'s entry records every fact listed (Start-menu restarts, event 1074, not crashes; no memory
  exhaustion event; the starvation hypothesis not supported; e3r unexplained; the 0xCE bugcheck of 2026-12-03 22:48 and
  its minidump; C: 0.98 GB and F: 3.62 GB free). **The rule stays: run nothing heavy alongside a gate.** This session ran
  every gate alone.
- **Open, Dace's:** registering the seed check (k; the variant, with or without arm G); E9 section 7 items 1-3; the
  CLAIMS fixes above and whether the number test gets tightened.
- **Scratch:** `F:\s35_followup\` gains this session's scripts, lists and messages; Dace's to delete.

### Third follow-up after 4c: the sign check, the CLAIMS fixes, the sign-aware CLAIMS number test (2026-12-05)

Dace's prompt (steps 1-6, with step 7, the seed check's registration, kept). No Kaggle session running. Identity lists
untouched (R33 `1d7ec069`, E10 `7a72fded`); no OGC file committed.

- **Step 1, the sign check (read-only):** (a) CLAIMS G2's -0.0423 is right: FINDINGS section 23 b prints
  `| treehill | -0.026188 | -0.042281 | -0.016093 |`. The audit report's "0.042281" (and the entry above, corrected here
  to -0.042281) dropped the sign: a typo in the report. (b) **Every number check was sign-blind:** the audit script
  matched the number without its sign (G2's +0.0341 flipped to -0.0341 still read "cited"); the group H test strips
  the sign too (`tok.lstrip("+-")`); **`paper/tex/check_tex.py` is sign-blind** (its number pattern has no sign; a
  flipped `-0.0201` in a temp copy of `sec5_3_e7results.tex` gave 0 failures, 313 numbers). check_tex is not changed:
  reported to Dace.
- **Step 2, `a9217415`:** C2's evidence gains s7 "Open items" (the PR number); H8's gains s22 a (the per-scene SD
  0.0373); E8 needed none (it already cites Amendment 17 Notes 1 and 3, which hold 16.39); F1's "1.4e-11" -> "1e-11
  (s21's agreement table)" and G1's "6.5e-12" -> "6e-12 in BD-PSNR, s23's agreement table", as FINDINGS prints them.
  **No committed output file holds the original values:** they are the checkers' own recompute from the committed
  bundles (`check_s21.py --print` agree_max 1.3986e-11, `check_s23.py --print` 6.486e-12). G2 unchanged. The abstract:
  "...and not superior (for the re-fit, by the registered count criterion)." check_tex 313 numbers, 0 failures.
- **Step 3, `1f34c27c`: `bench/gn/check_claims_numbers.py` and the gate test
  `test_claims_numbers_in_their_cited_sources`.** Every number in a CLAIMS row (groups A-H) must be, sign included,
  in a FINDINGS section, the summary or a PREREG amendment (with its notes) the row cites, exactly or as a cited value
  rounded to the decimals CLAIMS prints; "-" matches only negative source numbers, "+" only non-negative ones,
  unsigned numbers are magnitudes. Identifiers in `ALLOW` with a reason each (E12's 18 and 1, C2's 1063, E7's torch
  2.10). The summary citation is read (C1's -0.10%). 99 rows, 739 numbers, 0 failures. The test fails, as asserted, on
  a wrong digit (H1 -0.020086817), a flipped sign (G2 +0.0423) and a number from an uncited section (0.006479600, section
  19 only, planted in H1), and on C1 without its summary citation. The gate now has 278 tests.
- **Open, Dace's:** E9 section 7 items 1-3; whether check_tex gets a sign-aware match. The seed check: see the next
  entry (step 7).
- **Scratch:** `F:/s35_followup/` (this follow-up's scripts, messages, `signcheck/`); Dace's to delete.

### E11 registered and built: Amendment 23, the runner, the dry run (2026-12-05; Dace's step 7)

Dace kept step 7: register the OGC-seed check with k = 3, two scenes at a time (one per T4), no repeat control, with E7's
arm G. Not run on Kaggle; nothing measured.

- **`bc85710f` Amendment 23 (alone): E11**, post hoc and sensitivity only. Design: E5's seven scenes, j = 0, process
  seed 0, OGC colour-VQ seeds 0, 1, 2 (processes `j0_p0_o0`-`o2`); rows `c3dgs`, `ogc_gram`, `c3dgs_ft`, `ogc_gram_ft`,
  `ogc_gram_ft_g` by E7's fork. Decisions reached: E5 P1, E6 P_FT and leave-one-out, E7 Delta_refit in full; partly E5
  P2; not Delta_cb, the counts, j = +-1. Analysis: per-row pooled sigma_O (df 2 n_s, chi-square 90% intervals), the arms'
  correlation (Fisher z), Delta_refit's OGC term and sigma_eq = sqrt(sigma_D^2 / 2); section 35's break-evens read at the
  estimate and the 90% upper bound; no registered verdict changes; conservative (GPU nondeterminism included). Seed
  path: `vq.py:17`, `:21`; `e4p_ogc.py:418`, `:427`, `:432`; `e5_hooks.py:99-100`; `e4p_hooks.py:147`. Deadline 11 h,
  reserve 1,800 s, guard 1.5 x (E6 block + E7 arm G row), S2 for deferred processes, n_s >= 5 for pooled readings.
  Cost 8.29 session-hours (a lower bound). Session "E11 OGC seed check S1".
- **`4b9ce5bb` the runner** (new files only): `kaggle/e11_scenes.py`, `kaggle/e11_run.py` (the process wrapper: replaces
  `e4p_ogc.load_vq` in its process, binds seed v into OGC's `gram_kmeans`, logs the seed as passed),
  `kaggle/gn_e11_scene.py` (E7's job as a **private copy** of `gn_e7_scene.py`, so the imported module stays E7's; the
  seed check after each process: one rerun, then rows failed "seed not bound"), `kaggle/build_gn_e11_bench.py`,
  `kaggle/e11_sessions.json`, `kaggle/gn_e11_bench_S1.ipynb` and `S2` (S1 two lanes: bonsai, counter, truck, playroom /
  kitchen, room, drjohnson; S2 an empty lane for a carry-over), `kaggle/drafts/E11_SMOKE_CHECKLIST.md`, four tests in
  `bench/gn/test_gn.py` (the gate has 282). R33's and E10's identity-list files imported only; OGC untouched.
- **`5d739340` the dry run** `bench/gn/dryrun/dryrun_gn_e11.py`: passed alone, `F:/pytest_logs/dryrun_20261205_195009_e11.log`,
  exit 0, 218 s (the notebooks; S1's two lanes on stand-ins with OGC's real `gram_kmeans`, 15 rows per scene ok,
  `ogc_gram` differing across seeds and `c3dgs` not; a throwaway wrapper binding v + 7 fails the check, reruns, fails).
  It found two faults, fixed before `4b9ce5bb`: the dry run's K on the module copy, and **the wrapper logging the
  intended seed, not the one passed** (a wrong binding would have passed the check).
- **Pushed** `705cf0e0..5d739340` (fork head checked as ancestor; no Kaggle session running).
- **Before E11 S1 (Dace):** record the pin (`5d739340` or later), the wheel key's inputs and the GPU in HANDOFF; build
  the Kaggle notebook from `kaggle/gn_e11_bench_S1.ipynb`; follow the smoke checklist. Open: E9 section 7 items 1-3; a
  sign-aware check_tex.
- **Scratch:** `F:/s35_followup/` (this session's scripts, drafts of the amendment and dry run, messages); Dace's to delete.

### Dace's review of the E11 build: open for the next session (2026-12-06)

Recorded before /clear; nothing below is done yet. No value from Dace's readings is recorded here. Fork == local ==
`0c0d1f2c`; no Kaggle session running.

- **Pre-flight before E11 S1 (read-only; a report to Dace):**
  - diff `kaggle/gn_e11_scene.py` (with the private copy of E7's job it loads) against `kaggle/gn_e7_scene.py` at E7's
    pin: only the changes Amendment 23 declares are allowed;
  - the notebooks' pin, and whether they verify it at start;
  - whether Amendment 23 gives E11 an identity list as R33 (21 k) and E10 (22 g) have; if not, propose a note, committed
    alone, before S1;
  - the session plan against Amendment 23 (costed as one session; two notebooks built, S1 and S2);
  - gaps in `kaggle/drafts/E11_SMOKE_CHECKLIST.md`.
- **S1 waits for that pre-flight report.**
- **While S1 runs: local commits only, no push:**
  - make check_tex sign-aware; commit only if it surfaces 0 mismatches, and report any it finds;
  - list the unsigned CLAIMS numbers whose only matching sources are negative (no rule change);
  - drop the allowlist entries of `bench/gn/check_claims_numbers.py` that already pass by citation.
- **Next action:** Dace's prompt after /clear carries the full step list.

### E11 before S1: the pre-flight, Amendment 23 notes 1-3, the pin and the S1 run sheet (2026-12-07 to 12-09)

**The pre-flight (2026-12-07, read-only).** `kaggle/gn_e11_scene.py` loads E7's job (`kaggle/gn_e7_scene.py`, unchanged
since `37836004`) as a private copy and replaces six names. Each is declared in 23 b, c or f, and none touches the
fine-tuning, the evaluation or how a row is constructed. It found three faults: the notebooks pinned no commit
(`FETCH_HEAD`); S2 would re-check, and rerun, every process S1 settled; and the call logs were not bundled. Note 1
declares their fixes. **Correction:** the pre-flight's "59 files" counted a stray stdout line of gsplat's; the closure
at `3ab24d0d` is 58 files.

**Commits**, each through `kaggle/gated_commit.py` (every gate passed on its first try, 0 skipped):

| Commit | What | Gate |
|---|---|---|
| `54b9fc81` | **Note 1**, alone. (a) the pin; (b) the identity list by rule; (c) S2's resume, no duplicate rows; (d) the call logs bundled and checked from the kept attempt; (e) the guard exactly 23 f's formula, no CPU ratio; (f) two added secondaries: f.1, C3DGS's spread across a scene's three processes; f.2, sigma'_r = sqrt(max(0, sigma_r^2 - sigma_c^2)), read "below" or "not below" for U and R, labelled secondary, deciding nothing; (g) the memory sampler; (h) the smoke checklist's changes | 282 passed |
| `498c2fe2` | **The pin**: the code. The job's fixes, `kaggle/e11_identity.py`, the builder with `PIN`, the sampler, the checklist, seven new tests and three updated, the dry run's `--part s1\|s2`. Dry runs, each alone: s1 `F:\pytest_logs\dryrun_20261209_215409_e11_s1.log` (exit 0, 409 s); s2 `F:\pytest_logs\dryrun_20261209_220120_e11_s2.log` (exit 0, 108 s) | 289 passed |
| `9de115cd` | The notebooks rebuilt with `PIN = 498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8`, alone | 289 passed |
| `9784195c` | **Note 2**, alone. The pin; the wheel key's inputs (`gsplat/` tree `33734f89`, `setup.py` blob `95f8de51`, as at E7's sessions); the expected GPU (2x Tesla T4); the identity list from the tool at the pin (58 files with their blobs); the notebooks' blobs (S1 `f67a2f00`, S2 `6a2f6bbe`) | 289 passed |
| `cfa95718` | **Note 3**, alone, no code. (a) A process failing its seed check after its rerun has all five rows failed, C3DGS's two included, and they leave f.1 for its scene. (b) The run-time import trace: the S1 dry run at the pin under an audit hook, `F:\pytest_logs\dryrun_20261209_232628_e11_s1_trace.log`, exit 0. It found no file E11's code loads outside note 2's 58; the two extra files it found are the dry run's own imports. Limit: paths only the GPU run takes (the runner's `examples/simple_trainer.py`, C3DGS's scripts) are fixed by the pin alone | 289 passed |

Pushed `3ab24d0d..9784195c` on 2026-12-09 (fork head checked as an ancestor; no Kaggle session running); then this
entry's commit, the same way.

**E11 S1 run sheet (Dace)** (`kaggle/drafts/KAGGLE_RUN_SHEET.md`'s form; checklist `kaggle/drafts/E11_SMOKE_CHECKLIST.md`):
- **Notebook:** File → Import Notebook → URL
  `https://raw.githubusercontent.com/Daceyyreal/gsplat/9de115cd/kaggle/gn_e11_bench_S1.ipynb`; Kaggle title **"E11 OGC
  seed check S1"**. Its `PIN` is `498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8`: step 3 fetches `bench/gn-vq`, checks the pin
  out and asserts it before the install.
- **Settings:** Accelerator **GPU T4 x2**, Internet **On**, the default (latest) environment; Save Version → Save & Run
  All (Commit), so the output is kept.
- **Inputs to attach** (as E10):
  1. **The cached gsplat wheel:** any input holding `wheels/33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5/gsplat-*.whl`.
     The simplest is the output of the notebook **"E7 OGC FT-dissection S11"** (Add Input → Your Work → Notebooks), from
     which E10 S1 and S2 restored it. The notebook's own text names "E5p OGC dissection pilot", which holds an older
     key. The notebook merges every attached `wheels/`, so attaching both is harmless. Without a matching wheel the
     wheel is built (about 73 min in E7 S11), out of S1's margin (about 2.2 h by 23 h's lower-bound estimate).
  2. **"E5p OGC source 49ccae72"** (private).

  E11 adds nothing for S1.
- **Expected in the first minutes:**
  - the OGC preflight's `first_ok` is the URL or the dataset, with HEAD `49ccae72` and tree `9feebced`;
  - `gsplat commit: 498c2fe2e7e2...`;
  - the wheel key `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5` (another key means Kaggle's image changed: S1 still
    runs, but any S2 must print S1's key);
  - "lanes in parallel": lane 0 `gn_e11_bonsai_h0` on GPU 0, lane 1 `gn_e11_kitchen_h0` on GPU 1;
  - `gn11/gn_e11_monitor_S1.csv` begun.
- **Expected run time:** lanes 8.15 h and 7.73 h (23 h, a lower bound). No new scene starts after 9.5 h, and no new
  C3DGS run after 11 h less the reserve (1,800 s); the guard defers a process whose high estimate does not fit.
- **Outputs:** `E11_bundle_S1.zip` (arcname `gn11/`). Per scene it holds `gn5_meta_<scene>.json`,
  `gn5_results_<scene>.csv`, the call logs `gn_e11_<scene>_j0_p0_o<v>_a<k>_ogc_seed.json` and the log tail; it also
  holds `gn_e11_monitor_S1.csv`, `gn5_summary_S1.json`, `timings_S1.json`, the preflight and the build record.
- **Paste back:** the `OGC PREFLIGHT ...` lines, `gsplat commit: ...`, the `[<scene>] ...` lines (with any `SEED CHECK
  FAILED` line), step 6's summary, the `exit codes:` line and the bundle line; and the zip, put on F:.
- **No pushes from the repository while S1 runs.**

**If S2 is needed** (a deferred or deadline-cut process; Amendment 20 notes 3-4, note 1 c):
1. Make the private dataset **"E11 S1 bundle"** from `E11_bundle_S1.zip`, unchanged: Datasets → New Dataset → upload
   the zip, private. Kaggle unpacks it, so its files land in `<dataset>/gn11/`, where S2's restore finds them by their
   `gn5_attempt.json` (`"e11": true`, attempt 1). Its sha256 is the zip's, and after the ingest the committed bundle's.
2. Import `https://raw.githubusercontent.com/Daceyyreal/gsplat/9de115cd/kaggle/gn_e11_bench_S2.ipynb` (title "E11 OGC
   seed check S2"; the same pin).
3. Use the same settings and inputs, plus "E11 S1 bundle", not S1's notebook output.
4. S2's wheel key must be S1's.
5. S2 restores each carried scene's meta, results and call logs and runs only the unsettled processes. A process S1
   settled is neither re-checked nor rerun, and no config gets a second row.

**Note 1 f.1's C3DGS spread is same-session, same-lane rerun noise only.** A scene's three processes run one after
another in one lane, on one GPU, in one session and image. So the spread holds no between-session, between-image or
between-GPU variation. Wherever f.1, or f.2's sigma' built on it, is used (FINDINGS, CLAIMS, the paper), say so.

**While S1 runs (local commits only; no push until Dace says S1 has ended), in this order:**
- (a) E11's analysis checker (e.g. `bench/gn/e11.py`), written from 23 and notes 1-3, with tests on synthetic inputs:
  note 1 f's secondaries, the n_s >= 5 rule, failed processes, S2-carried scenes. Commit it before any E11 bundle
  reaches this machine; after that it changes only through a dated note, and its header says so.
- (b) check_tex sign-aware: commit only if it finds 0 mismatches; report any it finds.
- (c) The list of unsigned CLAIMS numbers whose only matching sources are negative (no rule change).
- (d) The allowlist cleanup.
- (e) HANDOFF (local).

**Scratch** (Dace's to delete): `F:\e11_preflight\` (the pre-flight files, the trace hook and its log, the drafts, the
commit messages, `make_note2.py`).

### While E11 S1 runs (2026-12-10): the analysis checker, check_tex's signs, the unsigned CLAIMS numbers, the allowlist (local commits only)

Dace started E11 S1 on 2026-12-10 (the start time was not given). The steps below are local commits only, through
`kaggle/gated_commit.py`, each passing its gate on its first try; **nothing is pushed until Dace says S1 has ended**
(the fork stays at `af71fe02`).

- **(a) `58396544`, `bench/gn/e11.py`: E11's analysis checker** (gate 294 passed, 0 skipped). It was committed before
  any E11 bundle reached this machine and is **frozen**: from then on it changes only through a dated note of Amendment
  23 that names the change, and its header says so.
  - It computes 23 e 1-6, note 1 f.1 (C3DGS's spread, labelled same-session, same-lane rerun noise only), note 1 f.2
    (sigma', read "below" / "not below" for U and R, labelled secondary, deciding nothing; none for sigma_D or
    sigma_eq) and the n_s >= 5 rule (23 f) per quantity, each quantity over its own complete scenes.
  - It reads note 3 a's failed processes and S2-carried scenes; a carried copy that changed a row, or a config twice
    in a copy, is a `BundleError`.
  - It lists the mechanics, without repairing them: the seed record, the kept attempt's rows, arm G's guard.
  - Tests, on synthetic inputs only: `test_e11_analysis_quantities_readings_and_descriptive`,
    `test_e11_analysis_n_s_rule_failed_processes_and_exclusions`, `test_e11_analysis_s2_carried_scene_and_bundle_rules`,
    `test_e11_analysis_mechanics_problems`, `test_e11_analysis_names_and_registered_decisions`.
  - After the ingest: `python bench/gn/e11.py kaggle/gn_e11 --out <a path outside the bundles>/e11_analysis.json`.
- **(b) `4bec833a`, `paper/tex/check_tex.py` sign-aware (rule 6)** (gate 295 passed).
  - On the committed paper it finds **0 sign mismatches**: 313 numbers, the same as before; of the checked numbers,
    29 are written negative, 54 with `+` and 208 unsigned.
  - The rule follows the CLAIMS test: `-` matches only negative sources and `+` only non-negative ones, and an unsigned
    number is a magnitude, so a dropped minus still passes. En-dash ranges, hyphens, `+-`, `\pm` and `\mp` are not
    signs.
  - `test_paper_tex_signs_rule_6` plants two flips. Section 5.3's -0.0201 written +0.0201 fails as a sign mismatch
    against the source's -0.020086807; Section 5.4's +0.000612 written -0.000612 fails against +0.000612.
- **(c) The unsigned CLAIMS numbers whose only matching sources are negative** (report only, no rule change): **1** of
  the 596 unsigned numbers checked. It is **E13's 25.9** ("OGC's `features_rest` compresses 25.9% to 10.0% smaller"),
  where s20 prints -25.9%; the direction is in the words.
- **(d) `1127c59e`, `bench/gn/check_claims_numbers.py`'s allowlist** (gate 295 passed).
  - Removed, as their rows' citations verify them: E12's 18 and 1 (Am18's text) and C2's 1063 (s6, s7, summary).
  - Kept: E7's 2.10, torch's version, which s14 prints only inside "2.10.0", where no number is read.
  - The test now also asserts that no entry is one its row's citations verify. The check passes: 99 rows, 739
    numbers, 0 failures.
- **(e)** This entry, a local commit.

**Next (Dace):** report when S1 has ended.
1. Push the local commits (from `58396544` on), after the ancestor check, fast-forward only.
2. Ingest S1's bundle as data only (`kaggle/gn_e11/S1/`, EOL-exact, through `gated_commit.py`). At the ingest the
   bundled call logs are the seed record (note 1 d); `bench/gn/e11.py`'s mechanics list must be empty, or report it.
3. If a process was deferred or deadline-cut, run S2 per "E11 before S1".

The analysis is read only after the bundle is ingested; the FINDINGS section gets its own checker (23 e).

### Wrap-up after E11 S1 (2026-12-10): S1 ended, the bundle not opened, Dace's two findings open, the next session's order

Recorded before /clear. Qualitative only: the only values below are the bundle facts Dace gave, each marked **to
verify** or **to confirm**.

- **Pushed** `af71fe02..6d44ad85` on 2026-12-10, after S1 ended (ancestor check against the live fork head;
  fast-forward):
  - `58396544`: E11's analysis checker, frozen;
  - `4bec833a`: check_tex made sign-aware;
  - `1127c59e`: the allowlist cleanup;
  - `6d44ad85`: HANDOFF "While E11 S1 runs".

  This entry's commit was pushed the same way.
- **E11 S1 has ended** (Dace, 2026-12-10). `E11_bundle_S1.zip` is on this machine; its path is in Dace's next prompt.
  Claude has **not opened it and not hash-verified it**.
  - Dace's hash, **to verify**: sha256 `03faa2531839b3e35fce5d644ef185bdb804b63980c47b18b81fdcc3b7fe7ad1`, 433,090 bytes.
  - Per Dace's reading, **to confirm**: S1 left kitchen partly done, and room and drjohnson not started.
- **Dace's two review findings, to confirm or refute** (not read here):
  - **(a)** GPU 1 sat idle because the notebook's Note 2 C11 RAM threshold (`NOTE1_SESSION_RAM`, E7's exact VM total)
    tripped, so step 5 ran one scene at a time.
  - **(b)** S2's carry-over skips a scene with no restored meta, so room and drjohnson would never run.

  Where to look (pointers only, not readings): the lanes cell (step 5) of `kaggle/gn_e11_bench_S1.ipynb` and `S2`,
  made by `kaggle/build_gn_e11_bench.py` from E7's (and so E5's) cells. There, `SEQUENTIAL` compares the VM's RAM
  with `NOTE1_SESSION_RAM`, and `carried_scenes` reads each scene's restored `gn5_meta_<scene>.json`.
- **The next session, in order** (Dace's prompt after /clear carries the full step list):
  1. The E11 mechanics checker, committed **before** the bundle is opened, with its provenance note.
     `bench/gn/e11.py` (`58396544`) is frozen and changes only through a dated note, so the checker leaves it
     unchanged.
  2. Open the bundle, verify it against Dace's hash and size, and run the checker.
  3. Dace's findings (a) and (b): confirm or refute each.
  4. If (b) holds:
     - note 4, alone;
     - a fix to the builder and the S2 notebook only (the job's pin `498c2fe2` unchanged; S1's notebook untouched);
     - a dry run of the never-started case;
     - note 5, alone.
  5. Then:
     - ingest S1 (data only, `kaggle/gn_e11/S1/`, EOL-exact, through `gated_commit.py`);
     - a FINDINGS mechanics note, alone;
     - HANDOFF;
     - push;
     - S2's run sheet.
  - **Do not start S2 until (b) is settled.**
- **A process gotcha found this session:** the Bash tool halves `\\` inside heredocs. A file that holds backslashes
  (LaTeX strings, Windows paths, regexes) is written with the Write tool, or by a script reading a file, never through
  a heredoc. Note 3's committed text was checked and is intact.
- **Scratch for Dace to delete:**
  - `F:\e11_preflight\`: the pre-flight files, the trace hook and its log, the drafts, the commit messages and the
    check scripts;
  - the session scratchpad on C: (the pre-flight copies; small).

  The trace worktree (`F:\e11_trace_wt`) is already removed.

### E11 S1 ingested; the checker's item h and S2's carry-over fixed (notes 4-6); S2's run sheet (2026-12-11, Dace's steps 0-9)

E11 S1 had ended; no Kaggle session ran during these steps. Every commit went through `kaggle/gated_commit.py`, each
gate passing on its first try (no retry, 0 skipped). Notes are numbered at commit: the checker's note took 4, so the
notes Dace's prompt called 4 and 5 are notes 5 and 6.

| Commit | What | Gate |
|---|---|---|
| `914e172e` | `bench/gn/e11_mechanics.py`, E11's mechanics checker, with three synthetic-input tests, committed before the zip was opened (the zip was on this machine, unopened; Dace's review had flagged the lane problem); frozen like `bench/gn/e11.py` | 298 |
| `aebd9fcd` | **Amendment 23 note 4**, alone: item h's defect (a job's end taken as its recorded start plus the notebook's run time, which counts from the launch 2.00-2.80 s earlier: back-to-back jobs overlapped by 0.14-0.20 s), found on S1's bundle (276/277), and its fix | 298 |
| `7655c3d9` | The fix: a job's own recorded end, a 60 s overlap floor; `test_e11_mechanics_lane_overlap_uses_each_jobs_recorded_end` (S1's lags reproduced) | 299 |
| `e66e4411` | **Note 5**, alone: S1's lanes under Note 2 C11 (the second fallback after E5 S1; the margin lesson, not used in E11); S2's carry-over of the scenes S1 never started, and its fix; only the builder and S2's notebook change; S2 one lane | 299 |
| `df95b065` | The builder's S2-only carry-over, S2's notebook rebuilt (PIN `498c2fe2` unchanged; S1's byte for byte `f67a2f00`), `test_e11_s2_carries_scenes_s1_never_started`, the dry run's `--part s2n` (drjohnson from a stand-in Deep Blending zip, as E5's dry run) | 300 |
| `fa37c9d9` | **Note 6**, alone: the builder's blob `69e1ac25` and S2's `3a7dc896`; everything else in note 2 unchanged | 300 |
| `80a45eb4` | S1's bundle, data only: `kaggle/gn_e11/S1/gn11/` (37 files, byte for byte) and `kaggle/gn_e11/manifest.json` | 300 |
| `7b566f9c` | FINDINGS section 36 opened: a dated note on S1's mechanics, alone, no analysis value | 300 |
| `0283b514` | `bench/gn/check_claims_numbers.py`: an unsigned CLAIMS number matches only a non-negative source; `MAGNITUDE` (one entry: E13's 25.9, "25.9% smaller"); a planted dropped minus fails | 300 |

- **The bundle:** `E11_bundle_S1.zip`, sha256 `03faa2531839b3e35fce5d644ef185bdb804b63980c47b18b81fdcc3b7fe7ad1`,
  433,090 bytes, 37 files: as Dace gave it, in Downloads, and re-hashed after copying to
  `F:\bundles_archive\E11_bundle_S1.zip` (the Downloads copy is still there: Dace's to delete). The manifest's sha256:
  `6a25101a24aa9f0ee600d43513bb56d1a0f63bc02a48ae41799cb2714120773c`.
- **The checker's runs on S1:** v1 (`914e172e`): 276/277, item h failing on the defect; v2 (`7655c3d9`): 277/277, on
  the extracted zip and on the ingested copy, the same report; outside item h equal to v1's. Outputs in
  `F:\e11_s1_work\mech_s1\` (v1), `mech_s1_v2\` and `mech_s1_ingested\`.
- **Dace's readings (step 3), confirmed:** env and OGC; the four complete scenes; kitchen's deferrals; room and
  drjohnson skipped by the cutoff; 13 call logs; arm G; no alarm; the sampler; GPU 1 idle; the scenes in series. With
  scope notes: "VRAM <= 10.81 GB" is the C3DGS processes' peak (the jobs' own steps reached 10.97 GB); "host RSS <=
  6.82 GB" is a C3DGS process's own (job and children: 12.24 GB); "no gap > 30 s": no sample missed, intervals 30.0 or
  30.1 s.
- **4a and 4b:** both confirmed (note 5). 4b at the pin: `F:\e11_s1_work\stub4b.py` (the pinned S2 cells on a stub of
  S1, the job modules extracted from `498c2fe2` with Python's `tarfile`) printed `carried over ...
  [{'scene': 'kitchen', 'half': 0}]`.
- **Dry runs**, each alone, before `df95b065`: `--part s2n` `F:\pytest_logs\dryrun_20261211_021422_e11_s2n.log` (exit
  0, 188 s; its first run stopped at drjohnson, which had no stand-in model: fixed with E5's Deep Blending stand-in),
  `--part s2` `F:\pytest_logs\dryrun_20261211_021800_e11_s2.log` (exit 0, 59 s), `--part s1`
  `F:\pytest_logs\dryrun_20261211_021902_e11_s1.log` (exit 0, 247 s).
- **S2's projection** (FINDINGS section 36): drjohnson's last process starts at 6.36-6.61 h on S1's ratios, 9.08 h at
  the 1.5 x high estimate (the guard passes); an S3 is not expected (only the high estimate together with a wheel
  rebuild would defer it).
- **Gotchas found:** Git Bash's `tar` reads `C:\...` as a remote host (use Python's `tarfile`); `python -I` hides scipy
  (it is in the user site-packages), so run the checkers without `-I` (their inputs are passed as arguments, never on
  `sys.path`); `paper/tex/check_tex.py`'s rule 6 still reads an unsigned number as a magnitude (unchanged; its docstring
  says it reads signs as the CLAIMS check does, which is no longer so for unsigned numbers).
- **Work files** (Dace's to keep or delete): `F:\e11_s1_work\` (drafts, the extracted bundle, the checker's outputs, the
  stub, the projection, the commit messages, the gate outputs).

**E11 S2 run sheet (Dace)** (`kaggle/drafts/KAGGLE_RUN_SHEET.md`'s form; checklist section 7):
- **Before:** make the private dataset **"E11 S1 bundle"** from `E11_bundle_S1.zip` unchanged (sha256
  `03faa253...7ad1`, 433,090 bytes; the copy in `F:\bundles_archive\` or in Downloads): Datasets → New Dataset → upload
  the zip itself, as it is; visibility **Private**. Kaggle unpacks it, so its files land in `<dataset>/gn11/`, where S2's
  restore finds them by `gn11/gn5_attempt.json` (`"e11": true`, session S1, attempt 1). Do not attach S1's notebook
  output (Amendment 20 note 3).
- **Notebook:** File → Import Notebook → URL
  `https://raw.githubusercontent.com/Daceyyreal/gsplat/df95b065/kaggle/gn_e11_bench_S2.ipynb`; Kaggle title **"E11 OGC
  seed check S2"**. Its `PIN` is `498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8`: step 3 checks the pin out and asserts it
  before the install.
- **Settings:** Accelerator **GPU T4 x2**, Internet **On**, the default (latest) environment; Save Version → Save & Run
  All (Commit).
- **Inputs to attach:** (1) the cached gsplat wheel, as for S1 (S1 restored it): the output of **"E7 OGC FT-dissection
  S11"** (Add Input → Your Work → Notebooks), holding `wheels/33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5/`; (2) **"E5p
  OGC source 49ccae72"** (private); (3) **"E11 S1 bundle"** (private, above).
- **Expected in the first minutes:**
  - the `OGC PREFLIGHT` lines: `url` and `dataset` ok, HEAD `49ccae72`, tree `9feebced`; the chain uses one of them, not
    `derived`;
  - `gsplat commit: 498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8`, printed after the pin's assertion passed;
  - the install line naming the wheel key `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5`, S1's (another key means the
    image changed: stop and report);
  - `restoring <scene> from /kaggle/input/... (session S1, N settled processes)` for bonsai (3), counter (3), kitchen
    (1), playroom (3), truck (3);
  - `carried over from an earlier session, after this session's lane (Note 4): [{'scene': 'kitchen', 'half': 0},
    {'scene': 'room', 'half': 0}, {'scene': 'drjohnson', 'half': 0}]`. A `RuntimeError` "no earlier session's output was
    restored" means "E11 S1 bundle" is not attached: stop;
  - `session S2: lanes [[...the three...]]; RAM ...;` with "one scene at a time" or "lanes in parallel" (one lane
    either way);
  - the sampler: `gn11/gn_e11_monitor_S2.csv` begun (no "MONITOR NOT STARTED").
- **Expected run time:** about 7.1-7.4 h on S1's rates (drjohnson's last process starting at 6.4-6.6 h; 10.2 h at the
  1.5 x high estimate). No new scene starts after 9.5 h, no new C3DGS run after 10.5 h; the guard defers a process
  whose high estimate does not fit.
- **Outputs:** `E11_bundle_S2.zip` (arcname `gn11/`): S1's restored files for its five scenes unchanged; kitchen's,
  room's and drjohnson's S2 files; S2's call logs; `gn_e11_monitor_S2.csv`, `gn5_summary_S2.json`, `timings_S2.json`.
- **Paste back:** the `OGC PREFLIGHT` lines, `gsplat commit: ...`, the `restoring ...` and `carried over ...` lines, the
  `[<scene>] ...` lines (with any `SEED CHECK FAILED`), step 6's summary, the `exit codes:` line and the bundle line;
  and the zip, put on this machine.
- **No pushes from the repository while S2 runs.**

**After S2 (Dace's next prompt):** the S2 bundle (verify, `bench/gn/e11_mechanics.py <root> --session S2` with S1's
committed copy beside it), its ingest, then E11's analysis (`bench/gn/e11.py`, 23 e) and FINDINGS section 36's write-up
with its checker.

### Wrap-up before /clear (2026-12-11): S2 ready to start; what to do while it runs, and after it

Recorded before /clear; qualitative only. No Kaggle session was running. Pushed `86039f27..b4440973` (the live fork head
checked as an ancestor; fast-forward), then this entry's commit the same way.

- **Checked after the push:** the run sheet's notebook URL (`df95b065`) serves the committed S2 notebook (the same
  blob, the pin unchanged, note 5's carry-over in it).
- **S2: ready to start.** Its run sheet is in "E11 S1 ingested; the checker's item h and S2's carry-over fixed (notes
  4-6); S2's run sheet (2026-12-11, Dace's steps 0-9)" above. **While S2 runs: local commits only, no push.**
- **Open while S2 runs (local commits only, each through `gated_commit.py`):**
  - **(a) `paper/tex/check_tex.py` rule 6.** Report the paper's numbers written unsigned whose only matching sources
    are negative (the count and the list), as was done for CLAIMS on 2026-12-10. Fix its docstring to describe the rule
    as it is (an unsigned number matches as a magnitude) and say why it differs from the CLAIMS check (which, from
    `0283b514`, matches an unsigned number only to a non-negative source, with its `MAGNITUDE` allowlist). **No rule
    change until Dace decides.**
  - **(b) The 4b stub as records.** Commit `F:\e11_s1_work\stub4b.py` and its output
    (`F:\e11_s1_work\stub4b_output.txt`) into `audits/e11_s2_carry_20261211/` with a README: the records behind note 5's
    stub confirmation; not a gate test. Then say which parts of `F:\e11_s1_work\` are safe to delete.
- **After S2 ends (Dace says so), in order:**
  1. push the local commits (ancestor check, fast-forward only);
  2. verify S2's bundle hash and size against Dace's;
  3. run the mechanics checker (as fixed by note 4) on S2, with S1's committed copy beside it under the same root;
  4. ingest S2 data only (`kaggle/gn_e11/S2/`, EOL-exact, its manifest entry); the carried S1 files are checked
     against S1's committed copies;
  5. archive the zip in `F:\bundles_archive\` and re-hash it there;
  6. then **stop: no `bench/gn/e11.py` until Dace says go.**
- **Scratch for Dace to delete:** the C: session scratchpad (its drafts were copied to `F:\e11_s1_work\`); the dry-run
  folder kept with `GN_DRYRUN_KEEP=1` (`C:\Users\Dace\AppData\Local\Temp\gn11_dry_z8yaauaq`); `F:\e11_preflight\`
  (still listed from the pre-flight); the Downloads copy of `E11_bundle_S1.zip` (archived). `F:\e11_s1_work\` stays until
  (b) is done.

### E11 S2 ingested; drjohnson's device; items (a) and (b); e11.py's input contract (2026-12-12, Dace's steps 1-9)

E11 S2 had ended; Dace confirmed that no Kaggle session was running. Every commit went through `kaggle/gated_commit.py`,
each gate passing on its first try (no retry, 0 skipped).

| Commit | What | Gate |
|---|---|---|
| `0a255293` | S2's bundle, data only: `kaggle/gn_e11/S2/gn11/` (45 files, byte for byte from the zip's entries; the staged blobs re-checked, the staged set exactly those plus the manifest) and S2's entry in `kaggle/gn_e11/manifest.json` (S1's unchanged) | 300 |
| `d002fbd9` | FINDINGS section 36: a dated note on S2's mechanics, alone, no analysis value; the section's heading now reads "S1's and S2's mechanics only" | 300 |
| `9ea0ed66` | `paper/tex/check_tex.py`: rule 6's docstring as the rule then was (item (a)), no rule change | 300 |
| `4005d480` | `audits/e11_s2_carry_20261211/`: `stub4b.py`, its output and a README (item (b)) | 300 |

- **The bundle:** `C:\Users\Dace\Downloads\E11_bundle_S2.zip`, sha256
  `5098bd2fc9c6e647494847624f17aa3134901d3ed114776324bf6ceb5764bb6b`, 670,552 bytes, 45 files: Dace's hash and size.
  Archived at `F:\bundles_archive\E11_bundle_S2.zip` and re-hashed there (the same) before the ingest commit, as S1's
  precedent did, so that commit records it. The Downloads copy is still there (Dace's to delete).
- **Mechanics:** `bench/gn/e11_mechanics.py` as `7655c3d9`, on `F:\e11_s2_work\root\` (S1's committed copy beside S2's
  extracted zip): 10 items, 370 checks, none failed, no note; the same report on the ingested copy (outputs
  `F:\e11_s2_work\mech_s2\`, `mech_s2_ingested\`). The checker calls `bench/gn/e11.py`'s `load` and `mechanics` by its
  design (no analysis value). No checker change, so no note.
- **Carried files** (`F:\e11_s2_work\scripts\carried_check.py`): bonsai's, counter's, truck's and playroom's meta and
  results and S1's 13 call logs byte-identical (sha256). Kitchen, run in both sessions: S1's CSV is a byte prefix of
  S2's (its header and six records byte for byte, at the same positions), and its meta's S1 parts are equal under
  Amendment 20 note 5 c's classes, with `ogc_seed_checks` grow-only; S2's own setup records differ only in report-only
  parts (the deadline, the OGC preflight, times, the clone's attempts, note ii's coverage). **A judgement call Dace may
  revisit:** those per-session records were not counted as S1 parts (Amendment 23 note 1 c sends a scene run in both
  sessions to Amendment 20 note 6).
- **drjohnson's device (report only):** `cpu` in S2 (start and scene device, every attempt, every row's
  `data_device`), as in E6 S2-S3 and E7 S3-S11: a match. The rule: Amendment 17 Note 1 (`PREREG_GN.md:2977`;
  "drjohnson starts on the CPU" at `:3118`); in code `kaggle/e5_scenes.py:94-95`, then `e7_scenes.py:46` and
  `e11_scenes.py:40`, used by the job at `gn_e7_scene.py:224, 291, 328, 333`; Amendment 23 note 1 e
  (`PREREG_GN.md:5291`) records E6's and E7's `cpu`.
- **(a)** 2 of the paper's 208 unsigned numbers (313 checked, 0 failures) matched only negative sources, both on
  `sec4_dissection.tex:66` (the `.npz` range's two ends after "shrank by"; s22 and CLAIMS F9 print them negative). Dace
  ruled on it in the next entry.
- **(b)** The stub's records committed. `F:\e11_s1_work\`'s delete list then excluded only the projection's three files,
  committed later (`0bab6285`), so all of it is now safe to delete.
- **e11.py's input contract** (`F:\e11_s2_work\e11_input_contract.md`): its seven inputs written out from its code;
  against the ingested S1 + S2 layout (paths, file names, headers, row counts, JSON key names only): a match, S2 the
  latest copy of all seven scenes, 16 rows each. One synthetic smoke (`F:\e11_s2_work\SYNTHETIC_e11_smoke\`; `e11.py`
  unmodified, every input synthetic by setting `analyse.__defaults__` in that process): completed, no traceback, it
  wrote only `out\e11_analysis.json`. It ran once; an earlier error in the fixture builder came before `e11.py` was
  called.
- **Pushed** `da11f591..4005d480` (ancestor check against the live fork head; fast-forward).

### Rule 6 made sign-aware; the projection records (2026-12-12/13, Dace's steps A-D)

Every commit through `kaggle/gated_commit.py`, each gate passing on its first try (no retry, 0 skipped).

| Commit | What | Gate |
|---|---|---|
| `896bda74` | FINDINGS' process notes: a dated note declaring rule 6's change, alone. Rule 6 had been declared only in `check_tex.py`'s docstring, never in a document, so the note went to FINDINGS; FINDINGS notes are dated, not numbered | 300 |
| `387bbb84` | `paper/tex/check_tex.py` rule 6: `compatible()` is `bench/gn/check_claims_numbers.py`'s `matches`, loaded from its file unchanged and given equal values (an unsigned number matches only a non-negative source; signed numbers and zero as CLAIMS); `MAGNITUDE` per occurrence, (tex file, anchor, number) -> required sign word, line (reporting only), why, with two entries, the `.npz` range's ends at `sec4_dissection.tex:66` (anchor "shrank by", sign word "shrank"); stale entries fail; allowlist hits counted. Tests: new `test_paper_tex_rule_6_claims_sign_semantics` (cases a-j); `test_paper_tex_signs_rule_6` and `test_check_tex_accepts_a_rounded_number_only_when_unambiguous` updated to the new rule | 301 |
| `d5187ee2` | FINDINGS section 36: a dated note (2026-12-13) that the projection's records are committed, alone | 301 |
| `0bab6285` | `audits/e11_s1_projection/`: `s2_projection.py`, `s2_projection.txt`, `s1_times.py` (byte-equal to the originals, sha256 checked on the copies and the staged blobs) and a README (original paths, sha256, roles) | 301 |

- **The paper:** 313 numbers checked (28 by rounding, 2 allowlist hits), 0 failures, as Dace expected.
- **No copy, so no parity copy test:** the CLAIMS comparison is imported; the new test still compares `compatible()`
  with `matches` for every paper sign and set of source signs (48 cases), and case j compares zero end to end with
  `check_claims_numbers.run`.
- **The paper's minus spellings:** only `$-x$` (44: 22 right after `$`, 22 after another math token); no `\(-x\)`,
  U+2212, `\textminus` or `{-}`; 4 `a--b` ranges, no U+2013.
- **Choices beyond Dace's spec, flagged to him:** an entry naming more than one occurrence fails; "matches nothing"
  covers "not needed" (a non-negative source already verifies the occurrence), as CLAIMS keeps only needed entries; an
  entry whose file is not in the checked folder fails only when `paper/tex/` itself is checked (test folders skip it).
- **A.4 (report only):** CLAIMS' `MAGNITUDE` is keyed by (row, number), by value within its row, not per occurrence;
  E13's row carries "smaller", which the checker does not verify. E13's other end, 10.0, passes only through an
  unrelated "+10" in s20 (the audit below).
- **Line numbers:** `896bda74` put 17 lines above section 1, so the projection's citation (was `FINDINGS.md:7010`) is
  now line 7027, unedited.
- **Process:** the code was written first and stashed (backed up in `F:\e11_s2_work\rule6_code\`) while the note was
  committed alone, then restored byte for byte.
- **Pushed** `4005d480..0bab6285` (ancestor check; fast-forward).

### The both-signs audit (2026-12-13, report only, open) and the wrap-up before /clear

Read-only at `0bab6285`; no edit and no commit but this entry's. Generator `F:\e11_s2_work\scripts\sign_audit.py` (both
checkers imported unchanged, their own regexes and comparisons deciding each match). Report:
`F:\e11_s2_work\audit\audit_readings.md` (each case's reading, E13's facts, the pinned-entry feasibility); every matching
source (file:line, signed token, ~40 characters of context, kind) in `F:\e11_s2_work\audit\both_signs_full.md`. The
readings are Claude's; Dace decides.
- **Both signs (fixture case c):** CLAIMS: of 599 unsigned numbers checked, 163 pass on a non-negative source while an
  opposite-sign source of the same magnitude also matches (125 integers 0-10, 21 integers > 10, 15 decimals, 2
  exponent parameters). The paper: of 200, 17. Accidental (reading): **one, CLAIMS E13's 10.0**, whose only passing
  source is the "+10" angle label (degrees) of s20's per-angle fidelity table, `FINDINGS.md:4267`; its intended source
  is negative (`FINDINGS.md:4321`, 4328). The rest are identifiers, counts, δ, tolerances, or a negative quantity
  restated unsigned with a sign word ("within", "fewer") in the cited prose (B5, D6, E3, F8 and their paper lines).
- **Cross-section (CLAIMS):** 6 numbers pass only on a cited non-section part, the summary or an amendment: A12 17, D1
  7, E12 18 and E12 1 (identifiers in the rows' own citations), C1 -0.10 (the summary, `FINDINGS.md:13`) and E8 16.39
  (Amendment 17 Note 3); all legitimate. The checker never reads an uncited section.
- **E13:** row `paper/CLAIMS.md:119`; ends 25.9 and 10.0. The "not needed" rule (`bench/gn/test_gn.py:4126`) blocks an
  entry for 10.0: CLAIMS compares numerically (10.0 = 10), so the "+10" verifies it.
- **Pinned entries (not adopted):** E13's 25.9 -> `FINDINGS.md:4328`, anchor "compresses smaller after fine-tuning**
  (", -25.9: unambiguous (by value alone not: s20 holds two -25.9). The paper's two ends -> `FINDINGS.md:4701` (s22 e),
  anchor "**The `.npz`:** `ogc_gram`": unambiguous (alternative: F9's "`.npz` shrinks ("). What would change:
  `check_claims_numbers.py` lines 15-22, 55-58 and 154-171 (line 168); `check_tex.py` lines 53-61, 197-207, 360,
  436-455 and 481-503; the tests encoding "not needed", `bench/gn/test_gn.py:4122-4126` and `11486-11491`.
- **This entry** is committed alone through `gated_commit.py` and pushed only after the ancestor check and Dace's "no"
  to a running Kaggle session.
- **Its gate, one retry (standing rule 13):** the first run (2026-12-13 18:37,
  `F:/pytest_logs/gate_20261213_183705_handoff_wrapup_20261213.log`) stopped while collecting `bench/gn/test_gn.py`:
  `import torch` failed, torch's `shm.dll` refusing to initialize (`OSError: [WinError 1114]`), so no test ran. Right
  after, the same venv imported torch normally (2.11.0+cpu; 7.3 GB of commit free; C: 3.8 GB and F: 2.4 GB free, F:
  just above the gate's 2 GiB floor). Scratch kept: `F:/pytest_tmp/handoff_wrapup_20261213_20261213_183705`. One retry,
  on this entry unchanged but for this bullet.
- **Next action:** Dace's decisions on the audit, and Dace's go for `bench/gn/e11.py` (see the top summary).
- **Scratch for Dace to delete:** `F:\e11_s1_work\` (all of it: committed or regenerable; `e11_s1\` equals the
  committed S1 copy); `F:\e11_s2_work\` once the audit is closed (scripts, the checker root, outputs, the synthetic
  fixture, the audit's reports); the Downloads copies of `E11_bundle_S1.zip` and `E11_bundle_S2.zip` (both archived in
  `F:\bundles_archive\` and re-hashed); `F:\pytest_tmp\rule6_dev1` to `rule6_dev3` (this session's pytest runs);
  `F:\e11_preflight\` (from the pre-flight). The dry-run folder listed on 2026-12-11 is already gone.

### The both-signs audit closed: E13 signed, CLAIMS's MAGNITUDE emptied, rule 6 pinned (2026-12-13/14, Dace's steps 0-7, A-E)

Dace confirmed that no Kaggle session was running. Every commit went through `kaggle/gated_commit.py`, each gate passing
on its first try (no retry, 0 skipped).

| Commit | What | Gate |
|---|---|---|
| `8ed478bf` | `audits/claims_sign_audit_20261213/`: `audit_readings.md` and `both_signs_full.md`, byte for byte from `F:\e11_s2_work\audit\` (sha256 checked on the copies and the staged blobs), and a README (what was audited; the heads: read-only at `0bab6285`, the checkers as of `0283b514` and `387bbb84`; the totals) | 301 |
| `f8f3ed69` | FINDINGS' process notes: the dated note of 2026-12-13, alone, items (a)-(g); 39 lines above section 1 (its FINDINGS line numbers are those of `0bab6285`, each with a quoted anchor) | 301 |
| `9a8fa9b8` | `paper/CLAIMS.md` E13 signed ("and `features_rest`'s size changes by -25.9% to -10.0% for OGC (C3DGS: -0.4% to +5.8%; negative = smaller)"); `bench/gn/check_claims_numbers.py` `MAGNITUDE = {}` and its docstring; `test_gn.py`: `MAGNITUDE` asserted empty, and a planted dropped minus on E13's -25.9% fails as "E13: 25.9 is not in its cited sources s20, Am18" | 301 |
| `94f9ac1e` | `paper/tex/check_tex.py` rule 6: entries pinned (`pin_problem()`; `stated()`; a pass over the checked files before any occurrence is decided; an invalid entry stale with its occurrence also strictly matched; the "not needed" rule removed); the pins: s22 e, anchor "**The `.npz`:** `ogc_gram`", -10.68 and -0.63; `test_gn.py`: pinned-entry cases a-l plus the old (i), the committed paper's pins checked | 301 |

- **Step 0 (space):** F: read 2.39 GB in the 2^30 unit `gated_commit.py` prints (2.56 decimal), under Dace's 2.5 GB
  floor: stopped; Dace freed space (3.33 GB), then went on.
- **Step 2 (pre-check), passed:** section 20 prints both `features_rest` columns as "after / before" signed changes
  (`FINDINGS.md:4313`, rows 4315-4321, at `0bab6285`) and 4328 ties negative to "smaller"; no `paper/tex` file uses E13's
  clause or its numbers (E13 is cited without numbers at `sec4_dissection.tex:67` and `sec6_limits.tex:34`).
- **Stopped before step 3 (standing rule 8):** two of 3e's reasons did not match the code and the data (`e11.py` also
  reads `dropped` and `stopped_17i`; S1's two deferred processes were settled in S2). Dace accepted the corrected wording
  and the test plans and added: (A) an investigation of the two keys; (B) the note's items c (a pin names a section;
  the citation condition), e and g; (C) pin cases i-l; (D) a dry run of steps 3-5; (E) the commits.
- **A:** E11's runner `kaggle/gn_e11_scene.py` runs E7's job `kaggle/gn_e7_scene.py` unchanged; it writes
  `meta["dropped"]` at 239, 250 and 594 and `meta["stopped_17i"]` at 596, each only when set; the session summary copies
  both from the saved meta file (625-628, 639). `e11.py` reads them with `.get` (164-166, 361): an absent key is None, the
  scene neither excluded nor skipped. No S1 or S2 meta holds either key; every summary entry is null for both (S1's
  summary holds 5 scenes, S2's 7). The synthetic smoke fixture held neither key (`e11_synthetic_smoke.py:76`);
  `F:\e11_s2_work\e11_input_contract.md` corrected (scratch, its earlier copy beside it). Item (g) is Dace's variant 1,
  with the runner's lines and the summaries' scene counts. Item (c)'s citation condition was adopted: check_tex already
  parsed a line's cited sections (`SECTION`).
- **D (dry run):** C: fell to 63 MB during the step (the pagefile on C: had grown to 6.3 GB; commit charge 18.8 of
  22.0 GB, from other applications): stopped; Dace freed space. Then, on a clone on F: with the three stages applied by
  byte-level scripts (CRLF kept): after the note, the 12 CLAIMS and tex tests passed; after CLAIMS, 0 failures, 0
  allowlist hits, 597 unsigned, 162 both-sign (the paper, old check_tex: 313 checked, 0 failures, 2 hits); after
  check_tex, the paper 313 checked (28 by rounding), 0 failures, 2 allowlist hits, 17 both-sign of 200 unsigned; the 15
  fixture cases as expected (a, b, i and pin i pass; c, d1-d3, e, f, g, h, j, k, l fail; the old (i) fails on its line
  2 with one hit). The full suite: 300 passed, 1 failed (`test_section_35`: the clone's `core.autocrlf=true` checked out
  the two E29 outputs as CRLF and `check_s35` hashes their bytes; not the changes); with their committed bytes
  restored, 301 passed, 0 skipped.
- **E:** each stage applied to the repository byte-equal to the dry run's files (sha256), staged alone and committed;
  pushed `26b6d33f..94f9ac1e` (ancestor check against the live fork head; fast-forward).

### Save order and line endings (2026-12-14, report only) and the wrap-up before /clear

Dace's items 1 and 2, report only: no repository file changed but this entry. Dace confirmed that no Kaggle session was
running.
- **1. Save order (`kaggle/gn_e7_scene.py`):** `dropped` at 239 is saved by `save()` at 240, and at 250 by 251, the next
  statement on every path; `save()` (208-209) writes atomically (`gn_e0_scene.py:158-161`). `dropped` at 594 and
  `stopped_17i` at 596 are saved only at 613, after the rows loop (597-612): an exception there (E11's duplicate-row
  refusal, `gn_e11_scene.py:83`, included) skips that save, and nothing on the way out saves (E11's `finally` blocks,
  `gn_e11_scene.py:143-146` and 174-175; `fork_job`, 378-380; `main`'s `finally`, 273-276, so 281 is skipped too). Such a
  write can reach the bundle unsaved; the summary reads the saved meta file (`summarize`, 625-628), so it would lack it
  as well; the attempt's record, saved at 578 before the write, keeps its action. E11 is unaffected: every S1 and S2
  attempt recorded action `done`, every process settled (S1's two deferred ones in S2), every summary null.
- **The draft correction note to the 2026-12-13 note's item (g)** (not committed; Dace decides). It departs from the
  wording Dace asked for in one point (standing rule 8): the summary reads the saved meta file, not the job's in-memory
  meta, so its nulls are not evidence on their own; the attempts' saved actions are. The draft:
  > - **2026-12-14, a correction to the note of 2026-12-13, item (g): when the runner's drop and stop writes reach the
  >   saved meta.** Two of the four writes are saved at once: `gn_e7_scene.py:239` by `save()` at 240, and `:250` by
  >   `save()` at 251. `:594` (`dropped`) and `:596` (`stopped_17i`) are saved only at `:613`, after the process's rows are
  >   written (597-612). An exception there (in a row's record, its npz2ply record or its append, which in E11 refuses a
  >   second row of a config, `gn_e11_scene.py:83`) skips that save, and nothing after it saves: E11's wrapper's `finally`
  >   blocks (`gn_e11_scene.py:143-146`, `174-175`), `fork_job` (378-380) and `main`'s `finally` (273-276). The meta file,
  >   and so the bundle, would then lack the key. The session summary would lack it too: it reads the saved meta file
  >   (`summarize`, `gn_e7_scene.py:625-628`), not the job's in-memory meta, and copies both keys at 639. The attempt's
  >   record, saved at 578 before the write, keeps its action. E11 is unaffected: every S1 and S2 summary records both
  >   keys as null, no attempt in any S1 or S2 meta records a drop or stop action (every one is `done`), and every
  >   process settled (S1's two deferred ones in S2). No change to the runner or to `e11.py`.
- **2a.** `core.autocrlf` is true at the system level (`C:/Program Files/Git/etc/gitconfig`) and unset at the global and
  local levels; `core.eol` is unset. `.gitattributes` (root): `kaggle/gn_*/** -text`, `kaggle/*.ipynb text eol=lf`,
  `kaggle/gate.sh text eol=lf`, `audits/** -text`; `bench/gn/fixtures/.gitattributes`: `*.npz binary`;
  `paper/figs/out/.gitattributes`: `*.pdf binary`, `*.png binary`; no `.git/info/attributes`.
- **2b.** Committed files a checker or test hashes or compares byte for byte: the two E29 outputs
  (`check_s35.py:38-39, 170`, through `test_gn.py:10043-10044`; `i/lf`, no attribute: the only ones at risk); the
  notebooks `kaggle/gn_e5s_preflight.ipynb` and `gn_e5_bench_S1-S3.ipynb` (`test_gn.py:6561, 7328`; `text eol=lf`); the
  E6 and E7 bundles (`check_s21.py:74`, `check_s23.py:76`, `bench/check_e7_ingest.py:230-238`, `test_gn.py:8967-8968`;
  `-text`); the fixture tensors (`test_gn.py:394`; binary). CRLF-normalizing by design: `test_gn.py:7726` and 9549 (the
  identity pins), `bd_sensitivity.py:76-78`, `test_gn.py:4583-4584`.
- **2c.** The repository: 180.54 MiB in 2 packs and 20.08 MiB loose (720 objects). A fresh clone of the fork's
  `bench/gn-vq` (`94f9ac1e`) with `-c core.autocrlf=true`, on F: outside the repository: the two E29 outputs check out
  as CRLF (sha256 `77f63311` and `5abf37c4`; `check_s35` wants `284dd551` and `c669c6d9`). The gate's suite run there
  directly: 297 passed, 4 failed, 0 skipped. `test_section_35` fails on the two E29 outputs' hashes; the other three are not
  about line endings: `test_section_29_scene_heterogeneity`, `test_section_30_scene_selection` and
  `test_check_s30_scan_scope_frozen_to_e0_e4q`. `check_s29` and `check_s30` compare `git log`'s `%h` with 8-character
  hashes, and `%h` takes git's automatic length: 8 characters here (22,475 objects, upstream's history included) but 7
  in any fresh clone of the fork (14,467 objects for `bench/gn-vq`, 14,508 for its six branches and the tags, under
  git's 16,384 threshold), so every fresh clone of the fork fails them (`1ae0c05` for `1ae0c05b`).
- **2d. Proposed `.gitattributes` lines (not committed):**
  ```
  # E29's break-even outputs (774b9f19): bench/gn/check_s35.py hashes their bytes, so they are stored and checked out
  # byte for byte (no EOL conversion), whatever a clone's core.autocrlf
  kaggle/e29_breakeven/** -text
  ```
  Applied in the clone, with the two files checked out again, `git ls-files --eol` changes only their two lines (`w/crlf
  attr/` to `w/lf attr/-text`; the index column identical for all 2026 tracked files). `git add --renormalize -n .`
  (git 2.54) lists 2024 of the 2026 paths, changed or not, so it cannot list nothing; the real renormalize, run in the
  throwaway clone, staged only `.gitattributes` and left the two E29 blobs as they are. The suite with the proposal
  applied: 298 passed, 3 failed: `test_section_35` passes, the three
  `%h` failures remain; with `core.abbrev=8` set in the clone, those three and `test_section_35` pass (4 passed). A fix
  for `%h` (pinning its length, `--abbrev=8`, or comparing full hashes) is not made: report only. Claude Code's safety check blocked the removal of the clone, `F:\e13_eolclone\` (418 MB):
  Dace's to delete; its logs are in `F:\e13_dryrun\eol_clone_logs\`.
- **Memory and C: (2026-12-13/14):** twice C: fell to tens of MB (63 MB, then 185 MB) as the pagefile on C: grew to
  about 6.3 GB under commit charge from other applications (a browser, Discord, a game); each time Claude stopped before
  heavy work and Dace freed space or memory. Before a gate or a full suite: check C:'s free space and the commit charge.
- **This entry** is committed alone through `gated_commit.py` and pushed after the ancestor check.
- **Next action:** see the top summary.
- **Scratch for Dace to delete:** `F:\e13_eolclone\` (the line-ending clone), `F:\e13_dryrun\` (the dry run's and the
  clone's logs, snapshots and outputs), `F:\e11_s2_work\` (the
  audit is closed; it holds the corrected input contract), `F:\e11_s1_work\`, `F:\e11_preflight\`,
  `F:\pytest_tmp\pytest-of-Dace\`, `F:\pytest_tmp\rule6_dev1` to `rule6_dev3`, and the Downloads copies of
  `E11_bundle_S1.zip` and `E11_bundle_S2.zip` (both archived in `F:\bundles_archive\`).

### The item (g) correction, E29's line endings and the short hashes; the fresh-clone verify (2026-12-18/19, Dace's steps 1-6)

Dace confirmed that no Kaggle session was running and decided the previous entry's three items: the draft correction
note goes in with one sentence replaced; the `.gitattributes` proposal goes in; `%h` is replaced by `%H` cut to 8
characters. Every commit went through `kaggle/gated_commit.py`, each gate passing on its first try (no retry, 0 skipped).

| Commit | What | Gate |
|---|---|---|
| `97f4b885` | FINDINGS' process notes: the dated note of 2026-12-18, alone. (a) The item (g) correction: the previous entry's draft word for word, its "E11 is unaffected" sentence replaced by Dace's (attempts first, every one `done`, saved at :578 before the writes; the summaries' nulls "consistent with the attempts, though the summary reads the same saved file"); labelled (a), keeping the draft's date. (b) The fresh-clone fixes, as below. Its FINDINGS lines are those of `baaf465f`, each with a quoted anchor (each checked to occur once there); it adds 45 lines after line 287 | 301 |
| `64dd76fb` | `.gitattributes`: `kaggle/e29_breakeven/** -text` with Dace's two comment lines (the blobs unchanged: `i/lf w/lf attr/-text`); `test_gitattributes_byte_exact_and_lf_files` (`git check-attr text eol`: `-text` on the two E29 outputs and on `kaggle/gn_e6/S1/gn6/gn5_env_S1.json` and `kaggle/gn_e7/S1/gn7/gn5_env_S1.json`; `text eol=lf` on `kaggle/gn_e5s_preflight.ipynb` and `gn_e5_bench_S1-S3.ipynb`; each path asserted to exist) | 302 |
| `0a9bd70f` | `check_s29.py:54` and `check_s30.py:70`: `--format=%H %ad`, the hash cut to `[:8]` in `first_commit`, nothing else (no stored value; check_s30's `E0_E4Q_DIRS` untouched); `check_s26.py:484` (`declaration_commit`) and `:1032` (`bundle_commits`): `%H`, `[:8]`, `--abbrev=8` dropped; `test_short_hashes_independent_of_git_abbreviation` (core.abbrev forced to 7 and 12 through `GIT_CONFIG_COUNT/KEY/VALUE`, `%h` first checked to come out at that length; check_s29, check_s30, and check_s26's two helpers against section 26's sources) | 303 |

- **e11's output line, skipped (Dace's rule: "if neither fixes it, report and skip"):** `bench/gn/e11.py` has no default
  output (`--out` is required, `e11.py:437`; `e11.py:5` and "While E11 S1 runs" give only "a path outside the
  bundles"). E11's bundles are already under `kaggle/gn_*/** -text`. If e11's output is ever committed, its folder gets
  its own line, declared first.
- **The short-hash search** (`bench/`, `kaggle/`, `paper/`, `tests/`; `%h`, `--short`, `--abbrev`, `rev-parse --short`,
  and also `%p`, `%t`, `--oneline`), as of `64dd76fb`:

  | file:line | occurrence | compared with a stored value? | action |
  |---|---|---|---|
  | `bench/gn/check_s29.py:54` | `--format=%h %ad` | yes (section 29) | fixed, `0a9bd70f` |
  | `bench/gn/check_s30.py:70` | `--format=%h %ad` | yes (section 30) | fixed, `0a9bd70f` |
  | `bench/gn/check_s26.py:484` | `--format=%h --abbrev=8` (`declaration_commit`) | yes (`c95c369f`) | fixed, `0a9bd70f` |
  | `bench/gn/check_s26.py:1032` | `--format=%h --abbrev=8` (`bundle_commits`) | yes (section 26's sources) | fixed, `0a9bd70f` |
  | `kaggle/gated_commit.py:214` | `rev-parse --short HEAD` | no (printed in its message) | listed |
  | `kaggle/gate.sh:22` | `git status --short` | no (not a hash) | listed |
  | `tests/test_cpp.py:405` | `%t` in `NINJA_STATUS` | not git | listed |

  check_s26's two already gave 8 characters under any core.abbrev (`--abbrev=8` on the command line wins over
  core.abbrev; checked at 7 and 12); Dace's rule (a stored value is compared) still applied, so the fix only removes
  git's lengthening of an ambiguous prefix. Under core.abbrev 7 and 12 the old `%h` reading failed 9 checks in check_s29
  and 6 in check_s30 (a scratch script, not committed); the new one 0.
- **Step 4, the verify (not the gate):** `git clone --no-local --single-branch -b bench/gn-vq -c core.autocrlf=true`
  of `F:\gsplat` into `D:\verify_20261218\gsplat`, then `core.abbrev=7` (E: refused a folder at its root; on F: the clone
  would have left under 2.5 GB). HEAD `0a9bd70f`, 14,488 objects in one pack, 254 MB (the folder 429 MB with the suite's
  scratch); `%h` of `1ae0c05b` there is `1ae0c05`; the E29 outputs check out `w/lf attr/-text`, sha256 `284dd551...` and
  `c669c6d9...` (check_s35's). The suite run there (the venv's python, `GN_OGC_SRC` and `GN_C3DGS_SRC` as `gate.sh`
  sets them, scratch on D:): the first run was stopped by Claude's C: watcher at about 30% (128 passed, none failed;
  C: 0.48 GiB); after Dace freed memory and the machine restarted (boot 2026-12-19 12:08): **303 passed, 0 skipped,
  0 failed** (515.9 s; `D:\verify_20261218\suite_20261219_140332.log`, junit `suite2.junit.xml`). Left for Dace to
  delete.
- **Step 5:** pushed `baaf465f..0a9bd70f` (ancestor check against the live fork head; fast-forward).
- **Memory and C: (2026-12-18/19), measured:** before the first gate C: had 2.11 GiB free and the commit charge was
  18.95 of 20.58 GB (other applications: a browser 4.6 GB, WSL 2.9 GB, Discord, Docker). A gate or the full suite added
  about 2.5-2.9 GB of commit at its peak. Past the commit limit Windows grows the system-managed pagefile on C:, which
  does not shrink before a restart: gate 1 took it from 4.8 to 6.8 GB (C: 0.51 GiB at its lowest); gate 2 peaked at
  21.71 of 22.59 GB (C: 0.48 GiB). Claude stopped before gate 3 (commit 20.4-20.6 of 22.6 GB, C: 0.48 GiB); after Dace
  freed memory (C: 3.55 GiB, commit 15.88 of 19.56 GB) gate 3 passed (C: 2.00 GiB at its lowest) and the verify's
  first run was stopped at C: 0.48 GiB; after the restart (C: 4.30 GiB, commit 10.43 of 19.19 GB) the rerun peaked at
  17.54 GB, C: at 3.49 GiB. During each gate and suite run a watcher (a scratch script, not committed) recorded the
  lowest C: and the highest commit and stopped only Claude's own pytest if C: fell under its floor.
- **Open item (Dace, 2026-12-18):** before any later run of `gn_e7_scene.py`'s process loop (E9 if it uses it):
  `save()` right after the writes at `:594`/`:596`, note first.
- **This entry** is committed alone through `gated_commit.py` and pushed after the ancestor check.
- **Next action:** see the top summary.
- **Scratch for Dace to delete:** `D:\verify_20261218\` (429 MB: the verify clone, its logs and scratch); still there
  from earlier: `F:\e13_eolclone\`, `F:\e13_dryrun\`, `F:\e11_s2_work\`, `F:\e11_s1_work\`, `F:\e11_preflight\`,
  `F:\pytest_tmp\pytest-of-Dace\`, `F:\pytest_tmp\rule6_dev1` to `rule6_dev3`, the `tmp*` folders in `F:\pytest_tmp\`
  (Python temp folders from test runs), and the Downloads copies of `E11_bundle_S1.zip` and `E11_bundle_S2.zip` (both
  archived in `F:\bundles_archive\`).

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

### E7 blind dry run on the real bundles (2026-10-26; no code change, no commit of outputs)

- **What ran:** `bench/gn/e7.py` (through its own `main`) and `paper/figs/e7_t4_primaries.py`, `e7_t5_secondaries.py`,
  `e7_f6_deltas.py`, `e7_f7_arm_curves.py` (room) over `kaggle/gn_e7` (S1-S6), every output in a scratch directory
  outside the repository, deleted afterwards. Nothing numeric was shown; `git status` stayed clean.
- **Results (structure only):** exit 0, no exception. Both primaries `incomplete` ("rows missing after the rerun": the
  six primary rows of each run scene's unrun `p1`, all 24 of truck's). `n` is 7: truck is in `es.SCENES`, not dropped,
  with no rows. 45 rows merged per run scene, every carried copy identical (no `BundleConflict`), one session and one
  image per scene. The four scripts wrote every expected file (T4: csv + 2 tex; T5: csv + tex; F6 and F7: csv, pdf,
  png). Only warnings: `ResourceWarning: unclosed file` at `e7.py:398`, `:409`, `:418`, `:449`.
- **Real against synthetic bundles:** the tests' bundles are one `S1/gn7/` with five columns and both halves of all
  seven scenes, and no metas. The real ones are six cumulative bundles (9-19 files), 70 columns, an `uncompressed` row
  per scene (not in `config_keys`, skipped by `scene_data`), metas (one per bundle carrying the scene), seed-1 halves
  absent and one scene with no rows. drjohnson's CPU images and the `images` / `images_2` sets are only in the metas,
  which `e7.py` reads for drops only. Every file is ASCII, so the Windows default decoding is harmless today.
- **Procedure for any later blind run:** always pass `--out` outside the repository (without it the CLI writes
  `gn7_verdict.json` into the bundle root, `kaggle/gn_e7`), and redirect stdout (the CLI prints `Delta_bar` and `SE`,
  `e7.py:450-455`). The figure scripts take `--out` and refuse `paper/figs/out/` for any root but `kaggle/gn_e7`
  (`e7_figdata.check_out`).
- **Can S8-S11 raise `BundleConflict`?** Not on the normal path (read 2026-10-26):
  - `e7.load` (`e7.py:405-416`) keys every results row by (scene, config), `uncompressed` included (the check is not
    restricted to `config_keys`), and refuses two different rows of one attempt by whole-row comparison (`old[2] !=
    row`, every column, timestamps and times too). So a recomputed row could never pass.
  - A seed-1 session does not recompute the `uncompressed` row: `uncompressed_row` returns at once when the restored
    CSV holds it with status `ok` (`kaggle/gn_e7_scene.py:343-345`), and every run scene's is `ok`. The harness reruns
    for the GN cache (`:361-371`) but not that row.
  - The seed-1 half runs only `p1`, `j-1_p1`, `j+1_p1` (`gn_e7_scene.py:378`, `e7_scenes.half_processes`,
    `kaggle/e7_scenes.py:122-128`), whose configs no seed-0 process writes; rows are appended (`append_row`,
    `gn_e7_scene.py:113-119`), and the only rewrite (`take_rows`, `:401-418`, called at `:458`) removes rows of the
    current session's own deadline-cut attempt.
  - **When it would fire:** if a seed-1 session's restore missed the scene's CSV (no bundle dataset), the job would
    write a fresh CSV with a new `uncompressed` row, which differs by construction (timestamp, `eval_ii_time_s`,
    session), so `load` would raise: loud, not silent. Also if a restored `uncompressed` row were not `ok`.
  - **Precedent:** none in E5 or E6. In every E5 and E6 bundle each scene's rows come from one session; duplicated
    rows across bundles are carried copies, all equal (checked 2026-10-26). The only split-scene precedent is E7's dry
    run on the stand-in (room S1 -> S10; `e7.py` over S1, S5, S10 without a conflict).
  - **PREREG is silent** on conflicting rows: the refusal is code only (E5's combiner, `bench/gn/e5_verdict.py:10`,
    reused by `e7.py`). If it ever fires, the smallest remedy is a dated note (alone) saying that a row outside
    `config_keys` (`uncompressed`, which the verdict never reads) is kept from the bundle that first committed it, or
    that the conflict check covers `config_keys` rows only. Not written; Dace decides if needed.
- **Resolved by Amendment 20 note 5 (`200c6bcf`), below.** Was open, needs Dace's decision before S8's ingest: Amendment 20 notes 3-4 require each carried scene's
  `gn5_meta_<scene>.json` and `gn5_results_<scene>.csv` to be byte-identical to the bundle that first committed them.
  A scene whose seed-1 half runs in the session (kitchen and playroom in S8; bonsai and counter in S9; room and truck in
  S10; drjohnson in S11) is restored and extended, so its files cannot be byte-identical: rows are appended to the CSV
  and the meta is rewritten. Without a code change, the restored CSV's bytes stay a prefix of the extended CSV (rows
  are only appended), so a check for "the first bundle's CSV is a byte prefix of this one, and the meta's seed-0
  process records are equal" would verify the substitute in the same spirit. This changes how note 3's verification
  reads for those scenes, so it would be a dated note committed alone (not written).
- **Open items, deferred until after S11** (`bench/gn/e7.py` is a run-path file under the code-identity rule):
  1. `e7.py:448`: `--out` defaults into the bundle root (inside the repository). Proposed: make it required.
  2. `e7.py:398`, `:409`, `:418`, `:449`: `open` without `with` and without `encoding=` (ResourceWarnings; the platform
     default decoding). Proposed: `with open(path, encoding="utf-8") as f:` (CSV keeps `newline=""`).

### Amendment 20 note 5 and the ingest checker (2026-10-26)

- **Dace's decisions on the draft:** carried processes (note 2 c.7) in scope; a new `stopped_17i` naming a process the
  session ran passes and is recorded at ingest; `note_ii`'s `geometry`, `orbit_reference` and `coverage` report only
  (no reader in `bench/gn/e7.py`, `e5.py`, `e5_verdict.py`, `kaggle/e7_scenes.py` or `paper/figs/e7_*.py`: grep, no
  hit); `c3dgs_build` must be equal (its four keys `ok`, `failed_step`, `missing`, `path`, one value in all 21 S1-S6
  metas).
- **Validated on the dry run first** (`bench/gn/dryrun/dryrun_gn_e7.py` with `GN_DRYRUN_KEEP=1`, temp on F:, log
  `F:\pytest_logs\dryrun_20261026_141249_e7_keep_note5.log`, exit 0; no code change): the checker on S10's bundle
  against S1 and S5 passed every check of note 5 for room (extended) and byte identity for counter (carried), except
  `c3dgs_build`, whose `path` differs only because the dry run gives each session its own output directory. **Revision
  (in the note as committed):** `c3dgs_build`'s `ok`, `failed_step` and `missing` must be equal, its `path` is report
  only. Report-only differences on the dry run: `c3dgs_build.path`, `deadline`; all other report-only keys equal. The
  dry run cannot exercise the INRIA fetch record, a real GN cache, a cuda -> cpu retry, a deadline cut, a 17 i stop, a
  carried process or a `derived` OGC source.
- **Commits:** `200c6bcf` Amendment 20 note 5, alone (gate `gate_20261026_142603_a20_note5.log`, 227 passed);
  `e8a9baff` `bench/check_e7_ingest.py` and its test (gate `gate_20261026_142924_check_e7_ingest.log`, 228 passed).
- **The checker** is standard library only (import trace: 45 modules, none from the repository) and lives outside the
  code-identity rule's paths (`kaggle/*.py`, `bench/gn/*.py`, which git's pathspec matches at any depth); no run-path
  module imports it. `17161955..HEAD` over the rule's paths still lists only `bench/gn/test_gn.py`.
- **On the real bundles:** S2-S6 each checked against the bundles before them: every check passes (exit 0), every
  carried scene byte-identical.
- **The ingest procedure from S7 on:** unzip the bundle outside the repository, then
  `.venv/Scripts/python.exe -I bench/check_e7_ingest.py <unzipped>/gn7` (defaults: `--committed kaggle/gn_e7`, `--plan
  kaggle/e7_sessions.json`); exit 0 is required before the bundle is committed. It prints check names with pass / FAIL
  / report-only, never a value. Carried scenes: byte identity (notes 3-4). From S8 to S11 (and for any carried process),
  the extended scenes follow note 5; a report-only difference and a new `stopped_17i` are written into the session's
  HANDOFF entry. **From S9 on (note 6, `9dbbe860`; checker `0a639a68`), both compare against each scene's reference
  copy, the latest committed bundle holding it, which each scene's line names.** Every new blob must equal its zip
  entry (from `c8ba01f3`). The other checks (sha256 and size of the zip, the code-identity rule, the file list,
  mechanics) are unchanged.

### Paper work (2026-10-26; paper tooling only, no run-path file)

Every commit gated (`.venv`, pipefail, kept log, `GN_OGC_SRC`), fast-forward pushed; the run-path diff
`17161955..HEAD` lists only `bench/gn/test_gn.py` throughout.

- **`ebca45d1`:** `paper/tex/sec_related.tex` (Related work, new, input after Section 1 in `main.tex`) and
  `sec6_limits.tex` (Limitations, from FINDINGS / CLAIMS IDs only).
- **`d4e82382`:** CLAIMS B5 and Section 4.4 worded alike (Option B: "consistent with codebook use, not regularisation",
  two development scenes).
- **`7c345e1d`:** no correspondence in the paper: the correspondence sentence removed from Related work; Section 2's
  licence sentence rests on the public `LICENSE` of OGC's repository at `49ccae72` (PolyForm Noncommercial License
  1.0.0, read in the local clone, nothing copied) and cites the repository (bib entry `pietroszek2026ogccode`, checked by
  `git ls-remote`). CLAIMS E12 unchanged.
- **`a559a558`:** Related work's C3DGS description checked against its paper (arXiv 2401.02436, Secs. 4.1-4.3, Apps. E,
  F) and its code at `2a234af5` (cloned to scratch): sensitivity is the gradient of the rendered images' energy, not
  error, max over a Gaussian's parameters; zero-sensitivity pruning; shape as normalised covariance with a scale factor;
  8 bits except positions (16-bit float); Morton order and DEFLATE; sources in each line's comment.
- **`7fd3912b`:** 14 references added to `references.bib`, each with its sources in a comment (arXiv API for titles and
  authors; Crossref DOI records or the venue's proceedings page for venue, year and pages; DBLP and OpenReview were
  behind bot challenges): Bagdasarian (3DGS.zip), Lee (Compact 3DGS), Navaneet (CompGS), Girish (EAGLES), Chen (HAC),
  Fan (LightGaussian), Papantonakis, LeCun (OBD), Hassibi-Stork (OBS), Choi, Dong (HAWQ), Frantar-Alistarh (OBC, the
  venue's two authors), Frantar et al. (OPTQ, ICLR 2023's title for GPTQ), Nagel (AdaRound). Scaffold-GS dropped (HAC's
  abstract does not name it as its base). No `\TODO{cite}` left.
- **`a8ecdbbe`:** Limitations: every sentence cites a CLAIMS row or Gap (OGC's unstated commit and ridge: Gap 12; the E7
  placeholder: Gap 3; seeded runs: E2, F10; the evaluation gap: E14, A9; the common limits block: A1).
- **`0eeb1d12`:** Section 2's four "CLAIMS common E5 limits" comments (parsed as row E5) point to A1.
- **`b8be2680`:** `paper/tex/check_tex.py` `cited_ids`: a CLAIMS row is cited only as its own `;`-separated item
  (optionally one parenthetical); any other ID-shaped token in a comment fails as ambiguous. Comments reworded (Section
  3's two "common E5 limits" to A1; Related work's prose mention of A4/A5). **Amendment items in comments are written
  without a word boundary before the item, e.g. `Am17 Note2C7`** (`Note2-C7` would still parse as row C7). Test in
  `test_gn.py`.
- **`ff1f134d`:** F2 stacked (identity, trace, Gram on top) with P1's diamond and, on the mean, +-1 SE (SD_pool /
  sqrt(n) = 0.004582 dB, equal to FINDINGS s25); the CSV adds each row's steps' sum and residual (|P1 - sum| 0.0011 to
  0.0058 dB per scene, 0.0020 on the mean: each BD integrates over its own pair's shared byte range), which the caption
  states. F4: panel (a) on fixed limits (0.003-0.010, 0.003-0.027) with y = x, 2x, 3x clipped and labelled inside,
  titles "(a) AC grid scale" and "(b) .npz size change after fine-tuning (%)"; F4 added to Section 4.5 with its caption
  (AC defined, one point one process). check_figs checks the new columns.
- **Paper state at `ff1f134d`:** 16 pages (MiKTeX `latexmk -pdf`, no undefined citations); `check_tex.py` 252 lines, 65
  result lines, 137 numbers, 0 failures; `check_figs.py` 1023 checks, 0 failures; pytest 228.
- **Open paper items:** the abstract and the introduction, after E7; Section 5.2 (E7's results), after S11 and E7's
  verdict; optional F4 nits (the y = x label sits near the C3DGS points; panel (b)'s y label repeats its title).

### E7 write-up skeleton and check_s26 (2026-10-29; no E7 value read)

- **Orientation:** the tree was clean and HEAD = `fork/bench/gn-vq` = `fc2218b2`. Dace reported no Kaggle session
  running (S7 waits for quota).
- **Nothing of E7 was read or printed:** no `per_scene_parts`, BD, P1, Delta or arm value. The real `kaggle/gn_e7` was
  touched only by `check_s26.py`'s refusal, a folder-presence and `git ls-files` check that opens no file. Every fill
  and check ran on stand-in bundles.
- **The exemption, confirmed before writing the checker:** "The code-identity rule for E7's ingest" (in "Amendment 20
  note 1 and E7's build") excludes `bench/gn/test_gn.py` and `bench/gn/check_s*.py` from the run-path files. Import
  trace 2026-10-29: importing `gn_e7_scene`, `e7`, `e7_scenes`, `e7_estimate`, `build_gn_e7_bench`, `e7_hooks` and
  `e4p_hooks` loads 1,702 modules, 86 from the repository, no `check_s*` and no `test_gn`. Only `test_gn.py` imports
  `check_s26` (grep over `kaggle/` and `bench/`).
- **Commits** (each gated: `.venv`, pipefail, kept log, `GN_OGC_SRC`, no dry run alongside; the checker and test were
  stashed during the first gate so it ran on exactly the committed tree):

  | Commit | What | Gate log | pytest |
  |---|---|---|---|
  | `c000fea8` | `kaggle/drafts/FINDINGS_s26_E7_DRAFT.md`, the skeleton, alone | `gate_20261029_193346_s26_skeleton.log` | 228 |
  | `e887d162` | `bench/gn/check_s26.py` and its test | `gate_20261029_193706_s26_checker.log` | 229 |
  | `01fcb946` | `paper/tex/sec5_finetuning.tex` Section 5.2 (design only); `kaggle/drafts/check_tex_prereg_items.diff` (proposed, not applied) | `gate_20261029_194658_s26_sec52.log` | 229 |

- **The skeleton** (`kaggle/drafts/FINDINGS_s26_E7_DRAFT.md`, marked DRAFT): a summary paragraph, a Sources entry and
  "## 26. E7: ...", with a placeholder (a name in angle brackets) for every number Amendment 20 f, h and notes 1-5 say
  gets reported:
  - both primaries per scene;
  - the noise and `SE` = `SD_pool` / sqrt(n);
  - superiority and the TOST at delta = 0.07 dB, each with Holm's order, criteria and critical values, plus
    descriptive two-sided / TOST p-values with their Holm adjustment (a restatement of criterion 3 and of the margin
    at the position tested; the checker asserts the two agree);
  - the `SE_BD` reading and the fragile flag;
  - section 25's corrected standard error beside E7's (20 b);
  - secondaries g.1-g.8: the `*_own` rows in g.3 and g.7, the replicate in g.6;
  - drops, 17 i reruns and stops;
  - sessions, images, half and process timing against note 1 and Note 4 (a).

  20 h's readings are read from PREREG's outcome table, not retyped. Each block quotes the PREREG lines it reports, as
  `` `kaggle/PREREG_GN.md:N`: «...» ``, and the checker verifies every quote against that line. A placeholder index
  (outside the three parts) lists each placeholder with its PREREG lines.
- **`bench/gn/check_s26.py`**, built like `check_s21`/`check_s25`:
  - **Modes:** `--fill SKELETON --out F`, check (default `kaggle/FINDINGS.md`, or `--findings F`) and `--print`;
    `--root` defaults to `kaggle/gn_e7`.
  - **Two computations:** the strings are `bench/gn/e7.py`'s (`verdict`, and `main`'s printed lines with `--out` in a
    temporary directory). Beside it is an independent recompute that imports none of `e7.py`, `e5.py` or `g2.py`:
    `numpy.polyfit` BD, the primaries, the noise, both Holm families, the outcomes, `SD_BD` and the fragile flag. Tool,
    recompute and the sessions' `per_scene_parts` must agree below 1e-9, and the outcomes must be equal.
  - **What it checks in the text:** every filled string present; every numeric token recomputed or a listed constant;
    no placeholder or DRAFT marker left.
  - **The refusal:** with the real root it exits 2 before reading unless all eleven `S#/gn7` folders exist and git
    tracks each.
- **Checker results on the stand-ins only:**
  - **E7 dry run's kept bundles** (`F:\tmp_e7dry\gn7_dry_9t3e7m2m\gn_e7`, S1/S5/S10, from the 2026-10-26 note-5
    validation; outside the repository):
    - fill, then check: 209 recomputed strings, 174 numeric tokens, 0 failures;
    - a planted digit (`Δ_bar` 0.019079527 -> ...528): 2 failures (string missing, token not recomputed);
    - a planted PREREG quote (Δ_cb's arms swapped): 1 failure;
    - the unfilled skeleton: 228 failures, placeholders left;
    - the real root: "6 of 11 S#/gn7 folders present, 6 tracked by git", exit 2.

    Both primaries are `incomplete` there (room and counter only), so the Holm rows are exercised only on the
    synthetic bundles.
  - **Synthetic seven-scene bundles** (test_gn's `_e7_rows`, as the figure test): pass. Delta_refit "equivalent; not
    superior", Delta_cb "superior and equivalent"; the p-values agree with the criteria.
  - **The test:** `test_check_s26_fills_and_checks_on_stand_in_bundles_and_refuses_the_real_root`. It covers the
    synthetic fill, the planted digit, quote and skeleton, the real root (refused while < 11 sessions, with `load` and
    `tool` patched to fail if called) and a ten-folder root. With `GN_E7_DRYRUN_BUNDLES` set to the kept dry run it also
    runs the dry-run fill and planted digit; both variants passed.
- **Section 5.2 (design only):**
  - **Contents:** question, arms R/G/CG/K/O, the replicate, the `*_own` rows, the guard, both primaries,
    superiority and the TOST at 0.07 dB, Holm, SE, the fragile reading, completeness, the outcomes' form, the
    secondaries and the eleven sessions. No result, no prediction.
  - **check_tex:** 274 lines, 66 result lines, 139 numbers, 0 failures (was 252 / 65 / 137); 17 pages, no undefined
    reference.
  - **The four `\TODO{verify}` lines** hold the PREREG-only numbers: delta 0.07 and the (7n + 9) // 10 count; Holm's
    family-wise 0.05; the critical values 2.841, 2.365, 1.895; the margin's 22% and 80% power. 0.07 and 22% occur in
    FINDINGS only by coincidence, so citing a section would not verify them.
  - **The proposed extension** (`kaggle/drafts/check_tex_prereg_items.diff`, `git apply --check` clean, **not
    applied**): a comment item `Am20 f` / `Am20 note 1` adds that PREREG item's text to the line's sources. An unknown
    item fails. A line citing amendment items and no FINDINGS section, with no result word and every number and count
    in those items, needs no CLAIMS row.
  - **The extension, validated on scratch copies:** the current tex gives 274 / 65 / 139 / 0 failures; one line is
    reclassified as design, `sec2_setup.tex:11`, whose "1.0" is in Am18 c and which still cites E12. With the four
    markers removed: 278 / 65 / 147 / 0 failures. Three planted failures caught: 2.842, `Am20 z`, `Am20 g` on the
    0.07 line. **Applied, with a guard, in `c8a7f70f`** (below).
- **Run-path diff** `17161955..HEAD` over the rule's paths lists `bench/gn/test_gn.py` and `bench/gn/check_s26.py`.
  The second is exempt as `bench/gn/check_s*.py`, so no run-path file is listed.
- **The check_tex extension, applied with a guard (`c8a7f70f`, Dace's decision; gate
  `gate_20261029_203836_check_tex_am_items.log`, 230 passed; the draft diff removed in the same commit):**
  - **The guard** (`paper/tex/check_tex.py`, line numbers at `5e189d0d`):
    - `design` is set at `:204`;
    - the item text is the only source on a design line, and every other line is checked as before, with items ignored
      (`:216-224`);
    - a result line citing only Am items fails with its own message (`:236-243`).
  - **Only Amendment 20 is a design source** (`DESIGN_AMENDMENTS`, `:93`). The diff as proposed fell short in two
    ways: it added item text to every line's sources, and it let `sec2_setup.tex:11` pass with E12 removed, since
    Am18 c also holds "1.0".
  - **Cites may name the exact PREREG lines,** `Am20 f (PREREG_GN.md:4064, 4066)`: the numbers must be on those
    lines, and a line outside the item fails.
  - **`sec2_setup.tex:11`, before and after:** a result line checked against E12, which it needs; with E12 removed
    it fails "states a result without a CLAIMS row" in both versions.
  - **Section 5.2's four markers are replaced** by `Am20 f` citations: 0.07 (`:4067`), the (7n + 9) // 10 count
    (`:4063`), 0.05 and Holm's order (`:4057, 4060, 4065`), 2.841 / 2.365 / 1.895 (`:4064, 4066, 4071, 4073`), 22%
    and 80% (`:4075, 4076, 4086`).
  - **check_tex:** 278 lines, 66 result lines, 147 numbers, 0 failures, no `\TODO{verify}` left.
- **Two later check_tex commits (2026-10-29; gates 230 passed each; paper tooling only):**
  - **`1705cd58`:** amendment items verify design numbers only in Section 5.2's file (`DESIGN_FILES`). In any other
    file an Am cite is an annotation only and the line is checked as without the extension. Gate
    `gate_20261029_210355_check_tex_design_files.log`.
  - **`5e189d0d`:** Section 5.2 moved verbatim into `paper/tex/sec5_2_e7design.tex` and `\input` at the same spot (the
    end of `sec5_finetuning.tex`), so that 5.1's results are outside `DESIGN_FILES = {"sec5_2_e7design.tex"}`
    (`check_tex.py:97`, applied at `:189`).
    - Both parts of the move are byte-identical to before (`cmp`). The PDF is 17 pages and 476,315 bytes both times,
      and `pdftotext -layout` gives identical output (836 lines, sha256 `422fd5e0...`).
    - check_tex reads every `*.tex` as its own file; failures name the `\input` file and its own line.
    - The test: the same Am20-cited design line passes in `sec5_2_e7design.tex` and fails in `sec5_finetuning.tex` and
      `sec2_setup.tex`.
    - check_tex 278 / 66 / 147 / 0 failures; gate `gate_20261029_224358_sec52_own_file.log`.
    - S7 ran this commit; it was the pushed head when S7 started.
  - **The test:** `test_paper_tex_amendment_items_verify_design_lines_only`.
- **After S11, the E7 write-up** (all from a clean tree at the ingest commit of S11). **Steps 2-6 are replaced by the
  procedure in "E7 S11": E7's results go in their own paper section, not Section 5.2's design file, and nothing runs until
  Dace lifts the blind rule.**
  1. Ingest S11 as usual (`bench/check_e7_ingest.py`, the code-identity rule).
  2. Run `bench/gn/e7.py` with `--out` outside the repository and stdout redirected (it prints `Delta_bar` and `SE`):
     `.venv/Scripts/python.exe bench/gn/e7.py kaggle/gn_e7 --out <scratch>/gn7_verdict.json > <scratch>/e7_stdout.txt`.
  3. Fill the skeleton: `.venv/Scripts/python.exe bench/gn/check_s26.py --fill kaggle/drafts/FINDINGS_s26_E7_DRAFT.md
     --out <scratch>/s26_filled.md`.
  4. Check it: `.venv/Scripts/python.exe bench/gn/check_s26.py --findings <scratch>/s26_filled.md` must print 0
     failures. Prose may be reworded around the values; every number stays a filled string. Rerun after each edit.
  5. Move it into FINDINGS: the summary paragraph after section 25's, the Sources entry after "- Section 25:", the
     section at the end. Then `check_s26.py` with no arguments must print 0 failures. Add
     `test_findings_section_26_numbers_recheck_from_the_repo` beside s25's, `git rm` the draft, gate, commit.
  6. Then the paper: Section 5.2's results from section 26 (CLAIMS rows first; a result line needs its CLAIMS row,
     never an Am item). Also the deferred `e7.py` fixes (`--out` required, `open` with
     `with`/`encoding`), which are run-path and allowed once no session remains.
- **Next action: unchanged, create "E7 S6 bundle", then run E7 S7 on Kaggle** (see "E7 S6 (2026-10-26)").

### Open items (E0-E4q: closed; E4: withdrawn; GN-VQ retired; E5p: closed, FINDINGS section 18; E5s: both sources ok; Amendment 17 Notes 1-4 and E5's build: done; E5 S1-S3: done; E5 passed, FINDINGS sections 19-20; Amendment 19, note 1 and its erratum, E6's code and dry run: done; E6 S1-S3: done; E6 part (b) passed, FINDINGS sections 21-22; E6 part (a), FINDINGS section 23; E6 closed; next: none queued)

- ~~**Run E0 on Kaggle.**~~ **Done (2026-09-20): G0 passed.** The bundle is committed unchanged in
  `kaggle/gn_e0/gn/` and FINDINGS section 8 quotes it. Nothing in E0 is left to run. The session took
  about 41 minutes of timed steps with the two jobs in parallel.
- ~~**Run E1 on Kaggle.**~~ **Done: G1 failed** on the size rule, all six seeds (FINDINGS section 9,
  `kaggle/gn_e1/gn1/`). Not amended (Amendment 7 a).
- ~~**Run E2 on Kaggle.**~~ **Done: G2a passed** (FINDINGS section 10, `kaggle/gn_e2/gn2/`). The bundle
  is committed unchanged, its BD measures are checked (`kaggle/gn_e2/bd_sensitivity.json`), and the
  measured runtime is in the decision index above. Nothing in E2 is left to run.
- ~~**E2 questions the committed bundle will answer.**~~ **Answered:** all 11 checkpoints and sort caches
  were in the run-5 output, with the pinned sha1s; no job was skipped by the start cutoff, the
  exploratory phase included; the Tanks & Temples jobs at data factor 1 took 2,940.3 s (truck) and
  2,985.3 s (train); eps = 1e-2 took 20 iterations at K = 1,024, 15-20 at 4,096, 12-15 at 16,384 and 9-10
  at 65,536 (FINDINGS section 10); the run-5 wheel's key still matched (install 169.3 s, no build).
- ~~**Run E2b on Kaggle.**~~ **Done (2026-09-25):** fidelity criterion `works`, garden control held,
  PSNR criterion `does not work`; all 8 `rho = 0` cells `identical` to E2's `gn_vq`. The bundle is
  committed unchanged in `kaggle/gn_e2b/gn2b/` (`a3c0099a`), FINDINGS section 11 quotes it, and the
  measured runtime is under "E2b notebook". Nothing in E2b is left to run.
- ~~**FINDINGS section 11 must follow Amendment 10 f.**~~ **Closed:** section 11 says the floor works
  only "in fidelity terms", and only because both `verdicts.fidelity` (`works`) and
  `verdicts.garden_control` (true) hold in `gn2b_e2b.json`. The PSNR criterion is reported alongside
  with the cross-term caveat and supports no such claim. The rule (Amendment 10 f, `0d180360`) still
  governs any later write-up of E2b.
- ~~**Run E2c on Kaggle.**~~ **Done (2026-09-26): G2c passed** (FINDINGS section 12, `kaggle/gn_e2c/gn2c/`,
  `b1163f24`). The measured runtime is under "E2c notebook". Nothing in E2c is left to run.
- ~~**Run E3p on Kaggle.**~~ **Done (2026-09-27/28):** no step out of memory; the C3DGS check failed at the
  venv (FINDINGS section 13, `kaggle/gn_e3p/gn3p/`, `25f2133a`). The measured runtime is under "E3p notebook".
- ~~**Run E3q attempt 2.**~~ **Done (2026-09-28/29):** all three rows `ok`, one chunked `eigh` and one chunked `det`
  per run on 281,237 matrices with no refusal (`kaggle/gn_e3q/attempt2/gn3q/`, `a6c6f725`; FINDINGS section 14,
  `6568cf25`). The measured runtime is under "E3q notebook". Nothing in E3q is left to run.
- ~~**E3q attempt 1 failed; the fix is in, and attempt 2 is ready to run.**~~ Kept for the record: C3DGS **built and imported** and **both
  runs (`c3dgs_ft0`, `c3dgs_ft5000`) failed** in `compress.py`, in `extract_rot_scale` (`utils/splats.py:29`).
  The cause was a cuSOLVER batched-eigen workspace refusal on `torch.linalg.eigh` of one float32 batch of 3x3
  matrices, `CUSOLVER_STATUS_INVALID_VALUE` from `cusolverDnXsyevBatched_bufferSize`, E0's failure class
  (`kaggle/gn_e3q/attempt1/gn3q/`, `59303486`; see "E3q notebook", attempt 1). **Done:**
  1. the bundle, unchanged, in `kaggle/gn_e3q/attempt1/`;
  2. the diagnosis: the batch is the 4,096 codebook entries plus the kept splats, up to 1,030,604 on train, and
     `R.det()` runs on the same batch; see the decisions above;
  3. Amendment 13 g (`0b11f7ab`);
  4. the wrapper's `ChunkedLinalg` for `eigh` and `det`, its tests, the dry run, and the notebook, which now
     writes `E3q_bundle_2.zip`.
- ~~**Run E3r.**~~ **Done (2026-09-30):** every step ran, nothing failed (`kaggle/gn_e3r/gn3r/`, `9c28cc89`; FINDINGS
  section 15, `2eb091f9`; `bench/gn/check_s15.py`, `5fda2ea7`). The measured runtime is under "E3r notebook". Nothing
  in E3r is left to run.
- ~~**E3r's open questions.**~~ **Answered in section 15** (and "E3r results, section 15 and check_s15" above):
  1. **The geometry SHA-1s** differ in all 10 runs, the probe's (`8f72f4ea`) and `gnvq_k4096`'s (`f8641bfb`)
     included. The cause is nondeterminism on the GPU, not the inject path: no global draw lies between the two VQs,
     and C3DGS's own colour codebook already differs from a bit-identical input.
  2. **The stopping rule:** all 9 GN-VQ runs (7 CV, 2 injected) stopped at `max_iters` (20), still falling. E3p's train
     runs took 8-9 iterations, and E2c's at K = 4,096 13-19, all stopping at the rule; not like-for-like.
  3. **`pruned_trace_check`:** 13,627 pruned splats have `tr > 0`, and 38 unpruned ones `tr = 0`. The trace share of
     the 13,627 is not recoverable: the metric cache was not bundled.
- ~~**Next: draft Amendment 15.**~~ **Done (2026-10-01):** `573142ac`, docs only; its decisions are under "Amendment 15
  (`573142ac`, 2026-10-01): decisions" above.
- ~~**Amendment 15 g.2.**~~ **Done (2026-10-01):** note i (`85b43cff`), its scripts (`15f263a7`); note ii (`fcd1914f`).
- ~~**Amendment 15 g.3.**~~ **Done (2026-10-01):** E4p's code, tests and dry run (see "Notes i and ii, and the E4p
  build" above and "E4p notebook").
- ~~**Run E4p on Kaggle.**~~ **Done:** bundle committed data only (`60c4839b`), checked against Dace's readings in chat.
- ~~**Next: draft FINDINGS section 16 (E4p) and `bench/gn/check_s16.py`.**~~ **Done (2026-10-02):** `75c53e09`, `82d70578`.
- ~~**Then: draft Amendment 16.**~~ **Done (2026-10-02):** `1f0b7e15`; E4 withdrawn, E4q registered.
- ~~**Next: treehill's header read.**~~ **Done (2026-10-02):** Amendment 16 note i (`de49bd24`, scripts `e418fd75`):
  treehill runs, its images on the CPU from the start.
- ~~**Then E4q's code.**~~ **Done (2026-10-02):** `8293223f`, `9db4cf8b`, `058b12c5` (see "Note i and the E4q build").
- ~~**Run E4q on Kaggle.**~~ **Done (2026-10-02):** bundle `1d986d1a`; FINDINGS section 17 (`290ca395`) and check_s17
  (`87275d9a`).
- ~~**Then the gate amendment.**~~ **Done (2026-10-06):** Amendment 17 (`b3923bfb`): GN-VQ retired; E5p and E5.
- ~~**E5p's code.**~~ **Done (2026-10-08):** `adaff9be`, `824ef452`, `bdd7ec55` (see "Section 17, Amendment 17 and the E5p build").
- ~~**Run E5p on Kaggle.**~~ **Attempt 1 (2026-10-08): no data** (OGC's repository unavailable; bundle `a56a0bcf`;
  Amendment 18 a).
- ~~**Amendment 18 and attempt 2's build.**~~ **Done (2026-10-09):** see "Amendment 18 and E5p attempt 2 (2026-10-09)".
- ~~**Run E5p attempt 2.**~~ **Done (2026-10-09): run, bundle committed (`8eadc81e`)**; the URL verified, every
  row ok. See "E5p notebook", "After the run".
- ~~**FINDINGS section 18 (E5p attempt 2).**~~ **Done (2026-10-10):** `9457b0c9`, checked by `bench/gn/check_s18.py`
  (`999f5107`).
- ~~**Amendment 18 e's pre-E5 note.**~~ **Done (2026-10-10):** E5s found the URL and the dataset ok (`631e3c7b`);
  Amendment 18 note 3 (`9bb5f1b8`): E5 may use both, and `derived` if neither verifies.
- ~~**The seven-scene feasibility note** (Amendment 17 e.3, with h's host memory).~~ **Done (2026-10-10):** Amendment
  17 Note 1 (`8cfbde58`), `bench/gn/e5_feasibility.py` (`0d82d013`).
- ~~**E5's build.**~~ **Done (2026-10-10):** Amendment 17 Note 2 (`4b92cba6`) and `46a4c099`-`7de7f690` (see "Amendment 17
  Notes 2-3 and E5's build"). No new chunking for memory was needed (Note 1).
- ~~**Amendment 17 Note 3, a correction to Note 1's host memory.**~~ **Done (2026-10-10):** `4f920bc0`, code `a04628e7`.
- ~~**Amendment 17 Note 4, the session assignment** (17 e.4).~~ **Done (2026-10-11):** plan A, `992a2a29`; code
  `48d01a60`, `3dcf7ae0`, `2e03d98d` (see "Amendment 17 Note 4 and its code (2026-10-11)").
- **Next, in order:**
  1. ~~**E5 S1**~~ **done (2026-10-12):** bundle `9a90dabb` (see "E5 S1 (2026-10-12)"); ~~**E5 S2**~~ **done
     (2026-10-12):** bundle `1710cc8a` (see "E5 S2 (2026-10-12)"); ~~**E5 S3**~~ **done (2026-10-13):** bundle
     `88b5ebed` (see "E5 S3 (2026-10-13)");
  2. ~~**E5 S2** (attach S1's output), then **E5 S3** (attach S1's and S2's); an S4 only if S3 leaves a deferred
     process (its notebook built then, Note 4)~~ **done:** S2 `1710cc8a`, S3 `88b5ebed`; no process was deferred, so no
     S4 (FINDINGS section 19);
  3. ~~the combined verdict, locally~~ **run (2026-10-13), not recorded** (`bench/gn/e5_verdict.py` over the
     committed bundles, Note 2 C5);
  4. ~~Dace's reading of the verdict; then FINDINGS section 19 (E5) and `bench/gn/check_s19.py`~~ **done
     (2026-10-13):** `de8690ca`, `63fe6de0` (see "FINDINGS section 19 and check_s19 (2026-10-13)");
  5. ~~the paper's claims ledger and FINDINGS section 20~~ **done (2026-10-13):** `ab2e808e`, `847e39ee`, `8258a0b1`,
     `67470710` (see "Paper prep: CLAIMS.md, E6's scope and draft, FINDINGS section 20 (2026-10-13)");
  6. ~~rework the Amendment 19 draft to E6's two parts; then its feasibility note (note 1), alone~~ **done
     (2026-10-13):** `f7716485`, `0f77b0de` (see "Amendment 19 and its note 1 (2026-10-13)");
  7. ~~E6's code (Amendment 19 g), then its dry run~~ **done (2026-10-13):** `9f79e414`-`3fb985b4` (see "E6's code
     and dry run (2026-10-13)");
  8. ~~E6 S1~~ **done (2026-10-14):** bundle `87cc6a59` (see "E6 S1 (2026-10-14)");
  9. ~~E6 S2~~ **done (2026-10-15):** bundle `94551278` (see "E6 S2 (2026-10-15)");
  10. ~~E6 S3; the part (b) verdict~~ **done (2026-10-18):** bundle `13a95aa1`; the verdict computed, not recorded (see
      "E6 S3 (2026-10-18)");
  11. ~~Dace's reading of part (b)'s verdict; FINDINGS (E6 part (b)) and its checker~~ **done (2026-10-18):**
      `6bd340a0`, `251c305c`, `4686acc0`, `faedf2dd`, `faa99c55` (see "E6 part (b) closed (2026-10-18)");
  12. ~~E6 S4 (flowers, train)~~ **done (2026-10-19):** bundle `9ce9b36e` (see "E6 S4 (2026-10-19)");
  13. ~~E6 S5 (treehill); part (a)'s reader~~ **done (2026-10-20):** bundle `6ff4877e`; part (a) computed, not recorded
      (see "E6 S5 (2026-10-20)");
  14. ~~Dace's reading of part (a); FINDINGS (E6 part (a)) and its checker; CLAIMS~~ **done (2026-10-20):** `0049d81f`,
      `52b6ab0c`, `eb4d6620` (see "E6 closed (2026-10-20)"); E6 closed;
  15. ~~next: none queued~~ FINDINGS sections 24-25 and Amendment 20 (E7, `53dde708`) committed;
  16. ~~Amendment 20 note 1, then E7 code, tests, dry run~~ **done (2026-10-20/21):** `2d8056ec`-`17161955` (see
      "Amendment 20 note 1 and E7's build (2026-10-20)");
  17. ~~E7 S1 on Kaggle~~ **done (2026-10-22):** `b592a57e` (see "E7 S1 (2026-10-22)");
  18. ~~next: E7 S2 on Kaggle, then S3-S11 in note 1's order~~ **done (2026-10-23 to 2026-11-03):** S2-S11 ingested; E7
      closed (FINDINGS section 26, `3ca275bb`; see "E7 closed (2026-11-03)"); the paper steps and the tag `paper-v1-analysis`
      followed. **Next:** the latest dated entry's "Next action".
- ~~**Note 4's S2 session-hours** are printed as 4.32-7.71 h; the code gives 7.70 h.~~ **Corrected (2026-10-12):** the
  erratum `1b532e40`. Dace approved rule (b)'s rewording the same day.
- **The unexplained npz2ply failure** (one dry run, 2026-10-10, room's rerun `ogc_gram`): not reproduced alone or under
  RAM pressure; every npz2ply call is now logged per row (`npz2ply_log`, `7de7f690`). Watch for it.
- **A flaky test:** one pytest run before `f32c36d1` had one failure that three reruns did not reproduce; which test is
  not known. Not reproduced in 33 further runs at `8340f124` (2026-10-10: 20 plain, 5 with `-p no:cacheprovider`, 5 in
  shuffled order, 3 in the repository; many under load, 152-198 s against the failing run's 98 s), so no fix; the gate
  now keeps each run's log (see "Conventions"). Watch for it.
- **E5's wheel:** attach E5p attempt 2's output for `wheels/`, pinned to that version (Kaggle attaches a notebook's
  latest version by default); attempt 2 builds the torch 2.11.0+cu128 wheel. The E5p output attached to attempt 2 held
  no torch 2.11 key.
- ~~**Amendment 18 note 1** (the dataset copy cloned from a scratch copy): untested on Kaggle.~~ **Verified by E5s
  (2026-10-10):** `dataset ok` on Kaggle (job uid 0, the copy's owner 65534); Amendment 18 note 3.
- **Amendment 18 note 2** (`c9d1dc49`, code `7ca78f4e`, 2026-10-10; report only): each fine-tuned row now records
  `qa_at_save`, `table_range` of the trained codebook and `codebook_int8` (values at -128 or 127, distinct int8
  codewords) right before its save, checked against the saved `.npz`; a run-time check fails the row if the record
  moves any colour quantizer state. Checked: pytest 165; dry runs E3r 145 s, E4p 1,020 s, E4q 1,123 s, E5p url 603 s,
  every stage ok; all 12 notebooks rebuild byte-identical. It explains attempt 2's fine-tuned `features_rest` bytes
  (`ogc_gram`'s codebook outside the int8 grid; C3DGS re-fits the quantizer while fine-tuning) only from E5 on.
- ~~**After E5p (latent, not hit):**~~ **Closed (2026-10-11):** E5's builder already rejects JSON that is not an
  object (`kaggle/build_gn_e5_bench.py:290-298`, `isinstance(a, dict)`); E5p's notebook stays as it ran. Kept for the
  record: `attempt_of` in `kaggle/build_gn_e5p_bench.py` (lines 336-341 at `27c7731b`)
  calls `.get` on whatever `gn5p_attempt.json` holds. Valid JSON that is not an object (a list, a number) raises an
  uncaught `AttributeError` and stops the restore cell. Only files this notebook writes are read, so it has not
  happened; fix it with E5's notebook.
- ~~**Then (Amendment 17):** FINDINGS section 18; any dated note E5p calls for.~~ **Done:** section 18 above; Amendment
  18 notes 1-2. The rest of the list is under "Next, in order".
- ~~**E4's session assignment.**~~ **Moot:** E4 is withdrawn. Gate scenes stay untouched.
- ~~**Engineering in E4q's build.**~~ **Done:** the reserved-memory fold (`e4p_hooks`, the wrapper) and OGC's chunk at
  25,000 with the chunk check on train; the fold is first exercised on a GPU by E4q's run.
- The item below is kept for its checklist.
- ~~**Pre-register the C3DGS arm**~~ **Became E4 (superseded by the item above).** Kept as a checklist:
  (Amendment 12 c) from `kaggle/E3_C3DGS_DESIGN.md` and FINDINGS section 15, in
  a new amendment, before any of its code or data. It must settle every item of the doc's section 9, or state it as a
  limitation. In particular:
  - `M_i` with DC (16x16), an extension of the frozen method;
  - the warm start: C3DGS's own codebook or `lloyd_wopa_area`, and GN-VQ's iteration cap (all of E3r's runs hit 20);
  - the codec's int8 table quantizer as the port's quantizer;
  - SH-only cross-validation;
  - the RD knob and its grid: E3r measured the colour threshold at 2.49x in bytes and K at 1.02x;
  - GPU nondeterminism: seeded runs do not pair (section 15), so repeat runs to measure the baseline's spread, or a
    geometry shared between the baseline and GN-VQ;
  - C3DGS's fine-tuning as a secondary;
  - pins for the seven gate scenes' archive members;
  - Deep Blending's loading;
  - C3DGS's memory above train's size: it has not run on anything larger (Amendment 14 g; the gate scenes reach
    3,405,153 splats).

  The development-scene pilot that this item used to leave open was E3r itself.
- ~~**Optional: commit a section-14 checker.**~~ **Done (2026-09-29):** `bench/gn/check_s14.py`, run by pytest (`9de1c993`).
- **Then: E3's design beyond the C3DGS arm, not written yet; E3a (gsplat PNG on the 13 INRIA scenes) deferred by
  Dace's decision of 2026-10-01** (no amendment, code or notebook; the C3DGS arm's design
  input is `kaggle/E3_C3DGS_DESIGN.md`; `kaggle/E3_SCOUTING.md` has the scouting, which recommends C3DGS as the first host and E3a, gsplat PNG on the INRIA checkpoints, as the
  first step): port the frozen `gn_vq_cvfloor`
  (FINDINGS section 12, "The method, as frozen"; Amendment 11 b) to other codecs, on INRIA checkpoints.
  Pre-register it in a new amendment before any E3 code or data. Inputs for the design, not decisions:
  - **Scenes:** all 11 scenes with pinned checkpoints have now informed a decision or a gate (section 12),
    so any held-out claim in E3 needs new checkpoints, which the INRIA checkpoints would be.
  - **From E2c:** `rho_cv` was 1e-3 to 1e-1, never above. The gain over E2's GN-VQ was clear only on room.
    No seed spread has been measured for differences this small, and no direct reproduction check ran.
  - **From E2b**, from section 11:
    - `rho_cv` was 1e-1, the top of E2b's grid, in all six cells of treehill, flowers and stump. E2c's
      extended grid was never used above 1e-1;
    - on treehill the floor closed most of the test-PSNR gap to `lloyd_trace`, but not all of it;
    - post hoc: large `rho` tends to `lloyd_trace`'s objective (section 11, "The limit of the floor").
- ~~**Commit `check_s12.py`.**~~ **Done (2026-09-27):** `bench/gn/check_s12.py`, run by pytest.
- ~~**Amendment 6's two rows cost little.**~~ **E1 done;** the measured costs are in FINDINGS
  section 9. Kept for the record: They are two more GN-VQ runs per scene at seed 0 and
  K = 65,536, warm-started from a `lloyd_wopa_area` cache that is already on disk, so they add no
  clustering. E0's refines measured the same loop at K = 65,536
  (`gn_e0/gn/gn_refine_<variant>_<scene>.json`): 9.36-9.51 s per assignment and 1.31-1.32 s per
  update, and 72.1-73.6 s for a whole three-iteration variant including the iteration-1 top-64
  diagnostic. GN-VQ runs at most 10 iterations and stops at a relative drop below 1e-3, so each row
  is a few minutes plus one evaluation. The secondary clusterings below still dominate.
- ~~**The secondary clusterings dominate E1's runtime.**~~ **E1 done:** they took 60.9% of garden's
  job and 44.9% of bicycle's (FINDINGS section 9). Kept for the record: `lloyd_trace` and `lloyd_c3dgs` are six fresh
  library-Lloyd runs per scene (two weightings x three seeds) at K = 65,536, and E0 measured that
  clustering at 281-642 s per run, so they are roughly half an hour to an hour per scene against about
  12 s for the GN pass and a few minutes for all the GN-VQ iterations. They are reported, not gating
  (Amendment 5 d), so if a session is short they can be dropped from `CONFIGS` in the notebook's
  config cell and added later by attaching that session's output: every row resumes on its own.
- ~~**The first run crashed in cuSOLVER.**~~ **Fixed (2026-09-20), not re-run.** Both scene jobs died
  right after the GN pass, in `diagnostics.eigen_stats`:
  `cusolverDnXsyevBatched_bufferSize` -> `CUSOLVER_STATUS_INVALID_VALUE`. `eigen_stats` already looped
  in chunks of 65,536, so that was the batch cuSOLVER refused, one more than the CUDA grid limit of
  65,535; the failing call is a workspace-size query, which does not read the matrix values. The
  refines' centroid solve runs at the same size (one system per cluster, K = 65,536), so it would have
  failed next.
  - **Fix:** `bench/gn/batched.py`. `batched_linalg` slices the batch dimension, keeps each call at
    `LINALG_MAX_BATCH` (32,768: half of the batch that failed, below 65,535) or below, and halves the
    batch further on a backend batch or memory error, down to one matrix, recording each reduction in
    `linalg_fallbacks()` (reported by `linalg_scale`). Every batched linalg call in `bench/gn/` and
    `kaggle/gn_e0_scene.py` goes through it.
  - **Not verified on a GPU:** the real cuSOLVER limit is unknown, which is why the helper also
    halves on demand and why `selftest.py`'s `linalg_scale` runs the job's sizes before the jobs start.
    If `linalg_scale` reports reductions, 32,768 was still too large; lower `LINALG_MAX_BATCH`.
  - **Also added:** `finite_report(M)` before any linalg (a non-finite `M` would be a bug in the GN
    pass, and cuSOLVER reports it as an opaque backend error), and the per-job log tails in the bundle.
- ~~**Never executed yet: the CUDA-only paths.**~~ **All ran in E0** (the feature render and its
  backward, the SH / toy / end-to-end checks, TorchPQ at every K, the fp32 lifted assignment with the
  v2 criterion). E1 adds only one new CUDA-only path, GN-VQ's loop, whose pieces (the lifted
  assignment, the ridge update) E0 already exercised at K = 65,536.
- **The batch limit, now measured** (FINDINGS section 8): cuSOLVER refused the eigendecomposition at
  32,768, 16,384 wanted 9.49 GiB, and 8,192 worked. `OP_MAX_BATCH["linalg_eigvalsh"]` is 8,192, and
  `batched_linalg` remembers the batch that worked instead of rediscovering it per chunk. If a future
  run still reports reductions in `linalg_scale`, lower it again.
- ~~**Toy check scene on CUDA.**~~ **Resolved (2026-09-20, PREREG Amendment 4):** `toy_scene` drew
  with the CUDA generator, so the CUDA toy check would have rendered a different scene from the one
  `toy_noise.py` simulated. Dace treated it as a correction. `toy_scene` now draws on the CPU, and
  because a CPU draw is not bitwise reproducible across CPU dispatch and platforms, both checks render
  committed fixtures whose hashes are asserted before rendering (see "Amendment 4 session" above).
- ~~**Assumptions the run will confirm.**~~ **Confirmed by E0 and E1:** the run-5 output held the run-3
  clustering caches (every E1 K = 65,536 `lloyd_wopa_area` row came from them), and the run-5 wheel's
  key matched (E1's install took 170.5 s, with no wheel build). E2 repeats both assumptions and adds the
  run-4 caches; its committed bundle will show.
- ~~**If the 10k lifted check fails in E2.**~~ **It passed on all 11 scenes** (sum excess / sum d_min at
  most 1.32e-08, FINDINGS section 10). In E2b it ran per floored metric, 32 checks over the four scenes,
  and all passed (sum excess / sum d_min at most 2.90e-08, FINDINGS section 11).
- ~~**After the E1 and E2 runs.**~~ **Done:** bundles in `kaggle/gn_e1/gn1/` and `kaggle/gn_e2/gn2/`,
  FINDINGS sections 9 and 10. After the E2b run: see "E2b notebook", "After the run".
- ~~**E1: write down the GN-VQ variant and its size matching before any E1 run.**~~ **Done:**
  PREREG_GN.md Amendment 5, committed before any E1 code.
- ~~**What E1 will settle, and what it will not.**~~ **Settled: G1 failed** (FINDINGS section 9). Kept for
  the record: G1 is only GN-VQ against `lloyd_wopa_area` at
  K = 65,536 over seeds 0-2. The secondary weightings, the dominance flags and the rate-distortion
  curves with BD-rate are reported and cannot pass or fail it. If G1 fails, FINDINGS section 8's
  hypothesis about the quantizer's range is the first thing to check: the clip is what tests it, and
  `fraction_outside_warm_range` with `clusters_rejected_by_clip` say how hard it bit.
- ~~**The dry-run scripts are outside the repo.**~~ **Resolved (2026-09-19):** they moved to
  `bench/gn/dryrun/`, with no temp-folder paths. The toy dry run and the writer-parity check pass from
  there; the temp copies were removed.
- **The 64 flat bundle files in `kaggle/`** are ignored, not deleted. Delete them by hand whenever
  convenient; the committed copy is `kaggle/run5/tilequant/`.
- ~~**`gn_bundle (1).zip` sits untracked in the repo root.**~~ **Ignored (2026-09-21), not
  deleted.** `gn1_bundle.zip` (E1's) is ignored the same way. The root `.gitignore` has
  `/gn_bundle (1).zip` and `/gn1_bundle.zip`, anchored, so `git status` is clean while both files stay in
  the repo root (still there on 2026-09-22). Their contents are committed unpacked in `kaggle/gn_e0/gn/`
  and `kaggle/gn_e1/gn1/`, and no bundle zip is ever committed; delete them or move them to
  `~/Downloads` whenever convenient. E2's and E2b's bundles were unpacked straight from `~/Downloads`
  and never copied into the repo root, so nothing needed ignoring.

## Conventions and gotchas

- **Standing rules (consolidated 2026-12-04, Dace's list; each applies everywhere, every session):**
  1. **Notes, declarations and amendments are committed ALONE, before their code** (and before any data they govern).
  2. **Amendment numbers are assigned only at commit** into `kaggle/PREREG_GN.md` (details in the bullet below).
  3. **No OGC files committed, pushed or bundled.**
  4. **The OGC dataset stays private** (the Kaggle dataset "E5p OGC source 49ccae72").
  5. **Never quote the OGC author's email**; paraphrase only (the research-use permission and the public licence).
  6. **A `paper/QUOTES.md` row comes before any external claim in the paper** (check_tex rule 5).
  7. **Values from a run are seen, not judged,** until its bundles are committed and the declared analysis runs through a
     checker.
  8. **Dace's readings go to Claude Code to confirm, never straight into docs.**
  9. **Don't touch the identity-list files of R33 (pin `1d7ec069`) or E10 (pin `7a72fded`).**
  10. **R33 is always stated with both numbers and the caveat:** S_between 0.112824 against the threshold 0.112844, and
      GPU runs are not bit-reproducible (FINDINGS section 33 and its closing note), never "uninformative" alone.
  11. **Push fast-forward only, after the ancestor check, never while a Kaggle session runs.**
  12. **Bundle zips are evidence, not scratch:** after ingest each zip moves to `F:\bundles_archive\`, is re-hashed there,
      and its sha256 is recorded next to the hash in HANDOFF and FINDINGS. Never delete one.
  13. **Gate flakes (2026-12-04, Dace):** at most ONE retry per commit, logged in HANDOFF (test, timestamp, scratch
      path); a second failure of any gate test, the same or a different one, means stop, don't commit, and report to
      Dace with the scratch path. The case that set it: `test_e3r_hooks_observe_record` failed once on 2026-12-04 (the
      stand-in subprocess exited with no output; it passed alone in 22 s and on the unchanged retry); its scratch is kept
      at `F:\pytest_tmp\flake_e3r_20261204\`.
- **Commits (from 2026-11-25): only through `kaggle/gated_commit.py`** (`.venv/Scripts/python.exe kaggle/gated_commit.py
  <label> -F <message file>`), HANDOFF-only commits included. It runs the gate with its temp files on F: (C: is full),
  refuses on any unstaged or untracked file (stash unrelated work first) and on any failed, errored or unlisted-skip log,
  and writes the gate line into the message.
- **Amendment numbers (from 2026-11-25, Dace's rule): assigned only at commit into `kaggle/PREREG_GN.md`, never in a
  draft's file name or title.** A draft names its experiment (`E8_DRAFT.md`, `R33_DECLARATION_DRAFT.md`); the number is
  the next free one when the text is committed into PREREG. (`E8_AMENDMENT21_DRAFT.md` was renamed `E8_DRAFT.md`
  under this rule, and D2's title lost its number.)
- **pytest gate: exit code with pipefail; never pipe the summary through tail without it.** Commit only on pytest's own
  exit code 0 (`set -o pipefail` whenever its output goes through a pipe), and keep each gate run's full output in a
  log outside the repository, so a failure's traceback survives.
- **The gate script (from 2026-11-08):** `kaggle/gate.sh <label>` from Git Bash runs it with `GN_OGC_SRC` and
  `GN_C3DGS_SRC` set and ends the log with the skip count and every skipped test by name; a skip of an OGC or C3DGS
  test means its source was not found.
- **Setup:** MipNeRF360, `examples/benchmarks/compression/mcmc.sh` settings (MCMC, cap 1M, data factor 4
  outdoor / 2 indoor, LPIPS VGG for eval). Data lives under `/tmp`, output in `/kaggle/working`.
  `MAX_JOBS=2` (higher values OOM the build).
- **Size:** `zip_bytes` (`zip -r`, as in `summarize_stats.py`) AND `size_bytes` (raw file bytes).
  Decisions use both.
- **Library shN path:** `_compress_kmeans` runs torchpq `KMeans(65536, distance="manhattan")`, quantizes
  the codebook to 6 bits with one scalar min/max and stores uint16 labels.
  - The codebook is saved **column-major** (via permute), and new encoders must match
    (`np.asfortranarray`), or bytes and sizes differ.
  - The run-2/3 baseline feeds cached float centroids and labels into the unchanged `_compress_kmeans`
    through a stub (`precomputed_kmeans`). Its output is byte-identical to a normal call.
- **torchpq 0.3.0.6 `KMeans`:**
  - Random init (`np.random.choice` of k points, global numpy RNG), `max_iter=100`, `tol=1e-4` on the
    summed squared centroid change (practically unreachable in 100 iterations), `n_redo=1`.
  - manhattan = L1 assignment + MEAN update. Empty clusters become 0. Returned labels come from the last
    assignment.
  - Reproduces to about 0.002 dB across sessions, **not bit-exactly**. The run-3 re-run reproduced
    run-2 seed 0 exactly on garden and bicycle. Run 5's re-run on the 9 run-4 checkpoints was
    identical on 7; bicycle moved +0.0024 dB (`shN.npz` +41 B) and stump +0.00006 dB (+3 B).
- **PLAS sort:** the seed-0 order is cached per checkpoint (`tilequant/sweep/<scene>/cache/seed0/order.pt`,
  keyed by the checkpoint sha1). Run 3 loads it and never rebuilds. Run 4 builds it for new scenes the way
  runs 1–2 did (`torch.manual_seed(0)`, `compute_sort_order`), without the cache's k-means.
- **MipNeRF360 data:**
  - flowers and treehill are in `360_extra_scenes.zip`, the other 7 scenes in `360_v2.zip`.
  - The colmap parser needs `images/` (it resizes full-res JPGs into `images_<f>_png`), `images_<f>/`
    (names), `sparse/` and `poses_bounds.npy`.
- **Run-4 resume rules:**
  - A checkpoint counts only once `torch.load` reads it back with step 29999 (marker
    `ckpts/train_complete.json`).
  - Rows carry the checkpoint sha1. A retrained scene moves its old CSV and gate aside as `.stale-*`.
  - The gate exits with code 3 and stops the queue.
- **Library k-means layout:** the builtin backend returns `[K, D]` centroids; `_compress_kmeans` stores
  the quantized codebook with `np.asfortranarray`, which is a no-op for the TorchPQ path (already
  column-major) and makes both backends write the same bytes for the same values.
- **`zip -r` stores the run directory path**, so zip sizes are only comparable between runs whose run
  directory paths are equally long. The run-5 parity rows are therefore written into the run-3 path
  (`/tmp/tilequant_run3_runs/<scene>/kseed0/lloyd_wopa_area`). Elsewhere each extra path character
  costs 2 x 9 B (9 zip entries: the directory and its 8 files, each named in the local header and the
  central directory). Examples: 126 B for run-5 candidates vs run-4 baselines (0.0008%); 72 B for
  `baseline_lib` vs `baseline`, confirmed in run 5. The decision also compares raw bytes, which are
  path-independent.
- **Peak GPU memory** (`peak_mem_bytes`) is `torch.cuda.max_memory_allocated()` over `compress()` in
  the job process: it includes the loaded scene and whatever else the process holds. The same config
  measured 3.37 GB in the per-scene jobs and 3.61 GB in the parity-gate jobs.
- **Builtin k-means reproducibility:** in run 5, all 18 library candidate rows equal the run-4
  benchmark rows. That is measured, not guaranteed (float64 `index_add_` uses CUDA atomics).
- **Results tables:** each reference row must come from, and be labeled with, that dataset's own
  results CSV (`repo_row_label`). The run-5 notebook once labeled the Tanks & Temples row
  "MipNeRF360.csv" (fixed in `1b4d40f8`).
- **`PngCompression` always asks for 65,536 centroids**, so a CPU dry run has to shrink
  `_compress_kmeans`'s `n_clusters` to make the clustering non-trivial.
- **E0 specifics:**
  - The GN render is a direct `gsplat.rasterization` call with `sh_degree=None` and 17 feature
    channels. 17 is in the default `GSPLAT_NUM_CHANNELS` list, and the notebook builds without
    `NUM_CHANNELS`. The fused path applies `max(SH + 0.5, 0)` to colors, which the GN linearization
    ignores; `clamp_fraction` in `gn_meta_<scene>.json` says how often it bites.
  - E0 writes every codebook through the library's builtin writer with a precomputed codebook
    (`precomputed_codebook` patches `png_compression.weighted_kmeans`). The files are byte-identical
    to run 3's writer (`bench/gn/dryrun/check_writer_parity.py`).
  - Measured errors use `Runner.rasterize_splats(splats=...)` with the eval's keyword arguments;
    `Stage.render` only forwards to it.
  - `gm.gsplat_render` is looked up at call time, so a dry run can swap in `toy_render.render_bruteforce`.
  - The run-3 clustering cache key is `sha1(ckpt_sha1 + seed-0 order bytes)`, the same as E0's.
    The run-3 caches only hold K = 65,536.
  - Exact assignment (`diagnostics.lifted_argmin`) uses `d(i,k) = const_i + u_i . v_k` with 165-dim
    vectors, one fp32 GEMM per chunk. TF32 is off, and coordinates are shifted by the codebook mean.
    `assign_exact` keeps the current centroid unless the new one is strictly closer by the direct
    formula, so assignment never raises the objective. Splats with tr(M) = 0 take their L2-nearest
    centroid.
  - The refines' `mu = 1e-4 * tr(sum M) / 15` is per cluster. Ridge pulls weakly constrained
    directions toward 0; proximal keeps them at the old centroid.
- **Decision rule rounding:** run-4 deltas and means are rounded to 9 decimals before comparing, and
  byte limits are integer compares (`cand * 1000 <= base * 1003`). Float round-off otherwise flips the
  exact-threshold cases: every constructed "exactly -0.02 dB" case had it.
- **Timings** (`timings.json`; job timings are rounded up to the 15 s poll):
  - training: garden 2280 s, bicycle 2145 s (data factor 4, T4); run 4: 1,932-2,243 s at data
    factor 4, 2,983-3,398 s at data factor 2; run 5 Tanks & Temples (data factor 1): train 1,599 s,
    truck 1,736 s
  - gsplat wheel build: 4,404 s (run 5)
  - torchpq manhattan k-means: 398–440 s
  - Lloyd (run 3): up to 7.26 s per iteration, 100 iterations maximum
  - library builtin k-means (run 5): `opacity_area` 297-646 s on MipNeRF360 (mean 510 s), 298 / 357 s
    on truck / train
  - per config (compress + decompress + eval): about 13–15 s
  - per job: about 40 s of process overhead
- **Local environment:**
  - venv `F:\gsplat\.venv` (CPU torch 2.11, Python 3.13).
  - Working copies are CRLF (`autocrlf`): normalize line endings when string-matching.
  - Bash heredocs with nested quotes break: write scripts to files.
  - Use `PYTHONIOENCODING=utf-8` for console output.

## Results so far (details and sources in `FINDINGS.md`)

| Run | Question | Result |
|---|---|---|
| 1 | tile-wise / smooth min/max for PNG params | no win; `pr_worthy` false |
| 2 | shN codebook quantization ranges; loss decomposition | no win on quantization; the decomposition shows clustering is most of the shN loss (0.374 / 0.163 dB garden / bicycle, vs 0.026 / 0.011 dB for the 6-bit codebook) |
| 3 | k-means clustering levers (library format unchanged) | **found `lloyd_wopa_area`**: higher PSNR and lower LPIPS than the baseline on garden and bicycle at all 3 k-means seeds (+0.096 / +0.030 dB mean PSNR). The strict rule (`pr_worthy`) failed only on two garden SSIM cells, both inside the baseline's own SSIM seed spread. |
| 4 | full MipNeRF360 validation of `lloyd_wopa` / `lloyd_wopa_area` (pre-registered rule) | **validated on all 9 scenes.** Both candidates pass; `pr_candidate` = `lloyd_wopa_area`, +0.111 dB mean PSNR at -0.10% mean size, better on every scene. All 7 sanity gates passed. |
| 5 | the same change as library code (`feat/png-weighted-kmeans`): parity gate, MipNeRF360, Tanks & Temples, cost, CPU-only smoke test | **passed.** Parity exact (and all 18 library rows = the run-4 rows); Tanks & Temples +0.052 dB mean PSNR at +0.08% size, both scenes better; k-means 510 s vs 405 s (MipNeRF360), 328 s vs 416 s (T&T); peak GPU memory 3.37-3.62 GB vs 1.03-1.26 GB; CPU smoke test passed; torchpq baseline reproduced to ~0.002 dB. |
| E0 (`bench/gn-vq`) | does a Gauss-Newton metric on shN predict the shN-only render error (G0, `PREREG_GN.md`)? | **G0 passed** (2026-09-20, second attempt; the first crashed in cuSOLVER). 34 non-tied pairs of 36, none misordered, every codebook calibrated within 0.5-2x. The two exploratory refines cut the GN objective 3.7-4.0x and still lost 0.04-0.53 dB after the codec's centroid quantizer. Details in FINDINGS section 8. |
| E1 (`bench/gn-vq`) | does GN-VQ beat `lloyd_wopa_area` at equal size (G1, `PREREG_GN.md` with Amendments 5 and 6)? | **G1 failed** (run 2026-09-20), on the size rule, on all six seeds: GN-VQ was +2.37% (garden) and +0.98% to +1.01% (bicycle) larger, beyond 0.5%, while gaining +0.195 to +0.201 / +0.087 to +0.091 dB. The rate-distortion secondary favours GN-VQ (bicycle BD-rate -9.84%; garden entirely above). Details in FINDINGS section 9. |
| E2 (`bench/gn-vq`) | does GN-VQ (eps 1e-2) beat `lloyd_wopa_area` in rate-distortion on 9 held-out scenes (G2a, `PREREG_GN.md` Amendments 7 and 8)? | **G2a passed** (run 2026-09-21/22): 9 of 9 held-out wins, mean BD-rate -5.37% against -5%. H2b (against `lloyd_trace`) holds with 8 of 9 counted; treehill's computed win is a cubic-fit artifact. Post hoc: PCHIP gives 8 of 9 and -5.66%; the shN stream alone about -31%. Details in FINDINGS section 10. |
| E2b (`bench/gn-vq`) | does an isotropic floor on the metric, selected by train-view cross-validation, improve GN-VQ's fidelity on the test views of treehill, flowers and stump without costing garden (`PREREG_GN.md` Amendments 9 and 10, exploratory)? | **Done (run 2026-09-25), exploratory:** works in fidelity terms, not by the PSNR criterion. R at `rho_cv` is below E2b's own `rho = 0` in 6 of 6 cells (treehill at K = 65,536: 1.1253 to 0.6602), and the garden control holds; treehill stays below `lloyd_trace` in test PSNR at both K (-0.0016 / -0.0120 dB). `rho_cv` = 1e-1, the top of the grid, in all six cells; `rho = 0` reproduces E2 exactly. Details in FINDINGS section 11. |
| E2c (`bench/gn-vq`) | does GN-VQ with the cross-validated floor (`gn_vq_cvfloor`, `PREREG_GN.md` Amendment 11) keep GN-VQ's wins and do no harm on the five scenes no decision has used (gate G2c)? | **G2c passed** (run 2026-09-26): 5 of 5 wins against `lloyd_trace`, mean BD-rate -6.17% against `lloyd_wopa_area`, BD-PSNR against E2's `gn_vq` -0.0013 to +0.0141 dB. `rho_cv` above 0 in all 20 cells (1e-3 to 1e-1). The gain over E2's GN-VQ is clear only on room (test dMSE 0.7603 of `gn_vq`'s at K = 65,536). Method frozen. Details in FINDINGS section 12. |
| E3p (`bench/gn-vq`) | does the frozen pipeline run at INRIA scale on a T4, and what does each step cost (`PREREG_GN.md` Amendment 12, exploratory, no verdict)? | **Ran (2026-09-27/28), no step out of memory** on bicycle (6,131,954 splats) and train: bicycle peaked at 11.51 GB allocated, its GN-VQ at 8.49 GB; its job took 19,699.0 s. Protocol ii reads the uncompressed models at 25.196 / 21.293 dB against INRIA's published 25.246 / 21.097; protocol i reads bicycle 0.598 dB lower. `rho_cv` 3e-1 (bicycle) and 1e-1 (train). The C3DGS build check failed at the venv (no `ensurepip`). Details in FINDINGS section 13. |
| E3q (`bench/gn-vq`) | does the C3DGS host build and run its own compression on INRIA's train model (`PREREG_GN.md` Amendment 13, smoke test, no verdicts)? | **Attempt 1 (2026-09-28): C3DGS built (204.9 s) and imported; both `compress.py` runs failed** after 270.8 / 273.3 s: cuSOLVER refused `torch.linalg.eigh` on one float32 batch of 3x3 matrices in `extract_rot_scale`. Uncompressed protocol ii 21.293 dB, as in E3p. **Attempt 2 (Amendment 13 g: `eigh` and `det` chunked, 281,237 matrices per call, no refusal) ran both runs:** fine-tuned 13.267 MiB, 21.843 dB in C3DGS's own evaluation against its published 21.863 dB; protocol ii 0.410-0.523 dB lower on the compressed models; runs of 351.6 s / 666.4 s. Details in FINDINGS section 14. |
| E3r (`bench/gn-vq`) | does the C3DGS host run with GN-VQ injected, and which knob gives C3DGS rate range (`PREREG_GN.md` Amendment 14 with notes f, g, h; pilot, no verdicts)? | **Ran (2026-09-30), every step, nothing failed.** On train the colour threshold spans 2.49x in `.npz` bytes (protocol ii 20.733-21.205 dB), K 1.02x (20.971-21.024 dB). GN-VQ ran inside C3DGS's own run with and without fine-tuning (`rho_cv` 1e-2; all 9 GN-VQ runs at the 20-iteration cap). The injected row read +0.127 dB at +1.485% bytes against the probe, which cannot be read as GN-VQ's effect: seeded runs are not reproduced on the GPU (geometry and C3DGS's own codebook differ). Bicycle's 16 x 16 GN pass peaked at 8.41 GB, 616,376 bytes above the prediction. Details in FINDINGS section 15. |
| E4p (`bench/gn-vq`) | does E4's forked C3DGS process work on train, and what do its rows, OGC's code and the exact Gram show (`PREREG_GN.md` Amendment 15 f with notes i and ii; pilot, no verdict)? | **Ran (2026-10-01), every step, nothing failed; the fork held** in 3 processes (9.43 GB peak, OGC's chunk). Inside one process: `gnvq_cv` minus C3DGS's own VQ +0.1326 dB at +1.51% bytes; D1 +0.0007 dB (`SE_noise` 0.0020); D2 -0.0403 dB in all 3, against OGC using all 4,096 codewords to 2,310-2,592 and 275,459 more bytes. OGC's code reproduces its Table 19 train row; our M's total trace is 0.919 of their exact Gram's. E4 withdrawn by Amendment 16. Details in FINDINGS section 16. |
| E4q (`bench/gn-vq`) | what separates GN-VQ from OGC inside C3DGS, on train and treehill (`PREREG_GN.md` Amendment 16 b-c with note i; exploratory, no verdict)? | **Ran (2026-10-02).** OGC's choices in GN-VQ's code (`lad_all`) come within 0.0013 dB (train) and 0.0009 dB (treehill) of OGC: the gap is codebook use, not regularization; `lam_cv` is OGC's default 1e-3 on both; at equal bytes on train OGC needs 14.42% fewer bytes than GN-VQ (BD-PSNR +0.0228 dB); C3DGS's own evaluation fails with the images on the CPU. GN-VQ retired from any gate by Amendment 17. Details in FINDINGS section 17. |
| E5p (`bench/gn-vq`) | does E5's fork run on train (`PREREG_GN.md` Amendment 17 c, Amendment 18; pilot, no verdict)? | **Attempt 1 (2026-10-08): no data** (OGC's repository unavailable). **Attempt 2 (2026-10-09) ran, every row ok:** on train OGC's VQ leads C3DGS's by +0.1292 dB BD-PSNR (P1; P2 +0.0641 dB); `ogc_gram_ours` reproduces OGC's labels and codebook exactly. Details in FINDINGS section 18. |
| E5 (`bench/gn-vq`) | inside C3DGS, at equal rate over three colour thresholds, does OGC's Gram-metric VQ beat C3DGS's own (P1) and the same Lloyd with the metric's trace (P2), on the seven gate scenes (`PREREG_GN.md` Amendment 17 d, Notes 1-4, Amendment 18)? | **E5 passed** (three sessions, whose first scenes started 2026-10-11 to 12): P1 `P_bar` 0.3558 dB, P2 0.1874 dB, both positive on 7 of 7. After fine-tuning the j = 0 lead is +0.0604 dB (unequal bytes). Secondaries: FINDINGS section 20. Details in FINDINGS section 19. |
| E6 part (b) (`bench/gn-vq`) | after C3DGS's fine-tuning, at equal rate, does OGC's VQ still beat C3DGS's own on E5's seven scenes (P_FT, `PREREG_GN.md` Amendment 19 c; not held out)? | **Passed** (three sessions, ingested 2026-10-14 to 18): P_FT `P_bar` 0.0425 dB, positive on 6 of 7 (drjohnson -0.0046), 4.9 x `SE_noise`; P1 replicated 0.3556 dB. Details in FINDINGS sections 21 (verdict) and 22 (descriptive). |
| E6 part (a) (`bench/gn-vq`) | E5's protocol plus fine-tuning curves on flowers, treehill and train (`PREREG_GN.md` Amendment 19 b; descriptive, three predictions, no criterion)? | **Ran** (two sessions, ingested 2026-10-19 and 20): all three predictions held on all three scenes; P_FT +0.0341 (flowers), -0.0262 (treehill), -0.0066 (train, not interpreted). Details in FINDINGS section 23. |

## PR plan (`feat/png-weighted-kmeans`)

1. ~~Run 5 on Kaggle.~~ Done (2026-09-18), results in FINDINGS section 6.
2. ~~Fill `PR_DRAFT_weighted_kmeans.md`.~~ Done: both datasets, per-scene deltas, cost, memory,
   reproducibility, extras.
3. ~~Open the PR from `feat/png-weighted-kmeans`.~~ Done (2026-09-18):
   [nerfstudio-project/gsplat#1063](https://github.com/nerfstudio-project/gsplat/pull/1063), open. The
   branch stays library-only; the benchmark lives on `bench/tilequant`.
4. ~~The default flip.~~ Written as the PR's last commit, `61cd1baf` (`kmeans_backend="builtin"`,
   `kmeans_weighting="opacity_area"` as defaults), so maintainers can drop it on its own.
   `benchmarks/compression/results/*.csv` were not regenerated and still hold the TorchPQ numbers.

## Open items

- PR #1063 is open: respond to review only when Dace asks (standing rule: no comments unless asked).
- **Standing rule (2026-10-09): no Gram-weighted VQ is proposed upstream to gsplat** (OGC's licence is
  noncommercial). PR #1063 (scalar k-means) is unaffected.
- **OGC's code** stays outside the repository: `F:\ogc_restore\ogc-3dgs`, `F:\ogc_backups\ogc-3dgs-49ccae72.zip`, and
  the private Kaggle dataset "E5p OGC source 49ccae72" (never public). Never commit, push or bundle any of its files;
  paraphrase the author's email, never quote it.
- `benchmarks/compression/results/*.csv` still hold the TorchPQ numbers; regenerating them is a
  follow-up, only if maintainers want the default flip.
- `lint/format-code.sh` and the tests on a CUDA machine (locally only CPU).
- PR #1061 (`fix/png-empty-tensor`): no action unless asked.
- **Before any later run of `gn_e7_scene.py`'s process loop (E9 if it uses it):** `save()` right after the writes at
  `:594`/`:596`, note first (Dace, 2026-12-18; FINDINGS' process note of 2026-12-18, item (a)).
- **Related work:** `kaggle/RELATED_WORK_OGC.md` (2026-10-01, literature notes, not findings) on arXiv 2609.28997 (OGC: per-Gaussian S2 observation Gram, matrix-weighted Lloyd, a C3DGS drop-in) and 2609.15735 (global factorised Gram, sqrt + KLT, no VQ), with the metric-equivalence check (our M_i equals their S2 Gram in expectation) and open questions; read it before the C3DGS arm's pre-registration. PDFs and the `ogc-3dgs` clone (`49ccae72`, PolyForm Noncommercial) are not in the repo.
- **E0 / E1 / E2 / E2b / E2c / E3p / E3q / E3r / E3:** see "Open items (E0-E4q: closed; E4: withdrawn; GN-VQ retired; E5p: closed, FINDINGS section 18; E5s: both sources ok; Amendment 17 Notes 1-4 and E5's build: done; E5 S1-S3: done; E5 passed, FINDINGS sections 19-20; Amendment 19, note 1 and its erratum, E6's code and dry run: done; E6 S1-S3: done; E6 part (b) passed, FINDINGS sections 21-22; E6 part (a), FINDINGS section 23; E6 closed; next: none queued)". E0 is done
  and G0 passed (`kaggle/gn_e0/gn/`, FINDINGS section 8); E1 is done and G1 failed (`kaggle/gn_e1/gn1/`,
  FINDINGS section 9); E2 is done and G2a passed (`kaggle/gn_e2/gn2/`, FINDINGS section 10); E2b
  (Amendments 9 and 10, exploratory) is done, and works in fidelity terms but not by the PSNR criterion
  (`kaggle/gn_e2b/gn2b/`, FINDINGS section 11); E2c (Amendment 11) is done and G2c passed, with the method
  frozen (`kaggle/gn_e2c/gn2c/`, FINDINGS section 12). E3p (Amendment 12, an exploratory engineering pilot on
  INRIA's bicycle and train checkpoints) is done (`kaggle/gn_e3p/gn3p/`, FINDINGS section 13). E3q (Amendment 13,
  a C3DGS smoke test on train) failed in attempt 1 (cuSOLVER batched eigen) and ran in attempt 2 with Amendment 13 g's fix (`kaggle/gn_e3q/`,
  FINDINGS section 14). E3r (Amendment 14, the C3DGS-host pilot) is done (`kaggle/gn_e3r/gn3r/`,
  FINDINGS section 15). The C3DGS arm's integration design is `kaggle/E3_C3DGS_DESIGN.md`; it became E4 (`kaggle/E4_DESIGN.md`,
  decisions of 2026-10-01), pre-registered as E4p and E4 by Amendment 15 (`573142ac`, notes i and ii); E4p ran (`60c4839b`, FINDINGS section 16); E4 is withdrawn
  and E4q registered (Amendment 16, `1f0b7e15`); E4q ran (`1d986d1a`, FINDINGS section 17). Amendment 17 (`b3923bfb`)
  retires GN-VQ from any gate and registers E5p and E5, a replication and dissection of OGC inside C3DGS; E5p attempt 1
  produced no data (`a56a0bcf`), Amendment 18 (`f13193cb`) adds OGC's source chain and `ogc_gram_ours`, and attempt 2
  ran (bundle `8eadc81e`, FINDINGS section 18, `9457b0c9`); E5s found both OGC sources ok (`631e3c7b`), and Amendment 18
  note 3 (`9bb5f1b8`) sets E5's sources; Amendment 17 Note 1 (`8cfbde58`) records the seven scenes' feasibility.
  Amendment 17 Note 2 (`4b92cba6`), E5's build (`46a4c099`-`7de7f690`), Note 3 (`4f920bc0`) and Note 4 (`992a2a29`,
  plan A: three sessions; code `48d01a60`-`2e03d98d`) followed. E5 ran in three sessions (`9a90dabb`, `1710cc8a`,
  `88b5ebed`) and passed (FINDINGS sections 19-20). Amendment 19 (`f7716485`, note 1 `0f77b0de`, its erratum
  `8ea6e0c9`, note 2 `b7ad2329`) registers E6; E6 ran in five sessions (`87cc6a59`, `94551278`, `13a95aa1`, `9ce9b36e`,
  `6ff4877e`): part (b) passed (FINDINGS sections 21-22), part (a) is FINDINGS section 23. **E6 is closed. Amendment 20 (E7,
  `53dde708`, notes 1-6) ran in eleven sessions (S1-S11, ingested 2026-10-22 to 2026-11-03), was unblinded and is closed:
  Delta_refit -0.0201 and Delta_cb +0.0084 dB, both "equivalent; not superior" (FINDINGS section 26, `3ca275bb`). The paper
  (`paper/tex/`) went through steps 1-4, the licence cleanup, the redaction and the literature review (2026-11-04 to 08); that
  state is tagged `paper-v1-analysis` (annotated, on `5bf08604`, pushed to fork 2026-11-08). Then the BD-shape note (s25),
  the perceptual secondaries (s27, declared at `cf26643f`) and Part B's drafts (`kaggle/drafts/`). No experiment is running or
  queued; next: the latest dated entry's "Next action".** `paper/CLAIMS.md` holds 91 rows (groups A-H). `bench/gn/check_s11.py`
  to `check_s28.py` re-check FINDINGS sections 11-28 and run under pytest; sections 1-10 have no committed checker. The rest of E3's design (other codecs,
  INRIA checkpoints) is not written yet.

### Open, not scheduled (from the paper-readiness audit, 2026-10-20)

Facts only; none is planned. The gap numbers are `paper/CLAIMS.md`'s.

- **CLAIMS gaps still open:**
  - **3:** why OGC's lead shrinks with fine-tuning; the quantizer records show the AC grid and the bytes, not the cause.
  - **4:** a like-for-like comparison with the paper: `RELATED_WORK_OGC.md` holds one Table 12 value per shared scene,
    never the pair.
  - **7:** a rate-matched comparison with the paper's 512-entry codebook row.
  - **8:** BD-level noise: the j = -1 and +1 points have one seed each (E5, E6 parts (a) and (b)).
  - **10:** GN-VQ against OGC on any gate scene: none (E4 withdrawn; GN-VQ retired, Amendment 17 a).
  - **11:** committed checkers for FINDINGS sections 1-10: none.
  - **12:** the OGC paper's open questions (`RELATED_WORK_OGC.md`): which VQ ridge produced its tables, which C3DGS
    commit, its run-to-run spread; E4q's `lam_cv` (1e-3) bears on the first only.
  - **13:** note ii's fidelity at +40 degrees is infinite in every drjohnson row; which view is not recorded.
- **Not interpreted, or cause not known:**
  - train's P_FT in E6 part (a) (FINDINGS section 23 a; CLAIMS G3);
  - BD-rates whose shared PSNR range is below 0.1 dB: 4 of 7 in E6 part (b) (section 21, CLAIMS F3), 13 of 21 in
    part (a), one of them undefined (section 23, CLAIMS G6);
  - the gap between C3DGS's evaluation and protocol ii on kitchen and bonsai (sections 20, 22 g);
  - treehill's negative evaluator gap (section 23);
  - the 8.1% shortfall of our metric's trace against the exact Gram (section 16);
  - how many clusters E4q's reseeding rows reseeded in all, and camera `00113` (section 17).
- **Watch:** the unexplained npz2ply failure (one dry run, 2026-10-10) and the flaky test (one run before
  `f32c36d1`); see the open items above.
- **PR #1063** (`feat/png-weighted-kmeans`) is open upstream.
- **The 64 flat run-5 bundle files in `kaggle/`** are ignored, not deleted (`.gitignore`); the committed copy is
  `kaggle/run5/tilequant/`.
- **`F:\tmp_findings_bak.md`** (a scratch copy of FINDINGS from section 21's checker test) is outside the repository;
  Dace deletes it.
