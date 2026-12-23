# Findings: tile-wise PNG quantization and the shN codebook in gsplat `PngCompression`

**Runs 1-2 (sections 1-2):** no tile-wise or smooth-range config beats the current global per-channel
min/max scheme, and no shN codebook quantization change beats the library default. Most of the
remaining compression loss is in the shN k-means clustering, not in quantization.

**Run 3 (section 4) found the lever:** weighted Lloyd k-means with opacity x footprint-area weights
(`lloyd_wopa_area`) raises PSNR and lowers LPIPS on garden and bicycle at all 3 k-means seeds
(+0.096 / +0.030 dB mean PSNR). The strict pre-set rule (`pr_worthy`) failed only on two garden SSIM
cells, both inside the baseline's own SSIM spread over k-means seeds.

**Run 4 (section 5) validated it** on all 9 MipNeRF360 scenes of `mcmc.sh`, under a rule fixed before
the run: `lloyd_wopa_area` gains **+0.111 dB** mean PSNR at **-0.10%** mean size and is better on
every scene.

**Run 5 (section 6) measured the library code** (branch `feat/png-weighted-kmeans`). It reproduces
the benchmark rows exactly (parity gate passed, and identical rows on all 9 MipNeRF360 scenes) and
passes the same rule on Tanks & Temples: **+0.052 dB** mean PSNR on train / truck at +0.08% mean size.
Cost: k-means 510 s vs 405 s mean on MipNeRF360 and 328 s vs 416 s on Tanks & Temples; peak GPU
memory 3.37-3.62 GB vs 1.03-1.26 GB.

**E0 (section 8, branch `bench/gn-vq`): G0 passed.** A per-splat Gauss-Newton metric on shN ranks
codebooks by their rendering error: 34 non-tied pairs of 36, none misordered, on both view sets and at
all three codebook sizes, and calibrated within 0.5-2x everywhere. Its two exploratory refines cut the
GN objective by 3.7-4.0x and still lose 0.04-0.53 dB after the codec's centroid quantizer, which E1
(pre-registered in Amendment 5) tests with a range clip.

**E1 (section 9, branch `bench/gn-vq`): G1 failed, on the size rule.** GN-VQ beat `lloyd_wopa_area` at
K = 65,536 on every seed in test PSNR, by +0.195 to +0.201 dB on garden and +0.087 to +0.091 dB on
bicycle, but it was +2.37% and +0.98% to +1.01% larger, beyond the pre-registered 0.5%, so all six
seeds count as negative. The extra bytes are the codebook codes, which compress worse at the same
quantizer step. The pre-registered rate-distortion secondary favours GN-VQ on both scenes (bicycle
BD-rate -9.84%; on garden every GN-VQ point is above every `lloyd_wopa_area` point in PSNR), at seed 0
on the two scenes GN-VQ was designed on.

**E2 (section 10, branch `bench/gn-vq`): G2a passed.** On 9 held-out scenes, GN-VQ with ridge
eps = 1e-2 beat `lloyd_wopa_area` in rate-distortion on all 9, with a mean BD-rate of -5.37% against the
pre-registered -5%. H2b (against the scalar `tr(M)` weighting, reported) holds with 8 of 9 scenes
counted: treehill's computed win is an artifact of the cubic fit. Post hoc, PCHIP interpolation gives
8 of 9 and -5.66% for G2a, and the codebook stream alone (`shN.npz`) shows about -31%.

**E2b (section 11, branch `bench/gn-vq`, exploratory): the floor works in fidelity terms, not by the
PSNR criterion.** E2's GN-VQ with the floored metric `M_i + rho * tr(M_i) / 15 * I`, `rho` chosen by
train-view cross-validation, has a lower test dMSE ratio against `lloyd_trace` than without the floor in
all 6 cells of treehill, flowers and stump (treehill at K = 65,536: 1.1253 to 0.6602), and garden, the
control, stays within its 5%. Amendment 10 f requires both for the claim. By Amendment 9's PSNR
criterion it does not work: treehill stays below `lloyd_trace` at both K (-0.0016 and -0.0120 dB).
`rho_cv` is 1e-1, the top of the grid, in all six cells.

**E2c (section 12, branch `bench/gn-vq`): G2c passed.** GN-VQ with the cross-validated floor
(`gn_vq_cvfloor`, frozen in Amendment 11 b) beat `lloyd_trace` on all 5 of the last unused scenes (bonsai,
counter, kitchen, room, truck). Its mean BD-rate against `lloyd_wopa_area` is -6.17%, and its BD-PSNR
against E2's `gn_vq` is -0.0013 to +0.0141 dB, above the -0.01 dB no-harm bound. The floor was selected in
all 20 cells (`rho_cv` 1e-3 to 1e-1). Against E2's GN-VQ it changed little except on room, whose test
dMSE fell to 0.7603 of `gn_vq`'s at K = 65,536.

**E3p (section 13, branch `bench/gn-vq`): exploratory engineering pilot, no verdict (Amendment 12).** The
frozen pipeline ran at K = 65,536 on INRIA's 30k checkpoints of bicycle (6,131,954 splats) and train
(1,026,508) with no step out of memory: bicycle peaked at 11.51 GB of allocated GPU memory, its GN-VQ runs at
8.49 GB, and its job took 19,699.0 s. Under INRIA's protocol the uncompressed models read 25.196 dB (bicycle)
and 21.293 dB (train), against INRIA's published 25.246 and 21.097; this project's own protocol reads bicycle
0.598 dB lower. `rho_cv` was 3e-1 on bicycle, the first selection above 1e-1. The C3DGS build failed before
compiling (no `ensurepip` for a venv).

**E3q (section 14, branch `bench/gn-vq`): exploratory smoke test of the C3DGS host, no verdicts (Amendment
13).**
- **The runs:** C3DGS built into the session's Python and ran its own compression on INRIA's train model. Attempt
  1 failed in a cuSOLVER batched eigendecomposition. Attempt 2, with `eigh` and `det` chunked (Amendment 13 g, no
  refusal at 8,192), ran both runs.
- **The fine-tuned run:** 13.267 MiB, and 21.843 dB in C3DGS's own evaluation against its published 21.863 dB.
- **Protocol ii** reads the compressed models 0.410-0.523 dB lower than C3DGS's own evaluation; the files do not
  say why.
- **Cost:** each run took 351.6 s without fine-tuning and 666.4 s with it.

**E3r (section 15, branch `bench/gn-vq`): exploratory pilot of the C3DGS host, no verdicts (Amendment 14).**
- **The runs:** every step ran on train and bicycle, and nothing failed. Bicycle measured only its 16 x 16 GN passes
  (Amendment 14 g).
- **The rate knobs on train:** the colour threshold spans 2.49x in `.npz` bytes (protocol ii 20.733-21.205 dB), K
  only 1.02x (20.971-21.024 dB).
- **GN-VQ injected into C3DGS's own run** completed end to end, with and without fine-tuning; `rho_cv` was 1e-2, and
  all 9 GN-VQ runs stopped at the 20-iteration cap.
- **The injected row** read +0.127 dB in protocol ii at +1.485% bytes against the probe run. It cannot be read as
  GN-VQ's effect: seeded C3DGS runs are not reproduced on the GPU, so the geometry and C3DGS's own colour codebook differ too.

**E4p (section 16, branch `bench/gn-vq`): exploratory pilot of E4's fork on train, no verdict (Amendment 15 f).**
- **The fork held:** three C3DGS processes each saved nine rows from one shared state, every primary save passed its
  keep-mask, label and geometry checks, and nothing ran out of memory (9.43 GB at the peak, OGC's assignment chunk).
- **Inside one process, on the standard test views:** `gnvq_cv` beat C3DGS's own VQ by +0.1326 dB at +1.51% bytes. D1
  (`rho_cv` against rho = 0) was +0.0007 dB with `SE_noise` 0.0020. D2 (against OGC's VQ) was -0.0403 dB in all three
  processes, against a row using all 4,096 codewords to `gnvq_cv`'s 2,310-2,592 and 275,459 more bytes.
- **OGC's released code** reproduces its Table 19 train row to two decimals; our 16-probe metric's total trace is 0.919
  of their exact Gram's.

**E4q (section 17, branch `bench/gn-vq`): exploratory dissection inside C3DGS on train and treehill, no verdict
(Amendment 16 b).**
- **OGC's lead over GN-VQ is codebook use:** OGC's choices in GN-VQ's code (`lad_all`) come within 0.0013 dB (train)
  and 0.0009 dB (treehill) of OGC's VQ. Reseeding empty clusters (+0.0394 dB, train) and OGC's start (+0.0179 dB,
  treehill) are the large single steps; the regularization choices are each 0.0097 dB or less.
- **At equal bytes on train** OGC needs 14.42% fewer bytes than GN-VQ (BD-PSNR +0.0228 dB). `lam_cv` is OGC's default,
  1e-3, on both scenes.
- **C3DGS's own evaluation fails with the images on the CPU,** so treehill has none; protocol ii is unaffected.

**E5p (section 18, branch `bench/gn-vq`): exploratory pilot of E5's replication of OGC inside C3DGS on train, no verdict
(Amendment 17 c, Amendment 18).**
- **The mechanics hold:** four forked C3DGS processes, every row `ok`, C3DGS's evaluation of every row with the images on
  the CPU too, and OGC's code from its URL; the private dataset's copy failed git's ownership check in the preflight only.
- **Our derived VQ (`ogc_gram_ours`) reproduces OGC's labels and codebook exactly** in all four processes on the GPU.
- **On train OGC's VQ leads C3DGS's by +0.1292 dB BD-PSNR** (P1, -35.67% BD-rate; P2 +0.0641 dB / -25.84%; values
  only), and by +0.1690 dB at j = 0 with 482,562.5 more bytes: OGC's Lloyd with the identity metric (its init, reseeding
  and full-batch update, against C3DGS's minibatch moving averages) 47.9%, the trace weight 6.2%, the 16 x 16 metric
  45.9%.
- **Fine-tuning** reads `ogc_gram_ft` - `c3dgs_ft` +0.0211 and +0.2592 dB in the two processes (seed and image device
  confounded) at unequal bytes: it shrinks OGC's `features_rest` by 32.5% and grows C3DGS's by 2.4% / 2.3%. The quantizer
  mechanism is inferred; Amendment 18 note 2 records it from E5 on.

**E5 (section 19, branch `bench/gn-vq`): the pre-registered gate of the OGC replication inside C3DGS on bonsai, counter,
kitchen, room, truck, drjohnson and playroom (Amendment 17 d; Notes 1-4). E5 passes.**
- **P1, OGC's VQ against C3DGS's own:** BD-PSNR `P_bar` 0.3558 dB, positive on all 7 scenes, against 2 x `SE_noise`
  0.0065 dB.
- **P2, OGC's 16 x 16 Gram metric against its trace in the same Lloyd:** `P_bar` 0.1874 dB, positive on all 7 scenes,
  against 2 x `SE_noise` 0.0003 dB.
- **Exploratory:** the Gram metric gives about half of P1; after C3DGS's fine-tuning the lead is +0.0604 dB, whose
  interval holds the paper's +0.09 dB. Our derived VQ equals OGC's in every process.

**E5's secondaries (section 20, branch `bench/gn-vq`): measures E5 recorded and section 19 does not report, from the
same bundles; no new run and no verdict.**
- **Codewords and bytes:** OGC's rows use all 4,096 codewords and C3DGS's VQ 22.8% to 82.0% of them; 85.9% to 95.0% of
  OGC's extra bytes are its indices.
- **After fine-tuning** OGC's row is still larger on five scenes and smaller on counter and kitchen (ratio 0.9850 to
  1.0700), with no rate-matched value; the quantizer records show OGC's AC grid re-fitted to its codebook (scale x 1.58
  to 2.84) and its `features_rest` -25.9% to -10.0%.
- **The lead holds** under C3DGS's own evaluation, in SSIM and in LPIPS on every scene; the protocol gap is
  scene-dependent, not train's 0.410-0.523 dB.

**E6 part (b) (section 21, branch `bench/gn-vq`): the pre-registered fine-tuning curves on E5's seven scenes
(Amendment 19 c, with note 1, its erratum and note 2). Part (b) passes.**
- **P_FT, fine-tuned OGC against fine-tuned C3DGS at equal rate:** `P_bar` 0.0425 dB, positive on 6 of 7 scenes (drjohnson
  below 0), `P_bar` = 4.9 x `SE_noise` (seed noise only). This is the rate-matched value after fine-tuning section 20
  lacked.
- **Disclosure:** the hypothesis was formed after E5's results; part (b) is a pre-registered test on E5's scenes, not a
  held-out claim.
- **P1 replicated (report only):** `P_bar` 0.3556 dB, positive on 7 of 7 (E5: 0.3558). The BD-rate secondary is not
  interpretable on four scenes (shared PSNR range below 0.1 dB).

**E6 part (b), descriptive (section 22, branch `bench/gn-vq`): measures from part (b)'s bundles that Amendment 19 did
not pre-register; no new run and no verdict.**
- **P_FT is robust to leaving out any one scene** (every case passes all three criteria) but rests on the count: 6 of
  the 7 cases meet it with exactly 5. The across-scene SD of P_FT is 0.0373 dB, so t = 3.0.
- **Not byte placement:** with `ogc_gram_ft`'s bytes set to `c3dgs_ft`'s per j (a counterfactual, not equal rate) the
  mean is +0.0458 dB against `P_bar` +0.0425 dB. The ratio of the means of P_FT and P1 replicated is 0.1195, over
  different byte ranges.
- **Fine-tuning re-fits OGC's AC grid** (`ogc_gram_ft` x 1.59 to 3.16 against `c3dgs_ft` x 0.80 to 1.13), as sections 18
  and 20 inferred; across runs the fine-tuned pair's mean at j = 0 moves less (0.0085) than `SD_pool` (0.0326).

**E6 part (a) (section 23, branch `bench/gn-vq`): descriptive fine-tuning curves on flowers, treehill and train
(Amendment 19 b); no criterion.**
- **All three pre-registered predictions held on all three scenes.** Prediction 3 (P_FT below P1) held on treehill and
  train with P_FT below 0; on flowers P_FT was positive.
- **Train's P_FT is not interpreted:** its fine-tuned points move by up to 0.19 dB between runs. Treehill's P_FT stays
  negative with either seed at j = 0. Train's unfine-tuned BDs reproduce E5p's within 0.001 dB.
- **Section 22 d's pattern** (the per-j difference after fine-tuning rising with j) held on flowers but not on train or
  treehill.

**Fine-tuning and the int8 colour grids (section 24, branch `bench/gn-vq`): analysis-only corrections, descriptive and
post hoc; no run.**
- **The AC re-fit's documented effect is on bytes; that it causes the PSNR lead to shrink is untested,** and the
  exploratory correlations run the wrong way (the gain difference against OGC's AC ratio: rho -0.89 over the seven
  scenes).
- **P1 was measured with OGC's AC codebook clamped:** the grid before fine-tuning is the checkpoint's own feature range,
  and 24 to 157 of OGC's AC codebook values per process lie outside it; C3DGS's never do.
- **Fine-tuning closes most of the gap the VQ left** (slope 0.73), a trend that is partly an identity.

**The SE convention in E5's and E6's criterion 3 (section 25, branch `bench/gn-vq`): analysis only, not pre-registered;
no run.**
- **Each P is one seed-0 curve per scene,** so the matching standard error is `SD_pool` / sqrt(n), not the registered
  `SD_pool` / sqrt(2 n); the margins shrink by sqrt(2) (E6's P_FT from 4.88 to 3.45).
- **Every criterion still holds.** The registered verdicts stand under their pre-registered rule; this re-analysis
  changes none of them.

**E7 (section 26, branch `bench/gn-vq`): the within-process dissection of why OGC's lead shrinks with fine-tuning
(Amendment 20 f-h, with notes 1-5), on E5's seven scenes.**
- **Δ_refit (both colour grids frozen minus moving): equivalent; not superior,** not fragile (the same outcome under `SE_BD`). **Δ_cb (the codewords frozen
  minus training, grids fixed): equivalent; not superior,** not fragile (the same outcome under `SE_BD`).
- Δ_refit `Δ_bar` -0.020086807 dB, Δ_cb `Δ_bar` 0.008438079 dB (n = 7; `SE` 0.005561656 and 0.011134979); superiority and a TOST at δ = 0.07 dB, each Holm-corrected over the two primaries.
- **Disclosure:** the hypotheses were formed after E5's and E6's results on these scenes; E7 makes no held-out claim.

**Perceptual BD secondaries (section 27, branch `bench/gn-vq`): secondary, declared after the primary unblinding,
before computing these (`cf26643f`); no run, no verdict.**
- BD-SSIM and BD-LPIPS: every mean (P1, P2, P_FT, Delta_refit, Delta_cb) agrees in sign with its PSNR value.
- Per scene, P_FT agrees on 5 of 7 (BD-SSIM) and 6 of 7 (BD-LPIPS); Delta_refit on 5 of 7 and 4 of 7; Delta_cb on 7 of 7 and 6 of 7.

**BD robustness (section 28, branch `bench/gn-vq`): post hoc, report only, declared before computing these
(`39d41733`); no run, no verdict changed.**
- A PCHIP BD in place of the registered parabola: largest |difference| 0.0429 dB over the 86 BD values, median 0.0033 dB; no registered decision would differ (E5 P1 and P2, E6 P_FT, E7's two primaries and their robustness reading).
- The pointwise, rate-matched reading covers 18 of 258 configs (|byte gap| <= 1.0%); the bending count is the same by the slope criterion.

**Scene heterogeneity (section 29, branch `bench/gn-vq`): report only, no new run, no new BD value.**
- P1 0.3558 dB on the gate scenes against 0.0929 dB on the development scenes, P_FT 0.0425 dB against 0.0005 dB (registered fits); every development scene's P1 is below every gate scene's.
- The split was fixed by Amendments 7-15 before any OGC-against-C3DGS value on these scenes; it is not a random draw.

**Scene selection (section 30, branch `bench/gn-vq`): report only, post hoc, no new run, no new value.**
- Five gate scenes (bonsai, counter, kitchen, room, truck) were kept on GN-VQ's E2 outcomes; no scene was chosen or kept on an OGC outcome; drjohnson and playroom were placed on no outcome.
- GN-VQ's metric is the AC block of the 16 x 16 metric OGC's VQ ran on in E5-E7, so the selection plausibly favours the gate set; nothing here tests it.

**Indoor and outdoor (section 31, branch `bench/gn-vq`): post hoc, report only, no new run, no new BD value.**
- Indoor (six scenes) P1 0.3904 dB and P_FT 0.0467 dB against outdoor (four) 0.1068 and 0.0047 dB (registered fits); every indoor P1 is above every outdoor P1 under both fits.
- Apart from truck the split is the gate/development split, and it is confounded with dataset, data factor and camera; no cause is claimed.

**Transfer against lead (section 32, branch `bench/gn-vq`): post hoc, report only, declared before computing these (`98d1aba8`).**
- GN-VQ's train-to-test ratio and P1 rank almost alike on the eight scenes with both (Spearman rho +0.9524, exact p 0.0011; without treehill +0.9286, p 0.0067); P_FT does not (rho +0.5238, p 0.1966).
- The ratio chose the development scenes, so set membership and the ratio move together; nothing here separates them.

**R33, a training-views-only transfer ratio (section 33, branch `bench/gn-vq`): exploratory, report only, registered by Amendment 21 (`c697bcd6`) before any R33 data.**
- r_s is uninformative by Amendment 21 e's rule (S_between 0.112824 against 2 x median SE_s 0.112844, short by 1.95e-05), so no correlation of r_s is computed. GPU runs are not bit-reproducible (section 15), so a rerun could fall on either side; the registered single run decides, and R33 is not rerun (closing note, 2026-12-02).
- D_s (Gram stability) is informative (S_between 0.186816 against 0.050711); its rho with P1 is -0.4061 (one-sided exact p 0.1237); report only, no verdict.

**E10, OGC's labels against its codeword rule and a Schur-complement diagnostic (section 34, branch `bench/gn-vq`): exploratory, report only, registered by Amendment 22 (`2dbc5a36`) and its note 1 (`f127acfc`) before any E10 code or data.**
- R39: labels and codeword rule are co-adapted (Amendment 22 e's table, row 4; interaction +0.2683 dB, 90% CI [+0.1870, +0.3497], 7 of 7 scenes; PCHIP the same): OGC's labels under C3DGS's rule add +0.0255 dB and OGC's rule on C3DGS's labels +0.0526 dB, against P1* +0.3465 dB; the literal-row residual (+0.0090 dB) does not carry.
- R40: both drop rules drop (mean GN-predicted training-view gain g 0.1348 dB, below 0.26 dB for idea B and 0.2034 dB for idea C; the fixed 1e-3 ridge and the probe-consistent reading agree); report only, no verdict on any registered hypothesis.
- Dated note (2026-12-04, no new value): what could be seen before `e10.py` first ran; the residual row carries under no level or side, and row 4 rests on the interaction; R40's one undeclared choice leaves both drops under every reading; the scope of "co-adapted" (a swap without re-fit, partly expected by construction); R39's intervals are between-scene, so E29 does not bias them.

## Process notes

- **2026-11-08, recorded after the fact: two commits put a write-up and its checker together.** `d84720a8` (section
  24 item 4's erratum with `check_s24.py`'s update) and `0877a6d3` (section 25's later note on the BD fits' shape, with
  `check_s25.py`, CLAIMS E19, `test_gn.py`'s pin and the Limitations sentence) each committed the text with its code.
  This project's practice keeps them apart (section 21: `6bd340a0`, then `check_s21.py` in `251c305c`; section 25:
  `1b063523`, then `check_s25.py` in `3de53fc9`), and section 25's later note was computed with no declaration before
  it, which is why it is labelled post hoc. No history is rewritten and no number changes: each checker recomputes its
  section's text with no failure. From section 27 on, each post-hoc analysis is declared, committed alone and pushed
  before it is computed.
- **2026-12-12, before its code: `paper/tex/check_tex.py`'s rule 6 takes the CLAIMS number test's sign rule.** Rule 6
  (signs) has been declared only in the checker's own docstring (`4bec833a`, 2026-12-10; its wording fixed in
  `9ea0ed66`), never in a document, so this note declares the change, committed alone before the code that makes it.
  - **Signs.** Rule 6 uses the CLAIMS number test's sign semantics (`bench/gn/check_claims_numbers.py`, from
    `0283b514`): an unsigned paper number matches only non-negative sources; signed numbers and zero are handled
    exactly as CLAIMS handles them (a number written with a minus matches only a negative source, one written with a
    plus only a non-negative one; a zero written with a minus is negative, one written without it non-negative). The
    checker imports CLAIMS's comparison as it is.
  - **The magnitude allowlist is per occurrence.** An entry's key is (tex file, anchor text, number), plus a required
    sign word; its line number is for reporting only. The paper is written one sentence per line, so an entry's
    sentence is the line holding its anchor and its number.
  - **An entry fails** if its anchor is missing, its number is missing, its sign word is absent from the same sentence,
    or it matches nothing (no cited source number of either sign verifies the occurrence, or a non-negative one already
    does, so the entry is not needed). Per occurrence also means one occurrence: an entry naming two fails.
  - **The initial entries:** the two ends of the `.npz` range at `paper/tex/sec4_dissection.tex:66`, anchor "shrank
    by", sign word "shrank", sources FINDINGS s22 and CLAIMS F9, which print both ends negative.
  - Expected on the committed paper: every number checked as before, no failure, and exactly two allowlist hits.
- **2026-12-13, before its code: the both-signs audit's outcome; CLAIMS E13 written with signed values and CLAIMS's
  `MAGNITUDE` emptied; `paper/tex/check_tex.py` rule 6's entries pinned; a known limit, two rulings and E11's drop and
  stop keys.** The audit ran read-only at `0bab6285`; its records are in `audits/claims_sign_audit_20261213/`
  (`8ed478bf`). FINDINGS lines below are those of `0bab6285`, each with a short quoted anchor; this note adds 39 lines
  above them. Committed alone, before the CLAIMS and checker changes it declares.
  - **(a) The audit's readings are accepted as reported** (Dace confirmed). The one accidental pass: CLAIMS E13's
    `10.0` matched only section 20's `+10` angle label (line 4267, `| +10 | +2.998 / +2.617 |`, a row label of the
    per-angle fidelity table, in degrees); the value intended is `-10.0` (line 4321, `| playroom | -10.0% |`, and line
    4328, `(-25.9% to -10.0%)`).
  - **(b) CLAIMS.** E13 is rewritten with signed values: its clause "and OGC's `features_rest` compresses 25.9% to 10.0%
    smaller (C3DGS's -0.4% to +5.8%)" becomes "and `features_rest`'s size changes by -25.9% to -10.0% for OGC (C3DGS:
    -0.4% to +5.8%; negative = smaller)". CLAIMS's `MAGNITUDE` is emptied (its one entry, E13's 25.9, removed), and a
    test asserts that it stays empty. Any future CLAIMS magnitude entry needs per-occurrence pinned support first,
    declared in a dated note.
  - **(c) Rule 6's entries are pinned.** Each entry names a source file, a section, an anchor and a signed value. An
    entry is valid only if all hold: the anchor occurs exactly once within that section; on the anchor's line the
    pinned magnitude occurs at least once, and every occurrence there is negative; that magnitude equals the number as
    written, under `matches()`' rounding; the sign word is in the occurrence's sentence; the entry matches exactly one
    occurrence; and the pinned section is among the sections the tex line cites (check_tex already parses a line's
    cited sections). Entries decide before the strict match. An invalid entry fails as stale, and its occurrence then
    also goes through the strict match. The "not needed" rule is removed. Sign semantics stay CLAIMS's `matches()`.
    The pins: section 22 e, anchor "**The `.npz`:** `ogc_gram`" (line 4701), values `-10.68` and `-0.63`.
  - **(d) A known limit:** the number test checks presence only. Small integers and identifiers match many sources
    (A1's 17: 92), so their provenance is not checked.
  - **(e) E11 S2's ingest, kitchen's meta (Dace's ruling).** S2's own per-session setup records (the deadline, the OGC
    preflight, the time fields, the clone's attempts, note ii's coverage) are not S1 parts. Reasons: of a meta,
    `bench/gn/e11.py` reads only `dropped`, `stopped_17i`, `processes` and `ogc_seed_checks`; kitchen's holds neither of
    the first two in either copy, and S1's entries of the other two are identical in S2's copy but for the two
    processes S1 deferred (`j0_p0_o1`, `j0_p0_o2`), which S2 ran and settled; and S1's versions of the setup records and
    of the two deferred process entries survive in S1's committed copy (`80a45eb4`). Accepted as ingested in
    `0a255293`; no change.
  - **(f) Rule 6's three choices beyond the spec of 2026-12-12 (Dace's ruling):** an entry matching two occurrences
    fails: kept; an entry stale because a non-negative source already passes the number: replaced by (c); an entry
    whose file is outside the checked folder fails only when `paper/tex/` is checked: kept.
  - **(g) `dropped` and `stopped_17i`.** `bench/gn/e11.py` reads `dropped` and `stopped_17i` from each meta
    (`e11.py:164-166`, `361`); the runner writes them there only when set (`kaggle/gn_e11_scene.py` runs E7's job
    unchanged: `dropped` at `gn_e7_scene.py:239`, `250` and `594`, `stopped_17i` at `596`; the session summary copies
    both from the meta, `gn_e7_scene.py:639`). No S1 or S2 meta holds them, and every S1 and S2 summary records both as
    null for every scene (S1's summary holds five scenes, S2's seven).
- **2026-12-18, before its code: a correction to the note of 2026-12-13, item (g); the fresh-clone fixes (line endings,
  short hashes).** FINDINGS lines below are those of `baaf465f`, each with a short quoted anchor; this note adds 45
  lines after line 287, so above every line it names but item (g)'s (lines 283-287, "**(g) `dropped` and
  `stopped_17i`.**"). Committed alone, before the `.gitattributes`, checker and test changes it declares. No value
  changes.
  - **(a) 2026-12-14, a correction to the note of 2026-12-13, item (g): when the runner's drop and stop writes reach the
    saved meta.** Two of the four writes are saved at once: `gn_e7_scene.py:239` by `save()` at 240, and `:250` by
    `save()` at 251. `:594` (`dropped`) and `:596` (`stopped_17i`) are saved only at `:613`, after the process's rows are
    written (597-612). An exception there (in a row's record, its npz2ply record or its append, which in E11 refuses a
    second row of a config, `gn_e11_scene.py:83`) skips that save, and nothing after it saves: E11's wrapper's `finally`
    blocks (`gn_e11_scene.py:143-146`, `174-175`), `fork_job` (378-380) and `main`'s `finally` (273-276). The meta file,
    and so the bundle, would then lack the key. The session summary would lack it too: it reads the saved meta file
    (`summarize`, `gn_e7_scene.py:625-628`), not the job's in-memory meta, and copies both keys at 639. The attempt's
    record, saved at 578 before the write, keeps its action. E11 is unaffected: no attempt in any S1 or S2 meta records
    a drop or stop action (every one is `done`, saved at :578 before the writes), every process settled (S1's two
    deferred ones in S2), and every S1 and S2 summary records both keys as null (consistent with the attempts, though
    the summary reads the same saved file). No change to the runner or to `e11.py`.
  - **(b) Fresh-clone fixes.** A fresh clone of the fork's `bench/gn-vq` at `94f9ac1e` with `core.autocrlf=true` (14,467
    objects) failed 4 tests of the gate's suite (297 passed); this repository's own checkout passes them.
    - **Line endings (`test_section_35`).** The clone checked out the two E29 outputs,
      `kaggle/e29_breakeven/e29_breakeven.json` and `.md` (`774b9f19`), as CRLF, and `bench/gn/check_s35.py` hashes
      their bytes (section 35's results block, line 6822, "Written by `check_s35.py`'s `render()` from
      `kaggle/e29_breakeven/e29_breakeven.json`"). The fix: the line `kaggle/e29_breakeven/** -text` in
      `.gitattributes`, so they are stored and checked out byte for byte whatever a clone's `core.autocrlf`; their
      blobs do not change. No line is added for `bench/gn/e11.py`'s output: `e11.py` fixes no committed location
      (`--out` is required, `e11.py:437`; its docstring, `e11.py:5`, and HANDOFF give only "a path outside the
      bundles"); E11's bundles (`kaggle/gn_e11/`) are already under `kaggle/gn_*/** -text`. A test asserts the
      attributes with `git check-attr text eol`: `-text` on the two E29 outputs and on a sample E6 and E7 bundle file;
      `eol=lf` on `kaggle/gn_e5s_preflight.ipynb` and `kaggle/gn_e5_bench_S1.ipynb` to `S3`.
    - **Short hashes (`test_section_29_scene_heterogeneity`, `test_section_30_scene_selection`,
      `test_check_s30_scan_scope_frozen_to_e0_e4q`).** `check_s29.py:54` and `check_s30.py:70` read `git log`'s `%h`,
      whose length is git's automatic one: 8 characters in this repository (upstream's history included), 7 in a
      fresh clone of the fork (under git's 16,384-object threshold), against the 8-character hashes sections 29 and
      30 print (line 6138, "Amendment 9 (`1ae0c05b`, 2026-09-22)"; line 6170, "**Amendment 9 b** (`1ae0c05b`,
      2026-09-22;"). The fix: both read `%H` and keep its first 8 characters, whatever the automatic length or
      `core.abbrev`. No stored value changes; check_s30's frozen scan scope (`E0_E4Q_DIRS`) is untouched. A test runs
      both checkers with `core.abbrev` forced to 7 and to 12.
    - **The other short hashes in the checkers and tests** (`bench/`, `kaggle/`, `paper/`, `tests/`; `%h`, `--short`,
      `--abbrev`, `rev-parse --short`). `bench/gn/check_s26.py:484` (`declaration_commit()`) and `:1032`
      (`bundle_commits()`) read `%h` with `--abbrev=8`, which already gives 8 characters under any `core.abbrev` but
      lengthens a prefix that is ambiguous; their output is compared with stored hashes (section 26's sources, line
      5273, "**The sources,** each with its ingest commit:", and its declaration, line 5421, "declared at `c95c369f`
      before unblinding"), so they get the same fix, and the same test covers them. `kaggle/gated_commit.py:214`
      (`rev-parse --short HEAD`, printed in its message only) and `kaggle/gate.sh:22` (`git status --short`, no hash)
      compare nothing with a stored value: unchanged.
- **2026-12-19, before E11's analysis runs: two facts about the note of 2026-12-18; E11's analysis output, declared.**
  FINDINGS lines below are those of `8c61d8f2`; this note adds its lines after them. Committed alone, before the
  `.gitattributes` line, the run and the data commit it declares. No value changes.
  - **(a) The dates of the 2026-12-18 note's item (a)** (lines 293-304, "**(a) 2026-12-14, a correction to the note of
    2026-12-13, item (g)"): it was drafted on 2026-12-14 (recorded in HANDOFF at `baaf465f`); its "E11 is unaffected"
    sentence was replaced and the item committed on 2026-12-18 (`97f4b885`).
  - **(b) check_s26.** `0a9bd70f` also changed `bench/gn/check_s26.py:484` and `:1032` from `%h --abbrev=8` to `%H` cut
    to `[:8]`, as the same fix (the 2026-12-18 note's item (b), lines 326-330, "`bench/gn/check_s26.py:484`
    (`declaration_commit()`)"); their outputs are unchanged (the stored hashes are 8 characters).
  - **(c) E11's analysis output location, declared before the run:** `kaggle/e11_analysis/` (`e11_analysis.json` and the
    run log, `e11_run.log`), stored byte for byte (`-text`). e11.py runs once as `.venv/Scripts/python.exe
    bench/gn/e11.py kaggle/gn_e11 --out kaggle/e11_analysis/e11_analysis.json`: root kaggle/gn_e11 (S1 80a45eb4, S2
    0a255293; manifest.json not read) plus its built-in defaults (E29 break-even 774b9f19, E6 S1-S3 and E7 S1-S11
    results). Interpreter: Python 3.13.14, scipy 1.17.1, numpy 2.2.5. The JSON is written on Windows in text mode
    (CRLF) and stored as written. A section-36 check hashes the committed bytes; if it regenerates the output, it
    compares parsed JSON, not bytes. A second run, identical but for `--out`, which points to a scratch path outside the
    repository, checks that the output is byte-identical.
- **2026-12-21, after the fact: post hoc quantities computed before declaration.** FINDINGS lines below are those of
  `b37cc8b2`, each with a quoted anchor; this note adds its lines after line 349. Committed alone, before the audit
  record and the post hoc result file. No value changes. While E11's committed output (911980a6) was being reviewed, the
  following were computed in scratch before any declaration, contrary to this file's rule that post hoc analyses are
  declared before they are computed (lines 230-231, "each post-hoc analysis is declared, committed alone and pushed
  before it is computed"): first during review outside the repo, then recomputed by Claude Code
  (audits/e11_review_20261220/).
  - (1) Per row (ogc_gram, ogc_gram_ft, ogc_gram_ft_g, refit_term, c3dgs, c3dgs_ft): per-scene shares, Bartlett's test,
    Cochran's C, Satterthwaite df_eff and the 90% upper bound at df_eff, with and without kitchen.
  - (2) readings.registered re-marked at that bound.
  - (3) Each leave-one-out case's own six-scene sigma_R, its df-12 upper bound, and the re-marks.
  - (4) Kitchen's and bonsai's per-process PSNR_ii by session.
  - Section 36 reports them labelled 'post hoc, computed before declaration'. None enters any verdict, test of record
    or CLAIMS status; the registered readings (23 e 5) stay primary.
- **2026-12-23, before its code: `kaggle/HANDOFF.md` is split, and the checkers that read it read both files.** Committed
  alone, before the checker and test changes and the split it declares. No value, verdict or section text changes.
  - **The split.** `kaggle/HANDOFF.md` keeps the current state; everything else moves, word for word and in its order, to
    `kaggle/HANDOFF_ARCHIVE.md`, whose top names the last commit before the split. A place in HANDOFF that this file
    cites by section title (as "E3p notebook" and "E4p notebook") is then in the archive; one cited by line number is at
    the commit its citation names (section 36: `b70c94d8`).
  - **The readers.** Three pytest tests read HANDOFF from the working tree: section 13's checker (`bench/gn/check_s13.py`)
    and section 16's (`bench/gn/check_s16.py`), for the pre-run estimates those sections quote, and the appendix tables'
    test (`_appendix_failures` in `bench/gn/test_gn.py`), for the commits HANDOFF records. All three will read the text
    of the two files together, through one function; the archive is optional, so they also pass before the split. What
    they compare does not change. `check_s36.py` reads HANDOFF at `b70c94d8` and is unchanged.

## Sources

- Sections 1 and 2: every number comes from `kaggle/run2/tilequant/` (one Kaggle session on 2x T4, gsplat
  commit `b0998765`, `bench/tilequant`). That session restored nothing from earlier runs: it rebuilt
  the gsplat wheel, trained both scenes from scratch ("training #2") and ran all run-1 and run-2
  configs on those checkpoints, so the numbers are self-consistent.
- Section 3: training #1 (earlier Kaggle session); numbers from its `decision.json` and CSV,
  as reported by Dace. Its files are not in this repository.
- Section 5: every number comes from `kaggle/run4/tilequant/` (one Kaggle session, gsplat commit
  `f7ce5262`). It restored the run-3 output, reused the garden / bicycle checkpoints and their rows
  (training #2, commits `b0998765` and `f9b61526`) and trained the other 7 scenes itself.
- Section 6: every number comes from `kaggle/run5/tilequant/` (one Kaggle session, gsplat commit
  `3bc8eb6c`). It restored the run-4 output, rebuilt the gsplat wheel, reused the 9 run-4 MipNeRF360
  checkpoints and trained the 2 Tanks & Temples scenes itself. Two bundle files were regenerated
  locally from the bundle's own result files after a label fix (commit `1b4d40f8`):
  `run5_tt_table.csv` (only its reference-row label changes) and `rd_run5.png` (memory in decimal GB,
  titles no longer overlap). Every other file is as downloaded.
- Section 8: every number comes from `kaggle/gn_e0/gn/` (one Kaggle session on 2x T4, 2026-09-20,
  gsplat commit `cd3139c2` on `bench/gn-vq`, the run-5 wheel reused). It restored the run-5 output:
  the garden / bicycle checkpoints, the seed-0 PLAS order, the run-3 clustering caches (used for
  K = 65,536) and `run3_results.csv`. The bundle is unpacked unchanged in `kaggle/gn_e0/gn/`.
- Section 9: every number comes from `kaggle/gn_e1/gn1/` (one Kaggle session on 2x T4, rows timestamped
  2026-09-20, gsplat commit `9b6c5bab` on `bench/gn-vq`, the run-5 wheel reused). It restored the run-5
  output (the garden / bicycle checkpoints, the seed-0 PLAS order, the run-3 `lloyd_wopa_area` caches
  for seeds 0-2) and E0's GN cache. The bundle is unpacked unchanged in `kaggle/gn_e1/gn1/`. A script
  recomputed every number in the section from those files and checked each against the text.
- Section 10: every number comes from `kaggle/gn_e2/gn2/` (one Kaggle session on 2x T4, rows
  timestamped 2026-09-21T23:03 to 2026-09-22T03:49, gsplat commit `515ca4a1` on `bench/gn-vq`, the run-5
  wheel reused) and, for the post-hoc items, from `kaggle/gn_e2/bd_sensitivity.json`, which
  `bench/gn/bd_sensitivity.py` computes from that bundle alone. The session restored the run-5 output
  (the 11 checkpoints, their seed-0 PLAS orders, the run-3 / run-4 `lloyd_wopa_area` K = 65,536 caches)
  and a GN cache for garden and bicycle from an earlier output. The bundle is unpacked unchanged in
  `kaggle/gn_e2/gn2/`. A script recomputed every number in the section from those two sources and
  checked each against the text.
- Section 11: every number comes from `kaggle/gn_e2b/gn2b/` (one Kaggle session on 2x T4, rows
  timestamped 2026-09-25T19:02 to 20:28, gsplat commit `0d180360` on `bench/gn-vq`, a restored wheel
  reused) and, for E2's comparator rows, from `kaggle/gn_e2/gn2/`. Every row used E2's full `M` and E2's
  warm starts, restored from E2's notebook output (`m_source`, `warm_start_source`). The bundle is
  unpacked unchanged in `kaggle/gn_e2b/gn2b/`. `bench/gn/check_s11.py` recomputes every number in the
  section from those two sources and checks each against the text (`python bench/gn/check_s11.py`,
  0 failures).
- Section 13: every number comes from `kaggle/gn_e3p/gn3p/` (one Kaggle session on 2x T4, rows
  timestamped 2026-09-27T21:11 to 2026-09-28T02:32, gsplat commit `12774353` on `bench/gn-vq`, a restored
  wheel reused), except the published PSNRs (arXiv 2308.04079v1, Tables 5 and 8), the pre-run estimate
  (HANDOFF, "E3p notebook") and, in the post-hoc cost estimate, E2c's and E2's per-K times
  (`kaggle/gn_e2c/gn2c/`, `kaggle/gn_e2/gn2/`) and the 13 scenes' splat counts (kaggle/E3_SCOUTING.md a).
  The bundle is unpacked unchanged in `kaggle/gn_e3p/gn3p/` (`25f2133a`). `bench/gn/check_s13.py`
  recomputes every number in the section from those files and checks each against the text.
- Section 14: every number comes from the two E3q bundles, each unpacked unchanged:
  - attempt 1: `kaggle/gn_e3q/attempt1/gn3q/` (`59303486`; one Kaggle session, 2026-09-28, gsplat commit
    `27ea27db`);
  - attempt 2: `kaggle/gn_e3q/attempt2/gn3q/` (`a6c6f725`; one Kaggle session, rows timestamped
    2026-09-28T20:08, gsplat commit `b7125673`).

  Both sessions reused a restored wheel and E3p's fetched members. The exceptions are C3DGS's published row (arXiv
  2401.02436v2, Table 9, row train), E3p's rows and its protocol gap (`kaggle/gn_e3p/gn3p/`, section 13), and the
  note on `load_npz` / `save_ply`, which was read from C3DGS's source at `2a234af5`. Every number was recomputed
  from those files by a script and checked against the text.
- Section 15: every number comes from `kaggle/gn_e3r/gn3r/` (`9c28cc89`; one Kaggle session on 2x T4, rows timestamped
  2026-09-30T12:15 to 14:11, gsplat commit `b27e1421`, a restored wheel and E3p's fetched members reused), unpacked
  unchanged. The exceptions are E3p's and E3q's rows (`kaggle/gn_e3p/gn3p/`, `kaggle/gn_e3q/attempt2/gn3q/`), E2c's
  iteration counts (`kaggle/gn_e2c/gn2c/`), the memory check (`kaggle/gn_e3r_memory/e3r_memory.json`), the runtime
  estimate (`bench/gn/e3r_estimate.py`), and the geometry diagnosis, read from this repository's hooks, wrapper and
  `bench/gn/` and from C3DGS's source at `2a234af5`. `bench/gn/check_s15.py` recomputes every number in the section
  from those files and checks each against the text.
- Section 16: every number comes from `kaggle/gn_e4p/gn4p/` (`60c4839b`; one Kaggle session on 2x T4, rows timestamped
  2026-10-01T18:02 to 20:16, gsplat commit `24950320`, a restored wheel and E3p's fetched members reused), unpacked
  unchanged. The exceptions are the pre-run estimate (HANDOFF, "E4p notebook"), E3r's rows and section 15's numbers
  (`kaggle/gn_e3r/gn3r/`), note i's feasibility (PREREG_GN.md Amendment 15 i) and the readings of code: this repository's
  job, hooks, wrapper and `bench/gn/`, OGC's `vq.py` at `49ccae72` and C3DGS's source at `2a234af5`.
  `bench/gn/check_s16.py` recomputes every number in the section from those files and checks each against the text.
- Section 17: every number comes from `kaggle/gn_e4q/gn4q/` (`1d986d1a`; one Kaggle session on 2x T4, rows timestamped
  2026-10-02T11:54 to 15:48, gsplat commit `c0e34e8e`, a restored wheel and E3p's fetched train members reused),
  unpacked unchanged. The exceptions are E4p's rows in the post hoc chain (`kaggle/gn_e4p/gn4p/`), Amendment 16 e's
  estimate and note i's feasibility (PREREG_GN.md), the test of `lad_all` against OGC's code (`bench/gn/test_gn.py`),
  and the readings of code: this repository's job, hooks and stand-in, OGC's `vq.py` at `49ccae72` and C3DGS's source
  at `2a234af5`. The post hoc BD checks use `bench/gn/g2.py`'s fit. `bench/gn/check_s17.py` recomputes every number in
  the section from those files and checks each against the text.
- Section 18: every number comes from `kaggle/gn_e5p/attempt2/gn5p/` (`8eadc81e`; one Kaggle session on 2x T4, rows
  timestamped 2026-10-09T14:27 to 15:49, gsplat commit `27c7731b`, a built wheel and E3p's fetched train members
  reused), unpacked unchanged. The exceptions are E4q's rows and section 17's values (`kaggle/gn_e4q/gn4q/`), E4p's
  fine-tuned rows and section 16's note ii (`kaggle/gn_e4p/gn4p/`), the runtime estimate
  (`bench/gn/e5_estimate.py`, `estimate(1)`, Amendment 18 d), the paper's Table 1, and the readings of code: this
  repository's job and hooks, and C3DGS's source at `2a234af5`. `bench/gn/check_s18.py` recomputes every number in the section from those files and checks each against the text.
- Section 19: every number comes from the three E5 session bundles, `kaggle/gn_e5/S1/gn5/` (`9a90dabb`),
  `kaggle/gn_e5/S2/gn5/` (`1710cc8a`) and `kaggle/gn_e5/S3/gn5/` (`88b5ebed`), each unpacked unchanged (three Kaggle
  sessions on 2x T4, gsplat commits `d5a86840`, `30b096fc` and `cfedaeaa`, a restored wheel), through
  `bench/gn/e5_verdict.py`. The exceptions are Note 3's host figures (`bench/gn/e5_feasibility.py`), Note 4's estimates
  (`bench/gn/e5_estimate.py`), the paper's Table 1, and the readings of code (`bench/gn/e5.py`, `bench/gn/g2.py`).
  `bench/gn/check_s19.py` recomputes every number in the section from those files, with an independent BD fit beside
  the combiner's, and checks each against the text.
- Section 20: every number comes from the three E5 session bundles (as section 19) through `bench/gn/e5_verdict.py`'s
  merge and measures, and E5p's train rows (`kaggle/gn_e5p/attempt2/gn5p/`) for one reference value. The exceptions are
  the OGC paper's Table 12 values as `kaggle/RELATED_WORK_OGC.md` quotes them, and section 14's protocol gap. The BD on
  SSIM and LPIPS uses `bench/gn/g2.py`'s fit. `bench/gn/check_s20.py` recomputes every number in the section from those
  files and checks each against the text.
- Section 21: every number comes from the three E6 part (b) session bundles, `kaggle/gn_e6/S1/gn6/` (`87cc6a59`),
  `kaggle/gn_e6/S2/gn6/` (`94551278`) and `kaggle/gn_e6/S3/gn6/` (`13a95aa1`), each unpacked unchanged (three Kaggle
  sessions on 2x T4, gsplat commits `8f8295d5`, `9371e81f` and `aaf7560b`, a restored wheel), each scene from the session
  that ran it, through `bench/gn/e6.py b`. The exceptions are E5's P1 from E5's bundles (`9a90dabb`, `1710cc8a`,
  `88b5ebed`) and the readings of code. `bench/gn/check_s21.py` recomputes every number in the section from those files,
  with its own BD fit beside the tool's and the sessions' summaries, and checks each against the text.
- Section 22: every number comes from the three E6 part (b) session bundles (as section 21) and, for the cross-run
  comparison, E5's three bundles (`9a90dabb`, `1710cc8a`, `88b5ebed`). `bench/gn/check_s22.py` recomputes every number
  in the section from those files, with `bench/gn/check_s21.py`'s loaders and its own BD fit, and checks each against
  the text.
- Section 23: every number comes from the two E6 part (a) session bundles, `kaggle/gn_e6/S4/gn6/` (`9ce9b36e`) and
  `kaggle/gn_e6/S5/gn6/` (`6ff4877e`), each unpacked unchanged (two Kaggle sessions on 2x T4, gsplat commits `bef7ef60`
  and `eb0e0189`, a restored wheel), each scene from the session that ran it, through `bench/gn/e6.py a`. The exceptions
  are E5p attempt 2's train rows (`8eadc81e`), the part (b) bundles (`87cc6a59`, `94551278`, `13a95aa1`) for the gate
  scenes' ranges, and the quoted predictions from `kaggle/PREREG_GN.md` (`f7716485`). `bench/gn/check_s23.py`
  recomputes every number in the section from those files, with `bench/gn/check_s21.py`'s fit beside the tool's and the
  sessions' summaries, and checks each against the text.
- Section 24: every number comes from the three E6 part (b) session bundles, `kaggle/gn_e6/S1/gn6/` (`87cc6a59`),
  `S2/gn6/` (`94551278`) and `S3/gn6/` (`13a95aa1`), each scene from the session that ran it, and for E5's clamping
  counts from E5's bundles (`9a90dabb`, `1710cc8a`, `88b5ebed`). The readings of C3DGS's source (`2a234af5`) and of
  torch 2.11 are code reading, not checked. `bench/gn/check_s24.py` recomputes every number in the section from those
  files, with `bench/gn/check_s21.py`'s loaders, and checks each against the text.
- Section 25: every number comes from E5's three session bundles (`9a90dabb`, `1710cc8a`, `88b5ebed`) and E6 part
  (b)'s (`87cc6a59`, `94551278`, `13a95aa1`), each scene from the session that ran it. `bench/gn/check_s25.py`
  recomputes every number in the section from those files, with `bench/gn/check_s21.py`'s loaders, fit and criteria,
  and checks each against the text.
- Section 26: every number comes from the E7 session bundles, `kaggle/gn_e7/S1/gn7/` (`b592a57e`), `kaggle/gn_e7/S2/gn7/` (`d0d6df8a`), `kaggle/gn_e7/S3/gn7/` (`30431fc3`), `kaggle/gn_e7/S4/gn7/` (`04bdf4b6`), `kaggle/gn_e7/S5/gn7/` (`ddef31f4`), `kaggle/gn_e7/S6/gn7/` (`75d0209b`), `kaggle/gn_e7/S7/gn7/` (`a35487ab`), `kaggle/gn_e7/S8/gn7/` (`64fd4494`), `kaggle/gn_e7/S9/gn7/` (`505c2305`), `kaggle/gn_e7/S10/gn7/` (`ccb7a4f9`), `kaggle/gn_e7/S11/gn7/` (`32758a0e`), each unpacked unchanged, through
  `bench/gn/e7.py`; the exceptions are E5's and E6's values quoted beside E7's (secondary 4 and section 25's standard
  error) from their own bundles, and the quoted lines of `kaggle/PREREG_GN.md`. `bench/gn/check_s26.py` recomputes every
  number in the section from those files, with its own BD fit and tests beside the tool's and the sessions' summaries,
  and checks each against the text. The commit beside each bundle is its ingest; after ingest: `c8ba01f3` re-stored S1, S2, S3, S4, S5, S6, S7 with their line endings as in the zips.
- Section 27: every number comes from E5's three session bundles (`9a90dabb`, `1710cc8a`, `88b5ebed`), E6 part (b)'s
  (`87cc6a59`, `94551278`, `13a95aa1`) and E7's eleven (listed in section 26's entry), each scene from the session that
  ran it; no run. The declaration is `cf26643f`, pushed before any value was computed. `bench/gn/check_s27.py`
  recomputes every number with `bench/gn/e5.py`'s BD and its own fit, and checks each against the text.
- Section 28: every number comes from the bundles section 25's later note reads (E5's, E6 part (b)'s, E6 part (a)'s
  `9ce9b36e` and `6ff4877e`, and E7's eleven), each scene from the session that ran it; no run. The declaration is
  `39d41733`, pushed before any value was computed. `bench/gn/check_s28.py` recomputes every number with the tools
  (`bench/gn/e5.py`'s BD, scipy's PCHIP, `bench/gn/e7.py`'s tests) and with its own implementations, and checks each
  against the text.
- Section 29: every number comes from the committed meta files of E5 (`9a90dabb`, `1710cc8a`, `88b5ebed`) and E6
  part (a) (`9ce9b36e`, `6ff4877e`) and from section 28's computation (`bench/gn/check_s28.py`); amendment and section
  dates from git. `bench/gn/check_s29.py` recomputes every number and checks it against the text.
- Section 30: every quotation and line number comes from `kaggle/PREREG_GN.md`, section 10's table and
  `bench/gn/gn_metric.py`; which scenes have GN-VQ rows from the committed bundles' file names (`kaggle/gn_e1/gn1/`,
  `kaggle/gn_e2/gn2/`, `kaggle/gn_e2b/gn2b/`, `kaggle/gn_e2c/gn2c/`); amendment and section dates from git. No run.
- Section 31: every value comes from section 28's computation (`bench/gn/check_s28.py`), as section 29 tabulates it, and
  every data factor from the meta files section 29 reads; the labels from `paper/QUOTES.md`'s rows (Mip-NeRF 360, Inside-Out,
  Deep Blending, Tanks and Temples, Speedy-Splat). No run.
- Section 32: every ratio from section 10's table (its 4-decimal gains), every P value from section 28's computation
  as section 29 tabulates it; the exact p by enumerating all n! orderings. The declaration is `98d1aba8`, pushed before
  any value was computed. `bench/gn/check_s32.py` recomputes every number and checks it against the text. No run.
- Section 33: every R33 value comes from the two R33 session bundles, `kaggle/gn_r33/S1/` and `kaggle/gn_r33/S2/`
  (`62845f16`; two Kaggle sessions on 2x T4, both at gsplat commit `1d7ec069`, the same restored wheel), unpacked
  unchanged; the splits from E5's and E6's committed meta files; every P1 from section 28's computation as section 29
  tabulates it. Registered by Amendment 21 (`c697bcd6`) before any R33 data. `bench/gn/check_s33.py` recomputes every
  number, beside the pinned `kaggle/drafts/r33_cv_ratio.py` functions, and checks it against the text.
- Section 34: every E10 value comes from the two E10 session bundles, `kaggle/gn_e10/S1/` and `kaggle/gn_e10/S2/`
  (`a1a4cc21`; two Kaggle sessions on 2x T4, both at gsplat commit `7a72fded`, the same restored wheel; bundle sha256
  S1 `4007ab9a44685853ce0320e05f8e9ff44331e81983e24e7786f4b11934caeeb1`, S2
  `2e653c020ceca3dd0814de0863f13a48274e8f43b327460899872a9abaaf1ee2`, their byte sizes in `kaggle/gn_e10/manifest.json`;
  both zips archived at `F:\bundles_archive\` and re-hashed there, equal), unpacked unchanged, through
  `bench/gn/e10.py` (Amendment 22 e, f and note 1; committed in `bf693278` before its first run) and
  `bench/gn/e10_mechanics.py` (the smoke checklist scripted; same commit), whose outputs are committed in
  `kaggle/gn_e10/analysis/` after this section; FT_gain's check reads E6's committed rows. Registered by Amendment 22
  (`2dbc5a36`) and its note 1 (`f127acfc`) before any E10 code or data. Every number in the section is in the two
  tools' output, except the bundles' byte sizes (the manifest).
- Section 12: every number comes from `kaggle/gn_e2c/gn2c/` (one Kaggle session on 2x T4, rows
  timestamped 2026-09-26T17:57 to 21:45, gsplat commit `7617468e` on `bench/gn-vq`, a restored wheel
  reused) and, for E2's comparator rows and E2's own BD values, from `kaggle/gn_e2/gn2/`. Every row
  used E2's full `M` and E2's warm starts (`m_source`, `warm_start_source`). The bundle is unpacked
  unchanged in `kaggle/gn_e2c/gn2c/`. A script recomputed every number in the section from those two
  sources and checked each against the text.
- Section 4: every number comes from `kaggle/run3/tilequant/` (one Kaggle session, gsplat commit
  `f9b61526`). That session restored the run-2 output (training #2 checkpoints, seed-0 PLAS sort,
  run-1 / run-2 rows, gsplat wheel) and ran only the run-3 configs, so run-3 rows pair with the
  run-2 rows of the same checkpoints. 14 of its 22 files are byte-identical to `run2/tilequant/`;
  `timings.json` keeps the run-2 entries, with install / smoke / data overwritten by this session and
  the run-3 jobs added.

Setup: MipNeRF360 garden and bicycle, `examples/benchmarks/compression/mcmc.sh` settings (MCMC, 1M
Gaussians, data factor 4, LPIPS VGG). Size = `zip -r` of the compression directory, as in
`summarize_stats.py` (`zip_bytes`); raw file bytes (`size_bytes`) move the same way here. Unless noted:
PLAS sort seed 0, k-means seed 0. U = uncompressed PSNR of the same checkpoint.

### Sanity gate (`run2/tilequant/sanity_gate.json`)

Current-main CLI run (`mcmc.sh` eval command), no failures, no warnings:

| Scene | U (dB) | Compressed (dB) | Drop (dB) | zip bytes | zip vs repo 1M row | #Gaussians |
|---|---|---|---|---|---|---|
| garden | 27.315 | 26.862 | 0.453 | 16,449,239 | +2.6% | 1,000,000 |
| bicycle | 25.568 | 25.317 | 0.251 | 16,233,444 | +1.2% | 1,000,000 |

The repo row (`results/MipNeRF360.csv`, 1M) is a mean over 9 scenes, so only the drop and #Gaussians
are hard checks.

## 1. Tile-wise and smooth ranges (training #2)

Decision (`run2/tilequant/decision.json`): **`pr_worthy` = false, `tile_effect` = false, `global_only` = false.**

### At baseline bits (means 16, others 8)

| Config | garden dPSNR | garden zip | bicycle dPSNR | bicycle zip |
|---|---|---|---|---|
| `baseline` (global min/max) | 26.871 dB | 16,450,113 B | 25.322 dB | 16,235,216 B |
| `t8_m16_o8` | +0.027 | +27.1% | +0.054 | +29.5% |
| `t16_m16_o8` | +0.023 | +20.8% | +0.052 | +22.7% |
| `t32_m16_o8` | +0.025 | +16.7% | +0.050 | +18.1% |
| `t64_m16_o8` | +0.021 | +13.4% | +0.046 | +14.2% |
| `t128_m16_o8` | +0.016 | +9.9% | +0.045 | +10.2% |
| `smooth_t16_m16_o8` | +0.019 | +15.5% | +0.047 | +16.6% |
| `smooth_t32_m16_o8` | +0.020 | +11.6% | +0.044 | +12.0% |

Tiles reduce quantization error a little, and cost far more bytes than they save in PSNR.

### Boundary cost: plain tiles vs smooth ranges

PNG bytes of the plain tile config minus the smooth-range config at the same tile size and bits
(means 16 bits):

| Tile | Other bits | garden | bicycle |
|---|---|---|---|
| 16 | 8 | 0.87 MB | 0.99 MB |
| 16 | 7 | 0.93 MB | 1.05 MB |
| 16 | 6 | 0.92 MB | 1.04 MB |
| 32 | 8 | 0.85 MB | 0.98 MB |
| 32 | 7 | 0.87 MB | 1.00 MB |
| 32 | 6 | 0.85 MB | 0.97 MB |

Removing the range jumps at tile boundaries saves 0.85-1.05 MB of PNG bytes, but smooth ranges are
still +11.6% / +12.0% zip at tile 32 and baseline bits.

### Against the global reduced-bit front

The global front (baseline plus global configs with fewer bits) is `global_m8_o6`, `global_m10_o6`,
`global_m12_o6`, `global_m12_o7`, `global_m16_o6`, `global_m16_o7`, `baseline` on both scenes. All
22 tile and smooth configs whose zip size falls inside the front's size range sit below it at matched
size (linear interpolation):

| Scene | Best tile/smooth config | Margin to the global front |
|---|---|---|
| garden | `smooth_t16_m16_o6` | -0.068 dB |
| bicycle | `t64_m16_o6` | -0.087 dB |

For reference, `global_m16_o7` (other params at 7 bits): -0.054 / -0.048 dB at -7.8% / -7.8% zip.

### The collapse regime

With 8-bit means the global scheme collapses and tiles recover most of it:

| Other bits | garden global | garden tile 8 | bicycle global | bicycle tile 8 |
|---|---|---|---|---|
| 8 | 14.20 dB | 21.70 dB | 14.53 dB | 20.50 dB |
| 7 | 14.20 dB | 21.70 dB | 14.54 dB | 20.50 dB |
| 6 | 14.26 dB | 21.70 dB | 14.57 dB | 20.49 dB |

gsplat stores the log-transformed means with 16 bits, so its default never enters this regime.

### What is left for the PNG params

| Scene | U - baseline | U - best PNG-param config | Best config |
|---|---|---|---|
| garden | 0.444 dB | 0.417 dB | `t8_m16_o8` (+27.1% zip) |
| bicycle | 0.246 dB | 0.192 dB | `t8_m16_o8` (+29.5% zip) |

Even the best PNG-param config leaves most of the loss in place, which points at shN (section 2).

### PLAS sort-seed robustness

Paired deltas against the baseline of the same sort seed, for the 3 configs picked from seed 0:

| Config | Scene | dPSNR (seeds 0 / 1 / 2) | zip (seeds 0 / 1 / 2) |
|---|---|---|---|
| `global_m16_o7` | garden | -0.054 / -0.054 / -0.054 | -7.84% / -7.84% / -7.84% |
| `global_m16_o7` | bicycle | -0.048 / -0.048 / -0.048 | -7.81% / -7.81% / -7.81% |
| `smooth_t16_m16_o6` | garden | -0.075 / -0.086 / -0.081 | -1.06% / -1.02% / -1.03% |
| `smooth_t16_m16_o6` | bicycle | -0.093 / -0.090 / -0.096 | -0.26% / -0.26% / -0.26% |
| `t64_m16_o6` | garden | -0.091 / -0.093 / -0.090 | -3.21% / -3.24% / -3.20% |
| `t64_m16_o6` | bicycle | -0.103 / -0.100 / -0.095 | -2.61% / -2.66% / -2.63% |

Global configs have the same PSNR for every sort order: one min/max per channel, and the extra sort
seeds reuse the seed-0 k-means centroids (baseline PSNR 26.871 / 25.322 dB on all three seeds). None of
the three configs beats the baseline on any seed.

![Size vs PSNR, run 1 configs](run2/tilequant/rd_size_vs_psnr.png)

### Why

At 16-bit means the PNG params are not where the loss is: U - baseline is 0.444 / 0.246 dB and the
best PNG-param config closes only 0.027 / 0.054 dB of it. Tile ranges make the PNG files larger
(tile 8 at baseline bits: +3.73 / +4.05 MB of PNG bytes) and add per-tile bounds on top
(0.73 / 0.74 MB). Smooth ranges remove 0.85-1.05 MB of that PNG growth, not enough to get near the
baseline size. At matched size the global scheme with fewer bits gives more PSNR (front comparison).

## 2. shN codebook (training #2)

`_compress_kmeans` clusters shN into 65,536 centroids (torchpq, manhattan) and quantizes the
65,536 x 45 codebook to 6 bits with one scalar min/max. Decision (`run2/tilequant/shn_decision.json`):
**`pr_worthy` = false.**

### Decomposition (approximate; PSNR losses are not additive)

| Term | garden | bicycle |
|---|---|---|
| U - baseline (total) | 0.434 dB | 0.237 dB |
| U - P (shN loss; PNG params raw float32) | 0.403 dB | 0.176 dB |
| U - S (PNG-param loss; shN raw float32) | 0.034 dB | 0.063 dB |
| S - F (clustering; float centroids vs raw shN) | 0.374 dB | 0.163 dB |
| F - baseline (6-bit centroid quantization) | 0.026 dB | 0.011 dB |

This run-2 baseline re-runs k-means with a fixed seed and caches the float centroids, so its PSNR
(26.881 / 25.331 dB) differs slightly from the section-1 baseline, which used the k-means result of
the sort cache (26.871 / 25.322 dB).

### Configs at k-means seed 0 (deltas vs the run-2 baseline)

| Config | garden dPSNR | garden zip | bicycle dPSNR | bicycle zip |
|---|---|---|---|---|
| `baseline` | 26.881 dB | 16,449,880 B | 25.331 dB | 16,242,031 B |
| `F_float_centroids` | +0.026 | +57.8% | +0.011 | +57.6% |
| `dim_b5` (45 min/max, 5 bits) | -0.010 | -0.6% | -0.022 | -1.7% |
| `dim_b6` | +0.018 | +1.7% | +0.005 | +0.7% |
| `dim_b7` | +0.024 | +3.4% | +0.010 | +2.5% |
| `dim_b8` | +0.026 | +5.2% | +0.011 | +4.2% |
| `band_b5` (9 min/max, 5 bits) | -0.033 | -1.4% | -0.022 | -2.0% |
| `band_b6` | +0.013 | +0.9% | +0.003 | +0.3% |
| `k32768_dim_b6` | -0.054 | -3.7% | -0.041 | -4.8% |
| `drop3_dim_b6` (SH band 3 dropped) | -1.057 | -3.3% | -0.873 | -4.3% |

- `dim_b8` recovers the centroid-quantization share (+0.026 / +0.011 dB vs F - baseline
  0.026 / 0.011 dB) at +5.2% / +4.2% zip. This matches the decomposition, which supports the
  implementation.
- `k32768_dim_b6` sits -0.019 / -0.003 dB from the section-1 global front at its zip size, within the
  baseline's k-means seed spread below.
- `drop3_dim_b6` loses 1.06 / 0.87 dB. Section 4 (`sh2_render`) shows that SH band 3 itself carries
  1.37 / 0.99 dB of the uncompressed checkpoint.

### k-means seed robustness

Baseline over k-means seeds 0 / 1 / 2:

| Scene | PSNR (dB) | zip bytes | PSNR spread | zip spread (max - min) / mean |
|---|---|---|---|---|
| garden | 26.881 / 26.862 / 26.864 | 16,449,880 / 16,412,541 / 16,440,902 | 0.019 dB | 0.23% |
| bicycle | 25.331 / 25.331 / 25.325 | 16,242,031 / 16,217,116 / 16,268,202 | 0.007 dB | 0.31% |

The two configs picked from seed 0 (`dim_b5`, `band_b5`; smaller than the baseline but lower PSNR)
stay below the baseline on seeds 1 and 2:

| Config | Scene | dPSNR (seeds 1 / 2) | zip (seeds 1 / 2) |
|---|---|---|---|
| `dim_b5` | garden | -0.009 / -0.010 | -0.50% / -0.54% |
| `dim_b5` | bicycle | -0.016 / -0.012 | -1.40% / -1.72% |
| `band_b5` | garden | -0.046 / -0.033 | -1.30% / -1.31% |
| `band_b5` | bicycle | -0.030 / -0.016 | -1.87% / -2.02% |

![Size vs PSNR, shN codebook configs](run2/tilequant/rd_shn.png)

### Why

The codebook quantization costs about 0.026 / 0.011 dB, so better ranges (per dimension or per band)
can gain at most about that; `dim_b8` reaches it at +5.2% / +4.2% zip. The large term is the clustering itself
(0.374 / 0.163 dB): 1M Gaussians share 65,536 centroids.

## 3. Replication: training #1

**Training #1 (earlier Kaggle session; numbers from its `decision.json` and CSV, reported by Dace).**
Its files are not in this repository and were not re-checked here. Training #2 values are from
`kaggle/run2/tilequant/`.

| Metric | Training #1 (garden / bicycle) | Training #2 (garden / bicycle) |
|---|---|---|
| `pr_worthy`, `tile_effect`, `global_only` | false, false, false | false, false, false |
| Best margin to the global front | -0.063 / -0.072 dB | -0.068 / -0.087 dB |
| U - baseline | 0.447 / 0.249 dB | 0.444 / 0.246 dB |
| `t8_m16_o8` | +0.024 / +0.055 dB at +25.9% / +30.3% zip | +0.027 / +0.054 dB at +27.1% / +29.5% zip |
| Global 8-bit means -> tile 8 | 14.62 / 14.53 -> 21.69 / 20.52 dB | 14.20 / 14.53 -> 21.70 / 20.50 dB (other params 8 bits) |
| `global_m16_o7` | -0.062 / -0.053 dB at -7.8% zip | -0.054 / -0.048 dB at -7.8% / -7.8% zip |

The conclusions of section 1 hold for both trainings.

## 4. Run 3: shN k-means clustering levers (training #2)

Every config keeps the library shN format (65,536 centroids, 6-bit scalar codebook quantization in the
unchanged `_compress_kmeans`, uint16 labels, unchanged `_decompress_kmeans`, seed-0 PLAS sort); only
the clustering differs. Reference for every delta: the run-2 `baseline` row (`shn_results.csv`) of the
same scene and k-means seed.

| Config | Clustering |
|---|---|
| `manhattan_log` | torchpq `KMeans(distance="manhattan")` as in the library, with its per-iteration log (check, not a candidate) |
| `euclid` | torchpq `distance="euclidean"` |
| `lloyd_w1` | benchmark Lloyd (euclidean assignment, weighted mean update), weights 1 (control for `euclid`) |
| `lloyd_wopa` | same, weights `sigmoid(opacity)` |
| `lloyd_wopa_area` | same, weights `sigmoid(opacity) * exp(sum of the two largest log-scales)` |
| `iters_x` | torchpq manhattan, `max_iter` 300 (ran because `manhattan_log` stopped at `max_iter` 100) |
| `sh2_render` | no compression: uncompressed checkpoint with SH band 3 set to 0 |

The Lloyd runs use torchpq's init (k data points from `np.random.choice` with the same seed), iteration
budget (100), stopping rule (summed squared centroid change <= 1e-4) and empty-cluster rule.

### Decision (`run3/tilequant/run3_decision.json`), as recorded

**`pr_worthy` = false, `pr_worthy_configs` = [].** Rule: PSNR >=, SSIM >=, LPIPS <=, zip bytes and
raw bytes <= 1.003 x the baseline, on both scenes and k-means seeds 0, 1 and 2. Seeds 1 and 2 ran for
the two configs ranked best at seed 0 (`run3_seed_selection.json`: `lloyd_wopa`, `lloyd_wopa_area`),
so the other candidates are incomplete by design.

| Config | complete | beats_all | Cells that fail the rule |
|---|---|---|---|
| `lloyd_wopa` | true | false | garden seed 2 (LPIPS +0.00005) |
| `lloyd_wopa_area` | true | false | garden seed 0 (SSIM -0.00016), garden seed 2 (SSIM -0.00009) |
| `iters_x` | false | false | garden seed 0 (PSNR -0.0003, SSIM -0.000004) |
| `euclid` | false | false | garden and bicycle seed 0 (PSNR, SSIM, LPIPS) |
| `lloyd_w1` | false | false | garden and bicycle seed 0 (PSNR, SSIM, LPIPS) |

### Check: the torchpq manhattan re-run reproduces run 2

`manhattan_log` (k-means seed 0) against the run-2 seed-0 baseline: PSNR, SSIM and LPIPS are identical,
and so are raw bytes, PNG bytes and `shN.npz` bytes, on both scenes. Only the zip size differs, by
+109 / +108 B; `zip -r` also stores the run directory path, which differs between the two scripts
(`/tmp/tilequant_shn_runs/.../baseline` vs `/tmp/tilequant_run3_runs/.../manhattan_log`). torchpq
k-means is deterministic per seed across sessions, so pairing run-3 rows with run-2 baselines is valid.
This was checked at seed 0; seeds 1 and 2 rely on the same determinism. (Correction from run 5,
section 6: across 9 scenes, torchpq reproduces to about 0.002 dB, not always bit-exactly.)

torchpq manhattan did not meet its own stopping rule: after 100 iterations the centroid change was
0.0107 / 0.0238 (tol 1e-4) on garden / bicycle.

### k-means seed 0: all configs (garden / bicycle)

| Config | dPSNR (dB) | dSSIM | dLPIPS | zip | Iterations | k-means time |
|---|---|---|---|---|---|---|
| `manhattan_log` | 0 / 0 | 0 / 0 | 0 / 0 | +109 / +108 B | 100 / 100 | 419 / 432 s |
| `euclid` | -0.038 / -0.022 | -0.00045 / -0.00027 | +0.00025 / +0.00023 | +0.18% / +0.05% | 100 / 42 | 422 / 233 s |
| `lloyd_w1` | -0.036 / -0.023 | -0.00043 / -0.00028 | +0.00024 / +0.00021 | +0.18% / +0.05% | 100 / 39 | 628 / 281 s |
| `lloyd_wopa` | +0.032 / +0.016 | +0.00025 / +0.00054 | -0.00033 / -0.00035 | -0.19% / -0.08% | 100 / 44 | 633 / 317 s |
| `lloyd_wopa_area` | +0.082 / +0.027 | -0.00016 / +0.00005 | -0.00083 / -0.00094 | -0.25% / -0.14% | 100 / 56 | 642 / 405 s |
| `iters_x` | -0.0003 / +0.0022 | -0.000004 / +0.00002 | -0.000007 / -0.000009 | -0.0004% / +0.006% | 203 / 269 | 868 / 1155 s |

- `lloyd_w1` matches `euclid` (PSNR within 0.0017 / 0.0010 dB, zip within 163 / 4 B), which supports
  the Lloyd implementation.
- Unweighted euclidean clustering (torchpq or Lloyd) is worse than manhattan: -0.036 to -0.038 dB on
  garden, -0.022 to -0.023 dB on bicycle (seed 0 only).
- `iters_x` converged (203 / 269 iterations) and changed PSNR by -0.0003 / +0.0022 dB at 2.0x / 2.8x
  the baseline compress time, so convergence is not the lever.

### k-means seeds 0 / 1 / 2: `lloyd_wopa` and `lloyd_wopa_area`

| Config | Scene | dPSNR (dB) | dSSIM | dLPIPS | zip | raw bytes | Passes |
|---|---|---|---|---|---|---|---|
| `lloyd_wopa` | garden | +0.032 / +0.051 / +0.039 | +0.00025 / +0.00030 / +0.00027 | -0.00033 / -0.00036 / +0.00005 | -0.19% / -0.08% / -0.25% | -0.20% / -0.08% / -0.25% | yes / yes / no |
| `lloyd_wopa` | bicycle | +0.016 / +0.017 / +0.021 | +0.00054 / +0.00054 / +0.00057 | -0.00035 / -0.00007 / -0.00062 | -0.08% / +0.22% / -0.23% | -0.08% / +0.22% / -0.23% | yes / yes / yes |
| `lloyd_wopa_area` | garden | +0.082 / +0.104 / +0.103 | -0.00016 / +0.00002 / -0.00009 | -0.00083 / -0.00072 / -0.00045 | -0.25% / -0.02% / -0.19% | -0.25% / -0.02% / -0.19% | no / yes / no |
| `lloyd_wopa_area` | bicycle | +0.027 / +0.031 / +0.033 | +0.00005 / +0.00011 / +0.00015 | -0.00094 / -0.00079 / -0.00100 | -0.14% / +0.25% / -0.14% | -0.14% / +0.25% / -0.14% | yes / yes / yes |

Mean dPSNR over the 3 seeds: `lloyd_wopa` +0.041 / +0.018 dB, `lloyd_wopa_area` +0.096 / +0.030 dB.

k-means time over the 3 seeds: `lloyd_wopa` 585-637 s / 251-318 s, `lloyd_wopa_area` 635-642 s /
405-460 s. For comparison, torchpq manhattan took 419 / 432 s in this session and 433-440 s /
398-404 s for the run-2 baselines. On garden the Lloyd runs used all 100 iterations; on bicycle they
converged in 39-64. The Lloyd code is a benchmark implementation (float64 weighted update, chunked
`addmm` assignment), not an optimized one.

![Run 3: size vs PSNR and centroid change per iteration](run3/tilequant/rd_run3.png)

### Interpretation: seed noise (not part of the pre-registered rule)

Noise reference: the run-2 baseline over k-means seeds 0 / 1 / 2 (max - min). PSNR 0.019 / 0.0066 dB,
SSIM 0.000158 / 0.000051, LPIPS 0.00021 / 0.00035, zip 0.23% / 0.31% of the mean.

- **`lloyd_wopa_area`:**
  - PSNR is higher in all 6 cells. The mean gain (+0.096 / +0.030 dB) is 5.1x / 4.6x the baseline
    PSNR seed range.
  - LPIPS is lower in all 6 cells (mean -0.00067 / -0.00091, 3.1x / 2.6x the LPIPS seed range).
  - The two failing cells are garden SSIM -0.000157 (seed 0) and -0.000086 (seed 2). Both lie within
    the garden baseline SSIM range of 0.000158, seed 0 by 0.000001. Bicycle SSIM is higher on all
    three seeds.
  - Zip ranges from -0.246% to +0.251% of the paired baseline, inside the 0.3% tolerance (the baseline
    zip spread over seeds is 0.23% / 0.31%).
- **`lloyd_wopa`:** smaller gains (+0.041 / +0.018 dB mean), SSIM higher in all 6 cells. It fails only
  garden seed 2, on LPIPS by +0.00005, a quarter of the garden LPIPS seed range.
- **The weights carry the gain, not the distance:** unweighted euclidean loses 0.036-0.038 /
  0.022-0.023 dB against manhattan. Opacity weights turn that into a gain, and adding the footprint
  area gains more.
- **Share of the clustering loss:** the mean `lloyd_wopa_area` gain is 26% / 18% of the run-2
  clustering loss S - F (0.374 / 0.163 dB). This mixes a 3-seed mean with a seed-0 decomposition; with
  the seed-0 gains alone it is 22% / 16%.
- **Scope:** 2 scenes, 1 training. Run 4 applies a rule fixed in advance to all 9 MipNeRF360 scenes
  of `mcmc.sh`.

Corrections to the preliminary run-3 summary, checked against the CSVs:
- "zip within +-0.25%": bicycle seed 1 is +0.251%.
- "k-means 635-641 s on garden": the maximum is 641.5 s, so the range rounds to 635-642 s.
- The manhattan re-run zip difference is 109 / 108 B.

### `sh2_render`: SH band 3 matters

| Scene | U (PSNR / SSIM / LPIPS) | `sh2_render` (band 3 = 0, uncompressed) | U - `sh2_render` | run-2 baseline - `drop3_dim_b6` |
|---|---|---|---|---|
| garden | 27.315 / 0.8547 / 0.1338 | 25.947 / 0.8383 / 0.1478 | 1.368 dB | 1.057 dB |
| bicycle | 25.568 / 0.7730 / 0.2167 | 24.581 / 0.7582 / 0.2266 | 0.988 dB | 0.873 dB |

Zeroing band 3 of the uncompressed checkpoint costs 1.37 / 0.99 dB, more than `drop3_dim_b6` lost
against the compressed baseline (1.06 / 0.87 dB). The run-2 drop3 loss was therefore not a bug: band 3
carries that much in these MCMC 1M models (trained with the default `sh_degree` 3).

## 5. Run 4: MipNeRF360 validation (pre-registered)

All 9 MipNeRF360 scenes of `examples/benchmarks/compression/mcmc.sh` (scene list, data factors and the
train command parsed from the script), k-means seed 0 and PLAS sort seed 0, library shN format
unchanged. garden and bicycle reuse the training-#2 checkpoints and their run-1 / run-2 / run-3 rows;
the other 7 scenes were trained in this session with the `mcmc.sh` command.

### The rule, fixed before the run

From `run4/tilequant/run4_decision.json`, as recorded: a candidate passes when, over all scenes,
mean dPSNR > 0 AND dPSNR > 0 on all scenes but at most one AND no scene dPSNR < -0.02 dB AND
mean dLPIPS <= 0 AND mean dSSIM >= -0.0002 AND on every scene zip AND raw bytes <= baseline x 1.003;
with every scene measured, every new scene's sanity gate passed and one checkpoint per scene.
`pr_candidate` = the passing candidate with the higher mean dPSNR. Deltas and means are rounded to
9 decimals before comparing, and the byte limits are integer comparisons. The reference is always the
library baseline on the same checkpoint (`_compress_kmeans`, torchpq manhattan, 65,536 clusters).

### Verdict: both candidates pass, `pr_candidate` = `lloyd_wopa_area`

| Candidate | mean dPSNR | mean dSSIM | mean dLPIPS | Scenes with dPSNR <= 0 | Worst scene dPSNR | Worst zip | Worst raw |
|---|---|---|---|---|---|---|---|
| `lloyd_wopa` | +0.0494 dB | +0.00091 | -0.00048 | 1 (treehill) | -0.0099 dB | +0.009% | +0.008% |
| `lloyd_wopa_area` | +0.1109 dB | +0.00072 | -0.00093 | 0 | +0.0049 dB | +0.267% | +0.266% |

All 7 new scenes passed the sanity gate with no warnings: 1,000,000 Gaussians each, U - baseline
between 0.101 dB (treehill) and 0.859 dB (bonsai), baseline zip 0.98x to 1.02x the repo 1M row.

### 9-scene means, upstream format (`run4/tilequant/run4_table.csv`)

| Submethod | PSNR | SSIM | LPIPS | Size [Bytes] | #Gaussians |
|---|---|---|---|---|---|
| `baseline` (library) | 27.4929 | 0.8192 | 0.2147 | 16,005,532 | 1,000,000 |
| `lloyd_wopa` | 27.5423 | 0.8201 | 0.2143 | 15,983,770 | 1,000,000 |
| `lloyd_wopa_area` | 27.6038 | 0.8199 | 0.2138 | 15,988,981 | 1,000,000 |
| repo `results/MipNeRF360.csv`, 1M row | 27.29 | 0.811 | 0.229 | 16,038,022 | 1,000,000 |
| uncompressed checkpoints (U) | 27.9258 | 0.8289 | 0.2033 | - | 1,000,000 |

**The repo row is context, not a control.** Our baseline is 0.20 dB above it at 0.2% smaller size,
because it comes from a different environment: different training run, torch and gsplat build, and
evaluation setup. Nothing here is compared against it. Every delta in this section is paired: candidate
minus the baseline measured in the same session, on the same checkpoint, with the same sort.

### Per-scene (deltas vs the paired baseline)

| Scene | Data factor | U - baseline | `lloyd_wopa` dPSNR | zip | `lloyd_wopa_area` dPSNR | zip |
|---|---|---|---|---|---|---|
| garden | 4 | 0.434 dB | +0.0324 | -0.19% | +0.0819 | -0.25% |
| bicycle | 4 | 0.237 dB | +0.0158 | -0.08% | +0.0266 | -0.14% |
| stump | 4 | 0.290 dB | +0.0252 | -0.13% | +0.0481 | +0.06% |
| bonsai | 2 | 0.859 dB | +0.1326 | -0.33% | +0.2721 | -0.30% |
| counter | 2 | 0.546 dB | +0.0838 | +0.01% | +0.1885 | +0.25% |
| kitchen | 2 | 0.824 dB | +0.1123 | -0.21% | +0.2474 | -0.47% |
| room | 2 | 0.386 dB | +0.0263 | -0.17% | +0.0846 | -0.21% |
| treehill | 4 | 0.101 dB | -0.0099 | -0.09% | +0.0049 | -0.15% |
| flowers | 4 | 0.219 dB | +0.0262 | -0.04% | +0.0442 | +0.27% |

SSIM and LPIPS per scene are in `run4/tilequant/run4_scene_deltas.csv`. `lloyd_wopa_area` has lower
(better) LPIPS on all 9 scenes and higher SSIM on 8 of 9 (garden -0.00016).

`lloyd_wopa_area` recovers 4.9% (treehill) to 34.6% (counter) of that scene's compression loss
(U - baseline), 21.1% on average. The four indoor scenes at data factor 2, where the loss is largest,
gain the most.

### k-means time (seconds, one T4)

| Scene | `baseline` (torchpq manhattan) | `lloyd_wopa` | `lloyd_wopa_area` | Iterations (wopa / wopa_area) |
|---|---|---|---|---|
| garden | 433 | 633 | 642 | 100 / 100 |
| bicycle | 404 | 317 | 405 | 44 / 56 |
| stump | 408 | 290 | 461 | 51 / 81 |
| bonsai | 435 | 281 | 374 | 41 / 55 |
| counter | 409 | 535 | 490 | 94 / 86 |
| kitchen | 434 | 622 | 587 | 92 / 87 |
| room | 408 | 234 | 263 | 41 / 46 |
| treehill | 437 | 326 | 594 | 48 / 87 |
| flowers | 409 | 355 | 567 | 63 / 100 |
| **mean** | **420** | **399** | **487** | |

torchpq manhattan always runs its full 100 iterations (it never meets `tol`); the Lloyd runs stop at
`tol` on 7 of 9 scenes. `lloyd_wopa_area` costs 0.64x to 1.48x the baseline clustering time, 1.16x on
average, and this is the benchmark implementation (float64 weighted update, chunked `addmm`), not a
tuned one.

![Run 4: per-scene PSNR change, means and k-means time](run4/tilequant/rd_run4.png)

### Session

One Kaggle session on 2x T4, 7 new scenes queued over 2 GPUs. Training took 1,932-3,398 s per scene
(data factor 4: 1,932-2,243 s; data factor 2: 2,983-3,398 s), the PLAS sort 69-83 s, and the whole
per-scene job 3,302-5,357 s. The pre-run estimate was 5.70 h for the session
(`run4/tilequant/run4_plan.json`); the jobs summed to 8.3 GPU-hours over 2 GPUs.

## 6. Run 5: the library code on MipNeRF360 and Tanks & Temples

Run 5 measures gsplat's own `PngCompression(kmeans_backend="builtin", kmeans_weighting=...)` from
`feat/png-weighted-kmeans`, with `"opacity"` (row `lloyd_wopa`) and `"opacity_area"`
(`lloyd_wopa_area`), against the library default (TorchPQ manhattan). The rule is the run-4 rule,
unchanged, applied to each dataset separately.

- **MipNeRF360:** the 9 run-4 checkpoints. Candidates are paired against the run-4 baseline rows (same
  checkpoint, same sort). The default path was also re-run (`baseline_lib`) to check it and to measure
  its cost.
- **Tanks & Temples:** `mcmc_tt.sh` (train, truck; data factor 1, 1M Gaussians), trained in this
  session. Candidates are paired against the baseline measured in the same session.

### Parity gate (`run5_parity.json`): passed

The library must reproduce the run-3 benchmark rows (`lloyd_wopa_area`, k-means seed 0). The run-5
rows were written into the run-3 run-directory path, so zip sizes compare directly.

| Scene | PSNR (run 3 = run 5) | zip bytes (both) | raw bytes (both) | k-means time run 3 / run 5 |
|---|---|---|---|---|
| garden | 26.963133 dB | 16,409,335 | 16,405,132 | 641.5 / 645.6 s |
| bicycle | 25.357714 dB | 16,219,981 | 16,216,069 | 404.8 / 339.0 s |

dPSNR, dSSIM and dLPIPS are 0 on both scenes. `iters_equal` is false only because the library does not
report an iteration count: `n_iters` is empty in every run-5 row.

The match goes beyond the gate. On all 9 MipNeRF360 scenes, both library candidates give exactly the
run-4 benchmark rows: PSNR, SSIM, LPIPS, zip bytes and raw bytes. `run5_table.csv` is byte-identical
to `run4_table.csv`.

### Verdict (`run5_decision.json`): both candidates pass on both datasets; `pr_candidate` = `lloyd_wopa_area`

| Dataset | Candidate | mean dPSNR | mean dSSIM | mean dLPIPS | Scenes with dPSNR <= 0 | Worst scene dPSNR | Worst zip | Worst raw |
|---|---|---|---|---|---|---|---|---|
| MipNeRF360 | `lloyd_wopa` | +0.0494 dB | +0.00091 | -0.00048 | 1 (treehill) | -0.0099 dB | +0.009% | +0.008% |
| MipNeRF360 | `lloyd_wopa_area` | +0.1109 dB | +0.00072 | -0.00093 | 0 | +0.0049 dB | +0.267% | +0.266% |
| Tanks & Temples | `lloyd_wopa` | +0.0047 dB | +0.00034 | -0.00013 | 1 (train) | -0.0007 dB | +0.076% | +0.076% |
| Tanks & Temples | `lloyd_wopa_area` | +0.0525 dB | +0.00026 | -0.00028 | 0 | +0.0441 dB | +0.153% | +0.153% |

Both Tanks & Temples sanity gates passed with no warnings: 1,000,000 Gaussians, U - baseline
0.171 / 0.188 dB (train / truck), baseline zip 0.989x / 1.012x the repo `TanksAndTemples.csv` 1M row.

### Means, upstream format, each next to its own repo row

MipNeRF360, 9 scenes (`run5_table.csv`, identical to section 5):

| Submethod | PSNR | SSIM | LPIPS | Size [Bytes] | #Gaussians |
|---|---|---|---|---|---|
| `baseline` (library, run-4 rows) | 27.4929 | 0.8192 | 0.2147 | 16,005,532 | 1,000,000 |
| `lloyd_wopa` | 27.5423 | 0.8201 | 0.2143 | 15,983,770 | 1,000,000 |
| `lloyd_wopa_area` | 27.6038 | 0.8199 | 0.2138 | 15,988,981 | 1,000,000 |
| repo `MipNeRF360.csv` 1M row | 27.29 | 0.811 | 0.229 | 16,038,022 | 1,000,000 |
| uncompressed checkpoints (U) | 27.9258 | 0.8289 | 0.2033 | - | 1,000,000 |

Tanks & Temples, 2 scenes (`run5_tt_table.csv`):

| Submethod | PSNR | SSIM | LPIPS | Size [Bytes] | #Gaussians |
|---|---|---|---|---|---|
| `baseline` (library, this session) | 24.0759 | 0.8549 | 0.1633 | 16,105,621 | 1,000,000 |
| `lloyd_wopa` | 24.0806 | 0.8552 | 0.1632 | 16,107,724 | 1,000,000 |
| `lloyd_wopa_area` | 24.1284 | 0.8551 | 0.1630 | 16,118,242 | 1,000,000 |
| repo `TanksAndTemples.csv` 1M row | 24.03 | 0.857 | 0.163 | 16,100,628 | 1,000,000 |
| uncompressed checkpoints (U) | 24.2557 | 0.8612 | 0.1553 | - | 1,000,000 |

**The repo rows are context, not controls.** They come from a different environment (training run,
torch / gsplat build, evaluation setup). Our baseline is +0.20 dB and -0.20% size against the
MipNeRF360 row, and +0.046 dB, -0.0021 SSIM and +0.03% size against the Tanks & Temples row. Every
delta in this section is paired against our own baseline on the same checkpoints.

### Per-scene deltas (candidate minus the paired baseline)

| Dataset | Scene | U - baseline | `lloyd_wopa` dPSNR | zip | `lloyd_wopa_area` dPSNR | dSSIM | dLPIPS | zip | raw |
|---|---|---|---|---|---|---|---|---|---|
| MipNeRF360 | garden | 0.434 dB | +0.0324 | -0.19% | +0.0819 | -0.00016 | -0.00083 | -0.25% | -0.25% |
| MipNeRF360 | bicycle | 0.237 dB | +0.0158 | -0.08% | +0.0266 | +0.00005 | -0.00094 | -0.14% | -0.14% |
| MipNeRF360 | stump | 0.290 dB | +0.0252 | -0.13% | +0.0481 | +0.00052 | -0.00105 | +0.06% | +0.06% |
| MipNeRF360 | bonsai | 0.859 dB | +0.1326 | -0.33% | +0.2721 | +0.00136 | -0.00020 | -0.30% | -0.30% |
| MipNeRF360 | counter | 0.546 dB | +0.0838 | +0.01% | +0.1885 | +0.00166 | -0.00136 | +0.25% | +0.25% |
| MipNeRF360 | kitchen | 0.824 dB | +0.1123 | -0.21% | +0.2474 | +0.00109 | -0.00127 | -0.47% | -0.47% |
| MipNeRF360 | room | 0.386 dB | +0.0263 | -0.17% | +0.0846 | +0.00066 | -0.00024 | -0.21% | -0.21% |
| MipNeRF360 | treehill | 0.101 dB | -0.0099 | -0.09% | +0.0049 | +0.00040 | -0.00102 | -0.15% | -0.15% |
| MipNeRF360 | flowers | 0.219 dB | +0.0262 | -0.04% | +0.0442 | +0.00090 | -0.00147 | +0.27% | +0.27% |
| T&T | train | 0.171 dB | -0.0007 | +0.076% | +0.0609 | +0.00019 | -0.00038 | +0.001% | +0.001% |
| T&T | truck | 0.188 dB | +0.0101 | -0.048% | +0.0441 | +0.00033 | -0.00017 | +0.153% | +0.153% |

- `lloyd_wopa_area` has lower LPIPS on all 11 scenes and higher SSIM on 10 of 11 (garden -0.00016).
- On Tanks & Temples it recovers 35.6% (train) and 23.4% (truck) of the compression loss
  (U - baseline). The loss there is small (0.17-0.19 dB), so the absolute gain is smaller than on the
  indoor MipNeRF360 scenes.
- `lloyd_wopa` passes the rule on Tanks & Temples too, but only just: +0.0047 dB mean, train
  -0.0007 dB, and truck LPIPS +0.00010.

### Cost (`run5_costs.csv`, one T4 per job)

| Dataset | Config | k-means mean | k-means range | Peak GPU memory |
|---|---|---|---|---|
| MipNeRF360 | `baseline_lib` (TorchPQ) | 405 s | 398-427 s | 1.26 GB |
| MipNeRF360 | `lloyd_wopa` | 411 s | 261-673 s | 3.37-3.38 GB |
| MipNeRF360 | `lloyd_wopa_area` | 510 s | 297-646 s | 3.37-3.62 GB |
| Tanks & Temples | `baseline` (TorchPQ) | 416 s | 415-418 s | 1.03 GB |
| Tanks & Temples | `lloyd_wopa` | 247 s | 241-252 s | 3.37 GB |
| Tanks & Temples | `lloyd_wopa_area` | 328 s | 298-357 s | 3.37 GB |

k-means time per scene (TorchPQ / `lloyd_wopa` / `lloyd_wopa_area`, seconds):

| garden | bicycle | stump | bonsai | counter | kitchen | room | treehill | flowers | train | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| 427 / 673 / 646 | 403 / 283 / 339 | 405 / 326 / 522 | 398 / 261 / 388 | 405 / 608 / 556 | 398 / 583 / 599 | 404 / 264 / 297 | 401 / 303 / 597 | 405 / 402 / 644 | 415 / 241 / 357 | 418 / 252 / 298 |

- `lloyd_wopa_area` takes 0.74x-1.59x the TorchPQ time per MipNeRF360 scene (1.26x on average) and
  0.86x / 0.71x on train / truck. TorchPQ always runs its full 100 iterations; the builtin backend
  stops at `tol` or at 100 iterations.
- **Peak GPU memory** is `torch.cuda.max_memory_allocated()` over `compress()` in the benchmark
  process. It includes everything that process holds on the GPU (the loaded scene, among others), not
  only the clustering. `lloyd_wopa_area` shows 3.61-3.62 GB only on garden and bicycle, whose rows come
  from the parity-gate jobs (that config was the only one in those processes). It shows 3.37-3.38 GB
  everywhere else, with the same inputs and identical output. So that extra 0.24 GB comes from process
  state, not from the clustering.
- The builtin backend's largest buffer is the per-chunk distance matrix, `chunk_size` x `n_clusters`
  float32: 4096 x 65,536 x 4 B = 1.07 GB at the default. That is arithmetic from the code, not a
  measurement. A smaller `chunk_size` shrinks it; the speed cost of doing so was not measured.
  `chunk_size` is an argument of `weighted_kmeans` only: `PngCompression` uses the default and does
  not expose it.
- **Builtin backend reproducibility:** all 18 library candidate rows (9 scenes x 2 weightings) equal
  the run-4 benchmark rows from another session and another implementation of the same algorithm.
  That is measured, not guaranteed: the float64 `index_add_` in the centroid update uses CUDA atomics,
  whose order is not fixed.
- Decompression is unchanged: 0.82-1.30 s for every config.

### Baseline reproduction (`baseline_reproduced_mipnerf360`): to about 0.002 dB, not bit-exact

`baseline_lib` re-ran the unchanged TorchPQ path on the 9 run-4 checkpoints:

| Scene | dPSNR | dSSIM | dLPIPS | raw bytes | zip bytes |
|---|---|---|---|---|---|
| bonsai, counter, kitchen, room, treehill, flowers | 0 | 0 | 0 | 0 | +72 |
| garden | 0 | 0 | 0 | 0 | +90 |
| bicycle | +0.0024 dB | +0.00002 | -0.000005 | +41 (`shN.npz`) | +145 |
| stump | +0.00006 dB | -0.0000002 | +0.000009 | +3 (`shN.npz`) | +78 |

- 7 of 9 scenes are identical. On bicycle and stump the shN codebook itself differs (PNG files and
  `meta.json` are identical), so the difference is in the clustering, not in rendering or evaluation.
- The zip differences come from run-directory path lengths. `zip -r` stores the path in 9 entries
  (the directory and its 8 files), twice each (local header and central directory). `baseline_lib`
  is 4 characters longer than `baseline`: 4 x 9 x 2 = 72 B, exactly the difference on the 6 identical
  run-4-trained scenes. garden's reference is the run-2 row (`tilequant_shn_runs`, 1 character
  shorter than `tilequant_run5_runs`): 5 x 18 = 90 B. bicycle (145 B, also a run-2 reference) and
  stump (78 B) add the changed `shN.npz` on top of 90 / 72 B.
- **Conclusion:** TorchPQ k-means reproduces to about 0.002 dB across sessions, not bit-exactly. This
  corrects "deterministic per seed across sessions" (section 4), which held for the one seed-0
  re-run of garden and bicycle in run 3.
- Side check, not part of the rule: paired against `baseline_lib` instead of the run-4 rows, both
  candidates still pass and `lloyd_wopa_area` gains +0.1106 dB (bicycle +0.0242, stump +0.0481).

### CPU smoke test (`run5_cpu_smoke.json`): passed

On CPU, with TorchPQ blocked (its import raises `ModuleNotFoundError`), the builtin backend compressed
and decompressed 4,096 Gaussians in 0.21 s / 0.013 s. It wrote the 8 usual files (199,335 B), the
decoded shapes match and every value is finite. The codebook has 4,096 centroids:
`PngCompression` asks for 65,536, and the builtin path clamps that to the number of splats.

![Run 5: per-scene PSNR change and clustering cost, both datasets](run5/tilequant/rd_run5.png)

### Session

One Kaggle session on 2x T4. The gsplat wheel was rebuilt (4,404 s), because run 5 changes
`gsplat/`. Jobs:

- parity gate: 990 / 660 s (garden / bicycle)
- MipNeRF360: 750-2,055 s per scene
- Tanks & Temples: 3,286 / 3,106 s (train / truck), including training (1,599 / 1,736 s)

The jobs summed to 6.05 GPU-hours over the 2 GPUs. The notebook's pre-run estimate was 7.55 h
(`run5_plan.json`).

## 7. Open items

- **PR:** open as [nerfstudio-project/gsplat#1063](https://github.com/nerfstudio-project/gsplat/pull/1063)
  (opened 2026-09-18, branch `feat/png-weighted-kmeans` at `61cd1baf`), with the run-5 numbers.
- **Default flip:** written as the PR's last commit (`61cd1baf`: `kmeans_backend="builtin"`,
  `kmeans_weighting="opacity_area"` as defaults), droppable on its own. `benchmarks/compression/results/*.csv`
  still hold the TorchPQ numbers; regenerating them is left to a follow-up.
- **CUDA checks:** `lint/format-code.sh` and the test suite on a CUDA machine. Locally only CPU tests
  run (`tests/test_compression.py` skips its CUDA test).

## 8. E0: a Gauss-Newton metric for the shN codebook (`bench/gn-vq`) — G0 passed

The questions, definitions and decision rules were fixed before any E0 code or result, in
`kaggle/PREREG_GN.md`:

- the original text (commit `464c46a5`);
- Amendment 1: the toy exactness check (commit `223faf91`);
- Amendment 2: G0 over more codebooks with tie-exempt pairs, and the exact-assignment refines (commit
  `48fa5823`);
- Amendment 3: the G0 verdict is the ranking alone, with the predicted/measured ratio reported as
  calibration; an end-to-end exactness validity check; a new criterion for the lifted-assignment
  check; a proximal-objective rise marks that refine invalid instead of stopping the run (commit
  `86e5f35f`);
- Amendment 4: the toy and end-to-end checks render committed scene fixtures whose hashes are asserted
  before rendering; end-to-end preconditions read from gsplat's own render; a report-only probe-noise
  diagnostic (commit `a8f4d9ae`).

The run before this one crashed in cuSOLVER's batched eigendecomposition and produced no rows; the
batch limit is handled in `bench/gn/batched.py` (see the fallback sequence below).

### Verdict (`gn_g0.json`): `pass`

The rule is Amendment 3: the ranking alone decides. Within each K, the 3 config pairs on train and
test views of both scenes give 36 pair checks.

| | Value |
|---|---|
| Verdict | **pass** |
| Pair checks | 36 |
| Non-tied pairs | 34 (minimum required: 6) |
| Misordered non-tied pairs | 0 |
| Ties (exempt, < 5% relative) | 2 |
| Same on unclamped renders | 34 non-tied, 0 misordered, `pass` |
| Validity checks | all 7 true: `sh_basis`, `toy_exactness`, `e2e_exactness`, render parity and reproduction per scene |

Both ties are on bicycle at K = 4,096, test views: `upstream_l1` vs `plain_l2`
(D 3.02307e-4 vs 3.15594e-4) and `upstream_l1` vs `lloyd_wopa_area` (3.02307e-4 vs 2.93374e-4). So
the metric ordered every pair it was asked about, on both view sets, at all three codebook sizes.

### Predicted vs measured (`gn_results_<scene>.csv`)

`P` is the GN prediction, `D` the measured shN-only dMSE on clamped renders; PSNR and bytes are the
full compressed pipeline. Uncompressed reference: garden 27.3150 dB, bicycle 25.5682 dB.

| Scene | K | Config | P | D train | D test | PSNR (dB) | Raw bytes |
|---|---|---|---|---|---|---|---|
| garden | 4,096 | `upstream_l1` | 2.4782e-4 | 3.1545e-4 | 3.1185e-4 | 26.5670 | 14,783,177 |
| garden | 4,096 | `plain_l2` | 2.6277e-4 | 3.4596e-4 | 3.4524e-4 | 26.5222 | 14,790,495 |
| garden | 4,096 | `lloyd_wopa_area` | 2.3429e-4 | 2.8137e-4 | 2.7905e-4 | 26.6977 | 14,778,950 |
| garden | 16,384 | `upstream_l1` | 1.9968e-4 | 2.3623e-4 | 2.3315e-4 | 26.7419 | 15,251,769 |
| garden | 16,384 | `plain_l2` | 2.1723e-4 | 2.6340e-4 | 2.6263e-4 | 26.6851 | 15,243,082 |
| garden | 16,384 | `lloyd_wopa_area` | 1.7895e-4 | 2.0010e-4 | 1.9953e-4 | 26.8461 | 15,244,312 |
| garden | 65,536 | `upstream_l1` | 1.5600e-4 | 1.7412e-4 | 1.7293e-4 | 26.8813 | 16,445,885 |
| garden | 65,536 | `plain_l2` | 1.6645e-4 | 1.8738e-4 | 1.8650e-4 | 26.8450 | 16,475,746 |
| garden | 65,536 | `lloyd_wopa_area` | 1.3508e-4 | 1.4224e-4 | 1.4174e-4 | 26.9631 | 16,405,132 |
| bicycle | 4,096 | `upstream_l1` | 2.2973e-4 | 2.8155e-4 | 3.0231e-4 | 25.1183 | 14,385,340 |
| bicycle | 4,096 | `plain_l2` | 2.4533e-4 | 3.0694e-4 | 3.1559e-4 | 25.1276 | 14,396,759 |
| bicycle | 4,096 | `lloyd_wopa_area` | 2.1216e-4 | 2.5289e-4 | 2.9337e-4 | 25.1487 | 14,396,171 |
| bicycle | 16,384 | `upstream_l1` | 1.6521e-4 | 1.8341e-4 | 2.0492e-4 | 25.2528 | 14,891,479 |
| bicycle | 16,384 | `plain_l2` | 1.7960e-4 | 2.0264e-4 | 2.1649e-4 | 25.2374 | 14,893,593 |
| bicycle | 16,384 | `lloyd_wopa_area` | 1.4590e-4 | 1.6126e-4 | 1.8788e-4 | 25.2782 | 14,909,318 |
| bicycle | 65,536 | `upstream_l1` | 1.1884e-4 | 1.2432e-4 | 1.4107e-4 | 25.3311 | 16,238,295 |
| bicycle | 65,536 | `plain_l2` | 1.2825e-4 | 1.3701e-4 | 1.5018e-4 | 25.3086 | 16,246,985 |
| bicycle | 65,536 | `lloyd_wopa_area` | 9.8475e-5 | 1.0186e-4 | 1.2195e-4 | 25.3577 | 16,216,069 |

`lloyd_wopa_area` has both the lowest `P` and the lowest measured error at every K on both scenes, and
the highest PSNR, which is run 3's and run 4's result seen through the metric.

### Calibration (reported, not judged)

| Quantity | Range over the 18 codebooks |
|---|---|
| `P / D` train, clamped | 0.7595 - 0.9668 |
| `P / D` train, unclamped | 0.7586 - 0.9491 |
| `P / D` test, clamped | 0.7232 - 0.9530 |
| Calibrated (within 0.5-2x) | 18 of 18, clamped and unclamped |
| Cross/diagonal term ratio `D_train_unclamped / P - 1` | 0.0536 - 0.3182 |

The prediction is below the measurement everywhere, and the gap shrinks as K grows:

| K | Cross/diagonal ratio |
|---|---|
| 4,096 | 0.2017 - 0.3182 |
| 16,384 | 0.1189 - 0.2142 |
| 65,536 | 0.0536 - 0.1271 |

That is the direction and the ordering Amendment 3 gave as its reason for dropping the ratio from the
verdict: the GN model is block-diagonal, so the cross terms of neighbouring splats that share a
centroid are missing from `P`, and they matter most where the most neighbours share one.

### Validity checks

| Check | Result |
|---|---|
| `sh_basis` (vs gsplat's CUDA `spherical_harmonics`) | max abs error 6.50e-6 (rule: < 1e-5) |
| `toy_exactness`, 64 probes | summed estimate off by 2.87% (rule: < 5%); per-splat median 12.4%, p90 27.7%, max 58.6% |
| `toy_exactness` plumbing | gradient vs Hutchinson formula 4.84e-7, all-ones channel 2.01e-7 (rule: < 1e-4 each) |
| `e2e_exactness`, non-overlapping | relative error 6.85e-8 (rule: <= 1e-4); preconditions all held |
| Render parity, both scenes | max abs difference 0.0 |
| Reproduction, both scenes | all three K = 65,536 rows equal to run 3: PSNR within 3.6e-15 dB, identical raw bytes |

The reproduction check is exact because the K = 65,536 codebooks came from the restored run-3 caches
(`source` = `run3_cache`); K = 4,096 and 16,384 were clustered in this run (`recomputed`).

Report-only, outside every verdict: the toy check's exact probe-noise `sigma_rel` is 0.014806, whose
implied false-fail probability for the 5% rule under a normal approximation is 7.33e-4. The
overlapping end-to-end variants, also report-only: `P / D` 0.9614 with cross/diagonal +0.0402 for
independent perturbations, and 0.5855 with +0.7079 when all splats share one perturbation - the
correlated case Amendment 3 describes.

### The GN pass (`gn_meta_<scene>.json`)

| | garden | bicycle |
|---|---|---|
| Train / test views | 161 / 24 | 169 / 25 |
| Train pixels | 175,406,280 | 171,702,648 |
| GN pass | 11.75 s | 11.51 s |
| Splats visible in any train view | 998,603 | 986,233 |
| Splats with `tr(M) = 0` | 1,397 | 13,776 |
| Clamp fraction (`SH + 0.5 < 0`, logged only) | 2.894% | 10.328% |
| max abs entry of M, all finite | 18,842.88 | 36,533.97 |
| Original render above 1 before clamping, train | 0.0217-0.0235% per channel | 2.177-3.233% |
| Original render above 1 before clamping, test | 0.0394-0.0445% | 0.136-0.187% |
| Train-metric code vs `Runner.eval` on test views | 0.0 on PSNR, SSIM, LPIPS | 0.0 |

No pixel of either original render fell below 0.

The lifted fp32 assignment against the exhaustive float64 minimum, on 10,000 sampled splats:

| | garden | bicycle |
|---|---|---|
| Evaluated (`tr(M) > 0`) / sampled | 9,989 / 10,000 | 9,866 / 10,000 |
| `sum excess / sum d_min` (rule: <= 1e-4) | 4.07e-13 | 3.43e-10 |
| Worst `excess / scale` (rule: <= 1e-4) | 1.99e-12 | 9.89e-10 |
| Splats over the tolerance | 0 | 0 |
| Same index as brute force | 99.95% | 98.90% |
| Splats with `d_min = 0` | 61 | 75 |
| Splats with `d_min < 1e-3 * scale` | 8,197 | 9,489 |
| Time | 29.05 s | 28.77 s |

Amendment 3 replaced the Amendment-2 criterion (excess relative to `d_min`) for exactly this reason,
and the run shows why: that measure reaches 0.197 on garden and 90,600.9 on bicycle, because for
thousands of splats `d_min` is at or near 0, while the criterion actually used is met with 5 to 8
orders of magnitude of margin.

### Spectrum of `M_i` (`gn_spectrum_<scene>.csv`), over splats with `tr(M) > 0`

| Metric | garden unweighted | garden trace-weighted | bicycle unweighted | bicycle trace-weighted |
|---|---|---|---|---|
| Participation ratio, mean | 2.221 | 2.403 | 2.846 | 2.222 |
| Participation ratio, median | 1.946 | 2.014 | 2.307 | 1.280 |
| Participation ratio, p95 | 4.505 | 5.460 | 5.721 | 5.573 |
| Top-1 eigenvalue fraction, mean | 0.673 | 0.660 | 0.623 | 0.741 |
| Top-1 fraction, median | 0.665 | 0.647 | 0.573 | 0.877 |
| Top-3 fraction, mean | 0.932 | 0.916 | 0.875 | 0.919 |
| Top-3 fraction, median | 0.973 | 0.970 | 0.955 | 0.998 |

Out of 15 possible directions, a splat's metric occupies 2-3, and its top 3 eigenvalues carry about
90% of the energy. The metric is strongly anisotropic, which is what a Mahalanobis codebook can use
and plain L2 cannot.

### Rank correlations (`gn_spearman_<scene>.csv`)

Spearman over all 1,000,000 splats; the `tr(M) > 0` subsets differ by at most 0.011.

| Pair | garden | bicycle |
|---|---|---|
| `tr(M)` vs `opacity_area` (run 3's weight) | 0.5678 | 0.5373 |
| `tr(M)` vs `F` (footprint) | 0.9330 | 0.9479 |
| `tr(M)` vs C3DGS-style weight | 0.9362 | 0.9434 |
| `opacity_area` vs `F` | 0.5988 | 0.5799 |
| `opacity_area` vs C3DGS-style | 0.6383 | 0.6513 |
| `F` vs C3DGS-style | 0.9944 | 0.9923 |

`tr(M)` is close to the footprint and to the C3DGS-style weight, and only moderately related to the
weight that won run 3. So the scalar part of the metric is not what `opacity_area` measures.

### The two exploratory refines (`gn_refine_<variant>_<scene>.json`, excluded from G0)

Both warm-started from the `lloyd_wopa_area` K = 65,536 seed-0 codebook, 3 iterations, both **valid**
(the proximal objective never rose).

| | garden ridge | garden prox | bicycle ridge | bicycle prox |
|---|---|---|---|---|
| Objective at the warm start | 1.22224e-4 | 1.22224e-4 | 9.07304e-5 | 9.07304e-5 |
| After iteration 1 (assign / update) | 5.60388e-5 / 3.68247e-5 | 5.60388e-5 / 3.68244e-5 | 4.72653e-5 / 3.01872e-5 | 4.72653e-5 / 3.01867e-5 |
| After iteration 2 | 3.48557e-5 / 3.19806e-5 | 3.48570e-5 / 3.19574e-5 | 2.84626e-5 / 2.60212e-5 | 2.84630e-5 / 2.60165e-5 |
| After iteration 3 | 3.15780e-5 / 3.05895e-5 | 3.15614e-5 / 3.05785e-5 | 2.56508e-5 / 2.47791e-5 | 2.56475e-5 / 2.47794e-5 |
| **Unquantized objective, final** | 3.05895e-5 | 3.05785e-5 | 2.47791e-5 | 2.47794e-5 |
| **After the codec's centroid quantization (= `P`)** | 1.38351e-4 | 3.58568e-4 | 2.21117e-4 | 2.98634e-4 |
| Warm start's own quantized `P` | 1.35080e-4 | 1.35080e-4 | 9.84749e-5 | 9.84749e-5 |
| Measured D train (clamped) | 1.4502e-4 | 3.6931e-4 | 2.1080e-4 | 2.6484e-4 |
| PSNR (dB) | 26.9261 | 26.4300 | 25.1850 | 25.0972 |
| PSNR minus `lloyd_wopa_area` (dB) | -0.0371 | -0.5331 | -0.1727 | -0.2605 |
| Raw bytes | 16,211,546 | 16,041,615 | 15,496,773 | 15,537,571 |
| vs `lloyd_wopa_area` bytes | -1.18% | -2.22% | -4.43% | -4.18% |
| `centroids.npy` in `shN.npz` | 1,235,196 | 1,065,266 | 874,221 | 914,982 |
| vs `lloyd_wopa_area` centroid bytes | -13.5% | -25.4% | -45.2% | -42.6% |
| Refine time | 73.6 s | 73.4 s | 72.4 s | 72.1 s |

Per iteration, for the ridge variant: labels changed 84.9% / 37.0% / 18.0% on garden and 78.0% /
43.7% / 24.4% on bicycle; the assignment guard kept the current centroid for 168 / 241 / 448 splats on
garden and 9,240 / 9,239 / 9,534 on bicycle; clusters with `tr(sum M) = 0` that kept `q_old`:
65 / 27 / 18 and 420 / 278 / 257.

The share of exact argmins inside the plain-L2 top-64 shortlist falls from 0.431 to 0.075 to 0.060 on
garden, and from 0.510 to 0.303 to 0.269 on bicycle. A shortlist of 64 would have missed most of the
exact assignments after the first update, which is why Amendment 2 replaced it with the exact lifted
assignment. The shortlist diagnostic cost 12.4-13.0 s per iteration against 9.4-9.5 s for the
assignment it checks, and the centroid update 1.3 s.

**So the exact-Mahalanobis refine works on the objective it optimizes and loses on the objective that
matters:** the unquantized GN objective falls by 4.0x (garden) and 3.7x (bicycle), while after the
codec's centroid quantization every refined row is worse than its own warm start, by 0.04 to 0.53 dB.
The refines are also smaller, by 1.2-4.4% of total bytes, with the `centroids.npy` member 13-45%
smaller.

**Hypothesis (not tested by this run):** the refines' loss comes from the range of the shN centroid
quantizer. gsplat's `_compress_kmeans` quantizes the whole codebook with **one global scalar min/max
and 6 bits** (`mins = min(centroids) + 1e-6`, `maxs = max(centroids)`, step `(maxs - mins) / 63`, 64
levels for all K x 45 coordinates). The GN update is only constrained where `M` has curvature, so it
is free to move centroid coordinates far in weakly constrained directions; a few such coordinates
widen `maxs - mins`, and the step coarsens for every coordinate at once. Two observations from this
run are consistent with it, and neither proves it: the quantized objective gets worse while the
unquantized one improves 3.7-4.0x, and the `centroids.npy` member shrinks by 13-45%, which is what a
coarser step does when many centroids collapse onto the same codes. The proximal variant, which pulls
weakly constrained directions to the old centroid rather than to 0, ends up worse than the ridge
variant on both scenes, which also fits: ridge at least shrinks those coordinates toward 0. E1 tests
this directly by clipping every centroid coordinate to the warm-start codebook's range, per
`PREREG_GN.md` Amendment 5.

### The eigvalsh batch fallback

`bench/gn/batched.py` starts each batched linalg call at `LINALG_MAX_BATCH` = 32,768 and halves on a
backend error. What the run recorded:

| Where | Sequence | Result |
|---|---|---|
| Smoke cell, `linalg_scale`, 1,000,000 float64 matrices | 32,768 -> `CUSOLVER_STATUS_INVALID_VALUE` -> 16,384 -> CUDA out of memory (9.49 GiB requested; 9.82 GiB for the last, odd chunk) -> 8,192 | 8,192 worked; 30 reductions logged (15 cuSOLVER, 15 out-of-memory); eigvalsh over 1M matrices 6.545 s, the 65,536-system solve 0.222 s |
| Both scene jobs, `eigen_stats` over 1,000,000 splats | 32,768 -> `CUSOLVER_STATUS_INVALID_VALUE` -> 16,384 | 16,384 worked (the job process held less memory); 15 reductions in each job's last 200 log lines, one per chunk; spectrum step 8.21 s garden, 8.39 s bicycle |

So 32,768 is refused outright by cuSOLVER's batched eigendecomposition on a T4, and 16,384 only fits
when little else is allocated. The helper recovered every time, but it re-discovered the same
reduction on every chunk, which is why E1 starts at 8,192 and remembers the batch that worked.

### Timings (`timings.json`, `gn_meta_<scene>.json`, `gn_results_<scene>.csv`)

| Step | Seconds |
|---|---|
| Restore inputs | 15.6 |
| Install (restored run-5 wheel, no build) | 151.2 |
| Smoke tests (including the 1M-matrix scale check) | 14.5 |
| MipNeRF360 data for both scenes | 130.1 |
| `gn_e0_garden` job | 2,145.1 |
| `gn_e0_bicycle` job | 2,085.1 |

The two jobs ran in parallel, one T4 each; the timed steps sum to about 41 minutes. Inside a job: GN pass
11.7 / 11.5 s, spectrum 8.2 / 8.4 s, Spearman 4.8 / 4.8 s, lifted check 29.0 / 28.8 s, the two refines
73.6 + 73.4 s (garden) and 72.4 + 72.1 s (bicycle). The rest is clustering and the 12 evaluated rows
per scene.

Clustering time per codebook (garden / bicycle):

| Config | K = 4,096 | K = 16,384 | K = 65,536 |
|---|---|---|---|
| `upstream_l1` (TorchPQ manhattan, 100 iterations) | 102.5 / 99.0 | 104.7 / 105.4 | 419.1 / 432.1 |
| `plain_l2` (library Lloyd) | 37.0 / 34.1 | 149.6 / 141.5 | 628.1 / 281.3 |
| `lloyd_wopa_area` (library Lloyd, weighted) | 36.2 / 34.1 | 150.1 / 141.9 | 641.5 / 404.8 |

The K = 65,536 columns are the recomputation cost only; those rows used the restored run-3 codebooks.
Lloyd stopped early on bicycle at K = 65,536 (39 iterations for `plain_l2`, 56 for `lloyd_wopa_area`),
which is why its times there are below garden's 100-iteration runs.

### What E0 settles, and what it does not

- **G0 passed:** the GN metric ranks these codebooks by rendering error, on both view sets, at all
  three sizes, with no misordered pair.
- It is also calibrated within 0.5-2x everywhere, though that was not part of the verdict, and the
  missing cross terms account for the gap in the direction Amendment 3 predicted.
- **G1 is untouched.** The refines show that lowering the GN objective does not by itself beat
  `lloyd_wopa_area` once the codec's quantizer has its say; that is what E1 is for, with the range
  clip and the size rule pre-registered in Amendment 5 before any E1 code.

## 9. E1: GN-VQ against `lloyd_wopa_area` at equal size (`bench/gn-vq`) — G1 failed

**G1 failed.** Every GN-VQ seed was more than 0.5% larger than `lloyd_wopa_area` at the same seed:
+2.37% on garden and +0.98% to +1.01% on bicycle. Under Amendment 5 b a seed that breaks the size rule
counts as negative whatever its PSNR did, so all six seeds are negative and G1 fails on both scenes.
The PSNR half of the rule held on its own: GN-VQ gained +0.195 to +0.201 dB on garden and +0.087 to
+0.091 dB on bicycle, no seed below zero, means +0.1972 and +0.0893 dB against the +0.05 dB threshold.
No seed dominates (smaller and better). The extra bytes are all in the shN codebook file, at a
quantizer range and step identical to `lloyd_wopa_area`'s.

The rules were fixed before any E1 code or result: G1 in the original `PREREG_GN.md` (commit
`464c46a5`); the GN-VQ variant, the one-sided size rule, the secondaries and the ablations in
Amendment 5 (`48b6c0fe`); the two ridge rows and the extra quantizer logging in Amendment 6
(`d35c4492`). The verdict below is `bench/gn/g1.py`'s, written by the notebook into `gn1_g1.json`;
nothing here re-judges it.

### Verdict (`gn1_g1.json`): `fail`

K = 65,536, raw bytes of the compressed directory, test PSNR of the full compressed pipeline.

| Scene | Seed | GN-VQ bytes | `lloyd_wopa_area` bytes | Size | GN-VQ PSNR | `lloyd_wopa_area` PSNR | dPSNR (dB) | Negative | Dominates |
|---|---|---|---|---|---|---|---|---|---|
| garden | 0 | 16,793,118 | 16,405,132 | +2.37% | 27.1642 | 26.9631 | +0.2011 | True | False |
| garden | 1 | 16,794,029 | 16,405,784 | +2.37% | 27.1618 | 26.9665 | +0.1953 | True | False |
| garden | 2 | 16,794,112 | 16,405,503 | +2.37% | 27.1620 | 26.9667 | +0.1953 | True | False |
| bicycle | 0 | 16,380,637 | 16,216,069 | +1.01% | 25.4445 | 25.3577 | +0.0868 | True | False |
| bicycle | 1 | 16,412,866 | 16,253,928 | +0.98% | 25.4520 | 25.3618 | +0.0902 | True | False |
| bicycle | 2 | 16,402,556 | 16,242,429 | +0.99% | 25.4488 | 25.3580 | +0.0908 | True | False |

| Scene | Mean dPSNR (dB) | Negative seeds | Size violations | Dominating seeds |
|---|---|---|---|---|
| garden | +0.1972 | 3 | 3 | 0 |
| bicycle | +0.0893 | 3 | 3 | 0 |

The paired difference barely moves with the k-means seed: its spread over seeds 0-2 is 0.0058 dB on
garden and 0.0040 dB on bicycle. Every seed is negative for the same reason, the size.

### Where the extra bytes are

Between a GN-VQ row and `lloyd_wopa_area` at the same seed, only `shN.npz` differs (`file_bytes`), and
inside it almost all of the difference is `centroids.npy`, the 6-bit codebook codes stored with
`np.savez_compressed` (the member's compressed size):

| Scene | Seed | Size difference (B) | `centroids.npy` (B) | Change | `labels.npy` change (B) |
|---|---|---|---|---|---|
| garden | 0 | +387,986 | 1,428,796 -> 1,816,769 | +27.2% | +13 |
| garden | 1 | +388,245 | 1,429,456 -> 1,817,674 | +27.2% | +27 |
| garden | 2 | +388,609 | 1,429,172 -> 1,817,760 | +27.2% | +21 |
| bicycle | 0 | +164,568 | 1,594,007 -> 1,759,141 | +10.4% | -566 |
| bicycle | 1 | +158,938 | 1,631,935 -> 1,791,627 | +9.8% | -754 |
| bicycle | 2 | +160,127 | 1,620,433 -> 1,781,013 | +9.9% | -453 |

The clip held exactly: each GN-VQ row wrote the same quantizer min and max as `lloyd_wopa_area` at the
same seed (garden seed 0: [-1.076333, 1.078585], step 0.034205; bicycle seed 0: [-0.802158, 0.883134],
step 0.026751), and so the same step. GN-VQ did not lose bytes to a wider or coarser quantizer. At the
same step its codes compress worse.

### Rate-distortion (Amendment 5 d; seed 0, reported, not gating)

| Scene | Config | K | Raw bytes | PSNR (dB) |
|---|---|---|---|---|
| garden | `lloyd_wopa_area` | 4,096 | 14,778,950 | 26.6977 |
| garden | `lloyd_wopa_area` | 16,384 | 15,244,312 | 26.8461 |
| garden | `lloyd_wopa_area` | 65,536 | 16,405,132 | 26.9631 |
| garden | `gn_vq` | 4,096 | 14,803,113 | 27.0065 |
| garden | `gn_vq` | 16,384 | 15,318,406 | 27.0959 |
| garden | `gn_vq` | 65,536 | 16,793,118 | 27.1642 |
| bicycle | `lloyd_wopa_area` | 4,096 | 14,396,171 | 25.1487 |
| bicycle | `lloyd_wopa_area` | 16,384 | 14,909,318 | 25.2782 |
| bicycle | `lloyd_wopa_area` | 65,536 | 16,216,069 | 25.3577 |
| bicycle | `gn_vq` | 4,096 | 14,429,045 | 25.3335 |
| bicycle | `gn_vq` | 16,384 | 14,959,165 | 25.4016 |
| bicycle | `gn_vq` | 65,536 | 16,380,637 | 25.4445 |

| Scene | BD-rate of `gn_vq` vs `lloyd_wopa_area` | PSNR overlap of the two curves |
|---|---|---|
| garden | undefined (NaN) | none |
| bicycle | **-9.84%** | 25.3335-25.3577 dB (0.0242 dB) |

**Why garden's BD-rate is undefined.** BD-rate averages the log-byte difference between the two
curves over the PSNR range both of them cover, and `g1.bd_rate` returns NaN when there is no such range
rather than extrapolate (a choice recorded before the run). On garden there is none: GN-VQ's lowest
point (K = 4,096, 27.0065 dB) is above `lloyd_wopa_area`'s highest (K = 65,536, 26.9631 dB), so the
whole GN-VQ curve lies above the whole baseline curve. It is undefined in GN-VQ's favour: GN-VQ at
K = 4,096 (14,803,113 B) is 9.77% smaller than `lloyd_wopa_area` at K = 65,536 (16,405,132 B) and
+0.0434 dB better.

**Bicycle's -9.84%** comes from a narrow overlap, 0.0242 dB wide, which lies inside both measured
curves (the bottom of GN-VQ's, the top of `lloyd_wopa_area`'s), so both are interpolated there, not
extrapolated. Recomputing it from the bundled points with the same function gives the bundled value
(-9.8445%). Across K on bicycle, GN-VQ at K = 16,384 is 7.75% smaller than `lloyd_wopa_area` at
K = 65,536 and +0.0438 dB better, and GN-VQ at K = 4,096 is 3.22% smaller than `lloyd_wopa_area` at
K = 16,384 and +0.0554 dB better.

**At equal K, the size premium grows with K and the PSNR gain shrinks:**

| Scene | K | GN-VQ bytes vs `lloyd_wopa_area` | dPSNR (dB) |
|---|---|---|---|
| garden | 4,096 | +0.16% | +0.3089 |
| garden | 16,384 | +0.49% | +0.2499 |
| garden | 65,536 | +2.37% | +0.2011 |
| bicycle | 4,096 | +0.23% | +0.1848 |
| bicycle | 16,384 | +0.33% | +0.1234 |
| bicycle | 65,536 | +1.01% | +0.0868 |

At K = 4,096 and 16,384 GN-VQ was within 0.5% of `lloyd_wopa_area`'s bytes on both scenes; G1 was
judged at K = 65,536 only, as pre-registered.

### The scalar weightings (Amendment 5 d; reported, not gating)

GN-VQ against the `tr(M)`-weighted and the C3DGS-weighted Lloyd, same K, same seeds, same size rule.
Both comparisons `fail` for the same reason G1 does:

| Comparison | Scene | Mean dPSNR (dB) | GN-VQ size vs the weighting | Negative | Size violations | Dominating |
|---|---|---|---|---|---|---|
| GN-VQ vs `lloyd_trace` | garden | +0.1519 | +2.28% to +2.46% | 3 | 3 | 0 |
| GN-VQ vs `lloyd_trace` | bicycle | +0.0520 | +0.94% to +1.06% | 3 | 3 | 0 |
| GN-VQ vs `lloyd_c3dgs` | garden | +0.1621 | +2.12% to +2.47% | 3 | 3 | 0 |
| GN-VQ vs `lloyd_c3dgs` | bicycle | +0.0613 | +0.98% to +1.05% | 3 | 3 | 0 |

**Post hoc, not pre-registered:** the scalar weightings themselves against `lloyd_wopa_area`, with the
same `judge_pair` code. Neither pays in bytes:

| Weighting | Scene | dPSNR vs `lloyd_wopa_area` (dB), seeds 0-2 | Mean (dB) | Size vs `lloyd_wopa_area` | Dominating seeds |
|---|---|---|---|---|---|
| `lloyd_trace` | garden | +0.0398 to +0.0521 | +0.0454 | -0.089% to +0.081% | 2 |
| `lloyd_trace` | bicycle | +0.0364 to +0.0382 | +0.0373 | -0.073% to +0.077% | 2 |
| `lloyd_c3dgs` | garden | +0.0312 to +0.0420 | +0.0351 | -0.102% to +0.242% | 2 |
| `lloyd_c3dgs` | bicycle | +0.0258 to +0.0302 | +0.0280 | -0.067% to +0.033% | 2 |

So a scalar per-splat weight taken from `M` (its trace) already beats `lloyd_wopa_area` on all six
seeds at about equal bytes, by less than GN-VQ does.

### Ablations and ridge rows (Amendments 5 e and 6; seed 0, K = 65,536, reported only)

| Scene | Config | Raw bytes | vs `lloyd_wopa_area` | `centroids.npy` | PSNR | dPSNR (dB) | Quantizer range | Step | Iterations | Clusters rejected by the clip |
|---|---|---|---|---|---|---|---|---|---|---|
| garden | `lloyd_wopa_area` | 16,405,132 | | 1,428,796 | 26.9631 | | [-1.0763, 1.0786] | 0.03421 | | |
| garden | `gn_vq` | 16,793,118 | +2.37% | 1,816,769 | 27.1642 | +0.2011 | [-1.0763, 1.0786] | 0.03421 | 10 (rel_tol) | 262,736 |
| garden | `gn_vq_noclip` | 16,224,242 | -1.10% | 1,247,887 | 27.0655 | +0.1023 | [-3.5480, 3.1656] | 0.10656 | 10 (rel_tol) | 0 |
| garden | `gn_vq_noqassign` | 16,793,099 | +2.36% | 1,816,769 | 27.1614 | +0.1982 | [-1.0763, 1.0786] | 0.03421 | 10 (rel_tol) | 262,789 |
| garden | `gn_vq_eps1e3` | 16,619,127 | +1.30% | 1,642,786 | 27.1620 | +0.1989 | [-1.0763, 1.0786] | 0.03421 | 10 (rel_tol) | 265,205 |
| garden | `gn_vq_eps1e2` | 16,495,694 | +0.55% | 1,519,339 | 27.1581 | +0.1950 | [-0.9133, 1.0215] | 0.03071 | 10 (rel_tol) | 290,509 |
| bicycle | `lloyd_wopa_area` | 16,216,069 | | 1,594,007 | 25.3577 | | [-0.8022, 0.8831] | 0.02675 | | |
| bicycle | `gn_vq` | 16,380,637 | +1.01% | 1,759,141 | 25.4445 | +0.0868 | [-0.8022, 0.8831] | 0.02675 | 10 (rel_tol) | 220,728 |
| bicycle | `gn_vq_noclip` | 15,816,038 | -2.47% | 1,195,222 | 25.4104 | +0.0527 | [-2.4160, 2.5484] | 0.07880 | 10 (rel_tol) | 0 |
| bicycle | `gn_vq_noqassign` | 16,381,718 | +1.02% | 1,759,141 | 25.4430 | +0.0853 | [-0.8022, 0.8831] | 0.02675 | 10 (rel_tol) | 220,902 |
| bicycle | `gn_vq_eps1e3` | 16,301,438 | +0.53% | 1,679,910 | 25.4502 | +0.0925 | [-0.8022, 0.8831] | 0.02675 | 10 (rel_tol) | 251,419 |
| bicycle | `gn_vq_eps1e2` | 16,213,719 | -0.01% | 1,592,107 | 25.4478 | +0.0901 | [-0.8022, 0.8831] | 0.02675 | 9 (rel_tol) | 266,304 |

The warm start for every GN-VQ row here is the `lloyd_wopa_area` codebook in the first row of its
scene, so its range and step are the warm-start range and step (`warm_quant_*`).

- **No clip** widened the range about threefold: to [-3.5480, 3.1656] on garden (step 0.10656,
  3.1155 times the warm step) and [-2.4160, 2.5484] on bicycle (0.07880, 2.9458 times). Against the
  clipped GN-VQ it lost 0.0987 dB on garden and 0.0341 dB on bicycle, and it was 3.39% and 3.45%
  smaller. That is section 8's quantizer hypothesis seen from both sides: the widened range costs
  PSNR, and the coarser step makes the codes compress better. It still beat `lloyd_wopa_area` by
  +0.1023 / +0.0527 dB while being 1.10% / 2.47% smaller, so it **dominates `lloyd_wopa_area` on both
  scenes**, at this single seed.
- **No final quantized assignment:** within 0.01% of GN-VQ's bytes, -0.0029 / -0.0015 dB. Its objective
  after quantization was higher (garden 4.0827e-05 against GN-VQ's 3.8165e-05; bicycle 3.1020e-05
  against 2.8409e-05), so the final assignment did what it was for, by a small margin in PSNR.
- **eps = 1e-3:** 1.04% / 0.48% smaller than GN-VQ, -0.0022 / +0.0057 dB, range unchanged. Against
  `lloyd_wopa_area`: +1.30% and +0.53%, both outside the 0.5% tolerance.
- **eps = 1e-2:** 1.77% / 1.02% smaller than GN-VQ, -0.0061 / +0.0033 dB. On garden the range
  **shrank** to [-0.9133, 1.0215], step 0.03071 (0.8979 of the warm step); on bicycle it kept the warm
  range. Against `lloyd_wopa_area`: +0.55% on garden (outside the 0.5% tolerance) and -0.01% on bicycle
  at +0.0901 dB, so on bicycle it **dominates `lloyd_wopa_area`**.

None of these rows enters a verdict. Each is one seed.

One reading note on the logged steps. `quant_*` is computed from the written codebook on the CPU and
`warm_quant_*` from the warm-start codebook on the GPU. Where the two ranges are identical, the two
steps still differ by up to 3.73e-09 (float32 rounding on the two devices), which is not a range
change; compare the min and max, or compare `quant_step` with the `lloyd_wopa_area` row's, which is
computed the same way (they are equal).

### Measured error, train vs test views (against `lloyd_wopa_area` at the same K and seed)

`D` is the measured shN-only dMSE on clamped renders, as in E0. The ratio is the row's `D` over
`lloyd_wopa_area`'s; the PSNR columns are the row's gain over `lloyd_wopa_area`. Rows marked (s0) are
compared with `lloyd_wopa_area` K = 65,536 seed 0.

| Scene | Config | K | Seed | `D` ratio, train | `D` ratio, test | Train PSNR gain (dB) | Test PSNR gain (dB) |
|---|---|---|---|---|---|---|---|
| garden | `gn_vq` | 65,536 | 0 | 0.314 | 0.337 | +0.2729 | +0.2011 |
| garden | `gn_vq` | 65,536 | 1 | 0.316 | 0.338 | +0.2761 | +0.1953 |
| garden | `gn_vq` | 65,536 | 2 | 0.316 | 0.338 | +0.2724 | +0.1953 |
| garden | `gn_vq` | 4,096 | 0 | 0.391 | 0.413 | +0.4356 | +0.3089 |
| garden | `gn_vq` | 16,384 | 0 | 0.360 | 0.381 | +0.3440 | +0.2499 |
| garden | `gn_vq_noclip` (s0) | 65,536 | 0 | 0.581 | 0.613 | +0.1444 | +0.1023 |
| garden | `gn_vq_noqassign` (s0) | 65,536 | 0 | 0.328 | 0.348 | +0.2686 | +0.1982 |
| garden | `gn_vq_eps1e3` (s0) | 65,536 | 0 | 0.317 | 0.339 | +0.2698 | +0.1989 |
| garden | `gn_vq_eps1e2` (s0) | 65,536 | 0 | 0.329 | 0.353 | +0.2579 | +0.1950 |
| garden | `lloyd_trace` | 65,536 | 0 | 0.858 | 0.863 | +0.0604 | +0.0521 |
| garden | `lloyd_c3dgs` | 65,536 | 0 | 0.881 | 0.886 | +0.0501 | +0.0420 |
| bicycle | `gn_vq` | 65,536 | 0 | 0.308 | 0.463 | +0.1092 | +0.0868 |
| bicycle | `gn_vq` | 65,536 | 1 | 0.306 | 0.468 | +0.1078 | +0.0902 |
| bicycle | `gn_vq` | 65,536 | 2 | 0.309 | 0.465 | +0.1069 | +0.0908 |
| bicycle | `gn_vq` | 4,096 | 0 | 0.380 | 0.531 | +0.2082 | +0.1848 |
| bicycle | `gn_vq` | 16,384 | 0 | 0.347 | 0.517 | +0.1524 | +0.1234 |
| bicycle | `gn_vq_noclip` (s0) | 65,536 | 0 | 0.484 | 0.674 | +0.0709 | +0.0527 |
| bicycle | `gn_vq_noqassign` (s0) | 65,536 | 0 | 0.326 | 0.469 | +0.1091 | +0.0853 |
| bicycle | `gn_vq_eps1e3` (s0) | 65,536 | 0 | 0.313 | 0.472 | +0.1068 | +0.0925 |
| bicycle | `gn_vq_eps1e2` (s0) | 65,536 | 0 | 0.339 | 0.491 | +0.0956 | +0.0901 |
| bicycle | `lloyd_trace` | 65,536 | 0 | 0.782 | 0.777 | +0.0382 | +0.0382 |
| bicycle | `lloyd_c3dgs` | 65,536 | 0 | 0.825 | 0.813 | +0.0344 | +0.0279 |

- GN-VQ cuts the shN-only error to about a third of `lloyd_wopa_area`'s on train views on both scenes
  (0.306-0.316 at K = 65,536). **Out of sample the cut is smaller, much more so on bicycle:** 0.337-0.338
  on garden's test views, 0.463-0.468 on bicycle's. That is the pattern Amendment 6 recorded from E0,
  where bicycle's weighting advantage also shrank from train to test views.
- The train PSNR gain exceeds the test PSNR gain for every GN-VQ row on both scenes.
- The ridge rows did not narrow bicycle's train/test gap: the `D` ratios are 0.308 / 0.463 at
  eps = 1e-4, 0.313 / 0.472 at 1e-3 and 0.339 / 0.491 at 1e-2. What the larger ridge changed was the
  bytes (previous section).
- The scalar weightings show no such gap on bicycle (`lloyd_trace` 0.782 train, 0.777 test).

Uncompressed reference (`uncompressed` rows): garden 27.3150 dB test, 28.5197 dB train; bicycle
25.5682 dB test, 24.2350 dB train.

### GN-VQ iterations (`gn1_<config>_k<K>_s<seed>_<scene>.json`)

- At K = 65,536 every row stopped on the 1e-3 relative-drop rule, at iteration 10 (iteration 9 for
  bicycle at eps = 1e-2). At K = 4,096 and 16,384 GN-VQ ran into the 10-iteration cap on both scenes.
- The GN objective, warm start -> before quantization -> after quantization, for GN-VQ at K = 65,536
  seed 0: garden 1.2222e-04 -> 2.9381e-05 -> 3.8165e-05; bicycle 9.0730e-05 -> 2.3698e-05 ->
  2.8409e-05.
- The clip's per-cluster acceptance rejected more clusters every iteration: on garden seed 0, from 785
  at iteration 1 to 54,463 at iteration 10 (262,736 in total); on bicycle from 665 to 49,571 (220,728).
- The top-64 L2 share at iteration 1, K = 65,536: 0.431-0.433 on garden, 0.510-0.511 on bicycle.

### Validity and engineering checks

| Check | Result |
|---|---|
| CUDA smoke tests (`gn1_selftest.json`) | pass: `sh_basis` 6.50e-06, toy check 2.87%, end-to-end `pass`, `linalg_scale` pass |
| Render parity, both scenes | max abs difference 0.0 |
| GN metric | E0's cache reused on both scenes (neither job ran a GN pass), `M` finite |
| Lifted check (10,000 splats) | pass; sum excess / sum d_min 4.07e-13 garden, 2.82e-09 bicycle; worst excess / scale 1.99e-12, 9.89e-10 |
| Writer codes | `writer_codes_equal` True on all 40 compressed rows; `valid` True on all 42 rows |
| Batched linalg | no fallbacks in either job |
| Warm starts | `lloyd_wopa_area` K = 65,536 seeds 0-2 from the run-3 caches on both scenes (none reclustered); K = 4,096 and 16,384 clustered in the job |
| Both jobs | exit code 0, `gsplat_commit` `9b6c5babdf24` |

### Timings (`timings.json`, `gn1_meta_<scene>.json`, `gn1_results_<scene>.csv`)

| Step | Seconds |
|---|---|
| Restore inputs | 23.2 |
| Install (restored run-5 wheel, no build) | 170.5 |
| Smoke tests | 15.8 |
| MipNeRF360 data for both scenes | 149.0 |
| `gn_e1_garden` job | 6,450.4 |
| `gn_e1_bicycle` job | 4,455.3 |

The two jobs ran in parallel, one T4 each. Inside them:

- `lloyd_trace` / `lloyd_c3dgs` clustering at K = 65,536: 651.7-655.7 s per run on garden, 266.6-451.8 s
  on bicycle, six runs per scene, 3,921.6 s and 1,997.3 s in total: 60.9% of garden's job and 44.9% of
  bicycle's.
- `lloyd_wopa_area` clustering: 39.8 / 37.7 s at K = 4,096 and 165.2 / 158.4 s at K = 16,384 (garden /
  bicycle).
- GN-VQ per row: 143.5-156.7 s on garden and 138.9-153.7 s on bicycle at K = 65,536; 62.7 / 61.8 s at
  K = 4,096; 80.8 / 78.8 s at K = 16,384.

### What E1 settles, and what it does not

- **G1 failed, as pre-registered, on the size rule, on all six seeds.** The PSNR condition was met with
  room to spare; the bytes were not.
- **Equal K is not equal bytes.** GN-VQ's codes compress worse than `lloyd_wopa_area`'s at the same
  quantizer step, and the premium grows with K. The rate-distortion secondary of Amendment 5 d was
  pre-registered for exactly this case, and it favours GN-VQ on both scenes: bicycle's BD-rate is
  -9.84%, and on garden every GN-VQ point is above every `lloyd_wopa_area` point in PSNR.
- **Limits of that evidence:** it is seed 0, two scenes, and three points per curve, and those two
  scenes are the ones GN-VQ was designed and tuned on. On bicycle the gain also shrinks markedly from
  train to test views. E1 cannot say whether the rate-distortion advantage holds on scenes GN-VQ has
  not seen.
- **Exploratory, one seed:** without the clip GN-VQ dominated `lloyd_wopa_area` on both scenes, and at
  eps = 1e-2 on bicycle; a scalar `tr(M)` weight beat `lloyd_wopa_area` at about equal bytes on all six
  seeds (post hoc).

## 10. E2: GN-VQ against `lloyd_wopa_area` on 9 held-out scenes (`bench/gn-vq`) — G2a passed

**G2a passed.** E2's GN-VQ (ridge eps = 1e-2, at most 20 iterations) won on all 9 held-out scenes, and
its mean BD-rate against `lloyd_wopa_area` over the 9 is **-5.37%**, inside the pre-registered -5%.
Every scene had a defined BD-rate, so no Amendment 8 substitute entered the mean. The margins are
thin: the mean clears the threshold by 0.37 percentage points, and treehill wins at -1.20%.

**H2b (reported, its own verdict) passed as computed, 9 of 9 against `lloyd_trace`, but treehill's
win is an artifact of the cubic fit, so any claim uses 8 of 9**, which still meets H2b's 7.

The rules were fixed before any E2 code or data: the variant, the scenes, the configs, G2a and H2b in
Amendment 7 (`3e074edd`); G2a's mean over all 9 scenes with substitutes, and the exploratory
eps = 1e-4 rows, in Amendment 8 (`3061cd6f`). The verdicts below are `bench/gn/g2.py`'s, written by
the notebook into `gn2_g2.json`; nothing here re-judges them. Items marked **post hoc** were computed
after the results, by `bench/gn/bd_sensitivity.py` (`kaggle/gn_e2/bd_sensitivity.json`) or from the
result CSVs.

### Verdicts (`gn2_g2.json`)

Degree-3 Bjontegaard over the four points per curve (K = 1,024, 4,096, 16,384 and 65,536, seed 0):
raw bytes of the compressed directory against test PSNR of the full compressed pipeline. A negative
BD-rate and a positive BD-PSNR favour GN-VQ.

| | G2a (gate): GN-VQ vs `lloyd_wopa_area` | H2b (reported): GN-VQ vs `lloyd_trace` |
|---|---|---|
| Verdict | **pass** | pass as computed; 8 of 9 counted (below) |
| Wins | 9 of 9 (needs 8) | 9 of 9 (needs 7) |
| Mean BD-rate over the 9 held-out scenes | **-5.37%** (needs at most -5%) | -6.64% (reported; no condition) |
| Scenes with a defined BD-rate / substituted | 9 / 0 | 9 / 0 |

| Scene | G2a BD-rate | G2a BD-PSNR (dB) | G2a | H2b BD-rate | H2b BD-PSNR (dB) | H2b |
|---|---|---|---|---|---|---|
| stump | -7.32% | +0.2014 | win | -5.61% | +0.1272 | win |
| bonsai | -5.79% | +0.4485 | win | -5.53% | +0.3752 | win |
| counter | -4.06% | +0.2660 | win | -3.10% | +0.1921 | win |
| kitchen | -5.60% | +0.3837 | win | -4.88% | +0.2971 | win |
| room | -7.76% | +0.3038 | win | -6.61% | +0.2348 | win |
| treehill | -1.20% | +0.0320 | win | -24.04% | -0.0303 | win |
| flowers | -5.26% | +0.0767 | win | -3.46% | +0.0393 | win |
| train | -4.92% | +0.1130 | win | -2.35% | +0.0446 | win |
| truck | -6.45% | +0.1479 | win | -4.19% | +0.0797 | win |

Every scene was decided by its BD-rate; the BD-PSNR is reported alongside, as Amendment 7 h asks.

### Treehill against `lloyd_trace`: a fit artifact, so H2b counts 8 of 9

- **GN-VQ's treehill curve is not monotone:** its test PSNR is 23.2453 dB at K = 16,384
  (14,701,250 B) and 23.2302 dB at K = 65,536 (15,843,536 B). It is the only one of E2's 46 curves
  whose PSNR does not rise with K (`bd_sensitivity.json`, `monotonicity`).
- **The cubic's two measures disagree:** BD-rate -24.04% says GN-VQ needs fewer bytes, BD-PSNR
  -0.0303 dB says it has the lower PSNR. This is the only one of the 39 comparisons in `gn2_g2.json`
  where BD-rate and BD-PSNR name different curves as the better one (`sign_disagreement`).
- **At equal K, `lloyd_trace` has the higher PSNR at all four K** (by 0.0489, 0.0477, 0.0279 and
  0.0444 dB), **but fewer bytes at only three:** at K = 65,536 it has 0.42% more bytes than GN-VQ, so
  it does not dominate there.
- With PCHIP instead of the cubic (post hoc, below) treehill is a loss on both measures: +9.34% and
  -0.0371 dB.

So treehill is not counted as a win: **H2b holds with 8 of 9 scenes**, and the mean BD-rate over the
other 8 is -4.47% (post hoc, the bundle's values; `held_out_without_flagged_scenes_post_hoc`). G2a has
no such case: none of its 9 comparisons is flagged under the cubic.

### The numbers of record, and how exactly they reproduce

`bd_sensitivity.py` recomputes every value in `gn2_g2.json` from the committed CSVs with `g2`'s own
functions. All 39 comparisons reproduce every outcome, deciding measure, win, mean-term source, sign,
count and verdict; the values agree within 1.77e-3 percentage points (BD-rate, at H2b treehill) and
1.60e-7 dB (BD-PSNR), inside the tolerances of 2e-3 pp and 1e-6 dB. They do not agree bit for bit,
because `g2`'s cubic is `np.polyfit` on uncentred PSNR (and on uncentred log10 bytes), whose last digits
depend on the machine's LAPACK. Against the exact interpolating cubic in 50-digit arithmetic, the
bundle's values are within 6.09e-4 pp and 1.46e-7 dB, and this machine's within 1.16e-3 pp and
1.13e-7 dB. **The bundle's values are the numbers of record**, and they are the ones quoted here; at the
precision quoted (0.01 pp, 0.0001 dB) the exact cubic gives the same figures.

### PCHIP instead of the cubic (post hoc)

The same BD-rate and BD-PSNR with a monotone piecewise-cubic interpolant (`scipy`'s
`PchipInterpolator` on the same axes, integrated exactly), and the same per-scene rule and Amendment 8
substitute:

| Scene | G2a cubic | G2a PCHIP | G2a PCHIP BD-PSNR (dB) | H2b cubic | H2b PCHIP | H2b PCHIP BD-PSNR (dB) |
|---|---|---|---|---|---|---|
| stump | -7.32% | -7.61% | +0.1632 | -5.61% | -5.90% | +0.1199 |
| bonsai | -5.79% | -6.39% | +0.4031 | -5.53% | -5.92% | +0.3440 |
| counter | -4.06% | -4.35% | +0.2606 | -3.10% | -3.39% | +0.1865 |
| kitchen | -5.60% | -6.00% | +0.3547 | -4.88% | -5.26% | +0.2942 |
| room | -7.76% | -9.00% | +0.2757 | -6.61% | -7.54% | +0.2207 |
| treehill | -1.20% | +0.51% | +0.0156 | -24.04% | +9.34% | -0.0371 |
| flowers | -5.26% | -5.46% | +0.0710 | -3.46% | -3.64% | +0.0427 |
| train | -4.92% | -5.89% | +0.0996 | -2.35% | -3.57% | +0.0488 |
| truck | -6.45% | -6.74% | +0.1357 | -4.19% | -4.49% | +0.0757 |
| **Wins / mean** | 9 / -5.37% | **8 / -5.66%** | | 9 / -6.64% | 8 / -3.38% | |

- **G2a with PCHIP: 8 of 9 wins, mean -5.66%**, which would still meet both of G2a's thresholds.
  Treehill's BD-rate becomes +0.51% while its BD-PSNR stays positive (+0.0156 dB); that is the only
  comparison PCHIP's two measures disagree on.
- H2b with PCHIP: 8 of 9 (treehill is the loss), mean -3.38%.
- On the other 8 held-out scenes PCHIP's BD-rate is more negative than the cubic's, in both
  comparisons.

### The shN stream alone (post hoc)

At equal K, a GN-VQ row and the `lloyd_wopa_area` row differ only in `shN.npz` (the codebook codes and
the labels); the PNG files have identical sizes, and `meta.json` differs by at most 2 bytes
(`file_bytes`). The `shN_bytes` column is **10.0-22.9% of `size_bytes`** across the 184 compressed rows
(mean 15.0%). BD-rate of GN-VQ against `lloyd_wopa_area` with `shN_bytes` as the rate:

| Scene | Cubic (`g2.bd_rate`) | PCHIP |
|---|---|---|
| stump | -39.23% | -40.02% |
| bonsai | -33.56% | -35.43% |
| counter | -24.55% | -25.56% |
| kitchen | -32.02% | -33.19% |
| room | -42.30% | -46.22% |
| treehill | -8.35% | +0.70% |
| flowers | -30.88% | -31.39% |
| train | -30.60% | -33.90% |
| truck | -36.19% | -37.26% |
| **Mean of the 9** | -30.85% | -31.37% |

- **Cubic:** -24.5% to -42.3% on the 8 scenes other than treehill; treehill -8.35%.
- **PCHIP:** -25.6% to -46.2% on those 8; treehill +0.70%.
- The mean is about -31% either way. The whole-file BD-rates above are smaller in magnitude because the
  other 77-90% of each file's bytes (the PNG files and `meta.json`) have the same size for both configs.

### Equal K (Amendment 7 h, reported)

PSNR difference of GN-VQ against the baseline at the same K, then GN-VQ's bytes against the
baseline's; "dominates" means bytes `<=` and PSNR `>=` (`gn2_g2.json`, `reported.equal_k`).

Against `lloyd_wopa_area`:

| Scene | K = 1,024 | K = 4,096 | K = 16,384 | K = 65,536 |
|---|---|---|---|---|
| stump | +0.4459 / +0.52% | +0.2120 / +0.14% | +0.1590 / +0.16% | +0.1221 / +0.07% |
| bonsai | +1.0013 / +0.55% | +0.5797 / +0.26% | +0.4062 / +0.12% | +0.2696 / +0.17% |
| counter | +0.6757 / +0.32% | +0.4305 / +0.12% | +0.2572 / +0.15% | +0.1439 / +0.29% |
| kitchen | +0.8855 / +0.51% | +0.5112 / +0.16% | +0.3466 / +0.07% | +0.2408 / +0.23% |
| room | +0.6782 / +0.59% | +0.4078 / +0.29% | +0.2819 / +0.03% | +0.1526 / -0.09% (dominates) |
| treehill | +0.0617 / +0.44% | +0.0192 / +0.20% | +0.0284 / +0.17% | -0.0083 / -0.04% |
| flowers | +0.1372 / +0.31% | +0.0900 / +0.13% | +0.0701 / +0.14% | +0.0600 / +0.18% |
| train | +0.4414 / +0.85% | +0.1859 / +0.42% | +0.0798 / +0.14% | +0.0513 / +0.10% |
| truck | +0.4314 / +0.55% | +0.2355 / +0.21% | +0.1270 / +0.08% | +0.0632 / -0.15% (dominates) |
| garden (dev) | +0.4074 / +0.33% | +0.2982 / +0.10% | +0.2363 / +0.16% | +0.1949 / +0.55% |
| bicycle (dev) | +0.3642 / +0.56% | +0.1835 / +0.20% | +0.1235 / +0.15% | +0.0897 / -0.01% (dominates) |

Against `lloyd_trace`:

| Scene | K = 1,024 | K = 4,096 | K = 16,384 | K = 65,536 |
|---|---|---|---|---|
| stump | +0.2005 / +0.25% | +0.1522 / +0.26% | +0.1266 / +0.41% | +0.1013 / +0.56% |
| bonsai | +0.7387 / +0.40% | +0.5130 / +0.23% | +0.3817 / +0.12% | +0.1788 / +0.24% |
| counter | +0.4395 / +0.27% | +0.2950 / +0.14% | +0.1953 / +0.20% | +0.1124 / +0.38% |
| kitchen | +0.5534 / +0.17% | +0.4117 / +0.08% | +0.2983 / +0.13% | +0.2045 / +0.15% |
| room | +0.5106 / +0.45% | +0.3379 / +0.26% | +0.2253 / +0.02% | +0.1156 / -0.08% (dominates) |
| treehill | -0.0489 / +0.33% | -0.0477 / +0.16% | -0.0279 / +0.08% | -0.0444 / -0.42% |
| flowers | +0.0723 / +0.27% | +0.0613 / +0.17% | +0.0444 / +0.18% | +0.0334 / +0.21% |
| train | +0.1322 / +0.49% | +0.0876 / +0.33% | +0.0424 / +0.18% | +0.0312 / +0.11% |
| truck | +0.2009 / +0.47% | +0.1250 / +0.24% | +0.0765 / +0.15% | +0.0412 / +0.14% |
| garden (dev) | +0.3092 / +0.23% | +0.2445 / +0.12% | +0.1936 / +0.23% | +0.1428 / +0.47% |
| bicycle (dev) | +0.1640 / +0.45% | +0.1096 / +0.27% | +0.0730 / +0.21% | +0.0516 / -0.09% (dominates) |

- Against `lloyd_wopa_area`, GN-VQ has the higher PSNR in every cell except treehill at K = 65,536
  (-0.0083 dB), and the gain falls as K grows on every scene except treehill. Its byte premium is
  largest at K = 1,024 (+0.31% to +0.85% on the held-out scenes) and between -0.15% and +0.29% at
  K = 65,536; it dominates in two held-out cells (room and truck at K = 65,536).
- Against `lloyd_trace`, GN-VQ has the higher PSNR in every cell except the four of treehill.

### Train and test views against `lloyd_trace` (post hoc)

At K = 65,536, GN-VQ's PSNR gain over `lloyd_trace` on the test views and on the train views (`PSNR`
and `train_PSNR` columns), and their ratio:

| Scene | Train views | Data factor | Test PSNR gain (dB) | Train PSNR gain (dB) | Test / train |
|---|---|---|---|---|---|
| stump | 109 | 4 | +0.1013 | +0.1933 | 0.52 |
| bonsai | 255 | 2 | +0.1788 | +0.2300 | 0.78 |
| counter | 210 | 2 | +0.1124 | +0.1555 | 0.72 |
| kitchen | 244 | 2 | +0.2045 | +0.2396 | 0.85 |
| room | 272 | 2 | +0.1156 | +0.1894 | 0.61 |
| treehill | 123 | 4 | -0.0444 | +0.0420 | -1.06 |
| flowers | 151 | 4 | +0.0334 | +0.1049 | 0.32 |
| train | 263 | 1 | +0.0312 | +0.0669 | 0.47 |
| truck | 219 | 1 | +0.0412 | +0.0739 | 0.56 |
| garden (dev) | 161 | 4 | +0.1428 | +0.1975 | 0.72 |
| bicycle (dev) | 169 | 4 | +0.0516 | +0.0574 | 0.90 |

The test gain is below the train gain on all 11 scenes. **The three lowest ratios are treehill
(-1.06), flowers (0.32) and train (0.47)**; the other eight are 0.52-0.90. On treehill GN-VQ gains on
the train views (+0.0420 dB) and loses on the test views (-0.0444 dB). `M` is accumulated over the train
views, so this is the out-of-sample gap E1 saw on bicycle, here measured against the scalar weighting
built from the same `M`.

### Reported extras (Amendments 7 h and 8 b)

- **Against `upstream_l1`:** BD-rate -3.93% (treehill) to -10.48% (kitchen) on 8 held-out scenes.
  Room's curves share no PSNR range, so its BD-rate is undefined; its BD-PSNR is +0.3691 dB and its
  substitute (a, GN-VQ reaching `upstream_l1`'s best PSNR for fewer bytes) is -11.40%. Garden -11.74%,
  bicycle -6.54%.
- **Development scenes:** garden -7.95% against `lloyd_wopa_area` and -6.44% against `lloyd_trace`;
  bicycle -5.55% and -3.37%; all wins, never read by a verdict.
- **Exploratory eps = 1e-4 (Amendment 8 b):** against `lloyd_wopa_area`, -8.17% on garden and -5.53% on
  bicycle. E2's variant (eps = 1e-2) against it: +0.22% on garden (BD-PSNR -0.0042 dB) and -0.18% on
  bicycle (+0.0075 dB). On the development curves the ridge moved the BD-rate by less than a quarter of
  a percentage point.

### GN-VQ iterations (`gn2_gn_vq_k<K>_s0_<scene>.json`, results CSVs)

- K = 65,536: 9-10 iterations, every row stopped on the 1e-3 relative-drop rule. K = 16,384: 12-15,
  all on the relative drop.
- K = 4,096: 15-20; train, garden and bicycle stopped on the 20-iteration cap. K = 1,024: 20 on every
  scene, on the cap everywhere except room, whose 20th iteration met the relative drop.
- Time per GN-VQ row: 109.6-112.5 s at K = 1,024, 92.9-120.7 s at 4,096, 94.3-115.4 s at 16,384 and
  134.6-161.6 s at 65,536.
- The clip held: every GN-VQ row's quantizer range (`quant_mins`, `quant_maxs`) lies inside its warm
  start's (`warm_quant_*`).

### Validity and engineering checks

| Check | Result |
|---|---|
| CUDA smoke tests (`gn2_selftest.json`) | pass: `sh_basis` 6.50e-06, toy check 2.87%, end-to-end `pass`, `linalg_scale` pass |
| Checkpoints | all 11 sha1s equal Amendment 7's pins, checked before any install (21.4 s) and in every job |
| Render parity, 11 scenes | max abs difference 0.0 |
| GN metric | computed on the 9 held-out scenes (8.4-32.8 s per pass); garden and bicycle reused a restored cache; `M` finite |
| Lifted check (10,000 splats), 11 scenes | pass; sum excess / sum d_min at most 1.32e-08, worst excess / scale at most 9.56e-09, no splat over the tolerance |
| Rows | 195 (17 per scene, plus 8 exploratory); `writer_codes_equal` True on all 184 compressed rows, `valid` True on all 195 |
| Completeness | every meta's `missing_rows` empty; `missing_exploratory` empty on garden and bicycle |
| Jobs | all 13 (11 scene jobs, 2 exploratory) exit code 0; none skipped by the start cutoff |
| Warm starts | `lloyd_wopa_area` K = 65,536 from the run-3 / run-4 caches on the 9 MipNeRF360 scenes, reclustered on train and truck; K = 1,024-16,384 clustered in the job |
| Batched linalg | no fallbacks in any job |
| Install | the run-5 wheel reused (169.3 s, no wheel build); `gsplat_commit` `515ca4a1ed01` |

### Timings (`timings.json`, `gn2_meta_<scene>.json`)

| Scene | Data factor | Download | GN pass | Job (`timings.json`, queue) | Job (meta) |
|---|---|---|---|---|---|
| stump | 4 | 38.4 | 8.4 | 2,475.3 | 2,458.4 |
| bonsai | 2 | 67.6 | 30.5 | 3,465.4 | 3,456.8 |
| counter | 2 | 53.5 | 31.6 | 3,525.3 | 3,506.7 |
| kitchen | 2 | 78.1 | 32.8 | 3,600.3 | 3,586.9 |
| room | 2 | 89.3 | 29.7 | 3,780.3 | 3,766.3 |
| treehill | 4 | 62.1 | 9.5 | 2,325.2 | 2,318.4 |
| flowers | 4 | 72.7 | 12.8 | 2,580.3 | 2,573.1 |
| train | 1 | 500.0 | 16.2 | 2,985.3 | 2,975.0 |
| truck | 1 | 233.2 | 15.8 | 2,940.3 | 2,923.0 |
| garden | 4 | 73.5 | reused | 2,640.3 | 3,315.9 |
| bicycle | 4 | 63.0 | reused | 2,190.1 | 2,877.8 |

Seconds. The queue timing is wall time at the queue's 15 s poll, so up to 15 s late. The meta's job time
adds up over invocations, so for garden and bicycle it includes the exploratory job too (690.1 s and
720.1 s in `timings.json`). Session steps: checkpoint sha1s 21.4 s, restore 24.5 s, install 169.3 s,
smoke tests 15.7 s. The longest job was room.

### What E2 settles, and what it does not

- **G2a passed, as pre-registered, on 9 scenes GN-VQ was not designed or tuned on.** This is the gate
  Amendment 7 moved to held-out scenes after G1 failed.
- **The margins are thin.** The mean clears -5% by 0.37 pp, and treehill's -1.20% turns into +0.51%
  under PCHIP (post hoc), which would still leave 8 of 9 wins and a mean of -5.66%.
- **H2b: the per-splat matrix beats the scalar `tr(M)` weighting on 8 of 9 held-out scenes.** Treehill is
  not one of them, whatever the cubic's BD-rate says.
- **The gain is in the codebook stream:** about -31% BD-rate on `shN.npz` alone (post hoc), diluted to
  the whole-file figures by the 77-90% of each file whose size does not change.
- **Limits:** k-means seed 0 only, four points per curve, and the train-to-test transfer against
  `lloyd_trace` is weakest on treehill, flowers and train (post hoc).

Next: `PREREG_GN.md` Amendment 9 (`1ae0c05b`, written after these results) pre-registers E2b, an
exploratory run that adds an isotropic floor to the metric in the assignment as well as the update and
selects its strength by train-view cross-validation. Amendment 10 (`e580b731`, before any E2b data) moves
it to treehill, flowers and stump, the held-out scenes whose GN-VQ-to-`lloyd_trace` ratio of measured
dMSE grows most from train to test views, with garden as the control, and judges it on test dMSE. From
those amendments on, treehill, flowers, stump and train are development scenes.

## 11. E2b: an isotropic floor on the GN metric (`bench/gn-vq`, exploratory) — fidelity criterion met, garden control held; PSNR criterion not met

**In fidelity terms, the floor works.** Amendment 10 f allows that claim only if both the fidelity
criterion and the garden control hold, and both do (`gn2b_e2b.json`, `verdicts`: `fidelity` =
`works`, `garden_control` = true). With `rho` chosen by train-view cross-validation, E2's GN-VQ with
the floored metric `M_i + rho * tr(M_i) / 15 * I` has a lower test dMSE ratio R against `lloyd_trace`
than without the floor in **all 6** cells of treehill, flowers and stump (5 needed). Treehill at
K = 65,536 goes from 1.1253 to 0.6602 (below 1 needed). Garden's test dMSE at its `rho_cv` is 0.9998
and 1 times its own `rho = 0` value, inside the 5% the control allows.

**By Amendment 9's PSNR criterion, it does not work.** On treehill, `rho_cv`'s codebook stays below
`lloyd_trace` in test PSNR at both K (-0.0016 and -0.0120 dB). Garden's half of that criterion holds.

E2b is exploratory: neither criterion gates anything, and E2's verdicts (section 10) are unchanged. All
four scenes are development scenes. The rules were fixed before any E2b data: the variant, the
cross-validation, the grid and the PSNR criteria in Amendment 9 (`1ae0c05b`); the scenes, the
fidelity criterion, the garden control and E2b's own `rho = 0` rows in Amendment 10 (`e580b731`); and
the rule for describing the result in Amendment 10 f (`0d180360`). The verdicts below are
`bench/gn/e2b.py`'s, written by the notebook into `gn2b_e2b.json`; nothing here re-judges them. The
comparators are E2's committed rows (`kaggle/gn_e2/gn2/`). Items marked **post hoc** were read from the
result files after the fact and were not pre-registered.

### Verdicts (`gn2b_e2b.json`)

| Criterion | Result |
|---|---|
| Fidelity (Amendment 10 d) | **works**: 6 of 6 cells below E2b's own `rho = 0` (needs 5); treehill's R at K = 65,536 is 0.6602 (needs below 1) |
| Garden control (Amendment 10 d, reported with it) | **holds** at both K |
| PSNR (Amendment 9 b.e, with the cross-term caveat) | **does not work**: treehill fails at both K; garden holds |
| Reproduction of E2's `gn_vq` by E2b's `rho = 0` rows (Amendment 10 c) | `identical` in all 8 cells; nothing flagged |

### Fidelity criterion (Amendment 10 d)

R = test dMSE (`measured_test_clamped`) of the full-`M` codebook at `rho_cv`, divided by the test dMSE of
E2's `lloyd_trace` row at the same scene and K:

| Scene | K | `rho_cv` | R at `rho = 0` (E2b's own row) | R at `rho_cv` | Below |
|---|---|---|---|---|---|
| treehill | 4,096 | 1e-1 | 0.8417 | 0.6774 | yes |
| treehill | 65,536 | 1e-1 | 1.1253 | 0.6602 | yes |
| flowers | 4,096 | 1e-1 | 0.7058 | 0.6684 | yes |
| flowers | 65,536 | 1e-1 | 0.6611 | 0.6000 | yes |
| stump | 4,096 | 1e-1 | 0.7458 | 0.7257 | yes |
| stump | 65,536 | 1e-1 | 0.6797 | 0.6448 | yes |

The `rho = 0` values are the test ratios in Amendment 10 a's table, because E2b's `rho = 0` rows
reproduce E2's `gn_vq` rows exactly (below). **Garden control:** test dMSE at `rho_cv` over garden's own
`rho = 0` row is 0.99975 at K = 4,096 (`rho_cv` = 1e-2) and 1 at K = 65,536 (`rho_cv` = 0, the same
row); the limit is 1.05.

R for every full-`M` codebook (`gn2b_e2b.json`, `per_scene.<scene>.<K>.full`):

| Scene, K | `rho = 0` | 1e-3 | 1e-2 | 1e-1 |
|---|---|---|---|---|
| treehill, 4,096 | 0.8417 | 0.8121 | 0.7372 | **0.6774** |
| treehill, 65,536 | 1.1253 | 0.9836 | 0.8779 | **0.6602** |
| flowers, 4,096 | 0.7058 | 0.7053 | 0.6918 | **0.6684** |
| flowers, 65,536 | 0.6611 | 0.6286 | 0.6132 | **0.6000** |
| stump, 4,096 | 0.7458 | 0.7417 | 0.7318 | **0.7257** |
| stump, 65,536 | 0.6797 | 0.6777 | 0.6684 | **0.6448** |
| garden, 4,096 | 0.4665 | 0.4679 | **0.4664** | 0.4763 |
| garden, 65,536 | **0.4085** | 0.4080 | 0.4156 | 0.4372 |

Bold marks `rho_cv`.

- **In all six cells of treehill, flowers and stump, `rho_cv` is 1e-1, the top of the grid, and the
  full-`M` test dMSE falls at every step of `rho`,** so it is lowest at 1e-1. The grid does not show where
  it stops falling.
- **Garden's selection stays low: 1e-2 and 0.** At `rho = 1e-1`, garden's test dMSE would have been
  1.0211 and 1.0704 times its `rho = 0` value; the second is outside the control's 5%. On garden at
  K = 65,536 the lowest test dMSE is at 1e-3 (R 0.4080), not at `rho_cv` = 0 (R 0.4085).

### Selection: how well the odd-view score tracks the test views (Amendment 9 b.f, reported)

Spearman rank correlation across the four `rho` values of the cross-validation codebooks' odd-train-view
dMSE with:

| Scene | K | Full-`M` test dMSE, `rho = 0` from E2's row (as Amendment 9 wrote) | The same, `rho = 0` from E2b's own row | The CV codebooks' own test dMSE |
|---|---|---|---|---|
| treehill | 4,096 | 1.0 | 1.0 | 1.0 |
| treehill | 65,536 | 1.0 | 1.0 | 1.0 |
| flowers | 4,096 | 1.0 | 1.0 | 0.8 |
| flowers | 65,536 | 1.0 | 1.0 | 1.0 |
| stump | 4,096 | 1.0 | 1.0 | 1.0 |
| stump | 65,536 | 1.0 | 1.0 | 1.0 |
| garden | 4,096 | 0.8 | 0.8 | 1.0 |
| garden | 65,536 | 0.8 | 0.8 | 1.0 |

The first two columns agree because the two `rho = 0` rows are identical. With four values a Spearman
correlation can take only a few values, and no threshold is attached (Amendment 9 b.f).

### PSNR criterion (Amendment 9 b.e, reported with the cross-term caveat)

Test PSNR of the full compressed pipeline. The caveat (Amendment 10 a, `criterion_psnr.caveat`): PSNR is
measured against the ground truth, so a change in it also contains the cross term between the
quantization error and the uncompressed model's own error, which can have either sign.

| Condition | K = 4,096 | K = 65,536 |
|---|---|---|
| treehill: `rho_cv`'s codebook minus E2's `lloyd_trace` (> 0 needed) | **-0.0016 dB** (23.2448 against 23.2465; fails) | **-0.0120 dB** (23.2626 against 23.2746; fails) |
| for reference, E2's `gn_vq` minus `lloyd_trace` (section 10) | -0.0477 dB | -0.0444 dB |
| garden: `rho_cv`'s codebook minus E2's `gn_vq` (>= -0.02 dB needed) | -0.0000248 dB (holds) | 0 dB (holds; `rho_cv` = 0) |

Test PSNR of every full-`M` codebook, with E2's `lloyd_trace` row:

| Scene, K | `rho = 0` | 1e-3 | 1e-2 | 1e-1 | E2 `lloyd_trace` |
|---|---|---|---|---|---|
| treehill, 4,096 | 23.1988 | 23.1796 | 23.2064 | **23.2448** | 23.2465 |
| treehill, 65,536 | 23.2302 | 23.2726 | 23.2679 | **23.2626** | 23.2746 |
| flowers, 4,096 | 21.8080 | 21.8051 | 21.8047 | **21.8199** | 21.7467 |
| flowers, 65,536 | 21.8958 | 21.8993 | 21.9014 | **21.9070** | 21.8624 |
| stump, 4,096 | 26.6889 | 26.6935 | 26.6905 | **26.6994** | 26.5366 |
| stump, 65,536 | 26.8149 | 26.8123 | 26.8144 | **26.8183** | 26.7136 |
| garden, 4,096 | 26.9959 | 26.9960 | **26.9958** | 26.9972 | 26.7513 |
| garden, 65,536 | **27.1580** | 27.1554 | 27.1567 | 27.1557 | 27.0152 |

- At `rho_cv`, test PSNR is above E2b's own `rho = 0` in all six cells of treehill, flowers and stump:
  +0.0461 and +0.0324 dB on treehill, +0.0118 and +0.0111 on flowers, +0.0105 and +0.0034 on stump
  (K = 4,096, then 65,536).
- **Post hoc:** on treehill no `rho` in the grid beats `lloyd_trace` at either K. The best is 23.2448 dB
  at K = 4,096 (`rho = 1e-1`) and 23.2726 dB at K = 65,536 (`rho = 1e-3`), against 23.2465 and
  23.2746 dB.
- **Post hoc:** at treehill K = 65,536 the test PSNR is highest at `rho = 1e-3` and the test dMSE lowest
  at `rho = 1e-1`. This is the disagreement between dMSE and PSNR that the caveat describes.

### Reproduction of E2's `gn_vq` (Amendment 10 c)

In all 8 (scene, K) cells, E2b's `rho = 0` full-`M` row equals E2's committed `gn_vq` row: test PSNR,
test dMSE and bytes differ by exactly 0 (status `identical`, none `flagged`). Both used E2's own inputs:
`m_source` = `restored_cache` (E2's `M`, whose cache key equals the key in E2's meta), and the warm start
from E2's own caches (`e2_work_cache` at K = 4,096, `e2_kmeans_cache` at K = 65,536). So every
comparison between E2b's rows and E2's is between codebooks built from the same `M` and warm starts.

### What else the floor changed (full-`M` rows, against E2b's own `rho = 0` row)

- **Bytes.** Only `shN.npz` changes: the PNG files have identical sizes within each cell, and `meta.json`
  differs by at most 1 byte. At `rho_cv` the change is -0.148% to +0.013% on the six cells of treehill,
  flowers and stump (largest on flowers at K = 65,536), and -0.012% and 0 on garden. Over all 24 rows with
  `rho` > 0 it is -0.437% (garden, K = 65,536, `rho = 1e-1`) to +0.435% (treehill, K = 65,536,
  `rho = 1e-3`).
- **Train PSNR** at `rho_cv` moves by -0.0056 to +0.0057 dB on the six cells, and by -0.0070 to
  +0.0062 dB over all 24 rows with `rho` > 0.
- **Train against test views (post hoc):** at `rho_cv` = 1e-1, the train-view dMSE is higher than at
  `rho = 0` in all six cells (+2.64% to +8.01%), while the test-view dMSE is lower (-2.70% to -41.33%;
  treehill -19.51% and -41.33%). The unfloored GN objective after quantization, which is what `rho = 0`
  minimizes, rises by 4.75% to 19.73%. The floor gives up fit on the train views for fit on the test views.
- **LPIPS** at `rho_cv` is higher than at `rho = 0` in all six cells, by 0.00008 to 0.00067.

### The limit of the floor (post hoc)

As `rho` grows, `M'_i / rho = M_i / rho + tr(M_i) / 15 * I` tends to `tr(M_i) / 15 * I`. So the floored
distance, divided by `rho`, tends to `tr(M_i) / 15 * |c_i - q|^2`, the `tr(M_i)`-weighted squared
Euclidean distance that `lloyd_trace` minimizes (its Lloyd weight is `tr(M_i)`), up to a constant
factor. In that limit a splat's assignment becomes its L2-nearest centroid (a per-splat factor does not
change its argmin) and the update becomes the `tr(M_i)`-weighted mean. **The floor therefore interpolates
between the full matrix (`rho = 0`) and the scalar weighting.**

The limit is not E2's `lloyd_trace` row itself. E2's ridge stays, and in the limit it scales the
weighted mean by 1 / (1 + eps) = 1 / 1.01. GN-VQ also keeps its `lloyd_wopa_area` warm start, the clip,
the 20-iteration cap and the quantized final assignment. At `rho = 1e-1` (R 0.6000-0.7257 in the six
cells), R is below both ends: E2b's `rho = 0` rows, and `lloyd_trace`, whose R is 1 by definition.

### GN-VQ iterations (`gn2b_<config>_rho<rho>_k<K>_s0_<scene>.json`, results CSVs)

- K = 4,096: 15-20 iterations; the floor shortens the run (full-`M` rows: 19-20 at `rho = 0`, 16-17 at
  `rho = 1e-1`). K = 65,536: 9-10 on every row.
- Time per GN-VQ row: 91.0-119.5 s at K = 4,096 and 136.4-154.7 s at K = 65,536.
- The clip held: on all 64 rows the quantizer range lies inside the warm start's.

### Validity and engineering checks

| Check | Result |
|---|---|
| CUDA smoke tests (`gn2b_selftest.json`) | pass: `sh_basis` 6.50e-06, toy check 2.87%, end-to-end `pass`, `linalg_scale` pass |
| Checkpoints | all 4 sha1s equal Amendment 7's pins, checked before any install (9.9 s) and in every job |
| Render parity, 4 scenes | max abs difference 0.0 |
| Full `M` | E2's cache on all 4 scenes (`m_source` `restored_cache`, key equal to E2's); `M_even` computed (4.3-6.8 s per pass); both finite |
| Lifted check (10,000 splats), 8 metrics per scene, 32 in all | pass; sum excess / sum d_min at most 2.90e-08, worst excess / scale at most 9.73e-09, no splat over the tolerance |
| Rows | 64 (16 per scene); `writer_codes_equal` True and `valid` True on all 64 |
| Completeness | every meta's `missing_rows` empty |
| Jobs | all 4 exit code 0; none skipped by the start cutoff |
| Warm starts | E2's own caches everywhere: `e2_work_cache` (K = 4,096), `e2_kmeans_cache` (K = 65,536) |
| Batched linalg | no fallbacks in any job |
| Install | a restored wheel reused (158.4 s, no `gsplat_wheel_build_s`); `gsplat_commit` `0d1803606481` (`bench/gn-vq` at Amendment 10 f; the next commit, `25664131`, changed only HANDOFF) |

### Timings (`timings.json`, `gn2b_meta_<scene>.json`)

| Scene | Download | GN pass, even views | Lifted checks (8) | Job (`timings.json`, queue) | Job (meta) |
|---|---|---|---|---|---|
| treehill | 85.5 | 4.8 | 27.0-28.1 each | 2,760.5 | 2,750.0 |
| garden | 164.8 | 5.9 | 27.3-28.8 each | 3,090.5 | 3,073.7 |
| flowers | 90.6 | 6.8 | 27.4-28.4 each | 2,790.5 | 2,777.4 |
| stump | 72.6 | 4.3 | 27.3-28.6 each | 2,730.5 | 2,714.5 |

Seconds. The queue timing is wall time at the queue's 15 s poll, so up to 15 s late. Session steps:
checkpoint sha1s 9.9 s, restore 28.8 s, install 158.4 s, smoke tests 15.3 s. Rows are timestamped
2026-09-25T19:02 to 20:28.

### What E2b settles, and what it does not

- **In fidelity terms, the floor works, as Amendment 10 f requires the claim to be made:** the fidelity
  criterion and the garden control both hold. On treehill, flowers and stump the floor made GN-VQ's
  codebook more faithful to the model on the test views in every cell. On treehill at K = 65,536 it
  turned GN-VQ from less faithful than `lloyd_trace` (R 1.1253) into more faithful (R 0.6602).
- **It does not work by the PSNR criterion.** On treehill it closed most of the test-PSNR gap to
  `lloyd_trace`, from -0.0477 / -0.0444 dB to -0.0016 / -0.0120 dB, but did not close it at either K.
- **The optimal `rho` is not located.** `rho_cv` is the top of the grid in all six cells, and the test
  dMSE was still falling there.
- **The selection behaved as intended on this evidence:** the odd-view score ranked the full-`M`
  codebooks exactly as the test views did in all six cells (Spearman 1.0), and it kept garden's `rho`
  low, where a large floor would have cost fidelity.
- **Limits:** exploratory, on four development scenes, k-means seed 0 only, two K per curve (no BD
  measure), and a four-value grid of `rho`.

## 12. E2c: GN-VQ with a cross-validated floor on the last five unused scenes (`bench/gn-vq`) — G2c passed

**G2c passed, all three conditions.** `gn_vq_cvfloor` beat E2's `lloyd_trace` on all 5 scenes, its mean
BD-rate against E2's `lloyd_wopa_area` is -6.17% (at most -5% needed), and its BD-PSNR against E2's `gn_vq`
lies between -0.0013 dB (truck) and +0.0141 dB (room), above the -0.01 dB floor on every scene.

**The floor was selected in every cell:** `rho_cv` is above 0 in all 20 (scene, K) cells and never at the top
of the grid. So this pass is of the method with the floor applied, not of E2's GN-VQ unchanged (the case
Amendment 11 f warned about).

**Against E2's GN-VQ, the gain is small except on room.** The BD-rate against `gn_vq` is -0.017% (kitchen)
to -0.528% (room). Room's test dMSE falls to 0.7603 of `gn_vq`'s at K = 65,536; on the other four scenes the
ratio stays within 0.9754-1.0058.

The rules were fixed before any E2c code or data in Amendment 11 (`14145093`). The verdict is
`bench/gn/e2c.py`'s, written by the notebook into `gn2c_g2c.json`; nothing here re-judges it. The comparators
are E2's committed rows (`kaggle/gn_e2/gn2/`). Items marked **post hoc** were read from the result files
after the fact and were not pre-registered.

### The method, as frozen

**`gn_vq_cvfloor`** (PREREG_GN.md Amendment 11 b has the full definition):

- **Variant:** E2's GN-VQ (Amendment 7 c: ridge eps = 1e-2, at most 20 iterations, the 1e-3 relative-drop
  stopping rule, the clip to the warm-start range with per-cluster acceptance, the codec's quantizer, the
  final exact assignment against the dequantized codebook), with every `M_i` inside it replaced by
  `M_i + rho * tr(M_i) / 15 * I`, in the assignment and the update.
- **Warm start:** `lloyd_wopa_area` at the same K, seed 0.
- **Selection:** `rho` is chosen per scene and K by training-view cross-validation over
  {0, 1e-3, 1e-2, 1e-1, 3e-1, 1, 3}. `M_even` comes from the even-indexed train views; each `rho`'s codebook
  is scored by its render-vs-render dMSE on the odd-indexed train views, and `rho_cv` is the lowest score,
  ties going to the smaller `rho`.
- **Final codebook:** GN-VQ with the full-train-view `M` at `rho_cv`.

### Verdict (`gn2c_g2c.json`)

| Condition (Amendment 11 d) | Result |
|---|---|
| 1. BD-rate against E2's `lloyd_trace` below 0 on all 5 scenes (G2a's rule) | **holds**: 5 of 5 wins, every one decided by the BD-rate |
| 2. Mean BD-rate against E2's `lloyd_wopa_area` at most -5% | **holds**: -6.17%, every scene with a defined BD-rate |
| 3. BD-PSNR against E2's `gn_vq` at least -0.01 dB on every scene | **holds**: -0.0013 dB (truck) to +0.0141 dB (room) |
| Verdict | **pass**, nothing missing |

All BD measures use the domain-scaled fit (Amendment 9 a) over the four points per curve (K = 1,024-65,536,
seed 0), raw bytes against test PSNR of the full compressed pipeline. A negative BD-rate and a positive
BD-PSNR favour `gn_vq_cvfloor`.

| Scene | vs `lloyd_trace`: BD-rate / BD-PSNR | vs `lloyd_wopa_area`: BD-rate / BD-PSNR | vs E2's `gn_vq`: BD-rate / BD-PSNR | vs `upstream_l1`: BD-rate / BD-PSNR |
|---|---|---|---|---|
| bonsai | -5.84% / +0.3762 dB | -6.25% / +0.4495 dB | -0.232% / +0.0013 dB | -11.03% / +0.6720 dB |
| counter | -3.21% / +0.2023 dB | -4.17% / +0.2766 dB | -0.106% / +0.0097 dB | -6.43% / +0.4173 dB |
| kitchen | -4.87% / +0.3004 dB | -5.59% / +0.3871 dB | -0.017% / +0.0032 dB | -10.45% / +0.6951 dB |
| room | -6.95% / +0.2495 dB | -8.19% / +0.3186 dB | -0.528% / +0.0141 dB | undefined / +0.3839 dB |
| truck | -4.36% / +0.0783 dB | -6.64% / +0.1462 dB | -0.142% / -0.0013 dB | -8.64% / +0.1822 dB |

- The `lloyd_trace` columns are condition 1's own quantities, from the verdict file.
- Against `upstream_l1` (reported), room's curves share no PSNR range, so its BD-rate is undefined. Its
  BD-PSNR is +0.3839 dB and its Amendment 8 substitute -11.43% (a).
- **Reported flags:** every curve's PSNR rises with K. BD-rate and BD-PSNR disagree in sign in one
  comparison only: truck against E2's `gn_vq` (-0.142% and -0.0013 dB). The two curves are that close.
- **For reference, E2's own `gn_vq` on these scenes** with the same fit (Amendment 11 f, from
  `kaggle/gn_e2/gn2/`): -3.10% (counter) to -6.61% (room) against `lloyd_trace`, mean -5.93% against
  `lloyd_wopa_area`.
  - **Post hoc:** against `lloyd_trace`, the BD-rate moved by -0.34 percentage points on room, -0.30 on
    bonsai, -0.17 on truck, -0.11 on counter and +0.01 on kitchen. The mean against `lloyd_wopa_area`
    moved from -5.93% to -6.17%.

### `rho_cv`

| Scene | K = 1,024 | K = 4,096 | K = 16,384 | K = 65,536 |
|---|---|---|---|---|
| bonsai | 1e-2 | 1e-2 | 1e-2 | 1e-2 |
| counter | 1e-2 | 1e-2 | 1e-2 | 1e-2 |
| kitchen | 1e-3 | 1e-2 | 1e-3 | 1e-2 |
| room | 1e-2 | 1e-3 | 1e-1 | 1e-2 |
| truck | 1e-2 | 1e-2 | 1e-2 | 1e-2 |

`rho_cv` is above 0 in 20 of 20 cells and at the top of the grid (`rho = 3`) in none. Unlike E2b, where every
gap cell selected the top of its grid (1e-1), the extended grid's upper values (3e-1, 1, 3) were never
selected.

### Per cell (`gn2c_g2c.json`, `cells`)

The final codebook against E2's rows at the same K: test dMSE (`measured_test_clamped`) over E2's `gn_vq` and
over E2's `lloyd_trace`, test PSNR and LPIPS minus E2's `gn_vq`, bytes against E2's `gn_vq`, and the Spearman
correlation across the 7 `rho` of the CV codebooks' odd-view dMSE with their own test dMSE.

| Scene | K | dMSE / `gn_vq` | dMSE / `lloyd_trace` | dPSNR vs `gn_vq` (dB) | dLPIPS vs `gn_vq` | Bytes vs `gn_vq` | Spearman (CV) |
|---|---|---|---|---|---|---|---|
| bonsai | 1,024 | 0.9754 | 0.4129 | +0.0206 | -0.00013 | +0.004% | 1.00 |
| bonsai | 4,096 | 0.9843 | 0.3896 | +0.0119 | +0.00006 | -0.002% | 1.00 |
| bonsai | 16,384 | 0.9927 | 0.3736 | -0.0032 | +0.00011 | -0.007% | 1.00 |
| bonsai | 65,536 | 0.9793 | 0.3779 | +0.0156 | +0.00001 | -0.017% | 1.00 |
| counter | 1,024 | 0.9906 | 0.5383 | +0.0105 | -0.00015 | -0.037% | 1.00 |
| counter | 4,096 | 0.9929 | 0.5337 | +0.0037 | -0.00014 | -0.006% | 1.00 |
| counter | 16,384 | 0.9947 | 0.5023 | +0.0037 | -0.00000 | -0.033% | 1.00 |
| counter | 65,536 | 1.0028 | 0.4816 | +0.0016 | +0.00002 | -0.095% | 0.96 |
| kitchen | 1,024 | 1.0058 | 0.5396 | -0.0015 | +0.00002 | -0.006% | 0.96 |
| kitchen | 4,096 | 1.0015 | 0.5301 | -0.0044 | +0.00010 | -0.020% | 1.00 |
| kitchen | 16,384 | 0.9941 | 0.5067 | +0.0012 | -0.00001 | +0.001% | 0.89 |
| kitchen | 65,536 | 1.0034 | 0.4954 | +0.0003 | +0.00003 | -0.087% | 0.89 |
| room | 1,024 | 0.9682 | 0.3544 | +0.0045 | -0.00018 | -0.027% | 0.68 |
| room | 4,096 | 0.9636 | 0.3566 | -0.0006 | -0.00005 | -0.000% | 0.25 |
| room | 16,384 | 0.8193 | 0.3356 | +0.0096 | +0.00017 | -0.031% | 0.64 |
| room | 65,536 | 0.7603 | 0.3889 | +0.0156 | -0.00006 | -0.008% | 0.50 |
| truck | 1,024 | 0.9887 | 0.3790 | +0.0034 | -0.00002 | +0.006% | 1.00 |
| truck | 4,096 | 0.9815 | 0.3611 | +0.0063 | -0.00005 | -0.027% | 0.96 |
| truck | 16,384 | 0.9841 | 0.3482 | +0.0007 | +0.00000 | -0.013% | 1.00 |
| truck | 65,536 | 0.9892 | 0.3280 | +0.0013 | +0.00003 | +0.036% | 0.86 |

- **Test dMSE against E2's `gn_vq`:** below 1 in 16 of 20 cells.
  - On bonsai, counter, kitchen and truck it is 0.9754-1.0058; above 1 only in counter at K = 65,536 and
    kitchen at 1,024, 4,096 and 65,536.
  - On room it is 0.7603-0.9682: 0.8193 at K = 16,384 and 0.7603 at 65,536.
- **Test dMSE against E2's `lloyd_trace`:** 0.3280-0.5396 in every cell.
- **Test PSNR against E2's `gn_vq`:** higher in 16 of 20 cells, by -0.0044 to +0.0206 dB.
- **LPIPS against E2's `gn_vq`:** moves by -0.00018 to +0.00017. SSIM moves by -0.00006 to +0.00020.
- **Bytes against E2's `gn_vq`:** -0.095% to +0.036%.
- **The CV Spearman** is 0.86-1.00 on bonsai, counter, kitchen and truck and 0.25-0.68 on room. **Post hoc:**
  the one scene where the floor changed test fidelity the most is the one whose odd-view scores track the
  test views least across the grid.

### Reproduction of E2's `gn_vq` (Amendment 11 b): not applicable

The reproduction check applies only to a final codebook at `rho_cv = 0`, which would be E2's `gn_vq` run
again. `rho_cv` was above 0 in every cell, so **no `rho = 0` full-`M` row ran**, and all 20 statuses are
`not_applicable`. The CV rows at `rho = 0` use `M_even` and are not comparable with E2's rows.

E2c therefore has no direct check that its pipeline reproduces E2's rows on these scenes. What it has:
- the same inputs: E2's `M` (`m_source` `restored_cache`, cache key equal to E2's) and E2's warm starts;
- E2's K = 65,536 copy equals the run-5 cache on the four MipNeRF360 scenes;
- the same code path, which reproduced E2's rows `identical` in all 8 cells of E2b (section 11).

### GN-VQ iterations (results CSVs)

- **Final rows:** 20 iterations at K = 1,024 on every scene (the cap), 15-18 at 4,096, 11-13 at 16,384 and 9
  at 65,536.
- **All 160 rows:** 13-20 at K = 1,024, 13-19 at 4,096, 10-14 at 16,384 and 8-10 at 65,536.
- Time per GN-VQ row: 75.9-167.4 s.
- The clip held: on all 160 rows the quantizer range lies inside the warm start's.

### Validity and engineering checks

| Check | Result |
|---|---|
| CUDA smoke tests (`gn2c_selftest.json`) | pass: `sh_basis` 6.50e-06, toy check 2.87%, end-to-end `pass`, `linalg_scale` pass |
| Checkpoints | all 5 sha1s equal Amendment 7's pins, checked before any install (7.9 s) and in every job |
| Render parity, 5 scenes | max abs difference 0.0 |
| Full `M` | E2's cache on all 5 scenes (`m_source` `restored_cache`, key equal to E2's); `M_even` computed (8.0-16.8 s per pass); both finite |
| Warm starts | E2's own caches: `e2_work_cache` at K = 1,024-16,384 (and at 65,536 on truck), `e2_kmeans_cache` at 65,536 on the four MipNeRF360 scenes, where it equals the run-5 cache |
| Lifted check (10,000 splats) | 43 checks (8-10 per scene), all pass; sum excess / sum d_min at most 2.80e-08, worst excess / scale at most 5.25e-09, no splat over the tolerance |
| Rows | 160 (32 per scene); `writer_codes_equal` True and `valid` True on all 160; every final row's `rho` is its CV rows' argmin |
| Completeness | every meta's `missing_rows` empty; `gn2c_g2c.json` `missing` empty |
| Jobs | all 5 exit code 0; none skipped by the start cutoff |
| Batched linalg | no fallbacks in any job |
| Install | a restored wheel reused (168.5 s, no `gsplat_wheel_build_s`); `gsplat_commit` `7617468e2e8c` |

### Timings (`timings.json`, `gn2c_meta_<scene>.json`)

| Scene | Data factor | Download | GN pass, even views | Job (`timings.json`, queue) | Job (meta) |
|---|---|---|---|---|---|
| room | 2 | 458.2 | 15.1 | 5,281.0 | 5,265.2 |
| bonsai | 2 | 911.2 | 16.2 | 5,821.1 | 5,811.0 |
| kitchen | 2 | 434.9 | 16.8 | 5,266.1 | 5,246.4 |
| counter | 2 | 371.7 | 16.2 | 5,161.1 | 5,145.4 |
| truck | 1 | 36.9 | 8.0 | 4,290.5 | 4,283.8 |

Seconds. The queue timing is wall time at the queue's 15 s poll, so up to 15 s late. Session steps:
checkpoint sha1s 7.9 s, restore 41.1 s, install 168.5 s, smoke tests 15.6 s. Rows are timestamped
2026-09-26T17:57 to 21:45. The MipNeRF360 downloads took 371.7-911.2 s, against 53.5-89.3 s for the same
scenes in E2.

### What E2c settles, and what it does not

- **G2c passed, as pre-registered, on the five scenes no earlier decision had used,** with the floor
  selected in all 20 cells. The method is frozen as above (Amendment 11 b).
- **The floor keeps GN-VQ's wins and did no measurable harm** by G2c's bound. It helped fidelity clearly only
  on room, the one of these scenes whose GN-VQ generalized worst in E2 (Amendment 11 f).
- **The selection chose small `rho` here** (1e-3 to 1e-1). The extended grid's upper values were never
  selected, so on these scenes the method stays close to the full matrix.
- **Limits:** k-means seed 0 only, four points per curve, one session, and no direct reproduction check
  (above).
  - **Post hoc:** no seed spread has been measured for the differences from E2's `gn_vq`. For scale, E1
    measured GN-VQ's test PSNR moving by up to 0.0075 dB across k-means seeds 0-2 on bicycle (Amendment 7 e).
  - Three of the five BD-PSNRs against `gn_vq` are smaller than that in magnitude (bonsai, kitchen, truck);
    counter's (+0.0097 dB) and room's (+0.0141 dB) are larger.
- **All 11 scenes with pinned checkpoints have now informed a decision or a gate.** Any later held-out
  claim, E3's included, needs new scenes or checkpoints.

## 13. E3p: the pipeline on INRIA's 30k checkpoints of bicycle and train (`bench/gn-vq`, exploratory pilot) — no step ran out of memory; C3DGS did not build

**E3p is an exploratory engineering pilot and has no verdict** (Amendment 12 a, `aa67e21e`, written before any
E3p code). It ran the frozen `gn_vq_cvfloor` and its comparators at K = 65,536 on INRIA's 30k checkpoints of
bicycle and train, both development scenes, to measure what E3 will cost. Nothing below is a result about the
method: one K, one k-means seed, two development scenes, no pre-stated criterion. Every number comes from
`kaggle/gn_e3p/gn3p/`; items marked **post hoc** were read from the files after the fact.

**What ran:** every step on both scenes, with no step out of memory and no row missing. Bicycle's 6,131,954
splats peaked at 11.51 GB of allocated GPU memory (the final codebook's protocol-i evaluation); its GN-VQ runs
peaked at 8.49 GB. The chunked `direct_distance` was bit-identical to E0-E2c's form on the GPU. The C3DGS build
check failed before compiling anything: the venv could not be created (no `ensurepip`).

### Inputs and checks

| Check | bicycle | train |
|---|---|---|
| INRIA members (size and CRC32 against Amendment 12's pins) | fetched, all 3 match; `point_cloud.ply` SHA-1 `a05ba7756af3b3eed9e92d266af9ba025f84dc15` | fetched, all 3 match; `point_cloud.ply` SHA-1 `187b6095ffe3135c7769d73a9caefcd03a5273d8` |
| Splats (pinned count) / kept by the codec's square crop | 6,131,954 / 6,130,576 (1,378 cropped) | 1,026,508 / 1,026,169 (339 cropped) |
| Camera frame against `cameras.json` (stop condition) | pass: 194 of 194 cameras, largest differences 1.33e-15 (position), 3.33e-16 (rotation) | pass: 301 of 301, 1.78e-15, 3.33e-16 |
| Test split against INRIA's (reported) | equal, 25 test views | equal, 38 test views |
| Render parity | max abs difference 0.0 | 0.0 |
| `direct_distance_check` (the chunked form against E0-E2c's, on `cuda:0`, 787,432 splats) | identical, max abs difference 0.0 | identical, 0.0 |
| Lifted check (10,000 splats), 8 per scene | all pass; sum excess / sum d_min at most 3.72e-10 | all pass; at most 5.31e-10 |
| Rows | 11, `writer_codes_equal` True on all 10 codebooks | 11, the same |

CUDA smoke tests (`gn3p_selftest.json`): pass. Both jobs exited with code 0 and neither was skipped by the start
cutoff. The session: torch 2.10.0+cu128 (CUDA 12.8), driver 580.159.04, cuDNN 91002, 2x Tesla T4, the
restored gsplat wheel (install 167.8 s, no build).

### The uncompressed models under the two protocols (Amendment 12 a)

Protocol i is this project's harness (gsplat's own downscaled images, float renders clamped); protocol ii is
INRIA's (the dataset's own images at `cfg_args`'s resolution, renders quantized to 8 bits). The metric modules
are the harness's in both. The published PSNR is INRIA's (Kerbl et al., arXiv 2308.04079v1, Table 5 for
bicycle, Table 8 for train, row Ours-30k); INRIA's README says the released models were made with the release
codebase and differ from the paper's, so the comparison is a sanity check only.

| Scene | Splats | Protocol i: resolution, PSNR / SSIM / LPIPS | Protocol ii: resolution, PSNR / SSIM / LPIPS | ii minus i (dB) | Published PSNR | ii minus published (dB) |
|---|---|---|---|---|---|---|
| bicycle | 6,131,954 | 1236x822: 24.598 / 0.7358 / 0.2162 | 1237x822: 25.196 / 0.7604 / 0.2117 | +0.598 | 25.246 | -0.050 |
| train | 1,026,508 | 980x545: 21.294 / 0.7931 / 0.2180 | 980x545: 21.293 / 0.7926 / 0.2170 | -0.001 | 21.097 | +0.196 |

- On bicycle the protocols differ by 0.598 dB. They differ in the ground-truth images (gsplat resizes the
  full-resolution JPEGs itself, bicubic, to 1236x822; INRIA loads the dataset's own `images_4`, 1237x822), in
  the 8-bit quantization and in the principal point.
- On train both read the same full-resolution images, so only the quantization and the principal point
  differ, and the two protocols are 0.001 dB apart. **Post hoc:** this suggests the images carry most of
  bicycle's gap; how it splits between the resize and the extra pixel column is not measured.

### The compressed rows at K = 65,536 (exploratory)

| Scene | Config | PSNR ii | PSNR i | SSIM ii | LPIPS ii | Raw bytes | MB | MiB |
|---|---|---|---|---|---|---|---|---|
| bicycle | `upstream_l1` | 24.959 | 24.420 | 0.7484 | 0.2269 | 91,906,116 | 91.91 | 87.65 |
| bicycle | `lloyd_wopa_area` | 24.978 | 24.450 | 0.7476 | 0.2266 | 91,878,426 | 91.88 | 87.62 |
| bicycle | `gn_vq_cvfloor` | 25.109 | 24.543 | 0.7557 | 0.2192 | 91,986,055 | 91.99 | 87.72 |
| train | `upstream_l1` | 21.136 | 21.137 | 0.7859 | 0.2259 | 16,826,981 | 16.83 | 16.05 |
| train | `lloyd_wopa_area` | 21.209 | 21.210 | 0.7862 | 0.2251 | 16,823,682 | 16.82 | 16.04 |
| train | `gn_vq_cvfloor` | 21.252 | 21.253 | 0.7899 | 0.2203 | 16,896,483 | 16.90 | 16.11 |

| Scene | `gn_vq_cvfloor` minus | PSNR ii (dB) | PSNR i (dB) | SSIM ii | LPIPS ii | Raw bytes |
|---|---|---|---|---|---|---|
| bicycle | `lloyd_wopa_area` | +0.131 | +0.093 | +0.0081 | -0.0074 | +0.117% |
| bicycle | `upstream_l1` | +0.150 | +0.123 | +0.0073 | -0.0078 | +0.087% |
| train | `lloyd_wopa_area` | +0.043 | +0.043 | +0.0037 | -0.0048 | +0.433% |
| train | `upstream_l1` | +0.116 | +0.116 | +0.0039 | -0.0056 | +0.413% |

- These are single points at one K and one seed, with GN-VQ a little larger in bytes than both comparators; no
  size-matched or rate-distortion comparison exists here, and none is claimed.
- Against the uncompressed model, protocol ii: -0.087 dB (bicycle) and -0.041 dB (train).
- "MB" is 10^6 bytes and "MiB" 2^20, of the raw compressed directory.

### `rho_cv` and the cross-validation

| Scene | dMSE | `rho` = 0 | `rho` = 1e-3 | `rho` = 1e-2 | `rho` = 1e-1 | `rho` = 3e-1 | `rho` = 1 | `rho` = 3 |
|---|---|---|---|---|---|---|---|---|
| bicycle | odd train views (the score) | 1.2750e-04 | 1.2445e-04 | 1.1456e-04 | 9.0845e-05 | **8.2701e-05** | 8.3759e-05 | 9.4126e-05 |
| bicycle | test views | 1.4037e-04 | 1.3862e-04 | 1.3086e-04 | 1.1244e-04 | **1.0632e-04** | 1.1035e-04 | 1.2364e-04 |
| train | odd train views (the score) | 7.8035e-05 | 6.1820e-05 | 4.6419e-05 | **3.7600e-05** | 3.7917e-05 | 4.4750e-05 | 5.4317e-05 |
| train | test views | 5.5516e-05 | 5.3631e-05 | 4.3016e-05 | **3.5540e-05** | 3.7996e-05 | 4.4263e-05 | 5.3296e-05 |

- `rho_cv` is 3e-1 on bicycle and 1e-1 on train. On both scenes the CV codebooks' test-view dMSE is lowest at
  the same `rho` as the odd-view score.
- GN-VQ ran 14-17 iterations per CV run on bicycle (14 for the final codebook) and 8-9 on train (9), every run
  stopping at the relative-drop rule.

### Cost: time and memory

Seconds of wall time and the peak allocated GPU memory of each step, in GB (10^9 bytes; `meta["steps"]`):

| Step | bicycle: s | bicycle: peak GB | train: s | train: peak GB |
|---|---|---|---|---|
| INRIA fetch (3 members) | 141.2 | 0.00 | 28.7 | 0.00 |
| runner and model load | 182.6 | 1.56 | 56.5 | 0.34 |
| uncompressed, protocols i and ii | 19.7 | 4.40 | 16.7 | 1.72 |
| GN pass, even views | 15.3 | 7.99 | 9.0 | 1.52 |
| GN pass, all train views | 28.2 | 7.99 | 17.6 | 1.52 |
| PLAS sort | 947.0 | 8.27 | 91.4 | 1.44 |
| TorchPQ `upstream_l1` | 2,512.8 | 4.32 | 519.0 | 0.80 |
| `lloyd_wopa_area` (the warm start) | 3,557.0 | 7.63 | 686.0 | 3.15 |

- **`gn_vq_cvfloor` (7 CV codebooks and the final one, with their writes, dMSE, lifted checks and the final
  row's evaluation):** 11,857.7 s of wall time on bicycle (the 7 CV rows' steps 10,370.7 s, the final row's
  1,446.7 s) and 1,595.2 s on train.
  - GN-VQ itself: 1,328.5-1,591.0 s per run on bicycle, 11,287.0 s for all 8; 147.0-162.0 s per run on train.
  - Lifted checks: 25.7-26.1 s (bicycle), 26.1-26.3 s (train) each. Writes 17.4-18.4 s and 3.1-3.5 s.
- **Whole jobs:** bicycle 19,699.0 s (`timings_s.job`; 19,710.7 s in the queue), train 3,427.5 s (3,435.2 s).
  Dataset downloads 256.8 s and 351.7 s. Session steps: restore 1.7 s, install 167.8 s, smoke tests 15.2 s.
  Rows are timestamped 2026-09-27T21:11 to 2026-09-28T02:32.
- **Memory on bicycle:** the largest allocations were the final row's protocol-i evaluation (11.51 GB) and
  protocol-ii evaluation (11.21 GB); the GN-VQ runs peaked at 8.49 GB, the dMSE steps at 9.00 GB, the PLAS
  sort at 8.27 GB. The allocator's reserved memory reached 15.18 GB of the T4's 15.64 GB, and the job's host
  memory 16.2 GB (peak RSS). Train peaked at 3.30 GB (its GN-VQ runs).
- **`M`:** 2,943,337,920 bytes per metric on bicycle (480 per splat); the full `M`'s cache file took
  3,090,508,090 bytes. On train 492,723,840 and 517,363,172. One copy on the GPU in both jobs (`metric_store`).
- **Post hoc, against the pre-run estimate (HANDOFF, "E3p notebook"):** bicycle's job took 19,699.0 s, its
  256.8 s download included, against the estimated 13,105-17,028 s before downloads. GN-VQ took 11,287.0 s against 6,817-7,618 s (bicycle's runs
  took 14-17 iterations; E2c's runs at K = 65,536 took 8-10), and the PLAS sort 947.0 s against 423-509 s (it
  grew faster than the splat count: 10.4 times train's for 6.0 times the splats). The two clusterings fell
  inside their estimates.

### The C3DGS build check

`gn3p_c3dgs_build.json`: failed at the `venv` step, before any compilation. The clone of `KeKsBoTer/c3dgs`
(7.3 s) and the checkout of `2a234af55fbe8b90c8829c1436ce80088c4b622b` with its glm submodule (`673a963a`)
succeeded; `python -m venv --system-site-packages` then failed after 0.2 s because the session's Python
3.12.13 has no `ensurepip`. Nothing was installed, compiled or imported; `conda` was not on the path.

### Post hoc

- **Bicycle's `rho_cv` (3e-1) lies above E2b's grid ceiling (1e-1)** and above every `rho_cv` selected before
  it: E2b's 8 cells topped out at 1e-1 (the top of that grid) and E2c's 20 cells at 1e-1. This is the first
  selection above 1e-1, and it supports Amendment 12 b's keeping of the upper grid values.
- **Protocol i numbers are not comparable to published tables.** E0-E2c measured every row under protocol i.
  On bicycle protocol i reads 0.598 dB below protocol ii for the same model; E0-E2c's MipNeRF360 scenes were
  all resized by gsplat itself (data factor 4 or 2), so their PSNRs sit on protocol i's scale. The offset was
  measured on bicycle only (and is 0.001 dB on train, which is not resized); for other scenes it is not
  known. E0-E2c also used this project's MCMC checkpoints, not INRIA's.
- **A cost estimate for the frozen method at the four K of E2c on all 13 INRIA scenes (an estimate, not a
  measurement; `bench/gn/e3p_estimate.py`).** Each part is E3p's measured time per million splats, with the
  range over bicycle and train; GN-VQ at the three smaller K and the warm starts there are scaled by E2c's and
  E2's measured ratios to K = 65,536. Linear in the splat count, which the PLAS sort and the iteration counts
  above already contradict:

  | Part (per million splats unless noted) | Estimate |
  |---|---|
  | GN-VQ at K = 65,536, per run (E3p) | 143.2-259.5 s |
  | GN-VQ at 1,024-16,384 together, over K = 65,536 (E2c, 5 scenes) | 1.885-2.202 |
  | `lloyd_wopa_area` at K = 65,536 (E3p) | 580.1-668.3 s |
  | `lloyd_wopa_area` at 1,024-16,384 together, over K = 65,536 (E2, 11 scenes) | 0.308-0.816 |
  | a CV row's write and dMSE (E3p), 28 per scene | 4.9-7.8 s |
  | a final row's measurement (E3p), 4 per scene | 14.6-41.6 s |
  | the two GN passes (E3p) | 7.1-25.9 s |
  | the PLAS sort (E3p) | 89.1-154.4 s |
  | lifted checks, 8-11 per scene (E3p: 25.7-26.3 s each) | 205-289 s per scene |
  | **per scene, per million splats** | **4,356-8,425 s** |
  | bicycle (6.13M splats) | 26,916-51,954 s (7.5-14.4 h) |
  | train (1.03M splats) | 4,677-8,938 s |
  | **13 scenes (39,781,233 splats)** | **175,957-338,937 s (48.9-94.1 GPU-hours)** |
  | on two T4s, no schedule shorter than | 87,979-169,469 s (24.4-47.1 h) |

  That is at least 3-5 Kaggle sessions at the 9.5 h start cutoff, before downloads, comparators and session
  steps. Bicycle alone may not fit one session: the job resumes per row, so it can be split. The range's
  upper end uses bicycle's GN-VQ rate (more iterations) for every scene.

### What E3p settles, and what it does not

- **The pipeline runs at INRIA scale on a T4:** 6.13M splats, K = 65,536, the 7-`rho` cross-validation and
  the final codebook, with one GPU copy of `M` and the chunked `direct_distance`, and no step out of memory.
  The headroom is small: the allocator reserved 15.18 GB of 15.64 GB.
- **Protocol ii reads INRIA's models close to their published PSNR** (-0.050 dB on bicycle, +0.196 dB on
  train), as a sanity check of the loader, the camera frame and the protocol.
- **Nothing about the method is settled here.** GN-VQ's gains over the comparators above are single
  exploratory points on development scenes, at slightly larger sizes.
- **The C3DGS host is not built yet;** the venv route does not work on this image.
- **Time, not memory, is E3's constraint:** the estimate above puts the frozen method at 4 K on the 13 scenes
  at 48.9-94.1 GPU-hours.

## 14. E3q: the C3DGS host on INRIA's train model (`bench/gn-vq`, exploratory smoke test) — attempt 1 failed in cuSOLVER; attempt 2 ran both C3DGS runs

**E3q is an engineering smoke test of the C3DGS host and has no verdicts** (Amendment 13, `b1e8725b`, and its
note g, `0b11f7ab`, both written before the code they govern). It builds C3DGS (`KeKsBoTer/c3dgs` at `2a234af5`)
on Kaggle and runs its own `compress.py`, with its own vector quantization and defaults, on INRIA's 30k train
checkpoint, twice:
- without fine-tuning (`c3dgs_ft0`);
- with its 5,000-iteration quantization-aware fine-tuning (`c3dgs_ft5000`).

GN-VQ does not run here, and nothing below is a result about the method. Every number comes from
`kaggle/gn_e3q/attempt1/gn3q/` and `kaggle/gn_e3q/attempt2/gn3q/`, except C3DGS's published row (arXiv
2401.02436v2, Table 9) and E3p's rows (`kaggle/gn_e3p/gn3p/`). Items marked **post hoc** were read from the files
after the fact.

**What ran:**
- **Attempt 1** built C3DGS, but both runs failed in its covariance compression. cuSOLVER refused one batched
  `torch.linalg.eigh`.
- **Attempt 2** ran with `eigh` and `det` chunked in the wrapper (Amendment 13 g). Every step and all three rows
  succeeded, and no chunk was refused at 8,192.
- **Against the published row:** the fine-tuned run reads 21.843 dB and 13.267 MiB in C3DGS's own evaluation,
  against its published 21.863 dB and 13.249 MiB.
- **Two protocols:** under this project's protocol ii, both compressed models read 0.410-0.523 dB lower than
  C3DGS's own evaluation of the same run.

### Attempt 1 (2026-09-28, `kaggle/gn_e3q/attempt1/gn3q/`)

- **The build:** C3DGS built and imported (10 of 10 imports) in 204.9 s. The two CUDA extensions took 112.8 s and
  70.4 s, and `torch-scatter` came from a PyG wheel (2.2 s). No fallback was used, and the deviations are
  Amendment 13 b's six.
- **Both runs failed:** after 270.8 s (`c3dgs_ft0`) and 273.3 s (`c3dgs_ft5000`), in C3DGS's `utils/splats.py`,
  `extract_rot_scale`: `torch.linalg.eigh` on one float32 batch of 3x3 matrices, `CUSOLVER_STATUS_INVALID_VALUE`
  from `cusolverDnXsyevBatched_bufferSize`. Neither wrote a `.npz`.
- **The uncompressed row:** protocol ii read 21.293 dB, the same value as E3p's.

### Attempt 2: inputs and checks

| Check | Result |
|---|---|
| Session | torch 2.10.0+cu128 (CUDA 12.8), driver 580.159.04, Tesla T4; gsplat commit `b7125673`; the restored gsplat wheel (install 160.7 s) |
| INRIA members | E3p's attached copies, re-checked and reused (`present`); `cfg_args` matches E3p's pin, no mismatch |
| C3DGS build | ok, 204.3 s (extensions 113.5 s and 70.8 s, `torch-scatter` wheel 1.9 s), 10 of 10 imports, head `2a234af5`; no fallback; the six fixed README deviations |
| Camera frame / test split | pass / 38 test views, equal to `cameras.json`'s |
| Rows | `uncompressed`, `c3dgs_ft0`, `c3dgs_ft5000`, all `ok`; no failed or skipped step; the job exited 0 |

### The chunked linear algebra (Amendment 13 g)

Each run made one chunked `eigh` call and one chunked `det` call, each on 281,237 float32 3x3 matrices. No
backend refused a chunk: `fallbacks` is empty and the working batch stayed at 8,192. No other call passed through
the patch.

The report-only float64 CPU check used 4,096 sampled matrices per call:

| Run | `eigh`: largest eigenvalue difference (largest eigenvalue) | `eigh`: largest reconstruction residual | `det`: largest difference |
|---|---|---|---|
| `c3dgs_ft0` | 1.44e-06 (16.20) | 2.77e-06 | 2.20e-07 |
| `c3dgs_ft5000` | 2.17e-06 (38.99) | 1.09e-05 | 2.20e-07 |

**Post hoc:** the batch is the 4,096 Gaussian-codebook entries plus 277,141 splats kept with their own geometry.
That is 30.43% of the 910,601 splats left after C3DGS's pruning (below).

### The rows

C3DGS's evaluation is its own `render_and_eval`: float renders of the in-memory compressed model, on INRIA's test
split. Protocol ii is this project's (Amendment 12 a), run on the `.ply` that C3DGS's `npz2ply.py` decoded from the
`.npz`. Sizes are the `.npz`'s bytes; MiB is 2^20 bytes (C3DGS's own "MB"), MB is 10^6 bytes.

| Config | Splats | `.npz` bytes | MiB | MB | C3DGS: PSNR / SSIM / LPIPS | Protocol ii: PSNR / SSIM / LPIPS |
|---|---|---|---|---|---|---|
| `uncompressed` | 1,026,508 | - | - | - | - | 21.293 / 0.7926 / 0.2170 |
| `c3dgs_ft0` | 910,601 | 13,822,087 | 13.182 | 13.822 | 21.508 / 0.7900 / 0.2353 | 20.986 / 0.7738 / 0.2366 |
| `c3dgs_ft5000` | 910,601 | 13,911,175 | 13.267 | 13.911 | 21.843 / 0.8009 / 0.2261 | 21.434 / 0.7875 / 0.2273 |

- **Pruning:** C3DGS pruned 115,907 splats (11.29%), those with zero colour sensitivity (`prune_threshold` 0), in
  both runs.
- **Compression ratio:** the `.npz` files are 18.42 (`c3dgs_ft0`) and 18.30 (`c3dgs_ft5000`) times smaller than the
  30k `.ply`.
- **Fine-tuning's size cost:** it added 89,088 bytes (+0.64%).

**The published row, a sanity check only (Amendment 13 e).** C3DGS's Table 9 train row, with fine-tuning and in
its own protocol, is 21.863 dB / 0.798 / 0.226 / 13.249 MiB. `c3dgs_ft5000` in C3DGS's own evaluation differs from
it by:
- -0.020 dB PSNR;
- +0.0029 SSIM and +0.0001 LPIPS;
- +0.134% in size.

No criterion attaches to the comparison.

### The two protocols

| | C3DGS's evaluation (dB) | Protocol ii (dB) | Difference (dB) |
|---|---|---|---|
| `c3dgs_ft0` | 21.508 | 20.986 | +0.523 |
| `c3dgs_ft5000` | 21.843 | 21.434 | +0.410 |
| uncompressed: C3DGS's published "3D Gaussian Splatting" row vs this session | 21.770 (published) | 21.293 | +0.477 |

**Post hoc: what the files do and do not show.**
- **Not a constant offset.** On the compressed models, C3DGS's evaluation reads higher than protocol ii in both runs,
  but by amounts that differ by 0.113 dB.
- **The uncompressed row is not a same-session measurement.** Its C3DGS-side number is a published value from
  another session. E3q never ran C3DGS's evaluation on the uncompressed model.
- **What the gap is compatible with.** A protocol offset that is present with and without compression is
  compatible with these numbers, but they do not show one.
- **What the gap could come from, which these files cannot separate:**
  - the rasterizer: INRIA's, in C3DGS, against gsplat's;
  - the metric code;
  - the 8-bit quantization of protocol ii's renders;
  - for the compressed rows, the in-memory model against its `.npz` round trip.
- **The 8-bit step is small here.** On this checkpoint E3p measured this project's two protocols 0.001 dB apart
  (section 13), and the 8-bit step is one of their differences.
- **Correction to Amendment 13 d's caveat, from C3DGS's code (read, not run).** Amendment 13 d says the `.ply`
  lacks C3DGS's render-time fake quantization. But `load_npz` restores `xyz` from its stored half-precision values
  and opacity from its int8 codes, and `save_ply` writes those values. So the decoded `.ply` carries the stored
  quantized values. At most, it lacks a second application of the quantizers at render time.

### Time and memory (attempt 2)

| Step | Seconds | Peak allocated GPU memory (GB) |
|---|---|---|
| dataset download | 352.0 | - |
| C3DGS build | 204.3 | - |
| `c3dgs_ft0` (wall time in the wrapper) | 351.6: sensitivity 16.0, clustering 257.7, encode 1.7 | 4.55 (reserved 4.81) |
| `c3dgs_ft5000` (wall time in the wrapper) | 666.4: sensitivity 16.6, clustering 257.1, fine-tuning 317.9, encode 1.7 | 4.55 (reserved 4.96) |
| `npz2ply.py` | 11.9 / 11.8 | - |
| harness runner | 42.5 | 0.34 |
| protocol ii: uncompressed / `c3dgs_ft0` / `c3dgs_ft5000` | 8.4 / 7.9 / 8.1 | 1.65 / 1.87 / 1.87 |

- **What the rest of each wall time is:** mainly loading and C3DGS's own evaluation; its 38 test renders took 1:05
  and 1:03 by the runs' progress-bar tails.
- **The chunked calls themselves:** `eigh` took 0.142 s and 0.053 s, `det` 1.067 s and 0.018 s.
- **The whole job:** 1,676.4 s by its own clock, 1,695.0 s in the queue. Restore took 20.1 s and install 160.7 s.
  Rows are timestamped 2026-09-28T20:08:17 to 20:08:33.

### Post hoc

- **Fine-tuning** raises protocol ii by 0.448 dB, from 20.986 to 21.434 dB. C3DGS's own evaluation rises by 0.335
  dB.
  - Without fine-tuning, the compressed model reads 0.308 dB below the uncompressed one under protocol ii; with
    it, 0.141 dB above.
  - The fine-tuning is 5,000 more iterations of training on the train views, so this is not a like-for-like
    comparison with the uncompressed checkpoint.
- **Context, not a comparison.** E3p ran gsplat's `PngCompression` on the same checkpoint, under protocol ii
  (section 13): `gn_vq_cvfloor` read 21.252 dB at 16,896,483 bytes, and `lloyd_wopa_area` 21.209 dB at 16,823,682
  bytes. These rows are not comparable with C3DGS's, because the two codecs differ:
  - in what they quantize and prune;
  - in their entropy coding;
  - in what is counted: a directory of PNGs and metadata, against one `.npz`.

### What E3q settles, and what it does not

- **C3DGS runs on Kaggle's T4 image** under torch 2.10.0+cu128. That takes the session's environment instead of the
  README's conda one, and the chunked `eigh` and `det`. Both are recorded deviations, and the source is unedited.
- **Its own evaluation reproduces its published train row** to within 0.020 dB in PSNR and 0.134% in size, a
  sanity check of the host.
- **A C3DGS run is cheap on train:** 351.6 s without fine-tuning and 666.4 s with it, at 4.55 GB peak.
- **Not settled:**
  - what makes up the 0.410-0.523 dB gap between the two protocols;
  - C3DGS on any other scene;
  - any codebook size other than 4,096;
  - how many splats keep their own colour, which the files do not record.

  Nothing about GN-VQ inside C3DGS is settled either.

## 15. E3r: the C3DGS host pilot on train and bicycle (exploratory) — every step ran; the colour-threshold knob spans 2.49x in bytes, K 1.02x

**E3r is an engineering pilot of the C3DGS host and has no verdicts** (Amendment 14 a, `693a6a4b`, written before any
E3r code). Three notes govern it, each written before any E3r run:
- **f** (`a850c4ea`): every run is seeded with 0, as C3DGS's own `safe_state` seeds;
- **g** (`b06f9293`): a memory check restricts every C3DGS step to train, so bicycle measures only its 16 x 16 GN
  passes;
- **h** (`e1e0309e`): a report-only count of pruned splats with zero trace.

E3r measures what the C3DGS arm's pre-registration needs:
- C3DGS's rate range under two knobs;
- the share of the metric the colour-quantized splats carry;
- whether GN-VQ with the floored 16 x 16 metric runs inside C3DGS's own run, and what it costs.

Nothing below is a result about the method. Every number comes from `kaggle/gn_e3r/gn3r/`, except where another
committed file is named. Items marked **post hoc** were read from the files after the fact.

**What ran:**
- **Both jobs completed** and exited with code 0; neither was skipped by the start cutoff. Train wrote all 18 rows
  with status `ok`, and bicycle its one `uncompressed` row.
- **Nothing failed:** no failed, skipped or missing step or row on either scene.
- **No retry:** all 10 C3DGS runs ran with `--data_device cuda`, and none was retried on the CPU.
- **The C3DGS arm's pieces all ran on train:** the probe run, the 16 x 16 GN passes, the cross-validation, both
  injected runs (with and without fine-tuning), the other K and the four other thresholds.

### Inputs and checks

| Check | bicycle | train |
|---|---|---|
| Session | torch 2.10.0+cu128 (CUDA 12.8), driver 580.159.04, cuDNN 91002, Python 3.12.13, 2x Tesla T4; gsplat commit `b27e1421`, the restored wheel (install 149.9 s) | the same session |
| INRIA members | E3p's attached copies (`present`), all 3 matching the pins in size and CRC32; `point_cloud.ply` SHA-1 `a05ba775`, E3p's | the same; SHA-1 `187b6095`, E3p's |
| `cfg_args` against E3p's pin | no mismatch | no mismatch |
| Camera frame against `cameras.json` | pass: 194 of 194, largest differences 1.33e-15 (position), 3.33e-16 (rotation) | pass: 301 of 301, 1.78e-15, 3.33e-16 |
| Test split against `cameras.json` | equal, 25 test views | equal, 38 test views |
| Uncompressed model, protocol ii (PSNR / SSIM / LPIPS) | 25.196 / 0.7604 / 0.2117 at 1237x822 | 21.293 / 0.7926 / 0.2170 at 980x545 |

- **The uncompressed rows equal E3p's** (`kaggle/gn_e3p/gn3p/`) in every digit the CSVs hold, on both scenes.
- **The C3DGS build** (`gn3r_c3dgs_build.json`): ok in 198.0 s, head `2a234af5` with glm `673a963a`, 10 of 10 imports.
  The two extensions took 110.2 s and 69.1 s, and `torch-scatter` came from a PyG wheel (2.0 s). No fallback was used,
  and the deviations are Amendment 13 b's six.
- **The chunked linear algebra** (Amendment 13 g): every C3DGS run made one chunked `eigh` and one chunked `det` call,
  each on 281,237 float32 3x3 matrices. No chunk was refused, `fallbacks` is empty, and the batch stayed at 8,192. The
  report-only float64 check on 4,096 sampled matrices gave:
  - `eigh`: largest eigenvalue differences from 6.74e-06 to 1.60e-04, against largest eigenvalues of 39.74 to 1683.51;
  - `det`: 2.20e-07 in every run.

### C3DGS's baseline on train

C3DGS's evaluation is its own `render_and_eval`. Protocol ii is this project's (Amendment 12 a), on the `.ply` that
`npz2ply.py` decoded. Sizes are the `.npz`'s bytes; MiB is 2^20 bytes (C3DGS's own "MB"), and MB is 10^6 bytes. The
threshold is `color_importance_include` = 0.6e-6 x 3^j (Amendment 14 c.ii). None of these runs fine-tunes.

| Config | K | Threshold (j) | Pruned / kept / quantized | `.npz` bytes | MiB | MB | C3DGS: PSNR / SSIM / LPIPS | Protocol ii: PSNR / SSIM / LPIPS |
|---|---|---|---|---|---|---|---|---|
| `c3dgs_k1024` | 1,024 | 6e-7 (0) | 115,907 / 107,525 / 803,076 | 13,734,235 | 13.098 | 13.734 | 21.481 / 0.7891 / 0.2363 | 20.971 / 0.7730 / 0.2377 |
| `c3dgs_k4096` (the probe run) | 4,096 | 6e-7 (0) | 115,907 / 107,525 / 803,076 | 13,877,480 | 13.235 | 13.877 | 21.515 / 0.7908 / 0.2346 | 21.003 / 0.7746 / 0.2359 |
| `c3dgs_k16384` | 16,384 | 6e-7 (0) | 115,907 / 107,525 / 803,076 | 13,970,296 | 13.323 | 13.970 | 21.527 / 0.7914 / 0.2339 | 21.017 / 0.7753 / 0.2352 |
| `c3dgs_k65536` | 65,536 | 6e-7 (0) | 115,907 / 107,525 / 803,076 | 14,057,632 | 13.406 | 14.058 | 21.534 / 0.7917 / 0.2337 | 21.024 / 0.7756 / 0.2350 |
| `c3dgs_k4096_j-2` | 4,096 | 6.67e-8 (-2) | 115,907 / 474,552 / 436,049 | 26,349,152 | 25.129 | 26.349 | 21.698 / 0.8020 / 0.2221 | 21.205 / 0.7866 / 0.2233 |
| `c3dgs_k4096_j-1` | 4,096 | 2e-7 (-1) | 115,907 / 274,436 / 636,165 | 19,545,287 | 18.640 | 19.545 | 21.652 / 0.7990 / 0.2256 | 21.149 / 0.7833 / 0.2268 |
| `c3dgs_k4096_j+1` | 4,096 | 1.8e-6 (+1) | 115,907 / 31,950 / 878,651 | 11,328,952 | 10.804 | 11.329 | 21.336 / 0.7817 / 0.2445 | 20.845 / 0.7661 / 0.2457 |
| `c3dgs_k4096_j+2` | 4,096 | 5.4e-6 (+2) | 115,907 / 9,058 / 901,543 | 10,566,436 | 10.077 | 10.566 | 21.204 / 0.7769 / 0.2498 | 20.733 / 0.7616 / 0.2508 |

**The two knobs** (`gn3r_summary.json`, `knob_K` and `knob_threshold`; the probe run is a point of both):

| Knob | Points | `.npz` bytes | Max / min | Protocol ii PSNR (dB) | C3DGS's PSNR (dB) |
|---|---|---|---|---|---|
| K, 1,024-65,536 | 4 | 13,734,235-14,057,632 | 1.024 | 20.971-21.024 | 21.481-21.534 |
| threshold, j = -2 to +2 | 5 | 10,566,436-26,349,152 | 2.494 | 20.733-21.205 | 21.204-21.698 |

- **Both knobs are monotone:** bytes and both PSNRs rise together, with K and as the threshold falls.
- **The threshold moves the rate by moving splats between the codebook and their own colours:** from 9,058 splats
  keeping their own colour at j = +2 to 474,552 at j = -2. Pruning is the same 115,907 splats in every run.
- **C3DGS's clustering time per K** (`times.json`): 159.6 s at K = 1,024, 257.7 s at 4,096, 647.4 s at 16,384 and
  2,241.2 s at 65,536. The four other thresholds took 255.0-256.6 s at K = 4,096.
  - **Post hoc:** that is 0.62, 2.51 and 8.70 times the K = 4,096 time for K 4 times smaller, 4 and 16 times larger.
- **No criterion attaches to these ranges** (Amendment 14 c.ii). The arm's pre-registration chooses the knob.

### The colour-quantized splats

In the probe run, C3DGS pruned 115,907 of train's 1,026,508 splats. Of the rest, 107,525 kept their own colour and
803,076 (78.23% of the checkpoint) were colour-quantized. Under the full-train-view 16 x 16 metric, those 803,076
splats carry a share of 0.21251187 of the checkpoint's total `tr(M_i)`.

| Metric | Total trace | Trace of the quantized splats | Share |
|---|---|---|---|
| 16 x 16 (bands 0-3) | 19,517,109.47 | 4,147,617.40 | 0.2125118685 |
| 15 x 15 (bands 1-3, the frozen metric) | 18,297,289.98 | 3,888,391.28 | 0.2125118686 |

- **Why they agree.** Per band, the squared real SH basis values sum to `(2l + 1) / 4 pi` in any direction (the
  addition theorem). So `tr(M16_i) = (16 / 15) tr(M15_i)` for every splat, and a ratio of traces is the same under
  both metrics. This was known before any data (HANDOFF, E3r decisions); the pair is a check.
- **Measured:** the two shares differ by 4.4e-11. The total traces' ratio is 16/15 times (1 + 8.0e-9), and the
  quantized splats' 16/15 times (1 + 7.8e-9), from the float32 sums.

### The pruned-splat trace count (Amendment 14 h)

`pruned_trace_check` on train, `ok`, with the probe run's prune mask against `tr(M16_i) == 0` exactly on the stored
float32 trace:

| `n_splats` | `n_pruned` | `n_pruned_tr0` | `n_tr0_all` |
|---|---|---|---|
| 1,026,508 | 115,907 | 102,280 | 102,318 |

- **Pruned by C3DGS, zero trace in gsplat's GN pass:** 102,280 of the 115,907 pruned splats (88.24%).
- **Pruned by C3DGS, nonzero trace:** 13,627.
- **Not pruned, zero trace:** 38 (`n_tr0_all - n_pruned_tr0`).
- **What limits the count** (the note's own two limits):
  - C3DGS's sensitivity pass renders its int8-fake-quantized opacity and scales, not the stored checkpoint that
    gsplat's pass renders;
  - gsplat's per-view weight is a 16-probe Hutchinson estimate, which could in principle vanish without every weight
    being zero.
- **The trace share of the 13,627 is not recoverable from the bundle:** the metric cache (`/tmp/gn3r_cache`) was not
  bundled, by design.
- Bicycle's check is `not_applicable`: it ran no C3DGS step.

### GN-VQ inside C3DGS (train, K = 4,096, the default threshold)

**The cross-validation** (Amendment 14 b): GN-VQ on the 803,076 probe-run splats with the even-view 16 x 16 metric
(132 views) floored at each `rho`, from the probe run's codebook, scored by the clamped dMSE of gsplat's renders on the
131 odd-indexed train views.

| dMSE, odd train views | `rho` = 0 | `rho` = 1e-3 | `rho` = 1e-2 | `rho` = 1e-1 | `rho` = 3e-1 | `rho` = 1 | `rho` = 3 |
|---|---|---|---|---|---|---|---|
| clamped (the score) | 1.0929e-04 | 1.0739e-04 | **1.0418e-04** | 1.0543e-04 | 1.1405e-04 | 1.3722e-04 | 1.7541e-04 |
| unclamped | 1.1198e-04 | 1.0988e-04 | 1.0649e-04 | 1.0773e-04 | 1.1652e-04 | 1.4025e-04 | 1.7946e-04 |

- **`rho_cv` is 1e-2,** ahead of 1e-1 by 1.20% of its score.
- **Context, not like-for-like:** E3p's train selection was 1e-1 (section 13), with the 15 x 15 metric, K = 65,536
  and a `lloyd_wopa_area` warm start.

**Iterations.** All 9 GN-VQ runs (the 7 CV runs and both injected runs) ran 20 iterations and stopped at
`max_iters`, not at the 1e-3 relative-drop rule:
- **The last relative drops** were 1.50e-3 to 2.93e-3 in the CV runs, and 2.52e-3 and 2.17e-3 in the two injected
  runs. The objective was still falling when the runs stopped.
- **The first iteration** cut the floored objective by 9.0% (`rho` = 3) to 56.7% (`rho` = 0). At `rho_cv` it cut
  it by 55.3% (1.9203e-04 to 8.5822e-05), and 20 iterations reached 6.5602e-05. So C3DGS's codebook starts far from
  the GN optimum.
- **Context, not like-for-like** (other metrics, warm starts, splat counts and K):
  - E3p's train runs at K = 65,536 took 8-9 iterations, all stopping at the relative-drop rule (section 13);
  - E2c at K = 4,096 took 13-19 iterations in its CV runs and 15-18 in its final runs, all stopping at the rule;
  - E2c at K = 1,024: all 5 final runs stopped at 20 (`kaggle/gn_e2c/gn2c/`).

**The injected runs** (`gnvq_k4096`, `gnvq_k4096_ft5000`):

| | `gnvq_k4096` | `gnvq_k4096_ft5000` |
|---|---|---|
| Quantized set against the probe's | same set (0 only in the probe, 0 only injected); quantizer input bit-identical (`features_equal`) | the same |
| Injection (GN-VQ itself) | 101.3 s (98.0 s) | 101.5 s (98.0 s) |
| Floored objective: C3DGS's own codebook, then GN-VQ's before and after the table quantizer | 1.9241e-04, 6.7383e-05, 6.7852e-05 | 1.9210e-04, 6.7261e-05, 6.7712e-05 |
| Labels changed by the final quantized assignment | 8.69% | 8.60% |
| Lifted check, 10,000 splats (Amendment 3, criterion v2) | pass: sum excess / sum d_min 3.02e-18, same index 1.0 | pass: 8.31e-19, 1.0 |

- **The metric on the device:** 436,873,344 bytes, one copy for the 803,076 quantized splats (544 bytes each).
- **The quantizer at injection** is C3DGS's own at its colour VQ, the same in all 10 runs:
  - DC: scale 0.054016, zero point -81;
  - AC: scale 0.0068831, zero point -4.

  Without fine-tuning, the scales C3DGS writes are the same.
- **The calibration** (report only; `rho_cv`'s CV codebook, the even train views):
  - `P` = 6.1406e-05 against the measured unclamped dMSE of 8.7605e-05 (clamped 8.5471e-05), a ratio of 0.701;
  - **post hoc:** inside the 0.5-2x band that E0 reported as calibrated.

### The injected row against the probe run: an engineering number, not a comparison

| `gnvq_k4096` minus `c3dgs_k4096` | Protocol ii | C3DGS's evaluation |
|---|---|---|
| PSNR (dB) | +0.1268 | +0.1185 |
| SSIM | +0.0075 | +0.0070 |
| LPIPS | -0.0082 | -0.0080 |
| `.npz` bytes | +206,079 (+1.485%) | |

**Amendment 14 a makes this an engineering number, not a comparison. And the files show it cannot be read as
GN-VQ's effect.** The two runs differ in more than the colour codebook:
- **The geometry differs.** The geometry SHA-1s differ: `8f72f4ea` (probe) against `f8641bfb` (`gnvq_k4096`); the
  fine-tuned injected run has `009deebd`. All 10 runs' SHA-1s differ from each other.
  - The SHA-1 covers C3DGS's geometry indices, rotations and scales (`kaggle/e3r_hooks.py:150-160`). It is taken as
    C3DGS's covariance compression returns, before any fine-tuning (C3DGS `compress.py:178-188` against `:207-221`).
- **C3DGS's own colour codebook, the warm start, differs, from a bit-identical input.** Its DC range:

  | Run | DC range of C3DGS's colour codebook |
  |---|---|
  | `c3dgs_k4096` (probe; its record, via the CV reports) | [-1.823148, 4.900445] |
  | `gnvq_k4096` | [-1.822846, 4.901223] |
  | `gnvq_k4096_ft5000` | [-1.823155, 4.900428] |

  Its floored objective under the same metric also differs between the two injected runs (table above). Nothing but
  C3DGS's own code has computed anything by that point.

**Why: not the injection, but nondeterminism on the GPU.** Read from the code (this repository's hooks, wrapper and
`bench/gn/`; C3DGS's source at `2a234af5`), not run:
- **C3DGS's VQ draws from three global streams:** `kaiming_uniform_` (CPU, `compression/vq.py:27`), `rand_like` on the
  device codebook (CUDA, `:35`) and `torch.randint` (CPU, `:98`).
- **Between the colour VQ's return (`:116`) and the geometry VQ (`:210`), nothing draws from a global stream:**
  - C3DGS itself draws nothing there (`:187-192`, `:200-206`).
  - The hooks run C3DGS's own `vq_features` first (`kaggle/e3r_hooks.py:137`), then only read state.
  - The injection (`:195-239`) calls no global generator. Every random call under `bench/gn/` passes its own
    generator, and the lifted check draws from a private seeded one (`bench/gn/diagnostics.py:442-443`).
  - The wrapper seeds after installing the hooks (`kaggle/e3q_c3dgs_run.py:227-243`). Its float64 check draws from a
    private generator (`:165-166`), after the geometry VQ.
- **The three K = 4,096 default-threshold runs draw the same number of values:** the same 803,076 colour splats at
  K = 4,096, and a geometry batch of 281,237 in each. The other runs change K or the quantized set, so their draws
  differ.
- **The two injected runs execute identical code up to the point the SHA-1 is taken** (fine-tuning comes after it,
  `compress.py:178-188` against `:207-221`) **and still differ** (`f8641bfb` against `009deebd`). A draw on the inject
  path would have shifted both alike.

**What the files cannot separate:** `torch_scatter`'s atomic sums in C3DGS's codebook update (`vq.py:40-52`), or the
atomics in its sensitivity backward pass, which feeds the importance weights. The importance values are not recorded.

**Consequences:**
- **Amendment 14 f's pairing does not hold on the GPU.** Seeding pairs the random streams, but not the results.
- **The seeded baseline's run-to-run spread is unmeasured.** E3r ran each configuration once.
- **Context only** (another session, unseeded, E3q attempt 2's `c3dgs_ft0`, `kaggle/gn_e3q/attempt2/gn3q/`): the probe
  run is 55,393 bytes larger (+0.40%) and reads +0.018 dB in protocol ii and +0.007 dB in C3DGS's evaluation.

### Fine-tuning (train)

`gnvq_k4096_ft5000` is the injected run followed by C3DGS's 5,000 fine-tuning iterations (314.2 s).
- **The labels survived:** C3DGS's colour indices just before it writes equal the injected ones (0 changed).
- **The table moved:** the codebook rows changed by up to 1.0272 and the kept rows by up to 1.1345.
- **C3DGS's colour quantizers moved** between its colour VQ and the write:
  - DC: scale 0.054016 to 0.037292, zero point -81 to -60;
  - AC: scale 0.0068831 to 0.0088149, zero point -4 to -25.
- **The row:** 13,953,735 bytes (13.307 MiB, 13.954 MB); C3DGS's evaluation 21.718 / 0.8024 / 0.2233; protocol ii
  21.326 / 0.7868 / 0.2243.
- **Post hoc, context only, not comparisons:**
  - against the injected run without fine-tuning, +0.195 dB in protocol ii at 129,824 fewer bytes. Fine-tuning is
    5,000 more training iterations, and the two runs also differ as above;
  - E3q's unseeded fine-tuned baseline (another session): 13,911,175 bytes and 21.434 dB in protocol ii.

### Time and memory

Seconds of wall time and the peak allocated GPU memory of each step, in GB (10^9 bytes; `meta["steps"]`):

| Step | bicycle: s | bicycle: peak GB | train: s | train: peak GB |
|---|---|---|---|---|
| INRIA members (re-checked) | 5.0 | 0.00 | 2.9 | 0.00 |
| dataset download | 290.9 | 0.00 | 219.9 | 0.00 |
| runner | 208.0 | 1.56 | 39.9, and 6.2 for protocol ii | 0.34, 0.56 |
| uncompressed, protocol ii | 10.1 | 4.10 | 8.1 | 1.65 |
| GN pass 16 x 16, all train views | 28.6 | 8.41 | 18.2 | 1.65 |
| GN pass 16 x 16, even views | 16.2 | 8.41 | 9.3 | 1.64 |
| the two GN cache writes | 3.2 and 17.2 | - | 0.5 and 0.5 | - |
| CV: GN-VQ, 7 runs | - | - | 98.3-98.9 each, 689.0 in all | 2.20-2.24 |
| CV: dMSE, 7 rows | - | - | 3.8 each | 1.22-1.27 |
| calibration | - | - | 4.5 | 2.35 |
| per decoded row: `npz2ply.py` / protocol ii | - | - | 11.5-11.9 / 7.7-7.8 | - / 1.87 |

The C3DGS runs (train; wall time in the wrapper, C3DGS's `times.json` parts, peak allocated GPU memory):

| Run | Wall s | Sensitivity | Clustering | Fine-tuning | Encode | Peak GB |
|---|---|---|---|---|---|---|
| `c3dgs_k1024` | 244.5 | 16.8 | 159.6 | - | 1.5 | 4.71 |
| `c3dgs_k4096` | 346.0 | 15.8 | 257.7 | - | 1.6 | 4.71 |
| `c3dgs_k16384` | 734.6 | 16.7 | 647.4 | - | 1.6 | 4.72 |
| `c3dgs_k65536` | 2,327.6 | 16.6 | 2,241.2 | - | 1.6 | 4.74 |
| `c3dgs_k4096_j-2` / `j-1` / `j+1` / `j+2` | 342.4 / 342.2 / 341.8 / 343.1 | 16.5-16.6 | 255.0-256.6 | - | 1.3-2.5 | 4.71 |
| `gnvq_k4096` | 444.0 | 16.4 | 358.0 | - | 1.6 | 4.71 |
| `gnvq_k4096_ft5000` | 757.8 | 16.6 | 357.6 | 314.2 | 1.6 | 4.71 |

- **The injection sits inside C3DGS's clustering:** the injected runs' clustering took 358.0 s and 357.6 s, against
  the probe's 257.7 s.
- **C3DGS's peak** was 4.71-4.74 GB allocated in every run, and 5.38 GB reserved.
  - **Post hoc:** E3q measured 4.55 GB for the unhooked run; that run was also unseeded and in another session; the
    files do not attribute the difference.
- **Bicycle's GN passes against the memory check** (`kaggle/gn_e3r_memory/e3r_memory.json`, Amendment 14 g):
  - the full-view pass peaked at 8,411,909,632 bytes against the predicted 8,411,293,256 (+616,376 bytes);
  - the even-view pass peaked at 8,409,951,744;
  - the allocator reserved 8.91 GB;
  - the metric is 3,335,782,976 bytes (544 per splat), as predicted.
- **Post hoc, train's GN pass against the memory check:** 1.65 GB against a predicted 1.41 GB. The check scaled
  bicycle's measured peak by the splat count, and train's fixed costs do not scale.
- **Post hoc, splats with zero trace:** 694,162 of bicycle's 6,131,954 splats (11.32%) have zero trace over all 169
  train views (762,896 over the 85 even ones), and 102,318 of train's 1,026,508 (9.97%) over its 263 (`gn.full`,
  `splats_zero_trace`). This does not contradict Amendment 14 g's count that 6,131,774 of bicycle's splats (and all
  1,026,508 of train's) touch a tile in some train view: that count is of tile instances, and touching a tile is not
  a non-zero blending weight, which is what the trace counts.

**The jobs against Amendment 14 g's estimate** (`bench/gn/e3r_estimate.py`, `estimate_g`):
- **Train:** 7,483.6 s by its own clock (7,500.3 s in the queue), inside the estimated 5,362-8,309 s.
- **Setup:** restore, install and build took 396.0 s against 385 s. With the train job, that is 7,896.3 s (2.2 h),
  inside the session estimate of 5,747-8,694 s.
- **Bicycle:** 594.7 s (600.0 s in the queue), above the estimated 492-498 s. The estimate includes the download, as
  E3p's 256.8 s. The excess:
  - the download took 290.9 s, 34.1 s more than E3p's;
  - the runner took 208.0 s against E3p's 182.6 s;
  - steps the estimate does not count: the two cache writes (20.4 s) and the member re-check (5.0 s);
  - 15.4 s of the job outside its steps.

  Protocol ii (10.1 s against 9.5 s) and the GN passes (44.8 s against 43.4-49.2 s) were as estimated.
- The rows are timestamped 2026-09-30T12:15:00 (bicycle) and 12:16:43 to 14:11:04 (train).

### What E3r settles, and what it does not

- **The colour threshold is the knob with rate range:** 2.49x in `.npz` bytes on train, against 1.02x for K.
  Both are monotone in bytes and PSNR.
- **The host runs end to end with GN-VQ injected,** with and without fine-tuning:
  - C3DGS's own `vq_features` runs first, and the quantized set equals the probe's;
  - the lifted check passes;
  - the labels survive fine-tuning;
  - no step ran out of memory.
- **The 16 x 16 GN pass at 6.13M splats is measured:** 8.41 GB, within 616,376 bytes of Amendment 14 g's prediction.
- **Not settled:**
  - GN-VQ's effect in this host: the injected row differs from the probe in geometry and warm start as well;
  - the seeded baseline's run-to-run spread;
  - GN-VQ's convergence from C3DGS's warm start: all 9 runs stopped at the 20-iteration cap;
  - C3DGS on any scene larger than train, bicycle included;
  - how the 13,627 pruned splats with a nonzero trace split.
- **What the arm's pre-registration must settle** (listed, not decided):
  - the rate-distortion knob, and its grid;
  - how to handle GPU nondeterminism: repeat runs to measure the spread, or a geometry shared between the baseline and
    GN-VQ;
  - GN-VQ's warm start and its iteration cap;
  - C3DGS's fine-tuning as a secondary.

## 16. E4p: the C3DGS fork pilot on train (exploratory, no verdict) — the fork held; D1 is +0.0007 dB, D2 -0.0403 dB, and OGC uses all 4,096 codewords

**E4p is a pilot on train, a development scene, and has no verdict** (Amendment 15 f, `573142ac`, with note i,
`85b43cff`, and note ii, `fcd1914f`, all written before any E4p code). It runs E4's rows, measurements and fine-tuning
in one forked C3DGS process, three times (seeds 0, 1 and 2), and OGC's own code in a second job. Nothing below is a
result about the method. Every number comes from `kaggle/gn_e4p/gn4p/` (`60c4839b`), except where another committed
file is named. Items marked **post hoc** were read from the files after the fact; Amendment 15 and its notes did not
plan them.

**What ran:**
- **Both jobs completed** and exited with code 0; neither was skipped by the start cutoff. The fork job wrote 29 rows,
  all `ok`: `uncompressed`, the `probe` and 27 fork rows (9 per process).
- **Nothing failed:** no failed, skipped or missing step or row in either job, and no deviation.
- **No retry:** each process ran once (attempt 0) with `--data_device cuda`; none ran out of memory or lost a row.
- **One flag to read correctly:** the probe's evaluation run is recorded with `ok` false and return code 0. That flag
  needs C3DGS's own `.npz` and `results.json` in the run's output (`kaggle/e3q_c3dgs.py:247`), and an evaluation-only
  run writes neither. Its measurements come from the wrapper's record, whose status is `ok`.

### Inputs and checks

| Check | train |
|---|---|
| Session | torch 2.10.0+cu128 (CUDA 12.8), driver 580.178.04, cuDNN 91002, Python 3.12.13, 2x Tesla T4; gsplat commit `24950320`, the restored wheel (install 165.9 s) |
| INRIA members | E3p's attached copies (`present`), all 3 matching the pins in size and CRC32; `point_cloud.ply` SHA-1 `187b6095`, E3p's |
| `cfg_args` against E3p's pin | no mismatch |
| Camera frame against `cameras.json` | pass: 301 of 301, largest differences 1.78e-15 (position), 3.33e-16 (rotation) |
| Test split against `cameras.json` | equal, 38 test views |
| Uncompressed model, protocol ii (PSNR / SSIM / LPIPS) | 21.293 / 0.7926 / 0.2170 at 980x545. E3p's and E3r's rows, equal to each other, differ from it by 5.0e-7 dB in PSNR and 1.8e-8 in SSIM and LPIPS, so not in every digit the CSVs hold |
| C3DGS build (`gn4p_c3dgs_build.json`) | ok, head `2a234af5`; 192.3 s of builds, 210.3 s in all; Amendment 13 b's six deviations |
| OGC clone | HEAD `49ccae72` in both jobs (`/tmp/ogc_fork`, `/tmp/ogc_ogc`) |

### The fork

**Every check held.** In each of the three processes, at the save of each of the six primary rows (rows 1-5 and 2b), the
keep mask and quantized set, the labels and the geometry SHA-1 matched (18 of 18; `checks_failed` empty in every
process). All rows of a process share its counts: 115,907 pruned, 107,525 keeping their own colour and 803,076
colour-quantized, as in E3r's probe run.

**The geometry SHA-1 differs between processes, as in E3r:**

| Run | Geometry SHA-1 |
|---|---|
| probe (seed 0) | `9f55ef45` |
| process 0 | `9275d0be` |
| process 1 | `770e48d1` |
| process 2 | `02cbe042` |

- **Within a process it is one hash for every row,** which is the point of the fork: the warm start, keep mask and
  geometry are shared by construction.
- **The fine-tuned rows' SHA-1 is the process's, not re-hashed after fine-tuning.** The job writes the process report's
  hash into every row (`kaggle/gn_e4p_scene.py:597`), and the hooks compare it only at the six primary rows' saves
  (`kaggle/e4p_hooks.py:308`). Fine-tuning changes the geometry: in all nine fine-tuned rows the compressed `rotation`
  array grew by 163,243-172,206 bytes and `scaling` shrank by 188,575-190,944 against the row before fine-tuning. So the
  `geometry_sha1` column of a `*_ft` row names the process, not the geometry that row saved.
- **Each fine-tuned row started from its source row:** its `pre_finetune_sha1` equals that row's `pre_save_sha1` in all
  nine, and the labels survived fine-tuning in all nine.
- **Post hoc: OGC's colour output looks identical in all three processes.** `ogc`'s `features_dc`, `features_rest` and
  `feature_indices` have the same compressed sizes in every process (258,527, 3,277,687 and 1,820,544 bytes), as do
  `ogc_lam1e6`'s, and the index entropies agree in every digit. That is what OGC's own seeded generator gives if its
  inputs are the same in every process; the quantizer at the colour step was the same in all three (DC scale 0.054016,
  zero point -81; AC scale 0.0068831, zero point -4). The `.npz` files were not bundled, so the arrays were not compared
  byte for byte. If so, D2's spread between processes comes from the GN-VQ side and the geometry, not from OGC's
  codebook.

### `rho_cv` and the iterations

The cross-validation (Amendment 14 b, run by E3r's harness phase unchanged): GN-VQ on the probe run's 803,076 splats
with the even-view 16 x 16 metric (132 views) at each `rho`, from the probe's codebook, scored by the clamped dMSE on the
131 odd-indexed train views.

| dMSE, odd train views | `rho` = 0 | `rho` = 1e-3 | `rho` = 1e-2 | `rho` = 1e-1 | `rho` = 3e-1 | `rho` = 1 | `rho` = 3 |
|---|---|---|---|---|---|---|---|
| clamped (the score) | 1.0899e-04 | 1.0782e-04 | **1.0387e-04** | 1.0529e-04 | 1.1378e-04 | 1.3723e-04 | 1.7473e-04 |
| unclamped | 1.1162e-04 | 1.1032e-04 | 1.0613e-04 | 1.0760e-04 | 1.1624e-04 | 1.4024e-04 | 1.7877e-04 |

- **`rho_cv` is 1e-2,** ahead of 1e-1 by 1.37% of its score; E3r's probe gave 1e-2 too (section 15).
- **Every GN-VQ run stopped at the 20-iteration cap:** all 16 (7 CV, and `gnvq_rho0`, `scalar` and `gnvq_cv` in each
  process). The fork rows' last relative drops were 2.82e-3 to 3.01e-3 (`gnvq_rho0`), 2.40e-3 to 2.71e-3 (`gnvq_cv`)
  and 1.14e-3 to 1.22e-3 (`scalar`), all above the 1e-3 rule.

### The rows

Protocol ii (Amendment 12 a) on each row's decoded `.npz`, and C3DGS's own evaluation. Means over the three processes,
with the range for protocol ii's PSNR; codewords used are the distinct codebook entries among the 803,076 quantized
splats' stored indices (K = 4,096); the index entropy is over the whole stored index array (910,601 indices).

| Row | Protocol ii PSNR: mean (range) | SSIM | LPIPS | C3DGS's PSNR | `.npz` bytes | Codewords used | Index entropy (bits) |
|---|---|---|---|---|---|---|---|
| `c3dgs` (row 1) | 20.997 (20.995-21.002) | 0.7744 | 0.2362 | 21.508 | 13,862,916 | 2,209-2,505 | 10.34-10.44 |
| `ogc` (2) | 21.170 (21.169-21.172) | 0.7839 | 0.2260 | 21.652 | 14,347,699 | 4,096 | 12.77 |
| `ogc_lam1e6` (2b) | 21.136 (21.135-21.137) | 0.7827 | 0.2278 | 21.512 | 14,354,861 | 4,096 | 12.77 |
| `gnvq_rho0` (3) | 21.129 (21.128-21.131) | 0.7820 | 0.2279 | 21.632 | 14,082,106 | 2,300-2,573 | 11.07-11.16 |
| `scalar` (4) | 21.016 (21.010-21.021) | 0.7752 | 0.2356 | 21.524 | 13,901,622 | 2,498-2,806 | 10.58-10.68 |
| `gnvq_cv` (5) | 21.130 (21.125-21.133) | 0.7821 | 0.2278 | 21.634 | 14,072,240 | 2,310-2,592 | 10.97-11.06 |
| `c3dgs_ft` | 21.299 (21.270-21.327) | 0.7850 | 0.2273 | 21.749 | 13,918,937 | as `c3dgs` | as `c3dgs` |
| `ogc_ft` | 21.306 (21.255-21.354) | 0.7873 | 0.2235 | 21.760 | 13,264,995 | 4,096 | 12.77 |
| `gnvq_cv_ft` | 21.256 (21.167-21.335) | 0.7865 | 0.2242 | 21.734 | 13,966,725 | as `gnvq_cv` | as `gnvq_cv` |

- **Context:** the uncompressed model reads 21.293 dB; the probe run, evaluated from its decoded `.npz`, 21.003 / 0.7747 /
  0.2359 at 13,877,307 bytes (C3DGS's evaluation 21.514).
- **Row 1's spread is C3DGS's own run-to-run spread** over seeds 0, 1 and 2, which E3r left unmeasured: an SD of 0.0041 dB in protocol ii
  and 11,496 bytes over the three processes.

### The primary components (Amendment 15 c), with no verdict

Within process `p`, protocol ii's test PSNR, n = 1 scene, so `SD_pool` = sqrt(`v_s`) and `SE_noise` = `SD_pool` /
sqrt(3):

| | D1 = `gnvq_cv` - `gnvq_rho0` | D2 = `gnvq_cv` - `ogc` |
|---|---|---|
| `D_sp`, processes 0 / 1 / 2 (dB) | +0.0034 / +0.0018 / -0.0031 | -0.0374 / -0.0390 / -0.0446 |
| `D_s` | +0.0007 | -0.0403 |
| `v_s` | 1.161e-05 | 1.421e-05 |
| `SD_pool` | 0.0034 | 0.0038 |
| `SE_noise` | 0.0020 | 0.0022 |
| SSIM: `D_s` (`SE_noise`) | +0.000016 (0.000008) | -0.0019 (0.00005) |
| LPIPS | -0.00013 (0.00004) | +0.0018 (0.00007) |
| `.npz` bytes | -9,866 (316) | -275,459 (5,250) |
| C3DGS's evaluation, PSNR | +0.0018 (0.0003) | -0.0180 (0.0002) |

- **D1 is about 0 on the standard test views:** +0.0007 dB, a third of one `SE_noise`, with one process of three
  negative.
- **D2 is negative in all three processes,** 18.5 times its `SE_noise`. Its rows differ in rate and in effective
  codebook size, below.

**The power check (note ii d)**, a planning number, not a test:

| | D1 | D2 |
|---|---|---|
| `s` = sqrt(`v_s`) | 0.0034 | 0.0038 |
| the smallest `D_bar` condition 3 passes at n = 7 with 3 processes, 2 `s` / sqrt(21) | 0.0015 | 0.0016 |
| observed `D_s` | +0.0007 | -0.0403 |
| proposed process count | 14 | none |

- **D1:** |`D_s`| is below the threshold, so the report proposes P = 14, the smallest P with 2 `s` / sqrt(7 P) below
  |`D_s`|. Adopting it would take a dated note before any E4 code; none was written.
- **D2:** |`D_s`| is 24.5 times the threshold, so no count is proposed. That only says three processes resolve a
  difference this size. D2 is negative, and condition 1 needs `D_bar` > 0, so "no proposal" does not mean D2 passes.

### The secondaries (Amendment 15 e)

Protocol ii's PSNR, computed as in c:

| Difference | `D_sp`, processes 0 / 1 / 2 (dB) | `D_s` | `SE_noise` | `.npz` bytes, `D_s` |
|---|---|---|---|---|
| `ogc` - `c3dgs` | +0.1675 / +0.1767 / +0.1746 | +0.1730 | 0.0028 | +484,783 (+3.50%) |
| `gnvq_cv` - `c3dgs` | +0.1301 / +0.1378 / +0.1300 | +0.1326 | 0.0026 | +209,324 (+1.51%) |
| `ogc_lam1e6` - `ogc` | -0.0347 / -0.0348 / -0.0344 | -0.0346 | 0.0001 | +7,162 |
| `gnvq_rho0` - `scalar` | +0.1073 / +0.1205 / +0.1110 | +0.1129 | 0.0039 | +180,483 |
| after fine-tuning: `ogc` - `c3dgs` | -0.0179 / -0.0444 / +0.0838 | +0.0072 | 0.0391 | -653,942 |
| after fine-tuning: `gnvq_cv` - `ogc` | -0.1425 / +0.0102 / -0.0196 | -0.0506 | 0.0467 | +701,730 |

- **`gnvq_cv` minus C3DGS's own VQ is the paired number E3r could not give:** +0.1326 dB at +1.51% bytes, with the
  geometry and warm start shared. E3r's unpaired injected row read +0.1268 dB at +1.485% (section 15); context, not
  like-for-like.
- **`ogc` minus `c3dgs`, the replication's secondary,** is +0.1730 dB at +3.50% bytes. OGC's paper reports +0.49 dB
  before fine-tuning as the mean of 9 Mip-NeRF 360 scenes (its Table 1); train is not among them. Context only.
- **The paper's `lam` 1e-6 reads 0.0346 dB below the code's 1e-3** in every process, on the same inputs.
- **After fine-tuning the spreads grow** (`SD_pool` 0.0677 and 0.0810 against 0.0048 and 0.0038 before: 14.1 and 21.5
  times), as Amendment 15 e's caveat said GPU atomics would make them. Neither fine-tuned difference is beyond its
  `SE_noise`.

**Where `ogc`'s extra bytes are** (compressed sizes inside the `.npz`; every other array is equal within a process):

| Process | `features_dc` | `features_rest` | `feature_indices` | Total | Index share |
|---|---|---|---|---|---|
| 0 | +3,176 | +73,935 | +396,817 | +473,928 | 83.7% |
| 1 | +3,626 | +82,088 | +406,805 | +492,519 | 82.6% |
| 2 | +3,381 | +77,841 | +406,679 | +487,901 | 83.4% |

- **`gnvq_cv` minus `c3dgs`:** `feature_indices` +192,478 / +193,884 / +196,431 of +207,931 / +208,387 / +211,653 in
  all (92.6-93.0%), `features_rest` +15,472 / +14,510 / +15,226, `features_dc` -19 / -7 / -4.
- **So the index stream carries most of both rows' extra bytes,** as OGC's Table 13 says for its own host
  (`kaggle/E4_DESIGN.md`, fact 1).

### Codewords used: unequal effective codebooks at equal K (post hoc)

| Process | `c3dgs` | `gnvq_rho0` | `scalar` | `gnvq_cv` | `ogc`, `ogc_lam1e6` | `ogc` / `gnvq_cv` |
|---|---|---|---|---|---|---|
| 0 | 2,505 | 2,573 | 2,806 | 2,592 | 4,096 | 1.580 |
| 1 | 2,209 | 2,300 | 2,498 | 2,310 | 4,096 | 1.773 |
| 2 | 2,359 | 2,431 | 2,664 | 2,462 | 4,096 | 1.664 |

- **C3DGS's own VQ leaves 1,591-1,887 of its 4,096 entries without a splat.**
- **The GN-VQ rows start from that codebook and keep its empty entries:** an entry whose cluster has a zero summed
  metric keeps its old value (`bench/gn/diagnostics.py:547`), 1,505-1,787 of them at `gnvq_cv`'s last iteration. They
  end with 87-103 (`gnvq_cv`), 68-91 (`gnvq_rho0`) and 289-305 (`scalar`) more entries in use than their warm start,
  but far from all.
- **OGC reseeds every empty cluster** at the points of largest distortion (`vq.py:74-84` at `49ccae72`), and both OGC
  rows use all 4,096.
- **So at equal K the rows do not have equal effective codebooks:** OGC's is 1.58-1.77 times `gnvq_cv`'s in the same
  process, and its `.npz` is 275,459 bytes larger. Equal K does not equalize the codebook or the rate, and D2 compares
  rows that differ in both. Which of OGC's differences from GN-VQ (reseeding, init, ridge, iterations, no clip, no
  final assignment against the int8 table) produces D2 is not separable from E4p's rows; no causal claim is made.

### Fidelity to the uncompressed model per angle (note ii a)

Mean over the 38 test cameras, each orbited about the scene's up axis through its centre, of the PSNR of each row's
render against the uncompressed model's at the same camera; `D_s` (`SE_noise`) in dB:

| Angle (degrees) | D1 | D2 | `ogc_lam1e6` - `ogc` |
|---|---|---|---|
| -40 | +0.1889 (0.0648) | -0.2595 (0.0363) | -1.0860 (0.0291) |
| -20 | +0.2523 (0.0120) | -0.5180 (0.0690) | -1.0199 (0.0063) |
| -10 | +0.0751 (0.0296) | -0.7219 (0.0522) | -0.9312 (0.0008) |
| 0 | +0.0445 (0.0205) | -0.8341 (0.0272) | -1.0021 (0.0024) |
| +10 | +0.0458 (0.1977) | -0.9270 (0.1607) | -0.9702 (0.0041) |
| +20 | +0.2804 (0.0626) | -0.3564 (0.0212) | -0.7762 (0.0131) |
| +40 | +0.3111 (0.0269) | -0.1009 (0.0375) | -0.4814 (0.0244) |

- **D1 is positive at all seven angles, D2 negative at all seven.**
- **At angle 0 the two measures differ for D1:** +0.0445 dB to the uncompressed model, +0.0007 dB to the ground truth,
  on the same 38 cameras. Post hoc.
- **Single orbit views (post hoc).** Each angle's mean rests on 38 renders, and one view can move it. The views whose
  difference reaches 10 dB in some process:
  - **`00297` at +10 degrees:** process 2's `gnvq_cv` render reads 13.83 dB against 29.53 dB (`gnvq_rho0`) and 34.91 dB
    (`ogc`); D1's per-process differences there are -1.12 / +10.69 / -15.70 dB. Without that view D1 at +10 degrees is
    +0.1022 instead of +0.0458, and D2 -0.6870 instead of -0.9270.
  - **`00201` at +20 degrees:** D1 +0.49 / +1.01 / +11.21 dB; without it D1 is +0.1734 instead of +0.2804.
  - **`00049` at +40 degrees:** `ogc_lam1e6` minus `ogc` +11.42 / +9.60 / +9.35 dB, in every process; without it that
    difference is -0.7680 instead of -0.4814.
- **The fine-tuned rows are farther from the uncompressed model** (28.16-29.71 dB across rows and angles, against
  32.83-37.25 dB before fine-tuning) while reading higher in protocol ii: fine-tuning trains toward the images, not
  toward the uncompressed model. Post hoc.
- **The limit stated in advance** (note ii a) applies: a synthetic camera can look where no training view did.

### Test views by distance to the training views (note ii b)

Every test camera's smallest angle, seen from the scene centre, to a training camera's centre runs from 0.078 to 8.272
degrees: train's test views are every 8th frame of the same capture, so the far tercile is not far. Per test camera, in
degrees: `00001` 0.078, `00009` 0.808, `00017` 3.932, `00025` 4.282, `00033` 1.515, `00041` 1.385, `00049` 2.221,
`00057` 2.319, `00065` 0.728, `00073` 0.427, `00081` 1.225, `00089` 1.207, `00097` 0.658, `00105` 0.105, `00113` 1.392,
`00121` 0.940, `00129` 3.106, `00137` 3.550, `00145` 3.860, `00153` 1.379, `00161` 2.495, `00169` 0.738, `00177` 0.835,
`00185` 3.364, `00193` 2.785, `00201` 1.074, `00209` 0.513, `00217` 1.158, `00225` 1.571, `00233` 2.263, `00241` 4.237,
`00249` 8.272, `00257` 0.974, `00265` 0.808, `00273` 2.287, `00281` 2.249, `00289` 0.208, `00297` 0.292.

| Tercile | Views | Angle (degrees) | Uncompressed PSNR | D1: `D_s` (`SE_noise`) | D2: `D_s` (`SE_noise`) |
|---|---|---|---|---|---|
| near | 13 | 0.078-0.940 | 21.109 | -0.0030 (0.0034) | -0.0358 (0.0027) |
| middle | 13 | 0.974-2.263 | 21.162 | +0.0071 (0.0007) | -0.0437 (0.0012) |
| far | 12 | 2.287-8.272 | 21.635 | -0.0022 (0.0028) | -0.0416 (0.0030) |

- **D2 is negative in every tercile; D1 changes sign** and is positive only in the middle one.

### The scene geometry and splat direction coverage (note ii)

- **The centre's conditioning:** the smallest eigenvalue of the summed axis projectors over the 263 training cameras is
  0.442 per camera (the others 0.578 and 0.980); the training cameras lie 1.62 to 6.41 world units from the centre (median
  3.71); 1 of the 38 test cameras (2.63%), and so 2.63% of the 228 orbit cameras, is farther from it than the farthest
  training camera.
- **Coverage,** the effective rank of `M_i / tr(M_i)` (1 to 16) under the full-train-view 16 x 16 metric:

| Splats | Count | `tr` = 0, left out | Min | 10th | 25th | 50th | 75th | 90th | Max | Lowest-rank tercile: splats, rank up to, trace share |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 1,026,508 | 102,318 | 1.00 | 1.08 | 1.66 | 2.51 | 3.26 | 3.78 | 6.80 | 308,064, 1.98, 0.269 |
| colour-quantized (probe) | 803,076 | 38 | 1.00 | 1.07 | 1.63 | 2.50 | 3.26 | 3.78 | 6.80 | 267,680, 1.96, 0.251 |

- **The median splat with a nonzero trace has an effective rank of 2.51 of 16,** and the third with the lowest rank
  carries about a quarter of the trace.

### OGC's job (Amendment 15 f, report only)

**Their released code against their published train row** (Table 19, uniform degree reduction, their evaluation):

| Row | E4p | Published | E4p minus published |
|---|---|---|---|
| the full model | 21.7879 | 21.79 | -0.0021 |
| truncation, degree 2 | 20.9966 | 21.00 | -0.0034 |
| their projection, degree 2 | 21.7291 | 21.73 | -0.0009 |
| truncation, degree 1 | 20.1109 | 20.11 | +0.0009 |
| their projection, degree 1 | 21.4399 | 21.44 | -0.0001 |
| truncation, degree 0 | 19.4837 | 19.48 | +0.0037 |
| their projection, degree 0 | 20.0130 | 20.01 | +0.0030 |

- **All seven round to the published values.** Their code reproduces their train row.
- **Their full model reads 21.7879 dB in their evaluation and 21.293 dB in protocol ii:** two protocols, as in E3q
  (section 14).
- **The dependencies:** only `lpips` was missing; pip resolved it alone (`lpips==0.1.4`) and it went into the isolated
  target, with no session package touched.

**Their exact S2 Gram `A_i` against our 16-probe `M_i`** (over the 924,188 splats with `tr(A_i)` > 0):

| Relative error | Per-splat: median | 90th | 99th | Total trace, M over A | Splats with exactly one trace zero |
|---|---|---|---|---|---|
| 0.402 | 0.145 | 0.290 | 0.478 | 0.9191 | 50 |

- **The trace ratio is systematic, not probe noise:**
  - both bases are 3DGS's real SH constants, so `tr(Y Y^T)` is the same constant in every direction (the identity of
    section 15). The ratio of total traces therefore compares only the per-view weights, sum over splats and views
    of `s_iv` against `S2_iv`; directions cannot move it;
  - our `s_iv` is unbiased for `S2_iv` (`kaggle/RELATED_WORK_OGC.md` section 3), so the probes' error has mean zero
    in every view. Summed over 924,188 splats and 263 views it does not leave our total 8.1% short; the per-splat
    spread (median 0.145) is where the probes' variance shows;
  - so the shortfall is a bias, from the deterministic differences of that section's table (rasterizer, resolution,
    principal point, which splats accumulate). The files do not say which.
- **Post hoc, the GN pass is not bit-reproducible on the GPU:** job ogc recomputed our metric with the same probe seed
  (17.8 s), and it differs from job fork's cache by up to 0.00928 in an entry.

### Time and memory

**Setup:** restore 49.4 s, install 165.9 s, C3DGS build 213.7 s. **Job fork:** 8,666.6 s by its own clock (8,685.3 s in
the queue), 2.4 h; with setup and the queue's time, 9,114.4 s (2.53 h). **Job ogc:** 1,816.4 s (1,830.2 s in the queue),
on the other GPU.

Job fork's steps (wall time, peak allocated GPU memory in the step's process, host RSS of the process and its children;
GB are 10^9 bytes):

| Step | s | GPU GB | RSS GB |
|---|---|---|---|
| dataset download | 285.1 | 0.00 | 0.85 |
| probe run (C3DGS's process) | 292.2 | 4.89 | - |
| runner (first build) | 51.1 | 0.34 | 3.17 |
| GN passes 16 x 16, all / even views | 18.5 / 9.7 | 1.65 / 1.64 | 3.40 / 3.41 |
| CV: GN-VQ, 7 runs | 99.4-100.4 each, 698.1 in all | 2.20-2.24 | 3.85-3.87 |
| CV: dMSE, 7 rows | 3.9-4.0 each | 1.22-1.27 | 4.05-4.08 |
| note ii: orbit reference renders / coverage | 4.1 / 10.2 | 0.64 / 5.71 | 3.21 / 5.31 |
| the three forked processes | 2,162.1 / 2,164.8 / 2,167.4 | 9.43 (C3DGS's process) | 7.63-7.65 |
| probe evaluation from its `.npz` | 73.0 | 2.86 (C3DGS's process) | 6.36 |
| per decoded row: `npz2ply.py` / protocol ii / fidelity renders | 11.5-12.0 / 8.0-8.6 / 2.74-2.84 | - / 1.87 / 0.84 | - |

The steps add up to 8,646.5 s; 20.0 s of the job lies outside them. The 27 rows' fidelity renders took 75.6 s in all.

**Inside each process** (the hooks' costs; `compress.py`'s own wall time 2,159.2-2,164.5 s):
- the six colour rows 478.0-482.4 s, the five saves 9.0-9.1 s, C3DGS's evaluation of the six rows 362.1-364.1 s;
- the three fine-tunings with their saves 970.5-974.1 s, and their evaluations 176.0-180.9 s;
- the rest, 158.0-159.1 s: loading, the sensitivity pass, the geometry VQ and the copy.

**Per colour row (note ii e),** the range over the three processes:

| Row | s | GPU peak GB | RSS at start GB | RSS peak GB |
|---|---|---|---|---|
| `c3dgs` (C3DGS's own VQ) | 130.5-131.1 | 2.95 | 1.90-1.95 | 1.90-1.95 |
| `ogc` | 24.6-26.3 | 9.43 | 2.46-2.51 | 4.35-4.41 |
| `ogc_lam1e6` | 25.0-26.5 | 9.43 | 2.91-2.97 | 4.35-4.41 |
| `gnvq_rho0` | 99.4-99.8 | 4.27 | 2.91-2.97 | 3.10-3.15 |
| `scalar` | 98.7-99.4 | 4.28 | 2.96-3.00 | 3.54-3.58 |
| `gnvq_cv` | 99.2-99.4 | 4.29 | 3.39-3.44 | 3.54-3.59 |

**OGC's GPU peak is its assignment chunk.** Read from `vq.py:47-49` at `49ccae72`: while chunk `s` is scored, the
previous chunk's `cost` is still referenced, so four `[chunk, K]` float32 buffers are live at once (that `cost`,
`vg @ Q`, `gx @ CT` and `2.0 * (gx @ CT)`), beside the chunk's inputs `vg` and `gx` and the codebook's device copies.
At chunk 100,000 and K = 4,096:
- the four buffers: 4 x 100,000 x 4,096 x 4 = 6,553,600,000 bytes;
- the inputs, `[100,000, 256]` and `[100,000, 48]` float32: 121,600,000 bytes; the codebook's copies: 5,767,168 bytes;
- in all 6,680,967,168 bytes, against the measured rise of OGC's rows above their start, 6,687,323,648-6,688,063,488
  bytes; 6,356,480-7,096,320 bytes are not attributed.
- **Post hoc:** note i's feasibility took OGC's chunk as 1.76 GB, one score buffer and its inputs. By the same
  decomposition, chunk 25,000 would hold 1,674,567,168 bytes (an inference from the code, not a measurement).

**A recording bug: the processes' reserved peaks.** The wrapper records `max_memory_reserved` of 4,353,687,552,
4,399,824,896 and 4,422,893,568 bytes for the three processes, below their allocated peaks of 9.43 GB, which cannot
both hold. The hooks reset the allocator's peak statistics at every row (`kaggle/e4p_hooks.py:139`) and fold each
row's allocated peak into the process's (`:130`); the wrapper folds that into `max_memory_allocated`
(`kaggle/e3q_c3dgs_run.py:308`) but reads `max_memory_reserved` as the last reset left it (`:306`). So the reserved
figures are the last rows', and E4p has no process-level reserved peak. The probe run, with no per-row resets,
reserved 5,377,097,728 bytes against 4,889,388,032 allocated.

**Host memory:** the session had 33.66 GB, 31.58 GB available at the start. OGC's `G` for the 803,076 quantized splats
is 822,349,824 bytes on the host. Job ogc's steps peaked at 6.35 GB (their Table 19 commands).

**Job ogc's steps:** their Table 19 commands 994.6 s (`gram.py` 474.3 s, `shfit.py` 30.3 s, `run_exps.py` 489.9 s);
their exact Gram 474.2 s, whose process peaked at 3.47 GB of GPU memory; our metric 20.9 s (1.64 GB); the comparison
10.8 s.

**Against the estimate made before the run** (HANDOFF, "E4p notebook"):
- job fork 8,666.6 s against "about 8,700-10,000 s"; each process about 2,160 s against "about 2,440 s";
- OGC's rows 24.6-26.5 s against "about 74 s each": their update runs on the CPU, but their rows took a quarter of a
  GN-VQ row;
- the fidelity renders 75.6 s and the reference renders 4.1 s against "up to about 1,260 s" and "about 55 s";
- setup 429.0 s against "about 396 s";
- the process's GPU peak 9.43 GB against "about 6.0 GB": OGC's chunk, above;
- host RSS: job fork's steps peaked at 7.65 GB and job ogc's at 6.35 GB, against "roughly 12-14 GB for both jobs".

### Post hoc: two mechanisms read from the code

**Why `ogc_ft`'s `features_rest` is smaller (inferred, not measured).**
- **The bytes:** fine-tuning shrank `ogc`'s `features_rest` by 1,062,299 / 1,064,519 / 1,063,763 bytes (32.4-32.5%),
  while `c3dgs`'s grew by 76,282 / 70,395 / 72,870 and `gnvq_cv`'s shrank by 119,506 / 106,323 / 46,582. That array
  is why `ogc_ft` is 653,942 bytes below `c3dgs_ft` on average after `ogc` was 484,783 above `c3dgs`.
- **The mechanism:** C3DGS's colour quantizers are `torch.ao.quantization.FakeQuantize` modules (C3DGS
  `scene/gaussian_model.py:80`, applied in `get_features` at `:183`), whose default observer, a moving-average min /
  max, keeps updating while fine-tuning renders through them; the scale written at the save follows that range. OGC's
  table reaches C3DGS unclipped and without an assignment against the int8 grid (Amendment 15 b). If its AC entries
  reach further than C3DGS's own, the observer's AC range widens, the AC step grows, fewer int8 levels are used, and
  deflate stores `features_rest` in fewer bytes.
- **Why it is not measured:** E4p recorded the quantizer once per process, at row 1's save, and recorded no range for
  OGC's table. E3r's fine-tuned injected run did show the AC scale moving (0.0068831 to 0.0088149, section 15). In the
  three `gnvq_cv_ft` rows the shrink orders as the width of `gnvq_cv`'s AC codebook range (2.245, 2.112, 2.058): three
  points, no claim.

**The global clip leaves `gnvq_cv`'s AC codebook past the AC int8 grid.** `bench/gn/gn_vq.py:179` takes one minimum
and one maximum over all 48 values of the warm start, DC included, and the clip at `:207` applies them to every
coordinate. In C3DGS's layout the DC values set both bounds, so the AC bound is effectively DC's:

| Process | Clip range (all 48 values) | Warm-start AC | `gnvq_rho0` AC | `scalar` AC | `gnvq_cv` AC |
|---|---|---|---|---|---|
| 0 | [-1.8232, 4.9010] | [-0.6211, 0.6236] | [-0.8783, 1.9233] | [-0.7277, 0.7293] | [-0.9101, 1.3350] |
| 1 | [-1.8255, 4.4693] | [-0.5458, 0.5716] | [-0.9504, 2.1473] | [-0.5584, 0.5867] | [-0.6937, 1.4187] |
| 2 | [-1.7960, 3.9965] | [-0.5522, 0.5496] | [-1.2713, 1.8695] | [-0.6338, 0.5882] | [-0.8177, 1.2405] |

- **The AC int8 grid is [-0.8535, 0.9017]** (scale 0.0068831, zero point -4) in every process. `gnvq_cv`'s AC codebook
  passes its top in all three processes and its bottom in process 0; `gnvq_rho0`'s goes further; `scalar`'s stays
  inside. Every DC codebook stays inside the DC grid, [-2.5388, 11.2354].
- **What happens to the excess:** the table quantizer clamps it (`torch.quantize_per_tensor`, `bench/gn/e3r.py:70`),
  and GN-VQ's final assignment is made against that clamped table, so the labels fit the table that is saved, but the
  codewords' AC values beyond the grid are cut to its edge.
- **Not a bug in the frozen method:** the clip is as Amendment 5 wrote it, for gsplat's one-range quantizer. A per-part
  clip is a variant to measure, not a fix.

### What E4p settles, and what it does not

- **The fork works on train:** three processes, every check at every primary save, fine-tuning with the labels
  intact, no out-of-memory, 9.43 GB at the peak (OGC's chunk).
- **Inside one process,** on the standard test views:
  - `gnvq_cv` beats C3DGS's own VQ by +0.1326 dB at +1.51% bytes, `SE_noise` 0.0026;
  - D1 is about 0: +0.0007 dB, `SE_noise` 0.0020;
  - D2 is -0.0403 dB, negative in all three processes, but against a row that uses all 4,096 codewords to
    `gnvq_cv`'s 2,310-2,592 and spends 275,459 more bytes.
- **OGC's released code reproduces its Table 19 train row** to its two decimals, and our 16-probe metric's total trace
  is 0.919 of their exact Gram's.
- **Not settled:**
  - anything about the method: train is a development scene, and this is one scene;
  - D2 at equal rate or at equal effective codebook size, and which of OGC's differences produces it;
  - OGC's `lam` chosen on held-out views rather than fixed;
  - the fine-tuned rows' quantizer state, OGC's table range, and so the cause of `ogc_ft`'s smaller `features_rest`;
  - which deterministic difference makes our metric's trace 8.1% short;
  - GN-VQ's convergence from C3DGS's warm start: all 16 runs stopped at the cap.

## 17. E4q: the C3DGS dissection on train and treehill (exploratory, no verdict) — OGC's lead is codebook use and the metric, `lam_cv` is OGC's default, and C3DGS's own evaluation fails with the images on the CPU

**E4q is exploratory, on two development scenes, and has no verdict** (Amendment 16 b, `1f0b7e15`, with note i,
`de49bd24`, both written before any E4q code; the code at `c0e34e8e`). It forks C3DGS's process at the colour VQ as E4p
did and runs, in each of two processes per scene, C3DGS's own VQ, GN-VQ with the cross-validated floor, eight rows that
each change one of GN-VQ's choices to OGC's, `lad_all` with all of them, and OGC's own `gram_kmeans`; on train also a
sweep of the colour threshold. Nothing below is a result about a method on a gate scene. Every number comes from
`kaggle/gn_e4q/gn4q/` (`1d986d1a`), except where another committed file is named. Items marked **post hoc** were read
from the files after the fact; Amendment 16 and its note did not plan them.

**What ran:**
- **Both jobs completed** and exited with code 0; neither was skipped by the start cutoff.
- **train** wrote 48 rows: `uncompressed`, the `probe`, 26 rows at the default point (13 per process) and 20 at the
  sweep's four other points (5 per point). 42 are `ok` and 6 `alias` (`ogc_lamcv`, below).
- **treehill** wrote 28 rows: `uncompressed`, the `probe` and 26 at the default point. 25 are `ok`, 2 `alias` and 1
  `failed`, the probe (below).
- **Nothing else failed:** no failed or skipped step, no drop, no deviation and no `cfg_args` mismatch in either job.
- **No retry:** every process ran once (attempt 0), none ran out of memory, and no fork check failed. train's ran with
  `--data_device cuda`; treehill's started, and stayed, on the CPU, as note i set.
- **One flag to read correctly:** treehill's meta records `done` false. Its only cause is the probe in
  `missing_or_failed`.

### Inputs and checks

Session: torch 2.10.0+cu128 (CUDA 12.8), driver 580.178.04, cuDNN 91002, Python 3.12.13, 2x Tesla T4; gsplat commit
`c0e34e8e`, the restored wheel (install 160.0 s). C3DGS built once (`gn4q_c3dgs_build.json`): ok, head `2a234af5`,
180.8 s of builds and 199.3 s in all, Amendment 13 b's six deviations. OGC's clone was at HEAD `49ccae72` in both jobs
(`/tmp/ogc_train`, `/tmp/ogc_treehill`).

| Check | train | treehill |
|---|---|---|
| INRIA members | E3p's attached copies (`present`), all 3 matching the pins; `point_cloud.ply` SHA-1 `187b6095`, E3p's | fetched through note i's pins (`fetched`), all 3 matching in size and CRC32; `point_cloud.ply` SHA-1 `3dd0f6a4` |
| `cfg_args` | no mismatch | no mismatch; `images_4` at resolution 1 |
| Loaded size | - | first image 1267 x 832, loaded size 1267 x 832, as note i assumed |
| Camera frame against `cameras.json` | pass: 301 of 301, largest differences 1.78e-15 (position), 3.33e-16 (rotation) | pass: 141 of 141, 1.33e-15, 3.33e-16 |
| Test split against `cameras.json` | equal, 38 test views | equal, 18 test views |
| Train views, even / odd | 132 / 131 | 62 / 61 |
| Uncompressed model, protocol ii (PSNR / SSIM / LPIPS) | 21.293 / 0.7926 / 0.2170 at 980x545, E4p's row in every digit the CSVs hold | 22.313 / 0.6268 / 0.3238 at 1267x832 |
| Splats: in the checkpoint, pruned, keeping their own colour, colour-quantized | 1,026,508, 115,907, 107,525, 803,076 (E4p's) | 3,783,761, 377,859, 81,863, 3,324,039 |

**The fork held:** every row's three checks passed in every process (`checks_ok` in all 72 fork rows), and within a
process every row carries one geometry SHA-1, different between processes as in E4p: train `94704be3` and `8a32514f`
at the default point, the probe `dbbb1cc5`; treehill `db6f3204` and `a7a81b58`, the probe `6124f46f`.

### C3DGS's own evaluation fails with the images on the CPU (treehill)

- **Every treehill evaluation by C3DGS raised:** 24 of 24 in the two processes (12 evaluated rows each; `ogc_lamcv` is
  an alias), each recorded in `c3dgs_eval_error` as a `RuntimeError` that the input (`torch.FloatTensor`) and the
  weight (`torch.cuda.FloatTensor`) differ, after 0.1 s. The probe's evaluation run raised the same error.
- **The cause, read from C3DGS at `2a234af5`:** its `render_and_eval` takes the ground truth as loaded,
  `gt = view.original_image[0:3, :, :].unsqueeze(0)` (`compress.py:105`), and never moves it to the render's device.
  With `--data_device cpu` it is a CPU tensor, the render and `ssim`'s window are on CUDA, and `ssim` (`:107`, through
  `utils/loss_utils.py:45`) raises. So C3DGS's own evaluation cannot run with the images on the CPU. train's images
  were on the GPU, and all its rows have it.
- **What is missing:** C3DGS's evaluation (PSNR, SSIM, LPIPS) of all 26 treehill rows and of the probe, so no
  treehill difference has that component. Protocol ii renders with this repository's runner, not C3DGS's, and is
  present for every row, as are the bytes, the fidelity, the codewords and the costs.
- **The two status rules disagree.** A fork row is `ok` when protocol ii's PSNR exists
  (`kaggle/gn_e4q_scene.py:632-636`): the hooks record C3DGS's failure and continue, as for any secondary
  (`kaggle/e4p_hooks.py:359-361`). The probe row needs both (`:675`), so it is `failed` with its protocol ii present
  (22.098 dB). The probe enters no difference (Amendment 15 d, kept), so nothing else changes.
- **Why the dry run did not catch it:** the stand-in's `render_and_eval` (`bench/gn/dryrun/fake_c3dgs/compress.py:32`)
  computes a number from the colour features alone, with no image, so its device could not matter. E3r and E4p ran
  only with the images on the GPU.
- **Amendment 16 e's treehill estimate counted C3DGS's evaluation** of the 12 rows after row 1; it did not run.

### `rho_cv` and `lam_cv`

GN-VQ's floor (E3r's harness, unchanged): GN-VQ on the probe run's colour-quantized splats with the even-view metric at
each `rho`, scored by the clamped dMSE on the odd views.

| dMSE, odd train views | `rho` = 0 | 1e-3 | 1e-2 | 1e-1 | 3e-1 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| train | 1.0983e-04 | 1.0750e-04 | **1.0384e-04** | 1.0542e-04 | 1.1396e-04 | 1.3730e-04 | 1.7504e-04 |
| treehill | 2.7556e-04 | 2.6883e-04 | 2.5524e-04 | **2.4479e-04** | 2.5256e-04 | 2.8187e-04 | 3.4086e-04 |

- **train's `rho_cv` is 1e-2, as E4p's** (`rho_cv_equals_e4p`), ahead of 1e-1 by 1.52% of its score. treehill's is
  1e-1, ahead of 3e-1 by 3.18%.

OGC's `lam` (Amendment 16 b): OGC's `gram_kmeans` on the probe's colour-quantized splats with the even-view metric at
each `lam`, scored the same way.

| dMSE, odd train views | `lam` = 1e-6 | 1e-4 | 1e-3 | 1e-2 | 1e-1 | 1 |
|---|---|---|---|---|---|---|
| train | 1.1947e-04 | 7.2703e-05 | **6.5991e-05** | 6.6296e-05 | 7.3328e-05 | 1.0367e-04 |
| treehill | 2.7256e-04 | 2.0416e-04 | **2.0158e-04** | 2.0620e-04 | 2.2561e-04 | 3.1886e-04 |

- **`lam_cv` is 1e-3 on both scenes: OGC's default** (`vq.py:17` at `49ccae72`). So `ogc_lamcv` is `ogc`, an alias in
  every process and at every sweep point (8 alias rows), and `ogc_lamcv` minus `ogc` is zero by construction.
- **Both minima are shallow:** the runner-up is 0.46% above on train (1e-2) and 1.28% on treehill (1e-4). Every `lam`
  used all 4,096 codewords; each call took 24.7-25.5 s on train and 107.8-108.8 s on treehill.
- **The paper's 1e-6 scores worst of the six on train and second worst on treehill,** 81.0% and 35.2% above the
  minimum. Post hoc.

**Iterations.** All 14 cross-validation runs stopped at GN-VQ's 20-iteration cap. In the fork, `gnvq_cv` and the rows
that keep its stopping rule (`lad_clip_part`, `lad_no_clip`, `lad_ridge_mean`, `lad_no_final_int8`) stopped at the cap
in every process; `lad_iters15` and `lad_all` ran their 15; the relative-drop rule stopped `lad_reseed` at 16 (train) and
18-19 (treehill), `lad_init_tr` at 18-19 and 18, and `lad_iters50` at 30-31 and 44-45.

**A recording limit:** `vq_reseeded_total` sums only the history the record keeps, its last three entries
(`kaggle/gn_e4q_scene.py:538`), so its zeros are the last iterations'; how many clusters were reseeded in all is not in
the bundle. That they were shows in the codewords used, below.

### The rows at the default point

Protocol ii on each row's decoded `.npz`, and C3DGS's evaluation (train only, above). Means over the two processes, with
the range for protocol ii's PSNR; codewords used are the distinct codebook entries among the quantized splats' stored
indices (K = 4,096), per process 0 / 1; the index entropy is over the whole stored index array, in bits.

**train:**

| Row | Protocol ii PSNR: mean (range) | SSIM | LPIPS | C3DGS's PSNR | `.npz` bytes | Codewords used | Index entropy |
|---|---|---|---|---|---|---|---|
| `c3dgs` | 20.999 (20.995-21.004) | 0.7745 | 0.2361 | 21.507 | 13,865,908 | 2,496 / 2,209 | 10.45 / 10.34 |
| `gnvq_cv` | 21.131 (21.129-21.133) | 0.7821 | 0.2279 | 21.631 | 14,073,859 | 2,579 / 2,315 | 11.06 / 10.97 |
| `lad_reseed` | 21.170 (21.169-21.172) | 0.7838 | 0.2262 | 21.651 | 14,309,076 | 4,096 / 4,096 | 12.44 / 12.48 |
| `lad_init_tr` | 21.151 (21.150-21.152) | 0.7833 | 0.2264 | 21.646 | 14,313,501 | 3,983 / 3,983 | 12.69 / 12.69 |
| `lad_clip_part` | 21.127 (21.127-21.127) | 0.7820 | 0.2279 | 21.626 | 14,072,994 | 2,590 / 2,296 | 11.06 / 10.96 |
| `lad_no_clip` | 21.131 (21.130-21.133) | 0.7821 | 0.2280 | 21.632 | 14,074,662 | 2,585 / 2,316 | 11.07 / 10.99 |
| `lad_ridge_mean` | 21.141 (21.139-21.142) | 0.7824 | 0.2275 | 21.638 | 14,117,351 | 2,661 / 2,374 | 11.29 / 11.19 |
| `lad_iters15` | 21.130 (21.129-21.131) | 0.7820 | 0.2280 | 21.630 | 14,070,111 | 2,569 / 2,295 | 11.04 / 10.94 |
| `lad_iters50` | 21.132 (21.129-21.135) | 0.7821 | 0.2278 | 21.633 | 14,078,412 | 2,598 / 2,348 | 11.09 / 11.00 |
| `lad_no_final_int8` | 21.131 (21.130-21.133) | 0.7821 | 0.2279 | 21.631 | 14,072,980 | 2,578 / 2,314 | 11.06 / 10.96 |
| `lad_all` | 21.170 (21.169-21.171) | 0.7840 | 0.2260 | 21.650 | 14,348,417 | 4,096 / 4,096 | 12.77 / 12.77 |
| `ogc` | 21.171 (21.170-21.172) | 0.7840 | 0.2259 | 21.650 | 14,348,885 | 4,096 / 4,096 | 12.77 / 12.77 |

**treehill** (no C3DGS evaluation):

| Row | Protocol ii PSNR: mean (range) | SSIM | LPIPS | `.npz` bytes | Codewords used | Index entropy |
|---|---|---|---|---|---|---|
| `c3dgs` | 22.096 (22.094-22.099) | 0.5980 | 0.3648 | 34,828,680 | 1,983 / 1,854 | 9.38 / 9.29 |
| `gnvq_cv` | 22.186 (22.185-22.187) | 0.6102 | 0.3482 | 35,662,710 | 2,396 / 2,304 | 9.97 / 9.88 |
| `lad_reseed` | 22.180 (22.179-22.181) | 0.6114 | 0.3465 | 36,290,147 | 4,096 / 4,096 | 11.11 / 11.24 |
| `lad_init_tr` | 22.204 (22.204-22.204) | 0.6124 | 0.3452 | 36,391,052 | 4,064 / 4,064 | 11.66 / 11.66 |
| `lad_clip_part` | 22.185 (22.183-22.187) | 0.6102 | 0.3482 | 35,663,290 | 2,412 / 2,301 | 9.97 / 9.88 |
| `lad_no_clip` | 22.187 (22.185-22.188) | 0.6103 | 0.3480 | 35,650,015 | 2,394 / 2,316 | 9.92 / 9.85 |
| `lad_ridge_mean` | 22.191 (22.190-22.192) | 0.6113 | 0.3456 | 36,232,529 | 2,717 / 2,610 | 10.60 / 10.54 |
| `lad_iters15` | 22.184 (22.182-22.185) | 0.6100 | 0.3484 | 35,638,223 | 2,314 / 2,217 | 9.92 / 9.83 |
| `lad_iters50` | 22.191 (22.191-22.191) | 0.6106 | 0.3476 | 35,738,648 | 2,788 / 2,677 | 10.11 / 10.04 |
| `lad_no_final_int8` | 22.185 (22.184-22.187) | 0.6101 | 0.3484 | 35,653,012 | 2,396 / 2,303 | 9.95 / 9.87 |
| `lad_all` | 22.203 (22.202-22.204) | 0.6128 | 0.3440 | 36,812,000 | 4,096 / 4,096 | 11.76 / 11.76 |
| `ogc` | 22.204 (22.203-22.205) | 0.6128 | 0.3441 | 36,811,594 | 4,096 / 4,096 | 11.76 / 11.76 |

- **Context:** the probe, evaluated from its decoded `.npz`, reads 21.004 / 0.7746 / 0.2360 at 13,877,101 bytes on train
  (C3DGS's evaluation 21.515), and 22.098 / 0.5982 / 0.3648 at 34,865,843 bytes on treehill.
- **C3DGS's own VQ differs between the two processes** by 0.0088 dB (train) and 0.0049 dB (treehill) in protocol ii.
- **Codewords used (post hoc):** C3DGS's own VQ leaves 1,600-1,887 of its 4,096 entries without a splat on train and
  2,113-2,242 on treehill. GN-VQ starts from that codebook and keeps most of them empty. Only the rows that reseed
  (`lad_reseed`, `lad_all`, `ogc`) use all 4,096; `lad_init_tr`, which starts from OGC's draw, uses 3,983 and 4,064.
  Every other GN-VQ row stays within 2,217-2,788.
- **The index entropy rises with the codewords used,** and the bytes with it: the four rows near 4,096 codewords are
  the four largest on both scenes.

### The ladder: each of OGC's choices in GN-VQ's code

Each row changes one of GN-VQ's choices to OGC's (Amendment 16 b); `lad_all` changes all of them. Within process `p`,
protocol ii's test PSNR minus `gnvq_cv`'s, n = 1 scene and two processes, so `SE_noise` = sqrt(`v_s`) / sqrt(2), with
one degree of freedom:

| Row minus `gnvq_cv` | train: `D_sp` 0 / 1 | `D_s` | `SE_noise` | `.npz` bytes | treehill: `D_sp` 0 / 1 | `D_s` | `SE_noise` | `.npz` bytes |
|---|---|---|---|---|---|---|---|---|
| `lad_reseed` | +0.0396 / +0.0392 | +0.0394 | 0.0002 | +235,216 | -0.0058 / -0.0058 | -0.0058 | 0.0000 | +627,437 |
| `lad_init_tr` | +0.0212 / +0.0186 | +0.0199 | 0.0013 | +239,642 | +0.0169 / +0.0189 | +0.0179 | 0.0010 | +728,342 |
| `lad_clip_part` | -0.0020 / -0.0057 | -0.0038 | 0.0019 | -866 | +0.0001 / -0.0016 | -0.0007 | 0.0009 | +580 |
| `lad_no_clip` | +0.0006 / -0.0002 | +0.0002 | 0.0004 | +804 | +0.0007 / +0.0006 | +0.0006 | 0.0001 | -12,695 |
| `lad_ridge_mean` | +0.0100 / +0.0094 | +0.0097 | 0.0003 | +43,492 | +0.0045 / +0.0052 | +0.0049 | 0.0003 | +569,819 |
| `lad_iters15` | -0.0004 / -0.0023 | -0.0013 | 0.0010 | -3,748 | -0.0020 / -0.0026 | -0.0023 | 0.0003 | -24,487 |
| `lad_iters50` | +0.0003 / +0.0016 | +0.0010 | 0.0007 | +4,552 | +0.0038 / +0.0061 | +0.0049 | 0.0011 | +75,938 |
| `lad_no_final_int8` | +0.0004 / +0.0002 | +0.0003 | 0.0001 | -878 | -0.0002 / -0.0011 | -0.0007 | 0.0005 | -9,698 |
| `lad_all` | +0.0398 / +0.0375 | +0.0387 | 0.0011 | +274,558 | +0.0164 / +0.0174 | +0.0169 | 0.0005 | +1,149,290 |

The other differences, computed the same way:

| Difference | train: `D_sp` 0 / 1 | `D_s` | `SE_noise` | `.npz` bytes | C3DGS's PSNR | treehill: `D_sp` 0 / 1 | `D_s` | `SE_noise` | `.npz` bytes |
|---|---|---|---|---|---|---|---|---|---|
| `lad_all` - `ogc` | -0.0013 / -0.0014 | -0.0013 | 0.0000 | -468 | -0.0005 | -0.0010 / -0.0009 | -0.0009 | 0.0000 | +405 |
| `gnvq_cv` - `c3dgs` | +0.1255 / +0.1382 | +0.1319 | 0.0064 | +207,952 | +0.1238 | +0.0886 / +0.0910 | +0.0898 | 0.0012 | +834,030 |
| `ogc` - `c3dgs` | +0.1666 / +0.1772 | +0.1719 | 0.0053 | +482,978 | +0.1429 | +0.1060 / +0.1093 | +0.1077 | 0.0017 | +1,982,914 |
| `gnvq_cv` - `ogc` | -0.0411 / -0.0389 | -0.0400 | 0.0011 | -275,026 | -0.0191 | -0.0174 / -0.0183 | -0.0179 | 0.0004 | -1,148,884 |

`gnvq_cv` minus `ogc_lamcv` equals `gnvq_cv` minus `ogc`, and `ogc_lamcv` minus `ogc` is zero, in every column (the
alias).

- **The two largest single changes are both about codebook use:** reseeding empty clusters (`lad_reseed`, +0.0394 dB on
  train) and OGC's trace-weighted draw as the start (`lad_init_tr`, +0.0179 dB on treehill). Which leads differs by
  scene: on treehill `lad_reseed` alone is -0.0058 dB.
- **The regularization choices are small:** OGC's ridge toward the cluster mean (`lad_ridge_mean`) +0.0097 and +0.0049
  dB, the per-part clip and no clip within 0.0038 dB, the iteration counts within 0.0049 dB, the final int8 assignment
  within 0.0007 dB.
- **The single changes do not add up to `lad_all`.** Their sum is +0.0654 dB on train against +0.0387 for `lad_all`,
  and +0.0189 dB on treehill against +0.0169. On train the two codebook-use changes overlap: each fills most of the
  empty entries, so together they do not count twice.
- **The best ladder row** (Amendment 16 b: highest mean protocol-ii PSNR among the eight single-factor rows, `lad_all`
  excluded) is `lad_reseed` on train (21.170462 dB) and `lad_init_tr` on treehill (22.203899 dB). train's sweep used
  `lad_reseed`.

**`lad_all` against `ogc`: the ladder accounts for OGC's algorithm.**
- **The difference is -0.0013 dB (train) and -0.0009 dB (treehill),** with -468 and +405 bytes, against the +0.0387 and
  +0.0169 dB `lad_all` gains over `gnvq_cv`.
- **The labels agree on 671,422 of 803,076 splats (0.836) and 2,616,453 of 3,324,039 (0.787).** Both rows use all
  4,096 codewords; the codebooks' largest absolute difference is 0.8134 and 0.3341.
- **What is left is arithmetic.** With OGC's assignment and update arithmetic swapped into GN-VQ's code, `lad_all`
  reproduces OGC's `gram_kmeans` labels and codebook bit for bit
  (`test_e4q_lad_all_with_ogcs_arithmetic_reproduces_their_gram_kmeans`, `9db4cf8b`; on 400 splats with 4
  reseedings). So the listed choices are the whole algorithm, and the rest of `lad_all` minus `ogc` is how the same
  algorithm's floating-point arithmetic is carried out.
- **The agreement is the same in both processes, to every digit.** Neither row touches C3DGS's own colour codebook:
  `ogc` is called with seed 0 in every process, `lad_all` starts from OGC's draw with the same generator and clips
  nothing, and both processes reach the colour VQ with the same counts and the same quantizer (DC scale 0.054016, zero point
  -81, AC scale 0.0068831, zero point -4, on train), so with the same inputs as far as the records show. Their table ranges are equal across processes.
  Every other GN-VQ row starts from, or clips to the range of, C3DGS's codebook, which C3DGS draws from the process's
  seed, and its table range differs between processes. The PSNR difference still moves between processes (-0.0013 and
  -0.0014 dB on train) because the geometry VQ, seeded by the process too, differs.

### Rate and distortion on train (the sweep)

The colour threshold at 6e-7 x 3^j, j = -2 to +2, one process each (seed 0; j = 0 is the default point's process 0);
`.npz` bytes / protocol ii PSNR:

| j | Threshold | `c3dgs` | `gnvq_cv` | `lad_reseed` | `ogc` |
|---|---|---|---|---|---|
| -2 | 6.67e-08 | 26,350,534 / 21.2068 | 26,462,764 / 21.2163 | 26,635,288 / 21.2205 | 26,669,207 / 21.2209 |
| -1 | 2e-07 | 19,545,024 / 21.1480 | 19,711,341 / 21.1901 | 19,908,999 / 21.2045 | 19,947,940 / 21.2034 |
| 0 | 6e-07 | 13,877,025 / 21.0036 | 14,084,635 / 21.1291 | 14,307,120 / 21.1687 | 14,350,149 / 21.1702 |
| +1 | 1.8e-06 | 11,329,011 / 20.8406 | 11,559,964 / 21.0861 | 11,809,211 / 21.1251 | 11,847,146 / 21.1314 |
| +2 | 5.4e-06 | 10,567,508 / 20.7349 | 10,806,652 / 21.0583 | 11,054,251 / 21.0969 | 11,089,131 / 21.1060 |

BD with Amendment 9 a's domain-scaled fit (report only):

| Row against reference | BD-rate | BD-PSNR (dB) |
|---|---|---|
| `ogc` against `gnvq_cv` | -14.42% | +0.0228 |
| `lad_reseed` against `gnvq_cv` | -13.66% | +0.0221 |
| `c3dgs` against `gnvq_cv` | +31.59% | -0.0907 |
| `ogc` against `c3dgs` | -33.76% | +0.1080 |

`ogc_lamcv`'s BD values are `ogc`'s, and `ogc_lamcv` against `ogc` is 0.

- **At equal bytes GN-VQ loses to OGC on train:** OGC reaches `gnvq_cv`'s PSNR with 14.42% fewer bytes, and
  `lad_reseed` with 13.66% fewer. GN-VQ still beats C3DGS's own VQ (C3DGS needs 31.59% more bytes).
- **The curves are flat:** each spans 0.115-0.472 dB in PSNR over a 2.4-2.5x range of bytes.

**Post hoc: the fit's support and its sensitivity.** The fit integrates only over the overlap of the two curves'
measured ranges, so nothing is extrapolated, and every fitted curve is monotone inside it. But BD-rate integrates bytes
over the PSNR overlap, which is narrow:

| Pair | PSNR overlap | Share of each curve's PSNR span | Points on or inside, each | Bytes overlap, share of each log span | BD-rate, fit degree 3 / 2 / 1, piecewise linear | BD-rate, one j dropped | BD-PSNR, one j dropped |
|---|---|---|---|---|---|---|---|
| `ogc` against `gnvq_cv` | 0.110 dB | 96% / 70% | 4 / 3 | 99% / 97% | -14.42 / -15.37 / -14.79 / -15.02% | -17.8 to -12.6% | +0.0206 to +0.0333 |
| `lad_reseed` against `gnvq_cv` | 0.119 dB | 97% / 76% | 4 / 3 | 99% / 97% | -13.66 / -14.43 / -13.34 / -14.07% | -16.4 to -12.3% | +0.0201 to +0.0318 |
| `ogc` against `c3dgs` | 0.101 dB | 88% / 21% | 4 / 2 | 99% / 95% | -33.76 / -35.01 / -29.90 / -33.13% | -36.2 to -31.9% | +0.0946 to +0.1553 |
| `c3dgs` against `gnvq_cv` | 0.149 dB | 31% / 94% | 2 / 4 | 98% / 100% | +31.59 / +34.37 / +31.54 / +31.92% | +27.4 to +37.3% | -0.1282 to -0.0772 |

- **BD-rate moves by 4.1-5.3 percentage points with one point, and by 9.8 for `c3dgs` against `gnvq_cv`** (the
  same j dropped from both curves). Each sweep point is one process, and at j = 0 the two
  processes differ by 0.0088 dB (`c3dgs`) and 0.0039 dB (`gnvq_cv`); on these curves that is a shift of several percent
  in bytes.
- **C3DGS's curve has 2 of its 5 points in the PSNR overlap** against `ogc` and against `gnvq_cv`; its part of those
  BD-rates rests on them and the fit's shape.
- **The signs hold** under every degree, the piecewise-linear integral and every dropped point.

### Fidelity to the uncompressed model per angle (note ii a)

Each row's renders against the uncompressed model's at the test cameras orbited about the scene's up axis; `D_s` in
dB as the mean PSNR / as the PSNR of the pooled MSE (Amendment 16 b):

**train** (38 cameras):

| Angle (degrees) | `ogc` - `c3dgs` | `gnvq_cv` - `c3dgs` | `gnvq_cv` - `ogc` | `lad_all` - `ogc` | `lad_reseed` - `gnvq_cv` | `lad_init_tr` - `gnvq_cv` |
|---|---|---|---|---|---|---|
| -40 | +1.479 / +0.485 | +1.206 / +0.772 | -0.273 / +0.287 | +0.012 / +0.043 | +0.487 / +0.393 | +0.470 / +0.479 |
| -20 | +1.712 / +0.525 | +1.117 / +0.096 | -0.595 / -0.428 | -0.205 / -1.367 | +0.537 / -0.349 | +0.650 / +0.826 |
| -10 | +2.755 / +2.217 | +2.069 / +1.773 | -0.686 / -0.443 | +0.057 / +0.136 | +0.752 / +0.703 | +0.608 / +0.517 |
| 0 | +3.468 / +3.433 | +2.649 / +2.618 | -0.819 / -0.815 | -0.004 / -0.004 | +0.757 / +0.744 | +0.619 / +0.616 |
| +10 | +2.609 / +1.498 | +1.670 / +0.064 | -0.939 / -1.434 | -0.017 / -0.106 | +0.592 / +0.544 | +0.582 / +0.802 |
| +20 | +1.122 / -0.118 | +0.881 / -0.050 | -0.240 / +0.068 | +0.254 / +0.434 | +0.575 / +0.920 | +0.481 / +0.603 |
| +40 | +0.431 / -0.739 | +0.287 / -0.893 | -0.145 / -0.155 | -0.039 / -0.198 | +0.534 / +0.603 | +0.488 / +0.990 |

**treehill** (18 cameras):

| Angle (degrees) | `ogc` - `c3dgs` | `gnvq_cv` - `c3dgs` | `gnvq_cv` - `ogc` | `lad_all` - `ogc` | `lad_reseed` - `gnvq_cv` | `lad_init_tr` - `gnvq_cv` |
|---|---|---|---|---|---|---|
| -40 | +3.015 / +2.995 | +2.419 / +2.402 | -0.596 / -0.593 | +0.007 / +0.007 | +0.254 / +0.256 | +0.437 / +0.435 |
| -20 | +3.088 / +3.051 | +2.479 / +2.447 | -0.609 / -0.604 | -0.000 / -0.000 | +0.266 / +0.265 | +0.455 / +0.449 |
| -10 | +2.968 / +2.908 | +2.381 / +2.344 | -0.587 / -0.564 | -0.003 / -0.004 | +0.262 / +0.265 | +0.458 / +0.448 |
| 0 | +2.905 / +2.838 | +2.340 / +2.303 | -0.565 / -0.536 | +0.003 / +0.003 | +0.254 / +0.253 | +0.442 / +0.430 |
| +10 | +2.941 / +2.891 | +2.369 / +2.336 | -0.573 / -0.556 | -0.001 / -0.001 | +0.250 / +0.251 | +0.446 / +0.440 |
| +20 | +3.069 / +3.026 | +2.462 / +2.424 | -0.608 / -0.602 | +0.001 / +0.002 | +0.238 / +0.242 | +0.436 / +0.435 |
| +40 | +3.108 / +3.047 | +2.517 / +2.470 | -0.591 / -0.577 | -0.001 / -0.001 | +0.249 / +0.248 | +0.424 / +0.421 |

- **treehill is flat across the angles except against `c3dgs`:** over the seven angles each ladder difference,
  `lad_all` - `gnvq_cv`, `lad_all` - `ogc` and `gnvq_cv` - `ogc` (11 in all) moves by 0.068 dB or less in either
  measure, and the two measures agree. The differences against `c3dgs` move by 0.167-0.213 dB, lowest at 0 degrees.
  `SE_noise` is at most 0.033 dB in either measure.
- **train peaks at 0 degrees against `c3dgs`** in the mean-PSNR measure (`ogc` +3.468 dB, `gnvq_cv` +2.649 dB) and
  falls toward +40 degrees (+0.431 and +0.287 dB), more steeply on the positive side.
- **train's pooled-MSE measure is noisy:** its `SE_noise` reaches 2.719 dB (0.396 dB for the mean PSNR), and at +20 and
  +40 degrees it turns the differences against `c3dgs` negative. One low-PSNR view dominates a pooled MSE.
- **The -20 degree effect is one view (post hoc).** `lad_all` - `ogc` reads -1.367 dB pooled at -20 degrees against
  -0.205 dB mean. At camera `00113` there, `lad_all`'s render reads 20.67 and 20.74 dB against `ogc`'s 28.92 and 28.44
  dB in processes 0 and 1; without that camera the pooled difference is -0.032 and -0.030 dB.
- **On treehill the two references disagree for `lad_reseed`** (post hoc): +0.238 to +0.266 dB closer to the
  uncompressed model than `gnvq_cv`, but -0.0058 dB in protocol ii against the ground truth, as for E4p's D1.

### OGC's chunk (Amendment 16 c)

On train, in process 0, one more `gram_kmeans` call at chunk 100,000 on the same inputs: **its labels equal those at
chunk 25,000 in all 803,076 splats, and the codebooks are identical** (largest absolute difference 0.0). It took 26.9 s
against 25.1 s at chunk 25,000 in the same process.

### Time and memory

**Setup:** restore 58.2 s, install 160.0 s, C3DGS build 202.4 s. **train:** 9,716.0 s by its own clock (9,735.5 s in
the queue), 2.7 h. **treehill:** 14,624.5 s (14,640.6 s in the queue), 4.1 h, on the other GPU. **The session:** setup
plus the longer job, 15,061.2 s (4.18 h).

The jobs' steps (wall time; GPU GB are the C3DGS process's allocated / reserved peaks, folded over the process; host RSS
is the wrapper's, C3DGS's process and its children; GB are 10^9 bytes):

| Step | train: s | GPU GB | RSS GB | treehill: s | GPU GB | RSS GB |
|---|---|---|---|---|---|---|
| INRIA members / dataset download | 2.4 / 371.0 | - | - | 88.9 / 48.8 | - | - |
| probe run (C3DGS's process) | 291.6 | 4.89 / 5.38 | 2.58 | 302.5 | 4.85 / 6.04 | 7.22 |
| default process 0 | 2,024.2 | 9.95 / 12.77 | 4.43 | 4,591.6 | 7.76 / 8.51 | 14.25 |
| default process 1 | 1,998.5 | 4.97 / 6.15 | 4.46 | 4,526.1 | 7.76 / 8.38 | 14.33 |
| sweep processes, j = -2 / -1 / +1 / +2 | 646.1 / 693.5 / 762.3 / 786.2 | 4.90-4.94 / 5.72-6.68 | 4.02-4.67 | - | - | - |
| GN passes 16 x 16, all / even views | 18.3 / 9.2 | - | - | 14.9 / 8.4 | - | - |
| `rho` CV: GN-VQ, 7 runs | 687.9 in all | - | - | 2,810.5 in all | - | - |
| `lam` CV: OGC, 6 runs | 151.1 in all | - | - | 651.4 in all | - | - |
| per decoded row: `npz2ply.py` / protocol ii / fidelity renders | 11.7-12.9 / 7.2-8.1 / 2.7-2.8 | - | - | 35.3-38.2 / 6.5-7.1 / 3.4-3.5 | - | - |

**Inside each default process** (the hooks' costs, s, process 0 / 1):
- **train:** C3DGS's own VQ 128.2 / 130.4; `gnvq_cv` 98.4 / 98.3; the eight ladder rows 75.0-148.7 (`lad_iters50` the longest),
  `lad_all` 63.8 / 64.1; `ogc` 25.1 / 25.9; C3DGS's evaluation of the 12 rows 59.9-64.4 each; the rest, 154.9 / 155.6.
- **treehill:** C3DGS's own VQ 139.0 / 138.0; `gnvq_cv` 401.0 / 400.4; the eight ladder rows 306.0-871.7 (`lad_iters50`
  871.7 / 850.8), `lad_all` 261.2 / 257.9; `ogc` 108.6 / 98.8; C3DGS's evaluation 0.1 (it failed at once); the rest, 161.6 / 161.9.

**Memory:**
- **The reserved peaks are now sane** (Amendment 16 c): reserved is at least the allocated peak in every process, row
  and step, and each process's reserved peak is at least its rows'. E4p could not report this.
- **The largest GPU peak is train's process 0, 9.95 GB allocated and 12.77 GB reserved:** its chunk check runs OGC at
  chunk 100,000. Without it, a train process peaks at 4.97 GB.
- **treehill with the images on the CPU peaked at 7.76 GB allocated, 8.51 GB reserved,** inside note i's CPU range for
  the sensitivity pass alone (7.47-9.64 GB) and below its 14.39 GB upper end with the colour step and the x 1.14: the
  colour step did not stack on the sensitivity pass's peak.
- **Host memory:** the session had 33.66 GB. treehill's C3DGS processes peaked at 14.25 and 14.33 GB (the wrapper's
  figure); the job's own steps, which count the job's process too, at 18.43 GB. train's peaked at 4.67 GB and 7.84 GB.

**Against Amendment 16 e's estimate** (made before the code):
- **train:** 9,716.0 s against 10,432-11,263 s, 6.9% below the lower end; a default process 2,020.5 / 1,995.5 s against
  2,468-2,618 s.
- **treehill:** 14,624.5 s, inside 6,575-24,247 s; a default process 4,588.1 / 4,522.8 s against 2,390-9,362 s. The
  estimate counted C3DGS's evaluation, which failed at once, and not the CPU images, which ran.
- **The session:** 15,061.2 s against 10,861-24,676 s.

### Post hoc: where `ogc` minus `c3dgs` comes from (train, E4p and E4q)

A chain of paired differences from C3DGS's own VQ to OGC's, each computed within processes (protocol ii, test PSNR):

| Step | Rows | Run | Processes | `D_s` (dB) | `SE_noise` |
|---|---|---|---|---|---|
| (iii) GN-VQ's update on the isotropic metric, from C3DGS's codebook | `scalar` - `c3dgs` | E4p | 3 | +0.0190 | 0.0020 |
| (i) the 16 x 16 metric against its trace | `gnvq_rho0` - `scalar` | E4p | 3 | +0.1129 | 0.0039 |
| the floor | `gnvq_cv` - `gnvq_rho0` | E4p | 3 | +0.0007 | 0.0020 |
| (ii) OGC's choices in GN-VQ's code | `lad_all` - `gnvq_cv` | E4q | 2 | +0.0387 | 0.0011 |
| arithmetic | `ogc` - `lad_all` | E4q | 2 | +0.0013 | 0.0000 |
| sum | | | | +0.1726 | |
| `ogc` - `c3dgs` | | E4q | 2 | +0.1719 | 0.0053 |

- **Shares of the sum:** the metric 65.4%, OGC's choices 22.4%, step (iii) 11.0%, the arithmetic 0.8%, the floor 0.4%.
- **Which joins are tested.** Within E4p, the first three steps add to E4p's `gnvq_cv` - `c3dgs` by construction, and
  within E4q the last two to E4q's `ogc` - `gnvq_cv`. The only join between runs is `gnvq_cv` - `c3dgs`: +0.1326 dB in
  E4p and +0.1319 dB in E4q. Those are different C3DGS runs even at the same seeds (FINDINGS section 15; the geometry
  SHA-1s differ; `c3dgs`'s protocol ii in process 0 reads 21.0020 in E4p and 21.0036 in E4q). They agree within 0.0008
  dB; `ogc` - `c3dgs` reads +0.1730 in E4p and +0.1719 in E4q.
- **(ii) cannot be split into single factors that add:** taking `lad_reseed` alone for (ii), +0.0394, closes the sum to
  within 0.0002 dB on train, but on treehill `lad_reseed` is -0.0058 dB and `lad_init_tr` +0.0179; and the single
  factors' sum exceeds `lad_all` (above).
- **(iii) is more than Lloyd against C3DGS's moving averages.** C3DGS's `vq_features` starts from uniform random
  codewords in the features' bounding box, updates on 100 random batches of 262,144 splats with exponential moving
  averages (decay 0.8), weights by its own colour importance normalized to its maximum, and never reseeds; an entry no
  batch member chooses decays toward zero (`compression/vq.py:33-35`, `:37-58`, `:78-116`, with `arguments/__init__.py:77-79`, at
  `2a234af5`). `scalar` starts from C3DGS's codebook and
  labels, updates on all splats, weights by `tr(M_i) / 16`, clips to the warm start's range and ends with the assignment
  against the int8 table. Its +0.0190 dB mixes all of these.

### What E4q settles, and what it does not

- **The gap between GN-VQ and OGC is codebook use, not regularization.** OGC's choices in GN-VQ's code (`lad_all`)
  recover all but 0.0013 dB (train) and 0.0009 dB (treehill) of it. The large single steps fill C3DGS's empty entries
  (reseeding, +0.0394 dB on train; OGC's draw, +0.0179 dB on treehill); the regularization choices are each 0.0097 dB
  or less, GN-VQ's floor 0.0007 dB (E4p).
- **The gap between C3DGS's VQ and OGC is mostly the metric** (post hoc, train): the 16 x 16 metric against its trace is
  65.4% of the chain's sum, codebook choices 22.4%.
- **`lam_cv` is OGC's default, 1e-3, on both scenes,** on shallow minima; the paper's 1e-6 scores far worse.
- **At equal bytes GN-VQ loses to OGC on train:** BD-rate -14.42% and BD-PSNR +0.0228 dB for `ogc` against `gnvq_cv`,
  and every sign holds under the post hoc checks. At the default point GN-VQ reads -0.0400 dB (train) and -0.0179 dB
  (treehill) below OGC with fewer bytes.
- **The chunk is 25,000 without changing a label.** The reserved peaks are recorded correctly.
- **C3DGS's own evaluation does not run with the images on the CPU** (`compress.py:105`).
- **Not settled:**
  - anything on a gate scene: train and treehill are development scenes;
  - the rate comparison on treehill, which had no sweep;
  - how many clusters each reseeding row reseeded in all;
  - why one camera (`00113` at -20 degrees) separates `lad_all` from `ogc` by about 8 dB.

## 18. E5p: the OGC replication pilot inside C3DGS on train (exploratory, no verdict) — on train OGC's VQ leads C3DGS's by +0.1292 dB BD-PSNR (+0.1690 dB at j = 0, with 3.48% more bytes), its Lloyd with the identity metric and its 16 x 16 metric about equally, and our derived VQ reproduces OGC's labels and codebook exactly

**E5p is a pilot on one development scene and has no verdict** (Amendment 17 c, `b3923bfb`; Amendment 18, `f13193cb`,
both written before any E5p code; the code at `27c7731b`). It forks C3DGS's process at the colour VQ, as E4p and E4q
did, and computes in each of four processes C3DGS's own VQ (`c3dgs`) and OGC's `gram_kmeans` under its three metrics
(`ogc_plain`, `ogc_scalar`, `ogc_gram`), plus `ogc_gram_ours`, this repository's derived implementation (Amendment 18 d,
report only). Nothing below is a result about a method on an unseen scene. Every number comes from
`kaggle/gn_e5p/attempt2/gn5p/` (`8eadc81e`, attempt 2), except where another committed file is named. Items marked
**post hoc** were read from the files after the fact; Amendments 17 and 18 did not plan them.

**What ran:**
- **The job completed** with exit code 0 and was not skipped by the start cutoff. It wrote 25 rows, all `ok`:
  `uncompressed`, 7 in each of the two j = 0 processes (the five rows and the two fine-tuned ones) and 5 in each of
  j = -1 and j = +1.
- **Nothing failed:** no failed or skipped step, no drop, no deviation, no `cfg_args` mismatch; `missing_or_failed` is
  empty and `done` true.
- **No retry:** every process ran once (attempt 0), none ran out of memory, and no fork check failed. The scene ran with
  `--data_device cuda`; process `j0_p1` forced the images onto the CPU, as Amendment 17 c sets.
- **Attempt 1** (2026-10-08) produced no data (OGC's repository was unavailable; `a56a0bcf`). **A stale launch** on
  2026-10-09 ran attempt 1's notebook cells against this code and was cancelled during the wheel build, before any
  row: no data, not an attempt (HANDOFF, "A stale launch of attempt 2").

### Inputs and checks

Session: Python 3.13.15, torch 2.11.0+cu128 (CUDA 12.8), cuDNN 91900, driver 580.178.04, 2x Tesla T4; gsplat commit
`27c7731b`. The image differs from E4q's (Python 3.12.13, torch 2.10.0+cu128), so the gsplat wheel was built
(3,922.0 s; install 4,055.7 s in all). C3DGS built once (`gn5p_c3dgs_build.json`): ok, head `2a234af5`, 205.8 s of
builds and 228.2 s in all, with 7 deviations: Amendment 13 b's six and the `<cstdint>` retry, which
`diff-gaussian-rasterization` needed on this image (Amendment 18 b; its source not edited).

| Check | train |
|---|---|
| INRIA members | E3p's attached copies (`present`), all 3 matching the pins; `point_cloud.ply` SHA-1 `187b6095`, E3p's |
| `cfg_args` | no mismatch |
| Camera frame against `cameras.json` | pass: 301 of 301, largest differences 1.78e-15 (position), 3.33e-16 (rotation) |
| Test split against `cameras.json` | equal, 38 test views |
| Train views, even / odd | 132 / 131 |
| Uncompressed model, protocol ii (PSNR / SSIM / LPIPS) | 21.293 / 0.7926 / 0.2170 at 980x545, E4q's row to every digit shown |
| Splats: in the checkpoint, pruned, keeping their own colour, colour-quantized | 1,026,508, 115,907, 107,525, 803,076 at j = 0 (E4q's); 636,165 at j = -1 and 878,651 at j = +1 |

**The fork held:** every fork row's three checks passed (`checks_ok` in all 20), and within a process every row carries
one geometry SHA-1, different between processes as in E4p and E4q: `87712a76` and `4d306a1c` at j = 0, `34b1e084` at
j = -1, `c1c06bd2` at j = +1.

### OGC's source (Amendment 18 c)

- **The URL verified:** one attempt, HEAD `49ccae72`, tree `9feebced`, a clean working copy; its file list (83 files) was
  written outside the output for the bundle guard. The dataset copy was listed (`dataset_candidates`, kind `dir`) and
  not tried, as the chain says when the URL verifies.
- **The private dataset failed in the preflight only** (`ogc_preflight`): its copy, unpacked by Kaggle with its `.git`,
  had the right HEAD and tree, but the local clone failed with "detected dubious ownership". Amendment 18 note 1
  (`f32c36d1`, code `58805307`) works on a scratch copy the job owns; the dataset source has still not verified on Kaggle.
- **A recording note:** this bundle's meta holds OGC's public commit metadata (author, committer, message), which the
  tree read logged through `cat-file`. It is kept unchanged; `f428c93f` records only HEAD and the tree id from now on.

### `ogc_gram_ours` against `ogc_gram` (Amendment 18 d)

In each process `ogc_gram_ours` ran on the GPU with `ogc_gram`'s settings from the same inputs and metric:

| Process | Labels equal | Codebook max abs diff | Arrays with equal compressed bytes | `.npz` bytes, both | Protocol ii PSNR, both |
|---|---|---|---|---|---|
| j = 0, seed 0 | 803,076 of 803,076 | 0.0 | 22 of 22 | 14,349,600 | 21.1668 |
| j = 0, seed 1 (images on the CPU) | 803,076 of 803,076 | 0.0 | 22 of 22 | 14,347,630 | 21.1689 |
| j = -1 | 636,165 of 636,165 | 0.0 | 22 of 22 | 19,948,459 | 21.2042 |
| j = +1 | 878,651 of 878,651 | 0.0 | 22 of 22 | 11,846,983 | 21.1320 |

- **Labels and float codebooks are identical in all four processes,** and so are every array's compressed bytes, the
  `.npz` totals and protocol ii's PSNR (difference 0.0 in both j = 0 processes, `SE_noise` 0.0). The arrays' contents
  were not hashed, so "identical" stops at the labels and the codebook; the saved files are equal in size.
- **So `ogc_derived`'s `"gram"` path is validated at full scale on the GPU** (Amendment 18 e). Its `"plain"` and
  `"scalar"` paths rest on the small-case test.
- **`ogc_gram` against E4q's `p0_ogc` (report only):** protocol ii -0.0033 dB, `.npz` bytes -549, index entropy
  +0.0009 bits, distinct indices 111,621 in both, colour-quantized splats 803,076 in both. Not an exact match: the
  metric is recomputed and not bit-reproducible on the GPU, and the image differs.

### C3DGS's evaluation with the images on the CPU (Amendment 17 e.2)

| Process | Calls through the fix | Calls that moved the ground truth | Rows C3DGS evaluated |
|---|---|---|---|
| j = 0, seed 0 | 798 | 0 | 7 of 7 |
| j = 0, seed 1 (images on the CPU) | 798 | 798 | 7 of 7 |
| j = -1 | 570 | 0 | 5 of 5 |
| j = +1 | 570 | 0 | 5 of 5 |

- **C3DGS evaluated every row in every process,** the fine-tuned rows and the CPU process included; no evaluation
  raised. The fix moved the ground truth only where it was on the CPU (`ssim`, `psnr`, `lpips`).

### The rows at j = 0

Protocol ii on each row's decoded `.npz`, and C3DGS's evaluation. Means over the two processes, with the range for
protocol ii's PSNR; codewords used are the distinct codebook entries among the quantized splats' stored indices
(K = 4,096), per process 0 / 1; the index entropy is over the whole stored index array, in bits.

| Row | Protocol ii PSNR: mean (range) | SSIM | LPIPS | C3DGS's PSNR | `.npz` bytes | Codewords used | Index entropy |
|---|---|---|---|---|---|---|---|
| `c3dgs` | 20.999 (20.995-21.003) | 0.7744 | 0.2361 | 21.507 | 13,866,052.5 | 2,496 / 2,209 | 10.45 / 10.34 |
| `ogc_plain` | 21.080 (21.079-21.081) | 0.7780 | 0.2331 | 21.555 | 14,130,093 | 4,096 / 4,096 | 12.67 / 12.67 |
| `ogc_scalar` | 21.090 (21.089-21.091) | 0.7785 | 0.2327 | 21.585 | 14,121,908 | 4,096 / 4,096 | 12.47 / 12.47 |
| `ogc_gram` | 21.168 (21.167-21.169) | 0.7839 | 0.2259 | 21.648 | 14,348,615 | 4,096 / 4,096 | 12.78 / 12.78 |
| `ogc_gram_ours` | 21.168 (21.167-21.169) | 0.7839 | 0.2259 | 21.648 | 14,348,615 | 4,096 / 4,096 | 12.78 / 12.78 |

- **The uncompressed model** reads 21.293 / 0.7926 / 0.2170 (above). C3DGS's own VQ leaves 1,600-1,887 of its 4,096
  entries without a splat; OGC's three metrics use all 4,096.
- **C3DGS's own VQ differs between the two processes** by 0.0085 dB in protocol ii (E4q: 0.0088 dB).

### The decomposition at j = 0

Within process `p`, protocol ii's test PSNR of one row minus another's, n = 1 scene and two processes, so `SE_noise` =
sqrt(`v_s`) / sqrt(2), with one degree of freedom:

| Difference | `D_sp` 0 / 1 | `D_s` | `SE_noise` | Share of the total | `.npz` bytes | C3DGS's PSNR |
|---|---|---|---|---|---|---|
| `ogc_plain` - `c3dgs`: OGC's Lloyd with the identity metric (its init, reseeding and full-batch update, against C3DGS's minibatch moving averages) | +0.0758 / +0.0862 | +0.0810 | 0.0052 | 47.9% | +264,040.5 | +0.0479 |
| `ogc_scalar` - `ogc_plain`: the trace weight | +0.0104 / +0.0106 | +0.0105 | 0.0001 | 6.2% | -8,185 | +0.0299 |
| `ogc_gram` - `ogc_scalar`: the 16 x 16 metric against its trace | +0.0775 / +0.0774 | +0.0775 | 0.00005 | 45.9% | +226,707 | +0.0630 |
| `ogc_gram` - `c3dgs`: the total | +0.1637 / +0.1742 | +0.1690 | 0.0052 | | +482,562.5 | +0.1408 |

- **The three steps add to the total by construction** (the same processes, the same rows). E4q's `ogc` - `c3dgs` was
  +0.1719 dB.
- **Not comparable with E4q's 65.4% metric share** (FINDINGS section 17, post hoc). That chain went through GN-VQ's code
  started from C3DGS's codebook; this one goes through OGC's own Lloyd with three metrics, which also fills every
  codeword. The two decompositions split different paths between the same end points.
- **Every step costs bytes except the trace weight;** the total is +482,562.5 bytes, +3.48% of `c3dgs`'s.

### Rate and distortion over the three points (Amendment 17 d's BD, values only)

Each row's curve has one process per point (seed 0): j = -1, 0, +1, the colour threshold 2e-7, 6e-7 and 1.8e-6. The
fit is Amendment 9 a's, of degree 2 through every point, over the overlap of the two curves' ranges only.

| Pair | BD-rate | BD-PSNR (dB) |
|---|---|---|
| `ogc_gram` against `c3dgs` (P1) | -35.67% | +0.1292 |
| `ogc_gram` against `ogc_scalar` (P2) | -25.84% | +0.0641 |
| `ogc_gram` against `ogc_plain` | -26.75% | +0.0725 |
| `ogc_scalar` against `c3dgs` | -15.01% | +0.0666 |
| `ogc_scalar` against `ogc_plain` | -2.48% | +0.0090 |
| `ogc_plain` against `c3dgs` | -12.50% | +0.0574 |

| Curve | Protocol ii PSNR, j = +1 to -1 | Span | Bytes, j = +1 to -1 | Byte ratio |
|---|---|---|---|---|
| `c3dgs` | 20.8448-21.1484 | 0.3036 dB | 11,328,966-19,545,426 | 1.725 |
| `ogc_plain` | 20.9685-21.1753 | 0.2068 dB | 11,613,915-19,765,449 | 1.702 |
| `ogc_scalar` | 20.9938-21.1758 | 0.1821 dB | 11,605,878-19,761,811 | 1.703 |
| `ogc_gram` | 21.1320-21.2042 | 0.0722 dB | 11,846,983-19,948,459 | 1.684 |

- **P1's BD-rate is fragile** (post hoc): the two curves share only 0.0165 dB of PSNR (21.1320-21.1484), with 1 of 3
  points of each curve inside, so BD-rate integrates bytes over a sliver. BD-PSNR integrates over the byte overlap,
  which is wide (11,846,983-19,545,426). P2 shares 0.0439 dB, with 2 of 3 points of `ogc_gram` and 1 of 3 of
  `ogc_scalar` inside.
- **`ogc_gram`'s curve is flat:** 0.0722 dB over a 1.684x range of bytes, against 0.3036 dB for `c3dgs`.
- **Against E4q's train fit** (FINDINGS section 17): `ogc` against `c3dgs` read -33.76% and +0.1080 dB over five
  points, -36.2 to -31.9% and +0.0946 to +0.1553 with one point dropped. E5p's P1, -35.67% and +0.1292 dB from three
  points, lies inside both one-point-dropped ranges.
- **The gap grows with the colour-quantized set** (post hoc, seed 0):

| j | Colour threshold | Colour-quantized splats | `ogc_gram` - `c3dgs` | `ogc_gram` - `ogc_scalar` | `.npz` bytes, `ogc_gram` - `c3dgs` |
|---|---|---|---|---|---|
| -1 | 2e-7 | 636,165 | +0.0558 | +0.0284 | +403,033 |
| 0 | 6e-7 | 803,076 | +0.1637 | +0.0775 | +472,711 |
| +1 | 1.8e-6 | 878,651 | +0.2871 | +0.1382 | +518,017 |

### Fine-tuning (5,000 iterations, j = 0)

| Row | Protocol ii PSNR, process 0 / 1 | C3DGS's PSNR, 0 / 1 | `.npz` bytes, 0 / 1 | `features_rest` bytes, 0 / 1 |
|---|---|---|---|---|
| `c3dgs` | 21.0031 / 20.9947 | 21.515 / 21.499 | 13,876,889 / 13,855,216 | 3,203,748 / 3,195,605 |
| `c3dgs_ft` | 21.1565 / 21.2846 | 21.635 / 21.696 | 13,936,459 / 13,909,862 | 3,281,910 / 3,270,267 |
| `ogc_gram` | 21.1668 / 21.1689 | 21.653 / 21.643 | 14,349,600 / 14,347,630 | 3,277,763 / 3,277,763 |
| `ogc_gram_ft` | 21.4157 / 21.3057 | 21.816 / 21.673 | 13,270,044 / 13,265,681 | 2,212,783 / 2,211,961 |

- **`ogc_gram_ft` - `c3dgs_ft`:** +0.2592 / +0.0211 dB, mean +0.1402, `SE_noise` 0.1190 (one degree of freedom). The
  two processes read +0.0211 and +0.2592 dB and bracket the paper's +0.09 dB (arXiv 2609.28997, its Table 1, the mean of
  9 Mip-NeRF 360 scenes, one run each). With one scene there is no interval (Amendment 17 d's t-interval needs n ≥ 2),
  and the comparison is at unequal bytes (below). Before fine-tuning the same pair reads +0.1637 / +0.1742.
- **The two processes disagree:** `c3dgs_ft` reads 21.1565 and 21.2846, 0.128 dB apart, where `c3dgs` differs by 0.0085
  dB. Process 0 and process 1 differ in both the seed and the images' device, so this run cannot separate the two.
- **`ogc_gram_ft` in process 0 is above the uncompressed model** (21.4157 against 21.293), by 0.1225 dB; in process 1 by
  0.0125 dB.
- **The labels survived** fine-tuning in all four fine-tuned rows.
- **The bytes move apart** (post hoc): fine-tuning shrinks `ogc_gram`'s `features_rest` by 32.5% in both processes and
  grows `c3dgs`'s by 2.4% / 2.3%. After fine-tuning `ogc_gram` is -655,298 bytes against `c3dgs` (mean), where it was
  +482,562.5 before. **The post-fine-tuning comparison is at unequal bytes.**
- **A mechanism, inferred, not read from this bundle** (post hoc): before fine-tuning, `ogc_gram`'s AC codebook spans
  -2.50 to +3.71 against an int8 grid of -0.85 to +0.90, with 254 of 184,320 values outside it (clamped at the save);
  `c3dgs`'s spans -0.56 to +0.57, inside. C3DGS's fine-tuning trains the table and its `FakeQuantize` observer re-fits
  the scale at every render (its source at `2a234af5`), so a wider grid would put most AC values on fewer int8 codes.
  E4p's fine-tuned rows show the same: `ogc`'s `features_rest` fell by 32.4-32.5% in its three processes and `c3dgs`'s
  grew by 2.2-2.4% (`kaggle/gn_e4p/gn4p/`). Attempt 2 did not record the quantizer after fine-tuning; Amendment 18 note 2
  (`c9d1dc49`, code `7ca78f4e`) records it from E5 on.

### Fidelity to the uncompressed model per angle (note ii a)

Each row's renders against the uncompressed model's at the 38 test cameras orbited about the scene's up axis; `D_s` in
dB as the mean PSNR / as the PSNR of the pooled MSE:

| Angle (degrees) | `ogc_gram` - `c3dgs` | `ogc_plain` - `c3dgs` | `ogc_scalar` - `ogc_plain` | `ogc_gram` - `ogc_scalar` |
|---|---|---|---|---|
| -40 | +1.477 / +0.403 | +0.871 / +0.969 | +0.070 / +0.122 | +0.535 / -0.687 |
| -20 | +1.770 / +0.721 | +0.938 / +0.666 | +0.051 / +0.042 | +0.781 / +0.013 |
| -10 | +2.778 / +2.274 | +1.104 / +1.099 | +0.163 / +0.179 | +1.511 / +0.996 |
| 0 | +3.456 / +3.426 | +1.120 / +1.153 | +0.164 / +0.164 | +2.172 / +2.109 |
| +10 | +2.587 / +1.362 | +1.336 / +0.819 | -0.104 / +0.092 | +1.355 / +0.451 |
| +20 | +1.326 / +0.130 | +0.808 / +0.781 | +0.084 / +0.119 | +0.434 / -0.770 |
| +40 | +0.619 / -0.425 | +0.731 / +0.807 | +0.191 / +0.249 | -0.304 / -1.481 |

- **`ogc_gram` - `c3dgs` peaks at 0 degrees** (+3.456 dB, mean PSNR) and falls toward +40 degrees (+0.619 dB), as in E4q.
  The metric's step (`ogc_gram` - `ogc_scalar`) carries most of the peak; the trace weight's step stays within 0.249 dB
  in either measure.
- **The pooled-MSE measure is noisier** (`SE_noise` up to 0.189 dB, against 0.135 dB for the mean PSNR) and turns the
  metric's step negative at -40 and +20 degrees as well; at +40 degrees both measures are negative.
- **Note ii, as in E4p** (FINDINGS section 16): the smallest eigenvalue of the summed axis projectors over the 263
  training cameras is 0.442 per camera; the training cameras lie 1.62 to 6.41 world units from the centre (median
  3.71); 1 of the 38 test cameras (2.63%), and so 2.63% of the 228 orbit cameras, is farther from it than the farthest
  training camera. Under the recomputed metric 102,320 splats have `tr` = 0 (E4p: 102,318); the median effective rank
  of the rest is 2.51 of 16, and the lowest-rank third carries 0.269 of the trace.

### Time and memory

**Setup:** restore 29.0 s, the OGC preflight 23.1 s, install 4,055.7 s (the gsplat wheel built in 3,922.0 s), C3DGS
build 231.3 s. **The job:** 5,429.7 s by its own clock (5,445.1 s in the queue), inside the estimate with `ogc_gram_ours`
(`bench/gn/e5_estimate.py`, Amendment 18 d; 4,832-5,776 s). **The session:** setup plus the job, 9,784.1 s (2.72 h);
the wheel build was cost only.

The job's steps (wall time; host RSS is the step's, the job's process and its children; GB are 10^9 bytes):

| Step | s | Host RSS GB |
|---|---|---|
| INRIA members / dataset download | 6.8 / 469.4 | - |
| GN pass 16 x 16, all train views | 19.6 | - |
| process j = 0, seed 0 / seed 1 (images on the CPU) | 1,449.7 / 1,456.5 | 7.53 / 10.20 |
| process j = -1 / j = +1 | 676.9 / 702.5 | 7.19 / 7.92 |
| per decoded row: `npz2ply.py` / protocol ii / fidelity renders | 11.2-11.4 / 8.2-8.7 / 2.7-2.8 | - |

**Inside each process** (the hooks' costs, s): C3DGS's own VQ 129.7-131.0; each of OGC's rows 18.5-26.4 (rising with
the colour-quantized set); C3DGS's evaluation of a row 58.0-60.3; fine-tuning 320.6-328.0 per row.

**Memory:**
- **GPU:** each process peaked at 4.91-4.92 GB allocated (5.38 GB reserved) with the images on the GPU and 2.99 GB (3.11
  GB) with them on the CPU; OGC's rows at 4.37-4.45 GB and 2.48-2.51 GB.
- **Host:** OGC's rows peaked at 3.26-6.92 GB of RSS. `"plain"` and `"scalar"` build a second metric copy of 1,024 bytes
  per colour-quantized splat: 822,349,824 bytes at j = 0, 651,432,960 at j = -1, 899,738,624 at j = +1. The largest step
  peak is the CPU-image process, 10.20 GB, of the session's 33.66 GB.

### What E5p settles, and what it does not

- **The mechanics hold:** the fork, the four processes, OGC's three metrics, fine-tuning, C3DGS's evaluation with the
  images on the CPU (17 e.2), BD over three points, and the source chain's URL path.
- **`ogc_derived`'s `"gram"` path equals OGC's code at full scale on the GPU** (labels and codebook in all four
  processes; Amendment 18 e).
- **The job's time is inside the estimate** (5,429.7 s against 4,832-5,776 s).
- **On train, OGC's VQ leads C3DGS's by +0.1292 dB BD-PSNR** (P1, -35.67% BD-rate; values only), and by +0.1690 dB at
  j = 0 with +482,562.5 bytes. OGC's Lloyd with the identity metric (its init, reseeding and full-batch update, against
  C3DGS's minibatch moving averages) gives 47.9% of the j = 0 difference and the 16 x 16 metric against its trace 45.9%.
  P2 reads +0.0641 dB and -25.84%.
- **Not settled:**
  - any claim on an unseen scene: train is a development scene, and E5p has no verdict;
  - the dataset source on Kaggle, which has not verified;
  - fine-tuning: its noise (`SE_noise` 0.1190 dB) and the seed and image-device confound between the two processes;
  - why fine-tuning shrinks `ogc_gram`'s bytes: the quantizer mechanism is inferred, not recorded.
- **No process-count change is proposed.** Amendment 17 c allows one, upward only, by a dated note before any E5 code;
  that is Dace's decision.

## 19. E5: the OGC replication gate inside C3DGS on the seven gate scenes (pre-registered) — E5 passes: OGC's VQ leads C3DGS's own by +0.3558 dB BD-PSNR (P1) and the same Lloyd with the trace-weighted metric by +0.1874 dB (P2), on all seven scenes

**E5 is the gate Amendment 17 d pre-registered** (`b3923bfb`), with Amendment 18 (`f13193cb`) and its notes 1-3, and
Amendment 17 Notes 1-4 (Note 4 `992a2a29`, its erratum `1b532e40`), all written before any E5 run. On INRIA's 30k
checkpoints of bonsai, counter, kitchen, room, truck, drjohnson and playroom it forks C3DGS's process at the colour VQ,
four processes per scene (j = 0 with seeds 0 and 1, j = -1 and j = +1 with seed 0), and compares C3DGS's own VQ
(`c3dgs`) with OGC's `gram_kmeans` under its three metrics (`ogc_plain`, `ogc_scalar`, `ogc_gram`); `ogc_gram_ours`
runs beside them, report only. Every number comes from the three session bundles, `kaggle/gn_e5/S1/gn5/` (`9a90dabb`),
`kaggle/gn_e5/S2/gn5/` (`1710cc8a`) and `kaggle/gn_e5/S3/gn5/` (`88b5ebed`), read by `bench/gn/e5_verdict.py` (Note 2
C5), except where another committed file is named. Items marked **exploratory** were not pre-registered; they are read
from the same files and change nothing.

### The verdict (Amendment 17 d; Note 2 C2, C5, C7)

The combiner over the three bundles printed (its last line, the output path, left out; its JSON is not committed):

```
E5: PASS (n = 7; dropped -; no incomplete reason)
  P1: P_bar 0.3558343737055368, positive 7 of 7 (need 5), SE_noise 0.0032397998798367857, pass True; missing P -
  P2: P_bar 0.18740829767251396, positive 7 of 7 (need 5), SE_noise 0.00016771458759244753, pass True; missing P -
```

Per scene (dB, rounded to 9 decimals as C7 compares them):

| Scene | P1: BD-PSNR, `ogc_gram` against `c3dgs` | P1's pair at j = 0, `D_s` | P2: BD-PSNR, `ogc_gram` against `ogc_scalar` | P2's pair at j = 0, `D_s` |
|---|---|---|---|---|
| bonsai | 0.484060073 | 0.662099426 | 0.320522033 | 0.418902629 |
| counter | 0.319226727 | 0.449111462 | 0.165453427 | 0.205868244 |
| kitchen | 0.411145219 | 0.631160777 | 0.275679656 | 0.378012426 |
| room | 0.386923539 | 0.540365366 | 0.175005021 | 0.218052008 |
| truck | 0.148587944 | 0.248380899 | 0.100030562 | 0.149408519 |
| drjohnson | 0.276526313 | 0.446854649 | 0.128071281 | 0.170944156 |
| playroom | 0.464370802 | 0.689506991 | 0.147096105 | 0.180252437 |

| | P1 | P2 |
|---|---|---|
| `P_bar` (n = 7) | 0.355834374 | 0.187408298 |
| `SD_pool` | 0.012122221 | 0.000627531 |
| `SE_noise` = `SD_pool` / sqrt(14) | 0.003239800 | 0.000167715 |
| 2 x `SE_noise` | 0.006479600 | 0.000335429 |
| scenes with P > 0, against (7n + 9) // 10 | 7 (5 needed) | 7 (5 needed) |
| criteria 1-3 (`P_bar` > 0; the count; `P_bar` > 2 x `SE_noise`) | all hold | all hold |

- **E5 passes.** Both primaries pass all three criteria. In the verdict's order (`incomplete` > `fail` > `pass`) it is not
  `incomplete`: n = 7 (no scene dropped: `sh_degree` 3 on all seven and every loaded size covered), no primary row
  missing, no P missing, and no process deferred, deadline-cut, rerun or stopped. It is not `fail`, since both pass.
- **Every scene is positive in both primaries**, and every one of the 14 values is more than 2 x its `SE_noise` above 0.

### How the numbers are computed

- **BD over three points is an exact interpolation.** Each curve is a row's protocol ii PSNR against log10 of its
  `.npz` bytes at j = -1, 0 and +1 (seed 0, one process per point), and every curve has 3 points. The fit's degree is
  the smaller of 3 and the points less one (`e5.bd_degree`; `g2.bd_psnr_scaled`), so each curve is the parabola through
  its three points. BD-PSNR averages the PSNR difference over the shared range of log10 bytes; BD-rate fits log10 bytes
  against PSNR and averages over the shared PSNR range, and is undefined when the two curves share none.
- **`SE_noise` is seed noise only.** It is the spread, between the two seeds, of the paired difference at j = 0
  (`D_sp`), pooled over the scenes (`SD_pool`, one degree of freedom per scene) and divided by sqrt(2n) = sqrt(14). It
  does not include how P varies from scene to scene (Amendment 17 d: the j = 0 paired difference's spread stands for
  the BD-PSNR's, which one process per point cannot measure).
- **An independent recompute matched.** A separate script that imports none of `e5.py`, `e5_verdict.py` or `g2.py`
  fits each curve with `numpy.polyfit` of degree 2 and averages over the shared range of log10 bytes. It reproduces all
  14 per-scene values of P1 and P2, both `P_bar`, both `SD_pool` and both `SE_noise` to 9 decimals.
  `bench/gn/check_s19.py` repeats it.

### Exploratory (not pre-registered)

- **Spread across scenes:** over the seven scenes P1 has mean 0.3558 dB, SD 0.1175 dB (n - 1) and t = 8.01; P2 0.1874
  dB, 0.0805 dB and t = 6.16. These are scene-level statistics; the gate's `SE_noise` is not one.
- **A decomposition of P1:** the mean BD-PSNR over the seven scenes is 0.1185 dB for `ogc_plain` against `c3dgs`
  (OGC's Lloyd with the identity metric), 0.0520 dB for `ogc_scalar` against `ogc_plain` (the trace weight) and 0.1874
  dB for `ogc_gram` against `ogc_scalar` (the 16 x 16 metric against its trace: P2). They sum to 0.3579 dB against P1's
  0.3558 dB; BD differences do not add exactly, since each pair has its own shared byte range. The Gram metric gives
  about half of P1 (52.7%).

### Secondaries (Amendment 17 d; descriptive, no bars)

Per scene (dB; BD-PSNR over the three points, `D_s` the mean of the two j = 0 processes):

| Scene | `ogc_scalar` - `ogc_plain`: BD-PSNR / `D_s` | `ogc_plain` - `c3dgs`: BD-PSNR / `D_s` | Before fine-tuning: `ogc_gram` - `c3dgs` | After: `ogc_gram_ft` - `c3dgs_ft` |
|---|---|---|---|---|
| bonsai | +0.0873 / +0.0936 | +0.0802 / +0.1496 | +0.6621 | +0.1023 |
| counter | +0.0458 / +0.0572 | +0.1112 / +0.1860 | +0.4491 | +0.0902 |
| kitchen | +0.0634 / +0.0788 | +0.0752 / +0.1744 | +0.6312 | +0.0744 |
| room | +0.0614 / +0.0703 | +0.1563 / +0.2520 | +0.5404 | +0.0474 |
| truck | +0.0373 / +0.0425 | +0.0101 / +0.0565 | +0.2484 | +0.0373 |
| drjohnson | +0.0328 / +0.0423 | +0.1138 / +0.2336 | +0.4469 | -0.0069 |
| playroom | +0.0358 / +0.0447 | +0.2825 / +0.4646 | +0.6895 | +0.0777 |

- **The paired j = 0 differences:** `ogc_scalar` - `ogc_plain` +0.0613 dB (`SE_noise` 0.000125), `ogc_plain` - `c3dgs`
  +0.2167 dB (`SE_noise` 0.003220), both positive on every scene, as their BD-PSNR is.
- **Fine-tuning (5,000 iterations, both j = 0 processes):** before it, `ogc_gram` - `c3dgs` has mean +0.5239 dB (95%
  interval +0.3798 to +0.6681) against the paper's +0.49 dB; after it, `ogc_gram_ft` - `c3dgs_ft` has mean +0.0604 dB
  (95% interval +0.0258 to +0.0949), and the paper's +0.09 dB (arXiv 2609.28997, its Table 1, the mean of 9 Mip-NeRF 360
  scenes, one run each) lies inside. drjohnson is the only scene below 0 after fine-tuning. The fine-tuned rows carry
  Amendment 18 note 2's records (`qa_at_save`, `codebook_int8`) on all 28; the bytes after fine-tuning are not compared
  here.
- **`ogc_gram_ours` against `ogc_gram`** (Amendment 18 d): in all 28 processes the labels agree (fraction 1.0), the
  codebooks' largest absolute difference is 0.0 and the `.npz` bytes are equal; protocol ii's difference is 0.0 in every
  j = 0 process (`D_s` 0.0 on every scene, `SE_noise` 0.0). OGC's code came from its URL in every process, so the row
  ran everywhere.
- **BD-PSNR / BD-rate for every pair of the four rows** (seed 0, three points each):

| Scene | `ogc_plain` against `c3dgs` | `ogc_scalar` against `c3dgs` | `ogc_gram` against `c3dgs` | `ogc_scalar` against `ogc_plain` | `ogc_gram` against `ogc_plain` | `ogc_gram` against `ogc_scalar` |
|---|---|---|---|---|---|---|
| bonsai | +0.0802 / -4.22% | +0.1694 / -8.88% | +0.4841 / -31.33% | +0.0873 / -5.05% | +0.4050 / -28.96% | +0.3205 / -24.54% |
| counter | +0.1112 / -7.05% | +0.1595 / -10.51% | +0.3192 / -24.77% | +0.0458 / -3.42% | +0.2098 / -19.06% | +0.1655 / -17.21% |
| kitchen | +0.0752 / -4.31% | +0.1408 / -8.26% | +0.4111 / -28.30% | +0.0634 / -3.82% | +0.3353 / -24.97% | +0.2757 / -22.19% |
| room | +0.1563 / -10.53% | +0.2227 / -16.09% | +0.3869 / undefined | +0.0614 / -5.32% | +0.2318 / -30.68% | +0.1750 / -29.75% |
| truck | +0.0101 / -1.17% | +0.0494 / -5.87% | +0.1486 / -24.92% | +0.0373 / -4.33% | +0.1327 / -24.07% | +0.1000 / -20.71% |
| drjohnson | +0.1138 / -9.92% | +0.1501 / -14.23% | +0.2765 / undefined | +0.0328 / -3.63% | +0.1572 / undefined | +0.1281 / -22.80% |
| playroom | +0.2825 / -19.93% | +0.3225 / undefined | +0.4644 / undefined | +0.0358 / -6.93% | +0.1787 / undefined | +0.1471 / undefined |

- **Seven BD-rates are undefined, all because the two curves share no PSNR range;** in each, the first row's lowest
  PSNR lies above the second row's highest, by (dB): drjohnson `ogc_gram` against `c3dgs` 0.1089 and against
  `ogc_plain` 0.0028; playroom `ogc_scalar` against `c3dgs` 0.0750, `ogc_gram` against `c3dgs` 0.3187, against
  `ogc_plain` 0.1199 and against `ogc_scalar` 0.0896; room `ogc_gram` against `c3dgs` 0.0862. For comparison bonsai's
  `ogc_gram` and `c3dgs` curves share 0.1250 dB of PSNR, and its BD-rate is defined. Every BD-PSNR is defined: every
  pair's byte ranges overlap.

### How the sessions ran

| Session | gsplat commit | Scenes, in the order run | First scene started | Jobs (s) | Setup (s) | Setup plus jobs (h) |
|---|---|---|---|---|---|---|
| S1 | `d5a86840` | kitchen, room, counter | 2026-10-11T20:01 | 7,965 / 7,470 / 6,735 | 383.0 | 6.26 |
| S2 | `30b096fc` | drjohnson, truck | 2026-10-12T13:10 | 8,355 / 6,150 | 509.4 | 4.17 |
| S3 | `cfedaeaa` | bonsai, playroom | 2026-10-12T22:02 | 7,320 / 7,035 | 599.8 | 4.15 |

- **Three Kaggle sessions on 2x T4** (Note 4's plan A), one notebook each ("E5 OGC replication gate S1" to "S3"),
  14.59 h of setup plus jobs in all against Note 4's 16.0-24.9 h. Between the sessions only `kaggle/HANDOFF.md` and the
  earlier sessions' data changed: no code, notebook or PREREG change.
- **One image throughout:** Python 3.13.15, torch 2.11.0+cu128 (CUDA 12.8), cuDNN 91900, driver 580.178.04; the gsplat
  wheel restored from E5p attempt 2's output in every session; no curve or j = 0 pair spans images.
- **S1 ran one scene at a time:** its RAM was 33,658,310,656 bytes, 8,192 below Note 1's 33,658,318,848, so Note 2 C11
  applied as written and kitchen, room and counter ran in sequence on one GPU, not in two lanes. S2 and S3 had
  33,658,318,848 bytes and one lane each.
- **OGC's source:** the URL verified (HEAD `49ccae72`, tree `9feebced`) and was used in every session. The private
  dataset verified in S2 and S3; it was not attached in S1, whose preflight line for it reads FAIL.
- **C3DGS built** in every session with 7 deviations: Amendment 13 b's six and the `<cstdint>` retry that
  `diff-gaussian-rasterization` needs on this image (Amendment 18 b; its source not edited).
- **Every scene and process ran cleanly:** each process once, on the scene's start device (drjohnson's images on the CPU,
  the six others' on the GPU), with no out-of-memory, deferral, deadline cut, 17 i rerun or stop; no deviation, failed or
  skipped step (145 steps per scene, all ok); 25 of 25 rows `ok` per scene. `cfg_args` read `sh_degree` 3, `eval` True
  and `white_background` False on all seven; every loaded size lies inside Note 1's covered sizes (Deep Blending at data
  factor 1, Note 2 C4), and the camera-frame and test-split checks passed on all seven. Every `npz2ply.py` call returned
  0.

**Each scene's job against Note 4's estimate** (s), and **the C3DGS step's peak host RSS** (the job and C3DGS together,
GB) against Note 3's figure at the start device:

| Scene | Job | Note 4's estimate | Host peak | Note 3 |
|---|---|---|---|---|
| bonsai | 7,320 | 10,909-14,377 | 10.14 | 9.27 |
| counter | 6,735 | 9,937-12,885 | 9.17 | 9.20 |
| kitchen | 7,965 | 11,028-16,874 | 12.30 | 12.10 |
| room | 7,470 | 11,384-16,422 | 10.31 | 10.87 |
| truck | 6,150 | 5,572-8,770 | 11.67 | 15.36 |
| drjohnson | 8,355 | 9,552-18,546 | 19.57 | 20.50 |
| playroom | 7,035 | 7,930-13,447 | 13.12 | 15.39 |

- **Every job but truck's came in below the estimate's low end;** truck's lies inside.
- **Two host peaks exceed Note 3:** bonsai by 0.87 GB and kitchen by 0.20 GB; the other five are under. No consequence:
  no two scenes ran at the same time in any session.
- **A stale label:** each bundle's `gn5_attempt.json` names "Notes 1-3"; Note 4 governs the sessions. It was left
  unchanged so that the three sessions ran the same code.

### What E5 settles, and what it does not

- **Settled, as pre-registered:** on the seven gate scenes (Amendment 15 d's disclosure, kept by 17 d: E2 and E2c used
  five of them with this project's own checkpoints, and OGC's paper reports four in its C3DGS host), inside C3DGS and at equal rate over
  three colour thresholds, OGC's VQ beats C3DGS's own (P1, `P_bar` 0.3558 dB) and its 16 x 16 Gram metric beats the same
  Lloyd with the metric's trace (P2, `P_bar` 0.1874 dB), on every scene.
- **Our derived VQ equals OGC's** in every process of the seven scenes.
- **After C3DGS's fine-tuning the lead shrinks** to +0.0604 dB, whose interval holds the paper's +0.09 dB.
- **Limits:**
  - seven scenes, INRIA's published checkpoints, K = 4,096 and the colour-threshold grid of three points only;
  - the j = -1 and j = +1 points have one seed each, so the BD curves have one process per point and BD's own noise is
    not measured; `SE_noise` comes from the two seeds at j = 0 alone;
  - BD over three points is a parabola through them, so each P rests on six measurements;
  - one GPU type (T4) and one Kaggle image;
  - fine-tuning's comparison is at each row's own bytes, which this section does not compare, and its noise is two
    processes per scene.

## 20. E5's secondaries and report-only measures (from E5's committed bundles; no new run) — OGC's rows use every codeword and pay for it in index bytes, fine-tuning narrows the byte gap on every scene and reverses it on two, and the lead holds under C3DGS's own evaluation, SSIM and LPIPS

**What this section is:** measures E5 recorded that section 19 does not report, read from the same three bundles,
`kaggle/gn_e5/S1/gn5/` (`9a90dabb`), `kaggle/gn_e5/S2/gn5/` (`1710cc8a`) and `kaggle/gn_e5/S3/gn5/` (`88b5ebed`), through
`bench/gn/e5_verdict.py`'s merge. No run, no rule and no verdict changes; E5's verdict (section 19, `de8690ca`) stands
as reported. Each item is labelled **pre-registered secondary** (Amendment 17 d lists it, without a bar),
**report-only** (Amendment 17 b or 18 note 2 records it, with no analysis planned) or **exploratory, not
pre-registered**. "j = 0" values are the mean of the two j = 0 processes unless a process is named.

### Codewords used and index entropy (pre-registered secondary, Amendment 17 d)

Codewords used: the distinct codebook entries among the colour-quantized splats' stored indices, of K = 4,096. Index
entropy: of the whole stored index array, in bits, the mean over the scene's four processes.

| Scene | `c3dgs` codewords used, over the 4 processes | Index entropy: `c3dgs` / `ogc_plain` / `ogc_scalar` / `ogc_gram` |
|---|---|---|
| bonsai | 2,717-2,850 | 10.66 / 12.74 / 12.34 / 12.78 |
| counter | 1,564-1,718 | 10.17 / 12.83 / 12.43 / 12.92 |
| kitchen | 2,929-3,360 | 10.99 / 12.78 / 12.46 / 12.77 |
| room | 1,452-1,546 | 9.31 / 12.50 / 12.14 / 12.62 |
| truck | 2,052-2,343 | 9.67 / 12.34 / 11.92 / 12.37 |
| drjohnson | 1,702-1,873 | 8.82 / 12.25 / 12.02 / 12.31 |
| playroom | 935-1,017 | 8.03 / 12.27 / 12.05 / 12.30 |
| mean | 2,032 | 9.66 / 12.53 / 12.19 / 12.58 |

- **OGC's three rows (and `ogc_gram_ours`) use all 4,096 codewords in every process of every scene.** C3DGS's own VQ uses
  935 to 3,360, that is 22.8% to 82.0% of its codebook.

### Per-array bytes (pre-registered secondary, Amendment 17 d)

Within a process every row shares the geometry, and only three of the `.npz`'s arrays differ between the rows:
`features_dc`, `features_rest` and `feature_indices`; every other array has the same compressed bytes in all five rows
of every process. `ogc_gram` minus `c3dgs` at j = 0, in bytes:

| Scene | `features_dc` | `features_rest` | `feature_indices` | `.npz` total | `feature_indices`' share |
|---|---|---|---|---|---|
| bonsai | +1,898.5 | +54,670 | +508,526 | +565,094.5 | 90.0% |
| counter | +4,146.5 | +91,339 | +582,403 | +677,888.5 | 85.9% |
| kitchen | +1,784 | +44,488.5 | +664,603 | +710,875.5 | 93.5% |
| room | +4,379 | +92,332 | +815,923 | +912,634 | 89.4% |
| truck | +3,291 | +76,106 | +1,187,360 | +1,266,757 | 93.7% |
| drjohnson | +4,128 | +88,782.5 | +1,756,599.5 | +1,849,510 | 95.0% |
| playroom | +6,573.5 | +111,966.5 | +1,710,763.5 | +1,829,303.5 | 93.5% |

- **OGC's extra bytes are mostly its indices** (85.9% to 95.0% of the difference): its indices use the whole codebook
  nearly uniformly (above), so they compress less.

### Fidelity to the uncompressed model per angle (pre-registered secondary, Amendment 17 d; note ii a)

Each row's renders against the uncompressed model's at the test cameras orbited about the scene's up axis, j = 0; per
pair the mean over the scenes of `D_s`, in dB, as the mean PSNR / as the PSNR of the pooled MSE:

| Angle (degrees) | `ogc_gram` - `c3dgs` | `ogc_gram` - `ogc_scalar` | `ogc_scalar` - `ogc_plain` | `ogc_plain` - `c3dgs` |
|---|---|---|---|---|
| -40 | +1.694 / +0.670 | +0.596 / -0.312 | +0.176 / -0.013 | +0.922 / +0.995 |
| -20 | +2.562 / +2.304 | +1.279 / +1.078 | +0.229 / +0.176 | +1.053 / +1.050 |
| -10 | +3.024 / +2.800 | +1.639 / +1.434 | +0.246 / +0.231 | +1.138 / +1.135 |
| 0 | +3.214 / +3.116 | +1.818 / +1.730 | +0.245 / +0.217 | +1.151 / +1.169 |
| +10 | +2.998 / +2.617 | +1.657 / +1.420 | +0.215 / +0.167 | +1.126 / +1.030 |
| +20 | +2.593 / +2.021 | +1.284 / +0.764 | +0.178 / +0.148 | +1.130 / +1.108 |
| +40 | +2.265 / +1.677 | +1.090 / +0.542 | +0.242 / +0.201 | +0.933 / +0.934 |

- **The means are over 7 scenes, except at +40 degrees, over 6:** on drjohnson every row's mean PSNR at +40 degrees is
  infinite and its pooled-MSE PSNR missing, so every difference there is undefined. An infinite PSNR is a view whose
  render equals the uncompressed model's; which view, the bundle does not record.
- **Every pair is positive at 0 degrees on all seven scenes.** Each pair's gap peaks at 0 degrees or next to it and falls
  away toward the larger angles; the pooled-MSE measure turns two pairs negative at -40 degrees.

### Bytes after fine-tuning (exploratory, not pre-registered)

Per scene and j = 0 process (seed): the fine-tuned rows' `.npz` bytes, `ogc_gram_ft` minus `c3dgs_ft` and their ratio,
the same ratio before fine-tuning, and protocol ii's PSNR difference after fine-tuning (dB):

| Scene | Seed | `c3dgs_ft` | `ogc_gram_ft` | Difference | Ratio | Ratio before | PSNR difference |
|---|---|---|---|---|---|---|---|
| bonsai | 0 | 13,457,182 | 13,574,221 | +117,039 | 1.0087 | 1.0418 | +0.0835 |
| bonsai | 1 | 13,443,757 | 13,574,666 | +130,909 | 1.0097 | 1.0422 | +0.1211 |
| counter | 0 | 14,475,792 | 14,261,078 | -214,714 | 0.9852 | 1.0464 | +0.0895 |
| counter | 1 | 14,471,706 | 14,254,486 | -217,220 | 0.9850 | 1.0470 | +0.0908 |
| kitchen | 0 | 19,835,017 | 19,769,782 | -65,235 | 0.9967 | 1.0341 | +0.0505 |
| kitchen | 1 | 19,761,605 | 19,761,366 | -239 | 1.0000 | 1.0377 | +0.0984 |
| room | 0 | 15,813,552 | 15,824,499 | +10,947 | 1.0007 | 1.0580 | +0.0333 |
| room | 1 | 15,789,345 | 15,804,434 | +15,089 | 1.0010 | 1.0586 | +0.0616 |
| truck | 0 | 22,373,879 | 22,722,588 | +348,709 | 1.0156 | 1.0556 | +0.0157 |
| truck | 1 | 22,320,212 | 22,714,598 | +394,386 | 1.0177 | 1.0583 | +0.0588 |
| drjohnson | 0 | 30,456,282 | 31,485,677 | +1,029,395 | 1.0338 | 1.0599 | -0.0338 |
| drjohnson | 1 | 30,385,050 | 31,466,294 | +1,081,244 | 1.0356 | 1.0618 | +0.0201 |
| playroom | 0 | 22,722,592 | 24,256,979 | +1,534,387 | 1.0675 | 1.0796 | +0.1050 |
| playroom | 1 | 22,659,532 | 24,246,040 | +1,586,508 | 1.0700 | 1.0815 | +0.0505 |

- **Before fine-tuning OGC's row is larger on every scene and process** (ratio 1.0341 to 1.0815).
- **After fine-tuning it is still larger on five scenes in both processes** (bonsai, room, truck, drjohnson, playroom),
  **smaller on counter in both, and smaller on kitchen in both** (by 65,235 bytes in one process and by 239 bytes,
  ratio 1.0000, in the other). The ratio after fine-tuning is 0.9850 to 1.0700.
- **There is no rate-matched value after fine-tuning:** only the j = 0 processes fine-tune, so there is one point per
  row and no curve. The after-fine-tuning difference (section 19) is at these bytes, not at equal rate.
- drjohnson's seed-0 process is the only one where `ogc_gram_ft` is below `c3dgs_ft` in PSNR, at 3.4% more bytes.

### What the quantizer records show (report-only, Amendment 18 note 2)

Every fine-tuned row records the colour quantizers' scale and zero point at its save (`qa_at_save`), its codebook's
range against the int8 grid (`table_range`) and its int8 codebook's use (`codebook_int8`); every unfine-tuned row
records the first two. Per scene, AC part (`features_rest`), the two j = 0 processes:

| Scene | `ogc_gram`: `features_rest` bytes after / before fine-tuning | Values outside the AC grid, before / after | AC grid scale, after / before | `c3dgs`: `features_rest` after / before | `c3dgs`: AC grid scale, after / before |
|---|---|---|---|---|---|
| bonsai | -15.0% | 47 / 1 | 1.82-1.83 | +0.2% | 1.11 |
| counter | -25.9% | 94 / 1 | 2.83-2.84 | -0.4% | 1.12-1.13 |
| kitchen | -22.1% | 110 / 1 | 2.44 | +0.2% | 1.10 |
| room | -24.7% | 57 / 0-1 | 2.39-2.40 | +5.8% | 0.93-0.95 |
| truck | -25.1% | 96 / 1 | 2.46-2.47 | +3.7% | 0.99 |
| drjohnson | -23.5% | 85 / 1 | 2.57-2.58 | +2.7% | 1.02-1.03 |
| playroom | -10.0% | 41 / 1 | 1.58-1.59 | +3.6% | 0.97-0.99 |

**What the records show directly:**
- **Before fine-tuning, OGC's AC codebook extends past C3DGS's AC int8 grid** on every scene (41 to 110 of its values
  outside, clamped at the save). C3DGS's own codebook lies inside its grid before and after fine-tuning.
- **Fine-tuning re-fits OGC's AC grid to its codebook:** the grid's scale grows by 1.58 to 2.84 times and afterwards 0 to
  1 value lies outside it. C3DGS's scale moves by 0.93 to 1.13 times.
- **OGC's `features_rest` compresses smaller after fine-tuning** (-25.9% to -10.0%); C3DGS's changes by -0.4% to +5.8%.
- **The labels survive** in every fine-tuned row, so the codewords used do not change (4,096 for OGC). OGC's int8
  codebook keeps 4,096 distinct codewords (4,095 in one process), with at most 2 of its 184,320 AC values and at
  most 3 of its 12,288 DC values at the int8 limits.
  OGC's codebook before fine-tuning is the same in both j = 0 processes (its seed is fixed).

**Inferred, not recorded:** that the coarser AC step (the larger scale) is what makes OGC's `features_rest` cheaper,
and that it costs precision. The records show the step and the bytes; they do not separate the step's effect on PSNR
from the rest of fine-tuning, so they do not show why OGC's lead shrinks.

### The paper's Table 12 (partial; exploratory, not pre-registered)

`kaggle/RELATED_WORK_OGC.md` holds the OGC paper's Table 12 (arXiv 2609.28997, C3DGS after fine-tuning) only where it
noted a case against the matrix; it does not hold each scene's pair of the reproduction and the matrix. For the four
scenes E5 shares with the paper, the values it holds, next to E5's under C3DGS's own evaluation (dB, mean of the two
j = 0 processes):

| Scene | The paper's Table 12, as `RELATED_WORK_OGC.md` quotes it | E5, C3DGS's evaluation |
|---|---|---|
| bonsai | their reproduction of C3DGS's VQ: 31.38 | `c3dgs_ft`: 31.44 |
| counter | their reproduction of C3DGS's VQ: 28.66 | `c3dgs_ft`: 28.63 |
| kitchen | the matrix A_i, 4,096 entries: 30.44 | `ogc_gram_ft`: 30.46 |
| room | the matrix A_i, 4,096 entries: 31.13 | `ogc_gram_ft`: 31.19 |

- **Not a side-by-side of the gain:** each scene has one of the two values, so no per-scene difference can be set
  against the paper's. Both sides use C3DGS's evaluation on INRIA's checkpoints, but the paper's runs are one each with
  no seed set, its C3DGS commit is not pinned, and its VQ ridge is not stated (`RELATED_WORK_OGC.md`, open questions);
  ours are C3DGS at `2a234af5` with this project's deviations.

### C3DGS's own evaluation against protocol ii (report-only; the comparison exploratory)

C3DGS's evaluation (`c3dgs_PSNR`) minus protocol ii (`PSNR_ii`) over each scene's 24 compressed rows, mean (range); and
`ogc_gram` minus `c3dgs` at j = 0 before and after fine-tuning, under C3DGS's evaluation / under protocol ii (dB):

| Scene | Gap, mean (range) | Before fine-tuning: C3DGS's / protocol ii | After: C3DGS's / protocol ii |
|---|---|---|---|
| bonsai | 0.167 (+0.143 to +0.241) | +0.6610 / +0.6621 | +0.1322 / +0.1023 |
| counter | 0.016 (+0.005 to +0.046) | +0.4495 / +0.4491 | +0.1001 / +0.0902 |
| kitchen | 0.429 (+0.297 to +0.471) | +0.6333 / +0.6312 | +0.1087 / +0.0744 |
| room | 0.021 (-0.006 to +0.062) | +0.5336 / +0.5404 | +0.0508 / +0.0474 |
| truck | 0.014 (-0.012 to +0.023) | +0.2491 / +0.2484 | +0.0264 / +0.0373 |
| drjohnson | 0.035 (+0.019 to +0.060) | +0.4395 / +0.4469 | +0.0091 / -0.0069 |
| playroom | 0.007 (-0.009 to +0.040) | +0.6773 / +0.6895 | +0.0753 / +0.0777 |

- **The protocol gap is scene-dependent, not a constant offset:** kitchen and bonsai read higher under C3DGS's
  evaluation; on the other five the two agree within 0.007 to 0.035 dB on average. On train (E5p, `8eadc81e`) the gap is
  0.475 dB (0.367 to 0.512), and E3q's 0.410-0.523 dB (section 14) was also train. **So train's gap does not carry over
  to E5's scenes.** The files do not say why.
- **The comparison of rows does not depend on the protocol:** before fine-tuning `ogc_gram` - `c3dgs` averages +0.5205
  dB under C3DGS's evaluation against +0.5239 under protocol ii (section 19), positive on every scene under both; after
  fine-tuning +0.0718 dB under C3DGS's evaluation.

### SSIM and LPIPS (report-only; BD on them exploratory, not pre-registered)

At j = 0, protocol ii's SSIM and LPIPS of the three primary rows, `c3dgs` / `ogc_scalar` / `ogc_gram`:

| Scene | SSIM | LPIPS |
|---|---|---|
| bonsai | 0.9172 / 0.9213 / 0.9268 | 0.2290 / 0.2247 / 0.2177 |
| counter | 0.8806 / 0.8871 / 0.8927 | 0.2279 / 0.2219 / 0.2151 |
| kitchen | 0.8924 / 0.8974 / 0.9041 | 0.1571 / 0.1523 / 0.1449 |
| room | 0.8980 / 0.9042 / 0.9085 | 0.2447 / 0.2377 / 0.2313 |
| truck | 0.8539 / 0.8572 / 0.8639 | 0.1727 / 0.1693 / 0.1605 |
| drjohnson | 0.8829 / 0.8878 / 0.8900 | 0.2704 / 0.2645 / 0.2589 |
| playroom | 0.8902 / 0.8978 / 0.9000 | 0.2655 / 0.2559 / 0.2511 |

**Exploratory:** E5's BD fit (`g2.bd_psnr_scaled`, the same three seed-0 points) with SSIM or LPIPS in place of PSNR; for
LPIPS lower is better, so a negative value favours `ogc_gram`:

| Scene | `ogc_gram` against `c3dgs`: BD-SSIM | BD-LPIPS | `ogc_gram` against `ogc_scalar`: BD-SSIM | BD-LPIPS |
|---|---|---|---|---|
| bonsai | +0.0070 | -0.0082 | +0.0043 | -0.0054 |
| counter | +0.0088 | -0.0096 | +0.0045 | -0.0055 |
| kitchen | +0.0081 | -0.0084 | +0.0050 | -0.0055 |
| room | +0.0074 | -0.0097 | +0.0035 | -0.0051 |
| truck | +0.0062 | -0.0078 | +0.0046 | -0.0062 |
| drjohnson | +0.0050 | -0.0083 | +0.0017 | -0.0045 |
| playroom | +0.0068 | -0.0103 | +0.0017 | -0.0039 |
| mean | +0.0071 | -0.0089 | +0.0036 | -0.0052 |

- **SSIM and LPIPS agree with PSNR in sign on every scene,** at j = 0 and in BD, for both pairs.

### Time per row (report-only, Amendment 17 b)

Seconds, mean over the scene's four processes: C3DGS's own colour VQ (the `c3dgs` row's time); OGC's VQ call
(`ogc_time_s`) for `ogc_plain` / `ogc_scalar` / `ogc_gram` / `ogc_gram_ours`; one fine-tuned row (5,000 iterations,
mean of the four); and the whole C3DGS process:

| Scene | C3DGS's VQ | OGC's VQ: plain / scalar / gram / ours | Fine-tuning, one row | Process |
|---|---|---|---|---|
| bonsai | 130.3 | 28.1 / 28.6 / 29.1 / 28.3 | 554.6 | 1,421.5 |
| counter | 126.7 | 26.2 / 27.1 / 27.3 / 26.4 | 600.9 | 1,359.2 |
| kitchen | 130.3 | 43.3 / 44.1 / 44.1 / 43.9 | 698.4 | 1,579.0 |
| room | 128.4 | 33.6 / 34.4 / 34.2 / 34.1 | 594.1 | 1,478.3 |
| truck | 134.6 | 57.6 / 58.4 / 58.3 / 58.2 | 365.2 | 1,222.3 |
| drjohnson | 138.1 | 85.8 / 86.4 / 85.9 / 85.9 | 590.0 | 1,637.2 |
| playroom | 136.3 | 66.3 / 67.0 / 67.3 / 66.8 | 500.1 | 1,409.0 |

- **OGC's VQ took 0.22 to 0.62 times C3DGS's own** on a T4 (OGC's chunk 25,000, 15 iterations; C3DGS's minibatch VQ).
  Neither includes the 16 x 16 metric, which the job computes once per scene before the processes (the GN pass); its
  time is not per row.

### What section 20 settles, and what it does not

- **Settled (descriptive):** OGC's rows use all 4,096 codewords and C3DGS's VQ a fraction of them, and OGC's extra bytes
  are mostly its indices; fine-tuning narrows the byte gap on every scene and reverses it on counter and kitchen, so
  the after-fine-tuning comparison is at unequal bytes on five scenes; fine-tuning re-fits OGC's AC grid to its
  codebook; the lead holds under C3DGS's own evaluation and in SSIM and LPIPS.
- **Not settled:** a rate-matched comparison after fine-tuning (no curve); why OGC's lead shrinks with fine-tuning (the
  quantizer records show the grid and the bytes, not the cause); a per-scene comparison with the paper's gain; why the
  protocol gap is large on kitchen and bonsai only.

## 21. E6 part (b): fine-tuning curves on E5's seven scenes (pre-registered) — part (b) passes: after C3DGS's fine-tuning, OGC's VQ leads C3DGS's own by 0.0425 dB BD-PSNR at equal rate, positive on 6 of 7 scenes

**E6 part (b) is the test Amendment 19 c pre-registered** (`f7716485`, with note 1, its erratum and note 2, all written
before any E6 run).
- **The scenes and checkpoints:** INRIA's 30k checkpoints of E5's seven scenes.
- **The processes:** four per scene, as E5's (j = 0 with seeds 0 and 1, j = -1 and j = +1 with seed 0). Each forks
  C3DGS's process at the colour VQ and computes C3DGS's own VQ (`c3dgs`) and OGC's `gram_kmeans` with the Gram metric
  (`ogc_gram`).
- **New against E5: every process fine-tunes both rows** (`c3dgs_ft`, `ogc_gram_ft`; 5,000 iterations), so the
  fine-tuned rows have a curve over the three colour thresholds.
- **The sources:** every number comes from the three part (b) session bundles, `kaggle/gn_e6/S1/gn6/` (`87cc6a59`),
  `kaggle/gn_e6/S2/gn6/` (`94551278`) and `kaggle/gn_e6/S3/gn6/` (`13a95aa1`). Each scene is read from the session that
  ran it, and later bundles carry it byte-identical. E5's bundles are used for E5's P1. Nothing here is from E5's own
  rows except where E5 is named.

### The verdict (Amendment 19 c)

**E6 part (b) passes as pre-registered (Amendment 19 c).** Over E5's seven gate scenes, the equal-rate BD-PSNR of
fine-tuned OGC (`ogc_gram_ft`) against fine-tuned C3DGS (`c3dgs_ft`), over the three colour thresholds, has
`P_bar` = 0.0425 dB; it is positive on 6 of 7 scenes (5 required), and `P_bar` = 4.9 x `SE_noise`, where `SE_noise`
is the j = 0 seed-pair noise only (criterion 3). The hypothesis was formed after E5's results; part (b) is a
pre-registered test on E5's scenes, not a held-out claim.

The tool (`bench/gn/e6.py b`, over the three bundles) printed:

```
E6 part (b): PASS (n = 7; dropped -; no incomplete reason)
  P_FT: P_bar 0.04249073118821539, positive 6 of 7 (need 5), SE_noise 0.008700929983529681, pass True; missing P -
```

Per scene (dB; P_FT rounded to 9 decimals as Note 2 C7 compares it; `D_sp` the fine-tuned pair's protocol ii difference
at j = 0 with seed p; `D_s` their mean; `v_s` the sum of squared deviations):

| Scene | P_FT | `D_sp`, seed 0 | `D_sp`, seed 1 | `D_s` | `v_s` |
|---|---|---|---|---|---|
| bonsai | 0.062187712 | +0.079084 | +0.091531 | +0.085308 | 7.75e-05 |
| counter | 0.105805442 | +0.112069 | +0.036106 | +0.074087 | 2.89e-03 |
| kitchen | 0.012493186 | +0.083968 | +0.021124 | +0.052546 | 1.97e-03 |
| room | 0.056026648 | +0.069505 | +0.008662 | +0.039084 | 1.85e-03 |
| truck | 0.017281080 | +0.032199 | +0.031499 | +0.031849 | 2.45e-07 |
| drjohnson | -0.004616264 | +0.023915 | -0.011068 | +0.006424 | 6.12e-04 |
| playroom | 0.048257314 | +0.080564 | +0.074441 | +0.077502 | 1.87e-05 |

| | P_FT |
|---|---|
| `P_bar` (n = 7) | 0.042490731 |
| `SD_pool` | 0.032555899 |
| `SE_noise` = `SD_pool` / sqrt(14) | 0.008700930 |
| 2 x `SE_noise` | 0.017401860 |
| scenes with P_FT > 0, against (7n + 9) // 10 | 6 (5 needed) |
| criteria 1-3 (`P_bar` > 0; the count; `P_bar` > 2 x `SE_noise`) | all hold |

- **Not `incomplete`:** n = 7, no scene dropped, no primary row (`c3dgs_ft`, `ogc_gram_ft`) missing and no P_FT missing.
- **Not `fail`:** all three criteria hold.
- **One scene is below 0:** drjohnson (-0.004616 dB).
- **`SE_noise` is seed noise only:** the spread of the fine-tuned pair's difference between the two j = 0 processes,
  pooled over the scenes. It does not include how P_FT varies from scene to scene (section 22 a).

### How the numbers are computed, and three sources that agree

- **The curves:** each is a fine-tuned row's protocol ii test PSNR against log10 of its `.npz` bytes at j = -1, 0 and +1
  (seed 0, one process per point), fitted by the parabola through the three points. P_FT averages the difference of the
  two parabolas over the shared range of log10 bytes (19 c; E5's P1 with the fine-tuned rows).
- **Three sources:** the tool (`bench/gn/e6.py b`, through `bench/gn/e5.py`'s functions), each session's own
  `per_scene_parts` (`gn5_summary_<session>.json`) and a separate `numpy.polyfit` recompute from the CSVs that imports
  none of `e6.py`, `e5.py` or `g2.py` (`bench/gn/check_s21.py`). They agree as follows (largest absolute difference
  among the three, per scene):

| Scene | Session | P_FT | P1 replicated |
|---|---|---|---|
| bonsai | S3 | 2e-12 | 4e-13 |
| counter | S1 | 2e-12 | 7e-12 |
| kitchen | S3 | 3e-13 | 3e-12 |
| room | S2 | 3e-12 | 4e-12 |
| truck | S1 | 2e-12 | 5e-12 |
| drjohnson | S2 | 3e-12 | 8e-12 |
| playroom | S1 | 2e-12 | 1e-11 |

  `D_sp` is identical in all three, and so are `P_bar`, `SD_pool` and `SE_noise` to 9 decimals.

### Secondaries (Amendment 19 c; descriptive, no bars)

**1. P1 replicated (report only):** BD-PSNR(`ogc_gram` against `c3dgs`) over the same processes' unfine-tuned rows,
beside E5's P1 (section 19). It does not re-judge E5.

| Scene | E6, P1 replicated | E5, P1 | Difference |
|---|---|---|---|
| bonsai | 0.4817 | 0.4841 | -0.0024 |
| counter | 0.3197 | 0.3192 | +0.0004 |
| kitchen | 0.4073 | 0.4111 | -0.0038 |
| room | 0.3914 | 0.3869 | +0.0045 |
| truck | 0.1484 | 0.1486 | -0.0002 |
| drjohnson | 0.2757 | 0.2765 | -0.0008 |
| playroom | 0.4651 | 0.4644 | +0.0007 |

`P_bar` 0.3556 dB (E5: 0.3558), positive on 7 of 7, `SE_noise` 0.0030; E5's three criteria hold as a description.

**2. The bytes after fine-tuning, per point, and BD-rate.** `ogc_gram_ft`'s `.npz` bytes over `c3dgs_ft`'s, at
j = -1, j = 0 (seed 0), j = 0 (seed 1) and j = +1, and the same ratio before fine-tuning (`ogc_gram` over `c3dgs`):

| Scene | After fine-tuning | Before |
|---|---|---|
| bonsai | 0.9433 / 1.0097 / 1.0110 / 1.0356 | 1.0248 / 1.0417 / 1.0422 / 1.0547 |
| counter | 0.9209 / 0.9852 / 0.9851 / 1.0365 | 1.0284 / 1.0464 / 1.0470 / 1.0614 |
| kitchen | 0.9546 / 0.9966 / 1.0001 / 1.0349 | 1.0193 / 1.0345 / 1.0377 / 1.0443 |
| room | 0.9558 / 0.9997 / 1.0009 / 1.0580 | 1.0386 / 1.0580 / 1.0586 / 1.0732 |
| truck | 0.9557 / 1.0221 / 1.0245 / 1.0443 | 1.0417 / 1.0556 / 1.0583 / 1.0635 |
| drjohnson | 0.9757 / 1.0349 / 1.0363 / 1.0629 | 1.0433 / 1.0599 / 1.0618 / 1.0686 |
| playroom | 0.9966 / 1.0667 / 1.0698 / 1.0785 | 1.0600 / 1.0796 / 1.0815 / 1.0904 |

- **Before fine-tuning** OGC's row is larger at every point.
- **After fine-tuning** it is smaller at j = -1 on every scene (0.9209-0.9966) and larger at j = +1 on every scene
  (1.0349-1.0785).

BD-rate(`ogc_gram_ft` against `c3dgs_ft`), with the same fit (log10 bytes as a parabola in PSNR, averaged over the
shared PSNR range), and that shared PSNR range (dB):

| Scene | BD-rate | Shared PSNR range |
|---|---|---|
| bonsai | -8.60% | 0.3084 |
| counter | -14.67% | 0.2782 |
| kitchen | -3.73% | 0.2950 |
| room | +59.04% (overlap < 0.1 dB, not interpretable) | 0.0537 |
| truck | -6.57% (overlap < 0.1 dB, not interpretable) | 0.0759 |
| drjohnson | +0.51% (overlap < 0.1 dB, not interpretable) | 0.0419 |
| playroom | -9.87% (overlap < 0.1 dB, not interpretable) | 0.0042 |

- **Four scenes have a shared PSNR range below 0.1 dB.** Their BD-rate integrates bytes over a sliver of PSNR and is not
  interpretable.
- **Every BD-PSNR is defined:** the byte ranges overlap on every scene.

**3. The quantizer records** (Amendment 18 note 2):
- **Present:** all 56 fine-tuned rows carry `qa_at_save`, `table_range` and `codebook_int8` in each scene's
  `gn5_results_<scene>.csv`, and every unfine-tuned row `qa_at_save` and `table_range`. The labels survive in every
  fine-tuned row.
- **AC grid scale:** in every process, `ogc_gram_ft`'s `rest_scale` is 1.59 to 3.16 times `ogc_gram`'s, `c3dgs_ft`'s
  0.80 to 1.13 times `c3dgs`'s (section 22 e).

### How the sessions ran

| Session | gsplat commit | Scenes, in the order run | Jobs (s) |
|---|---|---|---|
| S1 | `8f8295d5` | playroom, counter, truck | 7,020 / 8,085 / 6,015 |
| S2 | `9371e81f` | drjohnson, room | 8,805 / 8,850 |
| S3 | `aaf7560b` | kitchen, bonsai | 10,095 / 8,115 |

- **Three Kaggle sessions on 2x T4,** one notebook each ("E6 OGC FT-curves S1" to "S3"), one scene at a time (note 1).
  Between the sessions only `kaggle/HANDOFF.md` and the earlier sessions' data changed. The notebooks are byte-identical
  to those of the dry run (`3fb985b4`).
- **One Kaggle image throughout** (each row's `image`), so no curve or j = 0 pair spans images.
- **OGC's code came from its URL** (HEAD `49ccae72`) in every session. C3DGS is at `2a234af5`.
- **Every scene ran cleanly:**
  - 17 rows, all `ok`;
  - each process once, on the scene's start device (drjohnson's images on the CPU, the others' on the GPU);
  - no out-of-memory, deferral, deadline cut, rerun, deviation, or failed or skipped step.

### What section 21 settles, and what it does not

- **Settled, as pre-registered:** on E5's seven scenes, inside C3DGS, after its fine-tuning, OGC's VQ beats C3DGS's own
  at equal rate over three colour thresholds (P_FT, `P_bar` 0.0425 dB, 6 of 7 scenes, above 2 x `SE_noise`). This is
  the rate-matched value after fine-tuning that section 20 lacked.
- **Not settled, or limits:**
  - part (b) is not a held-out test: the hypothesis came from E5's results on these scenes (19 c's disclosure);
  - `SE_noise` is seed noise from the j = 0 pair only;
  - BD over three points is a parabola through them, so each P_FT rests on six measurements;
  - the BD-rate secondary is not interpretable on four scenes;
  - seven scenes, INRIA's checkpoints, K = 4,096, one GPU type and one Kaggle image.

## 22. E6 part (b), descriptive (not pre-registered; from part (b)'s committed bundles, no new run) — P_FT holds when any one scene is left out, it is not made by where the bytes fall, and fine-tuning's re-fit of OGC's AC quantizer is now recorded directly

**What this section is:**
- **Its sources:** measures read from the three part (b) bundles (`kaggle/gn_e6/S1/gn6/` to `S3/gn6/`; section 21) and,
  for the cross-run comparison, E5's bundles.
- **Its status:** nothing here was pre-registered, and nothing changes section 21's verdict. Each item is labelled
  **descriptive, not pre-registered**.
- **Rows:** "seed 0" means the j = -1, 0 and +1 processes' rows; j = 0 values with both seeds are named so.

### a. Spread across scenes and leave-one-out (descriptive, not pre-registered)

The across-scene SD of P_FT is 0.0373 dB (n - 1), so t = 3.0 over the seven scenes; criterion 3's `SE_noise` is seed
noise and does not measure this.

Leaving each scene out in turn, with `SE_noise` recomputed over the six left:

| Left out | `P_bar` | `SE_noise` | 2 x `SE_noise` | `P_bar` / `SE_noise` | Positive | Criteria 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| bonsai | 0.039208 | 0.010098 | 0.020196 | 3.88 | 5 of 6 (5 needed) | yes / yes / yes |
| counter | 0.031938 | 0.007936 | 0.015871 | 4.02 | 5 of 6 (5 needed) | yes / yes / yes |
| kitchen | 0.047490 | 0.008696 | 0.017392 | 5.46 | 5 of 6 (5 needed) | yes / yes / yes |
| room | 0.040235 | 0.008794 | 0.017588 | 4.58 | 5 of 6 (5 needed) | yes / yes / yes |
| truck | 0.046692 | 0.010151 | 0.020302 | 4.60 | 5 of 6 (5 needed) | yes / yes / yes |
| drjohnson | 0.050342 | 0.009723 | 0.019447 | 5.18 | 6 of 6 (5 needed) | yes / yes / yes |
| playroom | 0.041530 | 0.010138 | 0.020277 | 4.10 | 5 of 6 (5 needed) | yes / yes / yes |

- **Every case passes all three criteria.** 6 of the 7 cases meet the count with exactly 5: one more negative scene would
  fail criterion 2 there.

### b. P_FT against P1 replicated (descriptive, not pre-registered)

**The ratio of the means** is 0.0425 / 0.3556 = 0.1195. Per scene:

| Scene | P_FT | P1 replicated | P_FT / P1 |
|---|---|---|---|
| bonsai | +0.0622 | 0.4817 | +0.129 |
| counter | +0.1058 | 0.3197 | +0.331 |
| kitchen | +0.0125 | 0.4073 | +0.031 |
| room | +0.0560 | 0.3914 | +0.143 |
| truck | +0.0173 | 0.1484 | +0.116 |
| drjohnson | -0.0046 | 0.2757 | -0.017 |
| playroom | +0.0483 | 0.4651 | +0.104 |

- **Per scene the ratio runs from -0.017 to +0.331,** so the ratio of the means is not a property of each scene.
- **The two values integrate over different byte ranges:** fine-tuning moves OGC's bytes. For example,
  kitchen's P1 averages over 17,458,383-29,581,448 bytes and its P_FT over 17,281,932-28,218,449.
- **The ratio compares two equal-rate measures, each over its own range.** It is not "the share of the unfine-tuned
  lead that survives" at any one rate.

### c. A same-bytes-per-j counterfactual (descriptive, not pre-registered; a counterfactual, not equal rate)

`ogc_gram_ft`'s bytes are replaced by `c3dgs_ft`'s at the same j, and its PSNR is kept.
- **Well posed:** the two curves then share their three x points, so the BD value is the mean, over `c3dgs_ft`'s
  log10-byte span, of the parabola through the three per-j PSNR differences.
- **Not equal rate:** it pairs OGC's PSNR with bytes OGC did not produce.

| Scene | P_FT | Same bytes per j | P_FT minus same bytes |
|---|---|---|---|
| bonsai | +0.062188 | +0.066208 | -0.004020 |
| counter | +0.105805 | +0.093180 | +0.012625 |
| kitchen | +0.012493 | +0.014282 | -0.001789 |
| room | +0.056027 | +0.065015 | -0.008989 |
| truck | +0.017281 | +0.023202 | -0.005921 |
| drjohnson | -0.004616 | +0.002711 | -0.007328 |
| playroom | +0.048257 | +0.056112 | -0.007855 |

- **Byte placement does not produce P_FT:** with the bytes made equal per j the mean is +0.0458 dB against
  `P_bar` +0.0425 dB.

### d. The PSNR difference at the same j rises with j (descriptive, not pre-registered)

`ogc_gram_ft` minus `c3dgs_ft` in protocol ii's PSNR (dB), seed 0, at j = -1 / 0 / +1:

| Scene | j = -1 / 0 / +1 |
|---|---|
| bonsai | +0.0228 / +0.0791 / +0.1977 |
| counter | +0.0082 / +0.1121 / +0.1874 |
| kitchen | -0.1189 / +0.0840 / +0.3788 |
| room | -0.0058 / +0.0695 / +0.2244 |
| truck | -0.0012 / +0.0322 / +0.0606 |
| drjohnson | -0.0419 / +0.0239 / +0.0768 |
| playroom | +0.0037 / +0.0806 / +0.1203 |

- **It rises from j = -1 to j = +1 on all seven scenes:** j = -1 -0.119 to +0.023, j = 0 +0.024 to +0.112, j = +1
  +0.061 to +0.379.
- **Caveat: the two rows do not have the same bytes at a point.** At j = +1 `ogc_gram_ft` has 3.5% to 7.9% more bytes,
  and at j = -1 0.3% to 7.9% fewer (section 21, secondary 2). So this is not a rate-matched trend.

### e. Fine-tuning re-fits the int8 AC quantizer (descriptive, not pre-registered)

Over all four processes of the seven scenes, the AC grid's scale (`rest_scale` of `qa_at_save`, after over before
fine-tuning) and the `.npz` change:
- **The scale:** `ogc_gram_ft` x 1.59 to 3.16; `c3dgs_ft` x 0.80 to 1.13.
- **The `.npz`:** `ogc_gram` -10.68% to -0.63%; `c3dgs` -0.31% to +1.01%.
- **Where the bytes go:** OGC's codebook extends past the int8 grid set before fine-tuning (section 20). Fine-tuning
  widens OGC's grid, and its `features_rest` compresses smaller; C3DGS's grid barely moves.
- **This is the mechanism sections 18 and 20 inferred,** now read directly from the records Amendment 18 note 2 added.
  The records show the grid and the bytes; they do not separate the grid's effect on PSNR from the rest of fine-tuning.

### f. Cross-run noise against E5 (descriptive, not pre-registered)

`D_s` of the fine-tuned pair at j = 0, in E6 and in E5 (separate runs on the same scenes and checkpoints):

| Scene | E6 `D_s` | E5 `D_s` | E6 minus E5 |
|---|---|---|---|
| bonsai | +0.08531 | +0.10227 | -0.01696 |
| counter | +0.07409 | +0.09017 | -0.01609 |
| kitchen | +0.05255 | +0.07443 | -0.02188 |
| room | +0.03908 | +0.04745 | -0.00836 |
| truck | +0.03185 | +0.03727 | -0.00542 |
| drjohnson | +0.00642 | -0.00686 | +0.01329 |
| playroom | +0.07750 | +0.07775 | -0.00025 |

- **The mean difference is -0.0080 and its SD 0.0120,** so the SD divided by sqrt(2) is 0.0085, against `SD_pool`
  0.0326. Across runs the pair's mean moves less than the seed pair's spread within a run.
- **Rows outside E5's seed spread.** Each j = 0 row (56 rows) compared with E5's same row, against E5's own seed-0 minus
  seed-1 spread for that row kind. `geometry_sha1` differs on every row; the quantizer state before fine-tuning is
  identical on every unfine-tuned row.
  - **Bytes, `ogc_gram_ft` only** (seed 0 / seed 1, against E5's spread), through a different AC grid after fine-tuning:
    - bonsai +20,749 / +13,052 against 445;
    - kitchen -19,239 / -12,857 against 8,416;
    - truck +145,273 / +147,929 against 7,990;
    - drjohnson +29,308 / +32,777 against 19,383;
    - playroom -14,300 against 10,939.
  - **PSNR, 12 rows:**
    - counter `ogc_gram` seed 1 +0.00126 against 0.00075;
    - kitchen `ogc_gram` seed 0 -0.04692 against 0.03813;
    - kitchen `c3dgs_ft` seed 0 -0.12635 against 0.08568;
    - kitchen `ogc_gram_ft` seed 0 -0.09288 against 0.03783;
    - kitchen `ogc_gram_ft` seed 1 -0.04648 against 0.03783;
    - room `ogc_gram` seed 0 +0.00583 against 0.00031;
    - room `ogc_gram` seed 1 +0.00854 against 0.00031;
    - drjohnson `ogc_gram` seed 0 -0.00739 against 0.00277;
    - drjohnson `c3dgs_ft` seed 0 -0.02932 against 0.01106;
    - drjohnson `c3dgs_ft` seed 1 +0.01839 against 0.01106;
    - playroom `ogc_gram` seed 0 +0.00351 against 0.00132;
    - playroom `ogc_gram` seed 1 +0.00239 against 0.00132.
  - **Why `ogc_gram`'s rows go outside so often:** E5's `ogc_gram` rows in the two seeds share OGC's fixed seed, so E5's
    spread for that row understates the variation between runs, whose geometry differs.

### g. Mechanics notes (descriptive, not pre-registered)

- **PSNR not monotone in j** (seed 0, protocol ii unless named):
  - playroom's `ogc_gram`: before fine-tuning j = 0 (29.8254) is below j = +1 (29.8269); after it j = +1 (30.0429) is
    above j = 0 (30.0174) and j = -1 (30.0252);
  - drjohnson's `ogc_gram_ft` rises with j: 28.8761 / 28.9071 / 28.9230, and so under C3DGS's evaluation (28.9261 /
    28.9299 / 28.9511);
  - room's `ogc_gram_ft`: j = 0 (31.2238) above j = +1 (31.2223) under protocol ii, but below it under C3DGS's evaluation
    (31.2292 against 31.2361).
- **The gap between C3DGS's evaluation and protocol ii matches E5's and section 20's**, median (range) over each scene's
  compressed rows:
  - kitchen: 0.4597 (0.3213 to 0.4723), E5 0.4414 (0.2965 to 0.4709);
  - bonsai: 0.1777 (0.1423 to 0.2589), E5 0.1575 (0.1428 to 0.2406).
- **A stale label, kept:** the attempt file of S1 to S3 names "PREREG_GN.md Amendment 19; note 1 and its erratum" and
  omits note 2. The notebooks were built before note 2, and were not rebuilt so that the three sessions ran the same
  code.

### What section 22 settles, and what it does not

- **Descriptive only:**
  - P_FT survives leaving out any one scene;
  - it is about one eighth of P1 replicated as a ratio of means, but not per scene;
  - equalising the bytes per j does not remove it;
  - fine-tuning's re-fit of OGC's AC grid is recorded directly;
  - across runs the pair's mean at j = 0 moves less than `SD_pool`.
- **Not settled:**
  - why OGC's lead shrinks with fine-tuning (the records show the grid and the bytes, not the cause);
  - BD's own noise (one process per point);
  - the cause of the protocol gap on kitchen and bonsai.

## 23. E6 part (a), descriptive (Amendment 19 b; no criterion) — all three predictions held on flowers, treehill and train; P_FT was negative on treehill and train, and train's is not interpreted

Part (a) is descriptive: Amendment 19 applies no criterion to it (L3434–3435). On flowers, treehill and train, all three
pre-registered predictions held as written. Prediction 3 (P_FT below P1) held on treehill and train with P_FT negative
there (-0.026, -0.007). Train's P_FT is dominated by fine-tuning noise (replacing its j = 0 fine-tuned point with E5p's
changes it by 0.23 dB) and is not interpreted; treehill's stays negative with j = 0 seed 1 (-0.042). Flowers' P_FT was
positive (+0.034). Train's unfine-tuned BDs are stable across runs (P1 +0.0005 against E5p's); it is the only part (a)
scene with an earlier run.

- **The scenes and checkpoints:** INRIA's 30k checkpoints of flowers, treehill and train, all development scenes
  (Amendment 19 b), none a gate scene.
- **The processes:** four per scene (j = 0 with seeds 0 and 1, j = -1 and j = +1 with seed 0), each with E5's rows
  (`c3dgs`, `ogc_plain`, `ogc_scalar`, `ogc_gram`, `ogc_gram_ours`) and both fine-tuned rows (`c3dgs_ft`, `ogc_gram_ft`;
  5,000 iterations).
- **The sources:** the two part (a) session bundles, `kaggle/gn_e6/S4/gn6/` (`9ce9b36e`: flowers, train) and
  `kaggle/gn_e6/S5/gn6/` (`6ff4877e`: treehill, with S4's two scenes carried byte-identical). For the cross-run items,
  E5p attempt 2's train rows (`8eadc81e`); for the gate scenes' ranges, the part (b) bundles (section 21).

### What Amendment 19 b pre-specified (`kaggle/PREREG_GN.md` L3472–3480, verbatim)

> **Predictions** (written before any E6 data and checked after it, per scene; not criteria):
> 1. **P1 > 0:** BD-PSNR of `ogc_gram` against `c3dgs`, as Amendment 17 d computes it.
> 2. **P2 > 0:** BD-PSNR of `ogc_gram` against `ogc_scalar`.
> 3. **The BD-PSNR after fine-tuning is below P1:** BD-PSNR of `ogc_gram_ft` against `c3dgs_ft`, computed as P1 with the
>    fine-tuned rows' protocol ii PSNR and `.npz` bytes at j = -1, 0 and +1 (seed 0), is below the scene's P1.
>
> Each prediction is reported per scene as holding or not, with its values. A BD-PSNR that is missing (no shared byte
> range, Note 2 C2) makes its prediction "not checkable", reported so. None has a bar against noise, and none decides
> anything.

Amendment 19 e also lists, per scene, Amendment 17 d's secondaries: `ogc_scalar` - `ogc_plain` and `ogc_plain` - `c3dgs`,
each as BD-PSNR and as the paired j = 0 difference. The tool compares 9-decimal values: r(P1) > 0, r(P2) > 0 and
r(P_FT) < r(P1).

### The predictions

The tool (`bench/gn/e6.py a`, over every E6 bundle; only S4 and S5 hold part (a) scenes) printed:

```
E6 part (a), descriptive: 3 scenes; dropped -
  flowers: P1 0.1239132064489453, P2 0.06924976954330893, P_FT 0.034106008276629615; predictions {'P1_positive': True, 'P2_positive': True, 'ft_below_P1': True}
  treehill: P1 0.02506197418038251, P2 0.002488066754541963, P_FT -0.026188422564282634; predictions {'P1_positive': True, 'P2_positive': True, 'ft_below_P1': True}
  train: P1 0.129723405087498, P2 0.06493792256322709, P_FT -0.006561561332006164; predictions {'P1_positive': True, 'P2_positive': True, 'ft_below_P1': True}
```

BD-PSNR per scene (dB; each over the three seed-0 points), and each prediction:

| Scene | P1 | P2 | `ogc_scalar` vs `ogc_plain` | `ogc_plain` vs `c3dgs` | P_FT | Predictions 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| flowers | +0.123913 | +0.069250 | +0.068761 | -0.013664 | +0.034106 | held / held / held |
| treehill | +0.025062 | +0.002488 | +0.102726 | -0.077859 | -0.026188 | held / held / held |
| train | +0.129723 | +0.064938 | +0.008808 | +0.057308 | -0.006562 | held / held / held |

- **No value is missing,** so no prediction is "not checkable": every pair's byte ranges overlap.
- **Prediction 3 held on treehill and train with P_FT below 0,** and on flowers with P_FT positive and below P1.

The paired j = 0 differences, `D_s` (dB, the mean over the two j = 0 processes), in the same order (the last column is
`ogc_gram_ft` - `c3dgs_ft`):

| Scene | P1's pair | P2's pair | `ogc_scalar` - `ogc_plain` | `ogc_plain` - `c3dgs` | After fine-tuning |
|---|---|---|---|---|---|
| flowers | +0.2300 | +0.1254 | +0.0808 | +0.0238 | +0.0755 |
| treehill | +0.1071 | +0.0282 | +0.1250 | -0.0461 | -0.0250 |
| train | +0.1698 | +0.0785 | +0.0104 | +0.0810 | -0.0518 |

### BD-rates and their overlaps

Every BD-rate of part (a): the six pairs of the four unfine-tuned rows and the fine-tuned pair, with the shared PSNR
range (dB) and the shared log10-byte range as a fraction of the reference (second) curve's span. By section 21's
convention a BD-rate whose shared PSNR range is below 0.1 dB is shown but not interpretable.

| Scene | Pair | BD-rate | Shared PSNR range | Log-byte overlap | Status |
|---|---|---|---|---|---|
| flowers | plain vs c3dgs | +0.92% | 0.301 | 0.912 | interpretable |
| flowers | scalar vs c3dgs | -6.78% | 0.207 | 0.938 | interpretable |
| flowers | P1 (gram vs c3dgs) | -18.08% | 0.045 | 0.824 | not interpretable (overlap < 0.1 dB) |
| flowers | scalar vs plain | -7.60% | 0.214 | 0.987 | interpretable |
| flowers | gram vs plain | -18.76% | 0.051 | 0.910 | not interpretable (overlap < 0.1 dB) |
| flowers | P2 (gram vs scalar) | -12.16% | 0.087 | 0.884 | not interpretable (overlap < 0.1 dB) |
| flowers | P_FT (gram_ft vs c3dgs_ft) | -8.33% | 0.073 | 0.837 | not interpretable (overlap < 0.1 dB) |
| treehill | plain vs c3dgs | +9.68% | 0.170 | 0.902 | interpretable |
| treehill | scalar vs c3dgs | -9.37% | 0.081 | 0.918 | not interpretable (overlap < 0.1 dB) |
| treehill | P1 (gram vs c3dgs) | -11.93% | 0.037 | 0.808 | not interpretable (overlap < 0.1 dB) |
| treehill | scalar vs plain | -19.91% | 0.040 | 0.992 | not interpretable (overlap < 0.1 dB) |
| treehill | gram vs plain | undefined | 0.000 | 0.903 | undefined (no shared PSNR range) |
| treehill | P2 (gram vs scalar) | -1.83% | 0.046 | 0.887 | not interpretable (overlap < 0.1 dB) |
| treehill | P_FT (gram_ft vs c3dgs_ft) | +21.62% | 0.034 | 0.777 | not interpretable (overlap < 0.1 dB) |
| train | plain vs c3dgs | -12.57% | 0.178 | 0.954 | interpretable |
| train | scalar vs c3dgs | -15.07% | 0.153 | 0.956 | interpretable |
| train | P1 (gram vs c3dgs) | -36.10% | 0.016 | 0.918 | not interpretable (overlap < 0.1 dB) |
| train | scalar vs plain | -2.46% | 0.180 | 1.000 | interpretable |
| train | gram vs plain | -27.47% | 0.042 | 0.963 | not interpretable (overlap < 0.1 dB) |
| train | P2 (gram vs scalar) | -26.61% | 0.043 | 0.961 | not interpretable (overlap < 0.1 dB) |
| train | P_FT (gram_ft vs c3dgs_ft) | +78.95% | 0.137 | 0.774 | meets the convention; not interpreted (its fine-tuned points are noisy) |

Of part (a)'s 21 BD-rates, 8 have a shared PSNR range of at least 0.1 dB and are interpretable by section 21's
convention: flowers plain vs c3dgs +0.92% (0.301 dB), scalar vs c3dgs -6.78% (0.207 dB), scalar vs plain -7.60% (0.214
dB); train plain vs c3dgs -12.57% (0.178 dB), scalar vs c3dgs -15.07% (0.153 dB), scalar vs plain -2.46% (0.180 dB),
P_FT +78.95% (0.137 dB); treehill plain vs c3dgs +9.68% (0.170 dB). Every BD-rate for P1, P2 and `ogc_gram` vs
`ogc_plain` is below 0.1 dB and not interpretable. Treehill's `ogc_gram` vs `ogc_plain` BD-rate is undefined (no shared
PSNR range). Train's P_FT BD-rate meets the overlap convention but is not interpreted, for item a's reason (its
fine-tuned points are noisy). Every BD-PSNR is defined.

### Three sources that agree

The tool, each session's own `per_scene_parts` (`gn5_summary_S4.json` for flowers and train, `gn5_summary_S5.json` for
treehill) and a separate `numpy.polyfit` recompute from the CSVs that imports none of `e6.py`, `e5.py` or `g2.py`
(`bench/gn/check_s23.py`, with `check_s21.py`'s fit): the largest absolute difference among the three over the five
BD-PSNRs above, and between the recompute and the tool over the BD-rates (percentage points):

| Scene | Session | BD-PSNR | BD-rate |
|---|---|---|---|
| flowers | S4 | 6e-12 | 7e-09 |
| treehill | S5 | 6e-12 | 2e-07 |
| train | S4 | 2e-12 | 2e-07 |

`D_sp` is identical in all three sources for every pair.

### a. Train's P_FT and its j = 0 fine-tuned point (descriptive, not pre-registered)

- **Across runs, train's fine-tuned rows move far more than its unfine-tuned rows** (E6 minus E5p attempt 2, the same
  configs; E5p's seed-1 process had its images on the CPU, so that pair differs in device as well as seed):

| Row | Protocol ii PSNR (dB) | `.npz` bytes |
|---|---|---|
| `p0_c3dgs_ft` | +0.18995 | +6,972 |
| `p1_c3dgs_ft` | +0.07033 | -8,696 |
| `p0_ogc_gram_ft` | -0.09386 | -7,126 |
| `p1_ogc_gram_ft` | -0.02968 | -4,354 |

- **The fine-tuned pair at j = 0** (`ogc_gram_ft` - `c3dgs_ft`, seed 0 / seed 1): E5p +0.25918 / +0.02113 (mean
  +0.14016), E6 -0.02462 / -0.07889 (mean -0.05175).
- **Replacing train's j = 0 fine-tuned point with E5p's seed-0 rows** gives P_FT +0.220875, a change of +0.2274 dB.
- **Per test view,** fine-tuning moves train's protocol ii by -2.135 to +3.477 dB across E6's fine-tuned rows (E5p's
  -2.310 to +3.470), against flowers -0.219 to +0.510 and treehill -0.262 to +1.328.
- **So train's P_FT is not interpreted.** P_FT is set by six fine-tuned points, and on train those points move by up
  to 0.19 dB between runs.

### b. P_FT with j = 0 seed 1 in place of seed 0 (descriptive, not pre-registered)

| Scene | P_FT (seed 0 at j = 0) | With seed 1 at j = 0 | Change |
|---|---|---|---|
| flowers | +0.034106 | +0.023247 | -0.010859 |
| treehill | -0.026188 | -0.042281 | -0.016093 |
| train | -0.006562 | -0.048141 | -0.041579 |

Treehill's P_FT stays negative with either seed at j = 0; flowers' stays positive.

### c. Cross-run stability of train's unfine-tuned BDs (descriptive, not pre-registered)

Train is the only part (a) scene with an earlier run inside C3DGS (E5p attempt 2, the same processes and points without
the j = -1 and j = +1 fine-tuned rows, so E5p has no P_FT). BD-PSNR (dB):

| Pair | E5p | E6 | E6 minus E5p |
|---|---|---|---|
| P1 | +0.129184 | +0.129723 | +0.000540 |
| P2 | +0.064122 | +0.064938 | +0.000816 |
| scalar vs plain | +0.008966 | +0.008808 | -0.000158 |
| plain vs c3dgs | +0.057402 | +0.057308 | -0.000094 |

- **Every difference is below 0.001 dB.**
- **P1 on the part (a) scenes** (0.1239, 0.0251 and 0.1297 on flowers, treehill and train) is below the gate scenes'
  P1 replicated mean, 0.3556 (section 21, secondary 1).

### d. The signs of P2 and of the secondaries (descriptive, not pre-registered)

- **P2 and `ogc_scalar` vs `ogc_plain` are positive on all three scenes.**
- **`ogc_plain` vs `c3dgs` is negative on flowers and treehill and positive on train.** On the seven gate scenes it was
  positive everywhere (section 19).

### e. The per-j difference after fine-tuning and the same-bytes counterfactual (descriptive, not pre-registered)

`ogc_gram_ft` minus `c3dgs_ft` in protocol ii's PSNR (dB, seed 0) at j = -1 / 0 / +1, then P_FT against section 22 c's
counterfactual (`ogc_gram_ft`'s bytes replaced by `c3dgs_ft`'s at the same j, a counterfactual, not equal rate):

| Scene | j = -1 / 0 / +1 | P_FT | Same bytes per j | P_FT minus same bytes |
|---|---|---|---|---|
| flowers | +0.0352 / +0.0795 / +0.1203 | +0.034106 | +0.054395 | -0.020289 |
| treehill | -0.0141 / -0.0200 / -0.0081 | -0.026188 | -0.022196 | -0.003993 |
| train | +0.1199 / -0.0246 / -0.1485 | -0.006562 | +0.001935 | -0.008496 |

- **The difference rises with j on flowers only.** It falls on train and is not monotone on treehill.
- **Section 22 d's pattern** (it rises with j on all seven gate scenes) **held on flowers but not on train or
  treehill.** Section 22 d is left as written; its scope is the seven gate scenes, and `paper/CLAIMS.md` F8 now says so.
- **Byte placement:** the counterfactual moves P_FT by -0.020289 to -0.003993 dB; it does not change P_FT's sign on
  flowers or treehill.

### Mechanics notes (descriptive, not pre-registered)

- **Treehill's evaluator gap is negative.** C3DGS's evaluation minus protocol ii is negative on all 28 compressed rows,
  median -0.0245, -0.0489 to -0.0010, against flowers 0.0110 and train 0.4834 (medians).
- **Train's fine-tuned rows are not monotone in j under protocol ii** (seed 0, j = -1 / 0 / +1): `c3dgs_ft` 21.1845 /
  21.3464 / 21.2993, `ogc_gram_ft` 21.3044 / 21.3218 / 21.1508. Under C3DGS's evaluation both fall with j. Every other
  row kind on the three scenes is monotone under both evaluators.
- **`ogc_gram_ours` equals `ogc_gram`** in all 12 part (a) processes: `.npz` bytes, every array's bytes, protocol ii and
  C3DGS's PSNR (Amendment 18 d).
- **Fine-tuning re-fits the int8 AC quantizer,** as on the gate scenes (section 22 e): over the 12 processes
  `ogc_gram_ft` x 1.38 to 3.55, `c3dgs_ft` x 0.86 to 1.09. Train reaches x 3.55, above the gate scenes' maximum, x 3.16.
- **`ogc_gram_ft` / `c3dgs_ft` bytes** at j = -1, j = 0 (seed 0), j = 0 (seed 1) and j = +1:

| Scene | After fine-tuning |
|---|---|
| flowers | 1.0206 / 1.0422 / 1.0438 / 1.0538 |
| treehill | 0.9853 / 1.0401 / 1.0423 / 1.0548 |
| train | 0.8992 / 0.9512 / 0.9540 / 1.0177 |

  Train's j = -1 ratio is below the gate scenes' j = -1 minimum (0.9209), and its two j = 0 ratios are below the gate
  scenes' j = 0 minimum (0.9851).

### How the sessions ran

| Session | gsplat commit | Scenes, in the order run | Jobs (s) | Files in the bundle |
|---|---|---|---|---|
| S4 | `bef7ef60` | flowers, train | 9,600 / 6,810 | 12 |
| S5 | `eb0e0189` | treehill | 9,990 | 13 |

- **Two Kaggle sessions on 2x T4** ("E6 OGC descriptive S4" and "S5"), one scene at a time (note 1). The code paths are
  unchanged from part (b)'s sessions: between `8f8295d5` and each session's commit, only `check_s21.py`, `check_s22.py`
  and their tests changed in `bench/` and `kaggle/`.
- **S5's bundle has 13 files:** it carries S4's results and metas but not their log tails, as S2 and S3 did.
- **One Kaggle image throughout;** OGC's code came from its URL (HEAD `49ccae72`); C3DGS at `2a234af5`.
- **Every scene ran cleanly:** 29 rows, all `ok`; each process once, on the GPU; no out-of-memory, deferral, deadline
  cut, rerun, deviation, or failed or skipped step.

### What section 23 settles, and what it does not

- **Settled (descriptive):** all three predictions held on flowers, treehill and train as Amendment 19 b wrote them;
  P_FT was positive on flowers and negative on treehill (with either seed at j = 0); train's unfine-tuned BDs reproduce
  E5p's within 0.001 dB.
- **Not settled, or limits:**
  - part (a) has no criterion, and prediction 3 held on treehill and train because P_FT was negative;
  - train's P_FT is not interpreted: its fine-tuned points move by up to 0.19 dB between runs;
  - one process per point, so BD's own noise is not measured; three development scenes, INRIA's checkpoints,
    K = 4,096, one GPU type and one Kaggle image;
  - most of part (a)'s BD-rates are not interpretable (shared PSNR range below 0.1 dB);
  - the cause of treehill's negative evaluator gap.

## 24. Fine-tuning and the int8 colour grids (descriptive and post hoc; from E5's and E6 part (b)'s committed bundles and a reading of C3DGS's source, no new run) — the AC re-fit's documented effect is on bytes, OGC's AC codebook was already clamped before fine-tuning, and the exploratory correlations run against the re-fit as the cause of the shrinking lead

**What this section is:** analysis-only corrections and additions that came out of the design study for CLAIMS gap 3
(why OGC's lead shrinks with fine-tuning). Nothing here was pre-registered, no run was made, and no earlier verdict
changes. Items are labelled **descriptive** (read from the bundles), **post hoc** (a computation chosen after seeing the
data) or **code reading** (C3DGS at `2a234af5` and torch 2.11, read and not run; C3DGS's source is not in this
repository, so these readings are **code reading, not checked** by `bench/gn/check_s24.py`). Every number not marked as
code reading comes from the three E6 part (b) bundles (`kaggle/gn_e6/S1/gn6/` to `S3/gn6/`, each scene from the session
that ran it) over all four processes of the seven gate scenes, except E5's counts, which come from E5's bundles.

**The scope this section sets** (for sections 18, 20 and 22 e, which are not edited): **the AC re-fit's documented
effect is on bytes; that it causes the PSNR lead to shrink is untested, and the exploratory correlations below run the
wrong way.** Section 18's "a mechanism, inferred", section 20's "Fine-tuning re-fits OGC's AC grid" and section 22 e's
"This is the mechanism sections 18 and 20 inferred" are read with this scope.

### 1. Where the pre-fine-tuning grid comes from (code reading, not checked; descriptive where marked)

- **C3DGS's colour quantizers are `FakeQuantize` modules with a moving-average min/max observer** (torch 2.11,
  `fake_quantize.py:228-253`; `observer.py:675-679`, averaging constant 0.01 at `observer.py:635`). They are applied
  in every render (`scene/gaussian_model.py:182-183, 192-193`; `gaussian_renderer/__init__.py:77, 130, 140`), and
  every application updates the observer and recomputes the scale and zero point.
- **The first renders are the sensitivity pass** over the uncompressed checkpoint's own per-splat features
  (`compress.py:61-72`); the colour VQ reads the same tensor (`compression/vq.py:165-169`). After the VQ nothing
  renders before the save, and the save (`gaussian_model.py:469-489`) quantizes with the quantizers' current state. So
  the grid every unfine-tuned row is saved with is the checkpoint's own feature range, fitted to neither codebook.
- **Descriptive:** `c3dgs` and `ogc_gram` record the same pre-fine-tuning grid (`qa_at_save`) in all 28 processes of
  E6 part (b).

### 2. OGC's AC codebook against that grid (descriptive)

- **Before fine-tuning, OGC's AC codebook extends 159 to 389 grid steps beyond the grid** (per scene, the largest over
  its four processes), and its values outside the grid are clamped at the save: 24 to 157 of OGC's AC codebook values
  per process in E6 part (b), 41 to 110 in E5's j = 0 processes. **So P1 (sections 19 and 21) was measured with OGC's
  AC codebook clamped.** OGC's DC codebook has at most 3 DC values outside the grid per process.
- **C3DGS's AC codebook is never outside the grid,** in any process of E5 or E6 part (b).
- **After fine-tuning, OGC's trained codebook still reaches 159 to 394 steps beyond the pre-fine-tuning grid** (its
  extremes barely move), while its own grid has widened (`rest_scale` x 1.59 to 3.16, section 22 e) to cover it.

| Scene | OGC's AC values clamped before fine-tuning (4 processes) | Steps beyond the grid, before fine-tuning | After fine-tuning, against the pre-fine-tuning grid |
|---|---|---|---|
| bonsai | 43-67 | 158.5 | 159.2 |
| counter | 92-144 | 280.0 | 280.4 |
| kitchen | 100-157 | 229.1 | 230.0 |
| room | 24-64 | 187.6 | 186.3 |
| truck | 78-144 | 279.4 | 283.1 |
| drjohnson | 43-126 | 246.1 | 248.1 |
| playroom | 37-50 | 389.2 | 394.2 |

A step is the pre-fine-tuning AC scale; the distance is the codebook's minimum below the grid or its maximum above it,
whichever is larger (`table_range`).

### 3. The DC grid re-fits too (descriptive)

Fine-tuning re-fits the DC grid as well as the AC grid, and the DC grid narrows (a finer step) more for C3DGS: the DC
scale after over before fine-tuning is x 0.47 to 1.04, mean 0.72, for `c3dgs_ft` and x 0.58 to 1.06, mean 0.85, for
`ogc_gram_ft`, over the 28 processes.

### 4. What fine-tuning trains (code reading, not checked)

C3DGS's `finetune` (`finetune.py:24, 31-73`) builds a new Adam optimizer (`gaussian_model.py:266`, `eps` 1e-15, no
weight decay) over seven parameter groups (`training_setup`, `gaussian_model.py:223-266`):
- `_features_dc` (`:235-237`, learning rate 0.0025) and `_features_rest` (`:240-242`, 0.0025 / 20): the whole colour
  table, so **both the K codewords and the kept splats' own colours train** (the table is the codebook followed by the
  kept rows, `set_color_indexed` `:796-799`, `kaggle/e4p_hooks.py:388-394`); with `color_compress_non_dir` on
  (`arguments/__init__.py:81`) each codeword includes its DC;
- `_opacity` (`:245-247`, 0.05), `_scaling` and `_rotation` (the geometry tables, `:250-252` and `:260-262`, 0.005 and
  0.001, `set_gaussian_indexed` `:802-807`) and `_scaling_factor` (`:255-257`, 0.005);
- `_xyz` (`:230-232`) at learning rate 0.00016 x `spatial_lr_scale`, which is 0 when a trained checkpoint is loaded
  (`:69` is its only assignment; `scene/__init__.py:103` loads the model): **positions do not train** (the scheduler
  returns 0, `utils/general_utils.py:51-53`; only xyz is scheduled, `:274-280`);
- the indices are not trained (`:796-799`, `:802-807`).
The learning rates are C3DGS's defaults (`arguments/__init__.py:106-109`). Our fork restores each fine-tuned row from
the copy, quantizer state included, before C3DGS's `finetune` runs (`kaggle/e4p_hooks.py:458`, `:465`, `:479`).

**Erratum (2026-11-08; code reading at `2a234af5`, not checked):** "`:69` is its only assignment" above overlooks
`restore` (`gaussian_model.py:123-140`), which also assigns `spatial_lr_scale`, from a training checkpoint's saved
arguments (`:136`). It is called only by `compress.py:135-137`, for a non-empty `start_checkpoint` (default "",
`arguments/__init__.py:95`), and no run in this project passes one, so in these runs `:69` is the only assignment that
executes and the conclusion stands: positions do not train. The sentence above is left as written.

### 5. The fine-tuning gains (descriptive)

Fine-tuning's gain in protocol ii's PSNR (the fine-tuned row minus its unfine-tuned row, same process) is
+0.15 to +1.42 dB for `c3dgs` and +0.08 to +0.69 dB for `ogc_gram` per process, and C3DGS gains more in every process.
Per scene, the mean over the four processes, with OGC's AC scale ratio (after over before):

| Scene | Gain, `c3dgs` | Gain, `ogc_gram` | Difference | OGC's AC ratio |
|---|---|---|---|---|
| bonsai | +0.977 | +0.418 | +0.560 | 1.93 |
| counter | +0.757 | +0.372 | +0.385 | 2.83 |
| kitchen | +1.169 | +0.620 | +0.549 | 2.37 |
| room | +0.916 | +0.411 | +0.505 | 2.20 |
| truck | +0.301 | +0.087 | +0.214 | 2.43 |
| drjohnson | +0.747 | +0.316 | +0.431 | 2.42 |
| playroom | +0.793 | +0.194 | +0.599 | 2.20 |

### 6. Correlations that run against the re-fit as the cause (post hoc, exploratory)

If the re-fit caused OGC's lead to shrink, a larger widening of OGC's AC grid should go with a larger gain difference
(`c3dgs`'s gain minus `ogc_gram`'s). The Spearman correlation (average ranks for ties) between the gain difference and
OGC's AC ratio is rho -0.89 over the seven scenes (Pearson -0.56), rho -0.21 over the 28 processes (Pearson -0.21) and
rho -0.30 after the gap-closing trend below is removed: the wrong sign at every level. Across processes, the gain
difference against j is rho +0.79, and OGC's AC ratio against j rho +0.01: the gain difference follows the colour
threshold, and the re-fit does not. Seven scenes and 28 processes; none of this is a test.

### 7. Fine-tuning closes most of the gap the VQ left (post hoc, with an identity caveat)

Over the 28 processes, the gain difference tracks the pre-fine-tuning gap (`ogc_gram` minus `c3dgs` in protocol ii,
+0.075 to +1.105 dB before fine-tuning, -0.119 to +0.379 dB after it) with rho +0.97 (Pearson +0.97) and a least-squares
slope 0.73, so the gap after fine-tuning keeps about 27% of the pre-fine-tuning gap; **because the gain difference is
the pre-fine-tuning gap minus the post-fine-tuning gap, this correlation is partly an identity: it shows that the gap
after fine-tuning varies much less than the gap before it, not by what mechanism.**

### What section 24 settles, and what it does not

- **Settled (descriptive):** P1 was measured with OGC's AC codebook clamped at the checkpoint's own feature range; both
  colour grids re-fit during fine-tuning, the DC grid more in C3DGS's favour; fine-tuning trains every colour row,
  opacity and the geometry tables, and not positions (code reading); C3DGS gains more from fine-tuning in every
  process.
- **Not settled:** what makes OGC's lead shrink. The re-fit's effect on PSNR is untested, and the exploratory data run
  against it; codebook training, the re-fit of either grid and compensation by geometry and opacity are not separated.
  That needs a run with these factors held fixed in turn (CLAIMS gap 3; planned as E7, not yet registered).
  **Later: E7 has since run. Section 26 reports it and answers this for the two colour grids and the codewords; this
  section is otherwise as written.**

## 25. The SE convention in E5's and E6's criterion 3 (descriptive, analysis only, not pre-registered; from E5's and E6 part (b)'s committed bundles, no new run) — each P is one seed-0 curve per scene, so `SD_pool` / sqrt(n) is the matching standard error; with it every criterion still holds, and no verdict changes

**What this section is:** a re-reading of how E5's and E6 part (b)'s criterion 3 measured noise, found while designing
E7. Nothing here was pre-registered, no run was made, and **the registered verdicts stand under their pre-registered
rule; this re-analysis changes none of them.** Every number comes from E5's bundles (`kaggle/gn_e5/S1-S3/gn5/`) and E6
part (b)'s (`kaggle/gn_e6/S1-S3/gn6/`), each scene from the session that ran it.

### The two standard errors

- **What P is:** E5's P1 and P2 (Amendment 17 d) and E6's P_FT (Amendment 19 c) are, per scene, one BD-PSNR from the
  seed-0 curve: three points at j = -1, 0 and +1, one process each.
- **What `SE_noise` is:** `v_s`, the sum of squared deviations of the two j = 0 seeds' paired difference, is that
  difference's sample variance (two values, one degree of freedom), so `SD_pool` = sqrt(mean of `v_s`) estimates the
  noise of one process's paired difference. The registered `SE_noise` = `SD_pool` / sqrt(2 n) is then the standard
  error of a mean over the scenes of **two-seed** averages.
- **The mismatch:** `P_bar` is a mean over the scenes of **one** curve each, so the standard error that matches it, on
  the same reading that a j = 0 point's noise stands for the BD's, is `SD_pool` / sqrt(n), larger by sqrt(2) = 1.4142.
  Criterion 3's margins were therefore optimistic by that factor. Neither convention includes how P varies from scene
  to scene (section 22 a).

### The margins under each

| Primary | `P_bar` | `SD_pool` | `SE_noise` = `SD_pool` / sqrt(2 n) (registered) | `P_bar` / `SE_noise` | `SD_pool` / sqrt(n) | `P_bar` / (`SD_pool` / sqrt(n)) | Criterion 3, registered / corrected |
|---|---|---|---|---|---|---|---|
| E5 P1 | 0.355834374 | 0.012122221 | 0.003239800 | 109.83 | 0.004581769 | 77.66 | holds / holds |
| E5 P2 | 0.187408298 | 0.000627531 | 0.000167715 | 1117.42 | 0.000237184 | 790.14 | holds / holds |
| E6 P_FT | 0.042490731 | 0.032555899 | 0.008700930 | 4.88 | 0.012304973 | 3.45 | holds / holds |
| E6 P1 replicated | 0.355602944 | 0.011294872 | 0.003018682 | 117.80 | 0.004269060 | 83.30 | holds / holds |

n = 7 throughout. E6's P1 replicated is a report-only secondary (section 21), its criteria evaluated as a description.

- **E6's P_FT,** the closest, is at 3.45 x the corrected standard error against the registered 4.9: its criterion 3
  needs `P_bar` above 2 x 0.012304973 = 0.024609946, and `P_bar` is 0.042490731.
- **E6's leave-one-out** (section 22 a, descriptive): `P_bar` / `SE` runs from 3.88 to 5.46 with the registered
  standard error and from 2.75 to 3.86 with the corrected one, and every case still meets all three criteria.

### What section 25 settles, and what it does not

- **Settled (descriptive):** with `SD_pool` / sqrt(n), every criterion of E5 and E6 part (b) still holds. **The
  registered verdicts stand under their pre-registered rule; this re-analysis changes none of them.** E7 (planned)
  uses `SD_pool` / sqrt(n).
- **Not settled:** BD-level noise itself, against a j = 0 point's (`paper/CLAIMS.md` gap 8); and scene-to-scene spread,
  which neither standard error includes.

### Later (2026-11-08, post hoc): the shape of the BD fits

**What this is:** a count, made after every verdict, of how often a BD-PSNR's fit is not monotonic over the byte range
the BD averages over. Every BD in E5, E6 and E7 fits PSNR as a parabola in log10 bytes through a curve's three points
(j = -1, 0, +1) and averages the difference of two such fits over their shared log10-byte range; nothing requires or
enforces monotonicity. A fit **bends** when its vertex lies strictly inside that shared range, and a BD value is
counted when either of its two fits bends. A measured curve **falls** when its three points do not rise with bytes at
every step. Each BD below is one the paper reports, from the seed-0 curves unless named. `bench/gn/check_s25.py`
recomputes every count with its own algebra for the parabola, from the bundles above, E6 part (a)'s (`9ce9b36e`,
`6ff4877e`) and E7's (`kaggle/gn_e7/S*/gn7/`, section 26's sources).

| Experiment | BD | BD values with a bending fit | Scenes | Fits that bend | Measured curves that fall |
|---|---|---|---|---|---|
| E5 | P1 | 1 of 7 | drjohnson | 1 of 14 | 0 of 14 |
| E5 | P2 | 2 of 7 | room, drjohnson | 3 of 14 | 0 of 14 |
| E6 part (b) | P_FT | 3 of 7 | counter, room, playroom | 3 of 14 | 2 of 14 |
| E6 part (b) | P1 replicated | 3 of 7 | room, drjohnson, playroom | 3 of 14 | 1 of 14 |
| E6 part (a) | P1 | 1 of 3 | treehill | 1 of 6 | 0 of 6 |
| E6 part (a) | P2 | 1 of 3 | treehill | 1 of 6 | 0 of 6 |
| E6 part (a) | P_FT | 1 of 3 | train | 2 of 6 | 2 of 6 |
| E7 | BD_R | 5 of 7 | counter, room, truck, drjohnson, playroom | 6 of 14 | 2 of 14 |
| E7 | BD_G | 3 of 7 | kitchen, room, playroom | 4 of 14 | 2 of 14 |
| E7 | BD_CG | 5 of 7 | kitchen, room, truck, drjohnson, playroom | 8 of 14 | 2 of 14 |
| E7 | BD_K | 1 of 7 | drjohnson | 1 of 14 | 0 of 14 |
| E7 | BD_O | 5 of 7 | counter, room, truck, drjohnson, playroom | 7 of 14 | 2 of 14 |
| E7 | BD_R, seed 1 | 3 of 7 | counter, kitchen, drjohnson | 3 of 14 | 2 of 14 |
| E7 | P1 (before fine-tuning) | 2 of 7 | drjohnson, playroom | 2 of 14 | 1 of 14 |

- **In all:** 36 of 86 BD values have a bending fit (45 of 172 fits); 16 of 172 measured curves fall.
- **E7's primaries:** Delta_refit (BD_G - BD_R) has a bending fit in at least one of its two BDs on 6 of 7 scenes, and
  Delta_cb (BD_CG - BD_G) on 5 of 7 scenes.
- **What it means:** a bending fit still gives a defined BD-PSNR (the mean difference of two fitted curves), and every
  verdict used the fit as registered; **no verdict changes, and none is re-tested here.** Where a fit bends, the BD
  partly reflects the parabola's shape between two measured points rather than a monotone rate-distortion curve. A
  sensitivity reading with a monotone interpolant (as E2's post-hoc PCHIP reading) has not been run.

## 26. E7: a within-process dissection of why OGC's lead shrinks with fine-tuning (pre-registered) — Δ_refit: equivalent; not superior; Δ_cb: equivalent; not superior

**E7 is the test Amendment 20 pre-registered** (`53dde708`, with notes 1-5, all written before the data they govern).
- **The scenes and checkpoints:** E5's seven, INRIA's 30k checkpoints. `kaggle/PREREG_GN.md:3954`: «**Scenes:** E5's seven (bonsai, counter, kitchen, room, truck, drjohnson, playroom)»
- **The processes:** six per scene; the four full ones (j = -1, 0, +1 with seed 0, j = 0 with seed 1) compute every row,
  `j-1_p1` and `j+1_p1` arm R and the unfine-tuned pair only.
- **The rows:** `c3dgs` and `ogc_gram` with the shared pre-fine-tuning grid; `c3dgs_own` and `ogc_gram_own`, the same
  tables with each method's own grid; and per method five fine-tuned arms (5,000 iterations each, from the same forked
  copy): R (C3DGS's own fine-tuning), G (both colour grids frozen), CG (grids frozen and the K codewords frozen), K (only
  the codewords train) and O (each method's own grid, frozen), and in `p0` a replicate of R.
  `kaggle/PREREG_GN.md:3979`: «`c3dgs_own` and `ogc_gram_own`: the same tables, each saved with **its own grid**»
  `kaggle/PREREG_GN.md:3994`: «| **R, replicate** (`p0` only) | `c3dgs_ft_r2`, `ogc_gram_ft_r2` | as R | as R |»
- **Disclosure:** `kaggle/PREREG_GN.md:3936`: «E7's primaries test interventions within each scene; **E7 makes no»
  held-out claim.
- **The sources,** each with its ingest commit: `kaggle/gn_e7/S1/gn7/` (`b592a57e`), `kaggle/gn_e7/S2/gn7/` (`d0d6df8a`), `kaggle/gn_e7/S3/gn7/` (`30431fc3`), `kaggle/gn_e7/S4/gn7/` (`04bdf4b6`), `kaggle/gn_e7/S5/gn7/` (`ddef31f4`), `kaggle/gn_e7/S6/gn7/` (`75d0209b`), `kaggle/gn_e7/S7/gn7/` (`a35487ab`), `kaggle/gn_e7/S8/gn7/` (`64fd4494`), `kaggle/gn_e7/S9/gn7/` (`505c2305`), `kaggle/gn_e7/S10/gn7/` (`ccb7a4f9`), `kaggle/gn_e7/S11/gn7/` (`32758a0e`). A split scene's seed-0 half and seed-1 half come from
  two sessions; later bundles carry each scene unchanged (notes 3-5). After ingest: `c8ba01f3` re-stored S1, S2, S3, S4, S5, S6, S7 with their line endings as in the zips; only line endings
  changed, and the numbers here are read from those exact bytes.

### The verdict (Amendment 20 f, h)

`kaggle/PREREG_GN.md:4040`: «**Δ_refit,s = BD_G,s - BD_R,s:**»
`kaggle/PREREG_GN.md:4042`: «**Δ_cb,s = BD_CG,s - BD_G,s:**»
`kaggle/PREREG_GN.md:4109`: «The verdict is computed locally over every E7 session's committed bundle by E7's verdict module (k)»

- **Δ_refit: equivalent; not superior;** not fragile (the same outcome under `SE_BD`). Reading (20 h): the re-fit does not explain the shrink beyond ±δ.
- **Δ_cb: equivalent; not superior;** not fragile (the same outcome under `SE_BD`). Reading (20 h): codebook training does not explain the shrink beyond ±δ.
- 20 h's case: both equivalent to 0, so the shrink is carried mostly by what neither primary holds fixed, which secondary 1 reads directly.
- **Scenes:** n = 7; dropped: none. Completeness: Δ_refit complete; Δ_cb complete.
  `kaggle/PREREG_GN.md:4103`: «**Completeness:** a primary is `incomplete` if n < 5 after drops»
  `kaggle/PREREG_GN.md:4156`: «A **fragile** outcome (f) is reported as such beside its reading.»

The tool (`bench/gn/e7.py`, over every E7 bundle, `--out` outside the repository) printed:

```
E7 (n = 7; dropped -)
  Delta_refit: equivalent; not superior; Delta_bar -0.020086807, SE 0.005561656; complete
  Delta_cb: equivalent; not superior; Delta_bar 0.008438079, SE 0.011134979; complete
```

### The primaries per scene (20 f)

`kaggle/PREREG_GN.md:4033`: «For an arm X, **BD_X** is the BD-PSNR of `ogc_gram_ft_X` against `c3dgs_ft_X`»
`kaggle/PREREG_GN.md:4034`: «computed exactly as E6's P_FT (Amendment 19 c)»

Per scene (dB; 9 decimals as Note 2 C7 compares them; a missing BD enters as 0 and is not positive, Note 2 C2; the last
column says whether arm G's seed-0 curve / its j = 0 seed pair spans Kaggle images, Note 2 C6):

| Scene | BD_R | BD_G | BD_CG | Δ_refit | Δ_cb | BD missing | Spans images (curve / pair) |
|---|---|---|---|---|---|---|---|
| bonsai | 0.073024691 | 0.081184560 | 0.127371491 | 0.008159869 | 0.046186931 | - | no / no |
| counter | 0.081245494 | 0.050225540 | 0.076107457 | -0.031019954 | 0.025881917 | - | no / no |
| drjohnson | -0.009509652 | 0.016629770 | -0.018899789 | 0.026139422 | -0.035529559 | - | no / yes |
| kitchen | 0.041540814 | -0.108538329 | -0.065458844 | -0.150079143 | 0.043079485 | - | no / no |
| playroom | 0.066939629 | 0.058965785 | 0.056049488 | -0.007973844 | -0.002916298 | - | no / no |
| room | 0.042698598 | 0.052853950 | 0.064883552 | 0.010155352 | 0.012029602 | - | no / no |
| truck | 0.031003175 | 0.035013826 | 0.005348303 | 0.004010650 | -0.029665522 | - | no / no |

### The noise and the standard error (20 f, b)

`kaggle/PREREG_GN.md:4048`: «`d_s` the mean of the two, `v_s` the sum of squared deviations»
`kaggle/PREREG_GN.md:4051`: «**`SE` = `SD_pool` / sqrt(n).**»
`kaggle/PREREG_GN.md:3945`: «**E7's standard error is `SD_pool` / sqrt(n), not E5's and E6's `SD_pool` / sqrt(2 n)**»

Per scene (dB): `d_sp` is the primary's paired difference in protocol ii's PSNR at j = 0 with seed p (for Δ_refit
(`ogc_gram_ft_g` - `c3dgs_ft_g`) - (`ogc_gram_ft` - `c3dgs_ft`), for Δ_cb the same with CG and G), `d_s` their mean and
`v_s` their sum of squared deviations:

| Scene | Δ_refit `d_s0` | `d_s1` | `d_s` | `v_s` | Δ_cb `d_s0` | `d_s1` | `d_s` | `v_s` |
|---|---|---|---|---|---|---|---|---|
| bonsai | +0.047967 | +0.044378 | +0.046172 | 6.44e-06 | +0.078513 | +0.036523 | +0.057518 | 8.82e-04 |
| counter | +0.012487 | -0.016571 | -0.002042 | 4.22e-04 | +0.037485 | +0.084192 | +0.060839 | 1.09e-03 |
| drjohnson | +0.020344 | +0.025228 | +0.022786 | 1.19e-05 | -0.043430 | -0.021234 | -0.032332 | 2.46e-04 |
| kitchen | -0.121190 | -0.135211 | -0.128200 | 9.83e-05 | +0.080558 | +0.148505 | +0.114531 | 2.31e-03 |
| playroom | -0.034575 | -0.000479 | -0.017527 | 5.81e-04 | +0.033241 | +0.070939 | +0.052090 | 7.11e-04 |
| room | +0.021672 | +0.046189 | +0.033930 | 3.01e-04 | +0.020372 | +0.000026 | +0.010199 | 2.07e-04 |
| truck | +0.016554 | +0.030340 | +0.023447 | 9.50e-05 | -0.023152 | +0.012366 | -0.005393 | 6.31e-04 |

| | Δ_refit | Δ_cb |
|---|---|---|
| `Δ_bar` (n = 7) | -0.020086807 | 0.008438079 |
| `SD_pool` | 0.014714759 | 0.029460386 |
| scenes with both j = 0 values | 7 | 7 |
| `SE` = `SD_pool` / sqrt(n) | 0.005561656 | 0.011134979 |
| r(`Δ_bar`) / r(`SE`) | 3.612 | 0.758 |
| m = (δ - abs(r(`Δ_bar`))) / r(`SE`) | 8.975 | 5.529 |

- **Beside E5's and E6's convention** (20 b; section 25): with `SD_pool` / sqrt(n), E5's P1 and P2 and E6's P_FT still
  meet their criterion 3, E6's P_FT at 3.45 x the corrected standard error against the registered 4.9. `kaggle/PREREG_GN.md:3950`: «E7's write-up reports this beside E7's own numbers, and it changes no earlier verdict.»

### Superiority, Holm-corrected (20 f)

`kaggle/PREREG_GN.md:4056`: «Each test type is one family of two hypotheses (one per»
`kaggle/PREREG_GN.md:4060`: «**Order:** the primary with the larger |`Δ_bar`| / `SE` first.»
`kaggle/PREREG_GN.md:4063`: «#{s : sign(r(Δ_s)) = σ} >= (7 n + 9) // 10 (5 of 7);»
`kaggle/PREREG_GN.md:4064`: «c_sup,1 = t(1 - 0.0125, n) (two-sided 0.025; 2.841 at n = 7).»
`kaggle/PREREG_GN.md:4066`: «c_sup,2 = t(1 - 0.025, n) (two-sided 0.05; 2.365 at n = 7). If the first is not superior, neither is the second.»
`kaggle/PREREG_GN.md:4362`: «alone, at the first Holm position's critical values»

Critical values: c_sup,1 = 2.841, c_sup,2 = 2.365, c_eq,1 = 2.365, c_eq,2 = 1.895 at n = 7. Holm's order: Δ_refit, then Δ_cb. The p-values are descriptive: the two-sided p of r(`Δ_bar`) /
r(`SE`) with n degrees of freedom, and its Holm adjustment in this order (the first doubled, the second no smaller than
the first's); an adjusted p below 0.05 is criterion 3 at the position tested, and superiority also needs criteria 1-2
and the first's pass.

| Primary | Holm position | Tested | abs(r(`Δ_bar`)) / r(`SE`) | Critical t | Sign | Scenes of that sign | Criteria 1 / 2 / 3 | Superior | p | Holm-adjusted p |
|---|---|---|---|---|---|---|---|---|---|---|
| Δ_refit | 1 | yes | 3.612 | 2.841 | - | 3 of 7 (5 needed) | holds / fails / holds | no | 0.00861 | 0.0172 |
| Δ_cb | 2 | no | 0.758 | 2.365 | + | 4 of 7 (5 needed) | holds / fails / fails | no | 0.473 | 0.473 |

### Equivalence (TOST at δ = 0.07 dB), Holm-corrected (20 f)

`kaggle/PREREG_GN.md:4067`: «**Equivalence (two one-sided tests)** at margin **δ = 0.07 dB**»
`kaggle/PREREG_GN.md:4070`: «**Order:** the primary with the larger m first.»
`kaggle/PREREG_GN.md:4071`: «**The first** is equivalent if m > c_eq,1 = t(1 - 0.025, n) (each one-sided test at 0.025; 2.365 at n = 7).»
`kaggle/PREREG_GN.md:4072`: «**The second** is tested only if the first is equivalent, with c_eq,2 = t(1 - 0.05, n)»
`kaggle/PREREG_GN.md:4075`: «**Why δ = 0.07 dB** (22% of the 0.3131 dB gap).»

Holm's order: Δ_refit, then Δ_cb. The interval is r(`Δ_bar`) ± (critical t) x r(`SE`); equivalent when it lies inside ±δ.
p is the larger one-sided p of the TOST (that of m), Holm-adjusted as above.

| Primary | Holm position | Tested | m | Critical t | Interval (dB) | Equivalent | p | Holm-adjusted p |
|---|---|---|---|---|---|---|---|---|
| Δ_refit | 1 | yes | 8.975 | 2.365 | [-0.033238, -0.006936] | yes | 2.17e-05 | 4.35e-05 |
| Δ_cb | 2 | yes | 5.529 | 1.895 | [-0.012658, +0.029534] | yes | 0.00044 | 0.00044 |

### The robustness reading and the fragile flag (20 f)

`kaggle/PREREG_GN.md:4091`: «**A pre-registered robustness reading for BD-level noise:**»
`kaggle/PREREG_GN.md:4093`: «`SD_BD` = sqrt(mean over the n scenes of (BD_R,s from the seed-0 curve - BD_R,s from the seed-1 curve)^2 / 2) (g.5):»
`kaggle/PREREG_GN.md:4100`: «A primary whose outcome (h) differs between `SE` and `SE_BD` is reported **fragile**; the outcome with `SE` is the one»
`kaggle/PREREG_GN.md:4396`: «a scene without a seed-1 BD_R is left out of the mean of squared differences»

BD_R per scene from the two curves (dB):

| Scene | BD_R, seed-0 curve | BD_R, seed-1 curve | Difference |
|---|---|---|---|
| bonsai | 0.073024691 | 0.021120642 | 0.051904050 |
| counter | 0.081245494 | 0.116094295 | -0.034848801 |
| kitchen | 0.041540814 | 0.083000525 | -0.041459711 |
| room | 0.042698598 | 0.034709769 | 0.007988829 |
| truck | 0.031003175 | 0.012600548 | 0.018402627 |
| drjohnson | -0.009509652 | 0.004275303 | -0.013784955 |
| playroom | 0.066939629 | 0.022288224 | 0.044651405 |

`SD_BD` = 0.024221637 over 7 scenes with both curves; `SE_BD` = sqrt(2) x `SD_BD` / sqrt(n) = 0.012947010. Under `SE_BD`, superiority's order: Δ_refit, then Δ_cb; equivalence's: Δ_cb, then Δ_refit.

| Primary | Holm position | Tested | abs(r(`Δ_bar`)) / r(`SE_BD`) | Critical t | Sign | Scenes of that sign | Criteria 1 / 2 / 3 | Superior | p | Holm-adjusted p |
|---|---|---|---|---|---|---|---|---|---|---|
| Δ_refit | 1 | yes | 1.551 | 2.841 | - | 3 of 7 (5 needed) | holds / fails / fails | no | 0.165 | 0.329 |
| Δ_cb | 2 | no | 0.652 | 2.365 | + | 4 of 7 (5 needed) | holds / fails / fails | no | 0.535 | 0.535 |

| Primary | Holm position | Tested | m | Critical t | Interval (dB) | Equivalent | p | Holm-adjusted p |
|---|---|---|---|---|---|---|---|---|
| Δ_refit | 2 | yes | 3.855 | 1.895 | [-0.044616, +0.004442] | yes | 0.00313 | 0.00313 |
| Δ_cb | 1 | yes | 4.755 | 2.365 | [-0.022177, +0.039053] | yes | 0.00104 | 0.00207 |

| Primary | Outcome with `SE` (of record) | Outcome with `SE_BD` | Fragile |
|---|---|---|---|
| Δ_refit | equivalent; not superior | equivalent; not superior | no |
| Δ_cb | equivalent; not superior | equivalent; not superior | no |

### Exploratory sensitivity, not pre-registered: drjohnson's j = 0 seed pair out of the noise pooling

**exploratory, declared at `c95c369f` before unblinding; the verdict is the pre-registered computation.**
- **Why:** drjohnson's j = 0 seed pair is the one comparison inside `SD_pool` that spans Kaggle's two images (see "How the
  sessions ran").
- **What changes:** `SD_pool` = sqrt(mean `v_s` over the other scenes), with one degree of freedom per pooled scene, and
  each primary's `SE` from it, still `SD_pool` / sqrt(n) with n = 7, the scenes `Δ_bar` averages.
- **What does not:** every per-scene Δ, `Δ_bar`, criterion 2's count and the robustness reading's `SD_BD`.
- **Where:** `bench/gn/check_s26.py` computes it; `bench/gn/e7.py` does not. Holm's order is each test's own under this
  `SE`.

Beside the pre-registered values:

| | Δ_refit, pre-registered | Δ_refit, exploratory | Δ_cb, pre-registered | Δ_cb, exploratory |
|---|---|---|---|---|
| `Δ_bar` (n = 7) | -0.020086807 | -0.020086807 | 0.008438079 | 0.008438079 |
| `SD_pool` | 0.014714759 | 0.015831109 | 0.029460386 | 0.031169125 |
| scenes pooled for the noise, and the t's degrees of freedom | 7 | 6 | 7 | 6 |
| `SE` = `SD_pool` / sqrt(n), n = 7 | 0.005561656 | 0.005983597 | 0.011134979 | 0.011780822 |
| r(`Δ_bar`) / r(`SE`) | 3.612 | 3.357 | 0.758 | 0.716 |
| m = (δ - abs(r(`Δ_bar`))) / r(`SE`) | 8.975 | 8.342 | 5.529 | 5.226 |

Critical values, exploratory: c_sup,1 = 2.969, c_sup,2 = 2.447, c_eq,1 = 2.447, c_eq,2 = 1.943 at 6 degrees of freedom. Superiority's order: Δ_refit, then Δ_cb; equivalence's: Δ_refit, then Δ_cb.

Superiority, exploratory (p and Holm-adjusted p as above, at these degrees of freedom):

| Primary | Holm position | Tested | abs(r(`Δ_bar`)) / r(`SE`) | Critical t | Sign | Scenes of that sign | Criteria 1 / 2 / 3 | Superior | p | Holm-adjusted p |
|---|---|---|---|---|---|---|---|---|---|---|
| Δ_refit | 1 | yes | 3.357 | 2.969 | - | 3 of 7 (5 needed) | holds / fails / holds | no | 0.0153 | 0.0306 |
| Δ_cb | 2 | no | 0.716 | 2.447 | + | 4 of 7 (5 needed) | holds / fails / fails | no | 0.501 | 0.501 |

Equivalence, exploratory:

| Primary | Holm position | Tested | m | Critical t | Interval (dB) | Equivalent | p | Holm-adjusted p |
|---|---|---|---|---|---|---|---|---|
| Δ_refit | 1 | yes | 8.342 | 2.447 | [-0.034728, -0.005445] | yes | 8.06e-05 | 0.000161 |
| Δ_cb | 2 | yes | 5.226 | 1.943 | [-0.014454, +0.031330] | yes | 0.000983 | 0.000983 |

| Primary | Outcome of record (pre-registered) | Under this exploratory reading | Differs |
|---|---|---|---|
| Δ_refit | equivalent; not superior | equivalent; not superior | no |
| Δ_cb | equivalent; not superior | equivalent; not superior | no |

### How the numbers are computed, and three sources that agree

- **The tool** (`bench/gn/e7.py`): each BD through `bench/gn/e5.py`'s `bd` (Amendment 9 a's fit, degree 2 through the
  three seed-0 points, averaged over the shared byte range), the noise through `e5.noise` with `SE` = `SD_pool` /
  sqrt(n), the tests with scipy's t quantiles.
- **A separate recompute** (`bench/gn/check_s26.py`), importing none of `e7.py`, `e5.py` or `g2.py`: every BD with
  `numpy.polyfit` over log10 bytes, the primaries, the noise, both Holm families, the outcomes, `SD_BD` and the fragile
  flag; and **each session's own `per_scene_parts`** (`gn5_summary_<session>.json`). Every BD agrees below 1e-9 among
  the three, and the outcomes with `SE` and with `SE_BD` are equal.

### Secondaries (20 g; report only, no bars)

**1. The codebook-alone share.** `kaggle/PREREG_GN.md:4114`: «**The codebook-alone share:** BD_K - BD_CG and BD_K - BD_R per scene»

| Scene | BD_K - BD_CG | BD_K - BD_R |
|---|---|---|
| bonsai | 0.278322498 | 0.332669298 |
| counter | 0.216516623 | 0.211378585 |
| drjohnson | 0.238412847 | 0.229022710 |
| kitchen | 0.415772416 | 0.308772758 |
| playroom | 0.290866250 | 0.279976109 |
| room | 0.292453622 | 0.314638576 |
| truck | 0.131137997 | 0.105483125 |
| mean | 0.266211750 | 0.254563023 |
| `SD_pool` | 0.037468532 | 0.026179949 |
| `SE` = `SD_pool` / sqrt(n) | 0.014161774 | 0.009895091 |

**2. The own grid in fine-tuning (arm O).** `kaggle/PREREG_GN.md:4117`: «**The own grid:** BD_O - BD_G per scene»
O against G measures the removed clamping and the changed step together (20 g.2, m).

| Scene | BD_O - BD_G |
|---|---|
| bonsai | 0.006992617 |
| counter | 0.040869978 |
| drjohnson | -0.036128645 |
| kitchen | 0.095868516 |
| playroom | 0.019037905 |
| room | -0.014206680 |
| truck | -0.010314904 |
| mean | 0.014588398 |
| `SD_pool` | 0.026242742 |
| `SE` = `SD_pool` / sqrt(n) | 0.009918824 |

**3. P1 with each method's own grid.** `kaggle/PREREG_GN.md:4122`: «**P1 with each method's own grid:** P1_own = BD-PSNR(`ogc_gram_own` against `c3dgs_own`)»
P1_own against P1 measures OGC's removed clamping and its coarser step together; it does not by itself say whether P1
understates OGC (20 g.3).

| Scene | P1 | P1_own | P1_own - P1 | `D_s`, P1 | `D_s`, P1_own |
|---|---|---|---|---|---|
| bonsai | 0.481061137 | 0.540573161 | 0.059512024 | +0.658978 | +0.639502 |
| counter | 0.319291809 | 0.431714406 | 0.112422597 | +0.449972 | +0.441493 |
| drjohnson | 0.275725931 | 0.295928524 | 0.020202593 | +0.445531 | +0.437793 |
| kitchen | 0.400761720 | 0.473270326 | 0.072508605 | +0.627047 | +0.615933 |
| playroom | 0.462868732 | 0.464454045 | 0.001585314 | +0.692013 | +0.681593 |
| room | 0.389364824 | 0.441560247 | 0.052195423 | +0.542418 | +0.525153 |
| truck | 0.148715982 | 0.177956509 | 0.029240527 | +0.248258 | +0.242147 |
| mean | 0.353970019 | 0.403636745 | - | - | - |

**4. P1 and P_FT replicated, with E5's three criteria as a description.** `kaggle/PREREG_GN.md:4126`: «**P1 and P_FT replicated** (BD_R), with E5's three criteria evaluated as a description»
They re-judge nothing.

| | `P_bar` | Positive | `SE_noise` (E5's, `SD_pool` / sqrt(2 n)) | Criteria | `SD_pool` / sqrt(n) | Criteria | Beside |
|---|---|---|---|---|---|---|---|
| P1 replicated | 0.353970019 | 7 of 7 | 0.003494087 | holds | 0.004941385 | holds | E5's P1 0.3558 |
| P_FT replicated (BD_R) | 0.046706107 | 6 of 7 | 0.007570177 | holds | 0.010705847 | holds | E6's P_FT 0.0425 |

**5. BD noise (CLAIMS gap 8).** `kaggle/PREREG_GN.md:4128`: «**BD noise (gap 8):** P1 and P_FT (BD_R) from the seed-1 curve»
This bears on E5's and E6's P1 and P_FT as an estimate of BD-level noise, labelled so.

| Scene | P1, seed 0 | P1, seed 1 | Difference | P_FT, seed 0 | P_FT, seed 1 | Difference |
|---|---|---|---|---|---|---|
| bonsai | 0.481061137 | 0.486661607 | -0.005600470 | 0.073024691 | 0.021120642 | 0.051904050 |
| counter | 0.319291809 | 0.333855656 | -0.014563848 | 0.081245494 | 0.116094295 | -0.034848801 |
| drjohnson | 0.275725931 | 0.296002618 | -0.020276687 | -0.009509652 | 0.004275303 | -0.013784955 |
| kitchen | 0.400761720 | 0.422425213 | -0.021663492 | 0.041540814 | 0.083000525 | -0.041459711 |
| playroom | 0.462868732 | 0.467764910 | -0.004896179 | 0.066939629 | 0.022288224 | 0.044651405 |
| room | 0.389364824 | 0.395563986 | -0.006199162 | 0.042698598 | 0.034709769 | 0.007988829 |
| truck | 0.148715982 | 0.157310516 | -0.008594534 | 0.031003175 | 0.012600548 | 0.018402627 |

`SD_BD`: P1 0.009487548 (7 scenes), P_FT 0.024221637 (7 scenes).

**6. Within-process fine-tuning noise (the replicate).** `kaggle/PREREG_GN.md:4131`: «**Within-process fine-tuning noise:** per scene, (`ogc_gram_ft_r2` - `c3dgs_ft_r2`) - (`ogc_gram_ft` - `c3dgs_ft`)»

| Scene | Pair: replicate minus R | `c3dgs`: replicate minus R | `ogc_gram`: replicate minus R |
|---|---|---|---|
| bonsai | +0.041913 | -0.016061 | +0.025853 |
| counter | +0.017660 | -0.014329 | +0.003331 |
| kitchen | -0.011623 | +0.030842 | +0.019219 |
| room | -0.010663 | +0.002373 | -0.008289 |
| truck | -0.024807 | +0.013816 | -0.010991 |
| drjohnson | -0.057807 | +0.014673 | -0.043134 |
| playroom | -0.041697 | +0.002979 | -0.038718 |
| across-scene SD | 0.033988 | 0.016669 | 0.026460 |

Against the primaries' `SD_pool`: Δ_refit 0.014715, Δ_cb 0.029460.

**7. The logs of 20 e, per arm.** `kaggle/PREREG_GN.md:4133`: «**The logs of e,** per arm: values outside the pre-fine-tuning grid and outside the saved grid, for AC and DC,»
`kaggle/PREREG_GN.md:4019`: «**The inverted no-movement guard,** at every fine-tuned row's save»

Rows, rows with a failed guard (`frozen_changed`), and the colour grids' scale after over before (min to max; `c3dgs`
DC / `c3dgs` AC / `ogc_gram` DC / `ogc_gram` AC):

| Arm | Rows | `frozen_changed` | Scale after / before |
|---|---|---|---|
| R | 84 | 0 | 0.466 to 1.050 / 0.795 to 1.133 / 0.581 to 1.056 / 1.586 to 3.227 |
| G | 56 | 0 | 1.000 to 1.000 / 1.000 to 1.000 / 1.000 to 1.000 / 1.000 to 1.000 |
| CG | 56 | 0 | 1.000 to 1.000 / 1.000 to 1.000 / 1.000 to 1.000 / 1.000 to 1.000 |
| K | 56 | 0 | 1.000 to 1.000 / 1.000 to 1.000 / 1.000 to 1.000 / 1.000 to 1.000 |
| O | 56 | 0 | 0.425 to 0.984 / 0.710 to 1.000 / 0.552 to 0.984 / 1.590 to 3.177 |
| R2 | 14 | 0 | 0.549 to 0.800 / 0.945 to 1.133 / 0.745 to 1.031 / 1.588 to 2.843 |

Values outside a grid, summed over rows, with the largest distance beyond it in grid steps (pre-fine-tuning grid:
codewords DC, AC, kept DC, AC; then the saved grid in the same order):

| Arm | Pre: cw DC | Pre: cw AC | Pre: kept DC | Pre: kept AC | Saved: cw DC | Saved: cw AC | Saved: kept DC | Saved: kept AC |
|---|---|---|---|---|---|---|---|---|
| R | 16 (10.25) | 3614 (404.21) | 51 (16.29) | 646 (23.98) | 45 (1.00) | 53 (0.54) | 70 (1.32) | 68 (0.84) |
| G | 13 (1.93) | 2391 (398.15) | 30 (1.15) | 430 (0.81) | 13 (1.93) | 2391 (398.15) | 30 (1.15) | 430 (0.81) |
| CG | 8 (1.93) | 2238 (398.15) | 28 (1.44) | 435 (0.78) | 8 (1.93) | 2238 (398.15) | 28 (1.44) | 435 (0.78) |
| K | 11 (1.93) | 2549 (398.15) | 10 (0.00) | 28 (0.00) | 11 (1.93) | 2549 (398.15) | 10 (0.00) | 28 (0.00) |
| O | 8 (2.35) | 2354 (400.25) | 20 (1.29) | 377 (24.49) | 78 (1.36) | 43 (0.70) | 88 (1.62) | 362 (1.03) |
| R2 | 4 (5.29) | 549 (266.39) | 6 (2.01) | 106 (22.92) | 9 (1.06) | 6 (0.43) | 16 (0.61) | 11 (0.59) |

The own grid's step over the shared grid's step (`*_own` rows and arm O; min to max); the largest distance of an own grid's table beyond it is 0.500 steps (note 2 b
reads "no value outside it" as at most 0.5):

| Method | DC | AC |
|---|---|---|
| c3dgs | 0.425 to 0.984 | 0.710 to 1.000 |
| ogc_gram | 0.552 to 0.984 | 1.590 to 3.177 |

The geometry quantizers' scale at save (min to max; 20 e, m: they re-fit in every arm):

| Arm | `opacity_qa` | `scaling_qa` | `scaling_factor_qa` | `rotation_qa` |
|---|---|---|---|---|
| R | 0.003922 to 0.003922 | 0.003922 to 0.003922 | 0.0436 to 0.05775 | 0.00837 to 0.009798 |
| G | 0.003922 to 0.003922 | 0.003922 to 0.003922 | 0.04307 to 0.05732 | 0.008361 to 0.009807 |
| CG | 0.003922 to 0.003922 | 0.003922 to 0.003922 | 0.04477 to 0.05832 | 0.008349 to 0.009741 |
| K | 0.003922 to 0.003922 | 0.003922 to 0.003922 | 0.04026 to 0.05156 | 0.006692 to 0.006695 |
| O | 0.003922 to 0.003922 | 0.003922 to 0.003922 | 0.04318 to 0.05695 | 0.008328 to 0.009753 |
| R2 | 0.003922 to 0.003922 | 0.003922 to 0.003922 | 0.04465 to 0.05689 | 0.008588 to 0.00979 |

**8. Bytes, BD-rate, C3DGS's evaluation, SSIM, LPIPS, time and memory.** `kaggle/PREREG_GN.md:4137`: «**Bytes per arm and point;** BD-rate per arm pair»
`ogc_gram`'s `.npz` bytes over `c3dgs`'s at `j-1_p0` / `j0_p0` / `j0_p1` / `j+1_p0`; BD-rate with log10 bytes as a
parabola in PSNR, over the shared PSNR range (not interpretable below 0.1 dB, section 21's convention):

| Pair | Scene | Bytes ratio | BD-rate | Shared PSNR range (dB) |
|---|---|---|---|---|
| R | bonsai | 0.9514 / 1.0077 / 1.0093 / 1.0363 | -8.64% | 0.3347 |
| R | counter | 0.9242 / 0.9856 / 0.9853 / 1.0366 | -12.17% | 0.2799 |
| R | drjohnson | 0.9761 / 1.0336 / 1.0349 / 1.0632 | +5685.00% (overlap < 0.1 dB, not interpretable) | 0.0216 |
| R | kitchen | 0.9543 / 0.9962 / 0.9995 / 1.0348 | -6.72% | 0.3653 |
| R | playroom | 0.9976 / 1.0673 / 1.0696 / 1.0786 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| R | room | 0.9552 / 1.0010 / 1.0016 / 1.0585 | -12.17% (overlap < 0.1 dB, not interpretable) | 0.0788 |
| R | truck | 0.9561 / 1.0175 / 1.0175 / 1.0443 | -12.24% (overlap < 0.1 dB, not interpretable) | 0.0629 |
| G | bonsai | 1.0246 / 1.0419 / 1.0424 / 1.0556 | -9.76% | 0.2687 |
| G | counter | 1.0285 / 1.0476 / 1.0485 / 1.0635 | -8.83% | 0.2530 |
| G | drjohnson | 1.0430 / 1.0617 / 1.0627 / 1.0705 | +16.25% (overlap < 0.1 dB, not interpretable) | 0.0387 |
| G | kitchen | 1.0190 / 1.0347 / 1.0376 / 1.0455 | +10.08% | 0.4215 |
| G | playroom | 1.0614 / 1.0817 / 1.0840 / 1.0941 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| G | room | 1.0381 / 1.0581 / 1.0589 / 1.0738 | -57.85% (overlap < 0.1 dB, not interpretable) | 0.0276 |
| G | truck | 1.0407 / 1.0554 / 1.0577 / 1.0631 | -10.56% (overlap < 0.1 dB, not interpretable) | 0.0771 |
| CG | bonsai | 1.0251 / 1.0424 / 1.0421 / 1.0557 | -12.49% | 0.3295 |
| CG | counter | 1.0286 / 1.0482 / 1.0488 / 1.0641 | -11.47% | 0.3029 |
| CG | drjohnson | 1.0437 / 1.0610 / 1.0626 / 1.0707 | +17.20% (overlap < 0.1 dB, not interpretable) | 0.0111 |
| CG | kitchen | 1.0187 / 1.0342 / 1.0380 / 1.0461 | +2.37% | 0.4379 |
| CG | playroom | 1.0613 / 1.0818 / 1.0849 / 1.0944 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| CG | room | 1.0383 / 1.0585 / 1.0594 / 1.0744 | -100.00% (overlap < 0.1 dB, not interpretable) | 0.0474 |
| CG | truck | 1.0411 / 1.0557 / 1.0582 / 1.0639 | -9.41% (overlap < 0.1 dB, not interpretable) | 0.0481 |
| K | bonsai | 1.0242 / 1.0409 / 1.0414 / 1.0536 | -29.63% | 0.1282 |
| K | counter | 1.0279 / 1.0456 / 1.0462 / 1.0601 | -25.07% | 0.2198 |
| K | drjohnson | 1.0428 / 1.0591 / 1.0610 / 1.0677 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| K | kitchen | 1.0190 / 1.0336 / 1.0371 / 1.0436 | -24.52% | 0.2471 |
| K | playroom | 1.0595 / 1.0788 / 1.0808 / 1.0895 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| K | room | 1.0379 / 1.0570 / 1.0577 / 1.0719 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| K | truck | 1.0410 / 1.0546 / 1.0573 / 1.0622 | -25.41% (overlap < 0.1 dB, not interpretable) | 0.0030 |
| O | bonsai | 0.9412 / 1.0027 / 1.0039 / 1.0333 | -11.98% | 0.2685 |
| O | counter | 0.9146 / 0.9783 / 0.9782 / 1.0340 | -13.45% | 0.2728 |
| O | drjohnson | 0.9707 / 1.0310 / 1.0328 / 1.0618 | -15.59% (overlap < 0.1 dB, not interpretable) | 0.0255 |
| O | kitchen | 0.9468 / 0.9926 / 0.9962 / 1.0335 | -0.78% | 0.3564 |
| O | playroom | 0.9924 / 1.0643 / 1.0660 / 1.0771 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| O | room | 0.9506 / 0.9957 / 0.9969 / 1.0560 | +8.32% (overlap < 0.1 dB, not interpretable) | 0.0257 |
| O | truck | 0.9492 / 1.0140 / 1.0146 / 1.0424 | -10.44% (overlap < 0.1 dB, not interpretable) | 0.0545 |
| unfine-tuned | bonsai | 1.0247 / 1.0417 / 1.0422 / 1.0547 | -30.78% | 0.1307 |
| unfine-tuned | counter | 1.0284 / 1.0465 / 1.0470 / 1.0613 | -24.52% | 0.2627 |
| unfine-tuned | drjohnson | 1.0433 / 1.0599 / 1.0618 / 1.0686 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| unfine-tuned | kitchen | 1.0193 / 1.0342 / 1.0377 / 1.0443 | -24.83% | 0.2838 |
| unfine-tuned | playroom | 1.0600 / 1.0796 / 1.0815 / 1.0904 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| unfine-tuned | room | 1.0386 / 1.0580 / 1.0586 / 1.0732 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| unfine-tuned | truck | 1.0417 / 1.0557 / 1.0583 / 1.0635 | -24.61% (overlap < 0.1 dB, not interpretable) | 0.0134 |
| own grid | bonsai | 0.9304 / 1.0020 / 1.0025 / 1.0372 | -32.08% | 0.1401 |
| own grid | counter | 0.9098 / 0.9752 / 0.9756 / 1.0329 | -27.95% | 0.2714 |
| own grid | drjohnson | 0.9743 / 1.0315 / 1.0334 / 1.0608 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| own grid | kitchen | 0.9470 / 0.9907 / 0.9933 / 1.0328 | -27.18% | 0.2921 |
| own grid | playroom | 0.9962 / 1.0648 / 1.0667 / 1.0761 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| own grid | room | 0.9476 / 1.0018 / 1.0043 / 1.0580 | n/a (overlap < 0.1 dB, not interpretable) | 0.0000 |
| own grid | truck | 0.9492 / 1.0182 / 1.0187 / 1.0474 | -25.36% (overlap < 0.1 dB, not interpretable) | 0.0229 |

At `j0_p0`, OGC's fine-tuned row minus C3DGS's (mean over scenes; scenes where OGC's row is better):

| Arm | Measure | Mean difference | OGC better |
|---|---|---|---|
| R | c3dgs_PSNR | +0.0691 | 6 of 7 |
| R | SSIM_ii | +0.0012 | 6 of 7 |
| R | LPIPS_ii | -0.0032 | 7 of 7 |
| G | c3dgs_PSNR | +0.0892 | 7 of 7 |
| G | SSIM_ii | +0.0014 | 5 of 7 |
| G | LPIPS_ii | -0.0033 | 7 of 7 |
| CG | c3dgs_PSNR | +0.1065 | 6 of 7 |
| CG | SSIM_ii | +0.0016 | 6 of 7 |
| CG | LPIPS_ii | -0.0040 | 7 of 7 |
| K | c3dgs_PSNR | +0.4382 | 7 of 7 |
| K | SSIM_ii | +0.0085 | 7 of 7 |
| K | LPIPS_ii | -0.0113 | 7 of 7 |
| O | c3dgs_PSNR | +0.0703 | 7 of 7 |
| O | SSIM_ii | +0.0012 | 6 of 7 |
| O | LPIPS_ii | -0.0031 | 7 of 7 |

Per fine-tuned row, `row_time_s` (s) and `row_cuda_peak_allocated` (GiB), min to max:

| Arm | Time | GPU peak |
|---|---|---|
| R | 337.6 to 828.2 | 3.27 to 7.57 |
| G | 333.4 to 818.3 | 3.29 to 7.57 |
| CG | 333.2 to 819.9 | 3.29 to 7.57 |
| K | 314.8 to 815.7 | 3.14 to 7.50 |
| O | 333.8 to 821.6 | 3.29 to 7.57 |
| R2 | 346.7 to 785.2 | 3.33 to 7.48 |

### Post-hoc observations (not pre-registered; apart from the results above)

**post-hoc, computed after unblinding, undeclared.** Each was chosen after the results were read. None enters the verdict and none is a test of record;
`bench/gn/check_s26.py` recomputes each in a block of its own.

- **The shrink against the margin:** P1 0.3540 minus P_FT 0.0467 = 0.3073 dB; abs(`Δ_bar`) over that: Δ_refit 6.5%, Δ_cb 2.7%; δ over that: 22.8%. Read the sign of Δ_refit's mean with the next item.
- **One scene and Δ_refit's mean:** kitchen's Δ_refit -0.150079 is 106.7% of the seven scenes' sum; the other 6 average +0.001579; Δ_refit is positive on 4 of 7, at most +0.026139; beyond ±δ: Δ_refit kitchen, Δ_cb no scene.
- **Two other standard errors,** beside `SE` and `SE_BD`, the tests otherwise as in f, each family in its own Holm order.
  Scene spread: the SD of Δ_s over the scenes, over sqrt(n); it is 20 m's stated limit of `SE`. Replicate: g.6's pair SD, over
  sqrt(n), for both primaries. Here under the scene-spread `SE` the TOST's order is Δ_cb, then Δ_refit: Δ_refit's m 2.201 against the first position's 2.447 and the second's 1.943, and it is tested at position 2.

| Standard error | Primary | `SE` | Degrees of freedom | abs(r(`Δ_bar`)) / r(`SE`) | Criterion 3 | m | TOST position | Critical t | Equivalent | Outcome it would give |
|---|---|---|---|---|---|---|---|---|---|---|
| scene spread | Δ_refit | 0.022674865 | 6 | 0.886 | fails | 2.201 | 2 | 1.943 | yes | equivalent; not superior |
| scene spread | Δ_cb | 0.012398299 | 6 | 0.681 | fails | 4.965 | 1 | 2.447 | yes | equivalent; not superior |
| replicate | Δ_refit | 0.012846400 | 6 | 1.564 | fails | 3.885 | 2 | 1.943 | yes | equivalent; not superior |
| replicate | Δ_cb | 0.012846400 | 6 | 0.657 | fails | 4.792 | 1 | 2.447 | yes | equivalent; not superior |

- **g.5's sign:** seed 0 minus seed 1: P1 negative on 7 of 7, mean -0.011685; P_FT negative on 3 of 7, mean +0.004693. `SD_BD` is computed around 0, so it includes any such shift. Its cause was not looked into.
- **g.6 against `SD_pool`:** the replicate pair's across-scene SD 0.033988 is 2.310 x Δ_refit's `SD_pool` and 1.154 x Δ_cb's.
- **Arms K and CG against P1:** mean BD_K 0.3013 and mean BD_CG 0.0351 against P1 0.3540: of the shrink, K loses 17.2% and CG 103.8%; in protocol ii at `j0_p0`, OGC's row minus C3DGS's averages +0.4360 in K and +0.0706 in R. Secondary 8's table reads C3DGS's evaluation; this line reads protocol ii. Both are
  at one point and at unequal bytes.

### Drops, missing rows and reruns (17 d, 17 i)

`kaggle/PREREG_GN.md:4164`: «E5's harness phase per scene; the data, start devices, drop rules,»

| Scene | Dropped | Rows `ok` | Missing or failed | Processes rerun | OOM | `stopped_17i` | Deviations | Deadline cuts | Failed / skipped steps | Rows with `frozen_changed` |
|---|---|---|---|---|---|---|---|---|---|---|
| bonsai | - | 66 | 0 | - | - | - | 0 | 0 | 0 / 0 | 0 |
| counter | - | 66 | 0 | - | - | - | 0 | 0 | 0 / 0 | 0 |
| kitchen | - | 66 | 0 | - | - | - | 0 | 0 | 0 / 0 | 0 |
| room | - | 66 | 0 | - | - | - | 0 | 0 | 0 / 0 | 0 |
| truck | - | 66 | 0 | - | - | - | 0 | 0 | 0 / 0 | 0 |
| drjohnson | - | 66 | 0 | - | - | - | 0 | 0 | 0 / 0 | 0 |
| playroom | - | 66 | 0 | - | - | - | 0 | 0 | 0 / 0 | 0 |

Primary rows missing after the rerun: no primary row missing.

### How the sessions ran (note 1; notes 3-5)

`kaggle/PREREG_GN.md:4336`: «**Eleven sessions.**»
`kaggle/PREREG_GN.md:4447`: «**Verification at ingest.**»
`kaggle/PREREG_GN.md:4502`: «**a. Scope.** This note applies to a scene extended in the ingested session»

- **The image, named as 18 b requires:** Kaggle's image changed between S10 and S11: S1-S10 ran on `py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04`, S11 on `py3.13.16|torch2.11.0+cu130|cuda13.0|cudnn92700|driver580.178.04`. Spanning images (Note 2 C6): the j = 0 seed pair of drjohnson; the seed-0 curve of no scene; the seed-1 curve of no scene;
  nothing else changes. `kaggle/PREREG_GN.md:2785`: «E4p or E4q is reported with both images named.»
  `kaggle/PREREG_GN.md:3184`: «(one process per point) or j = 0 pair (two processes) whose processes ran on different images is reported as»
  `kaggle/PREREG_GN.md:3185`: «spanning images; nothing else changes (18 b).»
- **S10's inputs, a departure from 20 l with no data effect:** S10's restore read only the S2, S3, S5, S7 and S9 bundle
  datasets; S1, S4, S6 and S8 were attached after it had run. S9's copy of every scene was among those it read, and
  every copy it restored is byte-identical to its S9 reference copy. `kaggle/PREREG_GN.md:4230`: «Each session attaches every earlier E7 session's output»
- **Read blind until the last session:** at each session's ingest only the mechanics were read, with no `per_scene_parts`, BD or arm comparison, and the one
  structural dry run on real bundles showed nothing numeric; `bench/gn/e7.py`'s values were first read after S11's ingest and after the exploratory
  sensitivity was declared. This was a working rule recorded in `kaggle/HANDOFF.md`, not part of Amendment 20. `bench/gn/check_s26.py`'s refusal
  enforced it only until S11 was committed, so it rests on that record.

Per session: gsplat commit, the halves it ran, Kaggle images, setup (s; preflight, restore, install, C3DGS build; a wheel
built in the session counts once, inside install) and setup plus jobs (s):

| Session | gsplat commit | Halves | Images | Setup | Setup and jobs |
|---|---|---|---|---|---|
| S1 | `f029da7a` | room seed 0 | 1 | 465.3 | 26,880.9 |
| S2 | `5418fec3` | kitchen seed 0 | 1 | 385.1 | 32,590.8 |
| S3 | `2334728c` | drjohnson seed 0 | 1 | 393.6 | 26,404.1 |
| S4 | `43751390` | bonsai seed 0 | 1 | 502.1 | 23,752.5 |
| S5 | `444c79d3` | counter seed 0 | 1 | 374.0 | 26,549.5 |
| S6 | `33a4bdfd` | playroom seed 0 | 1 | 402.7 | 23,158.2 |
| S7 | `5e189d0d` | truck seed 0 | 1 | 381.6 | 16,686.9 |
| S8 | `8c1d6d16` | kitchen seed 1, playroom seed 1 | 1 | 424.0 | 24,724.5 |
| S9 | `425dad52` | bonsai seed 1, counter seed 1 | 1 | 381.8 | 21,937.2 |
| S10 | `7fb734a7` | room seed 1, truck seed 1 | 1 | 383.9 | 21,834.4 |
| S11 | `82725251` | drjohnson seed 1 | 1 | 4,464.3 | 17,904.6 |

Each half's job (s) against note 1's estimate (low - high), and the ratio to each end:

| Scene | Half | Session | Job | Note 1 | / low | / high |
|---|---|---|---|---|---|---|
| room | 0 | S1 | 26,415.5 | 24,288 - 38,180 | 1.088 | 0.692 |
| kitchen | 0 | S2 | 32,205.6 | 23,457 - 37,666 | 1.373 | 0.855 |
| drjohnson | 0 | S3 | 26,010.5 | 21,228 - 36,988 | 1.225 | 0.703 |
| bonsai | 0 | S4 | 23,250.4 | 23,636 - 36,645 | 0.984 | 0.634 |
| counter | 0 | S5 | 26,175.5 | 21,880 - 34,430 | 1.196 | 0.760 |
| playroom | 0 | S6 | 22,755.5 | 19,148 - 32,789 | 1.188 | 0.694 |
| truck | 0 | S7 | 16,305.3 | 16,483 - 28,759 | 0.989 | 0.567 |
| kitchen | 1 | S8 | 14,205.3 | 12,169 - 19,873 | 1.167 | 0.715 |
| playroom | 1 | S8 | 10,095.2 | 9,700 - 16,952 | 1.041 | 0.596 |
| bonsai | 1 | S9 | 10,380.2 | 12,231 - 18,760 | 0.849 | 0.553 |
| counter | 1 | S9 | 11,175.2 | 11,348 - 17,493 | 0.985 | 0.639 |
| room | 1 | S10 | 13,020.2 | 12,571 - 19,937 | 1.036 | 0.653 |
| truck | 1 | S10 | 8,430.2 | 8,056 - 14,030 | 1.046 | 0.601 |
| drjohnson | 1 | S11 | 13,440.3 | 10,855 - 20,028 | 1.238 | 0.671 |

Per process, the wall time (s) and its ratio to Note 4 (a)'s guard value for E7 (`j-1_p0` / `j0_p0` / `j+1_p0` / `j0_p1` /
`j-1_p1` / `j+1_p1`):

| Scene | `j-1_p0` | `j0_p0` | `j+1_p0` | `j0_p1` | `j-1_p1` | `j+1_p1` |
|---|---|---|---|---|---|---|
| bonsai | 6,768.8 (0.614) | 7,693.1 (0.553) | 6,435.0 (0.584) | 5,949.1 (0.495) | 1,573.9 (0.522) | 1,517.2 (0.503) |
| counter | 7,587.4 (0.735) | 8,757.9 (0.669) | 7,226.5 (0.700) | 6,662.0 (0.590) | 1,695.1 (0.615) | 1,643.8 (0.596) |
| drjohnson | 7,495.4 (0.726) | 8,556.3 (0.552) | 7,128.2 (0.691) | 7,542.2 (0.550) | 2,010.9 (0.734) | 1,934.4 (0.706) |
| kitchen | 9,522.4 (0.869) | 10,858.9 (0.723) | 9,083.9 (0.829) | 8,388.3 (0.638) | 2,147.0 (0.717) | 2,063.0 (0.689) |
| playroom | 6,621.9 (0.696) | 7,554.4 (0.581) | 6,277.9 (0.660) | 5,737.7 (0.507) | 1,562.8 (0.640) | 1,506.8 (0.617) |
| room | 7,619.4 (0.675) | 8,768.4 (0.589) | 7,113.2 (0.630) | 7,684.9 (0.593) | 1,897.3 (0.608) | 1,891.9 (0.606) |
| truck | 4,741.1 (0.543) | 5,276.8 (0.500) | 4,384.1 (0.502) | 4,665.3 (0.521) | 1,348.1 (0.623) | 1,283.2 (0.593) |

Images per scene (Note 2 C6): the sessions, the number of Kaggle images, and whether arm G's seed-0 curve / its j = 0
seed pair spans images. Across E7: 2 Kaggle images.
`kaggle/PREREG_GN.md:4411`: «**Per-scene image spans** (Note 2 C6)»

| Scene | Sessions | Images | Spans (curve / pair) |
|---|---|---|---|
| bonsai | S4, S9 | 1 | no / no |
| counter | S5, S9 | 1 | no / no |
| drjohnson | S11, S3 | 2 | no / yes |
| kitchen | S2, S8 | 1 | no / no |
| playroom | S6, S8 | 1 | no / no |
| room | S1, S10 | 1 | no / no |
| truck | S10, S7 | 1 | no / no |

### What section 26 settles, and what it does not

- **Settled, as pre-registered:** Δ_refit equivalent; not superior (not fragile (the same outcome under `SE_BD`)): the re-fit does not explain the shrink beyond ±δ. Δ_cb equivalent; not superior
  (not fragile (the same outcome under `SE_BD`)): codebook training does not explain the shrink beyond ±δ.
- **Report only, no bar (20 h's reading of both equivalent; secondary 1):** what neither primary holds fixed is `_opacity`,
  `_scaling`, `_rotation`, `_scaling_factor` and the kept splats' colours (section 24 item 4; positions have learning rate 0).
  K freezes all of them and trains only the codewords, and most of the lead stays; CG trains all of them and freezes the
  codewords, and most of it goes (see "Post-hoc observations").
- **Section 24's open question, as far as E7 goes:** Δ_refit holds the AC and DC grids together and measures the lead at
  equal rate. So E7 answers for the two grids' re-fit, in the mean over scenes, and does not separate AC from DC. The re-fit's
  documented effect on bytes stands (secondary 8, R against G).
- **Not settled by E7:** which of the parameters above carries the shrink, since no arm separates them; why kitchen's Δ_refit
  stands apart; why P1's seed-0 curve reads below its seed-1 curve (see "Post-hoc observations").
- **Limits** (20 m, stated before any data):
  - E7 is not a held-out test: its hypotheses came from E5's, E6's and section 24's results on these scenes;
  - in CG, opacity, the geometry tables and the kept colours still train and can make up for frozen codewords;
  - under a fixed grid OGC's codewords outside it stay clamped; O and the `*_own` rows remove the clamping but change
    the step, so they cannot separate the two;
  - `SE` takes the j = 0 point's noise for the BD's and leaves out scene-to-scene spread; the robustness reading checks
    the first;
  - only arm R and the unfine-tuned pair have a seed-1 curve; the geometry quantizers re-fit in every arm;
  - seven scenes, INRIA's checkpoints, K = 4,096, one GPU type (T4).

## 27. Perceptual BD secondaries: BD-SSIM and BD-LPIPS for P1, P2, P_FT and E7's two primaries (secondary, declared after the primary unblinding, before computing these) — every mean agrees in sign with PSNR

**Declaration (2026-11-08), committed and pushed alone, before any value below is computed.** This section is a
**secondary analysis, declared after the primary unblinding, before computing these.** It gives no new verdict, sets no
criterion and computes no standard error; every registered verdict (E5, E6 part (b), E7) stands as recorded. No run is
made: SSIM_ii and LPIPS_ii are already in every E5, E6 and E7 row (protocol ii, the same renders as PSNR_ii; LPIPS with
the VGG network the harness's runner is configured with).

- **The measures.** BD-SSIM and BD-LPIPS: E5's BD (`bench/gn/e5.py` `bd`, Amendment 9 a's domain-scaled fit, degree 2
  through the three points) with SSIM_ii or LPIPS_ii in place of PSNR_ii, over the same x (log10 of `npz_bytes`), the
  same three rate points (j = -1, 0, +1, seed 0, one process per point), the same row pairs and the same shared
  log10-byte range as the PSNR BD. Each is the first row's fitted mean minus the second's, as BD-PSNR is.
  **Orientation:** SSIM is higher-is-better, so a positive BD-SSIM favours OGC's row; LPIPS is lower-is-better, so a
  **negative** BD-LPIPS favours OGC's row.
- **What is computed, per scene on the seven gate scenes and as the mean over them:**
  - **P1 and P2 (E5's bundles):** `ogc_gram` against `c3dgs`, and `ogc_gram` against `ogc_scalar`;
  - **P_FT (E6 part (b)'s bundles):** `ogc_gram_ft` against `c3dgs_ft`;
  - **E7's Delta_refit and Delta_cb (E7's bundles):** per arm X the perceptual BD of `ogc_gram_ft_X` against
    `c3dgs_ft_X` (BD_X), then Delta_refit = BD_G - BD_R and Delta_cb = BD_CG - BD_G per scene, as E7's primaries are
    built from BD-PSNR.
- **What is reported with them:** for each value, per scene and for the mean, whether it agrees in sign with the PSNR
  result it stands beside (BD-SSIM's sign against BD-PSNR's; BD-LPIPS's sign against minus BD-PSNR's; for E7, the
  perceptual Delta against the PSNR Delta, oriented the same way). A value of exactly 0 after rounding to 9 decimals
  agrees with nothing. The count of scenes that agree is reported; no count is a criterion. Also reported, as in
  section 25's later note: how many of the perceptual fits bend inside their shared range.
- **Missing values.** A BD with a missing point or no shared byte range is reported as missing, and the mean is over the
  scenes that have one, with their number stated (E7's rule of entering it as 0 is for its primaries' verdict, which is
  not re-judged here).
- **What is already known, and so is not new here:**
  - **E5's P1 and P2 in BD-SSIM and BD-LPIPS were already computed** (section 20, "SSIM and LPIPS", exploratory: every
    scene agreed in sign with PSNR for both pairs). They are recomputed here so the four primaries sit in one table,
    and they must equal section 20's values.
  - **E7's paired differences at `j0_p0`** in SSIM_ii and LPIPS_ii per arm are in section 26 (Amendment 20 g.8), but
    no perceptual BD or Delta has been computed for E7.
  - **For E6 part (b)** no SSIM or LPIPS value has been read for this project's write-up (sections 21 and 22 report
    PSNR only).
- **Where it goes:** this section, filled below this declaration (which stays as written); `bench/gn/check_s27.py`
  recomputes every number with its own `numpy.polyfit` fit (as `check_s21.py` does) besides `bench/gn/e5.py`'s, and
  requires the two to agree; rows in `paper/CLAIMS.md` groups A, F and H; one subsection or table in the paper's
  Section 5, with Limitations no longer saying PSNR only. A result in either direction is reported.

### Results (computed after the declaration was pushed at `cf26643f`; secondary, no verdict)

PSNR is the registered value (E5's P1 and P2, E6's P_FT, E7's per-scene Delta), in dB; BD-SSIM and BD-LPIPS are
OGC's row minus the other, so a positive BD-SSIM and a negative BD-LPIPS favour OGC, and for the Deltas the same
orientation applies to the difference of two BDs. "agrees" is the declaration's sign agreement with the PSNR value
beside it; the mean row's count is the scenes that agree.

| Value | Scene | PSNR (dB) | BD-SSIM | BD-LPIPS |
|---|---|---|---|---|
| P1 | bonsai | +0.4841 | +0.007033 (agrees) | -0.008229 (agrees) |
| P1 | counter | +0.3192 | +0.008834 (agrees) | -0.009623 (agrees) |
| P1 | kitchen | +0.4111 | +0.008106 (agrees) | -0.008352 (agrees) |
| P1 | room | +0.3869 | +0.007449 (agrees) | -0.009716 (agrees) |
| P1 | truck | +0.1486 | +0.006217 (agrees) | -0.007836 (agrees) |
| P1 | drjohnson | +0.2765 | +0.005035 (agrees) | -0.008262 (agrees) |
| P1 | playroom | +0.4644 | +0.006839 (agrees) | -0.010273 (agrees) |
| P1 | mean | +0.3558 | +0.007073 (agrees; 7 of 7 scenes agree) | -0.008899 (agrees; 7 of 7 scenes agree) |
| P2 | bonsai | +0.3205 | +0.004271 (agrees) | -0.005409 (agrees) |
| P2 | counter | +0.1655 | +0.004466 (agrees) | -0.005517 (agrees) |
| P2 | kitchen | +0.2757 | +0.004985 (agrees) | -0.005521 (agrees) |
| P2 | room | +0.1750 | +0.003451 (agrees) | -0.005136 (agrees) |
| P2 | truck | +0.1000 | +0.004638 (agrees) | -0.006171 (agrees) |
| P2 | drjohnson | +0.1281 | +0.001695 (agrees) | -0.004477 (agrees) |
| P2 | playroom | +0.1471 | +0.001727 (agrees) | -0.003949 (agrees) |
| P2 | mean | +0.1874 | +0.003605 (agrees; 7 of 7 scenes agree) | -0.005168 (agrees; 7 of 7 scenes agree) |
| P_FT | bonsai | +0.0622 | +0.000773 (agrees) | -0.003021 (agrees) |
| P_FT | counter | +0.1058 | +0.002932 (agrees) | -0.004182 (agrees) |
| P_FT | kitchen | +0.0125 | -0.000049 (differs) | -0.001778 (agrees) |
| P_FT | room | +0.0560 | +0.001528 (agrees) | -0.002804 (agrees) |
| P_FT | truck | +0.0173 | +0.000681 (agrees) | -0.002032 (agrees) |
| P_FT | drjohnson | -0.0046 | -0.000892 (agrees) | -0.000741 (differs) |
| P_FT | playroom | +0.0483 | -0.000022 (differs) | -0.003086 (agrees) |
| P_FT | mean | +0.0425 | +0.000707 (agrees; 5 of 7 scenes agree) | -0.002521 (agrees; 6 of 7 scenes agree) |
| Delta_refit | bonsai | +0.0082 | +0.000599 (agrees) | +0.000842 (differs) |
| Delta_refit | counter | -0.0310 | -0.000801 (agrees) | +0.000903 (agrees) |
| Delta_refit | kitchen | -0.1501 | -0.002850 (agrees) | +0.002288 (agrees) |
| Delta_refit | room | +0.0102 | -0.000131 (differs) | +0.000295 (differs) |
| Delta_refit | truck | +0.0040 | +0.000215 (agrees) | -0.000600 (agrees) |
| Delta_refit | drjohnson | +0.0261 | +0.000301 (agrees) | +0.000290 (differs) |
| Delta_refit | playroom | -0.0080 | +0.000059 (differs) | +0.000267 (agrees) |
| Delta_refit | mean | -0.0201 | -0.000373 (agrees; 5 of 7 scenes agree) | +0.000612 (agrees; 4 of 7 scenes agree) |
| Delta_cb | bonsai | +0.0462 | +0.000107 (agrees) | -0.001267 (agrees) |
| Delta_cb | counter | +0.0259 | +0.000351 (agrees) | -0.000452 (agrees) |
| Delta_cb | kitchen | +0.0431 | +0.000617 (agrees) | -0.000876 (agrees) |
| Delta_cb | room | +0.0120 | +0.000042 (agrees) | -0.000455 (agrees) |
| Delta_cb | truck | -0.0297 | -0.000103 (agrees) | +0.000018 (agrees) |
| Delta_cb | drjohnson | -0.0355 | -0.000059 (agrees) | +0.000256 (agrees) |
| Delta_cb | playroom | -0.0029 | -0.000156 (agrees) | -0.000951 (differs) |
| Delta_cb | mean | +0.0084 | +0.000114 (agrees; 7 of 7 scenes agree) | -0.000533 (agrees; 6 of 7 scenes agree) |

- **Every mean agrees in sign with its PSNR value,** for all five values and both measures.
- **Per scene:** P1 and P2 agree on 7 of 7 and 7 of 7 scenes in BD-SSIM and on 7 of 7 and
  7 of 7 in BD-LPIPS, as section 20 found. P_FT agrees on 5 of 7 in BD-SSIM (kitchen and playroom
  read slightly below 0 where PSNR is above it) and on 6 of 7 in BD-LPIPS (drjohnson, whose P_FT in PSNR is
  below 0, reads in OGC's favour). Delta_refit agrees on 5 of 7 in BD-SSIM and 4 of 7
  in BD-LPIPS; Delta_cb on 7 of 7 and 6 of 7.
- **Bending fits** (section 25's later note, on the perceptual curves; scenes with a bending fit, of 7):

  | BD | BD-SSIM | BD-LPIPS |
  |---|---|---|
  | P1 | 1 of 7 | 0 of 7 |
  | P2 | 1 of 7 | 0 of 7 |
  | P_FT | 2 of 7 | 0 of 7 |
  | BD_R | 2 of 7 | 0 of 7 |
  | BD_G | 2 of 7 | 0 of 7 |
  | BD_CG | 6 of 7 | 3 of 7 |

- **Checks:** for all 126 BD values, the tool (`e5.bd`) and `check_s27.py`'s own `numpy.polyfit` fit agree below 1e-9; the
  PSNR values equal the registered P1, P2, P_FT and E7 Deltas; E5's perceptual BDs equal section 20's. No value is
  missing.

### What section 27 settles, and what it does not

- **Settled (descriptive):** in BD-SSIM and BD-LPIPS, the mean of each of P1, P2, P_FT, Delta_refit and Delta_cb has
  the sign of its PSNR value, so the paper's direction of effect does not rest on PSNR alone.
- **Not settled:** no verdict is given and none is re-judged: E7's equivalence outcomes are in PSNR at δ = 0.07 dB,
  and no perceptual margin was set, so nothing here says whether the perceptual Deltas are equivalent to 0. The
  per-scene disagreements are small values whose noise was not measured; no standard error is computed.

## 28. BD robustness: a piecewise-cubic (PCHIP) BD and a rate-matched pointwise reading of every reported BD value (post hoc, report only, declared before computing these) — no registered decision would differ under PCHIP

**Declaration (2026-11-08), committed and pushed alone, before any value below is computed.** A **post-hoc
robustness analysis, report only, declared before computing these.** It reads only committed bundles on the CPU; no
run. **It changes no registered verdict:** E5's, E6 part (b)'s and E7's verdicts stand as recorded under their
registered BD (Amendment 9 a's domain-scaled polynomial fit of degree min(3, n - 1), which for every curve here, three
points, is a parabola). Whether a verdict *would* differ under the readings below is reported as a description only.

**The values.** Every BD-PSNR value section 25's later note counts (the 86: E5's P1 and P2; E6 part (b)'s P_FT and P1
replicated; E6 part (a)'s P1, P2 and P_FT; E7's BD_R, BD_G, BD_CG, BD_K, BD_O, BD_R from the seed-1 curve and E7's
P1), per scene, plus E7's two primaries per scene (Δ_refit = BD_G - BD_R, Δ_cb = BD_CG - BD_G) and every mean of
these. BD-rate and the perceptual BDs (section 27) are not included.

**(a) PCHIP BD.** Each curve's PSNR as a function of log10 of its `.npz` bytes, through its three points, by the
piecewise cubic Hermite interpolating polynomial with Fritsch and Butland's monotone slopes (`scipy.interpolate.
PchipInterpolator`, the tool); the BD is the difference of the two curves' integrals over their shared log10-byte range
divided by its width, exactly as the registered BD integrates its fits. PCHIP passes through the points and adds no
extremum between two of them, so it cannot bend where the data do not. `bench/gn/check_s28.py` also computes it with
its own implementation of the same slopes and the Hermite integral, and the two must agree below 1e-9; it recomputes the
registered BD with `bench/gn/e5.py`'s `bd` and must reproduce the registered values.

**(b) The pointwise, interpolation-free reading.** In every process the two rows of a pair share the same colour
threshold j and seed, so at each of the curve's points ("config") the pair has a byte gap, 100 x (bytes of OGC's row -
bytes of the other) / bytes of the other, and a ΔPSNR, OGC's row minus the other in protocol ii. **A config is called
rate-matched when |byte gap| <= τ = 1.0%,** and only then is its ΔPSNR reported as a rate-matched comparison; per
scene and value the pointwise reading is the mean ΔPSNR over its rate-matched configs, with their number (0 to 3).
For E7's Δ primaries the pointwise reading at a config is the difference of the two arms' ΔPSNR, used only where both
arms' pairs are rate-matched there.
- **Why 1.0%, fixed now:** a byte gap g shifts log10 bytes by log10(1 + g/100), 0.0043 at 1%. Section 15 reports C3DGS's
  colour threshold spanning 2.49x in `.npz` bytes for protocol ii 20.733-21.205 dB on train, about 1.19 dB per decade of
  bytes, so a 1% gap is worth about 0.005 dB of PSNR; even at four times that slope it is about 0.02 dB, under a third of
  E7's margin δ = 0.07 dB and under the j = 0 seed noise of a paired difference (`SD_pool` 0.0121 in E5's P1, section 25).
  A wider τ would let the rate gap itself carry a visible part of a 0.01-0.05 dB effect; a narrower one would leave
  almost nothing eligible.

**(c) What is reported, per value and scene and for each mean:** the registered BD, the PCHIP BD, |difference|, whether
the two have the same sign (r9, an exact 0 agreeing with nothing), the pointwise mean ΔPSNR with its count of
rate-matched configs and the byte gaps. **And for each registered decision** (E5's P1 and P2 and E6's P_FT, each under
its three criteria with the registered `SE_noise`; E7's Δ_refit and Δ_cb under Amendment 20 f's Holm-corrected
superiority and equivalence at δ = 0.07 dB with the registered `SE`, and its robustness reading with `SD_BD` recomputed
from the PCHIP BD_R curves), the outcome the PCHIP values would give and whether it differs from the registered one.
The noise terms come from the j = 0 seed pairs and do not depend on the interpolant; they are reused unchanged. No
standard error is computed for the pointwise reading, and none of it is a test.

**(d) What is already known, and so is not new here:**
- section 25's later note: 36 of the 86 BD values have a fit that bends inside the shared range (45 of 172 fits; 16 of
  172 measured curves fall). **Computed before this declaration, on 2026-11-08 (exploratory, not committed):** a
  recount with the fitted curve's slope changing sign anywhere in the shared range gives the same 36 (for a parabola the
  two criteria are one), and of the 45 bending fits 32 overshoot monotone points and 13 follow non-monotone points;
  these are reported in this section as such.
- section 27's perceptual BDs, and E2's post-hoc PCHIP reading (section 10: 8 of 9 and -5.66%), the precedent.
- the byte gaps after fine-tuning at j = -1 and j = +1 (section 22 d: OGC's row 3.5% to 7.9% larger at j = +1 and 0.3%
  to 7.9% smaller at j = -1), so few fine-tuned configs may be rate-matched; before fine-tuning OGC's rows were larger
  at every point (section 21, secondary 2).
- No PCHIP BD and no pointwise mean of E5-E7 has been computed before this declaration.

**The choice of PCHIP** follows the codec-testing recommendation to compute BD with piecewise-cubic interpolation
(Barman et al. 2024, arXiv 2401.04039v1, Sec. VI-C; Sec. IV-B traces the piecewise cubic Hermite interpolating
polynomial to ITU-T COM16-C.404).

**Where it goes:** this section, below this declaration (which stays as written); `bench/gn/check_s28.py`; CLAIMS rows;
a generated appendix table (`paper/figs/`); one paragraph in the paper and the Limitations sentence on the fits' shape.
A result in either direction is reported.

### Results (computed after the declaration was pushed at `39d41733`; post hoc, report only)

"Registered" is the registered fit, which for every curve here is a parabola through its three points (no cubic is
fitted anywhere in E5-E7); "PCHIP" is as declared. Each row gives the mean over its scenes of both, the largest
|difference| over the scenes, the scenes where both are non-zero with the same sign, the rate-matched configs (|byte
gap| <= 1.0%) of the three per scene, and the pointwise reading: the mean over the scenes with a rate-matched config of
their mean ΔPSNR there, with the registered BD over the same scenes and how many of those scenes have the same sign.

| Experiment | Value | Registered (dB) | PCHIP (dB) | Largest difference | Same sign | Rate-matched configs | Pointwise |
|---|---|---|---|---|---|---|---|
| E5 | P1 | +0.3558 | +0.3628 | 0.0120 | 7 of 7 | 0 of 21 | none |
| E5 | P2 | +0.1874 | +0.1896 | 0.0039 | 7 of 7 | 1 of 21 | +0.1281 (1 scene; registered there +0.2757; same sign 1 of 1) |
| E6 part (b) | P_FT | +0.0425 | +0.0454 | 0.0125 | 7 of 7 | 4 of 21 | +0.0591 (4 scenes; registered there +0.0447; same sign 4 of 4) |
| E6 part (b) | P1 replicated | +0.3556 | +0.3623 | 0.0128 | 7 of 7 | 0 of 21 | none |
| E6 part (a) | P1 | +0.0929 | +0.0984 | 0.0119 | 3 of 3 | 0 of 9 | none |
| E6 part (a) | P2 | +0.0456 | +0.0463 | 0.0018 | 3 of 3 | 1 of 9 | +0.0283 (1 scene; registered there +0.0649; same sign 1 of 1) |
| E6 part (a) | P_FT | +0.0005 | -0.0059 | 0.0224 | 3 of 3 | 0 of 9 | none |
| E7 | BD_R | +0.0467 | +0.0499 | 0.0134 | 6 of 7 | 4 of 21 | +0.0627 (4 scenes; registered there +0.0561; same sign 4 of 4) |
| E7 | BD_G | +0.0266 | +0.0336 | 0.0429 | 7 of 7 | 0 of 21 | none |
| E7 | BD_CG | +0.0351 | +0.0444 | 0.0403 | 7 of 7 | 0 of 21 | none |
| E7 | BD_K | +0.3013 | +0.3074 | 0.0123 | 7 of 7 | 0 of 21 | none |
| E7 | BD_O | +0.0412 | +0.0446 | 0.0144 | 6 of 7 | 4 of 21 | +0.0610 (4 scenes; registered there +0.0480; same sign 3 of 4) |
| E7 | BD_R, seed 1 | +0.0420 | +0.0425 | 0.0074 | 7 of 7 | 4 of 21 | +0.0493 (4 scenes; registered there +0.0403; same sign 3 of 4) |
| E7 | P1 (before fine-tuning) | +0.3540 | +0.3609 | 0.0129 | 7 of 7 | 0 of 21 | none |
| E7 | Delta_refit | -0.0201 | -0.0162 | 0.0296 | 7 of 7 | 0 of 21 | none |
| E7 | Delta_cb | +0.0084 | +0.0108 | 0.0129 | 6 of 7 | 0 of 21 | none |

- **Over the 86 BD values:** largest |difference| 0.0429 dB, median 0.0033 dB; the sign differs on 2 of 86: E7's BD_R on drjohnson (-0.0095 registered, +0.0031 PCHIP) and E7's BD_O on kitchen (-0.0127 registered, +0.0017 PCHIP).
- **E6 part (a)'s P_FT mean** changes sign (+0.0005 registered, -0.0059 PCHIP); that value is descriptive and not interpreted (section 23).
- **E7's kitchen:** kitchen's Δ_refit is -0.1501 registered and -0.1205 under PCHIP; it is the only scene beyond ±δ = 0.07 dB on either primary under both fits.
- **Rate-matched configs are rare:** 18 of 258 configs. Before fine-tuning OGC's rows are larger than C3DGS's at every point,
  so no P1 config is rate-matched; the pointwise reading covers a few fine-tuned configs only, and none where both arms
  of an E7 primary are rate-matched.
- **The registered decisions, and what PCHIP would give** (description only; the registered verdicts stand):

  | Decision | Registered | Under PCHIP | Differs |
  |---|---|---|---|
  | E5 P1 | passes | passes | no |
  | E5 P2 | passes | passes | no |
  | E6 P_FT | passes | passes | no |
  | E7 Δ_refit | equivalent; not superior; not fragile | equivalent; not superior; not fragile | no |
  | E7 Δ_cb | equivalent; not superior; not fragile | equivalent; not superior; not fragile | no |

  E7's robustness reading: SD_BD 0.024222 (registered fit) and 0.021781 (PCHIP).
- **The fits' shape, recounted** (computed before the declaration, as it discloses): bending by section 25's vertex
  criterion and by a sign change of the fitted slope anywhere in the shared range, and the bending fits on rising points
  (overshoot) and on non-monotone points:

  | Experiment | Value | Vertex inside | Slope changes sign | Overshoot fits | Fits on non-monotone points |
  |---|---|---|---|---|---|
  | E5 | P1 | 1 of 7 | 1 of 7 | 1 | 0 |
  | E5 | P2 | 2 of 7 | 2 of 7 | 3 | 0 |
  | E6 part (b) | P_FT | 3 of 7 | 3 of 7 | 2 | 1 |
  | E6 part (b) | P1 replicated | 3 of 7 | 3 of 7 | 2 | 1 |
  | E6 part (a) | P1 | 1 of 3 | 1 of 3 | 1 | 0 |
  | E6 part (a) | P2 | 1 of 3 | 1 of 3 | 1 | 0 |
  | E6 part (a) | P_FT | 1 of 3 | 1 of 3 | 0 | 2 |
  | E7 | BD_R | 5 of 7 | 5 of 7 | 4 | 2 |
  | E7 | BD_G | 3 of 7 | 3 of 7 | 3 | 1 |
  | E7 | BD_CG | 5 of 7 | 5 of 7 | 6 | 2 |
  | E7 | BD_K | 1 of 7 | 1 of 7 | 1 | 0 |
  | E7 | BD_O | 5 of 7 | 5 of 7 | 5 | 2 |
  | E7 | BD_R, seed 1 | 3 of 7 | 3 of 7 | 2 | 1 |
  | E7 | P1 (before fine-tuning) | 2 of 7 | 2 of 7 | 1 | 1 |

  In all 36 and 36 of 86; 32 overshoot fits and 13 on non-monotone points. For a parabola the slope is linear, so the two criteria are the same test.
- **Added later on 2026-11-08 (a listing of the same computation, no new value):** the 13 fits on measured points that
  do not rise with bytes, by value and scene: E6 part (b)'s P_FT: playroom; E6 part (b)'s P1 replicated: playroom; E6 part (a)'s P_FT: train (both curves); E7's BD_R: drjohnson, playroom; E7's BD_G: playroom; E7's BD_CG: drjohnson, playroom; E7's BD_O: room, drjohnson; E7's BD_R, seed 1: drjohnson; E7's P1 (before fine-tuning): playroom.
  They feed E6's P_FT on playroom, E7's Δ_refit (through BD_R and BD_G) and Δ_cb (through BD_G and BD_CG) on drjohnson
  and playroom, and E7's robustness reading (BD_R's seed-1 curve on drjohnson); E5's P1 and P2 have none. Where the
  measured PSNR does not rise with bytes, BD-rate (bytes as a function of PSNR) is not single-valued, and BD-PSNR depends
  on the interpolant: the registered and PCHIP values above can differ most there.

### What section 28 settles, and what it does not

- **Settled (descriptive):** with PCHIP in place of the registered parabola every registered decision would be the same,
  and no mean changes sign except E6 part (a)'s P_FT, which is not interpreted. The bending count does not depend on the
  criterion. **This changes no registered verdict.**
- **Not settled:** the pointwise reading is not a substitute for an equal-rate comparison, because so few configs are
  rate-matched; no standard error is computed for it or for the PCHIP values, and nothing here is a test.

## 29. Scene heterogeneity: the gate and development scenes side by side (report only, no new run, no new BD value; tabulated on 2026-11-09 after every verdict, undeclared) — the development scenes' P1 and P_FT are far below the gate scenes'

**Report only.** This section puts the ten scenes with an OGC row side by side. It reuses section 28's registered and
PCHIP BD values (E5 and E6 part (b) on the seven gate scenes, E6 part (a) on the three development scenes) and reads each
scene's dataset, data factor, view counts and splat count from the committed meta files. The means per set were computed
on 2026-11-09, before this note and without a declaration. Nothing here is a test, and it changes no registered verdict.
Indoor or outdoor is the datasets' own description, not a committed row, and nothing is inferred from it.

### The table

P1 and P2 from E5 (gate) or E6 part (a) (development); P_FT from E6 part (b) (gate) or E6 part (a) (development). Each
cell is registered parabola / PCHIP, in dB, over the seed-0 curves. Splats are the INRIA checkpoint's.

| Scene | Set | Dataset, data factor | Indoor / outdoor | Training / test views | Splats | P1 | P2 | P_FT |
|---|---|---|---|---|---|---|---|---|
| bonsai | gate | Mip-NeRF 360, 2 | indoor | 255 / 37 | 1,244,819 | +0.4841 / +0.4883 | +0.3205 / +0.3221 | +0.0622 / +0.0656 |
| counter | gate | Mip-NeRF 360, 2 | indoor | 210 / 30 | 1,222,956 | +0.3192 / +0.3224 | +0.1655 / +0.1674 | +0.1058 / +0.1038 |
| kitchen | gate | Mip-NeRF 360, 2 | indoor | 244 / 35 | 1,852,335 | +0.4111 / +0.4231 | +0.2757 / +0.2796 | +0.0125 / +0.0250 |
| room | gate | Mip-NeRF 360, 2 | indoor | 272 / 39 | 1,593,376 | +0.3869 / +0.3921 | +0.1750 / +0.1761 | +0.0560 / +0.0566 |
| truck | gate | Tanks and Temples, 1 | outdoor | 219 / 32 | 2,541,226 | +0.1486 / +0.1523 | +0.1000 / +0.1016 | +0.0173 / +0.0182 |
| drjohnson | gate | Deep Blending, 1 | indoor | 230 / 33 | 3,405,153 | +0.2765 / +0.2885 | +0.1281 / +0.1312 | -0.0046 / -0.0027 |
| playroom | gate | Deep Blending, 1 | indoor | 196 / 29 | 2,546,116 | +0.4644 / +0.4732 | +0.1471 / +0.1488 | +0.0483 / +0.0512 |
| flowers | development | Mip-NeRF 360, 4 | outdoor | 151 / 22 | 3,636,448 | +0.1239 / +0.1277 | +0.0692 / +0.0710 | +0.0341 / +0.0368 |
| treehill | development | Mip-NeRF 360, 4 | outdoor | 123 / 18 | 3,783,761 | +0.0251 / +0.0369 | +0.0025 / +0.0024 | -0.0262 / -0.0254 |
| train | development | Tanks and Temples, 1 | outdoor | 263 / 38 | 1,026,508 | +0.1297 / +0.1306 | +0.0649 / +0.0654 | -0.0066 / -0.0290 |

| Set | P1 | P2 | P_FT |
|---|---|---|---|
| mean, gate | +0.3558 / +0.3628 | +0.1874 / +0.1896 | +0.0425 / +0.0454 |
| mean, development | +0.0929 / +0.0984 | +0.0456 / +0.0463 | +0.0005 / -0.0059 |

- In the registered fits: P1 0.3558 dB on the gate scenes against 0.0929 dB on the development scenes, P_FT 0.0425 dB against 0.0005 dB.
- Every development scene's P1 is below every gate scene's. Every development scene is outdoor, and every gate scene but
  truck is indoor; the two sets also differ in data factor, view counts and splat counts. With three development scenes
  nothing separates these properties, and no cause is claimed.

### How the two sets were chosen (PREREG; first commits and dates from git)

- **The development scenes were set by GN-VQ's experiments on this project's own gsplat checkpoints,** before OGC was
  part of the project. Amendment 7 (`3e074edd`, 2026-09-21): "garden and bicycle are development scenes". Amendment 9 (`1ae0c05b`, 2026-09-22): "treehill, flowers and train
  are development scenes", the three scenes where GN-VQ's test gain over `lloyd_trace` divided by its train gain was
  lowest (-1.06, 0.32 and 0.47, against 0.52-0.90 on the other scenes; Amendment 9 b). Amendment 10 (`e580b731`, 2026-09-25): "treehill, flowers
  and stump are development scenes".
- **The gate scenes are the rest.** Amendment 11 (`14145093`, 2026-09-26) names "Bonsai, counter, kitchen, room and truck, all five gate scenes",
  the only pinned scenes no tuning decision had used; Amendment 12 (`aa67e21e`, 2026-09-27) keeps "Deep Blending (drjohnson, playroom) and the five
  scenes no tuning decision has used" untouched; Amendment 15 (`573142ac`, 2026-10-01) fixes "INRIA's official 30k checkpoints of bonsai, counter,
  kitchen, room, truck, drjohnson and playroom" as the gate, which E5 kept (Amendment 17).
- **The split was fixed before any OGC-against-C3DGS value on these scenes.** The first section with an OGC row on each
  development scene: train: section 16 (`75c53e09`, 2026-10-02); treehill: section 17 (`290ca395`, 2026-10-06); flowers: section 23 (`0049d81f`, 2026-10-20). On the gate scenes the first is E5's (section 19, after
  Amendment 17). Each is later than Amendment 15.
- **The split is not a random draw.** The development scenes are where a different VQ under a training-view metric,
  GN-VQ, transferred worst from training to test views (Amendment 9 b; Amendment 10 b for stump), and the gate scenes are
  the remainder. This section does not test whether that selection bears on OGC's lead.

### What section 29 settles, and what it does not

- **Settled (descriptive):** the development scenes' P1 and P_FT are much smaller than the gate scenes', under both fits,
  and the split predates every OGC-against-C3DGS value on these scenes.
- **Not settled:** why. The sets differ in several properties at once, the development set has three scenes, the
  development values are descriptive (E6 part (a) has no criterion), no standard error is computed here, and nothing here
  is a test.

## 30. Scene selection and its direction (report only, post hoc, no new run, no new value; written on 2026-11-14 after every verdict, undeclared) — five gate scenes were kept on GN-VQ's E2 outcomes, none on an OGC outcome, drjohnson and playroom on no outcome; GN-VQ's metric is the AC block of the metric OGC's VQ ran on

**Report only.** This section reads PREREG, FINDINGS sections 10 and 29 and `bench/gn/gn_metric.py`, and computes
nothing new. For each of INRIA's thirteen scenes (section 29's ten, and bicycle, garden and stump) it records which
outcome, if any, put the scene in its set, and how GN-VQ's metric relates to the metric OGC's VQ ran on in E5-E7. The
direction stated at the end is an argument from these records, not a test, and it changes no verdict.

### The selecting text, as committed

- **Amendment 9 b** (`1ae0c05b`, 2026-09-22; `kaggle/PREREG_GN.md:868-872, 876-881`): "The symptom in E2 is a
  train-view gain that does not transfer to test views: at K = 65,536, GN-VQ's test PSNR gain over `lloyd_trace` divided
  by its train PSNR gain is lowest on **treehill (-1.06), flowers (0.32) and train (0.47)**, against 0.52-0.90 on the
  other eight scenes (FINDINGS section 10, post hoc)." Its scenes: "Treehill, flowers and train, the three lowest ratios
  above", and "**From this amendment on, treehill, flowers and train are development scenes**".
- **Amendment 10 b** (`e580b731`, 2026-09-25; `:1015-1020`) moved E2b to "**Treehill, flowers and stump**, the three
  held-out scenes where the dMSE ratio grows most from train to test", made stump a development scene and kept train one.
  Amendment 10 a records that at K = 65,536 "room (1.624) ranks above flowers (1.596)" on the quotient form of that measure.
- **Amendment 11 a** (`14145093`, 2026-09-26; `:1082-1084`): "**Bonsai, counter, kitchen, room and truck, all five gate
  scenes.** They are the only scenes with a pinned checkpoint that no tuning decision has used: garden and bicycle became
  development scenes in Amendment 7, treehill, flowers and train in Amendment 9, and stump in Amendment 10."
- **Amendment 12** (`aa67e21e`, 2026-09-27; `:1233`) kept "Deep Blending (drjohnson, playroom) and the five scenes no tuning
  decision has used" untouched; **Amendment 15** (`573142ac`, 2026-10-01; `:1893`) fixed the seven gate scenes; **Amendment
  17** (`b3923bfb`, 2026-10-06; `:2599-2600`) kept them "as written".

### Scene by scene

The ratio is section 10's GN-VQ test/train PSNR gain over `lloyd_trace` at K = 65,536 (E2, seed 0, this project's gsplat
checkpoints); "none" means the scene has no GN-VQ row in any committed bundle.

| Scene | Set | Section 10's ratio | What placed it |
|---|---|---|---|
| bonsai | gate | 0.78 | kept: not among Amendment 9's or Amendment 10's three |
| counter | gate | 0.72 | kept, as bonsai |
| kitchen | gate | 0.85 | kept, as bonsai |
| room | gate | 0.61 | kept, as bonsai; on Amendment 10 a's quotient form it ranked above flowers at K = 65,536 |
| truck | gate | 0.56 | kept, as bonsai; the lowest ratio of the five |
| drjohnson | gate | none | no outcome: no GN-VQ row; untouched in Amendment 12; a gate scene from Amendment 15 |
| playroom | gate | none | no outcome, as drjohnson |
| flowers | development | 0.32 | chosen on Amendment 9's ratio |
| treehill | development | -1.06 | chosen on Amendment 9's ratio |
| train | development | 0.47 | chosen on Amendment 9's ratio; Amendment 10 kept it a development scene |
| bicycle | development (GN-VQ) | 0.90 | Amendment 7: GN-VQ was designed and tuned on it (no transfer outcome) |
| garden | development (GN-VQ) | 0.72 | Amendment 7, as bicycle |
| stump | development (GN-VQ) | 0.52 | chosen on Amendment 10's dMSE measure |

- **Five of the seven gate scenes were kept on GN-VQ outcomes:** bonsai, counter, kitchen, room and truck are in the gate
  because E2's per-scene transfer measures did not select them. None was chosen for a favourable outcome; each was kept
  because its outcome was not among the selecting three.
- **No scene was chosen or kept on an OGC outcome:** the seven were fixed by Amendment 15 (2026-10-01), before the first
  OGC-against-C3DGS value on any scene (section 16, 2026-10-02; section 29), and Amendment 17 kept them as written.
- **drjohnson and playroom were placed on no outcome:** no GN-VQ row exists for either, and they entered the gate with
  Deep Blending in Amendment 15. They are the only two of the thirteen scenes placed on no outcome, and both are already
  gate scenes; their values are in section 29's table, and no reading is drawn from them here.
- **bicycle, garden and stump are GN-VQ development scenes** (Amendments 7 and 10), and E3p and E3r used bicycle's INRIA
  checkpoint (C3DGS, no OGC row). No INRIA scene is both unselected and unused.

### GN-VQ's metric and OGC's

- **GN-VQ's metric** (`bench/gn/gn_metric.py:5-6`): per splat, `M_i = sum_v s_iv * y(d_iv) y(d_iv)^T`, 15 x 15 over SH
  bands 1-3, with `s_iv = sum_p w_ip^2` from a 16-probe estimate over the training views.
- **The metric OGC's VQ ran on in E5-E7:** Amendment 17 b (`:2558`) passes `gram_kmeans` "`G` our full-train-view
  16 x 16 metric of the same splats", which is `gn_metric.py`'s `with_dc=True` form (`:14-16`): "the same render, probes
  and ``s_iv``, a 16 x 16 metric (136 packed values) whose lower-right 15 x 15 block is the one above, entry for entry".
  OGC's own Gram is the same sum with exact compositing weights (`kaggle/RELATED_WORK_OGC.md` section 3).
- **Same family:** one quadratic form per splat, built from the training views' compositing weights and SH basis; GN-VQ's
  is the AC block of the one E5-E7 gave OGC's VQ. Amendment 17 a (`:2531`) already says so: "What GN-VQ contributes
  beyond OGC is the metric, which OGC's VQ already uses." The quantizers differ: GN-VQ refines a gsplat PNG-codec codebook
  of the 15 AC coefficients; OGC's `gram_kmeans` clusters all 16 rows inside C3DGS.

### The direction (an argument, not a test)

- Amendment 9 b selected on a train-view gain that does not transfer to test views, under a metric accumulated over the
  training views. OGC's VQ uses the same family of metric over the same training views. The development scenes are
  therefore plausibly scenes where training-view weighting helps least, and the gate scenes are the remainder: the
  selection plausibly favours the gate set, so the gate means may overstate the effect on other scenes.
- Section 29's development means are consistent with that and do not test it: the selecting ratios are GN-VQ's, from one
  seed and one checkpoint per scene, and Amendment 10 a calls the PSNR ratio the wrong measure of generalization.

### What section 30 settles, and what it does not

- **Settled (from the records):** which outcome placed each scene; that no OGC outcome placed any; that drjohnson and
  playroom were placed on none; that GN-VQ's metric is the AC block of the one OGC's VQ ran on here.
- **Not settled:** whether the selection moved OGC's lead, and by how much. Nothing here is a test.

## 31. Indoor and outdoor scenes (post hoc, report only, no new run, no new BD value; computed on 2026-11-14 from section 29's values after every verdict, undeclared) — every indoor scene's P1 is above every outdoor scene's, in a split confounded with section 30's selection, the datasets, the data factor and the camera

**Post hoc, report only.** The means below were first computed from section 29's table on 2026-11-14, before this note
and without a declaration; this section recomputes them from section 28's values and adds the labels' sources. Nothing
here is a test, no standard error is computed, and no cause is claimed.

### The labels and where they come from

Section 29's indoor and outdoor column was this project's description. Here each label is traced to the dataset's own
paper where that paper gives one, else to one later paper that uses the scene (the rows are in `paper/QUOTES.md`):

| Scene | Label | Source |
|---|---|---|
| bonsai, counter, kitchen, room | indoor | Mip-NeRF 360's per-scene Table 5 (arXiv 2111.12077v3, p. 17) groups them under "Indoor" |
| flowers, treehill | outdoor | the same table groups them under "Outdoor" |
| playroom | indoor | Scalable Inside-Out IBR (Hedman et al. 2016), from which Deep Blending took 4 of its scenes (Deep Blending, Sec. 5.2): "PLAYROOM: A medium-sized" ... "livingroom", one of "a variety of indoor environments" (Sec. 6) |
| drjohnson | indoor | the same paper's Fig. 1: photos of "'Dr Johnson's house', London", whose curators "were keen to have their rooms digitized" |
| train, truck | outdoor | not their dataset's paper: Tanks and Temples labels no scene (it puts Train in the intermediate group, with "outside-looking-in camera trajectories", says "The train was imaged on a sunny day", Sec. 5.1, and does not describe Truck). A later paper does: Speedy-Splat (Hanson et al., CVPR 2025), Sec. 5.1: "We also include the outdoor train and truck scenes from the Tanks & Temples dataset" |

- playroom and drjohnson are matched to the Inside-Out scenes by name. Deep Blending's own paper says only "There are 5
  indoors scenes" (Sec. 5.2) without naming them; Speedy-Splat's same sentence calls them "the indoor drjohnson and
  playroom scenes".
- So eight labels (the six indoor scenes, flowers and treehill) come from a dataset's own paper, and train's and truck's
  from a later paper that uses the scenes.

### The means (registered parabola / PCHIP, dB, over section 28's values)

| Set | Scenes | P1 | P2 | P_FT |
|---|---|---|---|---|
| indoor | bonsai, counter, kitchen, room, drjohnson, playroom | +0.3904 / +0.3979 | +0.2020 / +0.2042 | +0.0467 / +0.0499 |
| outdoor | truck, flowers, treehill, train | +0.1068 / +0.1119 | +0.0592 / +0.0601 | +0.0047 / +0.0002 |

- **Every indoor scene's P1 is above every outdoor scene's, under both fits:** the lowest indoor P1 is drjohnson's
  (+0.2765 / +0.2885), the highest outdoor P1 truck's (+0.1486 / +0.1523). The order holds with only the eight labels
  from a dataset's own paper, since truck and train are both below every indoor scene.
- **P_FT is not so ordered:** the lowest indoor P_FT is drjohnson's (-0.0046 / -0.0027), the highest outdoor P_FT
  flowers' (+0.0341 / +0.0368).

### What the split is confounded with

- **Section 30's selection:** all six indoor scenes are gate scenes, and three of the four outdoor scenes (flowers,
  treehill, train) are development scenes chosen on GN-VQ's transfer. Apart from truck, the indoor/outdoor split is the
  gate/development split. Inside the gate, truck is the only outdoor scene, and its P1 (+0.1486) is the gate's lowest:
  one scene.
- **Dataset:** the indoor scenes are four Mip-NeRF 360 and two Deep Blending scenes; the outdoor scenes two Mip-NeRF 360
  and two Tanks and Temples scenes.
- **Data factor:** indoor Mip-NeRF 360 at 2 and Deep Blending at 1; outdoor Mip-NeRF 360 at 4 and Tanks and Temples at 1.
- **Camera:** Mip-NeRF 360's outdoor and indoor scenes were taken with different cameras (its Appendix D).
- **Experiment:** the gate scenes' P_FT is E6 part (b)'s, pre-registered; the development scenes' is E6 part (a)'s,
  descriptive.

### What section 31 settles, and what it does not

- **Settled (descriptive):** the means above, and that every indoor P1 is above every outdoor P1 under both fits.
- **Not settled:** any cause. With these ten scenes indoor/outdoor cannot be separated from set membership, dataset,
  data factor or camera; the comparison is post hoc, has no standard error, and is not a test.

## 32. GN-VQ's train-to-test transfer against OGC's lead, per scene (post hoc, report only, existing data only, declared before computing these) — declared 2026-11-24; P1 and P2 rank almost as the ratio does (rho +0.95 and +0.93 on eight scenes), P_FT does not, and set membership is not separated

**Declaration (2026-11-24), committed and pushed alone, before any value below is computed.** A **post hoc
correlation, report only.** It reads only committed files on the CPU; no run, no new BD value, no verdict changed.

**What has already been seen (disclosure).** This is not a blind analysis. Every input is already committed and has been
read: section 10's table holds all eleven GN-VQ ratios, section 30's table repeats them (2026-11-14), and section 29's
table holds every P1, P2 and P_FT. Before this declaration Dace's reviewer had seen four of the ratios (treehill -1.06,
flowers 0.32, train 0.47, truck 0.56) and section 29's P1 table. The declaration fixes only the computation, not the
choice of question, which was made after those values were seen.

**The scenes.** Every scene with both an E2 GN-VQ ratio (section 10) and an OGC P1 (section 29): bonsai, counter,
kitchen, room, truck, flowers, treehill and train, n = 8. drjohnson and playroom have no ratio, and bicycle, garden and
stump no OGC row.

**The variables.**
- **ratio:** section 10's test PSNR gain divided by its train PSNR gain (GN-VQ over `lloyd_trace`, K = 65,536, seed 0,
  this project's gsplat checkpoints), computed from the table's 4-decimal gains, not its rounded ratio column.
- **P1, P2 and P_FT:** section 29's values under the registered fit (section 28's), with PCHIP beside them; P1 and P2 are
  E5's on the gate scenes and E6 part (a)'s on the development scenes, P_FT E6 part (b)'s and E6 part (a)'s.

**What is computed.**
1. A table: per scene, the ratio, P1, P2 and P_FT (registered / PCHIP).
2. **Spearman's rank correlation** of the ratio with each of P1, P2 and P_FT, with n stated and an **exact two-sided
   p-value** over all n! orderings (no ties are expected; if any occur, mid-ranks, and the permutation p counts
   |rho| >= the observed |rho| with a 1e-12 tolerance). Under the registered fit; the PCHIP values' rho and p reported
   beside, as a description only.
3. **The same with treehill removed** (n = 7), because its ratio (-1.06) is far from the rest.

**How it is read.** Six correlations, no correction for multiplicity, no criterion and no verdict: a rho and its exact p
are reported as numbers. The ratio and the P values come from different quantizers, hosts and checkpoints (GN-VQ in
gsplat's PNG codec on this project's checkpoints; OGC in C3DGS on INRIA's); the development scenes' P values are E6 part
(a)'s, descriptive; and section 30 records that the ratio picked the development scenes, so the ratio and the gate
membership are not independent. No cause is claimed in either direction.

**Checker:** `bench/gn/check_s32.py` recomputes every value from section 10's table and `bench/gn/check_s29.py`'s facts,
the exact p by enumeration, and checks each number against the text.

### Results (computed on 2026-11-24, after the declaration `98d1aba8` was pushed)

Per scene: the ratio (section 10's gains, unrounded), and P1, P2 and P_FT (registered / PCHIP, dB):

| Scene | Set | Ratio | P1 | P2 | P_FT |
|---|---|---|---|---|---|
| bonsai | gate | +0.7774 | +0.4841 / +0.4883 | +0.3205 / +0.3221 | +0.0622 / +0.0656 |
| counter | gate | +0.7228 | +0.3192 / +0.3224 | +0.1655 / +0.1674 | +0.1058 / +0.1038 |
| kitchen | gate | +0.8535 | +0.4111 / +0.4231 | +0.2757 / +0.2796 | +0.0125 / +0.0250 |
| room | gate | +0.6103 | +0.3869 / +0.3921 | +0.1750 / +0.1761 | +0.0560 / +0.0566 |
| truck | gate | +0.5575 | +0.1486 / +0.1523 | +0.1000 / +0.1016 | +0.0173 / +0.0182 |
| flowers | development | +0.3184 | +0.1239 / +0.1277 | +0.0692 / +0.0710 | +0.0341 / +0.0368 |
| treehill | development | -1.0571 | +0.0251 / +0.0369 | +0.0025 / +0.0024 | -0.0262 / -0.0254 |
| train | development | +0.4664 | +0.1297 / +0.1306 | +0.0649 / +0.0654 | -0.0066 / -0.0290 |

Spearman's rho of the ratio with each value, exact two-sided p over all n! orderings (no ties):

| Scenes | n | Value | rho (registered) | exact p | rho (PCHIP) | exact p |
|---|---|---|---|---|---|---|
| all eight | 8 | P1 | +0.9524 | 0.0011 | +0.9524 | 0.0011 |
| all eight | 8 | P2 | +0.9286 | 0.0022 | +0.9286 | 0.0022 |
| all eight | 8 | P_FT | +0.5238 | 0.1966 | +0.5714 | 0.1511 |
| without treehill | 7 | P1 | +0.9286 | 0.0067 | +0.9286 | 0.0067 |
| without treehill | 7 | P2 | +0.8929 | 0.0123 | +0.8929 | 0.0123 |
| without treehill | 7 | P_FT | +0.2857 | 0.5560 | +0.4286 | 0.3536 |

- **P1 and P2 rank almost as the ratio does:** on all eight scenes P1's order differs from the ratio's by two adjacent
  swaps (counter with room, bonsai with kitchen). Without treehill the correlations stay above +0.89.
- **P_FT does not:** +0.29 to +0.57, with p from 0.15 to 0.56.
- **What this cannot separate:** the ratio chose the three development scenes (section 30), so the ratio and set
  membership move together; the three lowest ratios are the three development scenes, whose P values come from E6 part
  (a). With these eight scenes a correlation driven by the gate/development difference and one that holds within each set
  look alike. No within-set correlation was declared, and none is computed here.
- **Not a test of a hypothesis stated in advance:** the question was chosen after the inputs were seen (the disclosure
  above), six correlations are reported without correction, and no verdict is drawn.

### What section 32 settles, and what it does not

- **Settled (descriptive):** on these eight scenes GN-VQ's train-to-test transfer ratio and OGC's lead before
  fine-tuning are ranked almost alike (rho +0.95, exact p 0.0011); after fine-tuning they are not.
- **Not settled:** whether the ratio predicts P1 on unseen scenes, within either set, or for any cause. That would need a
  pre-registered test on scenes whose ratio and P1 are both unseen (`kaggle/drafts/E9_DL3DV_DRAFT.md` section 4).

## 33. R33: a training-views-only transfer ratio against OGC's lead (Amendment 21; exploratory, report only) — r_s is uninformative as registered (S_between 0.112824 against the threshold 0.112844, short by 1.95e-05; GPU runs are not bit-reproducible, so a rerun could fall on either side), so no correlation of r_s is computed; D_s is informative and its rho with P1 is -0.4061

**Registration.** Amendment 21 (`c697bcd6`, 2026-11-25) registered R33 before any R33 code change or data: the ratio
(d), the usefulness rule applied before any correlation (e), the secondary (f), what is computed (h) and the guard (i).
This section computes exactly h, nothing added. **Not blind** (Amendment 21 b): every scene's P1, P2 and P_FT
(section 29) and R29's result (section 32) were read before R33 was posed, and the scenes are selected (section 30).

**What ran.** Session 1 (counter) and session 2 (treehill, flowers, drjohnson, playroom, truck, kitchen, room, bonsai,
train), both at the pinned commit `1d7ec069`, the same wheel key restored in both, C3DGS `2a234af5` built in both, no
counter re-run and no deferred scene. The mechanics hold on all ten scenes (HANDOFF "R33 ingest", `d43adec1`): each
scene's training and test counts equal E5's or E6's split, no test image is in any fold, every r_f and D_f is finite,
OGC ran 15 iterations on every fold, every log has the guard line and none has `Forbidden`. One log-only field bug: each
fold's log line prints `ogc iters None` (`r33_cv_ratio.py` reads the wrong key); the records hold 15, and no value is
affected.

**A slip in this section's checker, disclosed.** A draft of `bench/gn/check_s33.py` gated Spearman(D_s, r_s), one of f's
reads, on D_s's rule alone and printed it once. Amendment 21 e forbids any correlation of r_s when r_s is
uninformative, so the checker now gates it on both rules; the value is not reported here or anywhere else.

### Per scene (Amendment 21 h.1)

Fold ratios r_f = gain_out / gain_in (folds 0-3), k_s, r_s (their mean), the ratio of the fold means, SE_naive and SE_s
(Nadeau-Bengio, sd with k_s - 1, n_out/n_in = 1/3); D_s (the mean of D_f) and its SE_s; D_probe; n_train:

| Scene | Set | n_train | r_f | k_s | r_s | Ratio of means | SE_naive | SE_s | D_s | SE_s (D) | D_probe |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bonsai | gate | 255 | 0.8657, 1.0648, 0.9262, 1.0180 | 4 | 0.9687 | 0.9676 | 0.0448 | 0.0684 | 0.5017 | 0.0332 | 0.1913 |
| counter | gate | 210 | 0.9500, 0.9987, 0.7797, 0.8864 | 4 | 0.9037 | 0.9031 | 0.0473 | 0.0722 | 0.6500 | 0.0256 | 0.2314 |
| kitchen | gate | 244 | 0.9375, 0.9180, 1.0502, 0.9379 | 4 | 0.9609 | 0.9605 | 0.0301 | 0.0460 | 0.4990 | 0.0174 | 0.1925 |
| room | gate | 272 | 0.9109, 0.7792, 1.0399, 0.8452 | 4 | 0.8938 | 0.8935 | 0.0556 | 0.0850 | 0.6002 | 0.0196 | 0.1908 |
| truck | gate | 219 | 0.9809, 1.0186, 1.0401, 0.8847 | 4 | 0.9811 | 0.9802 | 0.0344 | 0.0525 | 0.6301 | 0.0375 | 0.1901 |
| drjohnson | gate | 230 | 0.5183, 0.5343, 0.5926, 0.4538 | 4 | 0.5248 | 0.5245 | 0.0285 | 0.0436 | 1.3242 | 0.0251 | 0.3326 |
| playroom | gate | 196 | 0.6875, 0.7216, 0.7161, 0.6885 | 4 | 0.7034 | 0.7032 | 0.0090 | 0.0137 | 1.1847 | 0.0724 | 0.2971 |
| flowers | development | 151 | 0.7397, 0.8403, 0.7159, 0.8807 | 4 | 0.7942 | 0.7933 | 0.0395 | 0.0603 | 0.7798 | 0.0666 | 0.2299 |
| treehill | development | 123 | 0.6792, 0.7604, 0.6705, 0.8681 | 4 | 0.7446 | 0.7429 | 0.0459 | 0.0701 | 0.8306 | 0.0159 | 0.2603 |
| train | development | 263 | 1.0103, 0.9029, 0.8798, 0.8913 | 4 | 0.9211 | 0.9204 | 0.0301 | 0.0460 | 0.8512 | 0.0181 | 0.2567 |

Every fold has gain_in > 0, so every scene has k_s = 4 and no undefined fold. Every r_s is below 1 (0.5248 to 0.9811).
Every scene's D_s is at least 2.59 times its D_probe (the probe-noise floor of f).

### Amendment 21 e's rule, applied first

| Measure | Scenes with a value | S_between (1.4826 x MAD) | Median SE_s | 2 x median SE_s | SD (beside, not used) | Outcome |
|---|---|---|---|---|---|---|
| r_s | 10 | 0.112824 | 0.056422 | 0.112844 | 0.1468 | uninformative |
| D_s | 10 | 0.186816 | 0.025355 | 0.050711 | 0.2780 | informative |

- **r_s: uninformative.** Ten scenes have a ratio (at least 8 are needed), but S_between is below twice the median
  SE_s by 1.95e-05, 0.017% of the threshold. The rule is applied as registered: **no correlation of r_s is computed**
  (not with P1, P2 or P_FT, not with E2's ratio, not with D_s). The pinned `usefulness` and this checker's own
  implementation agree.
- **D_s: informative**, so f's read follows.

### Amendment 21 f's read (D_s informative)

Spearman's rho, exact p over all 10! = 3,628,800 orderings (no ties; P1's ranks are the same under the registered fit
and PCHIP):

| Pair | n | rho | One-sided p (negative) | Two-sided p |
|---|---|---|---|---|
| D_s with P1 (registered) | 10 | -0.4061 | 0.1237 (449,011 of 3,628,800) | 0.2475 |
| D_s with P1 (PCHIP) | 10 | -0.4061 | 0.1237 (449,011 of 3,628,800) | 0.2475 |
| D_s with n_train | 10 | -0.3818 | not declared | 0.2788 |

- D_s with P1 is the declared read (one-sided negative: a less stable metric, a smaller lead). It is reported as a
  number: report only, no criterion, no verdict, no multiplicity claim (h.4).
- D_s with n_train is f's check that D_s does not just track the view count; f states no threshold for it.
- Spearman(D_s, r_s), f's descriptive read, is not computed (r_s is uninformative; e).

### The registered reading, and what section 33 does not settle

- **Amendment 21 g's reading of a flat R33** (it names "uninformative by e" as flat): at training-level model fit,
  OGC's Gram metric transfers about equally well across these scenes' views as far as R33 can resolve, so whatever makes
  E2's ratio and P1 co-vary (section 32) is not shown to be metric transfer at fixed fit; what is left is the model's fit
  to unseen views and set membership (section 30). By g, it does **not** mean that R29's correlation is an artefact,
  that a model-unseen validation ratio would be flat, that the scenes' P1 differences are unpredictable, or that the
  metric transfers to test views.
- **Not settled:** any relation of r_s with P1, P2 or P_FT; whether the rule's outcome is stable under a rerun (C3DGS's
  seeded runs are not bit-reproducible on the GPU, section 15, and the margin is 1.95e-05); anything about test views,
  which R33 does not read.

### Closing note (2026-12-02; Dace's decisions after this section; no new value)

- **r_s stands as registered: uninformative,** S_between 0.112824 against the threshold 0.112844 (2 x the median SE_s),
  short by 1.95e-05. **No rerun of R33 will be made to resolve the margin.** GPU runs are not bit-reproducible
  (section 15), so a rerun could fall on either side of it, which is why the registered single run decides. The "Not
  settled" item above on a rerun's stability stays unknown, and no rerun will settle it.
- **Reporting rule, from this note on:** wherever R33 appears (FINDINGS, CLAIMS, the paper), it is stated with the two
  numbers (S_between 0.112824, threshold 0.112844) and the caveat that GPU runs are not bit-reproducible, never as
  "uninformative" alone. This section's title and its summary entry take that form with this note; CLAIMS follows in its
  own commit. The paper does not mention R33.
- **R34 is shelved:** its hypothesis needs a usable training-views-only ratio per scene, and R33 gives none. A variant
  built on D_s would be a post hoc design, chosen after this section's D_s values were seen; none is drafted.
- **E9 (a draft, nothing registered):** its rationale takes R33's outcome as Amendment 21 g reads it (a training-only
  proxy is not usable; nothing against R29 or against E9's model-unseen validation ratio), rho_s = 0.7 stays its sizing
  case, and D_s becomes a declared secondary on its drawn scenes (`kaggle/drafts/E9_DL3DV_DRAFT.md` v5).

## 34. E10: OGC's labels against its codeword rule (R39) and a Schur-complement diagnostic of per-splat compensation (R40) (Amendment 22; exploratory, report only) — R39: labels and rule are co-adapted (Amendment 22 e's table, row 4: interaction +0.2683 dB, 90% CI [+0.1870, +0.3497]); R40: both drop rules drop (mean g 0.1348 dB, below 0.26 dB for B and 0.2034 dB for C)

**Registration.** Amendment 22 (`2dbc5a36`, 2026-11-29) and its note 1 (`f127acfc`) registered E10 before any E10 code or
data: scenes and processes (c), R39's four rule cells (d), its contrasts, identity and outcomes (e), R40's diagnostic and
its two drop rules (f), the guards and code identity (g). **Not blind** (b): every gate scene's P1, P2 and P_FT and
E7's H1-H15 were read before E10 was posed, and the gate scenes are selected (section 30). Exploratory: no verdict on
any registered hypothesis changes. No Amendment 22 checker existed before the data, so `bench/gn/e10.py` was written
from Amendment 22 e, f and note 1 after the bundles were ingested and committed (`bf693278`) before its first run; it is
not edited after that run. The mechanics come from `bench/gn/e10_mechanics.py` (the same commit; the smoke checklist,
`kaggle/drafts/E10_SMOKE_CHECKLIST.md`, scripted). Every number below is in the two tools' output.

**What ran.** Two Kaggle sessions on 2x T4, both at the pinned commit `7a72fded`, the cached cu130 wheel restored in
both (key `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5`), C3DGS `2a234af5` built in both (with the declared
`<cstdint>` retry, Amendment 13 b), OGC's code from its URL at `49ccae72` (tree `9feebced`; the private dataset copy also
verified): S1 drjohnson, playroom and truck, S2 kitchen, room, bonsai and counter, no scene carried. Each scene ran four
processes (j = -1, 0, +1 at seed 0; j = 0 at seed 1), each settled on its first attempt with no out-of-memory event,
deadline cut or deviation, 25 rows all `ok`, and R40 after the j = 0, seed 0 process; drjohnson's processes ran with
its images on the CPU, as in E5. **Bundles:** `E10_bundle_S1.zip` sha256
`4007ab9a44685853ce0320e05f8e9ff44331e81983e24e7786f4b11934caeeb1` (393,206 bytes, 18 files) and `E10_bundle_S2.zip` sha256
`2e653c020ceca3dd0814de0863f13a48274e8f43b327460899872a9abaaf1ee2` (553,981 bytes, 22 files), ingested data only and
byte-exact (`a1a4cc21`, `kaggle/gn_e10/S1/`, `S2/`, `manifest.json`); both zips archived at `F:\bundles_archive\` and
re-hashed there, equal.

**Mechanics** (`e10_mechanics.py`: every check holds on all seven scenes). Test views are ceil(n / 8) on every scene
(drjohnson 33 of 263, playroom 29 of 225, truck 32 of 251, kitchen 35 of 279, room 39 of 311, bonsai 37 of 292, counter
30 of 240). The sanity line is `ok` in all 28 processes: d_rel 0.010954 to 0.030067 for oo against `ogc_gram` and 0.060757
to 0.088803 for cc against `c3dgs` (bound 0.5). R40: the training-view guard line on every scene and no `Forbidden`,
train/test overlap 0, the model unchanged, 64 probes, every gradient norm positive with no absent probe-view, the blocks
finite and nonzero, and the xyz set computed. Every row's `labels_survived` and `codebook_int8` are empty, in both sessions:
they are filled for fine-tuned rows only (`kaggle/e4p_hooks.py:471`, `:83-99`), and E10 fine-tunes none. The bundles hold CSV and JSON only, no e-mail address and no OGC source marker.

**Memory flag (S1).** R40's reserved peak on drjohnson was **15.35 GB of the T4's 15.64 GB** (allocated 12.43 GB): above
the checklist's bound (about 14 GB) and its projection (about 10-11 GB, the checklist's section 4); playroom's 13.88 GB
and truck's 12.75 GB were also above the projection. S2's peaks: kitchen 10.08, room 7.93, bonsai 6.38, counter 6.65 GB.
Every pass finished. The C3DGS runs reserved up to 10.70 GB (room, j = 0, seed 1); drjohnson's, 6.12 to 6.75 GB. Host
memory peaked at 17.32 GB of 33.66 GB (drjohnson). A future pass of this kind on a scene as large as drjohnson (2,841,542
colour-quantized splats) needs lighter accumulators first.

**OGC's seed is independent of the process seed (confirmed, as in E5).** OGC's VQ is called with `OGC_CALL`
(`bench/gn/e4p.py:55`: metric, iterations and chunk, no seed) through `kaggle/e4p_ogc.py:405-433` (`ogc_codebook`,
reached from `kaggle/e5_hooks.py:100`), so it runs at its function's default seed 0 with its own generator (OGC's
`vq.py:17`, `:21` at `49ccae72`), which makes its only random draws (`vq.py:33`, `:36`); its empty-cluster reseeding is a
deterministic top-k (`vq.py:83`). The process seed (`--seed`, `kaggle/gn_e10_scene.py:564`) seeds Python's, NumPy's and
torch's global generators for C3DGS (`kaggle/e3q_c3dgs_run.py:287`, C3DGS's `safe_state`), which OGC's generator does not
read. The records agree on all seven scenes: between the j = 0 processes seeded 0 and 1, the oo-against-`ogc_gram` sanity
record and the `ogc_gram`, `e10_oo` and `e10_oc` rows' distinct indices, codebook entries and both entropies are equal;
on C3DGS's side (`c3dgs`, `e10_cc`, `e10_co`, the cc-against-`c3dgs` record) they differ. **Consequence for Amendment
22's replicate structure:** on the O-label cells the seed-1 process varies only what the process seed reaches (C3DGS's
geometry VQ, and the GPU's non-determinism, section 15). Amendment 22 e takes every BD from the seed-0 curves and uses
the seed-1 process only for each contrast's j = 0 `SE_noise`, so it averages no BD over the two processes; but the
`SE_noise` of a contrast between O-label cells holds no OGC colour-VQ seed variation (BD_codeword | o, oo against oc:
`SE_noise` 0.0003 dB), and that of a contrast across label sets holds C3DGS's only. E5's P1 `SE_noise` had the same
structure (its `ogc_gram` rows also at seed 0 in both processes). Reported as registered, not changed.

**The summaries' "row missing after rerun (17 d)" is not a missing row.** Each session's `gn5_summary_S#.json` gives P2
and E5's two secondary pairs that message on every scene. The job's summary (`kaggle/gn_e10_scene.py:792-793`) runs E5's
primary and secondary pairs (`bench/gn/e5.py:73`, `:220`: P2 is `ogc_gram` against `ogc_scalar`, the secondaries use
`ogc_scalar` and `ogc_plain`) through `e5.pair_parts`, which gives that message to any pair whose curves have fewer than
three points (`bench/gn/e5.py:329-330`); E10 writes no `ogc_scalar` or `ogc_plain` row (its rows are `c3dgs`, `ogc_gram`
and the four cells, Amendment 22 c), and every one of its rows is present and `ok`. The summaries' per-scene P1 values
are E5's P1 computation applied to E10's rows: E10's own values, not E5's, and not used here except through `e10.py`.

### R39: the four rule cells (Amendment 22 e; registered fit, PCHIP beside)

Each contrast over each scene's common rate range (the intersection of the four cells' byte ranges over j = -1, 0, +1,
seed 0): the mean over the seven scenes, SE, the 90% t-interval (t 1.9432, 6 df), the scenes above 0, and the j = 0
`SE_noise` from the seed pair:

| Contrast | Mean (dB) | SE | 90% CI | Positive | `SE_noise` |
|---|---|---|---|---|---|
| BD_assign | +0.1597 | 0.0270 | [+0.1073, +0.2122] | 7 of 7 | 0.0033 |
| BD_codeword | +0.1868 | 0.0259 | [+0.1365, +0.2371] | 7 of 7 | 0.0006 |
| Interaction I | +0.2683 | 0.0419 | [+0.1870, +0.3497] | 7 of 7 | 0.0012 |
| BD_assign &#124; c (OGC's labels, C3DGS's rule) | +0.0255 | 0.0347 | [-0.0419, +0.0930] | 4 of 7 | 0.0031 |
| BD_assign &#124; o (OGC's labels, OGC's rule) | +0.2939 | 0.0336 | [+0.2286, +0.3592] | 7 of 7 | 0.0035 |
| BD_codeword &#124; c (OGC's rule, C3DGS's labels) | +0.0526 | 0.0115 | [+0.0302, +0.0750] | 7 of 7 | 0.0011 |
| BD_codeword &#124; o (OGC's rule, OGC's labels) | +0.3210 | 0.0456 | [+0.2323, +0.4096] | 7 of 7 | 0.0003 |
| P1* = BD(oo against cc) | +0.3465 | 0.0417 | [+0.2655, +0.4276] | 7 of 7 | 0.0031 |
| P1_common = BD(`ogc_gram` against `c3dgs`) | +0.3555 | 0.0443 | [+0.2693, +0.4416] | 7 of 7 | 0.0033 |
| Literal-row residual P1_common - P1* | +0.0090 | 0.0044 | [+0.0004, +0.0175] | 5 of 7 | 0.0005 |

PCHIP, beside: BD_assign +0.1648, BD_codeword +0.1891, I +0.2701 [+0.1878, +0.3523], BD_assign | c +0.0298
[-0.0389, +0.0985], BD_assign | o +0.2998, BD_codeword | c +0.0540 [+0.0310, +0.0770], BD_codeword | o +0.3241, P1*
+0.3539, P1_common +0.3623, residual +0.0085 [+0.0004, +0.0165]; the same table row.

Per scene (registered; BD_assign, BD_codeword, I, P1*): bonsai +0.1392, +0.3287, +0.5063, +0.4679; counter +0.1765,
+0.1517, +0.2355, +0.3283; kitchen +0.2197, +0.1845, +0.2635, +0.4041; room +0.2046, +0.1734, +0.2689, +0.3780; truck
+0.0398, +0.1105, +0.1864, +0.1503; drjohnson +0.0994, +0.1620, +0.2416, +0.2613; playroom +0.2389, +0.1967, +0.1762,
+0.4356. The identity P1* = BD_assign + BD_codeword, and I in both of its forms, hold on every scene under both fits.

- **The table's outcome: row 4, "labels and rule are co-adapted"** (registered fit and PCHIP alike). The interaction's
  90% interval lies wholly above delta = 0.07 dB (lower bound +0.1870), so by Amendment 22 e the main effects are not read
  alone (both carry, with shares 0.4609 and 0.5391 of P1*, reported and not read), and the four simple effects are. OGC's
  labels gain little under C3DGS's rule (BD_assign | c +0.0255 dB, interval [-0.0419, +0.0930], 4 of 7 scenes positive)
  and much under OGC's rule (BD_assign | o +0.2939 dB, 7 of 7); OGC's rule gains little on C3DGS's labels (BD_codeword |
  c +0.0526 dB, [+0.0302, +0.0750], 7 of 7) and much on OGC's labels (BD_codeword | o +0.3210 dB, 7 of 7). Each simple
  effect on C3DGS's side is a small part of P1* (+0.3465 dB): the lead needs OGC's labels and OGC's codeword rule
  together.
- **The literal-row residual does not carry:** +0.0090 dB, interval [+0.0004, +0.0175], inside +-delta (5 of 7
  positive), so how each method ends its iterations (C3DGS's EMA lag, OGC's final reassignment) adds no part of P1 at
  E7's margin.
- **Where the rows' curves end:** on bonsai, counter, room and playroom a literal row's curve ends inside the cells'
  common range (`c3dgs`'s at the high end on all four, and on bonsai also `ogc_gram`'s at the low end), so P1_common
  there extends that row's fit beyond its points; P1* and the cell contrasts do not (the range is the cells').
- **Beside it, as Amendment 22 e asks:** E5's registered P1 computation on E10's own rows (each pair's own range):
  bonsai +0.4822, counter +0.3206, kitchen +0.4108, room +0.3883, truck +0.1479, drjohnson +0.2752, playroom +0.4632,
  mean +0.3555. These are E10's rows, not E5's (section 19's values are not used or pooled here).

**The diagonal cells are not the literal rows (reported unjudged; Amendment 22 g).** PSNR(e10_cc) - PSNR(`c3dgs`) per
process runs from -0.0074 dB (counter, j = 0, seed 0) to +0.0323 dB (playroom, j = 0, seed 1), and PSNR(e10_oo) -
PSNR(`ogc_gram`) from -0.0030 dB (truck, j = +1) to +0.0018 dB (kitchen, j = +1). `e10_cc` keeps C3DGS's labels but not
its codewords (the fixed point of C3DGS's update, not its EMA's output; d_rel 0.060757 to 0.088803 above), so P1's
attribution to labels and rule comes only from the cell contrasts above, never from a cell against the literal `c3dgs`
row.

### R40: the Schur-complement diagnostic (Amendment 22 f, note 1; training views only)

The declared reading (all 64 probes, the noise-scaled ridge), per scene: the GN-predicted training-view gain g, the
recoverable fraction f, rho_e and rho_tr, the share of colour-quantized splats with a negative e^T S e (note 1 a), the
share whose compensation exceeds half an int8 step in opacity or the scaling factor, and the probe-consistent rho_e and g
(note 1 b):

| Scene | g (dB) | f | rho_e | rho_tr | Negative e^T S e | Half-step share | Consistent rho_e | Consistent g |
|---|---|---|---|---|---|---|---|---|
| bonsai | 0.1199 | 0.2536 | 0.7464 | 0.8982 | 0.00859 | 0.8517 | 0.7170 | 0.1199 |
| counter | 0.1098 | 0.2500 | 0.7500 | 0.9166 | 0.00940 | 0.8780 | 0.7174 | 0.1098 |
| kitchen | 0.1089 | 0.2294 | 0.7706 | 0.9295 | 0.00589 | 0.9184 | 0.7516 | 0.1089 |
| room | 0.0844 | 0.2797 | 0.7203 | 0.8801 | 0.01272 | 0.8286 | 0.6772 | 0.0844 |
| truck | 0.1025 | 0.3327 | 0.6673 | 0.8772 | 0.00958 | 0.7716 | 0.6314 | 0.1025 |
| drjohnson | 0.2095 | 0.2164 | 0.7836 | 0.9285 | 0.01545 | 0.8691 | 0.7451 | 0.2095 |
| playroom | 0.2087 | 0.2121 | 0.7879 | 0.9220 | 0.01504 | 0.9161 | 0.7585 | 0.2087 |
| **mean** | **0.1348** | **0.2534** | **0.7466** | **0.9074** | | | **0.7140** | **0.1348** |

Means of g at the other readings: the fixed 1e-3 ridge 0.1394, the fixed 1e-2 ridge 0.1369, split halves A and B
0.1358 and 0.1357 (noise-scaled ridge).

- **The two drop rules (R42): both ideas are dropped.** B (a compensation-aware metric): the mean g, 0.1348 dB, is below
  0.26 dB. C (training-free compensation): it is below T_C = 0.2034 dB. Neither is undecided: the fixed 1e-3 ridge (mean
  g 0.1394) and the probe-consistent reading (0.1348) drop both as well. T_C's input checks: FT_gain recomputed from E6's
  committed rows has mean +0.8136, equal to the declared table's to 5e-5 on every scene, every carried copy equal.
- **Beside, not deciding:** every scene's g is at least 0.07 dB (share 1.0000); the {alpha, u, xyz} set's mean g, for C
  only, is 0.0588 dB (it enters neither rule). The half-step shares (0.7716 to 0.9184) are reported as Amendment 22 f
  lists them; their use is not declared, so any reading of them is post hoc and none is made here.
- **How Amendment 22 f reads it (declared):** g is a training-view, GN-predicted upper bound (first order, no int8
  rounding of the compensation, estimator noise biasing it up), and for B a proxy, not B's gain. Its declared reading of
  a small g: per-splat, first-order compensation through opacity and the scaling factor cannot absorb the colour VQ's
  error, so the shrink E7 measured (H5) must come through the parameters this diagnostic does not cover (the kept
  splats' colours, the geometry codebook, second-order or cross-splat effects of opacity), not through the codewords
  (H5). "Small" here is the rules' call at their thresholds, nothing more: on training views about a quarter of C3DGS's
  colour error (mean f 0.2534) is first-order recoverable, worth a predicted 0.1348 dB on average.

### What section 34 does not settle (Amendment 22 i)

Whether a compensation-aware metric or closed-form compensation would help as a method: R40 bounds the per-splat
first-order part only, on training views. Whether labels or rule carry the lead after fine-tuning: R39 is training-free;
E7's K arm and E8 speak to that. Why labels and rule are co-adapted: R39 measures that they are, on seven selected
scenes, not why. The literal-codebook variant (Amendment 22 d) was not run.

### Dated note (2026-12-04; Dace's review of this section; no new value)

Committed alone, after this section (`abf92ef1`) and its tools' output (`57e1844b`). Every value it names is above or in
`kaggle/gn_e10/analysis/e10_analysis.txt`; no number, reading or outcome of this section changes.

- **a. What could be seen before `bench/gn/e10.py` first ran.** `e10.py`, its residual reading included, was written
  after the mechanics checks on the extracted bundles and committed (`bf693278`) before its first run, and no cell
  contrast existed before that run: on all seven scenes the job's summaries (`gn5_summary_S1.json`,
  `gn5_summary_S2.json`) hold only E5's pairs, of which P1 (`ogc_gram` against `c3dgs`) alone has a value, and no log
  tail prints a BD. What could be seen before it: the mechanics records (the smoke checklist's items, scripted by
  `bench/gn/e10_mechanics.py`); R40's records, each scene's g included (each log tail prints the scene's R40 line: g, f,
  rho_e, rho_tr, the negative e^T S e share and the probe-consistent g); the summaries' per-scene P1 lines, the only BD
  values that printed (the checklist: «The BD values, d_rel, g, f and rho print and will be seen»,
  `kaggle/drafts/E10_SMOKE_CHECKLIST.md:10`); and one R40 record's xyz half-step shares (room), printed while that
  record's layout was checked. **Dace's statement (2026-12-04), recorded as given:** "Dace's review of the S2 bundle
  (2026-12-03, in chat) saw R40's per-scene g in the log tails and the summaries' per-scene P1, and computed per-row
  PSNR and size gaps between the diagonal cells and the native rows (e10_cc vs c3dgs, e10_oo vs ogc_gram) on the S2
  scenes. No gap or contrast number reached the checker's author; only mechanics numbers and qualitative flags did."
- **b. The residual row's reading** was fixed while `e10.py` was written, after the bundles were extracted and before
  any contrast was computed (a). Amendment 22's text on level and side (`kaggle/PREREG_GN.md:4906-4917`): the inference
  is «the mean over the seven scenes, SE = SD / sqrt(7), the 90% t-interval (6 df)»; the table's rows say «carries
  (90% lower bound > delta)» for BD_assign and BD_codeword and «carries (|I| lower bound > delta)» for the interaction;
  the residual's row says only «residual P1_common - P1* carries», with no level and no side. `e10.py` reads it at the
  declared 90% level, two-sided, as the interaction is read (its docstring: «Interpretation (the text does not define
  it)»), and prints the one-sided reading beside. From the committed output (registered fit; PCHIP's residual, +0.0085
  dB [+0.0004, +0.0165], reads the same in every row):

  | Reading | Carries if | The residual | Carries |
  |---|---|---|---|
  | The reading used: two-sided, at the declared 90% level | the 90% interval lies wholly outside [-delta, +delta] | +0.0090 dB, [+0.0004, +0.0175] | no |
  | One-sided, at the declared level | the 90% lower bound > delta | lower bound +0.0004 dB | no (`residual_carries_one_sided` false) |
  | Two-sided, at the declared level | as the reading used: the declared interval is the two-sided 90% one | as above | no |
  | The declared level, if not 90% | none: Amendment 22 declares the 90% t-interval and names no alpha | - | - |

  Any other level or side reads the same: the residual's mean, +0.0090 dB, lies inside [-delta, +delta], and every
  interval or one-sided bound around it contains the mean, so none lies wholly outside +-delta. Row 4 does not rest on
  the residual: it rests on the interaction, whose 90% lower bound (+0.1870 dB) is above delta either way (the
  interval lies wholly above +delta; the one-sided bound exceeds delta). No reading changes row 4.
- **c. R40: every choice `e10.py` makes in the two drop rules,** against Amendment 22 f and note 1. Each scene's g could
  be seen before `e10.py` was written (a), so each choice is marked declared or not; for the one that is not, every
  alternative is read from the committed output.

  | Choice | What `e10.py` does | Declared in Amendment 22? | Every alternative |
  |---|---|---|---|
  | g's reading in the rules | the declared reading: all 64 probes, the noise-scaled ridge | yes: f, «Ridge on H_gg (declared): lambda_i = (tr H_gg,i / 2) x max(1e-3, 1 / sqrt(64 n_vis,i))»; note 1 a, «R40's declared rho_e, rho_tr, f and g» | - |
  | The mean over scenes | the mean of the seven scenes' g, each scene once | yes: f, «dropped if the mean over scenes of g < 0.26 dB» and «dropped if the mean over scenes of g < T_C» | - |
  | The ridge check | the fixed 1e-3 ridge's mean g against the same threshold; a disagreement holds the idea | yes: f, «if the primary ridge drops an idea but the fixed 1e-3 ridge does not (or the reverse), that idea is "undecided" and stays held» | - |
  | Which probe-consistent reading enters note 1 b's check | the one at the declared reading (all 64 probes, the noise-scaled ridge) | **no:** note 1 b, «If the declared and the probe-consistent readings disagree on a rule (one drops an idea, the other does not), that idea is "undecided"», names no ridge or half | all nine probe-consistent means in the output (three ridges, with all probes and with each half) lie between 0.1348 and 0.1405 dB, below T_C (0.2034 dB) and 0.26 dB: B and C drop under each; in every reading the probe-consistent g equals the declared g |
  | The fixed 1e-2 ridge and the split halves | reported, in neither rule | yes: f, «Beside it: fixed 1e-3 and 1e-2, and a split-half reading (probes 1-32 against 33-64)»; only the 1e-3 ridge is named in the rule | - |
  | T_C | the declared 0.2034 dB; FT_gain recomputed from E6's rows as a check only | yes: f, «T_C = max(0.10, 0.25 x 0.8136) = 0.2034 dB» | - |
  | The comparison | strict "<", on unrounded means | the "<" yes (as quoted); rounding is not mentioned | rounding the means and thresholds to two or more decimals changes neither rule |
  | The xyz set | reported for C only, in neither rule | yes: f, «enters neither rule» | - |

- **d. The scope of "co-adapted".** The 2 x 2 swaps one half of each jointly fitted pair without re-fitting: oc puts
  C3DGS's codeword rule on OGC's labels and co puts OGC's rule on C3DGS's labels, each cell the rule's codewords for the
  given labels (Amendment 22 d), and nothing is iterated afterwards. Each label set was produced together with its own
  method's codewords (each method's last assignment is against its own final codebook, so each label set is close to a
  fixed point of its own method's assign-and-update iteration; the mechanics' sanity line gives how close the diagonal
  cells' codebooks are to the literal rows'), so a positive interaction is partly expected by construction.
  **Supported:** OGC's training-free gain needs its labels and its codeword rule together, at the converged state each
  method reached. **Not supported:** that OGC's assignment metric has no value on its own (OGC's labels were never
  re-derived under C3DGS's rule, nor C3DGS's labels re-converged under OGC's), or what a re-fit (labels and codewords
  iterated together under a crossed pair) would give.
- **e. How E29 bears on R39.** R39's 90% intervals are between-scene t-intervals over each scene's seed-0 value, SE =
  SD / sqrt(7) with 6 df (`bench/gn/e10.py:191-213`); they do not use `SE_noise`, which is printed beside them and
  enters no rule (`e10.py:265-270`). Each scene's value carries one draw of OGC's colour VQ (its seed 0, on that scene's
  data), so OGC's seed variation is inside the between-scene spread as one draw per scene, and E29 does not make these
  intervals anti-conservative. What stays conditional on OGC's seed 0: each scene's value, and so the counts of
  positive scenes (7 of 7, 4 of 7, 5 of 7), which no rule uses; and the `SE_noise` column beside the table, which
  holds no OGC colour-VQ seed variation on contrasts among O-label cells (E29).

## 35. E29's break-even: how large OGC's colour-VQ seed noise would have to be to change each decision that uses the seed pair's noise (post hoc, report only, declared before computing these) — declared 2026-12-05; no value below is computed yet

**Declaration (2026-12-05), committed alone, before any value below is computed.** A **post hoc sensitivity, report
only**, from committed bundles on the CPU: no run, no new BD value, and no registered verdict, test of record or claim's
status can change through it. It replaces the OGC-seed check as scoped on 2026-12-04 (OGC's colour VQ at seeds 1-4 on the
unfine-tuned rows only; HANDOFF "Section 34 review, E29 and E9 v7"), because the decisions E29 leaves closest to their
bars are E6's and E7's, which are on fine-tuned rows (Dace's instruction, 2026-12-04).

**Why.** E29 (`paper/CLAIMS.md`; section 34): OGC's colour VQ ran at its own default seed 0 in every process, so every
noise measured from the j = 0 seed pair holds no OGC colour-VQ seed variation. Call that variation's SD, in protocol ii's
PSNR at one point of one OGC row, sigma_O. This section asks, for each decision that uses such noise, how large sigma_O
would have to be to change it (its break-even), and sets that beside a proxy for sigma_O measured on the same pipeline.

**What has already been seen (disclosure).** This is not a blind analysis.
- Every input of the break-even values is printed: `P_bar`, `SD_pool` and n of E5's P1 and P2 and E6's P_FT (sections 19,
  21 and 25), the leave-one-out cases (section 22 a), and E7's `Δ_bar`, `SD_pool`, `SD_BD`, the exploratory sensitivity's
  `SD_pool` and the replicate's across-scene SD (section 26). While drafting this note Claude checked the break-even
  algebra by hand on section 25's printed inputs for P1, P2 and P_FT; no other break-even value was computed.
- Each scene's P and Δ is printed (sections 19, 21 and 26), so the count distances below were computable by hand; none was
  computed.
- The proxy's inputs, the single rows' protocol ii PSNR in both j = 0 processes, are not printed in FINDINGS (a search for
  the seed-1 processes finds only bytes and timings) and have not been tabulated; no proxy value has been computed.
- Section 34 and E29's row state one fact the proxy rests on: in E10, OGC's side is equal between the j = 0 processes
  seeded 0 and 1 on all seven scenes.
- The question and the decision rule below were set by Dace after reading E29's margins (`paper/CLAIMS.md`, `76b22016`).

**The decisions.** Every decision E29 classes as using within-scene seed-pair noise (HANDOFF "Section 34 review, E29 and
E9 v7"; CLAIMS' E29 lines), each with its registered standard error and, where it differs, the standard error in the
form that matches one seed-0 curve per scene, `SD_pool` / sqrt(n) (section 25):
1. **E5's P1, criterion 3** (`kaggle/PREREG_GN.md:2629`): r(`P_bar`) > 2 x r(`SE_noise`), `SE_noise` = `SD_pool` /
   sqrt(2 n); also with `SD_pool` / sqrt(n).
2. **E5's P2, criterion 3:** the same.
3. **E6's P_FT, criterion 3** (`kaggle/PREREG_GN.md:3533`): the same, on the fine-tuned rows.
4. **E6's leave-one-out** (section 22 a, descriptive): criterion 3 with each scene left out in turn (n = 6, that case's own
   `SD_pool`), both forms.
5. **E7's tests of record** (`kaggle/PREREG_GN.md:4045`-`4073`): both primaries' superiority and equivalence families with
   `SE` = `SD_pool` / sqrt(n) (one form only); the decision is the pair of outcomes, each "equivalent; not superior".
   Reported beside it, as a component that cannot change an outcome by itself because Δ_refit's count fails: Δ_refit's
   superiority criterion 3 (3.612 against 2.841, section 26).
6. **E7's robustness reading** (`kaggle/PREREG_GN.md:4091`): the same tests with `SE_BD` = sqrt(2) x `SD_BD` / sqrt(n); the
   decision is the pair of outcomes, and with 5 the fragile flag.
7. **E7's exploratory sensitivity** (declared at `c95c369f`; section 26): drjohnson's j = 0 pair out of the noise pooling,
   6 degrees of freedom.
8. **E7's replicate reading** (section 26, "Post-hoc observations"): `SE` = the replicate pair's across-scene SD / sqrt(n),
   n - 1 degrees of freedom.

Not included: R33's `SE_s` (classed mixed in E29), the scene-spread readings (between-scene), and the report-only
replications (E6's P1 replicated, E7's g.4), which decide nothing.

**How sigma_O enters.** As an extra per-measurement variance (Dace's default): wherever a decision's standard error is
built from a per-measurement SD (`SD_pool`, `SD_BD` or the replicate's SD), it is built instead from sqrt(SD^2 + k x
sigma_O^2), with the same divisor and every other input as registered (`P_bar`, `Δ_bar`, each scene's value, the counts,
the critical values, Holm's orders and the rounding to 9 decimals where the registered rule rounds):
- **k = 1** where the paired difference holds one OGC row: P1 (`ogc_gram` - `c3dgs`), P_FT and its leave-one-out cases
  (`ogc_gram_ft` - `c3dgs_ft`).
- **k = 2** where it holds two: P2 (`ogc_gram` - `ogc_scalar`), and E7's primaries ((`ogc_gram_ft_g` - `c3dgs_ft_g`) -
  (`ogc_gram_ft` - `c3dgs_ft`), Δ_cb the same with CG and G), in readings 5, 7 and 8. **Assumption, named:** k = 2 treats
  the two OGC rows' seed effects as independent. They are not: P2's two rows run OGC's Lloyd from the same seed on the same
  splats, and E7's arms fine-tune the same OGC codebook (CLAIMS group H's E29 line). A positive correlation lowers the
  extra variance, so k = 2 gives the smaller, more cautious break-even.
- **`SE_BD`:** `SD_BD` is one arm's BD noise and each arm's BD holds one OGC row, so `SE_BD` becomes sqrt(2) x sqrt(`SD_BD`^2
  + sigma_O^2) / sqrt(n). **Assumption, named:** a j = 0 point's sigma_O stands for the BD's, Amendment 17 d's reading for
  `SE_noise`.

**The break-even.** For each decision and standard-error form, sigma_O* is the smallest sigma_O >= 0 at which the decision
differs from its value at sigma_O = 0. For a criterion r(bar) > c x r(SE) with SE = sqrt(SD^2 + k x sigma_O^2) / sqrt(a x
n) (a = 2 for sqrt(2 n), 1 for sqrt(n)), sigma_O* = sqrt((a x n x (bar / c)^2 - SD^2) / k), the rounding aside; the script
checks it against a bisection on the registered, rounded comparison. For E7's Holm families it is found numerically, by
bisection on the registered outcome functions with the inflated standard error, each family's order recomputed at every
sigma_O. A decision that no sigma_O can change (more noise cannot pass a failed criterion) has no
break-even, and is reported so. At sigma_O = 0 the script must reproduce every registered value it uses (`P_bar`, `Δ_bar`,
`SD_pool`, `SD_BD`, the standard errors, the statistics and the outcomes) from the bundles, or it stops.

**The proxy for sigma_O.** C3DGS's own colour-VQ seed SD from the j = 0 seed pair, measured on the matching pipeline: the
C3DGS row varies with C3DGS's VQ seed and the geometry (and the fine-tuning), the OGC row with the geometry (and the
fine-tuning) only. Per scene, with x_p a row's protocol ii PSNR in the j = 0 process seeded p, a row's pair variance is
(x_0 - x_1)^2 / 2, and proxy^2 = the C3DGS row's pair variance minus the OGC row's. Pooled: the mean over the scenes of
the C3DGS row's pair variance minus the same mean for the OGC row. The proxy is sqrt(proxy^2), reported as 0, flagged,
where proxy^2 <= 0 (each scene has one degree of freedom, so a negative value can occur by chance).
- **Unfine-tuned:** rows `c3dgs` and `ogc_gram`, in E5 (`kaggle/gn_e5/S1/gn5/`, `S2/gn5/`, `S3/gn5/`) and in E10
  (`kaggle/gn_e10/S1/gn10/`, `S2/gn10/`): per scene and pooled for each, and pooled over both (14 scene pairs), the
  matching proxy for E5's decisions.
- **Fine-tuned:** rows `c3dgs_ft` and `ogc_gram_ft` in E6 part (b) (`kaggle/gn_e6/S1/gn6/`, `S2/gn6/`, `S3/gn6/`): per
  scene and pooled, the matching proxy for E6's and E7's decisions.
- **Assumptions, named:** the geometry's (and the fine-tuning's) noise is similar in the two rows, so the difference
  isolates the VQ seed's share; C3DGS's colour-VQ seed SD stands for OGC's, though the two VQs differ (C3DGS's
  importance-weighted k-means, OGC's Gram-metric Lloyd); E5 and E10 ran at different commits and Kaggle images (section
  34) and are pooled because both are unfine-tuned.

**The counts (descriptive, no probability model).** For each count criterion, each scene's value in units of its
decision's pooled per-measurement SD (`SD_pool`), and in units of sqrt(`SD_pool`^2 + k x proxy^2) with the matching
pooled proxy: E5's P1 and P2 (7 of 7, 5 needed); E6's P_FT (6 of 7, 5 needed) and each leave-one-out case (5 needed of 6,
with that case's own `SD_pool`); E7's Δ_refit superiority count (3 of 7 with `Δ_bar`'s sign, 5 needed; k = 2).

**The decision rule (Dace's, stated before any value).** A targeted fine-tuned OGC-seed check is drafted only if the
smallest break-even sigma_O is below 2 x its matching pooled proxy; otherwise no run, disclosure only. Applied as: the
smallest sigma_O* over every decision above and both standard-error forms, against 2 x the pooled proxy that matches its
decision (unfine-tuned for E5's, fine-tuned for E6's and E7's). Also reported: each decision's sigma_O* over its matching
proxy, and whether the outcome would differ under the registered forms only, or with the smallest ratio in place of the
smallest sigma_O*. If these readings disagree, all are reported and Dace decides. Either way no check is declared or
drafted here: Dace reads the result first.

**How it is read.** Post hoc and report only. A break-even is a property of the registered computation, not an estimate of
sigma_O; the proxy is an indirect stand-in, with the assumptions above. Nothing here changes a registered verdict, a test
of record or a claim's status.

**Script:** `bench/gn/e29_breakeven.py` reads the committed bundles by explicit paths only (E5 S1-S3, E6 S1-S3, E7 S1-S11,
E10 S1-S2), through the registered code (`e5`, `e5_verdict`, `e6`, `e7` and `e10`, and `check_s26`'s tests with their own
degrees of freedom) with only the bundle folders made explicit, and writes its output to `kaggle/e29_breakeven/`. A test
on synthetic inputs checks the break-even algebra, the bisection and the proxy.

### Results (from the committed output; transcribed by `bench/gn/check_s35.py`, no value typed by hand)

Written by `check_s35.py`'s `render()` from `kaggle/e29_breakeven/e29_breakeven.json` (`774b9f19`) at the precision `e29_breakeven.md` prints; `check_s35.py` re-renders it and checks every number against that output. The heading's "no value below is computed yet" describes the declaration (`b3ba1253`); the dated note below (`d876010f`) fixes how the rule reads. Post hoc, report only: nothing here changes a registered verdict.

**Reproduction at sigma_O = 0:** 40 of 40 rows of the output's reproduction table agree (every registered value the script uses: sections 21, 22 a, 25 and 26).

**Break-even sigma_O\* per decision** (dB; sigma_O\* by bisection, the closed form beside it where one exists; the 4-decimal column rounds the bisection value; the rule's reading per section 35's dated note):

| Decision | Pipeline | k | Standard error | At sigma_O = 0 | sigma_O* | 4 decimals | Closed form | Matching pooled proxy | sigma_O* / proxy | The rule's reading |
|---|---|---|---|---|---|---|---|---|---|---|
| E5 P1, criterion 3 | unfine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.665594776 | 0.6656 | 0.665594777 | 0.015222069 | 43.726 | not below |
| E5 P1, criterion 3 | unfine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.470568516 | 0.4706 | 0.470568517 | 0.015222069 | 30.914 | not below |
| E5 P2, criterion 3 | unfine-tuned | 2 | registered, SD_pool / sqrt(2n) | holds | 0.247917477 | 0.2479 | 0.247917478 | 0.015222069 | 16.287 | not below |
| E5 P2, criterion 3 | unfine-tuned | 2 | SD_pool / sqrt(n) | holds | 0.175303848 | 0.1753 | 0.175303849 | 0.015222069 | 11.516 | not below |
| E6 P_FT, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.072520557 | 0.0725 | 0.072520558 | 0.000000000 | - | rule not applicable |
| E6 P_FT, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.045822182 | 0.0458 | 0.045822182 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, bonsai out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.058207848 | 0.0582 | 0.058207848 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, bonsai out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.032897786 | 0.0329 | 0.032897786 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, counter out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.048005105 | 0.0480 | 0.048005106 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, counter out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.027828216 | 0.0278 | 0.027828217 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, kitchen out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.076541321 | 0.0765 | 0.076541323 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, kitchen out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.049755180 | 0.0498 | 0.049755181 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, room out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.062677492 | 0.0627 | 0.062677492 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, room out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.038732621 | 0.0387 | 0.038732621 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, truck out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.072828772 | 0.0728 | 0.072828774 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, truck out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.045097320 | 0.0451 | 0.045097321 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, drjohnson out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.080426157 | 0.0804 | 0.080426157 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, drjohnson out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.051642104 | 0.0516 | 0.051642104 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, playroom out, criterion 3 | fine-tuned | 1 | registered, SD_pool / sqrt(2n) | holds | 0.062775169 | 0.0628 | 0.062775171 | 0.000000000 | - | rule not applicable |
| E6 leave-one-out, playroom out, criterion 3 | fine-tuned | 1 | SD_pool / sqrt(n) | holds | 0.036792067 | 0.0368 | 0.036792068 | 0.000000000 | - | rule not applicable |
| E7 tests of record (outcomes) | fine-tuned | 2 | registered, SD_pool / sqrt(n) | equivalent; not superior / equivalent; not superior | 0.044026520 | 0.0440 | - | 0.000000000 | - | rule not applicable |
| E7 robustness reading (outcomes) | fine-tuned | 2 | registered, sqrt(2) x SD_BD / sqrt(n) | equivalent; not superior / equivalent; not superior | 0.042256407 | 0.0423 | - | 0.000000000 | - | rule not applicable |
| E7 exploratory sensitivity (outcomes) | fine-tuned | 2 | SD_pool without drjohnson / sqrt(n), df 6 | equivalent; not superior / equivalent; not superior | 0.041589193 | 0.0416 | - | 0.000000000 | - | rule not applicable |
| E7 replicate reading (outcomes) | fine-tuned | 2 | replicate SD / sqrt(n), df n - 1 | equivalent; not superior / equivalent; not superior | 0.040469905 | 0.0405 | - | 0.000000000 | - | rule not applicable |

**Δ_refit's flip point:** E7 tests of record: Delta_refit's superiority criterion 3 (component; the count fails): at sigma_O = 0 it holds, and it would fail at sigma_O\* 0.008165252 dB (0.0082 to 4 decimals). More noise cannot pass the failed count, so this cannot change Δ_refit's outcome by itself: it can only reinforce "not superior".

**The proxy** (C3DGS row's j = 0 pair variance minus the OGC row's, dB^2; the proxy in dB, 0 where proxy^2 <= 0; the sign of each proxy^2 beside):

*unfine-tuned: E5*

| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | Sign of proxy^2 | proxy |
|---|---|---|---|---|---|
| bonsai | 5.503e-05 | 9.234e-06 | +4.579e-05 | + | 0.006767 |
| counter | 1.386e-04 | 2.807e-07 | +1.384e-04 | + | 0.011763 |
| kitchen | 2.282e-03 | 7.268e-04 | +1.555e-03 | + | 0.039437 |
| room | 3.806e-05 | 4.781e-08 | +3.802e-05 | + | 0.006166 |
| truck | 1.356e-04 | 1.314e-06 | +1.343e-04 | + | 0.011587 |
| drjohnson | 3.132e-04 | 3.823e-06 | +3.094e-04 | + | 0.017590 |
| playroom | 3.648e-05 | 8.673e-07 | +3.562e-05 | + | 0.005968 |
| pooled (7 scene pairs) | 4.284e-04 | 1.061e-04 | +3.224e-04 | + | 0.017955 |

*unfine-tuned: E10*

| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | Sign of proxy^2 | proxy |
|---|---|---|---|---|---|
| drjohnson | 2.023e-04 | 1.879e-08 | +2.022e-04 | + | 0.014221 |
| playroom | 1.903e-04 | 1.192e-04 | +7.113e-05 | + | 0.008434 |
| truck | 1.222e-04 | 2.996e-07 | +1.219e-04 | + | 0.011040 |
| kitchen | 3.726e-04 | 1.376e-05 | +3.588e-04 | + | 0.018943 |
| room | 3.373e-05 | 4.850e-06 | +2.888e-05 | + | 0.005374 |
| bonsai | 8.383e-05 | 1.731e-05 | +6.653e-05 | + | 0.008156 |
| counter | 1.400e-04 | 2.289e-06 | +1.377e-04 | + | 0.011736 |
| pooled (7 scene pairs) | 1.636e-04 | 2.253e-05 | +1.410e-04 | + | 0.011876 |

- unfine-tuned, E5 and E10, pooled over 14 scene pairs: mean C3DGS row pair variance 2.960e-04, mean OGC row pair variance 6.429e-05, proxy^2 +2.317e-04 (sign +), proxy 0.015222 dB.

*fine-tuned: E6 part (b)*

| Scene | C3DGS row pair variance | OGC row pair variance | proxy^2 | Sign of proxy^2 | proxy |
|---|---|---|---|---|---|
| bonsai | 1.131e-06 | 9.731e-05 | -9.618e-05 | - | 0.000000 |
| counter | 1.519e-04 | 4.361e-03 | -4.209e-03 | - | 0.000000 |
| kitchen | 2.550e-03 | 3.674e-05 | +2.513e-03 | + | 0.050134 |
| room | 4.279e-04 | 4.059e-03 | -3.631e-03 | - | 0.000000 |
| truck | 3.282e-07 | 6.073e-09 | +3.221e-07 | + | 0.000568 |
| drjohnson | 6.717e-04 | 1.392e-06 | +6.703e-04 | + | 0.025890 |
| playroom | 8.048e-05 | 1.769e-04 | -9.644e-05 | - | 0.000000 |
| pooled (7 scene pairs) | 5.548e-04 | 1.247e-03 | -6.927e-04 | - | 0.000000 |

Matching pooled proxies: unfine-tuned (E5 and E10) 0.015222 dB; fine-tuned (E6 part (b)) 0.000000 dB, reported as 0 because its proxy^2 is not positive, so the rule does not apply to the fine-tuned decisions (dated note a).

**Count distances** (descriptive: each scene's value in units of its decision's `SD_pool`, and of sqrt(`SD_pool`^2 + k x proxy^2) with the matching pooled proxy; on the fine-tuned decisions that proxy is the 0 above, so the two columns agree):

*E5 P1* (`SD_pool` 0.012122221; proxy 0.015222 dB; k = 1). Positive: 7 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.484060073 | +39.932 | +24.876 |
| counter | +0.319226727 | +26.334 | +16.405 |
| kitchen | +0.411145219 | +33.917 | +21.129 |
| room | +0.386923539 | +31.919 | +19.884 |
| truck | +0.148587944 | +12.257 | +7.636 |
| drjohnson | +0.276526313 | +22.812 | +14.211 |
| playroom | +0.464370802 | +38.307 | +23.864 |

*E5 P2* (`SD_pool` 0.000627531; proxy 0.015222 dB; k = 2). Positive: 7 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.320522033 | +510.767 | +14.883 |
| counter | +0.165453427 | +263.658 | +7.683 |
| kitchen | +0.275679656 | +439.309 | +12.801 |
| room | +0.175005021 | +278.879 | +8.126 |
| truck | +0.100030562 | +159.403 | +4.645 |
| drjohnson | +0.128071281 | +204.088 | +5.947 |
| playroom | +0.147096105 | +234.405 | +6.830 |

*E6 P_FT* (`SD_pool` 0.032555899; proxy 0.000000 dB; k = 1). Positive: 6 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.062187712 | +1.910 | +1.910 |
| counter | +0.105805442 | +3.250 | +3.250 |
| kitchen | +0.012493186 | +0.384 | +0.384 |
| room | +0.056026648 | +1.721 | +1.721 |
| truck | +0.017281080 | +0.531 | +0.531 |
| drjohnson | -0.004616264 | -0.142 | -0.142 |
| playroom | +0.048257314 | +1.482 | +1.482 |

*E6 P_FT leave-one-out* (each case's own `SD_pool`; proxy 0.000000 dB, k = 1)

| Left out | SD_pool | Positive | Needed | Smallest positive scene | its value / SD_pool | with the proxy |
|---|---|---|---|---|---|---|
| bonsai | 0.034980351 | 5 | 5 | kitchen | 0.357 | 0.357 |
| counter | 0.027489469 | 5 | 5 | kitchen | 0.454 | 0.454 |
| kitchen | 0.030123379 | 5 | 5 | truck | 0.574 | 0.574 |
| room | 0.030463686 | 5 | 5 | kitchen | 0.410 | 0.410 |
| truck | 0.035163809 | 5 | 5 | kitchen | 0.355 | 0.355 |
| drjohnson | 0.033683126 | 6 | 5 | kitchen | 0.371 | 0.371 |
| playroom | 0.035119930 | 5 | 5 | kitchen | 0.356 | 0.356 |

*E7 Delta_refit superiority count* (`SD_pool` 0.014714759; proxy 0.000000 dB; k = 2). Scenes with Δ_bar's sign (-): 3 of 7, 5 needed.

| Scene | Value (dB) | / SD_pool | / sqrt(SD_pool^2 + k proxy^2) |
|---|---|---|---|
| bonsai | +0.008159869 | +0.555 | +0.555 |
| counter | -0.031019954 | -2.108 | -2.108 |
| kitchen | -0.150079143 | -10.199 | -10.199 |
| room | +0.010155352 | +0.690 | +0.690 |
| truck | +0.004010650 | +0.273 | +0.273 |
| drjohnson | +0.026139422 | +1.776 | +1.776 |
| playroom | -0.007973844 | -0.542 | -0.542 |

**The rule's readings as the output computed them** (the declaration's three; on the fine-tuned decisions each compares against the proxy reported as 0, and section 35's dated note records them as "rule not applicable"):

- smallest sigma_O*, every form (as declared): E6 leave-one-out, counter out, criterion 3 (SD_pool / sqrt(n)), sigma_O\* 0.027828216 dB against 2 x proxy 0.000000000 dB (ratio -): not below.
- smallest sigma_O*, without section 25's sqrt(n) forms: E7 replicate reading (outcomes) (replicate SD / sqrt(n), df n - 1), sigma_O\* 0.040469905 dB against 2 x proxy 0.000000000 dB (ratio -): not below.
- smallest sigma_O* / matching proxy, every form: E5 P2, criterion 3 (SD_pool / sqrt(n)), sigma_O\* 0.175303848 dB against 2 x proxy 0.030444138 dB (ratio 11.516): not below.

The output's outcome line, "no run, disclosure only", is read through the dated note: "not below" on E5's decisions, "rule not applicable" on E6's and E7's.

### Dated note (2026-12-05; Dace's decision on the rule's reading; no new value)

Committed alone, after this section's declaration (`b3ba1253`), its script (`3fead0be`) and its output (`774b9f19`,
`kaggle/e29_breakeven/e29_breakeven.md` and `.json`). Every value it names is in that output; no break-even, proxy,
distance or reading there changes. What changes is how the declared rule's outcome is recorded.

- **a. The fine-tuned decisions: the rule is not applicable.** E6's P_FT criterion 3, E6's leave-one-out cases and E7's
  four decisions (tests of record, robustness reading, exploratory sensitivity, replicate reading) are matched to the
  fine-tuned proxy, which rests on the named assumption that the geometry's and the fine-tuning's noise is similar in
  the two rows. On E6 part (b) that assumption failed: the pooled proxy^2 is -6.927e-04 dB^2 (the OGC fine-tuned row's
  mean pair variance 1.247e-03 against the C3DGS fine-tuned row's 5.548e-04), negative on 4 of 7 scenes (bonsai,
  counter, room, playroom). The rule then has no input for these decisions, so it does not apply to them. **Outcome:
  "rule not applicable", not "no run".** The output's "Below 2 x proxy: no" on these rows, and the "no run, disclosure
  only" its rule section reaches through them, compare against a proxy reported as 0 under the declared flag and
  decide nothing.
- **b. The unfine-tuned decisions: the rule applied as declared.** E5's P1 and P2, criterion 3, against the unfine-tuned
  pooled proxy 0.015222 dB (E5 and E10, 14 scene pairs, positive on all 14): no break-even is below 2 x that proxy (the
  smallest ratio sigma_O* / proxy is 11.516, P2 with `SD_pool` / sqrt(n)). **Outcome: "not below".**
- **c. No substitute.** Putting the unfine-tuned proxy in place of the fine-tuned one was not declared, and decides
  nothing.
- **d. What the records do show about the fine-tuned rows.** With its colour-VQ seed fixed at 0, OGC's fine-tuned row
  varies across the j = 0 process pair by about 0.035 dB per process (the square root of its pooled pair variance
  1.247e-03 dB^2, a per-measurement SD). That is the same order as the fine-tuned break-evens (0.0278 to 0.0804 dB over
  E6's decisions and both forms; 0.0405 to 0.0440 dB for E7's), so sigma_O on fine-tuned rows is undetermined by these
  records, not shown to be small.
- **e. A fine-tuned OGC-seed check** is a separate decision, openly post hoc (Dace, 2026-12-05), and is not decided by
  this section's rule.

## 36. E11: OGC's colour-VQ seed check on the fine-tuned rows (Amendment 23; post hoc, sensitivity only) — sigma_O is 0.0055 dB on the unfine-tuned row, 0.0371 dB on arm R's and 0.0181 dB on arm G's; at the registered 90% upper bound 15 of the 24 readings are below their break-even (21 at the estimate), at a post hoc bound allowing unequal scene variances 4; no verdict changes

**What E11 is.** Amendment 23 (`bc85710f`, 2026-12-05) registered E11: a measurement of OGC's colour-VQ seed SD,
sigma_O, on the rows of E6's fine-tuning (arm R) and of E7's arm G, on the seven gate scenes, after section 35 read its
rule as "rule not applicable" on every fine-tuned decision. Its analysis is 23 e, with 23 f's rules for sessions and
failures. Its notes: 1 (`54b9fc81`: the pin, S2's resume, the bundled call logs, two added secondaries), 2 (`9784195c`:
the pin and the identity list recorded), 3 (`cfa95718`: the rows of a process that fails its seed check twice), 4
(`aebd9fcd`: the mechanics checker's lane item), 5 (`e66e4411`: S1's lanes, S2's carry-over) and 6 (`fa37c9d9`: the
changed files' blobs). It is **post hoc and openly so**, and a sensitivity only. The output's own note: "E11 (Amendment
23 e, f; notes 1-3): sensitivity only; no registered verdict, test of record, CLAIMS status or earlier FINDINGS section
changes through it". **Not blind** (23 a): every break-even was printed before E11 was posed; no row of OGC's at a seed
other than 0 had been run.

**Data.** 7 scenes, each run three times at one point (j = 0, process seed 0) with OGC's colour-VQ seed 0, 1 and 2
(processes `o0`, `o1`, `o2`): 21 processes. Each holds five rows: `c3dgs` and `ogc_gram` (unfine-tuned), `c3dgs_ft` and
`ogc_gram_ft` (arm R: E6's fine-tuning) and `ogc_gram_ft_g` (arm G: both colour grids frozen). C3DGS's arm G row is not
run (23 b). The quantity is each row's protocol ii PSNR. S1 ran bonsai, counter, truck and playroom whole and kitchen's
`o0`; S2 ran kitchen's `o1` and `o2`, then room and drjohnson whole. Both ran the pin `498c2fe2`.

**Mechanics** (the dated notes below): S1 277 checks (after note 4's fix to the checker's lane item) and S2 370 checks,
none failed; all 21 processes settled on their first attempt; every call log holds OGC's seed as declared. The analysis
excluded no scene and misses no row, its own mechanics list is empty, and every quantity has n_s = 7 (at least 5 needed,
23 f).

**Committed inputs and output.** E11's bundles S1 (`80a45eb4`) and S2 (`0a255293`); section 35's break-evens
(`774b9f19`); for the descriptive comparison, E6's S1-S3 (`87cc6a59`, `94551278`, `13a95aa1`) and E7's S1-S11
(`b592a57e`, `d0d6df8a`, `30431fc3`, `04bdf4b6`, `ddef31f4`, `75d0209b`, `a35487ab`, `64fd4494`, `505c2305`, `ccb7a4f9`,
`32758a0e`). `bench/gn/e11.py`, frozen since `58396544`, before any E11 bundle reached this machine (HANDOFF's entry of
2026-12-10, `6d44ad85`: `kaggle/HANDOFF.md:8010-8011` at `b70c94d8`), ran once as declared (process note of 2026-12-19,
`83255417`); its output is `kaggle/e11_analysis/e11_analysis.json` (`911980a6`).

### Registered results (23 e 1-5; primary)

**sigma_O per OGC row** (dB; the square root of the mean over the scenes of each scene's variance over the three seeds
(df 14); the 90% interval by chi-square). It holds the GPU's nondeterminism as well as OGC's seed, so it is conservative
(23 b):

| Row | sigma_O | 90% interval |
|---|---|---|
| `ogc_gram` (U, unfine-tuned) | 0.005461 | [0.004198, 0.007971] |
| `ogc_gram_ft` (R, arm R) | 0.037064 | [0.028496, 0.054102] |
| `ogc_gram_ft_g` (G, arm G) | 0.018102 | [0.013917, 0.026424] |

Per scene, the variance over the three seeds (dB^2, 2 df each):

| Scene | U | R | G | D (23 e 4: `D_{s,v} = x_{s,G,v} - x_{s,R,v}`) |
|---|---|---|---|---|
| bonsai | 1.300e-05 | 2.194e-03 | 5.953e-04 | 4.124e-03 |
| counter | 1.248e-05 | 5.091e-05 | 1.744e-06 | 6.290e-05 |
| kitchen | 1.574e-04 | 7.075e-03 | 6.124e-04 | 3.735e-03 |
| room | 1.239e-05 | 8.597e-05 | 4.996e-05 | 9.151e-05 |
| truck | 2.352e-07 | 1.707e-04 | 1.313e-04 | 5.846e-05 |
| drjohnson | 7.504e-07 | 1.131e-06 | 8.198e-04 | 8.765e-04 |
| playroom | 1.245e-05 | 3.878e-05 | 8.329e-05 | 1.084e-05 |

- **The arms' correlation** (23 e 3): rho = +0.3141, 90% interval [-0.1486, +0.6640], df 14 (Fisher's z, approximate).
  The interval holds 0.
- **Δ_refit's OGC term** (23 e 4): sigma_D = 0.035776 dB, [0.027506, 0.052222]; the value that section 35's k = 2
  break-evens are read against is sigma_eq = sqrt(sigma_D^2 / 2) = 0.025298 dB, [0.019450, 0.036927].

**The 24 readings** (23 e 5; dB). Each of section 35's break-evens sigma_O\* against the matching measured value:
sigma_U for E5's P1 and P2, sigma_R for E6's P_FT and its leave-one-out cases, sigma_eq for E7's readings. The index is
the output's. P2 is reached partly (`ogc_scalar` is not run; its seed effect and its correlation with `ogc_gram`'s stay
unmeasured); E7's readings have Δ_refit's term measured, Δ_cb's not:

| # | Decision | Standard error | Measured | Estimate | 90% upper | sigma_O* | At the estimate | At the upper bound |
|---|---|---|---|---|---|---|---|---|
| 0 | E5 P1, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_U | 0.005461 | 0.007971 | 0.665595 | below | below |
| 1 | E5 P1, criterion 3 | SD_pool / sqrt(n) | sigma_U | 0.005461 | 0.007971 | 0.470569 | below | below |
| 2 | E5 P2, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_U (partly) | 0.005461 | 0.007971 | 0.247917 | below | below |
| 3 | E5 P2, criterion 3 | SD_pool / sqrt(n) | sigma_U (partly) | 0.005461 | 0.007971 | 0.175304 | below | below |
| 4 | E6 P_FT, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.072521 | below | below |
| 5 | E6 P_FT, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.045822 | below | not below |
| 6 | E6 leave-one-out, bonsai out, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.058208 | below | below |
| 7 | E6 leave-one-out, bonsai out, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.032898 | not below | not below |
| 8 | E6 leave-one-out, counter out, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.048005 | below | not below |
| 9 | E6 leave-one-out, counter out, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.027828 | not below | not below |
| 10 | E6 leave-one-out, kitchen out, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.076541 | below | below |
| 11 | E6 leave-one-out, kitchen out, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.049755 | below | not below |
| 12 | E6 leave-one-out, room out, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.062677 | below | below |
| 13 | E6 leave-one-out, room out, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.038733 | below | not below |
| 14 | E6 leave-one-out, truck out, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.072829 | below | below |
| 15 | E6 leave-one-out, truck out, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.045097 | below | not below |
| 16 | E6 leave-one-out, drjohnson out, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.080426 | below | below |
| 17 | E6 leave-one-out, drjohnson out, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.051642 | below | not below |
| 18 | E6 leave-one-out, playroom out, criterion 3 | registered, SD_pool / sqrt(2n) | sigma_R | 0.037064 | 0.054102 | 0.062775 | below | below |
| 19 | E6 leave-one-out, playroom out, criterion 3 | SD_pool / sqrt(n) | sigma_R | 0.037064 | 0.054102 | 0.036792 | not below | not below |
| 20 | E7 tests of record (outcomes) | registered, SD_pool / sqrt(n) | sigma_eq (Δ_refit only) | 0.025298 | 0.036927 | 0.044027 | below | below |
| 21 | E7 robustness reading (outcomes) | registered, sqrt(2) x SD_BD / sqrt(n) | sigma_eq (Δ_refit only) | 0.025298 | 0.036927 | 0.042256 | below | below |
| 22 | E7 exploratory sensitivity (outcomes) | SD_pool without drjohnson / sqrt(n), df 6 | sigma_eq (Δ_refit only) | 0.025298 | 0.036927 | 0.041589 | below | below |
| 23 | E7 replicate reading (outcomes) | replicate SD / sqrt(n), df n - 1 | sigma_eq (Δ_refit only) | 0.025298 | 0.036927 | 0.040470 | below | below |

- **Readings 7, 9 and 19, disclosed as 23 e 5 asks:** E6's leave-one-out with bonsai, counter or playroom out, under
  `SD_pool` / sqrt(n). 23 e 5 asks that a measured value at or above a break-even be disclosed "as that decision's noise
  being underestimated by the registered standard error, not as a changed outcome" (`PREREG_GN.md:5172-5175`). Here the
  standard error is `SD_pool` / sqrt(n), the form section 35 shows beside the registered one: under it, that decision's
  noise is underestimated; this is not a changed outcome. The same three cases under the registered form, `SD_pool` /
  sqrt(2n) (6, 8 and 18), are below at the estimate. The leave-one-out cases are descriptive (section 22 a).
- **Not below at the upper bound only** (six readings): 5, 8, 11, 13, 15 and 17, all E6's.

### Beside it, descriptive (23 e 6)

Each scene's seed-0 row (`o0`) minus the committed `j0_p0` row of the same name, protocol ii PSNR (dB), as "minus E6's /
minus E7's". Another session and image: GPU nondeterminism and the image together, not separated. E6 has no arm G row:

| Scene | `c3dgs` | `ogc_gram` | `c3dgs_ft` | `ogc_gram_ft` | `ogc_gram_ft_g` |
|---|---|---|---|---|---|
| bonsai | -0.0019 / +0.0040 | -0.0018 / +0.0043 | -0.0916 / -0.0839 | -0.0791 / -0.0863 | - / -0.0142 |
| counter | -0.0004 / -0.0002 | +0.0006 / +0.0016 | +0.0188 / -0.0067 | -0.0118 / -0.0092 | - / -0.0032 |
| kitchen | +0.0096 / +0.0020 | +0.0095 / +0.0090 | +0.0070 / -0.0152 | +0.0584 / +0.0476 | - / +0.0214 |
| room | +0.0016 / +0.0041 | -0.0009 / +0.0040 | +0.0077 / +0.0015 | +0.0033 / +0.0007 | - / -0.0101 |
| truck | -0.0001 / +0.0021 | +0.0003 / +0.0021 | +0.0011 / +0.0005 | -0.0063 / -0.0199 | - / -0.0153 |
| drjohnson | +0.0030 / -0.0018 | +0.0044 / +0.0006 | -0.0053 / -0.0271 | +0.0015 / -0.0155 | - / -0.0145 |
| playroom | +0.0004 / +0.0032 | -0.0013 / +0.0011 | +0.0238 / +0.0117 | +0.0335 / -0.0117 | - / -0.0030 |

The largest absolute difference is 0.0096 dB on the unfine-tuned rows (kitchen, `c3dgs`, minus E6's) and 0.0916 dB on
the fine-tuned rows (bonsai, `c3dgs_ft`, minus E6's).

### Secondary (Amendment 23 note 1 f; declared before any E11 data, decides nothing)

**f.1, C3DGS's spread** (dB). A scene's three processes run C3DGS with the same seeds, so this is a same-seed rerun's
noise; the OGC rows' sigma_O above is seed to seed, with the GPU's noise in it:

| Row | sigma_c | 90% interval |
|---|---|---|
| `c3dgs` (C) | 0.002453 | [0.001886, 0.003580] |
| `c3dgs_ft` (C_R) | 0.023890 | [0.018367, 0.034871] |

**f.1's premise does not hold for kitchen.** f.1 takes the spread as noise "within one session, image and lane", and the
output's text for it says the same. By the processes' records (`gn5_meta_kitchen.json` in S2's bundle), kitchen's `o0`
ran in S1, its `o1` and `o2` in S2: a different VM (RAM totals differ, 33,658,155,008 and 33,658,159,104 bytes); the
GPU's identity is not recorded beyond model and driver. The image string and the commit are the same. The other six
scenes each ran in one session: bonsai, counter, truck and playroom in S1, room and drjohnson in S2.

**f.2, a secondary sigma'** = sqrt(max(0, sigma_r^2 - sigma_c^2)) (dB; a point estimate, no interval), under the stated
assumption that an OGC row carries the same GPU noise as its C3DGS row. Arm R's C3DGS row stands for both fine-tuned
arms by declaration (`PREREG_GN.md:5306-5307`), as E11 does not run C3DGS's arm G row (`:5108-5109`; E7's bundles hold
one, `c3dgs_ft_g`):

| OGC row | C3DGS row | sigma' | Readings |
|---|---|---|---|
| `ogc_gram` (U) | `c3dgs` | 0.004879 | below on E5's 4 of 4 |
| `ogc_gram_ft` (R) | `c3dgs_ft` | 0.028338 | below on E6's 15 of 16; not below on reading 9 (0.027828) |
| `ogc_gram_ft_g` (G) | `c3dgs_ft` | 0.000000 (floored) | reported only |

Arm G's sigma' is 0 by the formula's floor: its sigma_G^2, 3.277e-04 dB^2, is below arm R's C3DGS row's, 5.707e-04. That
does not show that arm G has no seed noise.

**Not estimated** (23 e 7): GPU nondeterminism of OGC's rows on its own; no process repeats an OGC seed.

### Post hoc, computed before declaration

**post hoc, computed before declaration** (process note of 2026-12-21, `fd581bdc`). Everything under this heading was
computed while the output above was being reviewed, before any declaration, against this file's own rule. None of it
enters a verdict, a test of record or CLAIMS status; the registered readings above stay primary. The review's records
are in `audits/e11_review_20261220/` (`4965085d`); the values come from `bench/gn/e11_posthoc.py` (`802a8a68`), its
output `kaggle/e11_analysis/e11_posthoc.json` (`591950ab`).

**Do the scenes share one variance?** PREREG states no common-variance assumption. But the registered 90% interval, a
chi-square with df 14 on the pooled variance, is exact only if every scene has the same variance (and the measurements
are normal). Per row: Bartlett's test over the seven scenes, Cochran's C (the largest scene's share of the summed
variance; critical values 0.5612 at 5% and 0.6644 at 1%), Satterthwaite's effective df, and the 90% upper bound (dB) at
that df, beside the registered one and without kitchen. Both tests assume normal measurements and, with three values per
scene, are rough; Satterthwaite's df is approximate, computed from the sample variances themselves.

| Row | Bartlett p | Cochran's C (scene) | df_eff | Upper, registered (df 14) | Upper at df_eff | Upper at df_eff, no kitchen |
|---|---|---|---|---|---|---|
| `ogc_gram` | 0.0082 | 0.7542 (kitchen) | 3.43 | 0.007971 | 0.014379 | 0.004939 |
| `ogc_gram_ft` | 9.07e-05 | 0.7357 (kitchen) | 3.37 | 0.054102 | 0.098861 | 0.066758 |
| `ogc_gram_ft_g` | 0.0577 | 0.3574 (drjohnson) | 7.37 | 0.026424 | 0.031905 | 0.033754 |
| D (sigma_D) | 0.0033 | 0.4603 (bonsai) | 5.06 | 0.052222 | 0.074310 | 0.084605 |
| `c3dgs` | 0.0065 | 0.5631 (kitchen) | 5.34 | 0.003580 | 0.004960 | 0.003215 |
| `c3dgs_ft` | 0.0429 | 0.5017 (kitchen) | 5.86 | 0.034871 | 0.046227 | 0.036124 |

- **Unequal variances:** Bartlett's test rejects one common variance at 5% on every row but `ogc_gram_ft_g`. Kitchen
  holds 75.42% of `ogc_gram`'s summed variance and 73.57% of `ogc_gram_ft`'s, both above the 1% critical value;
  `c3dgs`'s C is above the 5% one only, and the other three rows' are below both.
- **The readings at the df_eff bound.** E5's four stay below (sigma_U's bound 0.014379, their smallest break-even
  0.175304). All 16 of E6's are not below (sigma_R's bound 0.098861, their largest break-even 0.080426), and neither are
  E7's four (sigma_eq's bound 0.052545, their largest break-even 0.044027). That is 4 of 24 below, against 15 at the
  registered bound.

**The leave-one-out cases with their own sigma_R.** Section 35 gives each case its own six-scene `SD_pool`, while 23 e 5
reads all of them against the seven-scene sigma_R. Here each case is read against sigma_R over its own six scenes, with
the 90% upper bound at df 12 (dB):

| Left out | sigma_R, six scenes | Upper, df 12 | sigma_O*, SD_pool / sqrt(2n) | At the estimate / bound | sigma_O*, SD_pool / sqrt(n) | At the estimate / bound |
|---|---|---|---|---|---|---|
| bonsai | 0.035171 | 0.053296 | 0.058208 | below / below | 0.032898 | not below / not below |
| counter | 0.039928 | 0.060504 | 0.048005 | below / not below | 0.027828 | not below / not below |
| kitchen | 0.020582 | 0.031188 | 0.076541 | below / below | 0.049755 | below / below |
| room | 0.039855 | 0.060393 | 0.062677 | below / below | 0.038733 | not below / not below |
| truck | 0.039677 | 0.060123 | 0.072829 | below / below | 0.045097 | below / not below |
| drjohnson | 0.040032 | 0.060661 | 0.080426 | below / below | 0.051642 | below / not below |
| playroom | 0.039953 | 0.060542 | 0.062775 | below / below | 0.036792 | not below / not below |

Under `SD_pool` / sqrt(2n), 7 of 7 are below at the estimate and 6 of 7 at the bound, as registered. Under `SD_pool` /
sqrt(n), 3 of 7 are below at the estimate (registered 4: room's case, reading 13, is no longer below) and 1 of 7 at the
bound (registered 0: kitchen's case, reading 11, now is).

**Did kitchen's change of session make its share?** Kitchen's protocol ii PSNR per process (`o0` in S1; `o1`, `o2` in
S2), and bonsai's (all three in S1) beside it (dB):

| Scene | Row | o0 | o1 | o2 | o0 - mean(o1, o2) | abs(o1 - o2) | Farthest from the mean |
|---|---|---|---|---|---|---|---|
| kitchen | `c3dgs` | 28.7899 | 28.7802 | 28.7844 | +0.0076 | 0.0042 | o0 |
| kitchen | `ogc_gram` | 29.4070 | 29.4122 | 29.4308 | -0.0145 | 0.0186 | o2 |
| kitchen | `c3dgs_ft` | 29.9585 | 30.0084 | 30.0478 | -0.0696 | 0.0394 | o0 |
| kitchen | `ogc_gram_ft` | 30.0938 | 29.9417 | 30.0799 | +0.0830 | 0.1382 | o1 |
| kitchen | `ogc_gram_ft_g` | 30.0473 | 29.9981 | 30.0279 | +0.0343 | 0.0297 | o1 |
| bonsai | `c3dgs` | 30.2445 | 30.2445 | 30.2400 | +0.0022 | 0.0046 | o2 |
| bonsai | `ogc_gram` | 30.9004 | 30.8995 | 30.8938 | +0.0038 | 0.0057 | o2 |
| bonsai | `c3dgs_ft` | 31.1541 | 31.2027 | 31.2172 | -0.0559 | 0.0145 | o0 |
| bonsai | `ogc_gram_ft` | 31.2456 | 31.3375 | 31.2758 | -0.0610 | 0.0617 | o1 |
| bonsai | `ogc_gram_ft_g` | 31.3088 | 31.2886 | 31.3371 | -0.0040 | 0.0486 | o2 |

`o0` is the farthest process in 2 of kitchen's 5 rows (`c3dgs`, `c3dgs_ft`) and in 1 of bonsai's 5 (`c3dgs_ft`).
Kitchen's OGC rows show no session signature: their farthest process is `o1` or `o2`, both S2's. Kitchen's share is read
as a property of the scene, as far as these data show.

### Reading

- **The unfine-tuned decisions (E5's P1 and P2, criterion 3):** below at every reading, registered, secondary and post
  hoc (P2 reached partly).
- **E7's readings:** below at the estimate and at the registered bound, not at the post hoc df_eff bound (Δ_refit's term
  only).
- **E6's P_FT, criterion 3:** below at both under the registered standard error, at the estimate only under `SD_pool` /
  sqrt(n); under neither form at the post hoc df_eff bound.
- **E6's leave-one-out cases:** under `SD_pool` / sqrt(2n), 7 of 7 below at the estimate and 6 of 7 at the bound; under
  `SD_pool` / sqrt(n), 4 of 7 below at the estimate as registered, 3 of 7 with six-scene sigma_R (post hoc).
- **Secondary (note 1 f; decides nothing):** after fine-tuning, C3DGS's same-seed rerun spread is 0.023890 dB, beside
  sigma_O of 0.037064 (arm R) and 0.018102 (arm G). Under f.2's assumption, part of arm R's measured spread and all of
  arm G's is rerun noise rather than OGC's seed.
- No registered verdict, test of record, CLAIMS status or earlier section changes.

### E11's dated notes (mechanics; written before the analysis ran)

### Dated note (2026-12-11): E11 S1's mechanics; no analysis value

**The bundle.** `E11_bundle_S1.zip`: sha256 `03faa2531839b3e35fce5d644ef185bdb804b63980c47b18b81fdcc3b7fe7ad1`, 433,090
bytes, 37 files, all under `gn11/`, CSV and JSON only. It had that hash on this machine before the ingest, and again
after archiving at `F:\bundles_archive\E11_bundle_S1.zip`. It is ingested as data only at `kaggle/gn_e11/S1/gn11/`
(`80a45eb4`), with each file's sha256 in `kaggle/gn_e11/manifest.json`.

**The checker and its provenance.** `bench/gn/e11_mechanics.py` scripts every item of
`kaggle/drafts/E11_SMOKE_CHECKLIST.md` (with Amendment 23 note 1 h) that a bundle can show, and lists the items it
cannot show. It was committed (`914e172e`) after the zip reached this machine and before the zip was opened. Dace's
review had read the session's output and flagged the lane problem, so the checker was written knowing that flag. It
decides mechanics only and computes no analysis value. It is frozen, like `bench/gn/e11.py`. Its first run on S1's
bundle (2026-12-10, before the ingest) passed 276 of 277 checks. The one failure, item h, was a defect in the checker:
it placed each job's end too late by the job's launch lag (2.00 to 2.80 s), so back-to-back jobs overlapped by 0.14 to
0.20 s. Amendment 23 note 4 (`aebd9fcd`) records the defect and the fix (`7655c3d9`: a job's own recorded end, and a 60
s overlap floor). Its second run, after the fix: 277 checks, none failed, on the extracted zip and on the ingested copy,
with the same report; outside item h, it equals the first run's.

**The mechanics**, all as the checker reports them:
- **Environment and sources.** The pin `498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8` in full, on every job and row. The
  wheel key `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5`, restored, not built. 2 x Tesla T4, 15.64 GB each; torch
  2.11.0+cu130. C3DGS built at `2a234af5`, the declared `<cstdint>` retry its only nonzero step. OGC's preflight: the
  URL and the dataset both verified at HEAD `49ccae72` and tree `9feebced`; the chain used the URL, and every scene's
  clone verified.
- **Processes.** Bonsai, counter, truck and playroom: 3 of 3 processes settled and done, each in one attempt (attempt 0,
  on the GPU), no out-of-memory, 16 rows ok per scene, no config twice. Kitchen: `j0_p0_o0` done (6 rows ok, with the
  uncompressed row). `j0_p0_o1` was deferred by the guard: its high estimate, 4,908 s (`HIGH_S` in
  `kaggle/e11_scenes.py`), against 2,422 s left, at 9.827 h. `j0_p0_o2` was deferred behind it. Room and drjohnson were
  never started: the 9.5 h start cutoff, read when kitchen's job ended at 9.830 h. No deadline cut, no deviation and no
  failed step. Every C3DGS run started before 10.5 h, and every attempt's high estimate fitted the time left at its
  start.
- **The seed record.** 13 call logs, one per attempt that ran. Each holds one `gram_kmeans` call with seed v (K 4096)
  and `ogc_seed` v, and the meta's last seed check agrees (attempt 0, ok). Arm G's rows are arm G with `frozen_changed`
  empty. No scene has every row identical across its processes (no alarm).
- **Memory.** The C3DGS processes' reserved peak is at most 10.81 GB (kitchen `j0_p0_o0`), below 15 GB and the T4's
  15.64 GB. The jobs' own steps reached 10.97 GB reserved (kitchen's `note_ii_coverage`, a scene step before its
  processes). The host RSS of a job with its children, the checklist's per-lane quantity, reached 12.24 GB (playroom).
- **The sampler.** 1,167 samples, none failed. The intervals were 30.0 s or 30.1 s (the period plus a sample's own
  time), and the last was 3.4 s, so no sample was missed. The VM's available RAM never fell below 21.55 GB (20.07 GiB).
  GPU 0 peaked at 10,613 MiB; GPU 1 was at 0 MiB in every sample.
- **The lanes (item h).** The plan's two lanes (bonsai, counter, truck and playroom on GPU 0; kitchen, room and
  drjohnson on GPU 1) did not run as two lanes. Note 2 C11's fallback explains it: the VM's total RAM, 33,658,155,008
  bytes, is 163,840 bytes (160 KiB) below the notebook's `NOTE1_SESSION_RAM` (33,658,318,848). So the scenes ran in
  series on GPU 0, in the plan's order (bonsai, counter, truck, playroom, kitchen). Each job recorded its start 6.1 to
  14.9 s after the previous job's last step ended.
- **checks_ok** is empty on `uncompressed` and the fine-tuned rows and `True` on `c3dgs` and `ogc_gram`, as on every E7
  row (56 committed files).

**Dace's two findings on the notebooks at `9de115cd`** (Amendment 23 note 5, `e66e4411`):
- **The lanes:** confirmed. S1's step 5 sets `SEQUENTIAL` when `psutil`'s total is below `NOTE1_SESSION_RAM`, and
  `run_lanes` then queues every scene on GPU 0. C11 worked as registered, but its threshold had no margin. That
  threshold is Amendment 17 Note 1's figure, the RAM of E5p's and E4q's sessions (E7's sessions had the same). The same
  fallback happened in E5 S1, 8,192 bytes short (section 19); it has now happened twice. The science is unaffected; only
  time was lost.
- **S2's carry-over:** confirmed. The pinned S2 notebook skipped any scene with no restored meta. Its own cells, run on
  a stub of S1's output, carried kitchen alone, so room and drjohnson would never have run. The fix (`df95b065`, with
  S2's notebook rebuilt at the same pin and S1's byte for byte what ran; the blobs in note 6, `fa37c9d9`): S2 carries
  kitchen, room and drjohnson, in the plan's order, in its one lane, and stops if S1's bundle is not attached. The dry
  run of this case passed (`--part s2n`).

**S2's projection**, in series on GPU 0, from S1's records with E6's, E7's and E10's
(`F:\e11_s1_work\s2_projection.py`):
- **Inputs.** The notebook's time before its lanes, as in S1 (391 s). Kitchen's setup (501 s), and its two remaining
  processes at its S1 process (3,327 s each). Room's and drjohnson's setups at their largest in E7 and E10 (943 s and
  437 s). Their processes at 23 f's basis (E6's `j0_p0` block plus E7's arm G row: 2,725 s and 2,766 s), times S1's
  measured ratio to that basis, 1.0168 to 1.0825 over its 13 processes.
- **Result.** Drjohnson's last process starts at 6.36 to 6.61 h and ends at 7.14 to 7.44 h, with 14,003 to 14,904 s left
  before 10.5 h against its high estimate of 4,149 s. Every job starts before 9.5 h.
- **At the high estimate.** If every process ran at its 1.5 x high estimate, drjohnson's last process would start at
  9.08 h with 5,119 s left (the guard passes) and end at 10.23 h.
- **A wheel build** (4,035 s in E7 S11) still fits at S1's ratios: the last process starts at 7.48 to 7.73 h. Only
  together with the high estimate would it defer drjohnson's last process (1,084 s left), which would need an S3. An S3
  is not expected.

### Dated note (2026-12-12): E11 S2's mechanics; no analysis value

**The bundle.** `E11_bundle_S2.zip`: sha256 `5098bd2fc9c6e647494847624f17aa3134901d3ed114776324bf6ceb5764bb6b`, 670,552
bytes, 45 files, all under `gn11/`, CSV and JSON only. It had that hash and size on this machine before the ingest (as
Dace gave them), and again after archiving at `F:\bundles_archive\E11_bundle_S2.zip`. It is ingested as data only at
`kaggle/gn_e11/S2/gn11/` (`0a255293`), with each file's sha256 in `kaggle/gn_e11/manifest.json`.

**The checker.** `bench/gn/e11_mechanics.py` as Amendment 23 note 4 fixed it (`7655c3d9`), unchanged since, run with
S1's committed copy beside S2's under one root, as its S2 item requires: 370 checks, none failed, no note, on the
extracted zip and on the ingested copy, with the same report.

**The mechanics**, all as the checker reports them:
- **Environment and sources.** As in S1: the pin `498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8` in full, on every job and
  row; the wheel key `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5`, restored, not built; 2 x Tesla T4, 15.64 GB each;
  torch 2.11.0+cu130; C3DGS built at `2a234af5`, the declared `<cstdint>` retry its only nonzero step. OGC's preflight:
  the URL and the dataset both verified at HEAD `49ccae72` and tree `9feebced`; the chain used the URL, and every
  scene's clone verified.
- **Processes.** S2 ran the six processes S1 left: kitchen's `j0_p0_o1` and `j0_p0_o2` (deferred in S1), then room's
  and drjohnson's three (never started in S1). Each ran in one attempt (attempt 0), with no out-of-memory: kitchen's and
  room's on the GPU, drjohnson's with its images on the CPU (its recorded start device, `cpu`, in its meta and in its
  rows' `data_device`). All 21 processes of the seven scenes are now settled and done, with 16 rows ok per scene and no
  config twice. None is deferred, so E11 needs no S3. No deadline cut, no deviation and no failed step.
- **The times.** The jobs ran 6.892 h in all, one after another: kitchen from 0.109 h (6,900 s), room from 2.026 h
  (9,120 s), drjohnson from 4.559 h (8,790 s). Every job started before 9.5 h and every C3DGS run before 10.5 h (the
  last at 6.222 h, 15,402 s before it), and every attempt's high estimate fitted the time left at its start.
- **The seed record.** 21 call logs: S1's 13, carried, and S2's 8, one per attempt S2 ran. Each holds one `gram_kmeans`
  call with seed v (K 4096) and `ogc_seed` v, and the meta's last seed check agrees (attempt 0, ok). Arm G's rows are
  arm G with `frozen_changed` empty, and `bench/gn/e11.py`'s mechanics list is empty. No scene has every row identical
  across its processes (no alarm).
- **Memory.** S2's C3DGS processes' reserved peak is at most 11.50 GB (room's three), below 15 GB and the T4's 15.64 GB.
  The jobs' own steps reached 10.99 GB reserved (drjohnson's `note_ii_coverage`, a scene step before its processes).
  The host RSS of a job with its children reached 16.64 GB (drjohnson's first C3DGS run; drjohnson keeps its images on
  the CPU).
- **The sampler.** 828 samples, none failed. The intervals were 30.0 s or 30.1 s, and the last was 1.4 s, so no sample
  was missed. The VM's available RAM never fell below 16.53 GB (15.39 GiB). GPU 0 peaked at 10,601 MiB; GPU 1 was at 0
  MiB in every sample.
- **The lane (item h).** As planned (note 5 iv): one lane, on GPU 0, in series, in the order kitchen, room, drjohnson
  (note 5's carry-over, `df95b065`). No two jobs overlapped: each job recorded its start 20.5 s and 15.8 s after the
  previous job's last step ended. The VM's total RAM, 33,658,159,104 bytes, was again below `NOTE1_SESSION_RAM` (by
  159,744 bytes), which changes nothing with one lane.
- **checks_ok** is empty on `uncompressed` and the fine-tuned rows and `True` on `c3dgs` and `ogc_gram`, on every ok
  row, as on every E7 row.

**S1's copy, carried** (Amendment 23 note 1 c; Amendment 20 note 6). The checker's S2 item: `bench/gn/e11.py`'s `load`
(every S1 row unchanged in S2's copy, no config twice); the 13 processes S1 settled, with the same attempts and seed
checks; S1's 13 call logs byte for byte. At the ingest, against S1's committed copies: bonsai's, counter's, truck's and
playroom's meta and results byte-identical (sha256). Kitchen, run in both sessions: S1's results CSV is a byte prefix of
S2's (its header and six records byte for byte, at the same positions), and its meta's S1 parts are equal under
Amendment 20 note 5 c's classes, with E11's `ogc_seed_checks` as a grow-only dict: every equal key identical; S1's
entries of the growing lists and dicts identical; `j0_p0_o0`, which S1 settled, identical; `j0_p0_o1` and `j0_p0_o2`,
open in S1, settled in S2. S2's own records differ only in report-only parts (the deadline, the OGC preflight, times,
the clone's attempts, note ii's coverage).

### Dated note (2026-12-13): the projection's script and output committed as records; no analysis value

S1's note above cites the script of S2's projection by its path on this machine, `F:\e11_s1_work\s2_projection.py`; that
line is left as written. From the commit after this note, the script is in the repository at
`audits/e11_s1_projection/s2_projection.py`, with its output `s2_projection.txt` and `s1_times.py`, each a byte-for-byte
copy of its original in `F:\e11_s1_work\`. The folder's README gives each file's original path, sha256 and role. No
value in this section changes.
