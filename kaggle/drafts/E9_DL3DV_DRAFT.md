# DRAFT E9 v7 (R27 2026-11-24, R36 2026-11-25, R38 2026-11-25; design B 2026-11-25; v5 2026-12-02; v6 2026-12-04; v7 2026-12-04) — a held-out test on DL3DV benchmark scenes drawn by a pre-registered rule: does a model-unseen validation ratio predict OGC's lead, and does the lead hold

**Status: draft for Dace. Not in PREREG; nothing run; no data fetched.** **2026-12-05 (no design change):** section 7 item 4 marked closed. **v7 (2026-12-04, after FINDINGS section
34's dated note `e61bf4b1` and CLAIMS' E29 lines `76b22016`; drafts only):** **n = 12** (Dace's decision; sections 1, 3,
5 and 7). **Memory from measurements, not a projection:** E10's smoke-checklist projection for R40 was exceeded on all
three S1 scenes (FINDINGS section 34), so D_s's GN passes are sized from R33's measured peaks and a memory probe runs
on the largest drawn scene before the first full session (section 5). **E29 does not bias E9's primaries,** which use
between-scene variation (section 2). **v6 (2026-12-04, after E10's FINDINGS
section 34; drafts only):** D_s's code is a new wrapper that imports R33's functions unchanged (no flag inside an R33
identity-list file), its sign stated as pilot-derived, its rule at least n - 2 scenes, the confound worded
between-dataset only (section 2); Primary 1's power given as a range between Holm's two levels (section 3); v5's
multiplicity design is kept unchanged (Dace, 2026-12-04: Holm over the two co-primaries); n stays open (section 7).
**v5 (2026-12-02, after R33, FINDINGS section
33):** R33's outcome in the rationale (section 1a); rho_s = 0.7 kept, with the rho_s = 0.5 case made explicit (n = 24
for power 0.80, its cost; section 3); a new declared secondary, D_s (R33's Gram stability) on each drawn scene's
standard model (section 2); the cost recomputed with D_s (section 5). **v4 (Dace's E9_DESIGN = B): every drawn
scene is trained twice,** a block model (the validation block held out of training; it gives the validation ratio v_s
only) and a standard-protocol model (every training view; it gives P1 and P_FT); counter is a same-model check (P1 on
both of its models, v_s on its block model); the cost is recomputed (section 5). v3 (R38): **the predictor is now a validation
ratio from E9's own training** (section 1a): a fixed, interleaved block of training views (no seed: it mirrors the test split's rule) is held out of model
training, and the transfer ratio is measured on it, model-unseen and metric-unseen, before any test-view row; R33 stays
the first look on INRIA's ten scenes and is not run on DL3DV; the bridge scene is trained with and without the block;
the cost is recomputed (`e9_v3_cost_draft.py`). v2 (R36): the primary became a training-views-only ratio against P1
(Spearman), with P1 > 0 as a co-primary under Holm; the revision is pinned and the 141-vs-140 rule fixed. Supersedes `D4_MEMORY_PROBE_AND_E9_INRIA_DRAFT.md`
sections 2-5 and `E9_FEASIBILITY.md` section 4 as the E9 design (both stay as records). Power from
`kaggle/drafts/e9_dl3dv_power_draft.py`; every effect and SD it uses comes from **selected scenes** (FINDINGS sections 30-31):
the gate scenes were kept on GN-VQ outcomes and the development scenes chosen on them, so they are planning numbers, not
estimates for DL3DV.

## 1. Scenes: a seeded, stratified draw from DL3DV's benchmark list, fixed before any training

- **The list:** the scene directories of the Hugging Face dataset `DL3DV/DL3DV-Benchmark` at a pinned revision. Read on
  2026-11-24 through the public API (no access request): **pinned revision `9684e8382278c5e18173c1e72bd246daf2874539`**
  (last modified 2025-09-12) lists **141** 64-hex scene directories (the paper and README say 140) and a top-level
  `benchmark-meta.csv` (25,573 bytes). The draw reads the list and the labels at this revision only.
- **141 against 140, resolved by rule:** a directory is eligible only if its hash has exactly one row in
  `benchmark-meta.csv` at the pinned revision with an indoor or outdoor label; a directory without a label row, or with
  more than one, is excluded and listed in the registration with the reason. If all 141 have one labelled row, all 141 are
  eligible and the registration says the paper's 140 is out of date. This is decided before the seed is known (the seed
  comes from the registration commit, below), so the rule cannot be tuned to the draw.
- **The labels:** DL3DV labels every benchmark scene. The paper (arXiv 2312.16256v2, p. 5): DL3DV-140 "are categorized as
  indoor (bounded) scenes vs. outdoor (unbounded) scenes", and the environment annotation "distinguishes between indoor and
  outdoor settings"; the README: "All videos are annotated by scene environment (indoor vs. outdoor)". **Where the
  per-scene label is stored is not verified:** `benchmark-meta.csv` is the likely file, but the repository is gated and
  reading it means requesting access, which accepts DL3DV's terms (section 6): that is Dace's step, not mine. The public
  `cache/DL3DV-valid.csv` on GitHub (10,320 rows: hash, a sensitivity label, batch, duration) has no environment column.
- **If the labels cannot be read, a labelling rule that uses no rendering:** DL3DV itself equates indoor with bounded and
  outdoor with unbounded, so label from the released camera poses and COLMAP sparse points alone: a scene is **outdoor**
  if more than 10% of its sparse points lie farther from the camera path's centroid than 3 x the path's radius (the
  largest camera distance from that centroid), else indoor. Thresholds fixed in the registration; checked, before any
  draw, on the ten scenes with OGC rows (their sparse points only, no P value read), where it must reproduce section 31's
  labels on all ten or the rule is not used.
- **The draw (v7: n = 12, so 6 per stratum):** sort the scene hashes; split them by label; draw n/2 from each with `numpy.random.default_rng(seed)`,
  `seed` = the integer of the first 16 hex digits of sha256 of the registration commit's tree id (so the seed is fixed by
  the registration and nobody can choose it); replace a drawn scene only by the registered fit rule (T4 memory, section 5)
  and then by the next draw in the same stratum.
- **Nothing on a drawn scene is read before the registration** except its label, frame count and image size.
- **Order on each drawn scene (v4, design B):** train two checkpoints, the **block model** on the training views minus
  the validation block (section 1a) and the **standard model** on every training view (INRIA's `--eval` protocol, as
  E5-E7's checkpoints), with the same recipe and seed; compute the validation ratio on the block model and commit its
  bundle; only then run any OGC or C3DGS row, on the standard model's test views. So the ratio exists, committed, before
  any value it is meant to predict, and P1 is measured on standard-protocol models.

## 1a. The validation block and the validation ratio (v3, R38)

- **Why:** R33's held-out views are held out from the metric, not from the model (INRIA's checkpoints saw every
  training view), so R33 cannot see how the model does on views it never saw, which plausibly drives much of E2's
  test/train ratio (R33 declaration draft v2, R37c). A block held out of E9's own training gives views that are unseen
  by both, like the test views, without reading a test view.
- **R33's outcome (v5; FINDINGS section 33, Amendment 21 as registered):** R33's training-views-only ratio r_s is
  **uninformative** by Amendment 21 e's rule on INRIA's ten scenes: S_between **0.112824** against the threshold (2 x
  the median SE_s) **0.112844**, short by 1.95e-05. **GPU runs are not bit-reproducible** (FINDINGS section 15), so a
  rerun could fall on either side of that margin; the registered single run decides, and R33 is not rerun. Read as
  Amendment 21 g reads an uninformative R33: a training-views-only proxy of OGC's transfer, at training-level model fit,
  is **not usable** as a predictor here. By g it says **nothing against R29** (section 32's correlation is not shown to
  be an artefact) and **nothing against v_s**, which holds its views out of the model as well and so measures what R33
  cannot (the model's fit to unseen views). R33 is not computed on the drawn scenes; its ratio has no role in E9.
- **The block (fixed in the registration):** with the views sorted by image name and indexed i = 0, 1, ... over all of
  the scene's images, the test views are i % 8 == 0 (INRIA's `--eval` split, unchanged); the **validation block is
  i % 16 == 4**, 1/16 of the images (1/14 of the training views); the model trains on the rest (13/16 of the images,
  92.9% of the training views it would otherwise see). **Why interleaved, and why there:** DL3DV's frames are a video
  in time order, so i % 16 == 4 puts each validation view halfway between two test views, with its two neighbouring
  frames (i - 1, i + 1) in training, exactly as each test view has; a contiguous block would test extrapolation along
  the path, which the test views do not. **Why 1/16, not 1/8:** 1/8 (i % 8 == 4) would remove twice the training views
  (14.3%) and shift P1 more, for a ratio whose noise is dominated by between-view variation already at 1/16. **Floor:**
  if i % 16 == 4 gives fewer than 12 views (a scene with fewer than 181 images), the block is i % 8 == 4 for that
  scene, decided from the frame count, which may be read before the registration (section 1).
- **Implementation (to build):** a wrapper on INRIA's `gaussian-splatting` reader that moves the block's camera infos
  out of `train_cameras` before training (as R33's `drop_test_infos` does for test infos), recorded in the run's
  `cfg_args`-side metadata; the test split is untouched.
- **The validation ratio (the E9 predictor):** on the scene's block model (v4), R33's computation with one fixed split in place of the
  folds: in-set = every training view the model trained on, held-out = the validation block. C3DGS's sensitivity, the
  GN metric and both colour VQs (C3DGS's and OGC's Gram, j = 0, K = 4,096, seed 0) on the in-set views; both codebooks
  through C3DGS's int8 quantizer, colours substituted; PSNR on every in-set and validation view;
  **v_s = gain_val / gain_in** (the same gain, PSNR(ogc_gram) - PSNR(c3dgs), averaged over the views), defined if
  gain_in > 0. Beside it: the ratio in the MSE domain (the mean reduction in MSE on validation views over that on
  in-set views), which removes the dB arithmetic by which a larger model error shrinks a gain (R37c); and Gram
  stability D between the in-set and validation metrics, per-view normalised as R37b, as a secondary.
- **Its precision and the usefulness rule:** SE of v_s by the delta method from the per-view gains (the validation
  views are the noisier term); E9's analysis applies R37a's rule (uninformative if 1.4826 x MAD of the v_s < 2 x their
  median SE, or if fewer than n - 2 scenes have a ratio) before Primary 1 is computed, and if v_s is uninformative,
  Primary 1 is reported as not tested and Holm's family is Primary 2 alone.
- **Two models per scene (v4): what it costs in rho.** v_s comes from the block model and P1 from the standard model,
  two separately trained models of the same scene. Whatever in v_s or P1 is particular to one training run (not to the
  scene) is independent between them, so it adds noise to the pair and **attenuates the observed rho toward 0**
  relative to a same-model pair: conservative for the false-positive rate (independent noise cannot create a rank
  relation), but a loss of power the section 3 table does not include. Its size is not known: E5's j = 0 seed noise in
  P1 (`SD_pool` 0.0121 dB, section 25) is VQ seeds on one checkpoint, a lower bound for retraining noise. As a planning
  bound, retraining noise up to 0.03 dB in P1 against a between-scene SD of 0.06-0.16 dB (section 29's development and
  ten-scene SDs) keeps P1's reliability at 0.80-0.97, an attenuation of at most sqrt(0.80) = 0.89 from P1's side.
- **Counter, the same-model check (v4):** counter (the smallest gate scene) trained with the E9 recipe **twice**: the
  standard model (P1, compared with counter's INRIA-checkpoint value +0.3192 dB, section 29, the bridge to E5-E7) and
  the block model (v_s and P1). Reported: P1(block) - P1(standard), against E5's seed noise, and v_s beside P1 on the same
  model. Descriptive, not pooled, not a test. **What it can and cannot show:** one scene's P1 difference mixes the
  block's effect and retraining noise, so it cannot estimate the attenuation in rho across scenes; it shows only
  whether holding the block out moves P1 by much more than seed noise on one scene.

## 2. Hypotheses

- **Primary 1 (v3): Spearman's rho between the validation ratio v_s (section 1a) and P1 across the drawn scenes,
  one-sided (rho > 0),** exact permutation p (n! orderings, enumerated up to n = 10; for n = 12, 12! = 4.8e8 orderings, by
  2,000,000 seeded random orderings, stated as Monte Carlo). R29 (FINDINGS section 32) is the reason to ask: E2's ratio
  ranked almost as P1 on eight selected scenes, post hoc, with set membership not separated; the drawn scenes are unseen.
  R33 is not computed on the drawn scenes; its INRIA result informs the registration (section 3) but is not a predictor
  here.
- **Primary 2 (co-primary): P1 > 0** (E5's P1), one-sided paired t over the n drawn scenes; E5's count and criterion 3
  beside it.
- **Multiplicity: Holm over the two primaries at family level 0.05** (the smaller p against 0.025, then the other
  against 0.05). **Recommended over making P1 > 0 a secondary:** P1 > 0 held on 10 of 10 scenes so far, so its p is
  expected to be the smaller one, in which case Holm tests the Spearman correlation at the full 0.05 and the co-primary
  costs it almost nothing; and keeping P1 > 0 primary makes the replication on unseen scenes a confirmatory claim rather
  than a description. If P1 > 0 is not the smaller p, the Spearman test is run at 0.025: the price is in the table
  below.
- **(v7) E29:** both primaries use between-scene variation (a Spearman rho and a paired t over the drawn scenes), so
  E29 (OGC's VQ at its default seed 0 in every process; FINDINGS section 34, CLAIMS E29) does not bias them: each
  drawn scene's P1 carries one OGC draw. E5's count and criterion 3 beside Primary 2 use the seed pair's `SE_noise`,
  which holds no OGC colour-VQ seed variation; they are descriptions, not the test.
- **Declared secondary: indoor P1 > outdoor P1**, one-sided at 0.05, by **Welch's t** (recommended) with the exact
  rank-sum reported beside it. Welch because the strata are small and their SDs differ (indoor 0.0809, outdoor 0.0555 on
  the ten scenes), and because the exact rank-sum is coarse here: at 3+3 its smallest p is exactly 0.0500 (only "every
  indoor above every outdoor" rejects), at 4+4 its exact level is 0.0286; it is the check against non-normality, not the
  test.
- **Declared secondary (v5): Gram stability D_s against P1, one-sided Spearman(D_s, P1) < 0.**
  - **What D_s is:** Amendment 21 f's statistic, unchanged, on each drawn scene's **standard model** (the model that
    gives P1). The scene's training views in R33's four seeded folds (`numpy.random.default_rng(0)`, k = 4); per fold f,
    D_f = sum over Q_f of ||M-bar_in,i - M-bar_out,i||_F / sum over Q_f of ||M-bar_in,i||_F, with per-view means of the
    16 x 16 GN metric (in-fold: the other three folds; held-out: fold f) and Q_f the splats C3DGS's colour VQ quantizes
    after its sensitivity pass on the in-fold views (j = 0, K = 4,096, seed 0); D_s = the mean of the four D_f. Beside it,
    as in R33: D_probe (fold 0's views again with probe seed 100), n_train, and Spearman(D_s, n_train).
  - **Which code (v6): a new wrapper that imports R33's D_s functions unchanged** (plan only; to build, e.g.
    `kaggle/e9_ds.py`). `kaggle/drafts/r33_cv_ratio.py` is on R33's identity list (Amendment 21 k,
    `kaggle/PREREG_GN.md:4761`) and is never edited, so v5's `--d_only` flag inside it is dropped. The wrapper imports
    `folds`, `frob_packed`, `gram_stability`, `fold_se` and `usefulness` from it unchanged (`usefulness` takes the
    scene floor as its own argument, `min_scenes`) and runs only the steps D_s reads: the folds, the GN passes
    (`M_total`, each fold's recomputed `M_f`, D_probe's pass) and C3DGS's sensitivity and colour VQ for Q_f; no OGC VQ,
    no colour substitution, no render. Those steps' orchestration is the wrapper's own code (`main()` in
    `r33_cv_ratio.py` also runs OGC and the renders). **Its diff test** asserts that each imported function's source is
    byte-identical to its source at `1d7ec069` (`git show 1d7ec069:kaggle/drafts/r33_cv_ratio.py`). **Its dry run**
    reproduces one R33 scene's ingested D_s: on that scene that is a GPU re-run, which is not bit-reproducible
    (FINDINGS section 15), so its tolerance is fixed in the registration; exact equality can be checked only on fixed
    inputs (the CPU stand-in, the wrapper against `r33_cv_ratio.py`'s own path). **Not R33's file unchanged:** that would also compute r_s on every
    drawn scene, which E9 does not use (section 1a), and costs OGC's VQ and the renders.
  - **Order:** on the standard model after training, **before any OGC or C3DGS test-view row**; committed with the
    validation ratios (both read training views only).
  - **The rule first (v6: at least n - 2):** R33's `usefulness` with v_s's scene floor (section 1a): uninformative if
    fewer than n - 2 drawn scenes have a D_s, or if 1.4826 x MAD of the D_s < 2 x their median SE_s (SE_s Nadeau-Bengio
    over the four folds). If D_s is uninformative, no correlation of D_s is computed. Why n - 2: R33's fixed "at least 8"
    was written for ten scenes, and at n = 8 it means every drawn scene.
  - **The test:** Spearman(D_s, P1), one-sided negative (a less stable metric, a smaller lead), exact permutation p (all
    n! orderings up to n = 10; above, 2,000,000 seeded orderings, stated as Monte Carlo). **Secondary only:** not in
    Holm's family, no multiplicity claim. **The sign is pilot-derived (v6):** from R33's rho of D_s with P1, -0.4061
    (one-sided exact p 0.1237, n = 10, confounded with dataset; FINDINGS section 33). Our notes state the direction only
    as an expectation, "a less stable metric, a smaller lead" (Amendment 21 f, `kaggle/PREREG_GN.md:4699`;
    `kaggle/drafts/R33_DECLARATION_DRAFT.md:103`), with no derivation; none is offered here.
  - **Confounded with dataset on R33's ten scenes:** there D_s is highest on Deep Blending's two scenes (drjohnson 1.3242,
    playroom 1.1847), lowest on Mip-NeRF 360's four indoor scenes and truck (0.4990-0.6500), with flowers, treehill and
    train between (0.7798-0.8512); its rho with P1 there, -0.4061 (one-sided exact p 0.1237), cannot be separated from
    the dataset (FINDINGS section 33). A DL3DV-only draw removes the between-dataset confound on D_s; within-dataset
    scene-type confounds remain. D_s stays a declared secondary.
- **P_FT: estimation only,** a mean with a 95% CI (t, n - 1 df), no test.
- **INRIA's bicycle, garden and stump: secondary, descriptive,** flagged as GN-VQ development scenes (Amendments 7, 10;
  FINDINGS section 30), not pooled with the draw.
- **The bridging control and same-model check (v4, section 1a):** one gate scene (counter, the smallest INRIA model,
  1,222,956 splats) trained by us with the E9 recipe twice, standard and block models; the standard model's P1 against
  its INRIA-checkpoint value (+0.3192 dB, section 29), and P1(block) - P1(standard). It says whether our checkpoints, and
  the block, change P1 by more than E5's seed noise; it is not pooled and not a test.

## 3. Power (`e9_dl3dv_power_draft.py`, `e9_spearman_power_draft.py`; registered-fit values)

Primary 1, Spearman rho > 0, one-sided at 0.05 (`e9_spearman_power_draft.py`, seeded `default_rng(20261125)`): each
scene's (ratio, P1) bivariate normal with Pearson r = 2 sin(pi rho_s / 6), the normal model's link to Spearman's rho_s;
the exact permutation critical value (n = 8: rho >= 0.6429, level 0.0481; n = 10: 0.5636, 0.0481, both enumerated;
n = 12: 0.5035, 0.0498, from 2,000,000 random orderings); 50,000 simulated samples per cell:

| n | rho_s = 0.5 | rho_s = 0.7 | rho_s = 0.9 |
|---|---|---|---|
| 8 | 0.325 | 0.591 | 0.923 |
| 10 | 0.411 | 0.721 | 0.976 |
| 12 | 0.492 | 0.814 | 0.993 |

- **Read:** R29's +0.95 was on selected scenes with set membership mixed in; a planning value of 0.7 needs n = 12 for
  about 0.8, and 0.5 is under-powered at every n here. **v3: rho_s = 0.7 stays the sizing case.** R33's rho on INRIA's
  ten scenes, whatever it is, will be optimistic as a planning value for v_s: the scenes are selected (section 30) and
  were chosen after R29 (not blind), and R33 measures a different quantity (metric transfer at training-level fit; v_s
  adds the model's fit to unseen views). It can lower the planning value (if R33 is flat or uninformative) but should
  not raise it. **v4:** under design B the observed rho is further attenuated by the two models' independent
  training noise (section 1a), so 0.7 is a planning value for the same-model relation and the powers below are upper
  bounds. If the Spearman p is the smaller of the two, Holm tests it at
  0.025, where the critical values rise and these powers fall. **v5:** R33 gave no rho: its r_s is uninformative
  (S_between 0.112824 against 0.112844, short by 1.95e-05; GPU runs are not bit-reproducible, FINDINGS section 15, so the
  registered single run decides). **rho_s = 0.7 stays the sizing case (Dace, 2026-12-02)**; the 0.5 case is made
  explicit below.

**Primary 1's power under Holm (v6), at n = 12 (v7: E9's n), as a range:** one-sided alpha 0.025 (the floor, Holm's first step)
to 0.05 (the ceiling, reached when Primary 2 rejects first): **rho_s = 0.7: 0.703 to 0.814; rho_s = 0.5: 0.352 to
0.492.** The ceiling applies only if Primary 2 rejects at 0.025, which is not assured on DL3DV. Sources: at 0.05, the
table above (`e9_spearman_power_draft.py`, its default mode, seed `default_rng(20261125)`; its `--rho05` mode, seed
20261202, gives 0.494 at rho_s = 0.5, Monte Carlo noise); at 0.025, the same script in its default mode, file unchanged
(blob `ce6dab24`), run on 2026-12-04 with `ALPHA` = 0.025 and a new seed `default_rng(20261204)`, declared before the run
and set from a one-line driver because the file has no option for either (the old tables are unchanged):

    .venv/Scripts/python.exe -c "import importlib.util as u, sys, numpy as np; s = u.spec_from_file_location('e9sp', 'kaggle/drafts/e9_spearman_power_draft.py'); m = u.module_from_spec(s); s.loader.exec_module(m); m.ALPHA = 0.025; m.RNG = np.random.default_rng(20261204); sys.argv = ['e9_spearman_power_draft.py']; sys.exit(m.main())"

| n | critical rho (level) at 0.025 | rho_s = 0.5 | rho_s = 0.7 | rho_s = 0.9 |
|---|---|---|---|---|
| 8 | 0.7381 (0.0229, exact) | 0.205 | 0.438 | 0.844 |
| 10 | 0.6485 (0.0245, exact) | 0.285 | 0.589 | 0.947 |
| 12 | 0.5874 (0.0247, Monte Carlo null) | 0.352 | 0.703 | 0.982 |

**The rho_s = 0.5 case, explicit (v5;** `e9_spearman_power_draft.py --rho05`: one-sided at 0.05, critical rho from
2,000,000 seeded random orderings, 50,000 samples per n, seed 20261202, even n because the draw takes n/2 per stratum):

| n | critical rho (level) | Power at rho_s = 0.5 |
|---|---|---|
| 12 | 0.5035 (0.0495) | 0.494 |
| 16 | 0.4294 (0.0492) | 0.622 |
| 20 | 0.3805 (0.0495) | 0.724 |
| 22 | 0.3619 (0.0495) | 0.767 |
| 24 | 0.3443 (0.0499) | 0.803 |

- **n = 24 is the smallest even n with power 0.80 at rho_s = 0.5** (at 0.05; Holm's 0.025 needs more). Its cost
  (section 5, design B with D_s): **115-181 session-hours, 12-17 sessions, 3.8-6.0 weeks at 30 h**, against 61-96
  session-hours at n = 12. The n = 12 value here (0.494) and the table above's (0.492) differ by Monte Carlo noise.

Primary 2, P1 > 0, one-sided paired t, at 0.05 and at Holm's first step (0.025):

| n | (a) 0.0929 / SD 0.0588 | (a') 0.0929 / SD 0.1616 | (b) 0.1068 / SD 0.0555 |
|---|---|---|---|
| 8 | 0.991 / 0.967 | 0.430 / 0.290 | 0.999 / 0.996 |
| 10 | 0.998 / 0.993 | 0.514 / 0.369 | 1.000 / 1.000 |
| 12 | 1.000 / 0.999 | 0.588 / 0.443 | 1.000 / 1.000 |

The tables below are v1's (n = 6, 8, 10), kept for the secondary and the mixture case.

Primary, P1 > 0, one-sided paired t at 0.05:

| n | (a) development-like, 0.0929 / SD 0.0588 | (a') development mean, ten-scene SD 0.1616 | (b) the four outdoor scenes, 0.1068 / 0.0555 | (c) half indoor, half outdoor (mean 0.2486) |
|---|---|---|---|---|
| 6 | 0.950 | 0.335 | 0.990 | 1.000 |
| 8 | 0.991 | 0.430 | 0.999 | 1.000 |
| 10 | 0.998 | 0.514 | 1.000 | 1.000 |

- (c) draws each stratum from its own ten-scene mean and SD (indoor 0.3904 / 0.0809, outdoor 0.1068 / 0.0555; Monte Carlo,
  200,000 draws, normal within stratum).
- **Read:** the design is powered unless DL3DV's scenes look like the development scenes with the whole ten scenes' spread
  (a'): 0.34-0.51. That case is the selection's worst case (section 30), and n = 10 does not cover it.

Declared secondary, indoor P1 > outdoor P1, one-sided at 0.05 (ten scenes' strata; "half the gap" moves the indoor mean
halfway to the outdoor one):

| indoor + outdoor | Welch t | rank-sum: exact level / smallest p | rank-sum | Welch, half the gap | rank-sum, half the gap |
|---|---|---|---|---|---|
| 3 + 3 | 0.972 | 0.0500 / 0.0500 | 0.985 | 0.588 | 0.649 |
| 4 + 4 | 0.999 | 0.0286 / 0.0143 | 0.995 | 0.782 | 0.681 |
| 5 + 5 | 1.000 | 0.0476 / 0.0040 | 1.000 | 0.888 | 0.870 |

- The ten-scene gap (0.28 dB) is itself confounded with the selection, the datasets, the data factor and the camera
  (section 31), so the "half the gap" columns are the planning case: 5 + 5 for about 0.89.

P_FT, 95% CI half-width at the ten scenes' SD (0.0394 dB): **+-0.041 dB at n = 6, +-0.033 at 8, +-0.028 at 10**, so even
n = 10 cannot tell the gate's 0.0425 dB from 0.

## 4. The GN-VQ ratio, or a training-view version, as a pre-registered predictor of per-scene P1 (v2: R33's version became Primary 1; v3: the validation ratio, section 1a, replaces it)

v3 note: this section is v1's and v2's reasoning, kept as the record. Its "training-view version" (and R33) holds views
out of the metric only; v3's predictor holds them out of the model as well (section 1a).

**What R29 found (FINDINGS section 32, post hoc, declared at `98d1aba8` before computing):** on the eight scenes with
both, GN-VQ's E2 test/train gain ratio and P1 rank almost alike (Spearman +0.9524, exact p 0.0011; +0.9286, p 0.0067
without treehill); P2 similarly (+0.9286); P_FT not (+0.5238, p 0.1966). **But the ratio chose the development scenes**
(section 30), so these eight scenes cannot tell a ratio that predicts P1 from a gate/development difference; no within-set
correlation was declared.

**Could it serve as a pre-registered predictor of per-scene P1 on the DL3DV draw?** Yes as a declared secondary, not as
the primary and never to choose scenes:

- **E2's ratio as defined** needs, per scene, this project's gsplat MCMC checkpoint (a second model, not the 3DGS
  checkpoint E9 tests), the GN pass, GN-VQ and `lloyd_trace` at K = 65,536 and PSNR on the test views. It reads the test
  views of a different model, so it must be computed and committed before any E9 P1 value. **Cost (estimate):** gsplat
  training 1,932-3,398 s per scene (run 4's measured range on Mip-NeRF 360) plus the E2 job's GN pass and two
  codebooks, about 1-2 session-hours per scene; for n = 8, about 8-16 more session-hours.
- **A training-view version (recommended):** split each scene's training views into halves (even and odd, as E4q's
  cross-validation), accumulate the 16 x 16 metric on the even half, quantize with OGC's `gram_kmeans` and with its
  trace metric (`ogc_scalar`) on the E9 checkpoint itself, and take the ratio of the Gram-over-trace gain in PSNR (or in
  clamped dMSE, Amendment 10 a) on the odd half to that on the even half. **It reads no test view**, so it can be computed
  before the P1 processes without touching the held-out evaluation, and it uses E9's own model and OGC's own VQ.
  **Cost (estimate):** one GN pass over the training views plus four `gram_kmeans` calls and two half-view renders per
  scene; E4q's calls took 24.7-108.8 s each (train, treehill), so about 0.3-1 session-hour per scene, 3-8 h for n = 8.
- **Its validity is not known:** it has never been computed on any scene here (E4q's odd-view tables score `rho` and
  `lam`, not this ratio). Checking it first on the ten scenes with OGC rows would cost about 3-10 session-hours and would
  validate on selected scenes, so the registration should state it as untested.
- **How to declare it:** "Spearman's rho of the training-view ratio with P1 over the drawn scenes, one-sided (positive),
  exact permutation p", computed from values committed before any P1 value exists. At n = 8 the smallest exact one-sided p
  is 1/40,320; the test has power only for a strong monotone relation, as R29's +0.95 would be.

## 5. Cost (labelled; nothing measured on DL3DV)

- **Training (estimate, not measured for this code):** INRIA's `gaussian-splatting` at a pinned release-period commit,
  30k iterations, 1-2 h per scene on a T4 (E9_FEASIBILITY section 3: this project's gsplat MCMC runs took 1,932-3,398 s
  per Mip-NeRF 360 scene; INRIA's densification is slower), two scenes at a time on 2x T4.
- **Confirmation:** E6 part (b)'s four processes per scene (P1 and P_FT, the replicate pair), 2.9-4.1 session-hours per
  scene at the gate scenes' size (20-29 h for seven, `e8_estimate_draft.py` calibrated / high); DL3DV's 960P frames and
  smaller models would cost less, which the draw settles.
- **T4 memory (v7): measured peaks and a probe; no projection decides.** E10's smoke-checklist projection for R40 was
  exceeded on all three S1 scenes (FINDINGS section 34: drjohnson 15.35 GB reserved against the checklist's 10-11 GB
  projection and 14 GB bound; playroom 13.88 and truck 12.75 GB also above the projection), so E9 is sized from
  measurements:
  - **D_s's GN passes, from R33's measured peaks** (each fold's `peak` record: `kaggle/gn_r33/S1/counter/r33_counter.json`
    and `kaggle/gn_r33/S2/<scene>/r33_<scene>.json`). R33 ran the same steps per fold plus OGC's VQ and the renders, so
    its peaks are an upper reference for the wrapper's on a scene of the same size: CUDA reserved 5.62 GB (train,
    1,026,508 splats) to 10.47 GB (treehill, 3,783,761 splats), allocated 4.39 to 8.69 GB, host RSS 7.24 to 23.91 GB
    (drjohnson, images on the CPU), all ten scenes at 1.03-3.78 M splats. DL3DV's assumed 1-4 M splats fall in that
    range; its view count and image size are not known until the draw.
  - **A memory probe on the largest drawn scene, before the first full session:** the drawn scene whose standard
    model has the most splats (the most training-view pixels if that is another scene, both probed), run through D_s's
    steps on one fold and through one confirmation process's steps (as D4's `kaggle/drafts/memory_probe.py` probes
    them), its peaks recorded; the registration fixes the go/no-go bound and the replacement rule (section 1's fit
    rule). One short session: setup, one fold of D_s's steps (R33's four folds measured 0.34-0.41 h per scene without
    OGC's VQ, below) and the D4 probe's steps with its short fine-tuning (`--ft_iters`); not costed in the table.
  - E9_FEASIBILITY's fitted model (v6's sizing, kept as the record; it decides nothing): allocated = 2.00 + 1.12 x
    image GB + 0.70 x M splats; reserved = 1.80 + 1.40 x image GB + 0.94 x M splats; largest residual 0.14 / 0.54 GB;
    assuming 200-400 training views at 960 x 540 (1.24-2.49 GB as float32 on the GPU) and 1-4 M splats, 4.1-7.6 GB
    allocated, 4.5-9.0 GB reserved, under the T4's 15.64 GB.

**v5 (design B with D_s), `kaggle/drafts/e9_v3_cost_draft.py`:** v4's counts plus **D_s on each drawn scene's
standard model, 0.4-0.6 session-h per scene.** That is R33's measured per-scene compute without OGC's VQ, 0.34-0.41 h
on INRIA's ten scenes (renders still included, so an upper bound for the v6 wrapper), plus scene load, 0.03-0.15 h, rounded
up (FINDINGS section 33's bundles: `seconds_total` less `ogc.time_s`, and each scene's wall time in `session_s2.json`).
D_s needs more than a GN pass: Q_f comes from C3DGS's sensitivity pass and colour VQ on each fold's in-fold views. It is
packed into the validation-ratio sessions, since both read training views only and come before any test-view row. Not
measured on DL3DV.

| n | Models trained | Training, session-h (2 at a time) | Validation ratio, session-h | D_s, session-h | Confirmation, session-h | Total, session-h | Sessions (<= 12 h) | Weeks at 30 h |
|---|---|---|---|---|---|---|---|---|
| 8 | 18 | 9.0-18.0 | 1.8-3.6 | 3.2-4.8 | 29.0-41.0 | 43-67 | 5-7 | 1.4-2.2 |
| 10 | 22 | 11.0-22.0 | 2.2-4.4 | 4.0-6.0 | 34.8-49.2 | 52-82 | 5-8 | 1.7-2.7 |
| 12 (v7: E9's n) | 26 | 13.0-26.0 | 2.6-5.2 | 4.8-7.2 | 40.6-57.4 | 61-96 | 7-10 | 2.0-3.2 |
| 24 (rho_s = 0.5) | 50 | 25.0-50.0 | 5.0-10.0 | 9.6-14.4 | 75.4-106.6 | 115-181 | 12-17 | 3.8-6.0 |

v4's table without D_s (kept as the record):

**v4 (design B), `kaggle/drafts/e9_v3_cost_draft.py`:** every drawn scene trained twice (block and standard models),
counter twice (the same-model check); the validation ratio on the n + 1 block models (one R33 fold with every training
view in-set, plus scene load: 0.2-0.4 session-h); the confirmation on the n standard models and both of counter's (the
counter block model's at full cost, an upper bound: its P1 alone would take about half); sessions = ceil(training / 12)
+ ceil(ratio / 12) + ceil(confirmation / 12), each step type in its own sessions because the ratios are committed
before any test-view row.

| n | Models trained | Training, session-h (2 at a time) | Validation ratio, session-h | Confirmation, session-h | Total, session-h | Sessions (<= 12 h) | Weeks at 30 h |
|---|---|---|---|---|---|---|---|
| 8 | 18 | 9.0-18.0 | 1.8-3.6 | 29.0-41.0 | 40-63 | 5-7 | 1.3-2.1 |
| 10 | 22 | 11.0-22.0 | 2.2-4.4 | 34.8-49.2 | 48-76 | 5-8 | 1.6-2.5 |
| 12 | 26 | 13.0-26.0 | 2.6-5.2 | 40.6-57.4 | 56-89 | 7-9 | 1.9-3.0 |

- **Against v3 (design A):** the second model per drawn scene adds 0.5-1 session-h of training per scene (4-8 h at
  n = 8) and nothing else; the totals rise by 4-8 h (n = 8) to 6-12 h (n = 12). **R33 on INRIA's ten scenes** (5-9 h,
  two sessions, Amendment 21) is not in these totals. Training the block models on 13/16 of the images is slightly
  faster, not counted.

v3's table (design A: one block model per drawn scene; superseded):

| n (+ bridge models) | Models trained | Training, session-h (2 at a time) | Validation ratio, session-h | Confirmation, session-h | Total, session-h | Sessions (<= 12 h) | Weeks at 30 h |
|---|---|---|---|---|---|---|---|
| 8 + 2 | 10 | 5.0-10.0 | 1.8-3.6 | 29.0-41.0 | 36-55 | 5-6 | 1.2-1.8 |
| 10 + 2 | 12 | 6.0-12.0 | 2.2-4.4 | 34.8-49.2 | 43-66 | 5-7 | 1.4-2.2 |
| 12 + 2 | 14 | 7.0-14.0 | 2.6-5.2 | 40.6-57.4 | 50-77 | 6-8 | 1.7-2.6 |

v2's table (R33 per drawn scene; superseded):

| n (+ bridge) | Scenes trained | Training, session-h (2 at a time) | R33, session-h (0.5-0.9 h per scene) | Confirmation, session-h | Total, session-h | Sessions (<= 12 h) | Weeks at 30 h |
|---|---|---|---|---|---|---|---|
| 8 + 1 | 9 | 4.5-9 | 4.5-8.1 | 26.1-36.9 | 35-54 | 5-6 | 1.2-1.8 |
| 10 + 1 | 11 | 5.5-11 | 5.5-9.9 | 31.9-45.1 | 43-66 | 5-6 | 1.4-2.2 |
| 12 + 1 | 13 | 6.5-13 | 6.5-11.7 | 37.7-53.3 | 51-78 | 6-8 | 1.7-2.6 |

- **R33 per new scene (v2)** (`R33_DECLARATION_DRAFT.md`'s estimate: four folds of C3DGS's sensitivity and VQ, the GN pass, OGC's
  VQ and the training-view renders, plus loading): 0.5-0.9 session-hours, run in its own session before any test-view row,
  its bundle committed first. v1's n = 6 row is dropped: at n = 6 the exact Spearman test's critical rho is 0.8286 (level
  0.0292, coarse) and its power is 0.165, 0.323 and 0.678 at rho_s = 0.5, 0.7 and 0.9 (same simulation).

Plus one wheel session if the cached cu130 wheel does not match the image, and bicycle, garden and stump's processes
(3 x 2.9-4.1 h) if the INRIA secondary is run.

## 6. DL3DV's licence and terms (read in full on 2026-11-24: `License.md` and `DL3DV-10K_term_of_use.pdf` at github.com/DL3DV-10K/Dataset, and the README)

Every constraint they state:
1. **Licence:** "DL3DV-10K Term of use and Creative Commons Attribution-NonCommercial 4.0 International License".
2. **Use:** "only for non-commercial research and educational purposes" (terms 1; CC BY-NC's NonCommercial).
3. **No warranty** of non-infringement or fitness (terms 2).
4. **Indemnity:** the researcher "accepts full responsibility" and "shall defend and indemnify" the DL3DV organization,
   including for "copies of copyrighted 3D models" created from the dataset (terms 3).
5. **Sharing:** access may be given to associates and colleagues only after they have also agreed to the terms;
   "Sharing the data otherwise is strictly prohibited" (terms 4). This is stricter than CC BY-NC's sharing permission.
6. **GDPR:** the researcher must be able to delete all person-specific data on request (terms 5); and (disclaimer 2) must
   delete or obscure data that may violate privacy or ethical standards and keep monitoring the guidelines.
7. **Termination:** access can be terminated at any time (terms 6).
8. **Employer:** a for-profit employer is also bound (terms 7).
9. **Law:** Indiana (terms 8).
10. **Changes:** the organization may modify the licence and terms at any time; "Continued use of this dataset means
    you're accepting these modifications" (disclaimer 1).
11. **Access:** requesting access on Hugging Face "automatically" signs the terms and licence (README); the repository is
    gated ("auto").
12. **CC BY-NC 4.0, if material is shared:** attribution, a licence notice, and an indication of modifications; Adapted
    Material only non-commercially.

What this means for E9 (my reading, for Dace to confirm):
- **Use:** research use is allowed; this project is noncommercial (it already runs OGC under PolyForm Noncommercial).
- **Checkpoints:** trained 3DGS checkpoints are plausibly "Adapted Material" or "the data"; under terms 4 they should
  **not** be published or put in a public Kaggle dataset. Keep them in private Kaggle datasets and bundles; commit only
  derived numbers (rows, BD values), as for INRIA's scenes.
- **Bundles:** E9's bundles must hold no DL3DV image or frame; renders saved for checks stay out of the repository.
- **Publication:** nothing restricts publishing results; cite DL3DV (Ling et al., CVPR 2024) and state the licence.
- **Kaggle:** a private dataset holding DL3DV frames is sharing with Kaggle as a host, not with a person; whether that is
  "sharing the data" under terms 4 is not settled by the text. Ask DL3DV, or fetch from Hugging Face inside each session.

## 7. What Dace decides (v2)

1. Request access to `DL3DV/DL3DV-Benchmark` (which accepts the terms), so that `benchmark-meta.csv`'s labels can be read
   and the 141-vs-140 count explained; or choose the no-rendering labelling rule.
2. Whether the INRIA secondary runs (n: item 4).
3. Whether to ask DL3DV about private Kaggle datasets and checkpoints.
4. (v2) Whether R33 runs first on the ten scenes with OGC rows (its own declaration draft), and n = 8, 10 or 12.
   **Closed (2026-12-05):** R33 ran on the ten scenes and is closed (FINDINGS section 33 and its closing note of
   2026-12-02); n is settled in item 6 (n = 12, v7). Items 1-3 stay open.
5. (v3) The validation block as drafted (i % 16 == 4, floor i % 8 == 4 below 12 views) or another fraction.
   **Decided (v4): design B** (each drawn scene trained twice; counter's same-model check).
6. (v5) n: 8-12 sized for rho_s = 0.7 (kept, 2026-12-02), or 24 for rho_s = 0.5 (115-181 session-h). And D_s's rule:
   R33's as registered (at least 8 scenes with a value, whatever n) or v_s's form (at least n - 2), which is stricter
   at n > 10. **v6: D_s's rule decided, at least n - 2 (section 2). n stays open:** Dace's lean is 12, decided after
   reading E10's FINDINGS section 34. Pre-stated caveat: at n = 12 a null Spearman result cannot separate rho_s = 0.5
   from 0 (Primary 1's power at rho_s = 0.5 is 0.352 to 0.492 there, section 3). **v7: n = 12, decided (Dace,
   2026-12-04);** the caveat stands, and D_s's and v_s's rule needs at least 10 of the 12 drawn scenes.
