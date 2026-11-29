# DRAFT v2 (R39, R40 2026-11-27; R42-R44 2026-11-29) — E10: a training-free 2 x 2 of labels and codeword rules, and a Schur-complement diagnostic of per-splat compensation, on the gate scenes (exploratory)

**Status: superseded. Registered as Amendment 22 in `kaggle/PREREG_GN.md` (`2dbc5a36`, pushed alone), with two
corrections made at registration (R40 runs in the scene's job after the j = 0, seed 0 process, on the harness's training
views; its int8 steps are read at the `c3dgs` row's save) and its note 1 (`f127acfc`: the declared and the
probe-consistent R40 readings). This file is the draft record; the amendment governs.** Formerly: declaration draft;
no code; nothing run. v2 (R42-R44): separate drop rules for B and C (f), the wrapper of OGC's update and its two
checks (d), the interaction written over the four cells (e). v1: `4962ef47`. Both parts are exploratory: the gate scenes' P1, P2 and P_FT are known (FINDINGS sections 19-21,
29), and E7's results (section 26, CLAIMS H1-H15) motivated both questions. Experiment ID **E10** (free as an
experiment; note that `paper/CLAIMS.md` also has a row E10, as its group-E rows have always shared names with the
experiments). Bundles "E10 S1 bundle", "E10 S2 bundle".

## a. Why

- **R39 (where does OGC's training-free lead live?).** P1 compares two whole VQs: C3DGS's (Euclidean assignment,
  importance-weighted EMA codewords) and OGC's (Gram-metric assignment, Gram-weighted ridge solve). E7 says what
  fine-tuning does to the lead; nothing yet says whether the lead itself comes from **which splats share a codeword**
  (the labels) or **where each codeword is put given its members** (the codeword rule).
- **R40 (could per-splat compensation recover it?).** Ideas B (a compensation-aware metric) and C (closed-form
  compensation of non-quantized attributes) both depend on how much of the colour VQ's quadratic error a splat's own free
  attributes can absorb. CLAIMS H5 points the shrink under fine-tuning at what neither E7 primary held fixed (`_opacity`,
  `_scaling`, `_rotation`, `_scaling_factor`, the kept splats' colours); R40 measures the first-order, per-splat part of
  that before any method is built.

## b. Disclosure (written before any E10 data)

- Not blind: P1, P2, P_FT per gate scene and E7's H1-H15 were read. The 2 x 2 and the diagnostic were chosen after them.
- Selected scenes: the gate scenes were kept on GN-VQ's E2 outcomes (section 30).
- Exploratory, report only: no verdict on any registered hypothesis changes.

## c. Scenes, processes, host

The seven gate scenes (bonsai, counter, kitchen, room, truck, drjohnson, playroom), INRIA's 30k checkpoints
(Amendment 15 note i's pins), the C3DGS host and fork as E5 (Amendments 15 b, 17 b), K = 4,096, protocol ii. **Four
processes per scene, training-free (no fine-tuning):** j = -1, 0, +1 at seed 0 (the BD curve) and j = 0 at seed 1 (the
seed-noise reading), as E5's. R40 runs inside the j = 0, seed 0 process.

## d. R39: the four rule cells

**What the existing rows are not.** Neither existing row is a rule cell:
- **C3DGS's codebook is not the weighted mean of its final labels' members.** Its update
  (`compression/vq.py:37-58` at C3DGS `2a234af`) is an EMA (decay 0.8, `arguments/__init__.py:78`) over 100 random
  batches of 2^18 points (`:77, :79`; `vq.py:96-100`) of each codeword's importance-weighted batch mean, with
  `eps = 1e-5` in the denominator (`vq.py:31, :56`); a codeword with no member in a batch decays toward 0; and the final
  labels are recomputed from the final codebook (`vq.py:112`). Its assignment is plain squared Euclidean distance
  (`submodules/weighted_distance/weighted_distance.cu:14-15`). The weighted mean given labels is the **fixed point** of
  its update, not its output.
- **OGC's codebook is not the solve given its final labels:** its VQ ends with a final assignment after the last update
  (`bench/gn/ogc_derived.py`'s header and `gram_kmeans_ours`, `:139-208`), so the final labels and codebook are one
  half-step apart.
So all four cells are computed, and the existing rows are reported beside them.

**The cells** (labels L in {c = C3DGS's, o = OGC's}; rule R in {c, o}; the same quantizer input x, colour-quantized set
and kept rows as both rows, from the fork's colour call):
- **R = c (C3DGS's rule, fixed point of its update):** C_k = sum_{i: L_i = k} w_i x_i / (sum_{i: L_i = k} w_i + 1e-5),
  with w = C3DGS's colour importance of the quantized splats over its maximum (`vq.py:87`, the `importance` C3DGS passes
  to `vq_features`). A codeword with no member is 0 (the fixed point; it is never rendered). New code (the formula is
  C3DGS's, cited, not copied).
- **R = o (OGC's rule):** `ogc_derived.ogc_arith()`'s `update(x, labels, M, C_prev, variant, eps = 1e-3)`
  (`bench/gn/ogc_derived.py:104-113`): the float64 ridge-to-the-mean solve with OGC's ridge, on this project's 16 x 16
  metric M (as E5's `ogc_gram`). **Derived code** (PolyForm Noncommercial, research use, as E5-E7's OGC rows); called
  unchanged (the file is in R33's identity list and must not change while R33 runs). An empty cluster's codeword is the
  solve's ~0 (never rendered).
- **(R43) The wrapper and its two checks.** This is the first use of `ogc_arith()`'s `update` inside a job (its docstring
  says "Test only": it has served the tests that check `lad_all` against OGC's released `gram_kmeans`). E10 wraps it in a
  new file (`kaggle/e10_cells.py`, to be written), `ogc_rule(x48, labels, M_rows, K, lam)`: the layout as
  `gram_kmeans_ours`'s input, `C_prev` unused by the arithmetic, `eps = lam`; `ogc_derived.py` is not edited.
  - **(a) Fixture test (committed with E10's code, needs `GN_OGC_SRC` as the existing OGC tests):** no saved labels,
    codebooks or quantizer inputs exist in the repository (every committed bundle is CSV and JSON; R33's and E3r's probe
    records are deleted after use). So the fixture is **synthetic and seeded**, generated by the test (as `_e4q_case`,
    `bench/gn/test_gn.py`): n = 400 splats, K = 24, x48 and packed 16 x 16 metrics, with a case that has no empty
    cluster. OGC's released `gram_kmeans` (from `GN_OGC_SRC`, at `49ccae72`, never committed) is run with `iters = 1`:
    its codebook is one update on the labels its first assignment gives from its seeded draw (`vq.py:17`). The test
    rebuilds those labels with `ogc_init` and `ogc_arith()`'s `assign` and asserts `ogc_rule` on them equals OGC's returned
    codebook (float tolerance 1e-6 relative). A one-scene real fixture would need a subsample (about 50,000
    colour-quantized splats of counter: x48, M rows, C3DGS's importance, both methods' labels and codebooks, about 40 MB)
    written by a Kaggle run into a private dataset, never committed; it is not part of E10.
  - **(b) In-job sanity line (logged per process, a wiring check, not an outcome):** for the oo cell against the
    `ogc_gram` row, and for the cc cell against the `c3dgs` row, over the codewords used by both, the mean and max of
    ||C_cell,k - C_row,k||_2 and the relative distance d_rel = mean_k ||C_cell,k - C_row,k||_2 / median_k ||C_row,k -
    mean(C_row)||_2. **Sanity bound, declared now: d_rel < 0.5 for both.** Expected well under it (oo and `ogc_gram` are
    one half-step apart at convergence; cc is the fixed point of the update whose EMA gave `c3dgs`); a pairing with
    mismatched indices would give about sqrt(2) = 1.41. A value above the bound marks the process "check the wiring":
    the cells are still computed, saved and reported, and R39 is not read until the cause is found and written down.
- **Cells:** cc, co, oc, oo (labels first). Each is installed by the fork exactly as E5's rows
  (`kaggle/e4p_hooks.py:10-30`; `_install`, `:374-378`: C3DGS's own `join_features` and `set_color_indexed` into the
  restore of the copy taken when `compress_gaussians` returns; the same int8 colour grid, from that copy's quantizer
  state, recorded at each save, `:399-400`; `save_npz`; C3DGS's `render_and_eval` from the saved state). So **bytes and
  PSNR are comparable with E5's rows by construction**; the fork's checks (keep mask and set, labels, geometry SHA-1)
  apply to every cell.
- **Not a literal cross.** OGC's labels with C3DGS's literal codewords is not informative: cluster k of one method and
  cluster k of the other are unrelated (label indices are arbitrary), so the pairing would be close to random
  codewords. **A literal-codebook variant that is informative (optional secondary, Dace's choice):** each method's
  literal codebook re-assigned under the other's assignment metric, nothing re-fit: C3DGS's codebook with the Gram-metric
  assignment (`ogc_arith()`'s `assign`, derived) and OGC's codebook with Euclidean assignment. It splits "where the
  codewords are" from "which metric assigns to them", a different factorization from R39's.

## e. R39: contrasts, identity, outcomes

All four cells' BDs are taken over **one common rate range per scene** (the intersection of the four cells' byte ranges
over j = -1, 0, +1; E5's registered fit, PCHIP beside), so BD differences add exactly.
- **BD_assign | R** = BD(oR vs cR): what OGC's labels do, holding the codeword rule fixed. **BD_assign** = their mean
  over R.
- **BD_codeword | L** = BD(Lo vs Lc): what OGC's codeword rule does, holding the labels fixed. **BD_codeword** = their
  mean over L.
- **(R44) Interaction and simple effects.** On the common range a BD is a difference of curve means: with A(X) the
  mean of cell X's fitted PSNR over the common log-rate range, BD(X vs Y) = A(X) - A(Y). Write BD(X) := A(X) - A(cc).
  - **Interaction I = BD(oo) - BD(oc) - BD(co) + BD(cc)** (BD(cc) = 0), equal to BD_assign | o - BD_assign | c and to
    BD_codeword | o - BD_codeword | c; per scene, then the mean over the seven scenes with the 90% t-interval (6 df).
  - **The four simple effects:** BD_assign | c = BD(oc) - BD(cc) (OGC's labels under C3DGS's rule); BD_assign | o =
    BD(oo) - BD(co) (OGC's labels under OGC's rule); BD_codeword | c = BD(co) - BD(cc) (OGC's rule on C3DGS's labels);
    BD_codeword | o = BD(oo) - BD(oc) (OGC's rule on OGC's labels). Each with the same interval.
- **Identity:** P1* := BD(oo vs cc) = BD_assign | o + BD_codeword | c = BD_assign | c + BD_codeword | o, hence
  **P1* = BD_assign + BD_codeword** exactly. On the same range, **P1_common** = BD(`ogc_gram` vs `c3dgs`), and the
  **literal-row residual** P1_common - P1* = BD(`ogc_gram` vs oo) - BD(`c3dgs` vs cc): what each method's way of ending its
  iterations (C3DGS's EMA lag, OGC's final reassignment) adds beyond its rule cell. E5's registered P1 (the rows' own
  range) is reported beside.
- **Inference (per contrast):** the mean over the seven scenes, SE = SD / sqrt(7), the 90% t-interval (6 df), the count of
  positive scenes; the j = 0 seed-1 process gives each contrast's pointwise seed noise at j = 0 (as E5's `SE_noise`).
  Margin **delta = 0.07 dB** (E7's equivalence margin, about 20% of P1's 0.3556).

| BD_assign | BD_codeword | Interaction | Claim (report only) |
|---|---|---|---|
| carries (90% lower bound > delta) | negligible (90% CI within +-delta) | negligible | OGC's training-free lead lives in its labels: with OGC's labels, either rule keeps it |
| negligible | carries | negligible | it lives in OGC's codeword rule: any labels gain under the Gram-weighted solve |
| carries | carries | negligible | both contribute; their shares BD_assign / P1* and BD_codeword / P1* are reported |
| any | any | carries (|I| lower bound > delta) | labels and rule are co-adapted (OGC's labels pay off only with OGC's rule, or the reverse); the main effects are not read alone, the four simple effects are |
| otherwise | otherwise | otherwise | undecided: shares reported, no claim |
| residual P1_common - P1* carries | | | part of P1 comes from how the methods end their iterations, not from labels or rule |

## f. R40: the Schur-complement diagnostic (training views only)

- **Free per-splat attributes, in the stored space** (what `save_npz` quantizes): opacity alpha (the sigmoid value, int8,
  `scene/gaussian_model.py:496-505`) and the log scaling factor u (`_scaling_factor`, int8, `:538-545`; exp activation,
  `:44`). Position (`xyz`, fp16, never trained by C3DGS's fine-tuning) is a declared secondary set {alpha, u, xyz}, the only
  free attribute whose compensation would survive storage without int8 rounding. Scaling and rotation are excluded: they go
  through C3DGS's geometry VQ after the colour VQ (`compression/vq.py:257-269`).
- **Blocks per colour-quantized splat, over the training views** (no test view; g's guard):
  - H_cc = I_3 (x) M, M this project's 16 x 16 metric (`bench/gn/gn_metric.py:296-298`, from the process's GN pass);
  - H_cg (48 x 2) and H_gg (2 x 2): Hutchinson estimates from **64 Rademacher probes per view** on a render with the
    model's real colours, one backward per probe: per probe and splat, the SH-coefficient gradient g_c (48) and the
    attribute gradient g_g (2: d/d alpha from gsplat's logit gradient / (alpha (1 - alpha)); d/du = the sum of gsplat's
    three log-scale gradients); H_cg = mean g_c g_g^T, H_gg = mean g_g g_g^T, summed over views. Geometry gradients sum over
    channels, so probes cannot share a backward as the colour probes do.
- **The errors:** e_i = x_i - Q(C)[L_i], C3DGS's own j = 0, seed 0 codebook through its int8 grid (what is rendered), per
  channel.
- **Ridge on H_gg (proposed):** lambda_i = (tr H_gg,i / 2) x max(1e-3, 1 / sqrt(64 n_vis,i)), with n_vis,i the splat's
  visible training views. **Why:** 1e-3 relative is the floor (scale-free, the convention of OGC's and this project's
  ridges); 1 / sqrt(64 n_vis) is the order of the Hutchinson estimate's relative error from 64 probes on n_vis views, so
  the inverse is shrunk where the 2 x 2 estimate is unreliable. A ridge biases the subtracted term down, estimator noise
  biases it up (E[H^-1] exceeds H^-1); matching the ridge to the noise balances the two. Beside it: fixed 1e-3 and 1e-2,
  and a split-half reading (probes 1-32 against 33-64).
- **Per splat:** S = H_cc - H_cg (H_gg + lambda I)^-1 H_gc (48 x 48, coupling the channels through the shared attributes);
  the compensation delta_r = -(H_gg + lambda I)^-1 H_gc e.
- **Reported per scene and as the mean over scenes:**
  - **rho_e = sum_i e_i^T S_i e_i / sum_i e_i^T H_cc,i e_i** and **rho_tr = sum_i tr S_i / sum_i tr H_cc,i**; the
    recoverable fraction **f = 1 - rho_e**;
  - the GN-predicted training-view gain **g = 10 log10(MSE_c / (MSE_c - Delta))**, Delta = sum_i e_i^T (H_cc,i - S_i) e_i
    over the training views' pixel-channels, MSE_c the C3DGS j = 0 row's training-view MSE (one render of the row on the
    training views);
  - the share of splats whose |delta_alpha| or |delta_u| exceeds half its int8 step (the recorded quantizer scales):
    compensation below half a step is lost at the save;
  - the split-half and ridge readings, and the same for {alpha, u, xyz}.
- **(R42) Two drop rules, one per idea, both drop-only.** g is a **training-view, GN-predicted upper bound** (first-order,
  no int8 rounding of delta_r, estimator noise biasing it up), and how training-view gains transfer to test views varies
  by scene (R29, FINDINGS section 32), so neither rule can keep an idea alive on its own: a g above a threshold only
  means the idea is not ruled out.
  - **B (a better metric before fine-tuning, judged after it): dropped if the mean over scenes of g < 0.26 dB.** Why
    0.26: fine-tuning keeps 11.95% of OGC's training-free lead (P_FT / P1 = 0.0425 / 0.3556, section 21); assuming it
    absorbs a metric's training-free gain at the same rate, a gain must be at least 0.0311 / 0.1195 = 0.26 dB (about 73%
    of P1) to leave E7's 80%-power detectable effect (0.0311 dB, D2 section d) after fine-tuning. For B, g is a proxy, not
    B's gain: a small g means S is close to H_cc along C3DGS's actual errors, so a Schur metric would cluster almost as
    OGC's does; a large g does not show that B would help.
  - **C (training-free compensation): dropped if the mean over scenes of g < T_C = max(0.10 dB, f_C x FT_gain),** with
    FT_gain the mean over the seven scenes of the test-view PSNR that C3DGS's own fine-tuning adds at j = 0 (the
    unfine-tuned `c3dgs` row to the fine-tuned `c3dgs_ft` row, E6's committed rows, the mean of the seed pair; read
    2026-11-29 from `kaggle/gn_e6/S*/gn6/gn5_results_*.csv`, each copy of a carried row identical):

    | Scene | seed 0 | seed 1 | FT_gain |
    |---|---|---|---|
    | bonsai | +0.9993 | +1.0152 | +1.0073 |
    | counter | +0.7342 | +0.7312 | +0.7327 |
    | kitchen | +1.1712 | +1.2680 | +1.2196 |
    | room | +0.8850 | +0.8625 | +0.8737 |
    | truck | +0.2960 | +0.3126 | +0.3043 |
    | drjohnson | +0.7342 | +0.7863 | +0.7602 |
    | playroom | +0.7985 | +0.7960 | +0.7972 |
    | **mean** | | | **+0.8136** |

    **f_C = 0.25**, so **T_C = max(0.10, 0.25 x 0.8136) = 0.2034 dB**. **Why 0.25:** C claims to replace part of what a
    5,000-iteration fine-tuning does without training; E7 registered "a factor that accounts for less than 22% of the gap
    fine-tuning closes" as one that does not matter at its margin (delta = 0.07 dB = 22% of 0.3131 dB, Amendment 20 f,
    `kaggle/PREREG_GN.md:4075`); f_C = 0.25 is that share rounded up, applied to fine-tuning's whole gain rather than to
    OGC's gap. **Why the floor 0.10 dB:** above E7's margin (0.07 dB) and about 3 x its detectable effect (0.0311 dB), so a
    scene set whose fine-tuning adds little (truck's +0.30 dB) cannot lower the bar to noise. The two quantities are on
    different views (g on training views, FT_gain on test views); since g is an upper bound, the comparison errs toward
    keeping C. **FT_gain also compares PSNR across a small size change.** Fine-tuning changes the `c3dgs` rows' `.npz` at
    j = 0 by -0.09%, -0.28%, -0.06%, +0.98%, +0.51%, +0.08% and -0.06% (bonsai, counter, kitchen, room, truck, drjohnson,
    playroom; mean +0.15%; seed-pair means from the same E6 rows; the -7.6% shrink noted earlier was an OGC row, room at
    j = -1). At each scene's slope of PSNR against ln(bytes) over its three fine-tuned rate points, that is -0.0003 to
    +0.0066 dB (mean +0.0007 dB), so FT_gain is very slightly overstated and T_C about 0.0002 dB high: a negligible push
    toward dropping C, and the drop-only rule is unaffected.
  - **Undecided, per idea:** if the primary ridge drops an idea but the fixed 1e-3 ridge does not (or the reverse), that
    idea is "undecided" and stays held; B and C are judged separately.
  - **xyz:** the secondary set {alpha, u, xyz} is reported for C only (as g_xyz and the share of |delta_xyz| above fp16's
    resolution) and enters neither rule.
  - **Reported beside, not deciding:** the share of scenes with g >= 0.07 dB (E7's margin); f per scene (the same f is a
    different gain on different scenes, so no rule is on f).
- **How a small f or g is read (declared):** per-splat, first-order compensation through opacity and the scaling factor
  cannot absorb the colour VQ's error; so the shrink E7 measured (H5: all but the codewords train, 103.8% of it) must come
  through the parameters this diagnostic does not cover: the **kept splats' colours** (unquantized, shared across
  neighbouring pixels), the **geometry codebook** (scaling and rotation, shared across splats), and second-order or
  cross-splat effects of opacity. **Not through the codewords:** H5 has codeword-only training losing 17.2% of the shrink.
  E8's arms C (colour only) and N (opacity and geometry only) then separate the kept colours from the geometry; a small g
  with E8 favouring N would point at the geometry codebook, with E8 favouring C at the kept rows.

## g. Guards and code identity

- R39: the fork's per-row checks (keep mask and set equal to row 1's, labels equal to the cell's, geometry SHA-1) for
  every cell; each cell's labels equal its source row's; the diagonal cells' codebooks against the literal rows' (mean
  and max L2 distance, reported).
- R40: no test view. It runs inside a process whose R39 rows are evaluated on the test views, so R33's process-wide
  guards cannot be used; instead the R40 pass takes its cameras from `Scene.getTrainCameras()` only, inside a context in
  which `Scene.getTestCameras`, the scene's `test_cameras` and C3DGS's `render_and_eval` raise (restored after the pass,
  before any R39 evaluation), and it records the image names it read, checked against the training split. No parameter
  changes (the model's SHA-1 before and after the pass).
- **Code identity:** every E10 session runs one pinned commit; no file the job imports changes between its sessions. E10
  adds new files only and imports R33's identity-list files unchanged (`bench/gn/ogc_derived.py`, `bench/gn/gn_metric.py`,
  `kaggle/e3r_hooks.py`, ...): while R33 runs, none of them may change for E10's sake.

## h. Cost (estimate; nothing measured for this job)

| Part | Per scene | Seven scenes | Source |
|---|---|---|---|
| Data and checkpoint fetch | 5-15 min | 0.6-1.8 h | E5-E7 |
| R39: 4 processes x (sensitivity 1-2 min, C3DGS colour and geometry VQ 2-4, GN pass 0.3-0.7, OGC's VQ 0.4-1.8, copy 0.5) | 17-36 min | 2.0-4.2 h | E5's and E4q's components |
| R39: 4 processes x 6 rows (2 existing + 4 cells) x 15-48 s per row (save and evaluation) | 6-19 min | 0.7-2.3 h | E7's unfine-tuned row times |
| R40: the 64-probe pass (one forward, 64 backwards per view: about 32 x the GN pass's 14-40 s) + one training-view render + Schur | 9-26 min | 1.0-3.0 h | E5/E6 GN pass |
| **Total** | **37-96 min** | **4.3-11.3 h** | |
| Optional: the literal-codebook variant (2 more rows per process) | 2-6 min | 0.2-0.7 h | |
| Optional: R40 with xyz | +1-3 min | +0.1-0.4 h | |

**Two sessions** (each under 12 h at the high end): S1 drjohnson, playroom, truck (the three largest, 2.5-3.4 M
splats); S2 kitchen, room, bonsai, counter; each with setup (C3DGS build 10-15 min; the cached cu130 wheel, or 73 min).
**Memory (drjohnson, 3,405,153 splats, images on the CPU as E5):** R40's accumulators M (136) + H_cg (96) + H_gg (3) =
235 floats per splat, **3.2 GB** in fp32 on the GPU (5.3 GB with xyz: 136 + 240 + 15); one view's probe graph retained
for its 64 backwards; the model about 0.8 GB. Under E5's drjohnson peak plus these, on a 15.6 GB T4.

## i. Not settled by it

Whether a compensation-aware metric (B) or closed-form compensation (C) would help as a method: R40 bounds the per-splat
first-order part only. Whether labels or rule carry the lead after fine-tuning: R39 is training-free; E7's K arm (codeword
training keeps the lead) and E8 speak to that.
