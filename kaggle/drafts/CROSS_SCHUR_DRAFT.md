# DRAFT (R39, R40; 2026-11-27) — E10: a training-free 2 x 2 of labels and codeword rules, and a Schur-complement diagnostic of per-splat compensation, on the gate scenes (exploratory)

**Status: declaration draft for one future amendment (its number assigned only at commit into PREREG). Not in PREREG;
no code; nothing run.** Both parts are exploratory: the gate scenes' P1, P2 and P_FT are known (FINDINGS sections 19-21,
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
- **Interaction** I = BD_assign | o - BD_assign | c (= BD_codeword | o - BD_codeword | c).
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
- **The threshold, declared now: B and C are dropped if the mean over scenes of g < 0.26 dB.** **Why 0.26:** fine-tuning
  keeps 11.95% of OGC's training-free lead (P_FT / P1 = 0.0425 / 0.3556, section 21); if it absorbs a training-free gain
  at the same rate, a gain must be at least 0.0311 / 0.1195 = **0.26 dB** (about 73% of P1) to leave E7's 80%-power
  detectable effect (0.0311 dB, D2 section d) after fine-tuning. g is close to an **upper bound** on what per-splat
  compensation could add (first-order, no int8 rounding of delta_r, estimator noise biasing it up), so a g below 0.26 dB
  drops B and C safely. Reported beside, not deciding: the share of scenes with g >= 0.07 dB (E7's margin), i.e. a gain
  that would matter training-free only. **The fraction f is reported, not thresholded:** the same f is a different gain
  on different scenes (it depends on how large the colour VQ's error is against the model's), so the decision is on g.
  If the primary ridge drops B and C but fixed 1e-3 does not, the result is "undecided" and B and C stay held.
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
