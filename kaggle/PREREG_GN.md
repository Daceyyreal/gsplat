# Pre-registration: E0, a Gauss-Newton metric for the shN codebook (`bench/gn-vq`)

Written on 2026-09-19, before any E0 code exists and before any E0 result. This file fixes the
questions, the definitions and the decision rules. It is not edited after results exist. Any later
change goes into a new, dated section below the original text and says why.

## Questions

- **E0 / G0:** Does a per-splat Gauss-Newton (GN) metric on the shN coefficients predict how much
  shN vector quantization changes the rendered images?
- **E0, exploratory:** What does that metric look like (spectrum, relation to existing weights), and
  what does a GN-weighted refinement of the codebook do?
- **E1 / G1** (a later run, stated here so it is fixed first): Does GN-weighted vector quantization
  (GN-VQ) beat `lloyd_wopa_area` at equal size?

## Fixed setup

- **Scenes and checkpoints:** MipNeRF360 garden and bicycle, the training-#2 checkpoints used by
  runs 1-5 (MCMC, 1,000,000 Gaussians, data factor 4, `mcmc.sh` settings, LPIPS VGG). Every row
  records the checkpoint sha1.
- **Views:** train views = `simple_trainer`'s train split, test views = its val split
  (`test_every = 8`), with the same cameras and intrinsics as its eval.
- **Sort and codebook size:** seed-0 PLAS order (the cached run-2 order), K = 65,536 centroids,
  k-means seed 0.
- **The three configs** (the run-3 names in brackets):

  | E0 name | Clustering | Run-3 config |
  |---|---|---|
  | `upstream_l1` | TorchPQ manhattan (L1 assignment, mean update), the library default before #1063 | `manhattan_log` |
  | `plain_l2` | unweighted Lloyd (L2 assignment, mean update) = library `weighted_kmeans` without weights | `lloyd_w1` |
  | `lloyd_wopa_area` | Lloyd with weights `sigmoid(opacity) * exp(sum of the two largest log-scales)` | `lloyd_wopa_area` |

  The float centroids and labels come from the run-3 clustering cache for that checkpoint, sort and
  seed when it is restored and its key matches. Otherwise they are recomputed with the same code and
  seed; each row records which.
- **Quantization and files:** the unchanged `PngCompression` path: 6-bit codebook with one scalar
  min/max, uint16 labels, both inside `shN.npz`, other parameters as PNG. The codebook is fed to the
  library writer; the clustering is the only thing that differs between configs.

## The GN metric

Each rendered pixel p of view v (channel ch) is `I_p = sum_i w_ip * col_i,ch`. Here `w_ip` is splat
i's alpha-blending weight at p, `col_i,ch = max(SH_i,ch(d_iv) + 0.5, 0)`, and
`d_iv = normalize(mean_i - campos_v)`, as in gsplat. Linearizing in the 15 shN coefficients of one
channel (SH bands 1-3, `y(d)` = the 15 basis values), and dropping cross-splat terms and the clamp:

- `M_i = sum_v s_iv * y(d_iv) y(d_iv)^T` (15 x 15, the same for all three channels), with
  `s_iv = sum_p w_ip^2` over the pixels of view v.

**Estimating `s_iv`:** render zero features `[N, 17]` with `sh_degree=None`, background 0, and the
eval's rasterize settings (`rasterize_mode`, `near_plane`, `far_plane`, `packed`, camera model).
Backpropagate a pixel gradient that is independent Rademacher +-1 per pixel on channels 0-15 and 1
on channel 16. Channel 16's gradient is `f_iv = sum_p w_ip`. The mean of the squared gradients of
channels 0-15 is a 16-probe Hutchinson estimate of `s_iv`. Probe noise comes from a fixed seed (0).

Accumulated per splat over train views, only where the splat is visible (radius > 0):

- `M_i`: upper triangle, fp32, chunked over visible splats.
- `F_i = sum_v f_iv`.
- **C3DGS-style weight:** `max over k = 1..15 of (1/V) sum_v |f_iv * y_k(d_iv)|` (V = number of train
  views; invisible views contribute 0).
- **Clamp fraction:** the fraction of visible (splat, view, channel) triples whose full degree-3 SH
  evaluation plus 0.5 is below 0. This is logged only; the metric does not mask them.

17 channels is a compiled channel count in this gsplat build (`GSPLAT_NUM_CHANNELS` default list).

## G0 (judged in E0 by the notebook, from the result rows)

For each scene and config c, with `Delta_i = c_i - q(label_i)`: the splat's original shN minus its
**dequantized** centroid, as the unchanged decoder returns it.

- **Predicted:** `P_c = sum_i sum_rgb Delta_i^T M_i Delta_i / (3 * total train pixels)`.
- **Measured:** `D_c = mean over pixels and the 3 channels of (I_q - I_orig)^2`, on train views
  (`D_c^train`) and on test views (`D_c^test`). `I_q` is the render with **only shN** replaced by its
  decoded version; every other parameter is the uncompressed original. Both images come from the
  eval's render call and are clamped to [0, 1] as the eval does.

**G0 passes** when, on garden **and** bicycle:

1. the three configs sorted by `P_c` come out in the same order as sorted by `D_c^train`, and in the
   same order as sorted by `D_c^test` (ascending; exact float ties broken by the table order above);
   **and**
2. `0.5 <= P_c / D_c^train <= 2` for all three configs.

Reported alongside, not part of the rule: the same comparisons on unclamped renders,
`P_c / D_c^test`, and GT PSNR / SSIM / LPIPS for each config, both for the full compressed pipeline and
with only shN swapped.

### Validity checks (G0 is judged only if all hold; otherwise it is reported as invalid, not failed)

- **SH basis:** `bench/gn/sh_basis.py` against gsplat's CUDA `spherical_harmonics` on random directions
  and coefficients: max abs error < 1e-5.
- **Toy exactness:** a toy scene with at most 256 splats and a small image. Exact `s_i = sum_p w_ip^2`
  comes from an identity-feature render; the Hutchinson estimate uses 64 probes (four 16-probe
  renders). It must be within 5% relative. That is judged on the sum over splats: at 64 probes a
  single splat's estimate has a relative standard deviation of up to sqrt(2/64) = 18%, and `P_c` is a
  sum over splats. Per-splat errors are reported. Channel 16 must equal the identity render's
  `sum_p w_ip` to 1e-4 relative.
- **Render parity:** the direct `rasterization` call that the GN pass uses gives the same image as the
  runner's eval render for a train view (max abs difference <= 1e-6).
- **Reproduction:** if the run-3 `lloyd_wopa_area` seed-0 row exists, the E0 full-pipeline row for that
  config has the same PSNR (|difference| <= 1e-6 dB) and the same raw bytes. (TorchPQ reproduces only to
  about 0.002 dB across sessions, so `upstream_l1` is reported against run 3, not checked.)

## Exploratory in E0 (no decision)

a. **Spectrum:** per-splat `eigvalsh(M_i)`: participation ratio `(sum lambda)^2 / sum lambda^2`, and the
   top-1 and top-3 energy fractions. Histograms and CSV, unweighted and weighted by `tr(M_i)`, over
   splats with `tr(M_i) > 0`.
b. **Spearman rank correlations** (average ranks for ties) between `tr(M_i)`, the `opacity_area`
   weight (the bench function `tilequant_run3.cluster_weights`), `F_i` and the C3DGS-style weight. They
   are computed over all splats and over splats with `tr(M_i) > 0`.
c. **Predictivity:** the G0 quantities above, plus GT metrics.
d. **GN refine**, warm-started from the `lloyd_wopa_area` seed-0 float codebook and labels, K = 65,536.
   Three iterations of:
   - **Shortlist:** the top 64 centroids by L2 distance (chunked). The "wopa-weighted" L2 of the plan
     scales all of a splat's distances by the same weight, so its ranking is plain L2.
   - **Rerank:** exact Mahalanobis cost `sum_rgb (x_i - q)^T M_i (x_i - q)` over the shortlist **plus the
     splat's current centroid**, so that an assignment step never increases the objective. Splats
     with `tr(M_i) = 0` take their L2-nearest centroid.
   - **Update per channel:** `q = (sum M + eps * tr(sum M) / 15 * I)^-1 sum M c`, with eps = 1e-4 and
     sums over a cluster's splats, solved in float64. A cluster with `tr(sum M) = 0` keeps its previous
     centroid.

   Then the unchanged `PngCompression` quantization and file write. Reported:
   - exact bytes per file, with `shN.npz` split into its centroid and label members (upstream stores
     the labels inside `shN.npz`, not as a PNG);
   - test PSNR / SSIM / LPIPS, `P`, `D^train` and `D^test`;
   - the GN objective per iteration;
   - shortlist recall against exhaustive Mahalanobis search, at each iteration, on 50,000 random
     splats with `tr(M_i) > 0` (the fraction whose exhaustive argmin is in their top-64 L2 shortlist).

   `M` comes from the train views, so train-view numbers are in-sample and test views are
   out-of-sample.

## G1 (judged in E1, not in E0)

GN-VQ against `lloyd_wopa_area`, at equal total bytes (raw bytes of the compressed directory within
+-0.5% of `lloyd_wopa_area` at the same seed): at least +0.05 dB mean test PSNR over 3 k-means seeds,
no seed with a negative PSNR difference, on both scenes. The exact GN-VQ variant and its size-matching
procedure are fixed in writing before the E1 run.

## Amendment 1 (2026-09-19, during implementation, before any E0 result)

Only the toy exactness check changes. G0, the other validity checks and everything above stay as
written.

**Why:** on a CPU copy of the renderer (`bench/gn/toy_render.py`), the toy layout I first wrote put
the 64-probe summed estimate 5% or more off the exact sum in 9.9% of probe draws (99 of 1,000;
`bench/gn/toy_noise.json`). In that layout, splats of very different size and opacity cluster in the
middle of the image, so a few large splats dominate the sum and share probes. A validity check should
catch implementation errors, not probe noise.

**Changes:**

- **Toy scene** (`gn_metric.toy_scene`): 256 splats of similar size and opacity, spread uniformly over
  a 128 x 96 view at depth 3 +- 0.3. With the scene the CUDA check uses (seed 0), 86.8% of covered
  pixels still blend two or more splats. Over 1,000 simulated probe draws the summed estimate is off
  by 1.2% on average, 3.7% at the 99th percentile and 4.95% at most; no draw reaches 5%
  (`bench/gn/toy_noise.json`, from `bench/gn/toy_noise.py`). I chose the layout from these CPU
  simulations only, before any CUDA run.
- **Unchanged:** the pre-registered test itself, the summed 64-probe estimate within 5% of the exact
  sum.
- **Added, stricter:** a deterministic check. Per splat, the gradient-based estimate must equal the
  Hutchinson formula `mean_c (sum_p w_pi r_pc)^2`, evaluated with the identity-render weights and the
  same probe images, to 1e-4 relative. This tests the gradient plumbing exactly, independent of probe
  noise. (Splats covering less than 1e-3 of the largest footprint are excluded from the per-splat
  relative errors.)

## Amendment 2 (2026-09-19, before any E0 result and before the code change it describes)

This replaces the G0 rule and exploratory item d above. The G0 validity checks, Amendment 1 and G1 are
unchanged.

**Why:** a strict ranking of 3 configs at one K can flip on near-ties. The quantities differ little:
run 3's bicycle `lloyd_wopa_area` gain over the baseline was +0.030 dB mean over 3 k-means seeds and
+0.027 dB at seed 0, and `lloyd_w1` was -0.023 dB at seed 0 (FINDINGS section 4). One flipped near-tie
would decide G0 on noise. So G0 now uses more codebooks and exempts measured ties.

### Codebooks (per scene, k-means seed 0)

The three configs (`upstream_l1` = TorchPQ manhattan, `plain_l2` = `lloyd_w1`, `lloyd_wopa_area`),
each at K in {4096, 16384, 65536}, give 9 codebooks per scene. K = 65,536 is the run-3 default and
reuses the run-3 caches as before. K = 4,096 and 16,384 are clustered with the same code and seed.
Writing, measuring and the definitions of `P`, `D^train` and `D^test` are unchanged.

### G0 rule (replaces the rule above)

- **Ratio:** `0.5 <= P / D^train <= 2`, with the clamped measurement, for all 9 codebooks of each scene.
- **Ranking, checked only within each K:** there are 3 config pairs per K, each checked on train
  views and on test views, for both scenes: 2 x 3 x 3 x 2 = 36 pair checks.
  - A pair (a, b) is a **tie** on a view set if `|D_a - D_b| / min(D_a, D_b) < 0.05` (measured,
    clamped). Ties are exempt.
  - A non-tied pair **agrees** if `P_a < P_b` exactly when `D_a < D_b`. Equal `P` does not agree.
- **Verdict**, in this order:
  - `incomplete` if a row is missing;
  - `invalid` if a validity check failed;
  - `fail` if the ratio rule fails or any non-tied pair disagrees;
  - `inconclusive` if every non-tied pair agrees but there are fewer than 6 non-tied pairs in total;
  - otherwise `pass`.
- **Reported, not part of the rule:** the same computation on unclamped renders, and `P / D^test`.
- **Reproduction check:** unchanged; it uses the `lloyd_wopa_area` row at K = 65,536.

### Exploratory item d (replaces the shortlist GN refine)

- **Exact Mahalanobis assignment.** `M_i` is shared by the three channels, so
  `d(i, k) = sum_ch (c_i^ch - q_k^ch)^T M_i (c_i^ch - q_k^ch) = const_i + u_i . v_k`, with 165-dim
  vectors:
  - `u_i = [-2 M_i c_i^R, -2 M_i c_i^G, -2 M_i c_i^B, triu(M_i) with off-diagonals x2]`;
  - `v_k = [q_k^R, q_k^G, q_k^B, triu(sum_ch q_k^ch q_k^ch^T)]`.

  The argmin over k is one chunked fp32 matrix product over splats (no fp16, no TF32), in gsplat's shN
  `[N, 15, 3]` layout. Coordinates are shifted by the codebook mean, which leaves the distances
  unchanged. A splat keeps its current centroid unless the new one is strictly closer by the direct
  formula, and splats with `tr(M_i) = 0` take their L2-nearest centroid.
- **Implementation checks:** a CPU test (N = 2,000, K = 256, random data including rank-deficient
  `M_i`) compares the achieved minimum distances against brute force, allowing ties. On the GPU, the
  job compares lifted against direct (float64) minimum distances on 10,000 real splats with
  `tr(M_i) > 0`: within 1e-4 relative, or the job stops before the refine. The G0 rows are written
  before this step.
- **Diagnostic:** at every assignment step, the share of exact argmins inside the plain-L2 top-64
  shortlist, over all splats and over splats with `tr(M_i) > 0`.
- **Two refine variants.** Both warm-start from the `lloyd_wopa_area` K = 65,536 seed-0 codebook and
  labels, run 3 iterations of assignment then update, and use `mu = 1e-4 * tr(sum M) / 15` per cluster:
  - (a) **ridge to zero:** `q = (sum M + mu I)^-1 sum M c`;
  - (b) **proximal:** `q = (sum M + mu I)^-1 (sum M c + mu q_old)`.

  Both are solved in float64 per channel. A cluster with `tr(sum M) = 0` keeps its centroid.
- **Logged for each variant:** the GN objective on unquantized centroids after every assignment and
  every update step, asserted non-increasing for (b) to 1e-6 relative; the objective after
  `PngCompression`'s centroid quantization (= `P` of its row); bytes, total and per `shN.npz` member;
  and train and test PSNR / SSIM / LPIPS. Both variants are extra rows of the predictivity table
  (`gn_refine_ridge`, `gn_refine_prox`) and are **excluded from G0**.

### Also logged (exploratory)

- Per scene and view set, the per-channel fraction of pixels where the original eval render is below
  0 or above 1 before clamping.
- Train-view PSNR / SSIM / LPIPS for every row, computed the way `Runner.eval` does on the test views.

## Amendment 3 (2026-09-19, before any E0 result and before the code change it describes)

This replaces the G0 verdict of Amendment 2, adds one validity check, and changes three checks of
exploratory item d. The ranking itself (pairs, ties, agreement), the other validity checks, Amendment 1
and G1 are unchanged. Amendments 1 and 2 stay as written above.

**Why:** the GN model is block-diagonal: `M_i` holds only splat i's own terms, and the cross-splat terms
are dropped. Neighbouring splats that share a centroid have correlated residuals, so where they overlap
the cross terms push the measured error above the predicted one, by up to the effective overlap (the
number of splats blending at a pixel). This is strongest at K = 4,096, where the most neighbours share
each centroid. The predicted/measured ratio therefore measures calibration, not ranking ability, and
G0 asks about ranking.

### G0 verdict (replaces the verdict of Amendment 2)

- **Ranking only.** The pair checks are those of Amendment 2: within each K, the 3 config pairs on train
  and test views of both scenes (36 pair checks); a pair is a tie if its clamped measured errors differ
  by less than 5% relative, and ties are exempt; a non-tied pair agrees if `P_a < P_b` exactly when
  `D_a < D_b`, and equal `P` does not agree (it counts as misordered).
- **Verdict**, in this order:
  - `incomplete` if a row is missing;
  - `invalid` if a validity check failed;
  - `fail` if any non-tied pair is misordered;
  - otherwise `inconclusive` if there are fewer than 6 non-tied pairs;
  - otherwise `pass`.
- **Reported, not part of the verdict,** for all 9 codebooks of each scene:
  - `P / D^train`, clamped and unclamped, each flagged **calibrated** when it is within 0.5-2x
    (inclusive); also `P / D^test`, clamped and unclamped, without a flag, because `P` is a train-view
    quantity;
  - `D^train_unclamped / P - 1`, the **cross/diagonal term ratio**;
  - the ranking on unclamped measurements, as in Amendment 2.
- **Degenerate cases** (none expected with real data):
  - an empty validity dict counts as `invalid`: the selftest results were never recorded;
  - a pair with `min(D) = 0` is a tie only if both are 0, because the relative difference is undefined;
    a pair with one zero is non-tied and judged like any other;
  - `D^train = 0` gives a ratio of +inf when `P > 0` (undefined when `P = 0` too), which is not
    calibrated; the cross/diagonal ratio is +inf when `P = 0 < D`, undefined when both are 0. Neither
    affects the verdict.
- **If G0 is inconclusive,** it is re-judged in E1 over the non-GN rungs only: upstream L1
  (`upstream_l1`), `lloyd_w1` (`plain_l2`), `lloyd_wopa_area` and a rung with C3DGS-style weights, with
  the same rule applied to all pairs of those rungs. E1's rungs and K values are written down before the
  E1 run, together with G1's variant.

### Added validity check: end-to-end exactness

- **Toy scene:** 48 splats, one per 16 x 16 pixel cell of an 8 x 6 grid over the 128 x 96 toy view, at
  depth about 3. They are small enough that no pixel receives weight from two splats (checked on the identity
  render), and their colours keep `SH + 0.5` in (0, 1) at every splat and view, for the original and the
  perturbed coefficients. So every rendered value is in [0, 1): covered pixels in (0, 1), uncovered
  pixels exactly 0 in both renders. Two views (the toy camera and a slightly translated one). The scene is
  drawn with a CPU random generator and then moved to the device, so the CPU test and the CUDA check use
  the same scene.
- **Prediction:** exact `s_iv = sum_p w_ip^2` from the identity-feature render (as in the toy check of
  Amendment 1), accumulated into `M_i` by the GN pass's accumulator; `P` from `predicted_dmse`.
- **Measurement:** shN plus a random perturbation, uniform with amplitude 0.1 per coefficient (fixed seed);
  `D` from `measure_dmse` on the SH render (gsplat's `rasterization` with `sh_degree=3` in the notebook).
- **Pass:** `|P - D_unclamped| <= 1e-4 * D_unclamped`, and the preconditions above hold.
- **Reported, not asserted:** an overlapping variant (the same splats with 5x larger scales, so neighbours
  blend) with the same perturbation: its `P / D_unclamped` and cross/diagonal ratio. Also the same
  overlapping scene with one perturbation shared by all splats, the fully correlated case of the "Why"
  above.
- It runs in the notebook's smoke-test cell with the SH and toy checks, and it is a G0 validity check. If
  it fails, the notebook stops before the scene jobs. A CPU test runs it on the brute-force CPU renderer.

### Exploratory item d: changed checks

- **Lifted check on real splats (replaces "within 1e-4 relative" of Amendment 2).**
  - Sample: 10,000 random splats of the scene (seed 0). The criterion is evaluated over the sampled
    splats with `tr(M_i) > 0`.
  - Per splat: `d_min_i` = the exhaustive float64 direct minimum; `excess_i` = the direct distance at the
    lifted fp32 argmin minus `d_min_i`; `m` = the codebook mean that the fp32 shift already uses;
    `scale_i = |c_i - m|^2_{M_i} + tr(M_i) * max_k |q_k - m|^2` (the first term summed over the three
    channels, the second over all 45 coordinates).
  - **Pass** needs both `sum excess / sum d_min <= 1e-4` and `excess_i <= 1e-4 * scale_i` for every
    evaluated splat.
  - **Why:** a criterion relative to `d_min_i` fails on fp32 rounding at near-ties where `d_min_i` is
    close to 0, which rank-deficient `M_i` produce: centroids that differ from `c_i` only in the null space
    of `M_i` are all at distance 0 or nearly so. `scale_i` bounds the magnitudes that enter the fp32
    product, so the per-splat test measures rounding on the scale where it arises. The aggregate test
    bounds the effect on the objective.
  - Logged: the worst per-splat `excess_i / scale_i`, the number of splats with
    `d_min_i < 1e-3 * scale_i`, and the number of `tr(M_i) = 0` splats in the sample.
  - The record carries a criterion version. On resume, a record with another version is re-run.
  - If the check fails, only the refines are skipped. The job goes on (the G0 rows are already written),
    and so does the notebook, to G0 and the bundle.
- **Proximal refine (replaces "asserted non-increasing for (b)").**
  - The logged objective is the per-splat direct-formula distances, summed in float64 (divided by
    `3 * total train pixels`, as `P`).
  - If it rises by more than 1e-6 relative at any step, the rise is logged and the proximal variant's rows
    are marked invalid. The variant still runs its 3 iterations and its row is written with the flag; the
    remaining rows and the bundle follow.
- **Clusters with `tr(sum M) = 0`** (empty, or all members unseen) keep `q_old` in both variants.
- **Still stopping the run early:** the SH, toy and render-parity checks, and now the end-to-end check.

## Amendment 4 (2026-09-20, before any E0 result and before the code change it describes)

A correction of the toy check's input (Amendment 1), the same fix for the end-to-end check's input
(Amendment 3), end-to-end preconditions read from gsplat's own render, and one report-only
diagnostic. No pre-registered test, threshold or verdict changes. Amendments 1-3 stay as written above.
Nothing has run on a GPU.

**Why:**

- `gn_metric.toy_scene` drew its random numbers with `torch.Generator(device=device)`. On CUDA that is
  a different generator from the CPU one, so the CUDA toy check would have rendered a different draw of
  the layout than the scene `bench/gn/toy_noise.py` simulated on the CPU. Amendment 1 says the
  simulated scene is the scene the CUDA check uses; the code did not match it.
- Drawing on the CPU and moving to the GPU is not enough. A fresh draw cannot be reproduced bitwise
  across machines: torch's CPU `randn` (float32, 16 or more values) takes a different code path per
  dispatched CPU capability (an AVX2 SIMD approximation of log/sin/cos under AVX2 dispatch, scalar
  libm calls under DEFAULT or AVX512 dispatch, and libm differs between platforms). On the machine
  that ran the simulation, the same torch and seed with DEFAULT instead of AVX2 dispatch change 5,037
  of the toy scene's 15,104 values in their last bits (max abs difference 1.76e-6), and its hash with
  them. The end-to-end scene (Amendment 3, "drawn with a CPU random generator") has the same problem.
  Kaggle's CPU and torch build are not known in advance.

**Fix: committed scene fixtures.**

- `gn_metric.toy_scene` now draws with the CPU generator and the same seed, then moves the tensors to
  the device, as `e2e_scene` does.
- The scenes the checks use are committed as tensors (float32, little-endian `.npz`), each with a
  metadata file recording the hash, the CPU capability (`torch.backends.cpu.get_cpu_capability()`),
  the torch version and the platform it was drawn under:
  - `bench/gn/fixtures/toy_scene_seed0.npz`: `toy_scene(256, seed=0)`, drawn on the CPU of the machine
    that ran the simulation (AVX2 dispatch, its default; torch 2.11.0+cpu, Windows).
  - `bench/gn/fixtures/e2e_scene_seed0.npz`: the 48 splats of `e2e_scene(seed=0)` and the uniform
    +-0.1 shN perturbation of the end-to-end check, drawn the same way. The overlapping variants are
    derived from it as before (scales x5; the shared perturbation is the first splat's).
- **Scene hash:** SHA-256 over the tensors in sorted key order; for each tensor, the bytes of
  `"<key>:<shape>:float32-le;"` (shape as a Python tuple) followed by its values as float32
  little-endian.
  - toy scene: `1bb442ee09b6d8417384f5aad10e019a3ebab15458141ef685c873d45f06e441`
  - end-to-end scene and perturbation:
    `103c99e07bf582e8def6068efa103994041da1fdda4d9ca91523b178177ac757`
- **Provenance of the toy fixture.** Re-derived with `gn_metric.py` from commit `c69ba388`, the commit of
  `toy_noise.py` and `toy_noise.json` (the probe simulation was not re-run): it gives the same hash as
  the fixture. The two scene-only fields of `toy_noise.json` (blending fraction and visible splats)
  reproduce exactly from it. They reproduce from the DEFAULT-dispatch draw as well, so they cannot
  pin the dispatch; the simulation ran with the machine's default dispatch (AVX2), and no override was
  recorded.
- **The CUDA checks load the fixtures and assert the hashes before rendering,** then move the tensors to
  the GPU. A mismatch stops the whole run.
- **CPU provenance test:** re-draws both scenes. It requires a bitwise match when the fixture's CPU
  capability and torch version both match the machine, and otherwise a max abs difference of at most
  1e-5, reporting the difference in capability.
- **Unchanged:** the toy layout, the probe count (64), the 5% rule and the per-splat plumbing and
  all-ones channel checks (1e-4); the end-to-end tolerance (1e-4 relative) and its perturbation.

**End-to-end preconditions, read from gsplat's own render.** Before the exactness is judged, the check
verifies on the renders it compares:

- no pixel gets nonzero weight from two splats in the identity render;
- `SH + 0.5 > 0`: each splat's rendered colour, recovered as its SH-render pixel value divided by its
  identity-render weight at its strongest pixel, which only it covers, is `max(SH + 0.5, 0)` as gsplat
  computed it. It must lie in (0, 1), the range Amendment 3 states;
- every rendered value at a covered pixel is in (0, 1), and every uncovered pixel is exactly 0 (the
  background), so clamping to [0, 1] changes nothing.

If a precondition fails, the run stops with a message that the exactness claim does not apply to the
scene. That is not reported as a mismatch between prediction and measurement.

**Report-only diagnostic, outside every verdict.** In the toy check, from the exact identity-render
weights `W` (splats x pixels, per view) and before the check is judged: the exact relative standard
deviation of the probe estimate of `S = sum w^2`,

`sigma_rel = sqrt( sum_views 2 (||W W^T||_F^2 - sum_p (sum_i w_ip^2)^2) / n_probes ) / S`

(the variance of a Rademacher quadratic form), and the implied false-fail probability of the 5% rule
under a normal approximation, `erfc(0.05 / (sqrt(2) sigma_rel))`. Both are logged and stored. They do
not enter the toy check, G0 or any other verdict. A CPU test checks the formula against Monte Carlo on
a small `W`.

## Amendment 5 (2026-09-20, before any E1 code; E0 has finished and G0 passed)

E0 is closed: G0 passed, and its numbers are in `kaggle/FINDINGS.md` section 8 from the committed
bundle `kaggle/gn_e0/gn/`. This amendment fixes E1 before any E1 code exists: the GN-VQ variant that
G1 judges, the size-matching procedure that G1's last sentence delegates, the secondary comparisons,
the exploratory rows and what every row logs. **G1's threshold and wording stay exactly as written
above.** G0, the validity checks and Amendments 1-4 are unchanged.

### The codec's shN centroid quantizer, which E1's clip depends on

Read from `gsplat/compression/png_compression.py` (`_compress_kmeans` / `_decompress_kmeans`), the
unchanged path E0 and E1 both write through:

- **one global scalar min/max over the whole `[K, 45]` codebook**, not per dimension:
  `mins = min(centroids) + 1e-6`, `maxs = max(centroids)`;
- **6 bits**, so 64 levels: `round((c - mins) / (maxs - mins) * 63)`, stored as uint8 column-major
  inside `shN.npz`; the step is `(maxs - mins) / 63`;
- dequantization is `c' = q / 63 * (maxs - mins) + mins`.

So one extreme centroid coordinate coarsens the step for all `K * 45` coordinates at once. That is the
mechanism FINDINGS section 8 records as a hypothesis for the E0 refines' loss, and the clip below is
its test.

### a. GN-VQ: the variant G1 judges

Per scene (garden, bicycle), at K = 65,536:

1. **Warm start:** the `lloyd_wopa_area` codebook and labels at K = 65,536, k-means seeds 0, 1 and 2,
   from the run-3 clustering caches. A seed whose cache is missing or whose key does not match is
   reclustered with the same code and seed, and every row records which source it used.
2. **Exact Mahalanobis Lloyd,** iterating:
   - **assignment:** the lifted fp32 assignment of Amendment 2, with its guard (a splat keeps its
     current centroid unless the new one is strictly closer by the direct float64 formula; splats with
     `tr(M_i) = 0` take their L2-nearest centroid);
   - **update:** ridge to zero, `q = (sum M + mu I)^-1 sum M c` with
     `mu = 1e-4 * tr(sum M_k) / 15` per cluster, solved in float64 per channel. A cluster with
     `tr(sum M_k) = 0` keeps `q_old`.
   - **clip, after every update:** every centroid coordinate is clipped to the warm-start codebook's
     range, in the form the codec's quantizer uses, which by the section above is the single global
     interval `[min(C_0), max(C_0)]` of the warm-start codebook `C_0`. A clipped update is kept for a
     cluster **only if it lowers that cluster's own objective** (the sum of the direct Mahalanobis
     distances of its members); otherwise that cluster keeps `q_old`. So the objective cannot rise,
     and the codebook's range cannot grow beyond the warm start's, which keeps the quantizer step no
     coarser than the warm start's.
3. **Stop** when an iteration lowers the objective by less than 1e-3 relative, or after 10 iterations,
   whichever comes first.
4. **Quantize** the centroids with the codec's own quantizer (above), then run **one final exact
   assignment** against the dequantized codebook, with the same guard.
5. **Write** with the unchanged library writer, and assert that re-quantizing the written codebook
   gives the same codes as step 4 used.

### b. Size matching for G1

This is the size-matching procedure that G1's last sentence leaves to be fixed in writing, and it
**replaces the lower bound of G1's parenthetical**. Bytes means the total compressed size as G1 defines
it: the raw bytes of the compressed directory (`size_bytes`). Per scene and seed, GN-VQ against
`lloyd_wopa_area` at the same seed:

- GN-VQ **at most 0.5% larger**: compare test PSNR directly. Being smaller earns no credit.
- GN-VQ **more than 0.5% larger**: that seed counts as **negative**.

**Why the lower bound goes:** a row that is both smaller and better dominates `lloyd_wopa_area`, so
allowing it cannot manufacture a PSNR win; the win has to come from PSNR at no byte cost. Keeping the
bound two-sided would instead score a dominating row as a failure, and E0's refines already came out
1.2-4.4% smaller than `lloyd_wopa_area` (FINDINGS section 8), so this is the likely case, not a corner
one.

**Per-seed dominance flag, reported and never part of any verdict:** GN-VQ bytes <= `lloyd_wopa_area`
bytes **and** GN-VQ test PSNR >= `lloyd_wopa_area` test PSNR, at the same scene and seed.

### c. G1 threshold: unchanged

As written above: at least +0.05 dB mean test PSNR over the 3 k-means seeds, no seed with a negative
PSNR difference, on both scenes. Nothing in this amendment changes that sentence.

### d. Secondary comparisons: reported, not gating

- GN-VQ against **`tr(M)`-weighted Lloyd**, and GN-VQ against **C3DGS-style-weighted Lloyd**: same K,
  same seeds, same size rule as in b. Both weights are the ones E0 correlated against `tr(M)`
  (`gn_spearman_<scene>.csv`); the Lloyd code, the writer and the measurement are unchanged.
- **Rate-distortion curves** for GN-VQ and `lloyd_wopa_area` over K in {4,096, 16,384, 65,536}, seed 0,
  both scenes, with **BD-rate** between the two curves. This exists so that a seed which trades PSNR
  for bytes shows up as a rate-distortion result, not only as a negative G1 seed.

Neither can pass or fail G1.

### e. Exploratory rows: seed 0 only, not judged

- GN-VQ **without the clip** of step a.2.
- GN-VQ **without the final quantized assignment** of step a.4.

### Logged for every E1 row

- predicted `P` and measured `D` on train and test views, clamped and unclamped, as in E0;
- the quantizer's **range and step** actually used by that row's write (`mins`, `maxs`,
  `(maxs - mins) / 63`);
- the **fraction of centroid coordinates outside the warm-start range** before clipping;
- the **objective before and after quantization**, and the objective per iteration with the number of
  clusters whose clipped update was rejected;
- bytes, total and per `shN.npz` member, and test PSNR / SSIM / LPIPS plus train PSNR. Train-view SSIM
  and LPIPS are dropped: no rule uses them.

## Amendment 6 (2026-09-21, before any E1 run and before the code change it describes)

Two exploratory rows are added to E1. Nothing else changes: G1's threshold and wording, the GN-VQ
variant of Amendment 5 a, the size matching of Amendment 5 b, the secondary comparisons of
Amendment 5 d and the exploratory rows of Amendment 5 e all stay exactly as written above. G0, the
validity checks and Amendments 1-4 are unchanged. E1 has not run.

### The rows

Two more runs of the GN-VQ variant defined in Amendment 5 a, differing from it in one number only,
the ridge `eps` of the per-cluster update `mu = eps * tr(sum M_k) / 15`:

- **`gn_vq_eps1e3`**: `eps` = 1e-3;
- **`gn_vq_eps1e2`**: `eps` = 1e-2.

The pre-registered GN-VQ of Amendment 5 a keeps `eps` = 1e-4, the value E0's refines used.

Both rows are at **k-means seed 0 and K = 65,536, on both scenes** (garden and bicycle). Warm start,
assignment, clip, acceptance rule, stopping rule, final quantization, final assignment, writer and
measurement are identical to Amendment 5 a in every other respect.

**They are exploratory and not judged.** They are not part of G1 (Amendment 5 c), not part of either
secondary comparison (Amendment 5 d), and not part of the rate-distortion curves or the BD-rate. They
join the exploratory rows of Amendment 5 e: reported only. G1 remains GN-VQ (`eps` = 1e-4) against
`lloyd_wopa_area` at K = 65,536 over seeds 0-2, and nothing here can pass or fail it.

E1 therefore has 21 rows per scene instead of 19.

### Why the ridge, and why these two values

The ridge is the knob for two risks at once, and E0 measured a symptom of each.

**Overfitting to train-view directions.** `M_i` is accumulated over the train views, so a direction of
shN that no train view constrains is a direction the update is free to move in. Larger `mu` pulls
those directions toward 0 instead. E0 saw the weighting advantage shrink out of sample: on bicycle at
K = 65,536, the measured shN-only dMSE gap between `plain_l2` and `lloyd_wopa_area` was **34.51% on
train views and 23.16% on test views** (`kaggle/gn_e0/gn/gn_results_bicycle.csv`:
`measured_train_clamped` 1.3701e-4 vs 1.0186e-4, `measured_test_clamped` 1.5018e-4 vs 1.2195e-4). A
codebook fitted harder on train-view `M` is not guaranteed to keep its advantage on test views, and
test PSNR is what G1 judges.

**Centroid extrapolation widening the quantizer's global range.** As recorded under Amendment 5, the
codec quantizes the whole `[K, 45]` shN codebook with **one global scalar min/max at 6 bits**, so a
single extreme coordinate coarsens the step for every coordinate. A weakly constrained cluster is
exactly where an update can throw a coordinate far out. Amendment 5 a's clip is one answer to this;
the ridge is the other, and it acts before the clip rather than after, so the two are worth
separating.

1e-3 and 1e-2 are one and two orders of magnitude above the pre-registered 1e-4, which is the range
over which `mu` goes from negligible against a typical cluster's `tr(sum M_k) / 15` to comparable
with it. No result is claimed for them, and no threshold is attached.

### Also logged

For these two rows **and for the pre-registered GN-VQ row**: the **final codebook's own** quantizer
min, max and step - the range the codec's quantizer actually uses when that row is written - recorded
**alongside the warm-start codebook's** min, max and step, so the two can be read side by side
without recomputing either. This is a logging addition only; Amendment 5's "Logged for every E1 row"
list is otherwise unchanged, and nothing reads these fields in a verdict.

## Amendment 7 (2026-09-21, after E1's results and before any E2 code)

E1 has run and its bundle is committed unchanged in `kaggle/gn_e1/gn1/`; its numbers are in
`kaggle/FINDINGS.md` section 9. This amendment records G1's outcome, states the deviation the project
takes because of it, and fixes E2 - its variant, scenes, configs and two verdicts - before any E2 code
exists. G0, G1, the validity checks and Amendments 1-6 are unchanged.

### a. G1 failed as pre-registered

G1 (as originally written, with the size matching of Amendment 5 b) **failed on both scenes, on the size
rule, on all six seeds** (`gn1_g1.json`, verdict `fail`). At K = 65,536 every GN-VQ seed was more than
0.5% larger than `lloyd_wopa_area` at the same seed: +2.37% on garden, +0.98% to +1.01% on bicycle.
Under Amendment 5 b each such seed counts as negative whatever its PSNR, so every seed is negative. The
test PSNR differences were positive on every seed (+0.195 to +0.201 dB garden, +0.087 to +0.091 dB
bicycle) and the means cleared +0.05 dB, but that does not change the verdict.

**G1 is not amended.** Its wording, threshold and size rule stay as written, and its verdict stays
`fail`.

### b. The deviation, stated as one

G1 was the gate for GN-VQ. With G1 failed, the pre-registered plan gives no licence to continue.
**The project continues anyway, and this is a deviation from that plan, decided after E1's results
were known.** It rests on the evidence of the rate-distortion secondary that Amendment 5 d
pre-registered for exactly this case ("so that a seed which trades PSNR for bytes shows up as a
rate-distortion result, not only as a negative G1 seed"): at seed 0, bicycle's BD-rate of GN-VQ against
`lloyd_wopa_area` was -9.84%, and on garden every GN-VQ point was above every `lloyd_wopa_area` point in
PSNR, so no BD-rate exists there and the whole GN-VQ curve lies above the baseline's (FINDINGS section
9).

That evidence is weaker than a gate: it is one seed, three points per curve, and two scenes that
GN-VQ was designed and tuned on. So from here on:

- **garden and bicycle are development scenes.** Everything learned on them, including this
  amendment's choice of variant, is development, and no verdict below counts them;
- **confirmation moves to held-out scenes** that played no part in designing or tuning GN-VQ.

### c. The E2 variant

**E1's GN-VQ (Amendment 5 a) with ridge `eps` = 1e-2 and `max_iters` = 20; everything else exactly as
in Amendment 5 a:** warm start from `lloyd_wopa_area` at the same K and k-means seed; the lifted exact
assignment with its guard; the ridge update `q = (sum M + mu I)^-1 sum M c` with
`mu = eps * tr(sum M_k) / 15` per cluster; the clip to the warm-start codebook's global range with
per-cluster acceptance; the stopping rule (relative drop below 1e-3, or `max_iters`); the codec's
quantizer, the final exact assignment against the dequantized codebook, and the unchanged library
writer with the re-quantization assertion.

Reasons, from E1's files:

- **eps = 1e-2 had the best development trade-off of E1's GN-VQ rows.** The ridge rows are single
  points at K = 65,536 and seed 0, not curves, so this is a comparison of points. Against the
  pre-registered eps = 1e-4 at the same seed, eps = 1e-2 was 1.77% smaller on garden at -0.0061 dB
  and 1.02% smaller on bicycle at +0.0033 dB, the smallest clipped GN-VQ row at K = 65,536 on both
  scenes; on
  bicycle it was also smaller than `lloyd_wopa_area` (-0.01%) at +0.0901 dB. On garden it was still
  +0.55% larger than `lloyd_wopa_area`. The un-clipped ablation was smaller still but gave up
  0.0987 / 0.0341 dB against the clipped variant, and it is not chosen.
- **K <= 16,384 hit the 10-iteration cap:** GN-VQ at K = 4,096 and 16,384 stopped on `max_iters` on
  both scenes, while every K = 65,536 row stopped on the relative-drop rule at iteration 9 or 10. E2's
  grid adds K = 1,024. The relative-drop rule is unchanged, so a curve point that converges earlier
  still stops earlier.
- Not measured: eps = 1e-2 below K = 65,536. E1 ran it only at K = 65,536.

Because this variant was chosen on garden and bicycle after seeing their results, it is judged only
on the held-out scenes.

### d. Scenes and inputs

**Gate set, 9 held-out scenes:** the 7 MipNeRF360 scenes of `mcmc.sh` other than garden and bicycle
(stump, bonsai, counter, kitchen, room, treehill, flowers) and the 2 Tanks & Temples scenes of
`mcmc_tt.sh` (train, truck).

**Development scenes, garden and bicycle:** they also run, queued after all 9 held-out scenes. Their
rows and comparisons are reported and **excluded from every verdict**.

Each scene uses the MCMC 1M checkpoint that runs 4-5 measured, and no other. The E2 job computes the
checkpoint's sha1 and refuses to run on a mismatch. The expected values are the `ckpt_sha1` of the
scene's rows in `kaggle/run5/tilequant/run5_results.csv`:

| Scene | Set | Dataset, data factor | Checkpoint sha1 |
|---|---|---|---|
| stump | held-out | MipNeRF360, 4 | `52715bdb81d53bf3793b4052e6ed656458d74fb3` |
| bonsai | held-out | MipNeRF360, 2 | `60868efab7cfd97dada0ea6badcb8a2700c7d7c8` |
| counter | held-out | MipNeRF360, 2 | `50464c36ef6e1b0c2da3012bc7c8b3feb1a410c2` |
| kitchen | held-out | MipNeRF360, 2 | `8e5e31d4a8d25f458ac55f95a72f442bde2c0f83` |
| room | held-out | MipNeRF360, 2 | `843339232b480503676f8cd4e7dd1cea9ad78749` |
| treehill | held-out | MipNeRF360, 4 | `66fcadcf3298034c06227e69e6381e5a539f6980` |
| flowers | held-out | MipNeRF360, 4 | `d0ea4a76881fb22b0c2848903cb0cce0001b06d5` |
| train | held-out | Tanks & Temples, 1 | `15394ef18333d9edd61facf46874238b45e84de7` |
| truck | held-out | Tanks & Temples, 1 | `4b9c9babe37cf16db99d286be8e6af805a776d6c` |
| garden | development | MipNeRF360, 4 | `e1ac1e31dde161dac584ff107198217b5e90e1db` |
| bicycle | development | MipNeRF360, 4 | `122a280de4da86448d1581e9fb27f90ae6f71b8c` |

Data factors are those of `mcmc.sh` and `mcmc_tt.sh`, as in runs 4-5; test views are the runner's
evaluation split, as in every earlier run. Each scene uses its cached seed-0 PLAS sort order (runs 1-2
for garden and bicycle, run 4 for the other MipNeRF360 scenes, run 5 for Tanks & Temples); a missing
order stops the run rather than being rebuilt. The GN metric `M` is computed from each scene's train
views with E0's code and probe seed 0; garden and bicycle may reuse E0's cache, whose key pins the
checkpoint, the render settings and the views.

### e. Configs

Per scene, each config at **K in {1,024, 4,096, 16,384, 65,536}, k-means seed 0 only**:

- `upstream_l1`: TorchPQ manhattan k-means, 100 iterations, the upstream default path (E0's config);
- `lloyd_wopa_area`: the library's weighted Lloyd with opacity x footprint-area weights (runs 3-5,
  E0, E1);
- `lloyd_trace`: the library's weighted Lloyd with `tr(M_i)` weights (E1's secondary);
- `gn_vq`: the variant of c, warm-started from `lloyd_wopa_area` at the same K;

plus one `uncompressed` row: 17 rows per scene. Every codebook is written with the unchanged library
writer and measured with the full compressed pipeline on the test views, as in E0 and E1.

A clustering at K = 65,536 may come from a run-3 cache (garden, bicycle) or a run-4 cache (the other
MipNeRF360 scenes) when its key, the checkpoint sha1 with the sort order, matches; otherwise it is
recomputed with the same code, and every row records its source. Run 5 found the library's Lloyd and
the benchmark's Lloyd rows identical on all 18 rows it compared. TorchPQ reproduces only to about
0.002 dB.

**Why seed 0 only:** in E1 the paired G1 difference moved by at most 0.0058 dB across seeds 0-2
(garden; 0.0040 dB on bicycle). The per-config PSNR spread was larger for some configs: up to
0.0087 dB for `lloyd_trace` on garden and 0.0075 dB for GN-VQ on bicycle. The verdicts below compare
whole curves on nine scenes, not single seeds, and the per-scene thresholds are signs, not margins.

### f. G2a (the gate): GN-VQ against `lloyd_wopa_area` on the held-out scenes

**Curves.** Per scene and config, the four points `(size_bytes, PSNR)` at K = 1,024, 4,096, 16,384 and
65,536, seed 0: raw bytes of the compressed directory and test PSNR of the full compressed pipeline.

**BD-rate** of a curve `new` against a curve `ref` (Bjontegaard): fit `log10(bytes)` of each curve as a
polynomial of degree 3 in PSNR (with four points, the exact interpolating cubic); integrate both over
the common PSNR interval `[lo, hi]`, `lo` = the larger of the two lowest PSNRs and `hi` = the smaller of
the two highest; BD-rate = `(10^((I_new - I_ref) / (hi - lo)) - 1) x 100%`. It is **defined** only if
`hi > lo` and the result is finite. (This is `g1.bd_rate` at degree 3; E1 reported degree 2 on three
points, the same exact-interpolation construction.)

**BD-PSNR** of `new` against `ref`: fit PSNR of each curve as a polynomial of degree 3 in
`log10(bytes)`; integrate both over the common `log10(bytes)` interval; BD-PSNR =
`(J_new - J_ref) / (hi - lo)` in dB. It is **defined** only if that interval has positive length and
the result is finite.

**Per scene,** GN-VQ against `lloyd_wopa_area`:

1. if any of the scene's 8 rows (4 K x 2 configs) is missing, the scene is **incomplete**;
2. else, if the BD-rate is defined, the scene **wins** if the BD-rate is below 0;
3. else (no PSNR overlap), if the BD-PSNR over the overlapping byte range is defined, the scene
   **wins** if the BD-PSNR is above 0;
4. else (neither defined), the scene counts as a **loss**.

**G2a passes if at least 8 of the 9 held-out scenes win AND the mean BD-rate, over the held-out scenes
where it is defined, is at most -5%.** If no held-out scene has a defined BD-rate, the mean does not
exist and that condition is **not met**. The verdict is `incomplete` if any held-out scene is
incomplete; otherwise `pass` or `fail`. Garden and bicycle are never read.

### g. H2b (reported, with its own verdict, not gating): the matrix against the scalar

The same per-scene rule, with the same fallbacks, for GN-VQ against `lloyd_trace`: **H2b holds if the
scene wins on at least 7 of the 9 held-out scenes.** It has no mean condition. Its verdict is
`incomplete`, `pass` or `fail`, reported next to G2a's; it does not affect G2a. This is the claim that
the per-splat matrix `M_i` does better than the scalar `tr(M_i)` weight alone, which E1 left open: a
post-hoc look at E1 (FINDINGS section 9) had `lloyd_trace` beating `lloyd_wopa_area` at about equal
bytes on all six seeds.

### h. Also reported, never part of a verdict

- BD-rate and BD-PSNR of GN-VQ against `upstream_l1`, and against each baseline even where the verdict
  did not need BD-PSNR;
- at every K, GN-VQ's PSNR difference and byte ratio against each of the three baselines, and the
  dominance flag (bytes `<=` and PSNR `>=`);
- every comparison above for garden and bicycle, labelled as development;
- per row, the same logging as E1 (Amendments 5 and 6): `P` and measured `D` on train and test views,
  the written codebook's quantizer range and step and the warm start's, the fraction of coordinates
  outside the warm range, the objective before and after quantization and per iteration, the
  iterations and the stopping reason, clusters rejected by the clip, bytes total and per `shN.npz`
  member, test PSNR / SSIM / LPIPS and train PSNR.

### i. Checks that stop or skip, as in E1

The CUDA smoke tests, per-scene render parity and the writer-code assertion stop the run (or the
scene) as in E1. A failed lifted-assignment check skips that scene's GN-VQ rows, which leaves the
scene, and so G2a and H2b, `incomplete`. G2 has no validity dict, for the reason G1 has none: its
checks stop the run instead of qualifying the verdict.

## Amendment 8 (2026-09-21, before any E2 data existed and before the code change it describes)

E2 has not run: no E2 row, bundle or log exists anywhere. This amendment changes one clause of G2a
(Amendment 7 f), the mean condition, so that the mean is always defined, and it adds exploratory rows
on the development scenes. Everything else in Amendment 7 stands as written: the variant, the scenes
and pinned checkpoints, the configs, the per-scene win rule with its BD-PSNR fallback and its loss
case, the count of at least 8 wins out of 9, the -5% threshold, H2b's rule, the reported extras and
the stopping checks. G0, G1 and Amendments 1-7 are unchanged.

### a. G2a's mean condition (replaces the mean clause of Amendment 7 f)

Amendment 7 f read: "the mean BD-rate, over the held-out scenes where it is defined, is at most -5%.
If no held-out scene has a defined BD-rate, the mean does not exist and that condition is not met."
That clause is replaced by:

**The mean is taken over all 9 held-out scenes.** Each scene enters with one term:

- a scene **with a defined BD-rate** (GN-VQ against `lloyd_wopa_area`, as Amendment 7 f defines it)
  enters with that BD-rate;
- a scene **without one** enters with a substitute. A BD-rate is undefined when the two curves share
  no PSNR range, that is, when one curve lies entirely above the other; a non-finite BD-rate is treated
  the same way. The substitute is the first of these that applies:
  - **a.** if some `gn_vq` point has PSNR >= the baseline's best PSNR at fewer bytes than the
    baseline's best point: **-(1 - bytes_gn / bytes_base) x 100%**, with `bytes_base` the bytes of the
    baseline's best point and `bytes_gn` the bytes of the cheapest such `gn_vq` point;
  - **b.** if some baseline point has PSNR >= `gn_vq`'s best PSNR at fewer bytes than `gn_vq`'s best
    point: **+(bytes_gn / bytes_base - 1) x 100%**, with `bytes_gn` the bytes of `gn_vq`'s best point
    and `bytes_base` the bytes of the cheapest such baseline point;
  - **c.** otherwise: **0%**.

Definitions: a curve's **best point** is its point with the highest PSNR (a tie, not expected with
measured PSNRs, goes to the point with fewer bytes); "fewer bytes" is strict; the **cheapest** point
is the one with the fewest bytes. Points are the four `(size_bytes, PSNR)` rows at K = 1,024, 4,096,
16,384 and 65,536, seed 0, as in Amendment 7 f.

**G2a passes if at least 8 of the 9 held-out scenes win AND this mean is at most -5%.** The win rule
is unchanged: a scene's outcome still comes from its BD-rate, else its BD-PSNR, else it is a loss. The
substitutes feed only the mean. As before, a missing row makes its scene incomplete and the verdict
`incomplete`; no mean is computed then.

**Why:**

- As Amendment 7 had it, a held-out set on which every scene looked like garden in E1 would have
  failed G2a with 9 of 9 wins: no scene would have had a defined BD-rate, so the mean condition could
  not be met.
- Neither substitute extrapolates. Each compares two measured points, the lower curve's best point and
  the cheapest point of the higher curve that reaches its PSNR, and is the smallest magnitude of rate
  difference those points guarantee at that quality: in a, `gn_vq` is measured to reach the
  baseline's best PSNR at `bytes_gn`, where the baseline needed `bytes_base`; in b, the reverse. No
  curve is fitted or extended.
- With E1's garden points (`kaggle/gn_e1/gn1/gn1_g1.json`), substitute a gives **-9.77%**: `gn_vq` at
  K = 4,096 (14,803,113 bytes, 27.0065 dB) reaches `lloyd_wopa_area`'s best (K = 65,536, 16,405,132
  bytes, 26.9631 dB). E1's bicycle points have a defined BD-rate (-9.84%) and would enter with it.

**Same construction elsewhere.** H2b's verdict has no mean condition and is unchanged, but its
reported mean BD-rate (GN-VQ against `lloyd_trace` over the 9 held-out scenes) uses the same terms and
substitutes. The `upstream_l1` comparison is reported per scene and has no mean; its per-scene
substitute is reported next to its BD-rate and BD-PSNR, and nothing aggregates it.

### b. Exploratory rows on the development scenes, not judged

Amendment 7 c chose eps = 1e-2 from single points at K = 65,536. To give that choice a curve on the
development scenes:

- **`gn_vq_eps1e4`:** E2's GN-VQ variant (Amendment 7 c) with ridge eps = 1e-4, E1's pre-registered
  value, and everything else identical: `max_iters` = 20, warm start from `lloyd_wopa_area` at the same
  K, seed 0, the clip, the final quantized assignment and the writer check;
- at K = 1,024, 4,096, 16,384 and 65,536, **on garden and bicycle only**: 8 rows;
- **queued after everything else:** they run in a final phase of the notebook, after every E2 scene
  job has finished, under the same start cutoff; they never delay a pre-registered row.

They are **not judged**: G2a and H2b never read them, and neither does any reported comparison of the
held-out scenes. Reported only, for garden and bicycle: their curve against `lloyd_wopa_area`, and
`gn_vq` (eps 1e-2) against them, each with BD-rate, BD-PSNR and the substitute above. Nothing learned
from them can change E2's variant or verdicts.

## Amendment 9 (2026-09-22, after E2's results and before any E2b code)

E2 has run. Its bundle is committed unchanged in `kaggle/gn_e2/gn2/` (`9287eb47`), a post-hoc
sensitivity analysis of its BD measures in `kaggle/gn_e2/bd_sensitivity.json` (`4d143c4b`), and its
numbers are in `kaggle/FINDINGS.md` section 10 (`09bb2f69`). **G2a passed as pre-registered and is not
amended.** H2b passed as computed; FINDINGS section 10 counts it as 8 of 9, because treehill's win is an
artifact of the cubic fit. This amendment changes how BD measures are computed from now on (a), and
fixes E2b (b), an exploratory run with a pre-stated success criterion and no gate. G0, G1, G2a, H2b, the
validity checks and Amendments 1-8 are unchanged.

### a. BD-rate and BD-PSNR from E2b on: the same quantity, computed better conditioned

- **The pre-registered quantity is unchanged:** Amendment 7 f's BD-rate and BD-PSNR, the degree-3
  polynomial through each curve's four points (degree n - 1 for n < 4 points), integrated over the
  common interval.
- **Only its computation changes.** `g2.bd_rate` / `g2.bd_psnr` fit with `np.polyfit` on the uncentred
  axes (E2's PSNRs are 21.59-32.31 dB, its log10 bytes 7.13-7.23), which is badly conditioned: on E2's
  39 comparisons the bundle's BD-rates are up to 6.09e-4 percentage points from the exact interpolating cubic
  (computed in 50-digit arithmetic), a recomputation on another machine up to 1.16e-3 pp, and the two
  differ by up to 1.77e-3 pp (`bd_sensitivity.json`). From E2b on, every BD-rate and BD-PSNR is
  computed with the domain-scaled fit, `numpy.polynomial.Polynomial.fit`, which maps the abscissa onto
  [-1, 1] before fitting; in code, `g2.bd_rate_scaled` and `g2.bd_psnr_scaled`. A test checks both
  against the 50-digit exact cubic on all of E2's curves to 1e-8.
- **E2's recorded values stand.** `gn2_g2.json` is the verdict of record; `g2.bd_rate`, `g2.bd_psnr` and
  `g2.judge_e2` are not changed.
- E2b's curves have two K each and its criterion uses no BD measure, so this applies to any BD value
  computed later, including any re-analysis.

### b. E2b: an isotropic floor on the GN metric (exploratory, not gated)

**Why.** E2's ridge regularizes only the centroid update: `mu = eps * tr(sum M_k) / 15` pulls a solved
centroid toward 0 in the directions its cluster's summed metric does not constrain. The assignment uses
the pure `M_i`. A direction in the null space of `M_i` costs nothing there, so a splat can be assigned a
centroid whose shN differs arbitrarily in directions its training cameras do not cover, and test cameras
can see those directions. The symptom in E2 is a train-view gain that does not transfer to test views:
at K = 65,536, GN-VQ's test PSNR gain over `lloyd_trace` divided by its train PSNR gain is lowest on
**treehill (-1.06), flowers (0.32) and train (0.47)**, against 0.52-0.90 on the other eight scenes
(FINDINGS section 10, post hoc). `lloyd_trace` uses the same `M`, reduced to its trace, so this compares
the full matrix with its scalar part on the same views. A floor `rho * tr(M_i) / 15 * I` (`tr(M_i) / 15`
is the mean eigenvalue of `M_i`) makes every direction cost at least `rho` times that mean, in the
assignment as well as the update.

**Scenes.** Treehill, flowers and train, the three lowest ratios above; **garden is the control**, a
development scene where GN-VQ's test gain transferred (ratio 0.72). Stump is not used. **From this
amendment on, treehill, flowers and train are development scenes**, like garden and bicycle: E2's
verdicts, which counted them as held out, stand, and no later held-out claim may use them. Each scene
uses its Amendment 7 checkpoint (sha1 pinned there; the job refuses any other), its data factor (4 for
treehill, flowers and garden; 1 for train) and its seed-0 PLAS order.

**b.a. Variant.** E2's GN-VQ (Amendment 7 c: ridge eps = 1e-2, at most 20 iterations, the 1e-3
relative-drop stopping rule, the clip to the warm-start range with per-cluster acceptance, the codec's
quantizer, the final exact assignment against the dequantized codebook, the writer-code assertion), with
`M_i` replaced everywhere inside GN-VQ by the floored metric

    M'_i = M_i + rho * tr(M_i) / 15 * I

- in the assignment (the lifted argmin and its guard) **and** in the update, whose ridge then uses
  `tr(sum M'_k) = (1 + rho) tr(sum M_k)`; also in the clip's per-cluster acceptance, the stopping rule's
  objective and the final quantized assignment. Splats with `tr(M_i) = 0` keep a zero metric and take
  their L2-nearest centroid, as before;
- `rho` in {0, 1e-3, 1e-2, 1e-1}. At `rho = 0` the floored metric is `M_i` exactly, and the variant is
  E2's `gn_vq`;
- warm start: `lloyd_wopa_area` at the same K and seed 0, the codebook E2 used, restored from **E2's
  notebook output**: `gn2_work/<scene>/clusters/lloyd_wopa_area_k<K>_s0.pt`, and for K = 65,536 on
  treehill, flowers and garden the run-3 / run-4 cache E2 copied to `tilequant/e2_kmeans/<scene>/`.
  Fallbacks, in order: the run-3 / run-4 cache in the run-5 output (K = 65,536, MipNeRF360 scenes);
  otherwise reclustered with E2's code and seed. Every row records its warm start's source;
- also logged for every row: the GN objective on the unfloored `M_i` (in the units of `P`) before and
  after quantization, next to the floored objective GN-VQ minimizes.

**b.b. Training-view cross-validation (selects `rho`).**

- The train views are E2's: the runner's train split, in the order E0's `camera_views` lists them,
  indexed 0, 1, 2, ... **`M_even`** is E0's GN pass (probe seed 0) over the even-indexed train views
  only (0, 2, 4, ...), with those views' pixels as the objective's total pixels.
- For each `rho`, GN-VQ with the floored metric built from `M_even`, from the warm start above. The
  codebook is written and decoded with the unchanged library writer, and **scored by the
  render-vs-render dMSE of the decoded shN on the odd-indexed train views** (1, 3, 5, ...): only shN
  swapped, clamped renders, E0's `measure_dmse`, as E2's measured `D`.
- **`rho_cv`** (per scene and K) is the `rho` with the lowest score; an exact tie goes to the smaller
  `rho`. **No test view is used for the selection.**
- Reported for these codebooks and not used by the selection: the same dMSE on the test views, bytes,
  and `P` on `M_even`.

**b.c. The full-`M` check.** For each `rho` > 0, GN-VQ with the floored metric built from E2's
full-train-view `M` (`gn_cache/<scene>.pt` from E2's notebook output, used only if its cache key
matches; otherwise recomputed with E0's code, which the row records), then written, decoded and
evaluated as E2's rows: `P`, measured `D` on train and test views, test PSNR / SSIM / LPIPS of the full
compressed pipeline, train PSNR, bytes. **The `rho = 0` full-`M` codebook is E2's `gn_vq` row itself**,
read from `kaggle/gn_e2/gn2/` and not recomputed. **`rho_cv`'s codebook** is the full-`M` codebook at
`rho_cv` (E2's `gn_vq` row when `rho_cv = 0`).

**b.d. Grid.** K in {4,096, 65,536}, k-means seed 0, the four scenes: per scene and K, 4
cross-validation codebooks and 3 full-`M` codebooks, 14 GN-VQ rows per scene. The comparators are E2's
committed `lloyd_wopa_area`, `lloyd_trace` and `gn_vq` rows at the same scene and K; nothing E2 measured
is measured again.

**b.e. Success criteria, stated in advance.** Test PSNR is the full compressed pipeline's (E2's `PSNR`
column). **The floor works if both hold:**

1. on **treehill**, at K = 4,096 **and** at K = 65,536, `rho_cv`'s codebook has a higher test PSNR than
   E2's `lloyd_trace` row at the same K; **and**
2. on **garden**, at K = 4,096 **and** at K = 65,536, `rho_cv`'s codebook's test PSNR is at least E2's
   `gn_vq` (`rho = 0`) test PSNR at the same K minus 0.02 dB.

Differences are rounded to 9 decimals before they are compared, as in run 4. The result is `works`,
`does not work`, or `incomplete` if a row either condition needs is missing. Flowers and train are
reported with the same quantities and enter neither condition. This is E2b's own criterion: it is not a
gate, and it changes nothing about G2a, H2b or any E2 row.

For reference, what the criterion is up against, from E2's rows: on treehill, `lloyd_trace` has 23.2465
dB at K = 4,096 and 23.2746 dB at K = 65,536, against E2's `gn_vq` at 23.1988 and 23.2302 dB. One caveat
known before E2b: the selection scores dMSE against the uncompressed render, while the criterion is PSNR
against the ground truth, and the two can disagree. On treehill at K = 4,096, E2's `gn_vq` has the lower
test dMSE (1.8965e-4 against `lloyd_trace`'s 2.2533e-4) and the lower test PSNR.

**b.f. Reported, never part of the criterion.**

- Per scene and K, the **Spearman rank correlation across the four `rho` values between the
  cross-validation codebooks' odd-train-view dMSE and the full-`M` codebooks' test dMSE** (at `rho = 0`,
  E2's `gn_vq` row's `measured_test_clamped`), with average ranks for ties (`diagnostics.spearman`).
  With four values it takes only a few values; no threshold is attached.
- The same Spearman with the cross-validation codebooks' own test dMSE.
- Per scene, K and `rho`: bytes, test PSNR, dMSE, iterations, stopping reason, clip rejections and both
  objectives; `rho_cv` and its codebook's test PSNR and bytes against E2's `lloyd_wopa_area`,
  `lloyd_trace` and `gn_vq` rows.

**b.g. Checks, as in E2.** The checkpoint sha1 pins before any install and again in each job; the CUDA
smoke tests; render parity per scene; the writer-code assertion on every row. The lifted-assignment
check (Amendment 3's criterion, 10,000 splats, on the K = 65,536 warm start) runs once per scene for
every metric the scene's GN-VQ rows use: the floored `M_even` at each `rho`, and the floored full `M` at
each `rho` > 0 (E2 checked the unfloored full `M`). A failed check skips the rows using that metric,
which leaves them missing. E2b writes its own files (`gn2b/`) and never E2's.

## Amendment 10 (2026-09-25, before any E2b data exists)

E2b has not run: no E2b row, bundle or log exists anywhere. This amendment changes E2b's scenes, adds a
fidelity criterion judged on the quantity `rho` is selected on, keeps Amendment 9's PSNR criteria as
reported items, and makes E2b run its own `rho = 0` full-`M` codebook to check that it reproduces E2's.
Everything else in Amendment 9 b stands: the variant, the `rho` grid, the cross-validation, the grid of K,
the warm starts, the lifted checks. Amendment 9 a (the BD computation), G0, G1, G2a, H2b and Amendments
1-8 are unchanged.

### a. Why: the measure that picked Amendment 9's scenes

Amendment 9 picked its scenes by the ratio of GN-VQ's test to train **PSNR gain** over `lloyd_trace`.
PSNR is measured against the ground truth, so a change in it also contains the cross term between the
quantization error and the uncompressed model's own error, `2 <I_q - I_orig, I_orig - I_gt>`, which can
have either sign. The render-vs-render error against the uncompressed model (the measured shN-only dMSE,
E2's `measured_*_clamped` columns) leaves that term out: it measures how faithfully a codebook
reproduces the model, which is what GN-VQ optimizes and what E2b's cross-validation scores.

Measured that way, from E2's rows (`kaggle/gn_e2/gn2/gn2_results_<scene>.csv`), as GN-VQ's clamped dMSE
divided by `lloyd_trace`'s, train views then test views:

| Scene | K = 4,096 | K = 65,536 |
|---|---|---|
| treehill | 0.3559 -> 0.8417 | 0.3684 -> 1.1253 |
| stump | 0.4575 -> 0.7458 | 0.3810 -> 0.6797 |
| flowers | 0.4911 -> 0.7058 | 0.4143 -> 0.6611 |
| room | 0.2919 -> 0.3701 | 0.3150 -> 0.5115 |
| train | 0.3625 -> 0.4239 | 0.3526 -> 0.4177 |
| truck | 0.3359 -> 0.3679 | 0.3015 -> 0.3316 |
| counter | 0.5205 -> 0.5375 | 0.4585 -> 0.4802 |
| bonsai | 0.3857 -> 0.3958 | 0.3736 -> 0.3859 |
| kitchen | 0.5228 -> 0.5293 | 0.4857 -> 0.4938 |
| garden (development) | 0.4445 -> 0.4665 | 0.3828 -> 0.4085 |
| bicycle (development) | 0.4561 -> 0.6569 | 0.4336 -> 0.6326 |

- On most scenes the test ratio is close to the train ratio. The largest increase from train to test
  (test ratio minus train ratio) among the held-out scenes is on **treehill, stump and flowers, at both
  K** (+0.4858, +0.2883, +0.2147 at K = 4,096; +0.7568, +0.2986, +0.2468 at K = 65,536). That difference is
  the measure this amendment uses. Measured as a quotient (test ratio over train ratio) the same three
  lead at K = 4,096, but at K = 65,536 room (1.624) ranks above flowers (1.596).
- Train, which Amendment 9 chose, has a small increase (+0.0614 and +0.0651). **Amendment 9's switch to
  train was based on the PSNR ratio, which by this analysis is the wrong measure of generalization.**
- The cross term is visible in E2's rows: on treehill at K = 4,096, GN-VQ's test dMSE is 0.8417 of
  `lloyd_trace`'s, more faithful to the model, yet its test PSNR is 0.0477 dB lower.

### b. Scenes (replaces Amendment 9 b, "Scenes")

**Treehill, flowers and stump**, the three held-out scenes where the dMSE ratio grows most from train
to test; **garden stays the control**. **Train is dropped from E2b.** Stump uses its Amendment 7
checkpoint (`52715bdb81d53bf3793b4052e6ed656458d74fb3`), data factor 4 and seed-0 PLAS order. From this
amendment on, treehill, flowers and stump are development scenes. Train stays one, as Amendment 9
declared: that choice was made from E2's results, and dropping train from E2b does not undo it.

### c. E2b runs its own `rho = 0` full-`M` codebook (changes Amendment 9 b.c and b.d)

For every scene and K, E2b also runs GN-VQ at `rho = 0` with E2's full `M` and evaluates it like the other
full-`M` rows, so each scene has 16 GN-VQ rows (per K, 4 cross-validation and 4 full-`M` codebooks), and
the lifted check also runs on the unfloored full `M` (8 per scene).

- **Reproduction check.** Per scene and K, this row against E2's committed `gn_vq` row: the difference in
  test PSNR, the relative difference in test dMSE (`measured_test_clamped`) and the difference in bytes.
  Status: `identical` if all three are exactly equal; `within_tolerance` if |dPSNR| <= 1e-3 dB and the
  relative dMSE difference is at most 1e-3; otherwise `not_reproduced`, which is **flagged**. The check
  applies when the row used E2's `M` (`m_source` = the restored cache) and E2's warm start (E2's own
  clustering caches); otherwise the status is `inputs_differ`, with the differences still reported.
  Nothing is gated on it.
- **Which `rho = 0` row each item uses.** Amendment 9's items stay exactly as Amendment 9 wrote them: its
  PSNR criteria and its Spearman correlation take E2's `gn_vq` row as the `rho = 0` full-`M` codebook.
  This amendment's items (d, e) take **E2b's own** `rho = 0` row, which shares the realization of `M`
  and the run with the other E2b rows. The Spearman correlation is also reported with E2b's own
  `rho = 0` row.

### d. Fidelity criterion (new), judged on test dMSE, the quantity `rho` is selected on

Per scene and K, **R = test dMSE of the full-`M` codebook at `rho_cv` / test dMSE of E2's committed
`lloyd_trace` row** (both `measured_test_clamped`). `rho_cv` is Amendment 9 b.b's; at `rho_cv = 0` the
codebook is E2b's own `rho = 0` row. **The floor works on fidelity if both hold:**

1. R is below E2b's own `rho = 0` value of R in **at least 5 of the 6** (scene, K) cells of treehill,
   flowers and stump; **and**
2. **treehill's R at K = 65,536 is below 1.**

**Garden control, reported with it:** at K = 4,096 and at K = 65,536, garden's test dMSE at `rho_cv` is
at most 5% above its own `rho = 0` row's.

Comparisons are made on differences rounded to 9 decimals ("below" is strict, "at most" inclusive). A
missing row makes the result `incomplete`. With `rho_cv = 0` a cell is not below its own `rho = 0`
value.

### e. Amendment 9's PSNR criteria, reported alongside

Amendment 9 b.e's two conditions (treehill against `lloyd_trace`, garden within 0.02 dB) are computed
exactly as written and reported next to the fidelity criterion, with the cross-term caveat of (a): a
change in test PSNR mixes fidelity to the model with the model's own error. **Neither criterion gates
anything**; E2b stays exploratory, and E2's verdicts are unchanged.

### f. Note (2026-09-26, before any E2b data exists)

Added to Amendment 10 before any E2b row, bundle or log exists:

Any claim that the floor works requires both the fidelity criterion and the garden control to hold. The
verdict fields stay as implemented. This governs how FINDINGS and any write-up describe the result. If
the garden row is missing, no such claim is made.

## Amendment 11 (2026-09-26, after E2b's results and before any E2c code)

E2b has run. Its bundle is committed unchanged in `kaggle/gn_e2b/gn2b/` (`a3c0099a`), and its numbers are
in `kaggle/FINDINGS.md` section 11 (`cc2c3b95`, re-checked by `bench/gn/check_s11.py`). Under Amendment
10 f the floor works in fidelity terms, and not by the PSNR criterion. This amendment pre-registers
**E2c, a gated run** of the floor with the strength chosen per scene and K by cross-validation, on the
five scenes no decision has used yet. G0, G1, G2a, H2b, E2b's criteria and Amendments 1-10 are unchanged.

### a. Scenes

**Bonsai, counter, kitchen, room and truck, all five gate scenes.** They are the only scenes with a
pinned checkpoint that no tuning decision has used: garden and bicycle became development scenes in
Amendment 7, treehill, flowers and train in Amendment 9, and stump in Amendment 10. Each scene uses its
Amendment 7 d checkpoint (the job refuses any other sha1), its data factor (2 for the four MipNeRF360
scenes, 1 for truck) and its cached seed-0 PLAS order.

| Scene | Dataset, data factor | Checkpoint sha1 (Amendment 7 d) |
|---|---|---|
| bonsai | MipNeRF360, 2 | `60868efab7cfd97dada0ea6badcb8a2700c7d7c8` |
| counter | MipNeRF360, 2 | `50464c36ef6e1b0c2da3012bc7c8b3feb1a410c2` |
| kitchen | MipNeRF360, 2 | `8e5e31d4a8d25f458ac55f95a72f442bde2c0f83` |
| room | MipNeRF360, 2 | `843339232b480503676f8cd4e7dd1cea9ad78749` |
| truck | Tanks & Temples, 1 | `4b9c9babe37cf16db99d286be8e6af805a776d6c` |

### b. Method: `gn_vq_cvfloor`

- **The variant:** E2's GN-VQ (Amendment 7 c: ridge eps = 1e-2, at most 20 iterations, the 1e-3
  relative-drop stopping rule, the clip to the warm-start range with per-cluster acceptance, the codec's
  quantizer, the final exact assignment against the dequantized codebook, the writer-code assertion),
  with `M_i` replaced everywhere inside GN-VQ by the floored metric of Amendment 9 b.a,

      M'_i = M_i + rho * tr(M_i) / 15 * I

  in the assignment and in the update (whose ridge then uses `tr(sum M'_k)`), the clip's acceptance, the
  stopping objective and the final quantized assignment. Splats with `tr(M_i) = 0` keep a zero metric
  and take their L2-nearest centroid. At `rho = 0` the variant is E2's `gn_vq`.
- **Selection by training-view cross-validation, as E2b defined it (Amendment 9 b.b):** the train views
  are the runner's train split in the order E0's `camera_views` lists them. **`M_even`** is E0's GN pass,
  probe seed 0, over the even-indexed train views only, with its own probe draws (not a sub-sum of E2's
  `M`) and those views' pixels as the objective's pixels. For each `rho` of the grid, GN-VQ runs with the
  floored `M_even` from the warm start (c). The codebook is written and decoded with the unchanged library
  writer and **scored by the render-vs-render dMSE of the decoded shN on the odd-indexed train views**
  (only shN swapped, clamped renders, E0's `measure_dmse`).
- **Grid: `rho` in {0, 1e-3, 1e-2, 1e-1, 3e-1, 1, 3}.** **`rho_cv`**, per scene and K, is the `rho` with
  the lowest odd-view score; an exact tie goes to the smaller `rho`. No test view enters the selection.
- **The final codebook** (config `gn_vq_cvfloor`, one per scene and K): GN-VQ with the floored metric
  built from **E2's full-train-view `M`**, restored from E2's `gn_cache` (used only if its cache key
  matches), at `rho_cv`, from the same warm start. It is written, decoded and evaluated like E2's rows:
  `P`, measured `D` on train and test views, test PSNR / SSIM / LPIPS of the full compressed pipeline,
  train PSNR, bytes. It is run at every `rho_cv`, 0 included. When `rho_cv = 0`, it is E2's `gn_vq` run
  again, and its reproduction of E2's committed row is reported, as in Amendment 10 c: `identical`,
  `within_tolerance` (|dPSNR| <= 1e-3 dB and relative test-dMSE difference <= 1e-3) or `not_reproduced`,
  flagged. G2c uses E2c's own row either way.
- The cross-validation codebooks (config `gn_vq_cvfloor_cv`) get the odd-view dMSE, the render-vs-render
  test dMSE (reported, never used by the selection), `P` on `M_even` and the bytes, and not the full
  evaluation.

### c. Grid, comparators and inputs

- **K in {1,024, 4,096, 16,384, 65,536}, k-means seed 0.** Per scene: 7 cross-validation codebooks and
  1 final codebook per K, 32 GN-VQ runs.
- **Comparators:** E2's committed rows (`kaggle/gn_e2/gn2/gn2_results_<scene>.csv`) for
  `lloyd_wopa_area`, `lloyd_trace`, `upstream_l1` and `gn_vq`, at the same K, seed 0 and checkpoints.
  Nothing E2 measured is measured again.
- **Warm start:** `lloyd_wopa_area` at the same K, seed 0, the codebook E2 warm-started its `gn_vq` from,
  restored from **E2's notebook output**: `gn2_work/<scene>/clusters/lloyd_wopa_area_k<K>_s0.pt`, and
  for K = 65,536 on the four MipNeRF360 scenes the run-4 cache E2 copied to
  `tilequant/e2_kmeans/<scene>/lloyd_wopa_area_s0.pt` (truck's K = 65,536 codebook was clustered by E2
  and is in `gn2_work/`). **There is no fallback:** a missing or key-mismatched warm start or `M` stops
  the scene before any GN-VQ run. The run must have both E2's notebook output and the run-5 notebook
  output attached, and the notebook stops before any install if either is missing.

### d. G2c (the gate)

All BD measures use the domain-scaled fit of Amendment 9 a (`g2.bd_rate_scaled`, `g2.bd_psnr_scaled`),
the degree-3 Bjontegaard quantity of Amendment 7 f over the four points per curve (K = 1,024-65,536):
raw bytes of the compressed directory against test PSNR of the full compressed pipeline.

**G2c passes if all three hold:**

1. **Against `lloyd_trace`, every scene wins:** the BD-rate of `gn_vq_cvfloor` against E2's `lloyd_trace`
   is below 0 on **all 5 scenes**, by G2a's per-scene rule (Amendment 7 f, steps 2-4): if the BD-rate is
   undefined, the scene wins if the BD-PSNR is above 0; if both are undefined, it is a loss.
2. **Against `lloyd_wopa_area`, the mean BD-rate over the 5 scenes is at most -5%**, each scene entering
   with its BD-rate or, where that is undefined or not finite, Amendment 8 a's substitute (a, b or c).
3. **No harm against E2's `gn_vq`:** the BD-PSNR of `gn_vq_cvfloor` against E2's committed `gn_vq` curve
   is at least -0.01 dB **on every scene**. A scene whose BD-PSNR against `gn_vq` is undefined (the
   curves share no byte range) does not meet this condition.

Differences are rounded to 9 decimals before they are compared, as in run 4 ("below" and "above" strict,
"at least" and "at most" inclusive). A missing row makes its scene, and so G2c, **`incomplete`**; a
failed lifted check skips the rows using that metric, which leaves them missing. Verdict order
`incomplete` > `fail` > `pass`.

### e. Reported, not gating

- `rho_cv` per scene and K, and whether it is at the top of the grid (`rho = 3`); the count of cells
  with `rho_cv > 0`;
- per cell, the test dMSE (`measured_test_clamped`) of `gn_vq_cvfloor` over E2's `lloyd_trace` and over
  E2's `gn_vq`;
- per cell, the test LPIPS and SSIM of `gn_vq_cvfloor` minus E2's `gn_vq`, and its bytes against E2's
  `gn_vq`, `lloyd_trace` and `lloyd_wopa_area`;
- per scene and K, the **Spearman rank correlation across the 7 `rho` between the cross-validation
  codebooks' odd-view dMSE and their own test dMSE** (average ranks for ties, `diagnostics.spearman`);
- the three G2c comparisons' BD-rate and BD-PSNR per scene, and against `upstream_l1`; per curve, whether
  PSNR rises with K; per comparison, whether BD-rate and BD-PSNR name different curves as better (the
  case that made E2's treehill H2b win a fit artifact, FINDINGS section 10). These flags are reported
  and change no verdict;
- the reproduction status of every `rho_cv = 0` cell (b);
- per row, E2b's logging: both objectives (floored and unfloored), iterations, stopping reason, clip
  rejections, the quantizer ranges, the warm start's and `M`'s sources.

### f. Why

- **This freezes the method before E3 ports it to other codecs.** E3 is not designed yet; whatever it
  ports should be one method, fixed here, and tested on scenes it was not tuned on.
- **E2b showed that the floor closes the fidelity gap on development scenes, and that the strength must
  be selected per scene.** On treehill, flowers and stump, R at `rho_cv` was below its own `rho = 0` value
  in all 6 cells (treehill at K = 65,536: 1.1253 to 0.6602). A fixed `rho = 1e-1` would have failed
  garden's 5% control: garden's test dMSE at `rho = 1e-1` was 1.0704 times its `rho = 0` value at
  K = 65,536 (FINDINGS section 11).
- **The grid is extended because `rho_cv` sat at the top of E2b's grid (1e-1) in every gap cell**, with
  the test dMSE still falling there. As `rho` grows, the floored metric divided by `rho` tends to
  `tr(M_i) / 15 * I`, the `tr(M_i)`-weighted Euclidean distance that `lloyd_trace` minimizes (FINDINGS
  section 11, post hoc), so the extended grid runs from the full matrix toward the scalar weighting.
- **The limit, stated in advance.** In E2 these five scenes generalized well, except room: the ratio of
  `gn_vq`'s to `lloyd_trace`'s clamped test dMSE exceeded the train ratio by +0.0064 to +0.0320 on
  bonsai, counter, kitchen and truck at K = 4,096 and 65,536, and by +0.0782 and +0.1966 on room
  (computed from E2's rows; Amendment 10 a tabulates the ratios to four decimals). And E2's own `gn_vq` rows already meet conditions 1 and 2 on these scenes with
  the domain-scaled fit: BD-rate -3.10% (counter) to -6.61% (room) against `lloyd_trace`, and a mean of
  -5.93% against `lloyd_wopa_area`. So G2c would pass with `rho_cv = 0` in every cell if E2's rows
  reproduce. **E2c mainly tests that the selected floor does no harm and keeps GN-VQ's wins;** the count
  of cells with `rho_cv > 0` (e) says how much of it the floor is. Whether the floor helps on new,
  gap-prone data is a question for E3.

### g. Checks, as in E2 and E2b

The checkpoint sha1 pins before any install and again in each job; the CUDA smoke tests; render parity
per scene; the writer-code assertion on every row; the lifted-assignment check (Amendment 3's criterion,
10,000 splats, on the K = 65,536 warm start) once per metric used: the floored `M_even` at each of the 7
`rho`, and the floored full `M` at each distinct `rho_cv`. E2c writes its own files (`gn2c/`) and never
those of E0, E1, E2 or E2b.

## Amendment 12 (2026-09-27, after E3's scouting and before any E3p code)

E2c has run and the method is frozen (FINDINGS section 12, "The method, as frozen"; Amendment 11 b). E3's
scouting is in `kaggle/E3_SCOUTING.md` (`dc5345f3`). E3 itself has no design yet. This amendment fixes
the scope of **E3p, an engineering pilot** that comes before E3's pre-registration, fixes the `rho` grid E3
will use, and records what E3 will pre-register later. G0, G1, G2a, H2b, G2c, E2b's criteria and
Amendments 1-11 are unchanged.

### a. Scope of E3p

- **E3p is exploratory and produces no verdicts.** It has no gate, no criterion and no comparison that
  decides anything. It measures whether the pipeline runs at INRIA scale and what it costs, so that E3
  can be designed and pre-registered from measured parts rather than estimates. Its numbers may inform
  E3's design; no claim about the method rests on them.
- **Scenes: bicycle and train only**, both already development scenes: bicycle since Amendment 7, train
  since Amendment 9 (Amendment 10 b kept it one). E3p uses **INRIA's 30k checkpoints** of these two
  scenes (`<scene>/point_cloud/iteration_30000/point_cloud.ply` in INRIA's pretrained-models archive),
  not the gsplat MCMC checkpoints of runs 4-5.
- **Untouched:** Deep Blending (drjohnson, playroom) and the five scenes no tuning decision has used
  (bonsai, counter, kitchen, room, truck; Amendment 11 a). E3p fetches, loads, renders and measures
  nothing of theirs, INRIA checkpoints included. The other INRIA scenes (garden, stump, treehill,
  flowers) are not used either.
- **Inputs.** From the archive
  (`https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip`,
  14,660,630,999 bytes), only three members per scene are fetched, by HTTP range requests: the 30k
  `point_cloud.ply`, `cameras.json` and `cfg_args`. Each member's offset, sizes and CRC32 are pinned
  from the archive's zip directory, read on 2026-09-27, and checked on fetch; the SHA-1 of each extracted
  file is recorded.

  | Member | Local header offset | Compressed bytes | Bytes | CRC32 |
  |---|---|---|---|---|
  | `bicycle/cameras.json` | 38 | 25,147 | 77,427 | `fd1d74d3` |
  | `bicycle/cfg_args` | 25,235 | 137 | 169 | `ae8c42ba` |
  | `bicycle/point_cloud/iteration_30000/point_cloud.ply` | 1,470,979 | 1,353,363,151 | 1,520,726,124 | `ebf2474a` |
  | `train/cameras.json` | 12,050,023,231 | 38,454 | 120,800 | `9940f310` |
  | `train/cfg_args` | 12,050,061,733 | 130 | 162 | `cbf086a8` |
  | `train/point_cloud/iteration_30000/point_cloud.ply` | 12,052,819,184 | 219,441,845 | 254,575,516 | `85d6d4ca` |

  The datasets are bicycle's MipNeRF360 images and Tanks & Temples train, from the downloaders runs 4
  and 5 used.
- **What E3p measures:**
  - the uncompressed INRIA model under two evaluation protocols, test PSNR / SSIM / LPIPS for each:
    (i) this project's harness (gsplat's own downscaled images, float renders clamped to [0, 1]) and
    (ii) INRIA's protocol (the resolution in the model's `cfg_args`, the dataset's own reduced images
    loaded directly, renders quantized to 8 bits before the metrics). Protocol (ii)'s PSNR is put next
    to INRIA's published per-scene number as a sanity check only;
  - time and peak GPU memory of each step at INRIA scale: the GN pass and the size of `M`, the PLAS
    sort, TorchPQ `upstream_l1` and `lloyd_wopa_area` at K = 65,536, `gn_vq_cvfloor` at K = 65,536 (the
    7-`rho` cross-validation and the final codebook), the `PngCompression` write and the evaluation; the
    torch, CUDA and driver versions; output sizes. A step that runs out of memory is recorded with where
    it failed, and the steps that do not depend on it still run;
  - a build check of C3DGS (`KeKsBoTer/c3dgs` at `2a234af55fbe8b90c8829c1436ce80088c4b622b`, the commit
    E3's scouting read): its dependencies and CUDA extensions are installed and compiled and then
    imported, and nothing of C3DGS is run.
- **One engineering change, method-neutral:** E3p keeps one copy of `M` in GPU memory instead of the
  five E2c's job holds (E3_SCOUTING.md c). The arithmetic of `gn_vq_cvfloor` does not change; a CPU test
  checks that codebooks, labels and reports are bit-identical to E2c's code path.

### b. The `rho` grid stays {0, 1e-3, 1e-2, 1e-1, 3e-1, 1, 3}, selected per K

E3 uses Amendment 11 b's grid, with `rho_cv` selected per scene and K, unchanged. E3_SCOUTING.md d
listed a 3-point grid and a per-scene selection as ways to cut the cost. Neither is adopted:

- In E2c, no cell selected 3e-1, 1 or 3 (0 of 20; FINDINGS section 12).
- But in E2b's six gap cells (treehill, flowers, stump at K = 4,096 and 65,536), `rho_cv` was 1e-1, the
  top of a grid that ended there, and the full-`M` codebook's test dMSE was still falling at that top: in
  all six cells it is lowest at `rho` = 1e-1 (`kaggle/gn_e2b/gn2b/gn2b_results_<scene>.csv`; FINDINGS
  section 11; Amendment 11 f). On gap-prone scenes, which E3's new checkpoints may be, values above 1e-1
  have not been shown to be unneeded, so the evidence does not support dropping them.

### c. Planned, each with its own pre-registration before any of its code or data

- **The C3DGS comparison.** Primary: **no fine-tuning**, for both C3DGS's own vector quantization and
  GN-VQ. Secondary: with C3DGS's 5,000-iteration quantization-aware fine-tuning, for both.
- **Cross-paper comparisons in E3 use INRIA's evaluation protocol** (protocol ii above: the dataset's own
  reduced JPEGs, renders quantized to 8 bits before the metrics).

Nothing else about E3 is decided here: its scenes, hosts, grids of K, comparators and rules are for its
own amendment, written after E3p's results and before any E3 code or data.

## Amendment 13 (2026-09-28, after E3p's results and before any E3q code)

E3p has run. Its bundle is committed unchanged in `kaggle/gn_e3p/gn3p/` (`25f2133a`) and its numbers are in
`kaggle/FINDINGS.md` section 13 (`08902af2`, re-checked by `bench/gn/check_s13.py`). E3p's C3DGS build check
failed before compiling anything: `python -m venv` could not run `ensurepip` in the session's Python. This
amendment pre-registers **E3q, an engineering smoke test of the C3DGS host**. G0, G1, G2a, H2b, G2c, E2b's
criteria and Amendments 1-12 are unchanged.

### a. Scope

- **E3q has no verdicts.** It checks that C3DGS builds, runs its own compression pipeline on an INRIA
  checkpoint, and produces numbers that can be read next to C3DGS's published ones and next to this project's
  harness. GN-VQ is not run in E3q, and nothing in it is a result about the method. Its numbers inform E3's
  C3DGS comparison (Amendment 12 c), which still gets its own pre-registration before any of its code or data.
- **One scene: train**, a development scene (Amendment 9; kept one by Amendment 10 b), with INRIA's 30k
  checkpoint through E3p's pinned archive members (Amendment 12 a) and the Tanks & Temples dataset through
  run 5's downloader. Nothing else is fetched: Deep Blending, bonsai, counter, kitchen, room and truck stay
  untouched, as do the other INRIA scenes.

### b. Build

- **C3DGS** (`KeKsBoTer/c3dgs`) at `2a234af55fbe8b90c8829c1436ce80088c4b622b`, the commit E3's scouting read,
  with its glm submodule.
- **Into the session's own Python environment, not a venv**, because Kaggle's Python lacks `ensurepip`
  (E3p). The README's route is a conda environment from `environment.yml`; its packages are installed with pip
  instead: `plyfile==0.8.1` (its pin), `tqdm`, `torch-scatter` (from the PyG wheel index for the session's
  torch and CUDA; built from source if no wheel exists), and `submodules/diff-gaussian-rasterization` and
  `submodules/weighted_distance` built with `--no-build-isolation`. **`--no-deps` on every one of them**, so
  that the session's torch, torchvision and CUDA toolkit stay as they are.
- **Every deviation from the README is recorded** in the job's output. Known before any code: the session's
  Python, torch, torchvision and CUDA toolkit instead of `python=3.8`, `pytorch-cuda=12.1` and
  `cuda-toolkit=12.1`; pip instead of conda; `--no-deps`; torch-scatter from pip rather than conda's
  `pytorch-scatter`; `--source_path` passed on the command line (the checkpoint's `cfg_args` names its
  authors' local paths); the model directory laid out from the three pinned members, without the archive's
  other files (`input.ply`, the 7k iteration).
- **Two fallbacks, fixed now, each recorded as a deviation when used:** if `plyfile==0.8.1` cannot write and
  read back a small `.ply` in the session, the current `plyfile` is installed instead; if a CUDA extension
  fails to compile and its log names a missing fixed-width integer type (`uint32_t` and the like), the build is
  retried once with `<cstdint>` force-included through compiler flags. The source is never edited.

### c. Runs

C3DGS's own `compress.py`, unchanged, with its own vector quantization and its defaults otherwise (colour and
Gaussian codebooks of 4,096, `color_compress_non_dir` on, its importance thresholds and cluster iterations,
Morton sorting), on the INRIA train 30k model and the train dataset, **twice**:

1. `--finetune_iterations 0`: no fine-tuning, the setting Amendment 12 c makes E3's primary comparison;
2. `--finetune_iterations 5000`: its default quantization-aware fine-tuning, the published setting.

Each run is started through a small wrapper that executes `compress.py` as it is and records the process's
peak GPU memory from torch's allocator. Its written `point_cloud.npz` is then decoded with C3DGS's own
`npz2ply.py` into a `.ply`, which E3p's loader reads.

### d. Reported, per run

- **Size:** the bytes of the written `point_cloud.npz`, in MiB (2^20, C3DGS's own unit) and in MB (10^6).
- **C3DGS's own evaluation:** PSNR, SSIM and LPIPS from its `render_and_eval` (`results.json`; it evaluates the
  compressed model in memory, before the `.npz` round trip, on INRIA's test split, with float renders).
- **Protocol ii from this project's harness** (Amendment 12 a, as E3p ran it) on the decoded model, if its `.ply`
  loads there; if it does not, the report says so and why. The uncompressed model's protocol ii from the same
  session sits beside it. The `.ply` carries the decoded attributes but not C3DGS's render-time fake
  quantization, so this evaluates the decoded model as `npz2ply.py` writes it.
- **Time and memory:** the run's wall time, C3DGS's own `times.json` (sensitivity, clustering, fine-tuning,
  encoding), the peak GPU memory from the wrapper, and each harness step's time and peak memory as E3p
  recorded them.

### e. Published numbers, a sanity check only

C3DGS's published train numbers (Niedermayr et al., arXiv 2401.02436v2, **Table 9, "Tanks&Temples results"**,
row train), in its own protocol and with fine-tuning: "Ours" 21.863 dB PSNR, 0.798 SSIM, 0.226 LPIPS, 13.249
"MB"; the "3D Gaussian Splatting" columns 21.770 / 0.805 / 0.217 / 242.782 "MB". The "MB" is MiB: 242.782 is
the train 30k `.ply`'s 254,575,516 bytes divided by 2^20 (Amendment 12 a's pin). E3q's numbers are placed next
to these. No criterion attaches to the comparison. For context, known before E3q: that "3D Gaussian Splatting"
train PSNR, 21.770 dB, differs from INRIA's own published 21.097 dB and from E3p's protocol ii, 21.293 dB
(FINDINGS section 13).

### f. Failures

A step that fails, out of memory or otherwise, is recorded with its error, and every step that does not need
its product still runs (a failed build still leaves the harness's uncompressed evaluation; a failed
fine-tuned run still leaves the one without fine-tuning). The notebook reports the failures; it has no
verdict to withhold.

### g. Note (2026-09-28, after E3q's attempt 1 and before any attempt-2 code)

**What attempt 1 showed** (its bundle is committed unchanged in `kaggle/gn_e3q/attempt1/gn3q/`, `59303486`): C3DGS
built and imported, and both runs, `c3dgs_ft0` and `c3dgs_ft5000`, failed in `compress.py` after 270.8 s and 273.3 s
(the wrapper's wall time). They failed in C3DGS's `utils/splats.py`, line 29, `extract_rot_scale`, called from
`compress_covariance` in `compression/vq.py`. There, `torch.linalg.eigh` on one batch of 3x3 float32 matrices was refused
by cuSOLVER: `CUSOLVER_STATUS_INVALID_VALUE` from `cusolverDnXsyevBatched_bufferSize`. This is the failure class that
`bench/gn/batched.py` fixed for E0.

- **The batch** is the 4,096 Gaussian-codebook covariances plus every splat kept above `gaussian_importance_include`,
  so it grows with the splat count. On train it is at most 4,096 + 1,026,508 = 1,030,604; attempt 1's files do not
  record the kept count.
- **`R.det()` on the same batch.** The same function then calls `R.det()` (line 34, `torch.linalg.det` through the
  tensor method) on the eigenvectors of that batch. It never ran, because `eigh` failed first.
- **No other batched linear algebra** is on the compress, fine-tuning, save or evaluation path; only single 4x4
  camera inverses run there.

**For attempt 2.** This changes Amendment 13 c's "unchanged" in this respect only:

- **The wrapper replaces two functions.** In its own process, before it runs `compress.py`, the wrapper
  (`e3q_c3dgs_run.py`) replaces `torch.linalg.eigh` and `torch.Tensor.det` with chunked versions built on
  `bench/gn/batched.py`'s `batched_linalg`:
  - at most **8,192 matrices per call**;
  - on a backend refusal, the batch is **halved**, down to one matrix;
  - **every reduction is recorded** (`linalg_fallbacks`).

  Covering `det` as well as `eigh` was Dace's decision after the diagnosis above. An input that is not a single
  batch of matrices (`[N, n, n]`) passes through unchanged.
- **C3DGS's source is not edited.** `compress.py` still runs as `__main__`, with the same arguments.
- **What is computed does not change.** Each matrix is decomposed independently, so chunking does not change what is
  computed. Two caveats:
  - a chunk of one matrix may take torch's unbatched path, a different algorithm for that matrix;
  - either way, the replacement is **recorded as a deviation** in each run's record.
- **A report-only check** runs on each chunked call. It takes a random sample of up to 4,096 of the actual input
  matrices (seed 0, from a separate generator, so C3DGS's own random stream is untouched) and compares the chunked
  GPU results with a float64 CPU reference:
  - for `eigh`: the largest absolute eigenvalue difference, the sample's largest absolute eigenvalue (for scale), and
    the largest absolute entry of the float64 reconstruction residual of the chunked eigenpairs;
  - for `det`: the largest absolute determinant difference.

  No threshold attaches to it.
- **Batch sizes are recorded.** The wrapper also records each call's batch size, so attempt 2 measures the batch on
  train.
- **Everything else in Amendment 13 stands**, f included: a later failure is recorded, and every step that does not
  need its product still runs.

## Amendment 14 (2026-09-29, after E3q's results and before any E3r code)

E3q has closed (FINDINGS section 14, `6568cf25`, re-checked by `bench/gn/check_s14.py`). The C3DGS arm's integration
design is `kaggle/E3_C3DGS_DESIGN.md` (`cab8d1d3`), which recommends a pilot before the arm's pre-registration.
This amendment pre-registers that pilot, **E3r**, and records the method extension it exercises. G0, G1, G2a, H2b,
G2c, E2b's criteria and Amendments 1-13 are unchanged.

### a. Scope

- **E3r is an engineering pilot of the C3DGS host. It is exploratory and has no verdicts.** It measures what the
  arm's pre-registration needs:
  - C3DGS's rate range under two knobs;
  - how much of the metric the colour-quantized splats carry;
  - whether GN-VQ with the floor runs inside C3DGS end to end, and what it costs.

  No claim about the method rests on its numbers. In particular, the GN-VQ row against C3DGS's own row at the same
  settings is reported as an engineering number, not as a comparison.
- **Scenes: train and bicycle**, both development scenes (Amendments 7 and 9), with INRIA's 30k checkpoints through
  E3p's pinned archive members (Amendment 12 a), and their datasets through the downloaders runs 4 and 5 used.
  - **Untouched:** the gate scenes of the planned arm (`kaggle/E3_C3DGS_DESIGN.md` section 8: bonsai, counter,
    kitchen, room and truck on INRIA checkpoints, and Deep Blending's drjohnson and playroom) and the other INRIA
    scenes. E3r fetches, loads, renders and measures nothing of theirs.
- **The host is E3q's:**
  - C3DGS at `2a234af55fbe8b90c8829c1436ce80088c4b622b`, built into the session's Python as Amendment 13 b sets
    out, with its two fallbacks;
  - its `compress.py` run unchanged through E3q's wrapper, with Amendment 13 g's chunked `eigh` and `det`;
  - its outputs decoded by `npz2ply.py` and evaluated with protocol ii (Amendment 12 a) against the uncompressed
    model measured in the same session.
- **The build and the jobs.** C3DGS is built once per session, before the scene jobs. The two scene jobs then run
  in parallel, one per T4.

### b. A method extension for this host, planned for the arm's pre-registration

- **Why:** C3DGS vector-quantizes all 48 colour values per splat, the DC coefficient included
  (`color_compress_non_dir = True`, its default and published setting). Its DC-excluded setting looks broken at
  `2a234af5` (`kaggle/E3_C3DGS_DESIGN.md` section 2, read from the code, not run). The frozen metric covers bands
  1-3 only (15 x 15; Amendment 11 b), so it has no term for a change in DC.
- **What:** the GN metric extends from 15 x 15 (bands 1-3) to 16 x 16 (bands 0-3), by the same derivation.
  - The same render, probes and per-view weights `s_iv`, with `y` the 16 basis values at `d_iv`:
    `M_i = sum_v s_iv y(d_iv) y(d_iv)^T`.
  - Its lower-right 15 x 15 block is the frozen metric, entry for entry.
  - The floor becomes `M_i + rho * tr(M_i) / 16 * I`, and the ridge `mu = eps * tr(sum M_k) / 16`.
  - The cross-validation grid {0, 1e-3, 1e-2, 1e-1, 3e-1, 1, 3} and its procedure are unchanged (Amendments 11 b
    and 12 b).
- **How GN-VQ sits in this host** (the pilot's definition; the arm's pre-registration may change it):
  - **Where:** the colour call of C3DGS's `vq_features`, replaced in the wrapper's process (C3DGS's source stays
    unedited). C3DGS's own `vq_features` runs first, unchanged, so the global random streams advance exactly as in
    C3DGS's own run. Its codebook and labels are GN-VQ's warm start.
  - **Which splats:** the splats C3DGS quantizes in that run, after its pruning, with colour importance at or below
    the threshold.
  - **Their values:** C3DGS's quantizer input (`get_features`, already int8-fake-quantized; 48 values, index
    `k * 3 + channel`).
  - **The variant:** E2's GN-VQ (eps = 1e-2, at most 20 iterations, the 1e-3 relative-drop stopping rule, the clip
    to the warm-start range with per-cluster acceptance), with the floored 16 x 16 metric.
  - **The codec's quantizer:** C3DGS's per-tensor int8 quantization of the colour table, DC and AC separately, with
    the scale and zero point its two fake quantizers hold at injection. The final exact assignment is against that
    dequantized codebook. The scales C3DGS actually writes are recorded next to them, because its observers keep
    updating afterwards.
- **Selection of `rho`: SH-only cross-validation,** as the design doc recommends (its section 3, option a):
  - **The splats:** those quantized in C3DGS's own run at K = 4,096 and the default threshold (c.i's probe run).
  - **`M_even`:** the 16 x 16 metric over the even-indexed train views (probe seed 0).
  - **Scoring:** for each `rho`, GN-VQ from that run's recorded warm start, scored by the render-vs-render dMSE,
    clamped, on the odd-indexed train views:
    - the variant replaces those splats' 48 colour values with the dequantized codebook at their labels;
    - the reference has every splat's colour at C3DGS's quantizer input;
    - the geometry is the checkpoint's, and the renderer is gsplat's.
  - **`rho_cv`** is the lowest score; a tie goes to the smaller `rho`.
  - **The recorded choice:** SH-only scoring, not the full C3DGS pipeline.
- **The final codebook** is computed inside the injected run itself, at `rho_cv`, with the full-train-view 16 x 16
  metric, from that run's own warm start, on that run's own set of quantized splats. How that set differs from the
  probe run's is recorded.
- **The pilot implements and exercises the extension, and nothing is concluded from it.** Whether the arm uses it
  is for the arm's pre-registration.

### c. What the pilot measures, per scene

Every C3DGS run is `compress.py` with C3DGS's defaults except where stated, through the wrapper. Each run reports:
- the `.npz`'s bytes, in MiB and MB;
- C3DGS's own PSNR / SSIM / LPIPS;
- protocol ii's PSNR / SSIM / LPIPS of the decoded model;
- C3DGS's `times.json` parts (clustering among them), the wall time and the peak GPU memory;
- the number of pruned, kept and colour-quantized splats.

1. **C3DGS's baseline without fine-tuning at K in {1,024, 4,096, 16,384, 65,536}** (`--color_codebook_size`).
   - The K = 4,096 run is C3DGS's default and is the **probe run**. Its colour-quantizer input, its masks, codebook,
     labels and quantizer state are recorded for (iii) and (iv).
2. **The colour-importance threshold as a second rate knob:** `color_importance_include` = 0.6e-6 x 3^j,
   j = -2, ..., 2 (the default 0.6e-6 and two tripling steps each way), at K = 4,096 without fine-tuning.
   - The default point is (i)'s probe run.
   - Chosen by Dace (2026-09-29); the design doc named the knob without values.
   - Per (e), this runs **on train only**.
   - The aim is to see which knob gives enough rate range for BD-rate. The report gives each knob's byte range and
     PSNR range. No criterion attaches to them; the arm's pre-registration chooses.
3. **The colour-quantized splats:**
   - their number (and the pruned and kept numbers) in the probe run;
   - their share of the total `tr(M_i)` over all the checkpoint's splats, under the full-train-view 16 x 16 metric;
   - the same share under its 15 x 15 block (the frozen metric).
4. **GN-VQ with the floor, injected, at K = 4,096, default threshold, without fine-tuning, end to end:**
   - the row's measurements as above;
   - `rho_cv` and all 7 cross-validation scores;
   - the GN-VQ runs' iterations and times;
   - the injected set's difference from the probe run's;
   - the quantizer scales at injection and at write;
   - its time.

   Two report-only checks come with it:
   - the lifted check (Amendment 3's criterion, 10,000 splats) on the final codebook;
   - a calibration: the predicted dMSE `P` from the even-view 16 x 16 metric against the measured unclamped dMSE on
     the even train views, for the `rho_cv` cross-validation codebook. This exercises the DC terms.
5. **Train only: the same injected run with C3DGS's 5,000-iteration fine-tuning.** It checks that the pipeline
   completes and that the labels survive: the colour indices C3DGS holds just before it writes must equal the
   injected ones. It records how far fine-tuning moved the injected codebook, and gives its size, C3DGS's metrics
   and protocol ii. No baseline with fine-tuning runs in E3r.

### d. Failures

- **A failure is recorded, and the rest still runs.** A step that fails, out of memory or otherwise, is recorded
  with its error, and every step that does not need its product still runs. A failed GN pass leaves (i) and (ii); a
  failed injected run leaves every baseline row.
- **One fallback, fixed now:** a C3DGS run that fails out of GPU memory is retried once with `--data_device cpu`
  (C3DGS's own option: the images stay in host memory). The retry is recorded as a deviation. C3DGS has never run on
  bicycle's 6,131,954 splats.
- **The deadline.** A job starts no new C3DGS run once the session's deadline, less a reserve for protocol ii and
  the bundle, has passed. A run not started is recorded with that reason. The job resumes from the notebook's own
  output, and every row resumes on its own.
- **The order within a job** puts what the arm needs most first:
  1. the probe run;
  2. the harness phase (runner, the uncompressed model's protocol ii, the GN passes, (iii), the cross-validation);
  3. the injected run(s);
  4. the other K;
  5. the thresholds;
  6. protocol ii of every decoded row.

### e. The runtime estimate, before any E3r code

`bench/gn/e3r_estimate.py` builds it only from E3q's, E3p's and E2c's committed files. It is an estimate, not a
measurement. C3DGS's runs are taken as flat to linear in the splat count, its colour clustering as flat to
proportional in K, and the 16 x 16 GN-VQ as 1 to 136 / 120 times the 15 x 15 cost.

| Job | Estimate |
|---|---|
| train | 5,362-8,309 s |
| bicycle, (ii) included | 10,735-46,922 s (3.0-13.0 h) |
| bicycle, without (ii) | 9,247-38,037 s |
| session setup (restore, install, build) | 385 s |

- **(ii) on both scenes exceeds one session.** Its upper end, 13.0 h for bicycle alone, is above Kaggle's 12 h
  session, so (ii) runs on train only. That is the rule this request set.
- **With both jobs in parallel,** the session is estimated at 2.7-10.7 h.
- **What is not estimated:** C3DGS on bicycle has never run, so its memory is not estimated either. The deadline
  and resume in (d) cover the upper end.

### f. Note (2026-09-29, before any E3r code is committed and before any E3r run)

**What building E3r showed.** C3DGS's `compress.py` sets no seed. Its `render.py` calls `safe_state`
(`utils/general_utils.py`), which seeds `random`, `numpy` and `torch` with 0; `compress.py` does not. And torch's
default generator starts from a different seed in every process: two fresh processes gave different
`torch.initial_seed()` values locally, under torch 2.11 on the CPU.

- **The consequence.** Two C3DGS runs draw different random batches. That holds for any two runs: a baseline and
  an injected run, or two baselines.
- **What that does to b.** Its statement that running C3DGS's own `vq_features` first makes "the global random
  streams advance exactly as in C3DGS's own run" holds within one run, but pairs nothing across runs. The same
  goes for `kaggle/E3_C3DGS_DESIGN.md` section 2's "the geometry VQ that follows draws the same batches in both
  arms".

**For E3r:**
- **Every run is seeded.** The wrapper seeds `random`, `numpy` and `torch` (all devices) with 0 before it runs
  `compress.py` (`--seed 0`): the seeds of C3DGS's own `safe_state`. This covers every E3r run, baseline and
  injected alike. It is recorded as a deviation in each run's record. C3DGS's source is still not edited.
- **The pairing can still break.** GPU atomics can make two seeded runs differ: C3DGS's scatter-based codebook
  updates, and the backward pass of its sensitivity computation, which sets the keep thresholds' inputs. The pilot
  already records how much:
  - the injected run's quantized set against the probe run's (c.iv);
  - every run's geometry-table SHA-1.

  Equal SHA-1s mean the geometry VQ was reproduced.
- **A CPU check:** a stand-in with C3DGS's call structure, fake quantizers and random streams gives identical
  outputs across processes once seeded, and identical outputs with and without the observe and record hooks
  (`bench/gn/test_gn.py`).
- **The rest of Amendment 14 stands.** This changes neither its grids nor its order, and E3q's runs (Amendment 13)
  were unseeded.

### g. Note (2026-09-29, after E3r's code was pushed at `290e62f5` and before any E3r run): a memory check restricts bicycle

**The order of events.** Dace asked for a GPU-memory check before E3r was pushed. The request reached this session
after the push, so this note follows the code it constrains. No E3r run exists, and nothing has run on Kaggle.

**The check** (`bench/gn/e3r_memory.py`; its numbers are in `kaggle/gn_e3r_memory/e3r_memory.json`) sizes, from the
code, what each step allocates on the GPU. The inputs are the pinned train and bicycle checkpoints and their
`cameras.json`, fetched locally, with SHA-1s equal to E3p's. Every figure below is in 10^9 bytes.

- **The 16 x 16 metric:**
  - it takes 544 bytes per splat, float32 and packed (136 values), as stored;
  - the GN pass's accumulator takes 628 bytes per splat, for every splat;
  - the colour-quantized splats need the metric in this host. Their count is not known before C3DGS runs, and
    the only bound the checkpoint gives is the whole model: on bicycle, 6,131,774 of 6,131,954 splats touch a
    tile in some train view. So one device copy is at most 3.34 GB on bicycle.
- **C3DGS's own peak.** It is the backward pass of its sensitivity computation (`compress.py` `calc_importance`)
  over its worst train view. The allocations that scale with the splat count total 1,850 bytes per splat:
  - the parameters and their gradients;
  - the fake-quantized features and masks;
  - the rasterizer's per-splat state;
  - its 75-float backward buffers;
  - the hooks' temporaries.

  On top of those come the images, which sit on the GPU with `--data_device cuda`, and the binning buffers, at
  36 bytes per tile instance. The tile instances were counted with the rasterizer's own formulas: at most
  6,254,053 per train view on train and 11,798,558 on bicycle.
- **The tie to E3q.** On train this accounting gives 4.068 GB against E3q's measured 4.551 GB, explaining 89.4%.
  The rest, 0.482 GB, is not attributed; scaled per splat, it is 470 bytes each.
- **C3DGS on bicycle:**

  | Images | From the code | With train's unexplained rest per splat |
  |---|---|---|
  | on the GPU (`--data_device cuda`) | 14.16 GB | 17.05 GB |
  | on the CPU (`--data_device cpu`) | 11.80 GB | 14.68 GB |

  This is before either process's CUDA context and before allocator fragmentation: E3p's bicycle job reserved
  15.18 GB with 11.51 GB allocated. The T4 has 15.64 GB.
- **E3r's own steps.** As `290e62f5` codes them, the cross-validation and the injection hold two copies of the
  metric, and `e2b.floored_metric` makes a float64 copy of the whole metric for its trace: on bicycle 12.57 GB
  plus a 6.67 GB transient, beyond the T4. With one device copy they fit:
  - the GN pass: 8.41 GB (E3p's measured 7.99 GB plus the extra width);
  - the cross-validation's GN-VQ: 8.06 GB, and its scoring 5.82 GB;
  - the injected run's colour step, with C3DGS's own state at that point: 11.78 GB with images on the GPU, or
    9.41 GB on the CPU.

  But C3DGS's sensitivity pass comes first in every C3DGS run.

**For E3r:**
- **Mitigations, method-neutral.** The cross-validation and the injection keep one device copy of the floored
  metric: E3p's `metric_store` layout, filled slice by slice with `e2b.floored_metric` itself, with the unfloored
  objective read from host memory. The reference colours stay in host memory, and the metric's buffer is released
  during the scoring renders. A CPU test shows GN-VQ's codebook, labels and report, `P` and the lifted check bit
  for bit as the full-copy path gives them. With these, every E3r step of its own fits on both scenes.
- **No method-neutral mitigation brings C3DGS itself under about 14 GB on bicycle.** Its allocations are its own,
  and its source stays unedited. `--data_device cpu` still leaves 11.80-14.68 GB.
- **So bicycle's C3DGS steps are restricted to train:** the probe run, the injected run and the other K
  (Amendment 14 c.i, c.iii and c.iv), as Dace set the rule.
  - Train keeps everything in c.
  - Bicycle keeps its runner, the uncompressed model's protocol ii and the two 16 x 16 GN passes, which measure
    the extension's time and memory at 6.13M splats.
  - Bicycle has no C3DGS row, no cross-validation, no trace share and no calibration.
- **What the arm inherits.** On this data, C3DGS does not fit a T4 at bicycle's size. The arm's gate scenes are
  at most 3,405,153 splats (drjohnson); their own checks belong to the arm's pre-registration.
- **The runtime estimate for this configuration** (`bench/gn/e3r_estimate.py`, `estimate_g`), an estimate:

  | Part | Estimate |
  |---|---|
  | train | 5,362-8,309 s, unchanged |
  | bicycle | 492-498 s |
  | the session | 5,747-8,694 s (1.6-2.4 h) |

  Amendment 14 e's table stays as it was estimated.
- **Everything else in Amendment 14 stands.**

### h. Note (2026-09-30, before any E3r run): a pruned-splat trace count

**What.** On train only, report-only, with no criterion. The count uses two things E3r already produces:
- the probe run's recorded prune mask: C3DGS's `color_importance_n <= prune_threshold`, with `prune_threshold` 0,
  as the hooks record it;
- the full-train-view 16 x 16 GN metric the harness computes.

From them it records:
- `n_splats`;
- `n_pruned`;
- `n_pruned_tr0`, the pruned splats with `tr(M16_i) == 0` exactly, on the stored float32 trace;
- `n_tr0_all`, all splats with `tr(M16_i) == 0`.

**Why.**
- **C3DGS's side.** C3DGS prunes the splats whose colour sensitivity is zero. Its sensitivity pass renders with
  `clamp_color=False`, so DC's gradient is the constant basis value times the sum of the splat's blending weights.
  It is therefore zero exactly when the splat has zero blending weight in every train view, under INRIA's
  rasterizer.
- **gsplat's side.** Its GN pass gives such a splat `tr(M) = 0`, under gsplat's rasterizer.
- **What the count shows.** It bears on rasterizer parity (`kaggle/E3_C3DGS_DESIGN.md` section 9, item 2), which
  nothing has measured. It is the agreement on which splats are visible at all, and nothing about render parity.
- **What limits it:**
  - C3DGS's pass renders its int8-fake-quantized opacity and scales (`compress.py` `calc_importance`), not the
    stored checkpoint that gsplat's pass renders;
  - gsplat's per-view weight `s_iv` is a 16-probe Hutchinson estimate. It is zero whenever every weight is zero, but
    could in principle vanish otherwise, through a cancellation across all probes or float32 underflow.

**One count suffices.** `tr(M16_i) = (16 / 15) tr(M15_i)` for every splat (the addition theorem; HANDOFF, E3r
decisions), so a trace that is zero under one metric is zero under the other.

**Where it does not run:**
- On **bicycle** it is `not_applicable`: bicycle has no C3DGS run (Amendment 14 g).
- If the probe run or the GN pass failed, it is `not_computed`, with the reason. It never stops the job.
- It uses the probe run's mask, not the injected run's, because GPU atomics may separate the two (Amendment 14 f).

**Nothing else in Amendment 14 changes:** no grid, order, row, step or estimate.

## Amendment 15 (2026-10-01, after E3r's results and before any E4p or E4 code)

E3r has closed: its bundle is committed unchanged in `kaggle/gn_e3r/gn3r/` (`9c28cc89`), and its numbers are in
FINDINGS section 15 (`2eb091f9`, re-checked by `bench/gn/check_s15.py`, `5fda2ea7`). Two preprints that overlap GN-VQ
have been read (`kaggle/RELATED_WORK_OGC.md`, `04577841`), and the C3DGS arm has been designed as E4
(`kaggle/E4_DESIGN.md`, `7a954b0d`). Dace's E4 decisions (HANDOFF, "Related work, paper direction and E4 decisions
(2026-10-01)", `6250c1d8`) supersede the design doc where the two differ. This amendment pre-registers **E4p, a pilot
on train**, and **E4, a gated comparison inside C3DGS on seven INRIA checkpoints**. G0, G1, G2a, H2b, G2c, E2b's
criteria and Amendments 1-14 are unchanged.

### a. Scope and motivation

- **The question.** Inside C3DGS, at its default operating point, does GN-VQ with the cross-validated floor
  (`rho_cv`) give better test-view quality than:
  1. the same GN-VQ without the floor (`rho` = 0, the unfloored Gram);
  2. OGC's released Gram VQ?
- **Against the unfloored Gram.** G2c passed with the floor, but E2c's gain over E2's GN-VQ was clear only on room
  (FINDINGS section 12). Whether the floor helps on new checkpoints was left to E3 (Amendment 11 f).
- **Against OGC.** arXiv 2609.28997 ("OGC") vector-quantizes C3DGS's colours under a per-splat Gram that equals our
  `M_i` in expectation, with no floor and a ridge toward the cluster mean in the update. It reports its gain inside
  C3DGS from one unseeded run per scene (`kaggle/RELATED_WORK_OGC.md` sections 2 b, 2 g and 3).
- **OGC's code** is `github.com/moholo-founder/ogc-3dgs` at `49ccae72e75eec9877354ed72074827531f7fd79`, under PolyForm
  Noncommercial 1.0.0. E4 uses it for noncommercial academic research.
  - The session clones it at run time and checks the commit; a mismatch stops before any row.
  - Its modules are imported from that clone. No file of it is copied into this repository or into a bundle.
- **Why one forked process, repeated.** E3r found that seeded C3DGS runs are not reproduced on the GPU:
  - all 10 runs' geometry SHA-1s differed;
  - C3DGS's own colour codebook, the warm start, differed from a bit-identical input;
  - so the injected row's +0.1268 dB at +1.485% bytes could not be read as GN-VQ's effect (FINDINGS section 15).

  E4 therefore computes all its rows inside one forked C3DGS process, which shares the warm start, the keep mask and
  the geometry VQ by construction (b). And it runs every scene in 3 independent processes, so that the bar (c) is
  set against the spread between processes.
- **Not in E4** (Dace, 2026-10-01): the held-out 90-degree arc protocol, and a ridge-toward-the-mean variant of
  GN-VQ. Of `kaggle/E4_DESIGN.md` section 2's two OGC context rows, only `lam` = 1e-6 runs, as the report-only row
  2b (b); the 512-entry row does not.

### b. Rows: one forked C3DGS process

**The process.** C3DGS at `2a234af5`, built and run as in E3r:
- Amendment 13 b's build, E3q's wrapper with Amendment 13 g's chunked `eigh` and `det`, Amendment 14 f's seeding;
- the scene's INRIA 30k checkpoint;
- K = 4,096 (`--color_codebook_size`), the default colour threshold (`color_importance_include` = 0.6e-6) and
  `--finetune_iterations 0`.

C3DGS's source is not edited. The hooks extend E3r's (`kaggle/e3r_hooks.py`):
1. C3DGS's own `vq_features` runs first, unchanged. Its codebook and labels go back to C3DGS, so C3DGS's own run
   proceeds as row 1.
2. At that colour call, the hooks compute rows 2-5 and 2b from the same inputs:
   - the quantizer input (48 values per splat, int8-fake-quantized, index `k * 3 + channel`);
   - the same quantized set;
   - the same 16 x 16 metric.

   Each row's codebook and labels are held.
3. C3DGS's geometry VQ runs once, after the colour step. Every row shares its codebook and indices.
4. When C3DGS's compression returns, the model, every fake quantizer's state (observers included) and the random
   states are copied to host memory. Every row is saved before any row is evaluated (d, "When results exist"):
   1. row 1 is saved with C3DGS's own `save_npz`, as its own run does;
   2. each other row is installed into the restored copy with C3DGS's own `join_features` and `set_color_indexed`
      and saved with its `save_npz`;
   3. then each row, row 1 included, is evaluated with C3DGS's `render_and_eval`.
5. Every row's `.npz` is decoded with `npz2ply.py` and evaluated with protocol ii (Amendment 12 a), one at a time.

**Checked in every process.** A failure is a bug, and that process's rows enter nothing:
- the keep mask and the quantized set are identical across the rows;
- the geometry SHA-1 (E3r's) is identical at every row's save;
- each row's colour indices just before it is written equal that row's labels.

**The rows,** all at K = 4,096:

| Row | Colour codebook | Start | Settings |
|---|---|---|---|
| 1 `c3dgs` | C3DGS's own `vq_features` | - | C3DGS's defaults |
| 2 `ogc` | OGC's `vq.gram_kmeans` on our 16 x 16 metric | its own | its defaults, as their C3DGS host calls it (below) |
| 3 `gnvq_rho0` | GN-VQ, unfloored | row 1's codebook and labels | `rho` = 0 |
| 4 `scalar` | GN-VQ with `M_i` replaced by `tr(M_i) / 16 * I` | row 1's | `rho` has no effect (below) |
| 5 `gnvq_cv` | GN-VQ with the floor | row 1's | `rho_cv` |
| 2b `ogc_lam1e6` (context) | as row 2 | its own | as row 2, but `lam` = 1e-6 |

- **GN-VQ (rows 3-5)** is the frozen method (Amendment 11 b) as Amendment 14 b ports it to this host:
  - E2's variant: eps = 1e-2, at most 20 iterations, the 1e-3 relative-drop rule, the clip to the warm-start range
    with per-cluster acceptance;
  - the 16 x 16 metric floored as `M_i + rho * tr(M_i) / 16 * I`;
  - the final exact assignment against the dequantized codebook of C3DGS's int8 colour-table quantizer at injection;
  - one device copy of the metric (Amendment 14 g).

  The cap stays at 20 iterations. All of E3r's GN-VQ runs reached it (FINDINGS section 15), so every run's iterations
  and stopping reason are reported.
- **Row 4.** With an isotropic metric, the floor multiplies every splat's metric and the ridge by the same 1 + `rho`.
  That changes no assignment, centroid, acceptance or relative drop, so row 4 runs at `rho` = 0.
- **Row 2, OGC's VQ, called as their C3DGS host calls it** (`hosts/c3dgs_run.py:50-62` at `49ccae72`):
  `gram_kmeans(X, G, 4096, metric="gram", iters=15, device="cuda", chunk=100000)`, with `lam` and `seed` left at the
  function's defaults, 1e-3 and 0 (`vq.py:17`).
  - **The inputs and outputs:**
    - `X` is the quantizer input reshaped to `[n, 3, 16]`;
    - `G` is our 16 x 16 metric of the same splats, unpacked (`[n, 16, 16]`, float32, in host memory);
    - the codebook goes back as `C.permute(0, 2, 1).reshape(K, 48)`, and its assignment as the labels.
  - **As in their host,** the codebook reaches C3DGS unclipped and without a final assignment against the int8
    table. C3DGS's quantizer acts on it at save.
  - **Recorded why:**
    - **`lam` = 1e-3:** every released caller leaves it at 1e-3, their C3DGS host included. The code's comment says
      the ridge keeps codewords from saturating C3DGS's int8 quantizer (`vq.py:63-68`). The paper's text states 1e-6
      (p. 14; `kaggle/RELATED_WORK_OGC.md` section 2 b).
    - **15 iterations:** their host's default (`--lloyd_iters`). The function's own default is 20.
    - **Its own init:** points sampled in proportion to `tr(G_i)` (`vq.py:31-33`). `gram_kmeans` takes no initial
      codebook, and E4 does not modify their code. So row 2 differs from row 3 in init and stopping as well as in
      the regulariser: row 5 against row 2 compares the two released methods, not a ridge against a floor.
    - **Seed 0:** the function's default. It draws from its own generator, so C3DGS's global streams are untouched.
    - **Our metric, not their `A_i`:** our 16 x 16 `M_i` equals their S2 Gram in expectation
      (`kaggle/RELATED_WORK_OGC.md` section 3). Row 2 therefore reproduces their VQ, not their statistics pipeline.
      E4p measures how far the two Grams differ on train (f).
    - **CUDA and chunks of 100,000:** their host's. The function's defaults are `mps` and 150,000.
- **Row 2b, `ogc_lam1e6`, a context row, report only.** It is row 2 with `lam` = 1e-6, the value the paper's text
  states (p. 14), and it enters no primary difference.
  - **Why:** which ridge produced their tables, the paper's 1e-6 or the code's 1e-3, is unknown
    (`kaggle/RELATED_WORK_OGC.md`, open question 1).
  - **No 512-entry row** runs.
- **`rho_cv`, chosen once per scene from a probe run.**
  - **The probe run** is C3DGS's own run at K = 4,096 and the default threshold, seeded 0, with E3r's `--record`. It
    is not one of the three processes.
  - **The selection** is Amendment 14 b's SH-only cross-validation on held-out train views:
    - the probe run's quantized set, quantizer input and codebook;
    - `M_even`, the 16 x 16 metric over the even-indexed train views;
    - GN-VQ from the probe's codebook at each `rho` of {0, 1e-3, 1e-2, 1e-1, 3e-1, 1, 3} (Amendments 11 b, 12 b);
    - each scored by the clamped render-vs-render dMSE on the odd-indexed train views.

    `rho_cv` is the lowest score; a tie goes to the smaller `rho`. No test view enters the selection.
  - **Every process uses that `rho_cv`.** Row 5's codebook is computed inside each process, from that process's
    row 1, with the full-train-view 16 x 16 metric (Amendment 14 b).
  - **If `rho_cv` = 0,** row 5 is row 3 by definition and is not run again. Row 3's measurements stand for row 5's
    wherever row 5 is named.
- **The metric** is computed once per scene by the harness (E3r's 16 x 16 GN passes, probe seed 0). Every process
  uses it.
- **Three processes per scene:** independent C3DGS processes seeded 0, 1 and 2. Seeding pairs nothing on the GPU
  (FINDINGS section 15); distinct seeds make the independence explicit. Each process runs every row.

### c. The primary (E4) and its bar

**The measure:** protocol ii's test-view PSNR (Amendment 12 a, as E3p-E3r computed it) of the decoded `.npz`. Rows at
K = 4,096, the default threshold, without fine-tuning.

**Two co-primary differences,** within process `p` of scene `s`:
- `D1_sp` = PSNR(`gnvq_cv`) - PSNR(`gnvq_rho0`);
- `D2_sp` = PSNR(`gnvq_cv`) - PSNR(`ogc`).

If `rho_cv` = 0 on a scene, `D1_sp` = 0 in all three of its processes, and the scene does not count as positive for
D1.

**For each difference D, over the n scenes run (d):**
- the scene mean `D_s`: the mean of `D_sp` over the scene's 3 processes;
- the mean over scenes `D_bar`: the mean of `D_s` over the n scenes;
- the within-scene variance `v_s` = sum over `p` of (`D_sp` - `D_s`)^2 / 2;
- `SD_pool` = sqrt(mean of `v_s` over the n scenes). Every scene has weight 1 (2 degrees of freedom each). A scene
  where D1 is 0 by rule enters with `v_s` = 0;
- `SE_noise` = `SD_pool` / sqrt(3 n).

**D passes if all three hold:**
1. `D_bar` > 0;
2. `D_s` > 0 on at least ceil(0.7 n) scenes: 5 of 7 if all seven run (5 of 6, 4 of 5);
3. `D_bar` > 2 x `SE_noise`.

**E4 passes if D1 and D2 both pass.**
- **At least 5 scenes:** if fewer than 5 scenes run (n < 5, after d's drops), E4 is `incomplete`, never `pass`,
  whatever D1 and D2 show.
- **Both are reported whatever the outcome,** with every part: each `D_sp`, `D_s` and `v_s`, `D_bar`, `SD_pool`,
  `SE_noise` and the count of positive scenes.
- **Rounding:** differences are rounded to 9 decimals before they are compared, as in run 4 and G2c. Every
  comparison in this section is strict.
- **`incomplete`:** a primary row (rows 2, 3 and 5, measured with protocol ii) missing in any process of a scene that
  was not dropped (d), after d's one rerun, makes E4 `incomplete`. Verdict order: `incomplete` > `fail` > `pass`.
- **What `SE_noise` measures:** the spread between processes of one scene (warm start, geometry, GPU atomics). It does
  not treat the scenes as a sample of scenes; condition 2 is the across-scene requirement.

### d. Scenes, memory and the header-read rule

- **Scenes:** INRIA's official 30k checkpoints of bonsai, counter, kitchen, room, truck, drjohnson and playroom
  (`<scene>/point_cloud/iteration_30000/point_cloud.ply`, with `cameras.json` and `cfg_args`, in Amendment 12 a's
  archive). Each member is pinned from the archive's zip directory (offset, sizes, CRC32) and checked on fetch, as in
  Amendment 12 a. The pins are recorded in g.2's note, before any E4p code.
- **Disclosure.**
  - E2 and E2c used bonsai, counter, kitchen, room and truck, and G2c gated on them, with this project's gsplat MCMC
    1M checkpoints (Amendment 7 d, Amendment 11 a) and measurements on their test views.
  - E4's checkpoints are INRIA's, which this project has not fetched, loaded or rendered (Amendments 12 a, 13 a,
    14 a).
  - Nothing in E4 is tuned on these scenes. The method was fixed in Amendment 11 before E2c ran, and E4's rows, K,
    threshold and bars were not chosen from any result on them.
  - drjohnson and playroom have never been used.
- **Memory.**
  - Every C3DGS run starts with the images on the GPU (`--data_device cuda`).
  - A run that fails out of GPU memory is retried once with `--data_device cpu` (Amendment 14 d). The retry is
    recorded as a deviation, and the scene's later runs start on the CPU.
  - **A scene whose run also fails out of memory on the CPU is dropped before any of its results exist,** and n
    shrinks. The drop is reported with the step that failed.
- **When results exist.**
  - A scene's results are the test-view measurements and the bytes of its processes' rows.
  - So that a drop precedes them, each scene runs the probe run, the harness phase (the GN passes and the
    cross-validation), and the first process's colour steps and saves before any row of that scene is evaluated.
  - The probe run's own evaluations (C3DGS's and protocol ii) are deferred too, until after the first process's
    colour steps and saves. The probe is then evaluated from its decoded `.npz`: C3DGS's evaluation of the loaded
    `.npz`, and protocol ii. This differs from E3r's in-memory evaluation of its probe. Its measurements enter no
    difference and are reported as context.
- **Failures after results exist.** An out-of-memory failure in a scene's second or third process does not drop the
  scene. Which failures are rerun depends on what they lose:
  - **A failure that loses a primary row** (rows 2, 3 and 5, measured with protocol ii), out of memory or otherwise,
    reruns that process once, whole, with the same seed. If the rerun loses a primary row too, E4 is `incomplete`
    (c).
  - **A failure in a secondary** (fine-tuning, row 1, row 4, row 2b, the bytes and index measures, C3DGS's own
    evaluation) is recorded and not rerun, and it does not change the verdict.
- **The header-read rule** (written before the read).
  - Reading a scene's camera count, image sizes and splat count (from `cameras.json` and the `.ply` header), with no
    pixel, splat value, render or metric, does not count as touching the scene.
  - Deep Blending's two scenes are read this way after this amendment is committed (g.2).
  - A dated note then records their feasibility by Amendment 14 g's memory model (`bench/gn/e3r_memory.py`'s terms,
    as `kaggle/E4_DESIGN.md` section 6 applies them). The note changes no scene, row or bar. Whether a scene runs is
    settled by the memory rule above.

### e. Secondaries: descriptive, no bars

- **Fine-tuning:** on all 3 processes of every scene, for rows 1, 2 and 5.
  - **After the primary rows,** each of the three is restored from the copy with its own table and the copy's random
    states, then:
    1. fine-tuned with C3DGS's `finetune` (5,000 iterations);
    2. saved;
    3. evaluated by C3DGS;
    4. decoded and evaluated with protocol ii.
  - **Reported:** `ogc` minus `c3dgs`, and `gnvq_cv` minus `ogc`, after fine-tuning, per process, per scene and
    pooled, each with its `SE_noise` computed as in c.
  - **A caveat stated in advance:** resetting the random states pairs the camera order, but GPU atomics separate the
    rows during fine-tuning. These differences therefore carry run-to-run noise that the primary's do not.
- **Before fine-tuning,** computed as in c, each with its `SE_noise`:
  - **`ogc` minus `c3dgs`:** the replication of arXiv 2609.28997's pre-fine-tuning gain in its C3DGS host (its
    Table 1: +0.49 dB, the mean of 9 Mip-NeRF 360 scenes, one unseeded run each), with OGC's VQ on our metric and 3
    processes per scene. Four of E4's scenes (bonsai, counter, kitchen, room) are among those 9 (its Table 12);
    truck, drjohnson and playroom are scenes its host did not report;
  - **`gnvq_cv` minus `c3dgs`;**
  - **`ogc_lam1e6` minus `ogc`.**
- **Gram against scalar:** `gnvq_rho0` minus `scalar`, computed as in c, with its `SE_noise`.
- **Bytes and indices,** for every row, fine-tuned rows included:
  - the `.npz`'s bytes, in bytes, MiB and MB;
  - each array's compressed and uncompressed size inside the `.npz`;
  - the zero-order entropy of the stored colour-index array, in bits per index;
  - the number of distinct colour indices used.
- **Also reported:**
  - per row, the mean, SD and range over the 3 processes of protocol ii's PSNR / SSIM / LPIPS, C3DGS's own metrics
    and the bytes;
  - D1's and D2's SSIM, LPIPS and bytes, computed as in c;
  - GN-VQ's logging as in E3r;
  - each step's time and peak GPU memory.
- **The threshold-sweep BD, in a separate session after E4's primary.** Fixed now:
  - `color_importance_include` = 0.6e-6 x 3^j, j = -2, -1, +1, +2, at K = 4,096 without fine-tuning;
  - one forked process per scene and point, seeded 0, with rows 1-5 and the scene's `rho_cv` reused;
  - the j = 0 point is E4's process seeded 0;
  - BD-rate and BD-PSNR of `gnvq_cv` against `gnvq_rho0`, `ogc` and `c3dgs` over the five points: `.npz` bytes
    against protocol ii's PSNR, with Amendment 9 a's domain-scaled fit.

### f. E4p: the pilot on train, before E4

- **Train only,** a development scene (Amendment 9), with INRIA's checkpoint through E3p's pinned members.
  - E4p is exploratory: it has no verdict, and no claim about the method rests on it.
  - It runs before E4 (g).
- **What it runs,** in 3 processes:
  - everything in b;
  - c's measurements: each `D_sp`, `D_s`, `v_s` and `SD_pool` for D1 and D2, with no verdict;
  - e's fine-tuning, and e's other secondaries except the threshold sweep.
- **OGC's released code against their published train row** (report only).
  - Their paper publishes one per-scene train row, Table 19 (p. 22), uniform degree reduction of the official model,
    test PSNR in dB:
    - the full model: 21.79;
    - truncation / their projection at degree 2: 21.00 / 21.73;
    - at degree 1: 20.11 / 21.44;
    - at degree 0: 19.48 / 20.01.
  - E4p runs their released code for those rows (`run_exps.py`, stage `core`) on train, from the pinned clone, with
    their evaluation, and places the numbers next to Table 19's. This checks OGC's code. The replication of their VQ
    claim is e's pre-fine-tuning `ogc` minus `c3dgs`, not E4p.
- **Their exact S2 Gram against our 16-probe `M` on train** (report only).
  - **Their `A_i`:** from their released statistics code (`plugin.observation_gram`, S2 weighting, every 8th view
    held out), from the pinned clone.
  - **Ours:** the full-train-view 16 x 16 metric.
  - **Reported**, over the splats with `tr(A_i) > 0`:
    - the relative error sqrt(sum_i ||M_i - A_i||_F^2 / sum_i ||A_i||_F^2);
    - the median, 90th and 99th percentiles of the per-splat ||M_i - A_i||_F / ||A_i||_F;
    - the ratio of the total traces;
    - the number of splats where exactly one of the two traces is zero.
  - **What the error mixes:** the probes' variance with every other difference in `kaggle/RELATED_WORK_OGC.md`
    section 3's table (rasterizer, resolution, principal point, which splats accumulate).
- **What E4p may change.**
  - Only two things: the number of processes per scene, upward; and bug fixes.
  - Each such change is a dated note before any E4 code.
  - It cannot change E4's rows, scenes, metric or bars.

### g. Order

1. This amendment, committed alone (docs).
2. Deep Blending's header read (d) and its dated note, with the seven scenes' archive pins (d).
3. E4p's code, its tests and its dry run (on the CPU stand-in, `bench/gn/dryrun/fake_c3dgs/`).
4. The E4p run and its findings.
5. E4.

Kaggle titles: **"E4p C3DGS fork pilot"** and **"E4 C3DGS gate"**.

**E4 may span several Kaggle sessions.**
- Scenes are assigned to sessions in a dated note before any E4 run, from the feasibility note's estimates (d).
- A scene's probe run, harness phase and 3 processes run in one session.

### h. Unchanged

- The frozen method (Amendment 11 b), with Amendment 14 b's 16 x 16 extension and its placement in this host.
- Protocol ii (Amendment 12 a).
- Amendment 14's rules, unless stated above: the build (13 b), the chunked `eigh` and `det` (13 g), the seeding
  (14 f), the out-of-memory retry and the deadline (14 d), one device copy of the metric (14 g). A failure is
  recorded and every step that does not need its product still runs (14 d), within the drop and `incomplete` rules of
  c and d.

### i. Note (2026-10-01, after Amendment 15 was committed at `573142ac` and before any E4p code): the header read, the archive pins and Deep Blending's feasibility

**What was read, under d's rule.** Order step g.2; nothing else was fetched, decompressed or kept.
- **The archive's zip directory** (Amendment 12 a's archive; zip64, 117 entries, central directory at 14,660,617,193,
  13,708 bytes; 14,660,630,999 bytes). It matches E3p's pins: the archive size, the directory, and all six pinned
  bicycle and train members (`e3p_inria.check_directory`, no mismatch).
- **drjohnson and playroom only:**
  - `cameras.json`, fetched whole with `e3p_inria.fetch_member` (size and CRC32 checked). Only the camera count and
    each camera's width and height were kept; the file was deleted, and its poses were not used.
  - the `.ply` member, inflated one output byte at a time up to and including `end_header`, so no splat byte was
    decompressed. Only the vertex count, the property names and the header's size were kept.
- **Not read:** any `cfg_args` content, any image, splat value, render or metric. 16 HTTP requests, 11.2 s.
- **The scripts are scratch files, not committed:** `header_read.py`, `feas7.py` and `cost7.py` (this session's
  scratchpad, `note_i/`). Their outputs are quoted here; E4p's code will carry the pins.

**The pins** (method 8, deflate, for every member; offsets are the local headers'):

| Scene | Member | Local header offset | Compressed bytes | Bytes | CRC32 |
|---|---|---|---|---|---|
| bonsai | `bonsai/cameras.json` | 2,143,065,696 | 37,076 | 116,695 | `f963b75c` |
| bonsai | `bonsai/cfg_args` | 2,143,102,821 | 136 | 167 | `72f4cedf` |
| bonsai | `bonsai/point_cloud/iteration_30000/point_cloud.ply` | 2,146,082,330 | 260,603,022 | 308,716,644 | `3088ffa4` |
| counter | `counter/cameras.json` | 2,642,254,053 | 30,633 | 95,501 | `a3f7feee` |
| counter | `counter/cfg_args` | 2,642,284,736 | 135 | 169 | `271a40f7` |
| counter | `counter/point_cloud/iteration_30000/point_cloud.ply` | 2,644,544,174 | 261,431,049 | 303,294,620 | `f324e3ad` |
| kitchen | `kitchen/cameras.json` | 7,875,310,892 | 35,453 | 111,500 | `18babec2` |
| kitchen | `kitchen/cfg_args` | 7,875,346,395 | 137 | 169 | `fc9fc092` |
| kitchen | `kitchen/point_cloud/iteration_30000/point_cloud.ply` | 7,878,777,571 | 406,623,576 | 459,380,612 | `84ed81c5` |
| room | `room/cameras.json` | 9,529,779,210 | 39,535 | 124,668 | `57dae086` |
| room | `room/cfg_args` | 9,529,818,792 | 134 | 163 | `c6b59cd5` |
| room | `room/point_cloud/iteration_30000/point_cloud.ply` | 9,531,466,904 | 329,909,932 | 395,158,780 | `1a63439c` |
| truck | `truck/cameras.json` | 13,739,353,050 | 32,225 | 100,406 | `820f7d65` |
| truck | `truck/cfg_args` | 13,739,385,323 | 130 | 162 | `6c485142` |
| truck | `truck/point_cloud/iteration_30000/point_cloud.ply` | 13,741,446,521 | 550,481,900 | 630,225,580 | `44027887` |
| drjohnson | `drjohnson/cameras.json` | 3,123,184,169 | 33,890 | 105,635 | `bcf444d6` |
| drjohnson | `drjohnson/cfg_args` | 3,123,218,111 | 131 | 167 | `a9d24034` |
| drjohnson | `drjohnson/point_cloud/iteration_30000/point_cloud.ply` | 3,124,408,130 | 735,160,560 | 844,479,476 | `66dd518a` |
| playroom | `playroom/cameras.json` | 8,654,411,652 | 29,048 | 89,710 | `e0e302d1` |
| playroom | `playroom/cfg_args` | 8,654,440,751 | 131 | 165 | `0219f3f9` |
| playroom | `playroom/point_cloud/iteration_30000/point_cloud.ply` | 8,654,988,456 | 523,887,782 | 631,438,300 | `f8b2c7e2` |

- **Checks.** Every `.ply` size equals `kaggle/E3_SCOUTING.md` a's, and 1,525 bytes plus the count's digits plus 248
  bytes per splat gives its splat count exactly.
- **Deep Blending's two `.ply` headers:** INRIA's 62 float properties in INRIA's order, a 1,532-byte header, and
  `element vertex` 3,405,153 (drjohnson) and 2,546,116 (playroom), equal to the counts derived from the sizes.
- **The `cameras.json` SHA-1s:** drjohnson `f30d572a0de95ac42492811497ce5b5232cb4df6`, playroom
  `84615f7f2988cbdcbc4f4c4aa0b9d9e279693fd3`.

**Deep Blending's cameras:**

| Scene | Cameras | Image size (every camera) | Test views, every 8th |
|---|---|---|---|
| drjohnson | 263 | 1332 x 876 | 33 |
| playroom | 225 | 1264 x 832 | 29 |

- **The loaded size is taken as the `cameras.json` size.** `cfg_args` was not read (d's rule covers counts and sizes
  only). Both widths are below 1,600, so INRIA's `-r 1` and `-r -1` (`e3p_inria.inria_image_size`) both load this
  size. A larger reduction in `cfg_args` would only shrink every image term, so the figures below are upper ends in
  that respect. E4p's and E4's code read `cfg_args` and apply the size rule.

**Feasibility, by Amendment 14 g's model as `kaggle/E4_DESIGN.md` section 6 applies it** (an estimate, not a
measurement). In GB (10^9 bytes):
- **The sensitivity pass:** C3DGS's per-splat allocations (1,850 bytes per splat), the image state (28 bytes per pixel
  of the largest view) and the binning buffers (36 bytes per tile instance), plus the images (all views, float32 RGB)
  with `--data_device cuda`.
  - Tile instances are bracketed from the two measured scenes: 11.60 (bicycle) to 11.71 (train) per pixel, and up to
    6.09 (train) per splat.
  - The upper end adds train's unexplained 470 bytes per splat.
- **The colour step** adds the larger of our metric copy plus GN-VQ's update chunk (544 bytes per splat plus
  `e3r_memory.UPDATE_CHUNK_BYTES`, 922,746,880 bytes) and OGC's assignment chunk (100,000 x 4,096 float32 scores and
  their inputs, 1.76 GB), added to the upper end. That is conservative: the two peaks are not simultaneous.
- **"x 1.14"** is E3r's reserved-over-allocated ratio (5.38 / 4.71 GB). The T4 has 15.64 GB.
- **Sizes for the five other scenes** are the design's (ceil of the full size / 2, from runs 4-5's committed metadata).
  Their `cameras.json` was not read.

| Scene | Splats | Loaded size, views | Images on CUDA | Sensitivity, images on CUDA | Sensitivity, images on CPU | + colour step, CUDA / CPU | + colour step x 1.14, CUDA / CPU | Verdict |
|---|---|---|---|---|---|---|---|---|
| bonsai | 1,244,819 | 1559 x 1039, 292 | 5.68 | 8.70-9.29 | 3.02-3.62 | 11.05 / 5.38 | 12.60 / 6.13 | CUDA likely |
| counter | 1,222,956 | 1558 x 1038, 240 | 4.66 | 7.64-8.22 | 2.98-3.56 | 9.98 / 5.32 | 11.38 / 6.07 | CUDA likely |
| kitchen | 1,852,335 | 1558 x 1039, 279 | 5.42 | 9.57-10.44 | 4.15-5.03 | 12.38 / 6.96 | 14.11 / 7.93 | CUDA tight; CPU sure |
| room | 1,593,376 | 1557 x 1038, 311 | 6.03 | 9.70-10.45 | 3.67-4.42 | 12.24 / 6.21 | 13.96 / 7.08 | CUDA tight; CPU sure |
| truck | 2,541,226 | 979 x 546, 251 | 1.61 | 6.55-8.08 | 4.94-6.47 | 10.38 / 8.77 | 11.84 / 10.00 | CUDA likely |
| drjohnson | 3,405,153 | 1332 x 876, 263 | 3.68 | 10.50-12.36 | 6.82-8.68 | 15.14 / 11.45 | 17.26 / 13.06 | CUDA unlikely at the colour step; CPU fits |
| playroom | 2,546,116 | 1264 x 832, 225 | 2.84 | 8.02-9.33 | 5.18-6.49 | 11.64 / 8.80 | 13.27 / 10.04 | CUDA likely |

- **Against the design's table:** the five rows' sensitivity columns reproduce it exactly, as do kitchen's, room's
  and truck's colour-step columns. Bonsai's and counter's colour-step columns, bounded by OGC's chunk, read 0.01 GB
  lower in the last digit (11.05 against 11.06; 9.98 against 9.99): the design states that bound as 1.76 GB, and its
  unrounded value is not recorded.
- **drjohnson.**
  - Its sensitivity pass alone fits with images on the GPU: 10.50-12.36 GB, 11.97-14.09 GB x 1.14.
  - The colour step does not, at the upper end: 15.14 GB, 17.26 x 1.14, above the T4. The lower end is 13.28 GB,
    15.14 x 1.14, at the limit.
  - **So d's retry is expected to run there:** a process that runs out of memory at its colour step is retried with
    `--data_device cpu`, which the model puts at 11.45 GB (13.06 x 1.14). The scene's later runs then start on the
    CPU (d).
- **playroom:** 11.64 GB on CUDA (13.27 x 1.14), below kitchen's and room's.
- **By this model every scene fits with images on the CPU,** so no scene is expected to be dropped. Whether a scene
  runs is still settled by d's memory rule, not by this note.
- **What the model leaves out:**
  - tile instances on an indoor Deep Blending view: the per-pixel bracket comes from bicycle and train;
  - host memory: the images under `--data_device cpu`, the host copy of the forked state, and OGC's `G` (1,024 bytes
    per quantized splat, at most 3.49 GB on drjohnson);
  - the time the CPU fallback costs.

**Time per scene** (an estimate). The method is `kaggle/E4_DESIGN.md` section 7's:
- **The base:** E3r's measured train times (`kaggle/gn_e3r/gn3r/`), flat (lower end) to linear in the splat count
  (upper end), with C3DGS's evaluation and protocol ii scaled by test-view pixels.
- **Amendment 15's scope:**
  - six rows per process: three GN-VQ runs, and two OGC runs at 15 iterations taken at our per-iteration rate (an
    assumption);
  - the probe evaluated from its decoded `.npz`;
  - fine-tuning of rows 1, 2 and 5 in all 3 processes, each with its evaluation, decode and protocol ii.
- **Not included:** the saving when `rho_cv` = 0, an out-of-memory retry, and the session setup (396.0 s in E3r).

| Scene | Download, runner, GN passes, CV, probe (s) | One process (s) | Scene: the above plus 3 processes (s) | Hours |
|---|---|---|---|---|
| bonsai | 1,567-1,796 | 3,906-4,265 | 13,285-14,591 | 3.69-4.05 |
| counter | 1,515-1,722 | 3,484-3,807 | 11,966-13,142 | 3.32-3.65 |
| kitchen | 1,552-2,418 | 3,785-5,143 | 12,906-17,849 | 3.59-4.96 |
| room | 1,581-2,176 | 4,021-4,953 | 13,642-17,035 | 3.79-4.73 |
| truck | 1,374-2,963 | 2,322-4,814 | 8,339-17,403 | 2.32-4.83 |
| drjohnson | 1,470-3,965 | 3,113-7,027 | 10,810-25,045 | 3.00-6.96 |
| playroom | 1,434-3,028 | 2,817-5,317 | 9,885-18,979 | 2.75-5.27 |

In all, 80,834-124,045 s (22.5-34.5 GPU-hours), without the threshold sweep.

**This note changes no scene, row or bar** (d). The scenes' assignment to sessions is a later dated note, before any
E4 run (g).

### ii. Note (2026-10-01, after note i (`85b43cff`) and its scripts (`15f263a7`), before any E4p code): report-only measures

**Report only.** This note adds measures to E4p and E4. It changes no row, scene, metric, bar or verdict, and nothing
in it enters Amendment 15 c's primary. No E4p or E4 code or data exists. Items a, b, c and e apply to E4p and E4;
item d to E4p only. Below, "Amendment 15 c" and "Amendment 15 e" name the amendment's sections; a bare letter names
this note's items.

**The geometry the items share,** per scene, from the runner's train split (the cameras protocol ii uses, in COLMAP's
world frame, as E3p set it up; camera-to-world rotation `R_j` and centre `p_j`, OpenCV axes):
- **the scene centre `c`:** the least-squares point nearest the training cameras' optical axes, minimizing
  sum_j ||(I - d_j d_j^T)(c - p_j)||^2 with `d_j = R_j e_z` (closed form);
- **the up axis `u`:** the normalized mean of the training cameras' up vectors, `-R_j e_y`.
- **The centre's conditioning, reported per scene:**
  - the smallest eigenvalue of sum_j (I - d_j d_j^T), divided by the number of training cameras;
  - the minimum, median and maximum distance from `c` to the training camera centres;
  - the share of a's orbit camera centres farther from `c` than the farthest training camera. A rotation about an
    axis through `c` keeps each centre's distance to `c`, so this equals the test cameras' own share.

**a. Novel-direction fidelity.**
- **The cameras:** for each test camera, synthetic cameras orbited about the axis through `c` along `u` by
  `theta` in {-40, -20, -10, +10, +20, +40} degrees (right-handed about `u`): centre `c + R_u(theta)(p - c)`,
  rotation `R_u(theta) R`, the test camera's own intrinsics and image size. `theta` = 0 is the test camera itself.
- **The renders:** protocol ii's renderer and 8-bit quantization (Amendment 12 a), for the uncompressed model and
  every row of every process: rows 1-5 and 2b, and the fine-tuned rows 1, 2 and 5. Each row is its decoded `.ply`,
  as protocol ii reads it.
- **The measure:** per row and angle, the mean over the test cameras of the PSNR of the row's render against the
  uncompressed model's render at the same camera. There is no ground truth at `theta` != 0; this measures fidelity to
  the uncompressed model, which E4's question is about, and not image quality.
- **Reported per angle, the seven angles 0 included:** D1, D2 and Amendment 15 e's differences (`ogc` minus
  `c3dgs`, `gnvq_cv` minus `c3dgs`, `ogc_lam1e6` minus `ogc`, `gnvq_rho0` minus `scalar`, and after fine-tuning `ogc`
  minus `c3dgs` and `gnvq_cv` minus `ogc`), each with `D_sp`, `D_s`, `v_s`, `SD_pool` and `SE_noise` computed as in
  Amendment 15 c.
- **A limit stated in advance:** a synthetic camera can look where no training view did, and the uncompressed model
  can be poor there; the measure compares the codecs with that model, whatever it renders.

**b. Test views by distance to the training views.**
- **The angle of a test camera:** the smallest angle, seen from `c`, between its centre and any training camera's
  centre: min_j angle(`p_t - c`, `p_j - c`).
- **Terciles:** the test cameras sorted by that angle (ties by view index), split into three groups as
  `numpy.array_split` splits them.
- **Reported per tercile:** protocol ii's PSNR per row, and D1 and D2 with `D_sp`, `D_s`, `v_s`, `SD_pool` and
  `SE_noise` as in Amendment 15 c, over that tercile's views; the terciles' angle ranges.

**c. Splat direction coverage, from the full-train-view 16 x 16 metric.**
- **Per splat with `tr(M_i)` > 0:** the effective rank exp(H), with H the entropy of the eigenvalues of
  `M_i / tr(M_i)` (float64, negative eigenvalues set to 0 before normalizing; `bench/gn/batched.py`'s chunked
  eigendecomposition). It runs from 1 (one direction) to 16.
- **Reported per scene,** over all the checkpoint's splats with `tr(M_i)` > 0 and over the colour-quantized splats of
  the probe run:
  - the number of splats with `tr(M_i)` = 0, which are left out;
  - the effective rank's minimum, 10th, 25th, 50th, 75th and 90th percentiles and maximum;
  - the share of the total `tr(M_i)` carried by the lowest-rank tercile (splats sorted by effective rank, ties by
    index, split as in b above).

**d. A power check (E4p only).**
- **From E4p,** for D1 and D2 separately: the within-scene SD `s` over E4p's 3 processes (`sqrt(v_s)`, 2 degrees of
  freedom).
- **The smallest `D_bar` that Amendment 15 c's condition 3 lets pass** with n = 7 and 3 processes, if E4's
  `SD_pool` were `s`: 2 x `s` / sqrt(21). Conditions 1 and 2 set no such threshold.
- **If E4p's observed |`D_s`| is below it,** the report proposes a process count P, the smallest with
  2 x `s` / sqrt(7 P) < |`D_s`|. Adopting it is for a dated note before any E4 code (Amendment 15 f allows only an
  increase), which also restates Amendment 15 c's `SE_noise` with P in place of 3.
- **Limits:** `s` comes from one scene and 2 degrees of freedom; the check is a planning number, not a test. If
  `rho_cv` = 0 on train, D1 is 0 by rule and its check is not computed.

**e. Cost per row.** For every process, per colour row (C3DGS's own VQ, GN-VQ at `rho` = 0, the scalar weighting,
GN-VQ at `rho_cv`, OGC, OGC at `lam` 1e-6): the wall time, the peak allocated GPU memory, and the peak host RSS of the
C3DGS process and its children during that row's computation, with the RSS at its start. Reported per process and as
the mean and range over the processes, per scene. **Also a's fidelity renders:** their wall time per row and in total
(the uncompressed model's included), and their peak allocated GPU memory and peak host RSS (process and children).

**What this note does not change:** E4's rows, scenes, metric, bars, order and Kaggle titles; Amendment 15 d's
memory and failure rules; the secondaries of Amendment 15 e, which stay as it states them.

## Amendment 16 (2026-10-02, after E4p's results and before any E4 code ran on a gate scene, and before any E4q code)

E4p ran on Kaggle ("E4p C3DGS fork pilot"); its bundle is committed unchanged in `kaggle/gn_e4p/gn4p/` (`60c4839b`) and
FINDINGS section 16 reports it (`75c53e09`, re-checked by `bench/gn/check_s16.py`, `82d70578`). This amendment
withdraws E4 (a), pre-registers **E4q, an exploratory dissection on development scenes** (b), fixes two engineering
items (c), and states what is unchanged (d). G0, G1, G2a, H2b, G2c, E2b's criteria, E4p and Amendments 1-15 with their
notes are unchanged except for E4's withdrawal.

### a. E4 is withdrawn

- **When:** before any E4 code ran on a gate scene, and before any gate-scene data was read beyond note i's header
  read (the archive's zip directory; drjohnson's and playroom's camera counts, image sizes and `.ply` headers). The
  only C3DGS-arm code is E4p's, which runs on train alone (`kaggle/gn_e4p_scene.py`, `SCENES`). No pixel, splat value,
  render or metric of bonsai, counter, kitchen, room, truck, drjohnson or playroom has been read.
- **Why,** from E4p on train, a development scene (FINDINGS section 16):
  1. **D1 is about 0 on the standard test views:** +0.0007 dB with `SE_noise` 0.0020, one process of three negative.
  2. **D2 compares unequal effective codebooks at equal K.** OGC reseeds empty clusters at the points of largest
     distortion (`vq.py:74-84` at `49ccae72`) and used all 4,096 entries in every process. GN-VQ starts from C3DGS's
     own codebook and keeps its empty entries (`bench/gn/diagnostics.py:547`), and used 2,310-2,592. OGC's `.npz` was
     275,459 bytes larger. Equal K therefore equalizes neither the effective codebook nor the rate, so PSNR at equal K
     is the wrong primary for the comparison E4 was meant to make.
- **What is withdrawn:** Amendment 15 c (the primary, its bar and E4's verdict), the seven scenes of d as E4's scenes,
  e's E4 secondaries and E4's threshold-sweep session, g.5 and the session-assignment note, and the Kaggle title
  **"E4 C3DGS gate"**. E4 has no verdict, and no result will be reported as E4's. Note ii d's proposal (14 processes
  for D1) is not adopted.
- **What stands:** E4p (Amendment 15 f, notes i and ii) and its results; note i's pins and header read, as records.
- **The gate scenes stay untouched.** No code reads the seven scenes' members beyond note i's header read until a
  later amendment registers a gate on them.

### b. E4q: a dissection on development scenes (exploratory, no verdict)

**Purpose.** E4q measures which of OGC's differences from the frozen GN-VQ moves quality and rate inside C3DGS, and how
the rows compare at equal rate. It has no verdict, no bar and no gate; its purpose is to choose the gate hypothesis.
**The new gate is a later amendment,** written after E4q's findings and before any of that gate's code or data.
**Train and treehill can never be gate scenes.**

**Scenes.**
- **train:** INRIA's 30k checkpoint through E3p's pinned members, as in E4p.
- **treehill,** a development scene since Amendment 10, if it fits:
  1. **A header read under Amendment 15 d's rule:** the camera count and image sizes from its `cameras.json`, and the
     vertex count from its `.ply` header. Its three archive members are pinned (offset, sizes, CRC32) from the archive's
     zip directory. Both go in a dated note before any E4q code.
  2. **Feasibility in that note,** by Amendment 14 g's model as note i applied it. The colour-step term is the larger
     of our metric copy plus GN-VQ's update chunk, and OGC's assignment at chunk 25,000 (c) by E4p's measured
     decomposition: 4 x 25,000 x 4,096 x 4 bytes of score buffers, the chunk's inputs (25,000 x 304 x 4 bytes) and the
     codebook's device copies (5,767,168 bytes), 1,674,567,168 bytes in all (FINDINGS section 16). The reserved-over-
     allocated factor stays E3r's 1.14 (5.38 / 4.71 GB), because E4p's reserved figures are unusable (c).
  3. **The download path:** whether treehill's dataset can be fetched through E3p's download path (the code E3p and E4p
     fetch a scene's images and COLMAP model with), checked from that code and recorded in the note with the reason.
  4. **E4q runs on train only if treehill does not fit even with images on the CPU (2), or cannot be fetched through
     E3p's download path (3).** The note records which, and why. Otherwise treehill runs, starting with its images on
     the GPU (on the CPU if the model puts the GPU above the T4's 15.64 GB), under Amendment 15 d's out-of-memory
     retry.

**Per scene, before any fork process:**
- **as in E4p:** the probe run (C3DGS at K = 4,096 and the default threshold, seeded 0, `--record`, its evaluation
  deferred), E3r's harness phase (the runner, protocol ii of the uncompressed model, the 16 x 16 GN passes), and note
  ii's geometry, reference renders and coverage;
- **`rho_cv`** by Amendment 14 b's cross-validation, as in E4p. On train it is selected again from E4q's own probe run;
  whether it equals E4p's 1e-2 is reported;
- **`lam_cv`, OGC's ridge selected the same way:**
  - `lam` in {1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1};
  - for each, `gram_kmeans(X, G_even, 4096, metric="gram", iters=15, device="cuda", chunk=25000, seed=0, lam=lam)`,
    with `X` the probe's quantizer input reshaped to `[n, 3, 16]` and `G_even` the even-view 16 x 16 metric of the
    probe's quantized splats, unpacked;
  - each codebook through C3DGS's int8 table quantizer at the probe's colour step (`bench/gn/e3r.py`'s
    `C3DGSQuantizer`, as the `rho` cross-validation quantizes its codebooks, `kaggle/gn_e3r_scene.py:581`), with OGC's
    labels;
  - each scored by the clamped dMSE on the odd-indexed train views (`e3r.colour_dmse`, the `rho` cross-validation's
    function and views);
  - `lam_cv` is the lowest score; a tie goes to the smaller `lam`. No test view enters the selection.

**The rows of one fork process.** Amendment 15 b's fork: C3DGS at `2a234af5` unedited, K = 4,096, the process's colour
threshold, no fine-tuning; every row computed at the colour call from the same inputs, every row saved before any is
evaluated, Amendment 15 b's three checks at every save, every row decoded and evaluated with protocol ii and evaluated
by C3DGS's `render_and_eval`.

| Row | Colour codebook |
|---|---|
| `c3dgs` | C3DGS's own `vq_features` (Amendment 15's row 1) |
| `gnvq_cv` | the frozen GN-VQ at `rho_cv` (Amendment 15's row 5): the ladder's starting point |
| `lad_reseed`, `lad_init_tr`, `lad_clip_part`, `lad_no_clip`, `lad_ridge_mean`, `lad_iters15`, `lad_iters50`, `lad_no_final_int8` | the ladder, below |
| `lad_all` | the ladder's factors all at once, below |
| `ogc` | Amendment 15's row 2, at chunk 25,000 (c) |
| `ogc_lamcv` | `ogc` with `lam` = `lam_cv`; if `lam_cv` = 1e-3 it is `ogc` and is not run again |

**The dissection ladder.** Each row changes one factor of `gnvq_cv` toward OGC's VQ and keeps every other: the 16 x 16
metric floored at `rho_cv`; the ridge toward zero, eps = 1e-2; C3DGS's codebook and labels as the warm start; empty
clusters keeping their entries; the clip to the warm start's range with per-cluster acceptance; at most 20 iterations
with the 1e-3 relative-drop rule; the final exact assignment against C3DGS's int8 table. "The loop" is `gn_vq`
(`bench/gn/gn_vq.py`) as `gnvq_cv` runs it.

| Row | The factor | Exactly | Code |
|---|---|---|---|
| `lad_reseed` | reseed empty clusters, as OGC (`vq.py:74-84`) | After each update, its clip and acceptance: every cluster with no member in that iteration's assignment takes the quantizer input `x_i` of a splat of largest distortion, `D_i` = the floored-metric distance of `x_i` to its centroid in the codebook that assignment used; the empty clusters take the top `D_i` in `torch.topk`'s order, one splat each. A reseeded entry is not clipped (it is a data point, on the int8 grid by construction) and has no acceptance test (it has no members). Clusters with members but a zero summed metric keep their entries, as in the loop. | the loop; `diagnostics.direct_distance` for `D_i`; new: the reseed step |
| `lad_init_tr` | OGC's init (`vq.py:21, 31-33`) | The starting codebook is K splats' quantizer inputs, drawn without replacement with probability proportional to `tr(M_i)` + 1e-12 (the unfloored metric, as OGC is given it) from a `torch.Generator` seeded 0; the starting labels are one exact assignment to it under the floored metric (`diagnostics.assign_exact`). The clip range stays the range of C3DGS's codebook, as in `gnvq_cv`, so only the start changes. | the loop; new: the draw, and the clip range passed explicitly |
| `lad_clip_part` | the clip per part | The DC coordinates (the first 3 of the 48 values, `k` = 0) are clipped to the DC range of the warm start, and the 45 AC coordinates to its AC range; acceptance per cluster as in the loop. | the loop; new: per-coordinate bounds |
| `lad_no_clip` | no clip | `gn_vq(..., clip=False)`: neither the clamp nor the acceptance test. | the loop, its existing flag |
| `lad_ridge_mean` | OGC's regulariser (`vq.py:63-73`) in place of the floor | The metric is unfloored (`rho` = 0) in every assignment, the final one included. The update is `c = (sum M_i + r I)^-1 (sum M_i x_i + r xbar)`, with `r` = 1e-3 `tr(sum M_i)` / 16 per cluster and `xbar` the members' mean of `x`, in float64, in place of the loop's `(sum M_i + mu I)^-1 sum M_i x_i`, `mu` = 1e-2 `tr(sum M_i)` / 16. Clusters with a zero summed metric keep their entries, as in the loop. | the loop; new: a ridge-to-mean mode of `diagnostics.update_centroids` |
| `lad_iters15` | OGC's iteration count | at most 15 iterations; the 1e-3 rule kept | the loop, `max_iters` |
| `lad_iters50` | more iterations | at most 50 iterations; the 1e-3 rule kept | the loop, `max_iters` |
| `lad_no_final_int8` | no final assignment against the int8 table, as OGC's host | `gn_vq(..., final_quantized_assignment=False)`: the labels are the last iteration's; C3DGS still quantizes the table at its save. | the loop, its existing flag |

- **`lad_ridge_mean` changes two things that act as one regulariser:** the floor goes, and the ridge changes form
  (toward the cluster's mean, at OGC's 1e-3, in place of toward zero at 1e-2). It counts as two changes below.

**The combined row `lad_all`:** the loop with every OGC choice at once.
- **Exactly:** `lad_init_tr`'s start (the draw seeded 0, with one exact assignment for the starting labels);
  `lad_reseed`'s reseeding; `lad_no_clip` (no clamp, no acceptance test); `lad_ridge_mean`'s metric and update (the floor
  and the eps ridge both replaced by the ridge toward the cluster mean at `lam` 1e-3); exactly 15 iterations, with no
  relative-drop stop; no final assignment against the int8 table. In its place, one exact assignment against the
  returned float codebook, as OGC's last step (`vq.py:87`). Without it the labels would come from before the last
  update, a difference of structure rather than arithmetic. So OGC's sequence is followed: 15 times assign, update,
  reseed, then one assignment.
- **Purpose:** it validates the ladder. `lad_all` minus `ogc` is the residual that the listed factors do not explain:
  the implementation arithmetic. That covers the loop's exact assignment (the lifted float32 argmin with its float64
  guard, which keeps the current label unless another is strictly closer) against OGC's expanded float32 cost and plain
  argmin; the zero-trace splats (the loop gives them their L2-nearest entry, OGC's cost is 0 for every entry and its
  argmin takes the first); and the loop's float64 update on the GPU against OGC's float32 sums and float64 solve on the
  CPU, with its clamps (`vq.py:69-71`).
- **Reported:** `lad_all` minus `ogc` in every measure, as the other differences; and the labels that agree between
  `lad_all` and `ogc`, as a count and a fraction of the quantized splats, with the number of codebook entries both use.
- **`lad_all` is not a ladder variant for the selection below,** and it does not run at the sweep's other points.

**Processes.**
- **The default point (j = 0):** two processes per scene, seeded 0 and 1, each running every row above. The second
  process is for noise: each difference is reported per process and as `D_s`, `v_s` = (`D_0` - `D_1`)^2 / 2 (1 degree
  of freedom) and `SE_noise` = sqrt(`v_s` / 2).
- **The rate sweep, train only:** `color_importance_include` = 0.6e-6 x 3^j, j = -2, -1, +1, +2, at K = 4,096; one
  process per point, seeded 0, with the rows `c3dgs`, `ogc`, `ogc_lamcv`, `gnvq_cv` and the best ladder row; the j = 0
  point is the seed-0 default process. `rho_cv` and `lam_cv` are the default point's.
- **The best ladder row, fixed now:** the highest protocol-ii test PSNR at j = 0 among the eight single-factor ladder
  rows (`lad_all` excluded), as the
  mean of the two processes, rounded to 9 decimals; a tie goes to the row with fewer changes (`lad_ridge_mean` two, every
  other row one), then to the earlier row in the ladder's order. It is chosen among ladder rows whether or not it beats
  `gnvq_cv`.
- **Order within a scene:** the probe run and the selections, then the two default processes, then the sweep (the
  best ladder row needs the default point's results). Treehill runs on the second GPU.
- **BD, report only:** per row, `.npz` bytes against protocol ii's test PSNR at the five points; BD-rate and BD-PSNR with
  Amendment 9 a's domain-scaled fit (`g2.bd_rate_scaled`, `bd_psnr_scaled`), of every row against `gnvq_cv`, of `ogc`
  and `ogc_lamcv` against `c3dgs`, and of `ogc_lamcv` against `ogc`.

**Measures, per row and process (report only):**
- **E4p's per-row record:** protocol ii (PSNR, SSIM, LPIPS, per view), C3DGS's evaluation, the `.npz`'s bytes (bytes,
  MiB, MB), each array's compressed and uncompressed size, the index entropy and distinct indices, GN-VQ's iterations,
  stopping and last relative drops, the three checks, and the per-row time, GPU peak and host RSS.
- **Note ii's a, b, c and e** (d was E4's power check), with each difference computed as above: every ladder row minus
  `gnvq_cv`; `lad_all` minus `ogc`; `gnvq_cv` minus `c3dgs`; `ogc` minus `c3dgs`; `gnvq_cv` minus `ogc`; `gnvq_cv` minus
  `ogc_lamcv`; `ogc_lamcv` minus `ogc`.
- **Fidelity also as the PSNR of the pooled MSE:** per row and angle, 10 log10(1 / m), with m the mean over the test
  cameras of each render's MSE against the uncompressed model's (note ii a's 8-bit renders on [0, 1]); and its
  differences as above.
- **The quantizer state at every save:** each row's and the probe's DC and AC scale and zero point.
- **Each table's range against its int8 grid:** for every row's codebook as installed, the minimum and maximum of its DC
  values (the first 3 of 48) and of its AC values (the other 45), each part's grid at that save,
  [scale x (-128 - zero point), scale x (127 - zero point)], and the number of codebook values outside it.
- **Codewords used per row:** the distinct codebook entries among the quantized splats' stored indices, and so the
  empty entries.
- **The OGC chunk check** (c).

**Failures, memory and the deadline:** as in E4p (Amendment 15 d's out-of-memory retry, a failed row recorded and
every row that does not need it still run; no new C3DGS run after 11.5 h minus the 1,800 s reserve). E4q has no
primary row, so no failure reruns a process.

**Not in E4q:** fine-tuning; the rows `gnvq_rho0`, `scalar` and `ogc_lam1e6` (1e-6 is a point of the `lam` grid); any
gate scene; any verdict.

**Kaggle title "E4q C3DGS dissection"**; bundle `E4q_bundle.zip`, arcname `gn4q/`.

### c. Engineering

1. **The reserved-memory recording.** E4p's processes recorded a reserved peak below their allocated peak (FINDINGS
   section 16): the hooks reset the allocator's peak statistics at every row (`kaggle/e4p_hooks.py:139`) and fold
   only the allocated peak (`:130`). From E4q on, the hooks fold `torch.cuda.max_memory_reserved()` per row the same
   way, and the wrapper records the folded value beside the allocated one (`kaggle/e3q_c3dgs_run.py:305-308`).
2. **OGC's chunk is 25,000** in E4q and in any later gate run; OGC's call is otherwise Amendment 15 b's. The chunk
   only batches the assignment, and E4q measures whether that changes anything: on train, in the seed-0 default
   process, one more `gram_kmeans` call at chunk 100,000 and `lam` 1e-3 on the same inputs (not saved, not evaluated).
   Reported: whether its labels equal those at chunk 25,000 exactly; if not, how many differ (count and fraction) and
   the two codebooks' largest absolute difference. Neither result changes a row.

### d. Unchanged

- The frozen method (Amendment 11 b) with Amendment 14 b's 16 x 16 extension and its placement in C3DGS. Its global clip
  (`bench/gn/gn_vq.py:179`) stays: the per-part clip is the ladder's `lad_clip_part`, not a fix.
- Protocol ii (Amendment 12 a).
- Amendments 1-15 and their notes, except E4's withdrawal in a. E4p's results stand as FINDINGS section 16 reports them.

### e. The runtime estimate (before any E4q code; an estimate)

From E4p's measured train parts (`kaggle/gn_e4p/gn4p/`), by note i's method: train at E4p's times; treehill flat (lower
end) to linear in the splat count (upper end, 3,783,761 / 1,026,508 = 3.69), C3DGS's evaluation, protocol ii and the
fidelity renders scaled by test-view pixels; the ladder rows at E4p's GN-VQ rate (4.99 s per iteration), `lad_iters50`
from 20 to 50 iterations, `lad_all` at 17 (15 iterations, the starting and the final assignment); OGC at chunk 25,000
taken at E4p's chunk-100,000 time (26.5 s, an assumption); treehill's fetch from E3p's bicycle fetch scaled by the
`.ply` bytes, its download at E3r's bicycle download (290.9 s). The script is `bench/gn/e4q_estimate.py`, committed with
E4q's code.

| | train | treehill (2 default processes) |
|---|---|---|
| probe, harness, `rho` and `lam` cross-validation, note ii | 1,705 s | 1,794-5,522 s |
| one default process (13 rows) | 2,468-2,618 s (the seed-0 one, with the chunk check) | 2,390-9,362 s |
| the sweep's four points (5 rows each) | 3,816-4,348 s | |
| the scene | 10,432-11,263 s | 6,575-24,247 s |
| without C3DGS's evaluation of the 12 rows after row 1 | 7,987-8,818 s | 5,203-19,191 s |

- **One session:** with the scenes on the two GPUs and setup (429.0 s in E4p), 10,861-24,676 s, 3.0-6.9 h, inside
  the 11 h start cutoff; 4.7-9.9 GPU-hours.
- **Not included:** treehill on the CPU retry, the header read, and chunk 25,000's own speed.

### i. Note (2026-10-02, after Amendment 16 was committed at `1f0b7e15` and before any E4q code): treehill's header read, pins, download path and feasibility

**What was read, under Amendment 15 d's rule** (b.1): counts and sizes only. Nothing else was fetched, decompressed or
kept.
- **INRIA's archive's zip directory** (117 entries, central directory at 14,660,617,193, 13,708 bytes; 14,660,630,999
  bytes). It matches E3p's six pins and note i's 21 (Amendment 15 i): no mismatch.
- **treehill's `cameras.json`,** fetched whole with `e3p_inria.fetch_member` (56,201 bytes, CRC32 `fc3331eb`, both
  checked; SHA-1 `1dda79c011bc188d903852bc5758b0043d337316`). Only the camera count and each camera's width and height
  were kept; the file was deleted, and its poses were not used: **141 cameras, every one 5068 x 3326**, so 18 test
  views (every 8th).
- **treehill's `.ply`,** inflated one output byte at a time up to and including `end_header`: INRIA's 62 float
  properties in INRIA's order, a 1,532-byte header, **`element vertex` 3,783,761**, equal to the count
  `kaggle/E3_SCOUTING.md` a derived from the member's size, and header plus 248 bytes per splat equals the size.
- **Not read:** any `cfg_args` content, any image, splat value, render or metric. 10 HTTP requests to INRIA's archive.

**The pins** (method 8, deflate; offsets are the local headers'):

| Member | Local header offset | Compressed bytes | Bytes | CRC32 |
|---|---|---|---|---|
| `treehill/cameras.json` | 12,388,503,807 | 18,444 | 56,201 | `fc3331eb` |
| `treehill/cfg_args` | 12,388,522,302 | 137 | 171 | `1e467944` |
| `treehill/point_cloud/iteration_30000/point_cloud.ply` | 12,389,905,633 | 829,119,730 | 938,374,260 | `a9916ad2` |

**The download path (b.3): treehill can be fetched through it.**
- **From the code:** E3p, E3r and E4p fetch a scene's dataset with `gn_e2_scene.ensure_data`, which sends a MipNeRF360
  scene to `tilequant_run4.download_scene`: only `images/`, `images_<factor>/`, `sparse/` and `poses_bounds.npy` of the
  scene, read from the scene's zip with range requests. For treehill, `SCENE_META` names the zip `360_extra_scenes`,
  `MIPNERF360_ZIPS` gives its URL, and `mcmc.sh` gives the factor 4. It is the function run 4 fetched treehill with.
- **From the zip's central directory** (4,488,140,217 bytes, 1,278 entries; names and sizes only, 4 HTTP requests):
  the downloader's own pattern selects 286 members, all with `SCENE_META`'s bytes and image count: `images/` 141 files,
  1,288,424,692 bytes; `images_4/` 141 files, 128,303,200 bytes; `sparse/` 3 files, 39,353,154 bytes;
  `poses_bounds.npy`, 19,304 bytes.

**The loaded image size is not in what the rule lets this note read.** `cameras.json` records the full 5068 x 3326;
INRIA's loader reads the image set `cfg_args` names. The rows below take `images_4` at `-r 1`, as bicycle's pinned
`cfg_args` gives for a MipNeRF360 outdoor scene (`e3p_inria.CFG_ARGS`), at ceil(full / 4) = 1267 x 832, as bicycle's
`images_4` is (4946 x 3286 to 1237 x 822); and `images_2` as a sensitivity.

**Feasibility (b.2),** by Amendment 14 g's model as note i applied it (an estimate, not a measurement), in GB (10^9
bytes), x 1.14 for E3r's reserved-over-allocated ratio, against the T4's 15.64 GB. The colour-step term is the larger
of our metric copy plus GN-VQ's update chunk for every splat (2.98 GB) and OGC's assignment at chunk 25,000
(1,674,567,168 bytes, 1.67 GB): 2.98 GB.

| Loaded size | Images on CUDA | Sensitivity, images on CUDA | Sensitivity, images on CPU | + colour step x 1.14, CUDA (lower / upper) | + colour step x 1.14, CPU (upper) |
|---|---|---|---|---|---|
| `images_4`, 1267 x 832, 141 views | 1.78 | 9.25-11.42 | 7.47-9.64 | 13.95 / 16.42 | 14.39 |
| `images_2`, 2534 x 1663 (sensitivity) | 7.13 | 16.01-17.80 | 8.88-10.67 | 21.65 / 23.69 | 15.57 |

- **Verdict (b.4): treehill runs in E4q.** It fits with images on the CPU (14.39 GB at the upper end), and it can be
  fetched through E3p's download path.
- **It starts with its images on the CPU:** with them on the GPU the upper end, 16.42 GB, is above the T4 (the lower
  end is 13.95 GB). Amendment 15 d's retry rule then has no further fallback: a CPU run out of memory drops the scene
  before any of its results.
- **The fit rests on the `images_4` assumption.** E4q's code reads treehill's `cfg_args` and applies INRIA's size rule
  before treehill's first C3DGS run; if the loaded size is not 1267 x 832, the fit above was not shown (b.4), treehill
  is not started, and the reason is recorded. At `images_2` the CPU upper end is 15.57 GB, at the limit.
- **What the model leaves out,** as in note i: tile instances on a treehill view (bracketed from bicycle and train); the
  host memory (the images under `--data_device cpu`, 1.78 GB; OGC's `G`, 1,024 bytes per quantized splat; the forked
  state's copy); and the time the CPU images cost, which Amendment 16 e did not include.

**The scripts** are `kaggle/gn_e4q_note_i/header_read.py` (network, range requests only) and `feas.py` (offline), with
their outputs `header_read.json` and `feas.json`; they are committed after this note. **This note changes no rule,
row or scene.**

## Amendment 17 (2026-10-06, after E4q's results and before any E5p or E5 code)

E4q ran on Kaggle ("E4q C3DGS dissection"); its bundle is committed unchanged in `kaggle/gn_e4q/gn4q/` (`1d986d1a`) and
FINDINGS section 17 reports it (`290ca395`, re-checked by `bench/gn/check_s17.py`, `87275d9a`). This amendment retires
GN-VQ from any gate (a), registers a replication and dissection of OGC (arXiv 2609.28997) inside C3DGS: its rows (b), a
pilot on train, E5p (c), and a gate on the seven untouched scenes, E5 (d); and it fixes engineering items (e) and states
what is unchanged (f). The runtime estimate is g; host memory (h), failures before a gate scene's results (i) and the
Deep Blending data path (j) follow it. G0, G1, G2a, H2b, G2c, E2b's criteria, E4p, E4q and Amendments 1-16 with their notes are
unchanged except as stated here.

### a. GN-VQ is retired from any gate

- **When:** before any E5p or E5 code, and before any gate-scene data was read beyond Amendment 15 note i's header read.
  No pixel, splat value, render or metric of bonsai, counter, kitchen, room, truck, drjohnson or playroom has been read.
- **Why,** from E4q on train and treehill, development scenes (FINDINGS section 17):
  1. **OGC's lead over GN-VQ is codebook use, not GN-VQ's other choices.** OGC's choices made one at a time in GN-VQ's
     code move protocol ii by at most +0.0394 dB, and only the two that fill empty codebook entries (reseeding; OGC's
     trace-weighted start) move it by more than 0.0097 dB. With all of them (`lad_all`), GN-VQ's code comes within
     0.0013 dB (train) and 0.0009 dB (treehill) of OGC's own `gram_kmeans`, and with OGC's arithmetic it reproduces it
     bit for bit (`bench/gn/test_gn.py`). GN-VQ's floor adds 0.0007 dB (E4p).
  2. **At equal bytes on train GN-VQ loses to OGC:** BD-rate -14.42%, BD-PSNR +0.0228 dB for OGC against GN-VQ, with
     every sign holding under FINDINGS section 17's post hoc checks.
  3. **What GN-VQ contributes beyond OGC is the metric, which OGC's VQ already uses.** Post hoc on train, the 16 x 16
     metric against its trace is about two thirds of OGC's lead over C3DGS's own VQ.
- **So GN-VQ, frozen in Amendment 11 b, enters no gate from here on.** Its results stand as FINDINGS sections 8-17
  report them, and its code stays in the repository for those results.
- **The study continues as a pre-registered replication and dissection of OGC inside C3DGS:** whether OGC's VQ beats
  C3DGS's own at equal rate on unseen scenes, and whether its Gram metric is what does it.

### b. Rows: one forked C3DGS process

**The process,** as in E4p and E4q (Amendment 15 b, kept): C3DGS at `2a234af5` with Amendment 13 b's build, E3q's wrapper
with Amendment 13 g's chunked `eigh` and `det`, Amendment 14 f's seeding, the scene's INRIA 30k checkpoint, K = 4,096,
`--finetune_iterations 0`; C3DGS's own `vq_features` first, unchanged, as row 1; the other rows computed at that colour
call from the same inputs; C3DGS's geometry VQ once, shared; the copy; every row saved before any row is evaluated; each
row evaluated by C3DGS (with e.2) and, decoded, by protocol ii (Amendment 12 a). E4p's three checks hold in every
process, and a failed check makes the process's rows invalid.

**The rows,** all at K = 4,096 and the process's colour threshold:

| Row | Colour codebook | OGC's `metric` | What it is |
|---|---|---|---|
| `c3dgs` | C3DGS's own `vq_features` | - | C3DGS's VQ, the replication's baseline |
| `ogc_plain` | OGC's `vq.gram_kmeans` | `"plain"` | their Lloyd with the identity metric |
| `ogc_scalar` | OGC's `vq.gram_kmeans` | `"scalar"` | their Lloyd with `tr(G_i) / 16 * I` |
| `ogc_gram` | OGC's `vq.gram_kmeans` | `"gram"` | OGC's VQ, as E4q's `ogc` |

- **OGC's call, the same in all three rows but the metric:** `gram_kmeans(X, G, 4096, metric=m, iters=15,
  device="cuda", chunk=25000, seed=0, lam=1e-3)` from the clone at `49ccae72`, with `X` the quantizer input as
  `[n, 3, 16]` and `G` our full-train-view 16 x 16 metric of the same splats, unpacked (CPU float32). Their init (a draw
  in proportion to the trace of the row's metric), reseeding of empty clusters and final assignment are theirs, unedited.
  `lam` is their default (`vq.py:17`), which E4q's cross-validation chose on both development scenes.
- **What the three metrics are, read from `vq.py` at `49ccae72`:** `"gram"` uses `G_i` (`:22-23`); `"scalar"` uses
  `tr(G_i) / q * I` (`:25-26`, `:29`), with q = 16 here, so `tr(G_i) / 16 * I`, E4p's `scalar` metric; any other value
  uses the identity (`:27-29`), which their docstring calls `'plain'` (`:11`). The metric also sets the init's weights,
  the ridge's scale and the reseeding's distortion (`:30-33`, `:71`, `:77-84`), so each row is their whole algorithm
  under that metric.
- **Why not `"euclid"`:** their code has no such value; it would reach the identity branch only by falling through.
  `"plain"` is their name for that mode, so the row passes `"plain"`.
- **Our code, not theirs:** `kaggle/e4p_ogc.py`'s `ogc_codebook` takes a `metric` argument (it passes `"gram"` today,
  through `e4p.OGC_CALL`). OGC's code stays unedited and is never copied or vendored (PolyForm Noncommercial).
- **Not run:** GN-VQ in any form, and any `lam` other than 1e-3.

**Fine-tuning,** where c and d say: from the copy with the row's table and the copy's random states, C3DGS's
`finetune` for 5,000 iterations, saved, evaluated by C3DGS and by protocol ii, as Amendment 15 e did. The labels are
checked to survive.

**Measured per row and process (report only, beyond the primaries):** E4q's per-row record (protocol ii per view, C3DGS's
evaluation, the `.npz`'s bytes and per-array sizes, index entropy, codewords used, each table's range against its int8
grid, the quantizer state at the save, per-row time, GPU peaks allocated and reserved, host RSS, the checks and the
geometry SHA-1) and note ii's fidelity per angle as the mean PSNR and as the PSNR of the pooled MSE.

### c. E5p: the pilot on train (mechanics and timing, no verdict)

- **Train only,** INRIA's checkpoint through E3p's pinned members. E5p is exploratory: no verdict, and no claim rests on
  it.
- **Before the processes:** E3r's harness phase without the cross-validation (the runner, protocol ii of the
  uncompressed model, the full-train-view 16 x 16 GN pass) and note ii's geometry, reference renders and coverage. **No
  probe run:** nothing is selected on it, since no `rho` or `lam` is chosen.
- **Processes,** in this order:
  1. j = 0, seed 0, images on the GPU: the four rows, then fine-tuning of `c3dgs` and `ogc_gram`;
  2. j = 0, seed 1, **images forced onto the CPU** (`--data_device cpu`), to exercise e.2: the same;
  3. j = -1 and j = +1 (the colour threshold 6e-7 x 3^j, as E4q), seed 0, one process each: the four rows.
- **Reported:** everything b measures; for process 2, whether C3DGS's evaluation exists for every row, its fine-tuned
  rows included; the BD values d defines, on train's three points; costs and peaks per step, row and process.
- **What E5p may change,** each by a dated note before any E5 code: bug fixes, and process counts, upward only. It
  cannot change E5's rows, scenes, points, measures or bars.

### d. E5: the gate

**Scenes:** INRIA's official 30k checkpoints of bonsai, counter, kitchen, room, truck, drjohnson and playroom, with
Amendment 15 d's archive pins (note i), drop rule and header-read rule, kept as written. Disclosure as Amendment 15 d:
E2 and E2c used the first five with this project's own checkpoints; INRIA's have not been fetched, loaded or rendered;
drjohnson and playroom have never been used; OGC's paper reports bonsai, counter, kitchen and room in its C3DGS host
(its Table 12). Nothing in E5 was chosen on these scenes: the rows, K, the points, `lam` and the bars come from
OGC's code and paper and from E4p, E4q and E5p on train and treehill.

**Per scene:**
- before the processes, as c;
- **four processes:** j = 0 with seed 0, then j = 0 with seed 1, then j = -1 and j = +1 with seed 0, each with the four
  rows; fine-tuning of `c3dgs` and `ogc_gram` in both j = 0 processes;
- **memory,** by Amendment 15 d's rule: each scene starts on the device the feasibility note (e.3) gives; one retry with
  `--data_device cpu` on running out of GPU memory, after which the scene's later runs start on the CPU; a scene whose
  first process also runs out of memory on the CPU, before any of its results, is dropped and n shrinks. Every process
  saves all its rows before any is evaluated, so a drop precedes the scene's results;
- **the loaded size** is read from the scene's `cfg_args` and first image at run time and must be one the feasibility
  note covers; otherwise the scene is not started and is reported as dropped, with the reason.

**The two primaries,** per scene `s`, from protocol ii's test PSNR and the `.npz` bytes at the three points (j = 0 is
process 0's):
- **P1** = BD-PSNR(`ogc_gram` against `c3dgs`);
- **P2** = BD-PSNR(`ogc_gram` against `ogc_scalar`);
- with Amendment 9 a's domain-scaled fit (`g2.bd_psnr_scaled`) over the overlap of the two curves' byte ranges only.
  With three points per curve the fit is of degree 2, through every point (`g2`'s degree is the smaller of 3 and the
  points less one). A scene whose two curves share no byte range has no BD-PSNR for that primary and counts as not
  positive, with its value reported as missing.

**Each primary P passes if all three hold:**
1. its mean over the n scenes, `P_bar`, is > 0;
2. it is > 0 on at least ceil(0.7 n) scenes (5 of 7, 5 of 6, 4 of 5);
3. `P_bar` > 2 x `SE_noise`, where `SE_noise` is that pair's noise at j = 0: with `D_sp` the protocol ii PSNR of
   `ogc_gram` minus that of the pair's other row in process `p` at j = 0, `v_s` = sum over the two processes of
   (`D_sp` - `D_s`)^2, `SD_pool` = sqrt(mean of `v_s` over the n scenes) and `SE_noise` = `SD_pool` / sqrt(2 n). The
   j = 0 paired difference's spread stands for the BD-PSNR's, which one process per point cannot measure.

**E5 passes if P1 and P2 both pass.** Both are reported whatever the outcome, with every part: each scene's P and its
two curves, `D_sp`, `D_s`, `v_s`, `P_bar`, `SD_pool`, `SE_noise` and the count of positive scenes.
- **At least 5 scenes:** with n < 5 after drops, E5 is `incomplete`, never `pass`.
- **`incomplete`** also if a primary row (`c3dgs`, `ogc_scalar` or `ogc_gram`, measured with protocol ii) is missing in
  any of a non-dropped scene's four processes after one rerun of that process, whole, with the same seed. Verdict order:
  `incomplete` > `fail` > `pass`.
- **Rounding:** every value is rounded to 9 decimals before it is compared; every comparison is strict.

**Secondaries (descriptive, no bars):**
- `ogc_scalar` minus `ogc_plain`, and `ogc_plain` minus `c3dgs`: BD-PSNR over the three points, and the paired j = 0
  difference with its `SE_noise`, computed as above;
- BD-rate for every pair of the four rows, with the same fit;
- **after fine-tuning,** `ogc_gram` minus `c3dgs` in both j = 0 processes: per scene the mean of the two; over the scenes
  the mean, the SD and the 95% interval mean ± t(0.975, n - 1) x SD / sqrt(n), placed next to arXiv 2609.28997's
  reported +0.09 dB (its Table 1, the mean of 9 Mip-NeRF 360 scenes, one run each), and whether +0.09 lies inside;
- before fine-tuning, `ogc_gram` minus `c3dgs` at j = 0, next to the paper's +0.49 dB, as Amendment 15 e did;
- codewords used, index entropy and per-array bytes, per row;
- note ii's fidelity per angle, as the mean PSNR and as the PSNR of the pooled MSE.

**Kaggle title "E5 OGC replication gate"** (one notebook per session); bundle `E5_bundle.zip` per session, arcname
`gn5/`. E5p: **"E5p OGC dissection pilot"**, `E5p_bundle.zip`, arcname `gn5p/`.

### e. Engineering

1. **OGC's chunk is 25,000,** as Amendment 16 c set; E4q found the labels identical to chunk 100,000's on train.
2. **C3DGS's evaluation with the images on the CPU.** C3DGS's `render_and_eval` passes the ground truth as loaded
   (`compress.py:105` at `2a234af5`), so with `--data_device cpu` it fails (FINDINGS section 17). The wrapper fixes this
   without editing C3DGS: before `compress.py` runs it replaces the `ssim`, `psnr` and `lpips` names in `compress.py`'s
   namespace with calls that move the ground truth to the render's device and then call C3DGS's own functions. The
   values are moved, not recomputed, so nothing else changes. It is recorded as a deviation, as Amendment 13 g's
   linear algebra was, and E5p's second process exercises it. The CPU stand-in's evaluation is made device-aware, so
   the dry run fails without the fix.
3. **The seven scenes' feasibility is redone before any E5 code,** in a dated note, by note i's model with the colour
   step's term now OGC's chunk at 25,000 alone (1,674,567,168 bytes; GN-VQ no longer runs) and the loaded sizes each
   scene's images may take. The note adds host memory, which the earlier notes left out: the images under
   `--data_device cpu`, OGC's `G` (1,024 bytes per quantized splat) and the second `[n, 16, 16]` copy that the `"scalar"`
   and `"plain"` rows build (`vq.py:29`), and the forked state's copy. E4q's measured treehill peaks (7.76 GB allocated
   with the images on the CPU; 18.43 GB host at the job's step level) are its check.
4. **A dated session-assignment note before any E5 run:** which scenes run in which session and on which GPU, from e.3
   and g, under h's host-memory rule.

### f. Unchanged

- Amendments 1-16 and their notes, except as stated here. GN-VQ's results stand as reported, and Amendment 11 b's frozen
  method stays frozen.
- Protocol ii (Amendment 12 a).
- Amendment 14's rules where not replaced here: the build (13 b), the chunked `eigh` and `det` (13 g), the seeding
  (14 f), the out-of-memory retry and the deadline (14 d: no new C3DGS run after 11.5 h less the 1,800 s reserve). A
  failure is recorded and every step that does not need its product still runs.
- Amendment 15 d's pins, drop rule and header-read rule; Amendment 16 c's reserved-memory recording.

### g. The runtime estimate (before any E5p code; an estimate)

From E4q's measured parts (`kaggle/gn_e4q/gn4q/`; fine-tuning from E4p's), the lower end with each part at its measured
rate and the upper end scaled:
- OGC 29.7-32.7 s per million colour-quantized splats per row (0.78-0.88 of the splats); C3DGS's own VQ 128.2-139.0 s;
  the process's other parts 154.9-161.9 s, scaled at the upper end by the scene's train-view pixels against train's;
- C3DGS's evaluation 2.95-3.17 s per million test-view pixels (e.2's cost on the CPU is not measured);
- fine-tuning 320.5-327.5 s on train (E4p), scaled by the view's pixels, and at the upper end also by the splats;
- per decoded row `npz2ply.py` 9.3-12.6 s per million splats, protocol ii 0.37-0.40 s and the fidelity renders
  0.14-0.18 s per million test-view pixels;
- per scene the fetch at treehill's rate (0.107 s per compressed MB), the download at treehill's to train's (48.8-371.0 s),
  the runner, the GN pass and note ii;
- loaded sizes as Amendment 15 note i's table, test views every 8th.

| Scene | Splats | Estimate (s) |
|---|---|---|
| train (E5p) | 1,026,508 | 4,411-5,292 |
| bonsai | 1,244,819 | 9,909-13,260 |
| counter | 1,222,956 | 9,098-11,943 |
| kitchen | 1,852,335 | 9,990-15,700 |
| room | 1,593,376 | 10,293-15,198 |
| truck | 2,541,226 | 4,987-8,070 |
| drjohnson | 3,405,153 | 8,435-17,144 |
| playroom | 2,546,116 | 7,160-12,545 |

- **E5p:** one session, 1.2-1.5 h plus setup (about 420 s in E4q).
- **E5:** 59,872-93,859 GPU-seconds (16.6-26.1 GPU-hours). A session gives two GPUs about 11 h each before the start
  cutoff. At the lower end one session holds all seven scenes; at the upper end two do (four GPU lanes, none above
  about 7.7 h). **Plan: two sessions,** settled by e.4's note.
- **Not included:** the CPU images' cost in fine-tuning and in C3DGS's evaluation; a retry; a smaller loaded size
  (`images_4` instead of `images_2` would shorten every image term).

### h. Host memory

- **E5p records the host RSS of each OGC row** (`ogc_plain`, `ogc_scalar`, `ogc_gram`): at the row's start and its
  peak, the C3DGS process and its children, beside the row's GPU peaks.
- **The seven-scene feasibility note (e.3) models host memory per scene:** the images under `--data_device cpu`, OGC's
  `G` (1,024 bytes per colour-quantized splat), the second `[n, 16, 16]` float32 copy the `"plain"` and `"scalar"` rows
  build (`vq.py:29` at `49ccae72`; 1,024 bytes per colour-quantized splat more), the forked state's copy, and the job's
  own process, checked against E4q's treehill and E5p's measured peaks.
- **The session-assignment note (e.4) pairs scenes** so that the sum of the predicted host peaks of the scenes that run
  at the same time in one session stays below 0.8 x the session's total RAM.

### i. A failure on a gate scene before any of its results

- **A scene's results** are any row's protocol ii measurements or `.npz` bytes.
- **A failure that is not out of memory,** in a gate scene before any of its results exist, lets that scene be rerun
  after a dated bug-fix note. The note may change code only, and no row, point, metric or bar.
- **After results exist,** Amendment 15 d's rule applies: one whole rerun of the failed process with the same seed, then
  `incomplete` (d).
- **Out of memory** is d's memory rule, unchanged.

### j. The Deep Blending data path before E5

- **The download, the runner and protocol ii on Deep Blending's layout** are exercised before E5 only through a stand-in
  in the tests and the dry run: tandt_db's `db/<scene>` structure (`images/`, `sparse/0/`) with synthetic images and a
  synthetic COLMAP model.
- **No Deep Blending data is read before E5:** no member of `tandt_db.zip`'s `db/` folder is fetched, and drjohnson's
  and playroom's INRIA members are read no further than Amendment 15 note i did.
- **This amendment's own dated notes** are titled "Note 1", "Note 2" and so on, since i is a rule here.

## Amendment 18 (2026-10-09, after E5p attempt 1, which produced no data, and before E5p attempt 2 or any E5 code)

E5p attempt 1 ran on Kaggle on 2026-10-08 ("E5p OGC dissection pilot") and stopped before any row. Its bundle is
committed unchanged in `kaggle/gn_e5p/attempt1/gn5p/` (`a56a0bcf`). This amendment records why (a), the Kaggle image
change (b), and where OGC's code comes from and how it is verified (c). It also adds one report-only row, `ogc_gram_ours`
(d), sets a fallback if no source of OGC's code verifies (e), and states what is unchanged (f). Amendment 17
and its rows, points, metrics and bars are unchanged except as stated here.

### a. E5p attempt 1: no data

- **What failed:** cloning OGC's repository (`github.com/moholo-founder/ogc-3dgs`). The repository was unavailable
  (HTTP 404) around 2026-10-08, so the clone into `/tmp/ogc_train` failed. The job stopped by Amendment 15 a's rule
  ("no row runs") after the scene download and before the harness phase. It exited with code 3 after 240.0 s. No
  protocol ii value, `.npz`, render or metric of train exists from attempt 1.
- **A reporting bug:** `kaggle/e4p_ogc.ensure_clone` kept `git clone`'s return code and output only in its own record.
  When the clone failed, the next check (`git rev-parse HEAD` in a directory that did not exist) raised `OgcMismatch`
  with that check's message, and the record was lost. So the bundle shows "fatal: cannot change to '/tmp/ogc_train'"
  under "OGC CLONE MISMATCH", not git's own reason the clone failed. The fix (code, after this amendment): a failed
  clone raises with git's output, and the record goes into the meta file whether or not the check passes.
- **Why the dry run did not catch it:** E5p's dry run passed only with `GN_DRYRUN_OGC_SRC` pointing at a local clone.
  It never cloned from the URL while the repository was down.
- **Attempt 2** reruns E5p whole, as c of Amendment 17 defines it, with c to e here. It restores only `wheels/` (the
  gsplat wheel built in attempt 1) and `e3p_inria/` (E3p's pinned INRIA members) from attempt 1's output. Nothing of
  attempt 1's job is reused. Bundle `E5p_bundle_2.zip`, arcname `gn5p/`. It attaches "E3p INRIA pilot", attempt 1's
  output and "E5p OGC source 49ccae72".

### b. The Kaggle image changed

- **Attempt 1's image:** Python 3.13.15, torch 2.11.0+cu128 (CUDA 12.8), cuDNN 91900, NVIDIA driver 580.178.04, two
  Tesla T4s (`gn5p_env.json`).
- **E3q to E4q ran on:** Python 3.12.13, torch 2.10.0+cu128, cuDNN 91002, with the same driver.
- **The gsplat wheel was rebuilt** for the new torch (key `33734f894b0a-95f8de51-torch2.11.0_cu128-sm7.5`, not restored;
  build 3,974.2 s, install 4,119.8 s in all). Attempt 2 restores it (a).
- **C3DGS's build:** `diff-gaussian-rasterization` failed on a missing fixed-width integer type. It was retried once with
  `<cstdint>` force-included, Amendment 13 b's fallback, which no earlier build needed (E3q to E4q). The source was not
  edited, and the build and imports then passed (`gn5p_c3dgs_build.json`). This is recorded as a deviation for every
  run on this image.
- **No primary compares across images:** E5's P1 and P2 and their `SE_noise` compare rows inside one forked process
  (Amendment 17 b, d). Every session records its image (`*_env.json`), and any comparison across sessions or with
  E4p or E4q is reported with both images named.

### c. OGC's code: source chain and verification

- **The chain,** tried in this order by every session before any row; the first source that verifies is used:
  1. **the original URL,** `github.com/moholo-founder/ogc-3dgs`, cloned at run time;
  2. **the attached private Kaggle dataset "E5p OGC source 49ccae72":** a zip of our own copy, cloned from the URL
     earlier and restored from its own git pack (with its `.git`). It is private, it is never made public, and it is
     used for research only, as the author confirmed (below). The session finds `ogc-3dgs-49ccae72.zip` under
     `/kaggle/input/*/`, extracts it outside the output directory, and clones the extracted repository into the
     working copy with `core.autocrlf` off. The zip's own working files are not used: they were written with
     Windows line endings and without executable bits, so they do not hash to the tree;
  3. **else (e):** OGC's rows are computed by `ogc_derived`.
- **Verification, for each source:** HEAD's tree == `9feebced57d11c6204077baa717528952be811ce`, plus
  HEAD == `49ccae72e75eec9877354ed72074827531f7fd79` when a `.git` exists (both do for 1 and 2). For 1 and 2 the
  working copy must also be clean (`git status --porcelain` empty). This extends Amendment 15 a's commit check. A
  source that fails verification is not used, and the chain moves on.
- **Logged:** the bundle's meta records `ogc_source` (`url`, `dataset` or `derived`) and each attempted source's
  outcome, hashes and git output, the failures included.
- **Never in the bundle or the repository:** nothing of OGC's is committed or bundled. Before zipping, the bundle step
  fails if any file matches a path or a SHA-1 of OGC's tree, using a list made at clone time. OGC's working copies
  (`/tmp/ogc_*`) and the extracted dataset are never under the output directory.
- **2026-10-09:** the repository is reachable again at the same commit. From this project's machine, `git ls-remote`
  gave HEAD = `refs/heads/main` = `49ccae72…`, and a fresh clone's HEAD and tree matched the two hashes above. Our
  restored copy has the same commit and tree, and its files are identical to the fresh clone's. Its zip (`.git`
  included) verifies too: HEAD and tree match, `git fsck` passes, and a clone of it is clean with LF files.
- **Use:** the author confirmed by email (2026-10-09) that the code is available for research purposes.
  [redacted: private correspondence; see the redaction note of 2026-11-08] This study is noncommercial research. Our code derived
  from theirs carries PolyForm Noncommercial 1.0.0's notice and that statement (`bench/gn/ogc_derived.py`, `459f7318`).

### d. A new secondary row: `ogc_gram_ours` (report only)

- **What it is:** our implementation of OGC's VQ, derived from their code (`bench/gn/ogc_derived.py`). It has their
  trace-weighted draw, the expanded float32 assignment cost, the float64 ridge-to-the-mean update, their reseeding of
  empty clusters and the final float assignment. This is the arithmetic that `bench/gn/test_gn.py` checks bit-identical
  to their `gram_kmeans` on the CPU (E4q's `lad_all` with OGC's arithmetic).
- **Settings, as `ogc_gram`'s:** metric `"gram"`, `lam` = 1e-3, 15 iterations, seed 0, chunk 25,000, on the process's
  device.
- **Where:** in every E5p and E5 process, computed in the same forked process at the same colour call as `ogc_gram`.
  It uses the same inputs (`X`, the same `G` object) and the same metric. It is saved before any row is evaluated and
  evaluated like every row (C3DGS's evaluation and protocol ii). It is not fine-tuned. Amendment 17 h's host-RSS
  record covers it.
- **Reported, per process, `ogc_gram_ours` against `ogc_gram`:**
  - label agreement: the fraction of colour-quantized splats with the same label;
  - codebook max abs diff: over the two float codebooks [4,096, 48], before C3DGS's int8 table;
  - colour-array bytes: each colour array of the two `.npz` files, and the `.npz` totals;
  - protocol ii PSNR difference: at j = 0, `ogc_gram_ours` minus `ogc_gram` in each of the two j = 0 processes, with
    `SE_noise` for this pair computed as in Amendment 17 d (per scene in E5p; per scene and over the scenes in E5).
- **Also report only:** E5p's `ogc_gram` (process 1) against E4q's train `ogc` row at j = 0 (`p0_ogc`). This compares
  the `.npz` bytes, index entropy and distinct indices, codebook entropy and distinct entries, the colour-quantized
  count, and PSNR_ii. An exact match is not expected: the metric is recomputed, and it is not bit-reproducible on the
  GPU, as E4p against E4q shows. The images also differ (b).
- **No bar, and no rule uses it.** `ogc_gram_ours` does not enter P1, P2, the secondaries of Amendment 17 d or E5's
  verdict.
- **Cost:** one more OGC-sized row per process. `bench/gn/e5_estimate.py` is rerun with it, and the new E5p and E5
  totals are reported before attempt 2. Amendment 17 e.4's session-assignment note uses them.

### e. If no source verifies

- **At run time,** when neither the URL nor the dataset verifies (c), the chain ends at `derived`. OGC's rows
  (`ogc_plain`, `ogc_scalar`, `ogc_gram`) are computed by `ogc_derived`. They keep their names, and an `impl` column
  records `ogc` or `ogc_derived` per row. In such a process, `ogc_gram_ours` (d) would duplicate `ogc_gram`, so it is
  not computed, and d's comparison is reported as unavailable.
- **The validation of `ogc_derived`** is E5p's within-process comparison (d). For `"scalar"` and `"plain"`,
  `ogc_derived` passes `tr(G_i) / 16 * I` and `I` through its `"gram"` path, as their code does (`vq.py:22-29`).
  Amendment 17's test with their clone shows that this gives their modes' labels on small cases. **Only the `"gram"`
  path is validated at full scale** (E5p, d). The `"plain"` and `"scalar"` rows by `ogc_derived` rest on the
  small-case test and on that path.
- **Before E5:** a dated note, written before any E5 code runs, states which sources E5 may use. It gives the hashes
  checked and E5p's measures of d, and whether `derived` may compute E5's OGC rows. If the note does not allow it, an
  E5 session whose chain ends at `derived` stops before any row.

### f. Unchanged

- Amendment 17's rows, points, metrics, primaries, bars and verdict rules; its engineering items e.1 to e.4 and h to
  j, except that the estimate and the session-assignment note include d's row.
- E4p and E4q stand as run, and FINDINGS sections 16 and 17 as written.
- GN-VQ stays retired (Amendment 17 a), and Amendment 11 b's frozen method stays frozen. The licence-notice commit
  (`459f7318`) changed comments and one docstring in the frozen modules, and the code is unchanged.

### Amendment 18 note 1 (2026-10-09, during E5p attempt 2's session and before any E5 code): the dataset copy on a read-only input owned by another user

A bug fix, by Amendment 17 c (bug fixes by a dated note before any E5 code). It changes code only: no row, point,
metric or bar of Amendments 17 and 18 changes, and neither does the chain's order or its verification. (Named
"Amendment 18 note 1" because Amendment 17's own notes are also numbered "Note 1", "Note 2".)

- **The evidence:** attempt 2's preflight (step 1b, commit `27c7731b`) printed
  `OGC PREFLIGHT dataset FAIL ... git clone of the attached copy exited 128: fatal: detected dubious ownership in
  repository at '/kaggle/input/datasets/daceyy/e5p-ogc-source-49ccae72/ogc-3dgs-49ccae72/ogc-3dgs/.git'`. Kaggle
  had unpacked both the uploaded wrapper and the inner zip, and the copy's `.git` survived. Reading the copy's HEAD and
  tree with `git -c safe.directory=* -C <copy>` worked, and both matched the pins: the clone is reached only after that
  check (`kaggle/e4p_ogc.py`, `_try_dataset`). The local clone, `git -c safe.directory=* clone ... <copy> <dest>`,
  with the same flag, failed with "detected dubious ownership". The URL verified, and the chain used it. Kaggle's git
  version is not recorded (`gn5p_env.json` has no git field).
- **The mechanism (inferred, not verified on Kaggle):** git's documentation for `git clone --local`, the default
  when the source is a local path, says the option does not work with repositories owned by other users and that
  `--no-local` must be given (`git-clone` documentation, read in Git 2.54's local copy). `safe.directory` is honoured
  only in protected configuration, the system, global and command scopes (`git-config`, "Protected configuration"),
  which `-c` is. Why the command-scope setting did not lift the clone's refusal, for instance because the local
  transport does not pass command-line configuration to its `upload-pack` child (`local_repo_env` in git's
  `environment.c`), is not verified: no git source was checked.
- **The fix:** an unpacked copy is first copied into the job's own scratch directory (`<ogc_dir>_dataset` in the job,
  `<work>/dataset<i>_x` in the preflight, both under `/tmp` and never under an output directory, which Amendment 18 c
  already refuses), with its directories made writable. HEAD, tree and the clone then run on that copy, which the job
  owns, as they already did for a zip. No git command names the attached files. The scratch copy is removed after the
  attempt. Its working files' hashes join the bundle guard's file list (the manifest, outside the output) beside the
  clone's, and only their count stays in the serialized records (the meta and the preflight file).
- **Not yet verified on Kaggle:** the dataset source has not verified on Kaggle, and the fix is tested only through
  the git commands it issues (ownership by another user cannot be set up in the tests without root). Amendment 18 e's
  pre-E5 note records the dataset source as untested on Kaggle unless a Kaggle preflight shows `dataset ok` before
  then.
- **Not changed:** the attached dataset, the chain (URL, then dataset, else derived), the verification (HEAD
  `49ccae72`, tree `9feebced`, a clean clone), `ogc_gram_ours`, the estimate. E5p attempt 2 runs with `27c7731b`, where
  the URL verified; the fix applies to whichever run comes next.

### Amendment 18 note 2 (2026-10-09, after E5p attempt 2's bundle (`8eadc81e`) and before any E5 code): the fine-tuned rows' quantizer and codebook

A bug fix, by Amendment 17 c (bug fixes by a dated note before any E5 code). It is report only: it changes no row,
point, primary, bar or verdict, and no value any row writes or measures.

- **The gap:** Amendment 17 b asks, for every row, for the quantizer state at the save and each table's range against
  its int8 grid. The fine-tuned rows recorded neither: `qa_at_save` is written only in the fork's own save
  (`kaggle/e4p_hooks.py`, `_check`), and `table_range` only at the colour call (`kaggle/e5_hooks.py`), so attempt 2's
  `_ft` rows have both empty. E5p attempt 2 shows why it matters: after fine-tuning, `ogc_gram_ft`'s `features_rest`
  compresses to 2,212,783 B from 3,277,763 B (p0), while `c3dgs_ft`'s grows to 3,281,910 B from 3,203,748 B. Before
  fine-tuning, `ogc_gram`'s AC codebook spans -2.50 to +3.71 against an int8 grid of -0.85 to +0.90 (254 values
  outside it), and C3DGS's fine-tuning re-fits the colour quantizer to the trained table (its `FakeQuantize` observer
  runs at every render). E4p's fine-tuned rows show the same. Without the record, the mechanism can be inferred but not
  read from the bundle.
- **The fix (report only):** right before each fine-tuned row's save, the fork records, without writing to the model:
  - `qa_at_save`: the colour quantizers' scale and zero point, which that save uses (`e3r_hooks._qa_state`);
  - `table_range`: the trained codebook (the table's first K rows, `_features_dc` with `_features_rest`) against that
    grid, with the values outside it (E4q's `table_range`);
  - `codebook_int8`: per part, the number and fraction of the codebook's int8 values at -128 or 127, and the number of
    distinct int8 codewords.

  The results CSV gets one column (`codebook_int8`); the summary's `per_row` gets `qa_at_save`, `codebook_int8`, and
  `n_outside_grid` per part for every row (until now inside `table_range`'s JSON only), the fork's non-fine-tuned rows
  included.
- **Tests:** the CPU stand-in's fine-tuning branch fills all three records for every fine-tuned row, with `qa_at_save`
  equal to the scale and zero point written into the row's `.npz`, and `codebook_int8`'s counts at -128 or 127 and
  distinct codewords equal to those of the int8 codebook decoded from that saved `.npz`; a hand-made table checks the
  counts at the int8 limits and outside the grid, and that the model is unchanged; the dry run checks the fields in the
  CSV and the summary.
- **No side effect on the save:** the record reads the quantizers' buffers and the raw table only, and calls no
  quantizer (a `FakeQuantize` call would move its observer and so the scale the save uses). The fine-tuning branch
  checks it at run time: the colour quantizers' scale, zero point and observer minimum and maximum are equal before and
  after the record, or the row records what moved and fails. A test with real `FakeQuantize` modules, whose observer
  moves when called, shows the record leaves them unchanged, and one with a record that does call a quantizer shows
  the row fails.
- **Not changed:** every row, point, metric, primary, bar and verdict of Amendments 17 and 18; the fine-tuning itself;
  E5p attempt 2's bundle, which stands as run.

### Amendment 18 note 3 (2026-10-10, after E5s and before any E5 code): OGC's sources for E5 (Amendment 18 e)

Amendment 18 e asks for this dated note before any E5 code runs. It says which sources E5 may use for OGC's code and
whether `derived` may compute E5's OGC rows. It changes no row, point, metric, primary, bar or verdict of Amendments 17
and 18, and it does not change the chain's order (URL, then dataset, else derived) or how each source is verified.

- **The hashes checked** (Amendment 18 c), for every source at every session's start: HEAD
  `49ccae72e75eec9877354ed72074827531f7fd79` and HEAD's tree `9feebced57d11c6204077baa717528952be811ce`, plus a clean
  clone. The private dataset "E5p OGC source 49ccae72" was uploaded as `E5p_ogc_src_wrapped.zip` (3,738,955 bytes, SHA-1
  `17e3fd7efc5ea986fcfa8d5c8117839eef8fa138`). That file holds only `ogc-3dgs-49ccae72.zip`, stored (3,738,815 bytes,
  SHA-1 `ee954d9912317ffee28004d9ed525511094a315f`). Both SHA-1s were recomputed from `F:\ogc_backups` on 2026-10-10.
  The chain checks HEAD and tree, not these file hashes.
- **The URL** (`github.com/moholo-founder/ogc-3dgs`) verified in E5p attempt 2 (bundle `8eadc81e`, FINDINGS section
  18): one attempt, HEAD `49ccae72`, tree `9feebced`, a clean working copy. E5 may use it.
- **The dataset: ok.** E5s ("E5s OGC source preflight", notebook at `6f8caaf1`; bundle `E5s_bundle.zip`, SHA-1
  `98a307be43518e7f8bda694b86bac4a5aa5c07b6`, committed unchanged in `kaggle/gn_e5s/gn5s/`, `631e3c7b`) ran E5p's
  preflight alone on Kaggle with Amendment 18 note 1's fix: accelerator None, only this dataset attached, git 2.43.0.
  Its line (`gn5s_ogc_preflight.json`):
  `OGC PREFLIGHT dataset ok   HEAD 49ccae72e75eec9877354ed72074827531f7fd79 tree 9feebced57d11c6204077baa717528952be811ce dir /kaggle/input/datasets/daceyy/e5p-ogc-source-49ccae72/ogc-3dgs-49ccae72/ogc-3dgs`.
  The URL verified in the same session. E5 may use the dataset.
- **The ownership on Kaggle** (`gn5s_env.json`): the job ran as uid 0, and the attached copy is owned by uid 65534 (gid
  65534, mode 0755). This is the ownership mismatch Amendment 18 note 1 addressed. Note 1's fix is verified on Kaggle:
  the copy verified, through the code at `6f8caaf1`, whose dataset path clones only from a scratch copy the job owns
  (the bundle records the outcome, not the git commands). The git-internal mechanism stays inferred, as note 1 says.
- **`derived`:** it may compute E5's three OGC rows (`ogc_plain`, `ogc_scalar`, `ogc_gram`) if neither source verifies at
  a session's start.
  - **Grounds:**
    - **`"gram"`:** `ogc_derived`'s `"gram"` path matched OGC's `gram_kmeans` in all four E5p processes on the GPU
      (FINDINGS section 18). The labels and the float codebooks were identical (codebook max abs diff 0.0), every
      colour array compressed to the same number of bytes, and protocol ii's PSNR was equal. The arrays' contents were
      not hashed.
    - **`"plain"` and `"scalar"`:** they go through the same path, with `I` and `tr(G_i) / 16 * I` as the metric. On
      small cases they give OGC's labels (Amendment 18 e). At full scale they rest on that test and on the `"gram"`
      path.
  - **Recorded:** the `impl` column records `ogc` or `ogc_derived` per row. A session at `derived` does not compute
    `ogc_gram_ours`, and Amendment 18 d's comparison is reported as unavailable for it (Amendment 18 e).
- **Not changed:** E5's rows, points, primaries, bars and verdict (Amendments 17 d and 18 f); the chain and its
  verification (Amendment 18 c); `ogc_gram_ours` (18 d); the bundle guard.

### Amendment 17 Note 1 (2026-10-10, before any E5 code): the seven scenes' feasibility (17 e.3 with 17 h)

Amendment 17 e.3 asks for this dated note before any E5 code, with h's host memory. It is an estimate, not a
measurement, and it read no gate-scene data beyond Amendment 15 note i's header read: no pixel, splat value, render or
metric of bonsai, counter, kitchen, room, truck, drjohnson or playroom. Its arithmetic is `bench/gn/e5_feasibility.py`,
checked by four tests in `bench/gn/test_gn.py`. GB are 10^9 bytes. (Titled "Amendment 17 Note 1"
because it follows Amendment 18's notes in this file; 17 j numbers Amendment 17's own notes "Note 1", "Note 2".)

**The model and its inputs.**
- **GPU, the C3DGS process** (allocated bytes): note i's model, unchanged (`kaggle/gn_e4_note_i/feas7.py`: Amendment
  14 g's terms, `bench/gn/e3r_memory.py` and `kaggle/gn_e3r_memory/e3r_memory.json`). Its sensitivity-pass columns are
  reproduced exactly for all seven scenes (the test against `feas7.json`). The colour step's term is now OGC's
  assignment at chunk 25,000 alone, 1,674,567,168 bytes (17 e.3; GN-VQ no longer runs), added to the upper end. The
  result is multiplied by 1.14, E3r's reserved-over-allocated ratio, and compared with the T4's 15.64 GB (note i's
  margin).
- **Start device** (17 d): the GPU if that figure fits with the images on the GPU, else the CPU.
- **`ogc_gram_ours`** (18 d) adds time, not peak. It runs after `ogc_gram` in the same process, one row at a time,
  with the same chunk. In all four E5p processes its row peak is at or below `ogc_gram`'s (4,368,903,680 to
  4,422,724,608 bytes against 4,407,650,304 to 4,450,079,232 with the images on the GPU; 2,477,716,992 against
  2,505,985,024 on the CPU; `gn5p_results_train.csv`).
- **GPU, the job's own steps** (outside note i's model; an estimate, report only): each step's peak is the runner it
  holds plus the step's own increment. Every step works one view at a time and keeps nothing per view on the GPU, so
  the increment is a per-splat part plus a per-pixel part of one view. Both parts are solved from E5p train's and E4q
  treehill's measured increments, so the model gives both back. What each step holds, from the code:
  - **the runner** (`kaggle/gn_e3p_scene.py:264`, `:286`): its splats on the GPU, 236 bytes per splat
    (`e3r_memory.RUNNER_SPLAT_BYTES`), plus a fixed part of 95,041,008 bytes for its build and 103,631,700 bytes held
    afterwards (the larger of the two scenes'). It is within 0.3% of both measured builds;
  - **the 16 x 16 GN pass** (`bench/gn/gn_metric.py:326`, `:347`, `:349`): the accumulator per splat (`:270`), and per
    view a 17-channel render of `[n, 17]` zero features with its backward (`:247`). Fitted: 943.6 bytes per splat and
    685.8 per pixel;
  - **protocol ii** (`kaggle/gn_e4p_scene.py:152`): per view the render, the ground truth moved to the GPU (it is cached
    on the host, `:162`) and LPIPS's VGG activations (`:169`). Fitted: 215.4 bytes per splat and 2,485.8 per pixel.
    This is the larger of the uncompressed model's evaluation and the rows' (the rows' was larger);
  - **the orbit reference renders** (`:179`, `:184`: each render moved to the host as uint8): 243.3 bytes per splat and
    140.4 per pixel. **The fidelity renders** (`:188`, `:201`): 437.0 bytes per splat and 125.1 per pixel;
  - **note ii's coverage** (`:501`: the metric loaded on the host; `bench/gn/e4p.py:384`, `:391`: its eigenvalues in
    float64, in chunks of 65,536 splats): a fixed increment of 5.39 GB, the same on both scenes to 0.001%.
  - **One measured difference is not in the model:** E4q's note ii phase on treehill held a second runner (1.98 GB in
    all), so its orbit and coverage peaks were about 1 GB above this model. E5's path holds one runner there (E5p train:
    0.32 GB).
- **Host** (17 h): the job's process plus C3DGS's process and its children, at a `"plain"` or `"scalar"` row (the
  largest host state of a process). The terms:
  - the images under `--data_device cpu`: views x W x H x 12 bytes (float32 RGB), counted only when the images are on
    the CPU;
  - OGC's `G`, 1,024 bytes per colour-quantized splat, and the second `[n, 16, 16]` copy (`vq.py:29` at `49ccae72`),
    1,024 bytes more;
  - the forked state's copy and the rows' saved states: 6 copies (the fork's, and `c3dgs`, `ogc_plain`, `ogc_scalar`,
    `ogc_gram`, `ogc_gram_ours`). Each is taken at 91.7 bytes per splat, the largest recorded copy (`host_bytes`
    94,134,548 on train at j = -1; treehill's was 39.9 bytes per splat);
  - the rest of C3DGS's process: train's RSS at an OGC row's start with the images on the GPU (2,258,522,112 bytes),
    less its copies, held fixed;
  - the job's own process: linear in splats through its RSS when a C3DGS process starts (train 3,281,932,288 bytes,
    treehill 4,224,339,968);
  - the job's own steps (the coverage step is the largest): the job's RSS plus the larger measured growth per splat.
- **Colour-quantized splats:** the bound n (every splat) decides. This is an inequality, not an estimate. An estimate
  at E5p's largest measured ratio, j = +1 (878,651 / 1,026,508 = 0.856; 0.782 at j = 0, 0.620 at j = -1; treehill
  0.878 at j = 0), is reported by the script.
- **The host margin** is the calibration's largest gap, +11.92% (below), applied to every host figure.

**Calibration** (the same model, on what E5p and E4q measured):

| Case | Model | Measured | Gap |
|---|---|---|---|
| train, GPU, images on the GPU (E5p, process peak) | 6.23 allocated, 7.10 x 1.14 | 4.92 allocated, 5.38 reserved | none: the model is above |
| train, GPU, images on the CPU (E5p p1) | 4.30, 4.90 x 1.14 | 2.99 allocated, 3.11 reserved | none |
| treehill, GPU, images on the CPU (E4q, with GN-VQ's rows) | 11.31, 12.90 x 1.14 | 7.76 allocated, 8.51 reserved | none |
| train, host, images on the CPU (E5p j = 0, p1) | 9.11 | 10.20 | +1.09 (+11.92%) |
| train, host, images on the GPU (E5p j = +1) | 7.34 | 7.92 | +0.58 (+7.92%) |
| treehill, host, images on the CPU (E4q p0) | 16.59 | 18.43 | +1.84 (+11.10%) |

- **GPU: no margin.** The model is above every measured process peak. The colour step did not stack on the
  sensitivity pass in either job: E5p's OGC rows peaked at 4.37-4.45 GB (2.48-2.51 GB with the images on the CPU),
  below the process peaks. treehill's 7.76 GB lies inside the model's sensitivity range with the images on the CPU
  (7.47-9.64 GB).
- **One term under-predicts, the model does not:** E5p's train process peaked 0.37 GB above the sensitivity pass's
  upper end (4.92 GB against E3q's 4.55 GB tie, on torch 2.11's image). That gap was added per splat to every scene's
  upper end as a check. No start device changes (largest: kitchen at the contingency size, 14.96 GB with the images on
  the GPU; drjohnson 13.20 GB with them on the CPU).
- **Host: the model under-predicts all three cases,** by up to 11.92%, so that is the stated margin. The likely sources
  are not separated: OGC's other per-splat arrays, and a uint8 copy of each image (a CPU-image process held 15.3 bytes
  per pixel more on train against 12 modelled).

**Per scene: the C3DGS process and the host.** GB. GPU columns are allocated bytes; "x 1.14" adds the colour step.
Host is with the margin, at the bound n, at the scene's start device and with its images on the CPU after a 17 d
retry:

| Scene | Splats | Loaded size, views | Sensitivity, GPU images / CPU images | + colour x 1.14, GPU / CPU images | Start | Host at start | Host, CPU images (retry) |
|---|---|---|---|---|---|---|---|
| bonsai | 1,244,819 | 1559 x 1039, 292 | 8.70-9.29 / 3.02-3.62 | 12.50 / 6.03 | GPU | 9.27 | 15.62 |
| | | contingency: 1600 x 1066, 292 | 9.04-9.63 / 3.06-3.65 | 12.89 / 6.08 | GPU | 9.27 | 15.96 |
| counter | 1,222,956 | 1558 x 1038, 240 | 7.64-8.22 / 2.98-3.56 | 11.28 / 5.97 | GPU | 9.20 | 14.41 |
| | | contingency: 1600 x 1066, 240 | 7.93-8.52 / 3.02-3.60 | 11.62 / 6.02 | GPU | 9.20 | 14.70 |
| kitchen | 1,852,335 | 1558 x 1039, 279 | 9.57-10.44 / 4.15-5.03 | 13.82 / 7.64 | GPU | 11.27 | 17.34 |
| | | contingency: 1600 x 1067, 279 | 9.90-10.78 / 4.19-5.06 | 14.20 / 7.68 | GPU | 11.27 | 17.67 |
| room | 1,593,376 | 1557 x 1038, 311 | 9.70-10.45 / 3.67-4.42 | 13.83 / 6.95 | GPU | 10.42 | 17.17 |
| | | contingency: 1600 x 1066, 311 | 10.07-10.83 / 3.71-4.46 | 14.25 / 7.00 | GPU | 10.42 | 17.54 |
| truck | 2,541,226 | 979 x 546, 251 | 6.55-8.08 / 4.94-6.47 | 11.12 / 9.28 | GPU | 13.54 | 15.34 |
| drjohnson | 3,405,153 | 1332 x 876, 263 | 10.50-12.36 / 6.82-8.68 | **16.00** / 11.80 | **CPU** | 20.50 | 20.50 |
| playroom | 2,546,116 | 1264 x 832, 225 | 8.02-9.33 / 5.18-6.49 | 12.55 / 9.31 | GPU | 13.55 | 16.73 |

**Per scene: the job's own steps.** GB, allocated (x 1.14 in parentheses); an estimate:

| Scene | Loaded size | Runner build | GN pass 16 x 16 | Protocol ii | Orbit reference renders | Fidelity renders | Note ii coverage |
|---|---|---|---|---|---|---|---|
| bonsai | 1559 x 1039 | 0.39 (0.44) | 2.68 (3.06) | 4.69 (5.35) | 0.93 (1.06) | 1.14 (1.30) | 5.79 (6.60) |
| | 1600 x 1066 | 0.39 (0.44) | 2.74 (3.13) | 4.91 (5.59) | 0.94 (1.07) | 1.15 (1.32) | 5.79 (6.60) |
| counter | 1558 x 1038 | 0.38 (0.44) | 2.66 (3.03) | 4.68 (5.33) | 0.92 (1.05) | 1.13 (1.29) | 5.78 (6.59) |
| | 1600 x 1066 | 0.38 (0.44) | 2.72 (3.10) | 4.90 (5.58) | 0.93 (1.06) | 1.14 (1.30) | 5.78 (6.59) |
| kitchen | 1558 x 1039 | 0.53 (0.61) | 3.40 (3.87) | 4.96 (5.66) | 1.22 (1.39) | 1.55 (1.77) | 5.93 (6.76) |
| | 1600 x 1067 | 0.53 (0.61) | 3.46 (3.94) | 5.18 (5.91) | 1.23 (1.40) | 1.56 (1.78) | 5.93 (6.76) |
| room | 1557 x 1038 | 0.47 (0.54) | 3.09 (3.52) | 4.84 (5.52) | 1.09 (1.25) | 1.38 (1.57) | 5.87 (6.69) |
| | 1600 x 1066 | 0.47 (0.54) | 3.15 (3.59) | 5.06 (5.77) | 1.11 (1.26) | 1.39 (1.58) | 5.87 (6.69) |
| truck | 979 x 546 | 0.69 (0.79) | 3.47 (3.95) | 2.58 (2.94) | 1.40 (1.59) | 1.88 (2.14) | 6.09 (6.95) |
| drjohnson | 1332 x 876 | 0.90 (1.02) | 4.92 (5.61) | 4.54 (5.18) | 1.90 (2.17) | 2.54 (2.90) | 6.30 (7.18) |
| playroom | 1264 x 832 | 0.70 (0.79) | 3.83 (4.36) | 3.87 (4.41) | 1.47 (1.68) | 1.95 (2.22) | 6.09 (6.95) |

- **No step on any scene is flagged:** every peak x 1.14 is below the T4's 15.64 GB. The largest is note ii's coverage
  on drjohnson, 7.18 GB. At the largest measured reserved ratio of any job step (train's coverage, 7.61 / 5.71 = 1.33)
  it would be 8.40 GB.
- **What bounds each step in the code today:** the coverage's chunk of 65,536 splats (`bench/gn/e4p.py:384`); every
  render step works one view at a time (`gn_metric.py:349`; `gn_e4p_scene.py:161`, `:183`, `:199`). The GN pass's
  accumulator and the runner grow with n, which this note bounds. **E5's build needs no new chunking for memory.**
- **The job-only host peaks** are 6.69-12.78 GB, below each scene's host figure above.

**Loaded sizes, and what this note covers** (17 d: a loaded size the note does not cover makes the scene a drop):
- **Note i's header read expects the smaller size,** the first row of each scene: `images_2` at ceil(full / 2) for
  the four MipNeRF360 indoor scenes (`SCENE_META`), tandt_db's 979 x 546 for truck, and the `cameras.json` size for
  drjohnson and playroom.
- **The contingency rows** (bonsai, counter, kitchen, room) are INRIA's `-r -1` cap of the full image
  (`e3p_inria.inria_image_size`, width 1,600), in case `cfg_args` names `images`, or a pixel of rounding separates
  `images_2` from ceil(full / 2). They only prevent a needless drop under 17 d's loaded-size rule; they change no
  expectation.
- **Covered, per scene:** a loaded size of at most the larger row's W x H pixels (1600 x 1067 for the four indoor
  scenes; 979 x 546, 1332 x 876 and 1264 x 832 for the others), with the camera count above. Every term grows with
  W x H, so a smaller size only lowers it. Not covered: `images` at `-r 1` (the full size) for the indoor scenes.
- `cfg_args` has not been read for any gate scene. E5's code reads it, and the first image, before the scene's first
  C3DGS run (17 d).

**Feasibility: every scene fits, at every covered size, and none is predicted to drop.**
- Six scenes start with their images on the GPU. The tightest are kitchen and room at the contingency size (14.20 and
  14.25 GB of 15.64).
- **drjohnson starts on the CPU.** With the images on the GPU its upper end is 16.00 GB, above the T4. With them on the
  CPU it is 11.80 GB, so 17 d's CPU retry is not its plan. Its lower end with the images on the GPU, 13.88 GB, would
  fit, but the start device follows the upper end.
- 17 d's memory rule still decides at run time.

**Host totals for pairing** (17 h: two scenes running at the same time in one session need a sum below 0.8 x the
session's RAM; E5p's and E4q's sessions had 33,658,318,848 bytes, so the limit is 26.93 GB). Each scene's two host
peaks are in the table above: at its start device, and with its images on the CPU after a 17 d retry.
- **At the start devices:** 14 of 21 pairs fit, every pair of bonsai, counter, kitchen, room, truck and playroom except
  truck with playroom (27.09 GB). drjohnson fits with no other scene (20.50 GB alone; 29.70 GB with counter, the
  smallest).
- **If either scene of a pair falls back to its CPU images:** 4 pairs still fit. They are bonsai with counter (25.16
  GB), bonsai with room (26.82), counter with kitchen (26.87) and counter with room (26.74).
- **If both fall back:** no pair fits (30.04-38.17 GB).
- **The pairing rule belongs to Note 2** (17 e.4), which assigns sessions and GPUs: pair only scenes whose sum still
  fits if either falls back to its CPU images; any other scene runs alone. This note assigns none.

**What the model leaves out.**
- Tile instances on an indoor or Deep Blending view: note i's bracket from bicycle and train.
- In the job's steps, any term other than per splat and per pixel of one view, from two measured scenes.
- The colour-quantized counts of the gate scenes, bounded by n.
- The time the CPU images cost.
- Any image other than E5p's (17 b; each session records its own).

**This note changes no row, point, primary, bar or verdict** (Amendments 17 d and 18 f). It changes no scene: whether
a scene runs is still settled by 17 d's memory rule and its loaded-size check.

### Amendment 17 Note 2 (2026-10-10, before any E5 code): clarifications for E5's build

Amendment 17 d-j and Amendment 18 leave some points of E5's build silent or open to more than one reading. This note
settles them before any E5 code, as Dace decided on 2026-10-10. It changes no row, point, primary, bar or verdict rule
beyond the readings below. The session assignment (17 e.4) becomes **Note 3**. Each item is numbered as in the build
plan (C1-C13; C10 is this note's own numbering).

**Processes and devices.**
- **C1: no forced device.** E5's four processes (17 d: j = 0 with seed 0, j = 0 with seed 1, j = -1 and j = +1 with
  seed 0) all run on the scene's start device, as Note 1 gives it: the GPU for bonsai, counter, kitchen, room, truck and
  playroom, the CPU for drjohnson. E5p forced its seed-1 process onto the CPU to exercise e.2 (17 c); 17 d does not, so
  E5 does not. Seed 0 and seed 1 are therefore no longer confounded with the images' device, unlike E5p (FINDINGS
  section 18, "Fine-tuning").
- **C13: the CPU-evaluation fix (17 e.2) stays on for every process.** It moves values only when the ground truth and
  the render are on different devices, so it is a no-op when they match: E5p's three GPU processes moved 0 of their
  798, 570 and 570 calls (FINDINGS section 18).

**The scene's checkpoint and loaded size (17 d).**
- **C3: what drops a scene before it starts.** A scene is not started, and is reported `dropped` with the reason, only
  if:
  - its `cfg_args` give `sh_degree` other than 3: OGC's metric has 16 coefficients per colour channel (bands 0-3); or
  - its loaded size (from `cfg_args` and the first image of that set, by INRIA's size rule) is not one Note 1 covers.
- **`eval` and `white_background`** are read from `cfg_args`, recorded and reported, and do not drop a scene: every row
  of a scene shares its checkpoint, so P1, P2 and `SE_noise`, all paired within a scene, are unaffected. **`eval` =
  False is flagged in the report:** the test views were then seen in training.
- **C4: Deep Blending's data factor is 1** (the images as distributed in tandt_db's `db/<scene>`). The job checks at
  run time that data factor 1 gives Note 1's sizes, 1332 x 876 for drjohnson and 1264 x 832 for playroom (note i's
  header read). The build cannot check this: no `db/` member is read before E5 (17 j). A mismatch falls under C3's
  loaded-size rule: if the size is not one Note 1 covers, the scene is reported dropped, with the reason.

**Failures, retries and the deadline.**
- **C9: an out-of-memory failure after results exist.** Results are any row's protocol ii measurement or `.npz` bytes
  (17 i), so a process that has saved its rows has results. If such a process then runs out of GPU memory, it takes
  17 d's CPU retry, and that retry is 17 i's one whole rerun with the same seed. If the retry also fails, the scene is
  `incomplete` (17 d), never dropped: a drop precedes a scene's results (15 d, 17 d). A scene that already starts on
  the CPU (drjohnson) has no CPU fallback. Its one rerun after results exist is on the CPU with the same seed, and if
  that fails the scene is incomplete.
- **C6: the deadline.** Processes not started because of 17 f's deadline (11.5 h less the 1,800 s reserve) may run in a
  later session. Each process records the Kaggle image it ran on (Python, torch, CUDA, cuDNN, driver). Any BD curve
  (one process per point) or j = 0 pair (two processes) whose processes ran on different images is reported as
  spanning images; nothing else changes (18 b). Note 3 keeps each scene's four processes in one session where it can.
- **C11: host memory.** A session with less total RAM than Note 1's 33.66 GB (33,658,318,848 bytes) runs its lanes
  one scene at a time, whatever Note 3 pairs.
- **C12: OGC's source.** Sessions whose source chains end differently (URL, dataset or `derived`; Amendment 18 note 3)
  are allowed. Each row records its `impl`; 18 d's comparison is unavailable for any process at `derived`.

**The verdict (17 d).**
- **C2: a missing P.** A scene whose two curves share no byte range has no BD-PSNR for that primary. Its P enters
  `P_bar` as 0 and counts as not positive. Why: a 0 cannot flip `P_bar`'s sign; it only shrinks `P_bar`'s magnitude by
  (n - 1) / n and so makes criterion 3 (`P_bar` against 2 x `SE_noise`) harder to pass. The scene's j = 0 pairs still
  enter `SD_pool` and `SE_noise`, and n is unchanged.
- **C7: rounding.** As 17 d says, every compared value is rounded to 9 decimals before it is compared. With
  r(x) = round(x, 9), a primary P passes iff all three hold:
  1. r(`P_bar`) > 0;
  2. #{s : r(P_s) > 0} >= ceil(0.7 n), computed in integers as (7 n + 9) // 10 (5 of 7, 5 of 6, 4 of 5, as 17 d
     lists);
  3. r(`P_bar`) > 2 x r(`SE_noise`).

  E2c's code (`bench/gn/e2c.py`) rounded the value when it compared it with 0 (`:196`, `:200`), and the difference
  when it compared it with a bar (`:244`, `:251`: r(b - bar) >= 0, r(mean - bar) <= 0). Here criteria 1 and 2 are
  identical either way. Criterion 3 can differ from r(`P_bar` - 2 x `SE_noise`) > 0 only when `P_bar` and
  2 x `SE_noise` lie within about 1e-9 of each other.
- **C5: where the verdict is computed.** Locally, by `bench/gn/e5_verdict.py`, over every session's committed bundle.
  A session's own summary holds per-scene parts only, never a verdict.
- **C8: notebooks and bundles.** 17 d's "one notebook per session" is read as one Kaggle notebook per session, titled
  "E5 OGC replication gate S1", "E5 OGC replication gate S2" and so on. Each writes its own bundle,
  `E5_bundle_S1.zip`, `E5_bundle_S2.zip` and so on, arcname `gn5/`; a 17 i rerun after a dated bug-fix note adds
  `_a2` (`E5_bundle_S1_a2.zip`).

**Not changed:** E5's scenes, rows, points, primaries and their bars, the verdict order (`incomplete` > `fail` >
`pass`), the n >= 5 rule, the secondaries, Amendment 18's source chain and `ogc_gram_ours`, and Note 1's model and
covered sizes.

### Amendment 17 Note 3 (2026-10-10, before any E5 run): a correction to Note 1's host memory

Note 1 (17 e.3 with 17 h) modelled the host peak of the C3DGS process and of three of the job's own steps: the 16 x 16
GN pass, note ii's coverage and protocol ii of the uncompressed model (`bench/gn/e5_feasibility.py` at `0d82d013`: `:91-93`, `:104-106`,
`:234-249`, `:309`, `:322`). It left out five of the job's steps that run on every decoded row: C3DGS's `npz2ply.py`,
the `.ply` load, the runner's build, protocol ii of the row, and note ii's fidelity renders. E5p and E4q measured
them. One is large: **`npz2ply` peaked at 7.06-7.30 GB on train and 15.95-16.39 GB on treehill**. This note adds them.
It is an estimate, it reads no gate-scene data, and it changes no row, point, primary, bar or verdict.

**What was measured** (host RSS of the job's process and its children, the steps' starts and peaks; E5p train,
`kaggle/gn_e5p/attempt2/gn5p/gn5p_meta_train.json`; E4q treehill, `kaggle/gn_e4q/gn4q/gn4q_meta_treehill.json`):

| Step | train: start / peak / largest growth, GB | treehill: start / peak / largest growth, GB |
|---|---|---|
| `npz2ply` (24 / 25 rows) | 3.06-3.29 / 7.06-7.30 / 4.02 | 3.73-4.18 / 15.95-16.39 / 12.23 |
| `load_ply` | 3.06-3.29 / 3.39-3.62 / 0.34 | 3.73-4.18 / 4.34-4.79 / 0.84 |
| `build_runner` | 1.01-3.63 / 3.20-4.46 / 2.19 | 1.67-5.53 / 3.80-5.61 / 2.13 |
| protocol ii of a row (`eval_ii_*`) | 2.06-3.45 / 2.47-3.45 / 0.41 | 1.84-4.74 / 2.39-4.74 / 0.55 |
| fidelity renders | 3.38-3.45 / 3.38-3.45 / 0.00 | 3.73-4.74 / 3.73-4.74 / 0.00 |

**The model** (the same form as Note 1's job steps):
- each step's start, linear in splats through the two scenes' largest starts;
- its growth:
  - **per splat** for `npz2ply` (C3DGS's `npz2ply.py` decodes every splat to INRIA's `.ply` in a child process,
    `kaggle/e3q_c3dgs.py:251-256`) and for the `.ply` load (`e3p_inria.read_inria_ply`, every splat into tensors,
    `kaggle/gn_e4p_scene.py:537`), at the larger measured rate (`npz2ply` 3.92 KB per splat, train's; treehill's was
    3.23);
  - **fixed** for the runner's build, a row's protocol ii and the fidelity renders, whose growth did not rise with
    splats on the two scenes, at the larger measured growth;
- times Note 1's host margin, 1 + 11.92%.
- The model is above both measured scenes: without the margin, `npz2ply` reads 7.31 GB on train (7.30 measured) and
  18.99 GB on treehill (16.39 measured).
- These steps run in the job's process after C3DGS's process has ended, so they do not depend on where C3DGS's images
  are.

**Per scene** (GB; a scene's host peak is the larger of Note 1's figure and these steps'):

| Scene | Splats | Note 1: start device / CPU retry | `npz2ply` | `.ply` load | runner build | protocol ii | fidelity | Corrected: start device / CPU retry |
|---|---|---|---|---|---|---|---|---|
| bonsai | 1,244,819 | 9.27 / 15.96 | 9.22 | 4.22 | 6.69 | 4.59 | 3.98 | 9.27 / 15.96 |
| counter | 1,222,956 | 9.20 / 14.70 | 9.11 | 4.21 | 6.67 | 4.58 | 3.97 | 9.20 / 14.70 |
| kitchen | 1,852,335 | 11.27 / 17.67 | 12.10 | 4.66 | 7.15 | 4.91 | 4.30 | **12.10** / 17.67 |
| room | 1,593,376 | 10.42 / 17.54 | 10.87 | 4.48 | 6.95 | 4.77 | 4.16 | **10.87** / 17.54 |
| truck | 2,541,226 | 13.54 / 15.34 | 15.36 | 5.17 | 7.69 | 5.27 | 4.66 | **15.36** / **15.36** |
| drjohnson | 3,405,153 | 20.50 / 20.50 | 19.46 | 5.80 | 8.35 | 5.72 | 5.11 | 20.50 / 20.50 |
| playroom | 2,546,116 | 13.55 / 16.73 | 15.39 | 5.17 | 7.69 | 5.27 | 4.66 | **15.39** / 16.73 |

- **Four scenes' host peaks at their start device rise:** kitchen, room, truck and playroom, through `npz2ply`. truck's
  CPU-retry figure rises by 0.02 GB. drjohnson's, bonsai's and counter's do not change.
- **Feasibility is unchanged:** these are host figures. No GPU figure, start device or covered size changes, and the
  largest host peak, drjohnson's 20.50 GB, is below the session's 33.66 GB.

**Pairing** (17 h: below 0.8 x 33,658,318,848 bytes = 26.93 GB):
- **At the start devices:** 12 of 21 pairs fit (Note 1: 14). They are bonsai with counter, kitchen, room, truck or
  playroom; counter with kitchen, room, truck or playroom; kitchen with room; and room with truck or playroom.
  kitchen-truck and kitchen-playroom no longer fit.
- **Retry-safe** (the sum still below the limit if either scene falls back to its CPU images; Note 1's rule for the
  session-assignment note): the same 4 pairs as Note 1, bonsai-counter 25.16 GB, bonsai-room 26.83, counter-kitchen
  26.87, counter-room 26.74. truck, drjohnson and playroom still run alone.

**The session assignment becomes Note 4** (17 e.4), which uses these figures. `bench/gn/e5_feasibility.py` gains these
five steps after this note, with a test that it reproduces the table above.

**Not changed:** E5's rows, points, primaries, bars and verdict; Note 1's GPU model, start devices and covered sizes;
Note 2.

### Amendment 17 Note 4 (2026-10-11, before any E5 run): the session assignment (17 e.4)

Amendment 17 e.4 asks for this dated note before any E5 run: which scenes run in which session and on which GPU, from
e.3 (Notes 1 and 3) and g (with Amendment 18 d's row), under h's host-memory rule. It also says how E5's job handles
the deadline (17 f; Note 2 C6). It is an estimate, it reads no gate-scene data, and it changes no row, point, primary,
bar or verdict. The assignment is committed as `kaggle/e5_sessions.json`.

**Inputs.**
- **Time per scene:** `bench/gn/e5_estimate.estimate(1)` (17 g with 18 d's `ogc_gram_ours`), low to high: bonsai
  10,909-14,377 s; counter 9,937-12,885; kitchen 11,028-16,874; room 11,384-16,422; truck 5,572-8,770; playroom
  7,930-13,447; drjohnson 9,552-18,546. drjohnson's images are on the CPU throughout (Note 1), so its figures are
  multiplied by 1.01255, the largest of E5p's three CPU-against-GPU ratios at j = 0 (`gn5p_meta_train.json`, process
  `j0_p1` against `j0_p0`: C3DGS's evaluation 413.65 / 408.52 s over 7 rows; the process's wall time 1.0048; fine-tuning
  1.0072).
- **Time per process:** the same estimate split into a scene's part before its processes (the fetch, the download, the
  runner, protocol ii of the uncompressed model, the GN pass, note ii) and its four processes, each with its decoded
  rows (`npz2ply`, the `.ply` load, protocol ii, the fidelity renders). The parts sum to the scene's figure. On E5p's
  train (attempt 2) the split gives 1,586-1,708 s for a j = 0 process and 785-874 s for j = -1 or +1. The measured
  processes, the C3DGS run plus the decoding steps named for it, took 1,609 and 1,616 s at j = 0 and 791 and 816 s at
  j = -1 and +1. Per process at the high end (s; j = 0 seeds 0 and 1, then j = -1 and +1): kitchen 6,061, 6,061, 2,005,
  2,005; room 5,719, 5,719, 2,127, 2,127; counter 4,429, 4,429, 1,670, 1,670; drjohnson 7,022, 7,022, 1,832, 1,832;
  truck 2,916, 2,916, 1,099, 1,099; bonsai 4,865, 4,865, 1,973, 1,973; playroom 4,921, 4,921, 1,426, 1,426.
- **Setup:** about 420 s with the wheel restored (E4q: restore 58.2 s, install 160.0 s, C3DGS's build 202.4 s). E5's
  OGC preflight adds about 23 s (E5p attempt 2: 23.1 s), which the spare times below absorb.
- **The limits,** counted from setup's end: a C3DGS run must end by **39,180 s** (17 f: 11.5 h less the 1,800 s reserve,
  less setup; the job's timeout ends a C3DGS run there, `kaggle/gn_e5_scene.py:315`), and a scene starts by **33,780 s**
  (the notebook's start cutoff, 9.5 h less setup). A lane's predicted end below includes its last process's decoded
  rows, so it is held to 39,180 s too.
- **Host:** Note 3's corrected peaks (GB, start device / after a CPU retry): bonsai 9.27 / 15.96; counter 9.20 / 14.70;
  kitchen 12.10 / 17.67; room 10.87 / 17.54; truck 15.36 / 15.36; drjohnson 20.50 / 20.50; playroom 15.39 / 16.73. The
  limit is 0.8 x 33,658,318,848 bytes = 26.93 GB (17 h).

**The rule: Note 1's retry-safe pairing, as Note 3 restates it, unchanged.** Two scenes run at the same time only if
their summed host peaks stay below 26.93 GB when either falls back to its CPU images. The retry-safe pairs are
bonsai-counter, bonsai-room, counter-kitchen and counter-room, and only scenes from these pairs overlap. truck,
drjohnson and playroom run alone. No lane lock is used.

**The assignment** (three sessions; lane i on GPU i; scenes in the order given; times in s from setup's end, low to
high):

| Session | Lane | Scenes, in order | Second scene starts | Lane ends | Spare at the high end |
|---|---|---|---|---|---|
| S1 | 0 | kitchen, room | 11,028-16,874 | 22,412-33,296 | 5,884 |
| S1 | 1 | counter | - | 9,937-12,885 | 26,295 |
| S2 | 0 | drjohnson, truck | 9,552-18,546 | 15,124-27,317 | 11,863 |
| S3 | 0 | bonsai, playroom | 10,909-14,377 | 18,839-27,824 | 11,356 |

- Every scene starts before 33,780 s, and every lane ends before 39,180 s at the high end with no retry.
- **Why three sessions:** kitchen is retry-safe only with counter, so nothing may follow counter in lane 1 while kitchen
  or room may still run. truck, drjohnson and playroom must each run alone, and together they need 40,762 s at the high
  end, more than one lane's 39,180 s.
- **Order:** within a lane the longer scene runs first. S2 and S3 have one lane each, so their second GPU stays idle, as
  does S1's lane 1 after counter. Every session still uses the accelerator *GPU T4 x2*, whose sessions had Note 1's
  33.66 GB of RAM.
- **Sessions run in the order S1, S2, S3.** Each later session attaches every earlier E5 session's output of the same
  attempt; the notebook restores each scene from the output with the most settled processes.

**The host peak at every overlap** (GB; only S1 has two lanes):

| Overlap | When | Both at their start devices | First scene on CPU images | Second scene on CPU images |
|---|---|---|---|---|
| kitchen with counter | from the start | 21.30 | 26.87 | 26.79 |
| room with counter | only if counter outlasts kitchen (counter ends 9,937-12,885; room starts 11,028-16,874) | 20.07 | 26.74 | 25.57 |

Every figure is below 26.93 GB. In S2 and S3 one scene runs at a time: drjohnson 20.50, truck 15.36, bonsai 9.27 (15.96
after a CPU retry), playroom 15.39 (16.73).

**Session-hours** (setup included): S1 6.34-9.37 h, S2 4.32-7.71 h, S3 5.35-7.85 h; **16.0-24.9 h in all**, against
Kaggle's 30 GPU-hours a week. This assumes the week's quota is unused when S1 starts; a session that does not fit the
week's remaining quota waits for the next week.

**The deadline.** These are readings of 17 f and Note 2 C6, set against 17 i. No protocol rule changes: the rows,
points, primaries, bars and verdict, 17 d's memory rule, and 17 i for every other failure stay as written.
- **(a) No process starts that is not predicted to finish.** Before each attempt of a process (its first run, a CPU
  retry, a rerun, or a deferred process resumed), the job compares the process's high estimate (above, x 1.01255 when
  its images are on the CPU) with the time left: the deadline, less the reserve, less the current time. If the estimate
  is larger, the process does not start and is deferred to a later session (Note 2 C6), with the estimate and the time
  left recorded. Within a scene the processes keep their order (17 d): once one is deferred, the scene's later
  processes are deferred with it. The existing rule (no C3DGS run starts with less than 60 s left) stays.
- **(b) A process the deadline's timeout ends anyway is "deadline-cut".** If a C3DGS run is ended by the timeout the
  deadline sets (the time left, when that is shorter than the job's 4 h run timeout), the attempt is recorded as
  `deadline_cut` and the process is deferred under C6. The process reruns whole, with the same seed and on the same
  device, in a later session. It is not a failure: it uses up no 17 i rerun, and it does not stop or drop the scene,
  even when it is the scene's first process before any results. A run ended by the 4 h run timeout itself is not
  deadline-cut and stays a failure under 17 i. The job measures nothing more from a cut attempt: none of its outputs is
  decoded or evaluated after the cut, and none counts as a result (17 i). Any rows the cut attempt had already measured
  (protocol ii or C3DGS's evaluation) are kept, report-only, in its attempt record, marked `deadline_cut`, and excluded
  from the verdict. The verdict uses only the whole rerun's rows. Its large files (`.npz`, `.ply`) are deleted after
  their paths and bytes are listed in the attempt's record. A process left running after the timeout is killed, and
  the kill is recorded. **This reads C6
  against 17 i:** the timeout is the deadline's own mechanism (17 f, Amendment 14 d), so a run it ends is read as a
  process not run because of the deadline (C6), not as a process that failed (17 i). If a cut attempt was itself 17 i's
  rerun (or a CPU retry), its kind carries over to the attempt that replaces it.
- **Where deferred processes run:** in the next session. A scene with an unsettled process is carried over and runs
  after that session's own lane. S2 and S3 have one lane, so the carried scene runs alone and Note 1's rule holds. If
  S3 leaves one, a session S4 with one lane runs only carried-over scenes; its notebook is built then. The carry-over is
  done by the notebook from the restored outputs, not by editing `kaggle/e5_sessions.json`.

**Known risks.**
- **S1, lane 0:** a retry of a kitchen j = 0 process at the high end (6,061 s) would end the lane 177 s past 39,180 s.
  Under (a), room's j = +1 process (high end 2,127 s, with 1,950 s left at its start) is then deferred to S2, not lost.
  A retry of a room j = 0 process (5,719 s) still fits. S1's lane 1, S2 and S3 absorb any single retry (the largest,
  drjohnson's j = 0 process on the CPU, is 7,022 s against S2's 11,863 s).
- **The wheel:** E5's notebooks attach E5p attempt 2's output, pinned to that version, whose `wheels/` holds the gsplat
  wheel for torch 2.11.0+cu128. If the image's key changed, the wheel is rebuilt. In E5p that took 3,974.2 s (attempt 1)
  and 3,922.0 s (attempt 2), and setup took 4,366.7 and 4,339.0 s in all. That is up to 3,946 s above the 420 s
  assumed here, which still fits S1 lane 0's 5,884 s of spare time, leaving about 1,938 s. With a rebuild, a retry of
  any S1 lane-0 process defers that lane's last process under (a).
- **Less RAM than 33.66 GB:** Note 2 C11 applies. The session runs its lanes one scene at a time, and processes the
  deadline then keeps from starting are deferred under (a) and C6.

**Not changed:** E5's scenes, rows, points, primaries, bars and verdict (Amendments 17 d and 18 f); Note 1's model, start
devices and covered sizes; Note 1's pairing rule as Note 3 restates it; Note 2 (C6 is read here, not changed); Note 3.

### Amendment 17 Note 4, erratum (2026-10-12, before any E5 run)

S2's session-hours read 4.32-7.71 h; the correct high figure is 7.70 h (7.7048 h, `e5_estimate`). The 16.0-24.9 h
total, every lane figure and the assignment are unchanged.

## Amendment 19 (2026-10-13, after E5's verdict and FINDINGS sections 19-20, and before any E6 code or data): E6, fine-tuning curves, in two parts: (a) descriptive, on flowers, treehill and train; (b) pre-registered, on E5's seven scenes

E5 ran on Kaggle in three sessions; its bundles are committed unchanged in `kaggle/gn_e5/S1/gn5/` (`9a90dabb`),
`kaggle/gn_e5/S2/gn5/` (`1710cc8a`) and `kaggle/gn_e5/S3/gn5/` (`88b5ebed`). FINDINGS section 19 reports its verdict,
pass (`de8690ca`, checked by `bench/gn/check_s19.py`, `63fe6de0`), and section 20 its secondaries (`847e39ee`,
`check_s20.py`, `8258a0b1`). This amendment registers **E6**: why it exists (a), its descriptive part (b), its
pre-registered part (c), the protocol both parts share (d), the measures (e), feasibility and sessions (f), the code
(g), notebooks and bundles (h), and how it stands with the earlier amendments (i). G0, G1, G2a, H2b, G2c, E2b's
criteria, E4p, E4q, E5p, E5 and Amendments 1-18 with their notes are unchanged except as stated here. This amendment's
own dated notes are titled "Amendment 19 note 1", "Amendment 19 note 2" and so on.

### a. Why E6

- **After fine-tuning, E5 has no rate-matched value.** Before fine-tuning E5 compares OGC's VQ with C3DGS's at equal
  rate, over three colour thresholds (P1). After C3DGS's 5,000-iteration fine-tuning it reports only the j = 0 pair:
  `ogc_gram_ft` - `c3dgs_ft` has mean +0.0604 dB (FINDINGS section 19). That pair is at unequal bytes: OGC's fine-tuned
  `.npz` is larger on five of the seven scenes and smaller on counter and kitchen (section 20, "Bytes after
  fine-tuning"). Only the two j = 0 processes fine-tune (Amendment 17 d), so there is one point per fine-tuned row and
  no curve.
- **E6 adds fine-tuning curves:** the same fine-tuning at j = -1 and j = +1 as at j = 0.
- **Two parts:**
  - **(a), descriptive** (b below): E5's protocol unchanged, plus fine-tuning at j = -1 and j = +1, on three scenes
    outside E5's seven: flowers, treehill and train. It has no verdict.
  - **(b), pre-registered** (c below): a new question on E5's seven scenes. Is OGC's gain after fine-tuning positive at
    equal rate? It has a primary, criteria and a verdict in E5's form.
- **Neither part re-judges E5.** E5's verdict, its bundles and FINDINGS sections 19 and 20 stand as written.
  `check_s19.py` and `check_s20.py` keep passing unchanged.

### b. Part (a): descriptive, on flowers, treehill and train

**Status.**
- **No pass or fail.** Part (a) applies no criterion, bar or verdict order, and nothing in it is a gate. Its numbers
  are reported per scene.
- **Pooled numbers** (part (a)'s scenes with E5's or with part (b)'s) are exploratory, labelled so, and reported apart
  from E5's verdict, from part (b)'s and from part (a)'s per-scene results.

**Scenes,** each INRIA's official 30k checkpoint, each descriptive, with its history:
- **flowers** (Mip-NeRF 360):
  - This project used it with its own gsplat checkpoints: an E2 held-out scene (Amendment 7), then an E2b scene and a
    development scene from Amendment 9 b on (kept by Amendment 10 b). That status comes from GN-VQ's work.
  - **No OGC-side or C3DGS-side choice was made on it.** No member of INRIA's flowers checkpoint has been fetched,
    loaded or rendered. Only the archive's zip directory, which lists its members, was read (E3's scouting, which
    derived its splat count from the `.ply` member's size, `kaggle/E3_SCOUTING.md`; Amendment 15 note i).
  - OGC's paper reports flowers in its C3DGS host (its Table 12).
- **treehill** (Mip-NeRF 360):
  - An E2 held-out scene with this project's checkpoints, then a development scene from Amendment 9 b on.
  - E4q ran INRIA's checkpoint inside C3DGS (Amendment 16 b and note i). OGC's `lam` = 1e-3 was chosen there by
    cross-validation on treehill and train (FINDINGS section 17), and E5's settings come from those two scenes
    (Amendment 17 d).
  - It can never be a gate scene (Amendment 16 b). E4q's rows are not reused.
- **train** (Tanks & Temples):
  - A development scene since Amendment 9.
  - E3p fetched and rendered INRIA's checkpoint, E3q to E5p ran it inside C3DGS, and E5's design was fixed on it
    (Amendment 17 d).
  - **It is rerun in E6.** E5p's rows are not cited: Amendment 17 c says no claim rests on E5p, and E5p's seed-1 process
    forced its images onto the CPU, which E5 does not (Note 2 C1).

**Excluded,** by E5's memory model (`bench/gn/e5_feasibility.py`; the figures are note 1's):
- **bicycle:** infeasible. Its C3DGS process exceeds the T4's 15.64 GB even with the images on the CPU, and its host
  peak is close to the session's 33.66 GB of RAM. Its INRIA checkpoint has also been read and rendered (E3p, E3r).
- **garden and stump:** infeasible under Note 1's rule as written: with the images on the CPU their C3DGS processes
  exceed the T4's 15.64 GB.
- No memory probe is planned for any of the three.

**Protocol:** E5's, unchanged (d), with one addition. The two j = 0 processes fine-tune `c3dgs` and `ogc_gram` as E5's
do, and **the j = -1 and j = +1 processes fine-tune them too**, the same way (5,000 iterations, from the copy with the
row's table and the copy's random states; Amendment 17 b). Every one of the four processes then has seven rows:
`c3dgs`, `ogc_plain`, `ogc_scalar`, `ogc_gram`, `ogc_gram_ours`, `c3dgs_ft` and `ogc_gram_ft`.

**Predictions** (written before any E6 data and checked after it, per scene; not criteria):
1. **P1 > 0:** BD-PSNR of `ogc_gram` against `c3dgs`, as Amendment 17 d computes it.
2. **P2 > 0:** BD-PSNR of `ogc_gram` against `ogc_scalar`.
3. **The BD-PSNR after fine-tuning is below P1:** BD-PSNR of `ogc_gram_ft` against `c3dgs_ft`, computed as P1 with the
   fine-tuned rows' protocol ii PSNR and `.npz` bytes at j = -1, 0 and +1 (seed 0), is below the scene's P1.

Each prediction is reported per scene as holding or not, with its values. A BD-PSNR that is missing (no shared byte
range, Note 2 C2) makes its prediction "not checkable", reported so. None has a bar against noise, and none decides
anything.

### c. Part (b): pre-registered, on E5's seven scenes

**The question:** inside C3DGS, after its fine-tuning, does OGC's VQ beat C3DGS's own at equal rate?

**Disclosure** (written before any part (b) data):
- **This hypothesis was formed after seeing E5's results on these seven scenes.** It was formed from the after-fine-tuning
  lead (+0.0604 dB, FINDINGS section 19) and from section 20's finding that the lead is at unequal bytes. Nothing else in
  part (b) was chosen on those results. The rows, points, K, `lam`, the fine-tuning's iterations, the fit, the rounding,
  the criteria and the verdict order are E5's (Amendment 17 b and d, Note 2 C2 and C7).
- **Part (b) is not a held-out test, and it makes no held-out claim.**
  - E5's scenes have informed E5's verdict and sections 19-20.
  - Before E5, bonsai, counter, kitchen, room and truck were also used by E2 and E2c with this project's own
    checkpoints (Amendment 15 d's disclosure, kept by Amendment 17 d).
  - OGC's paper reports bonsai, counter, kitchen and room in its C3DGS host.
  - Section 12's remark that a later held-out claim needs new scenes or checkpoints applies to part (b) as to any claim.
  - Part (b) tests a stated hypothesis with fresh runs on known scenes, and is reported that way.
- **E5's rows are not reused.** Part (b) runs fresh processes, j = 0 included. Seeded C3DGS runs are not reproduced on
  the GPU (FINDINGS section 15; `paper/CLAIMS.md` E2), so E5's j = 0 rows cannot form one curve with new j = -1 and
  j = +1 rows. No E5 row enters any part (b) number.
- **E5's verdict is untouched.** Part (b)'s replication of P1 (below) is report-only and changes nothing in E5, whatever
  it reads.

**Scenes:** E5's seven (bonsai, counter, kitchen, room, truck, drjohnson, playroom). INRIA's 30k checkpoints are fetched
through Amendment 15 note i's pins, with E5's start devices, covered sizes, datasets and data factors
(`kaggle/e5_scenes.py`, Amendment 17 Notes 1 and 2).

**Processes,** in E5's order (`e5.E5_PROCESSES`), each on the scene's start device (Note 2 C1: no forced device):
j = 0 with seed 0, j = 0 with seed 1, j = -1 with seed 0 and j = +1 with seed 0.

**Rows:** in every process `c3dgs` (C3DGS's own `vq_features`, row 1) and `ogc_gram` (OGC's `gram_kmeans` with
`metric="gram"`, Amendment 17 b's call), then both fine-tuned: `c3dgs_ft` and `ogc_gram_ft` (Amendment 17 b's
fine-tuning, 5,000 iterations).
- **Not computed:** `ogc_plain`, `ogc_scalar` and `ogc_gram_ours`. They serve E5's P2 and Amendment 18 d's check, which
  E5 settled: P2 passed, and `ogc_gram_ours` equalled `ogc_gram` in all 28 processes (section 19). Part (b) uses
  neither. Dropping them shortens each process and lowers its host peak (no second `[n, 16, 16]` copy, `vq.py:29`).
- **OGC's code** comes through Amendment 18 c's chain with note 3's sources. In a process whose chain ends at `derived`,
  `ogc_gram` is `ogc_derived`'s, recorded in the `impl` column (Amendment 18 e, note 3).
- Every row is saved before any row is evaluated, and evaluated by protocol ii and by C3DGS (17 b, 17 e.2).

**The primary,** per scene `s`: **P_FT = BD-PSNR(`ogc_gram_ft` against `c3dgs_ft`)**. It is computed exactly as E5's P1,
with the fine-tuned rows in place of the unfine-tuned ones:
- each curve is a fine-tuned row's protocol ii test PSNR against its `.npz` bytes at j = -1, 0 and +1, seed 0, one
  process per point;
- the fit is Amendment 9 a's domain-scaled fit (`g2.bd_psnr_scaled`), of degree 2 through the three points, over the
  overlap of the two curves' byte ranges only;
- a scene whose two curves share no byte range has no P_FT. It enters `P_bar` as 0 and counts as not positive, with its
  value reported as missing (Note 2 C2).

**P_FT passes if all three hold,** with r(x) = round(x, 9) and every comparison strict (Note 2 C7):
1. r(`P_bar`) > 0, where `P_bar` is the mean of P_FT over the n scenes;
2. #{s : r(P_FT,s) > 0} >= (7 n + 9) // 10 (5 of 7, 5 of 6, 4 of 5);
3. r(`P_bar`) > 2 x r(`SE_noise`), where `SE_noise` comes from the fine-tuned rows' j = 0 seed pair, computed as in
   Amendment 17 d:
   - `D_sp` is the protocol ii PSNR of `ogc_gram_ft` minus that of `c3dgs_ft` in the j = 0 process with seed p;
   - `D_s` is the mean of `D_sp` over the two processes;
   - `v_s` is the sum over the two processes of (`D_sp` - `D_s`)^2;
   - `SD_pool` = sqrt(mean of `v_s` over the n scenes) and `SE_noise` = `SD_pool` / sqrt(2 n).

**The verdict:** part (b) passes if P_FT passes.
- **`incomplete`** if n < 5 after drops.
- **`incomplete`** also if a primary row is missing in any of a non-dropped scene's four processes after one rerun of
  that process, whole, with the same seed (17 d, 17 i, Note 2 C9). The primary rows are `c3dgs_ft` and `ogc_gram_ft`,
  protocol ii's PSNR and the `.npz` bytes. A fine-tuned row cannot exist without its unfine-tuned row, so losing
  `c3dgs` or `ogc_gram` loses the primary too.
- Verdict order: `incomplete` > `fail` > `pass`.
- The verdict is computed locally over every part (b) session's committed bundle, by part (b)'s verdict module (g). A
  session's own summary holds per-scene parts only, never a verdict (Note 2 C5).
- Every part is reported whatever the outcome: each scene's P_FT and its two curves, `D_sp`, `D_s`, `v_s`, `P_bar`,
  `SD_pool`, `SE_noise` and the count of positive scenes.

**Secondaries (descriptive, no bars):**
1. **P1 replicated in a new run (report only):** BD-PSNR(`ogc_gram` against `c3dgs`) over the same processes'
   unfine-tuned rows, with its j = 0 `D_s` and `SE_noise` and E5's three criteria evaluated as a description. It is set
   beside E5's P1 and does not re-judge E5.
2. **The bytes after fine-tuning, per point:** `c3dgs_ft` and `ogc_gram_ft`'s `.npz` bytes in each of the four
   processes, their difference and ratio, and the same before fine-tuning. Also BD-rate(`ogc_gram_ft` against
   `c3dgs_ft`), with the same fit, undefined when the two curves share no PSNR range.
3. **The quantizer records** of every fine-tuned row in all four processes, by Amendment 18 note 2: `qa_at_save`,
   `table_range` and `codebook_int8`. Every unfine-tuned row also has its `qa_at_save` and `table_range`.

### d. The protocol both parts share: E5's

- **C3DGS** at `2a234af5` with Amendment 13 b's build and the `<cstdint>` retry where the image needs it (18 b);
  Amendment 13 g's chunked `eigh` and `det`; Amendment 14 f's seeding; C3DGS's geometry VQ once per process, shared by
  its rows; the fork, the copy and E4p's three checks (17 b).
- **The rows' settings:** K = 4,096; the colour threshold 6e-7 x 3^j at j = -1, 0, +1 (2e-7, 6e-7, 1.8e-6); OGC's call
  with `lam` = 1e-3, 15 iterations, seed 0 and chunk 25,000 (17 b, e.1); fine-tuning 5,000 iterations, with the labels
  checked to survive (17 b).
- **Evaluation:** protocol ii (Amendment 12 a) on each decoded row, and C3DGS's evaluation with 17 e.2's CPU fix on for
  every process (Note 2 C13). Before the processes, E5's harness phase per scene: the runner, protocol ii of the
  uncompressed model, the full-train-view 16 x 16 GN pass, and note ii's geometry, reference renders and coverage
  (17 c, d).
- **Data:** the data factor from INRIA's `cfg_args` and the dataset. flowers and treehill use `images_4` (data factor
  4). INRIA's treehill `cfg_args`, read in E4q, names `images_4` at `-r 1`, and the scene loaded at 1267 x 832
  (`kaggle/gn_e4q/gn4q/gn4q_meta_treehill.json`). flowers' `cfg_args` has not been read. train is at data factor 1,
  through E3p's pinned members, as E5p. E5's seven use E5's (Note 2 C4 for Deep Blending).
- **Start devices:** by Note 1's rule (17 d, e.3): the GPU if the model's upper end with the colour step, x 1.14, fits
  the T4 with the images on the GPU, else the CPU. For E5's seven they are Note 1's; for flowers, treehill and train,
  note 1 of this amendment gives them. treehill ran with its images on the CPU in E4q (Amendment 16 note i, under a
  model with GN-VQ's rows); under Note 1's model it starts on the GPU (note 1). E4q's measured peaks are note 1's
  context.
- **Drop rules** as Note 2 C3 and C4. A scene is not started, and is reported `dropped` with the reason, if its
  `cfg_args` give `sh_degree` other than 3, or if its loaded size (from `cfg_args` and the first image, by INRIA's
  size rule) is not one note 1 (part (a)) or Note 1 (part (b)) covers. `eval` and `white_background` are recorded, and
  `eval` = False is flagged. In part (b) a drop shrinks n.
- **Memory, failures and the deadline, unchanged:**
  - 17 d's memory rule (one retry with `--data_device cpu` on running out of GPU memory, then the scene's later runs
    on the CPU; a scene whose first process also runs out on the CPU before any results is dropped);
  - 17 i (a failure before a scene's results allows a rerun after a dated bug-fix note; after results, one whole rerun
    with the same seed);
  - Note 2 C9, C11, C12 and C13;
  - Note 4's guard (a) and deadline-cut (b), with each process's high estimate from note 1's model, and Note 4's
    carry-over of deferred processes into the next session of the same part;
  - Note 2 C6: each process records its Kaggle image, and any curve or j = 0 pair spanning images is reported so
    (18 b).
- **OGC's code and data:** Amendment 18 c's chain and bundle guard, with note 3's sources; OGC's files are never
  committed or bundled, and the private dataset stays private (18 c).

### e. Measures

**Part (a), per scene and per process:** every measure E5 reports for a scene, and the fine-tuning curves.
- **Amendment 17 d's primaries:** P1 and P2 with their curves, `D_sp`, `D_s` and `v_s` (per scene; no `P_bar` and no
  criteria).
- **Amendment 17 d's secondaries:**
  - `ogc_scalar` - `ogc_plain` and `ogc_plain` - `c3dgs`, each as BD-PSNR and as the paired j = 0 difference;
  - BD-rate for every pair of the four rows;
  - `ogc_gram` - `c3dgs` before and after fine-tuning at j = 0;
  - codewords used, index entropy and per-array bytes per row;
  - note ii's fidelity per angle, as the mean PSNR and as the PSNR of the pooled MSE.
- **Amendment 18 d's comparison** of `ogc_gram_ours` with `ogc_gram`: label agreement, the codebooks' largest absolute
  difference, colour-array bytes, and protocol ii's difference with its `SE_noise`.
- **What FINDINGS section 19 reports per scene:** the rows at j = 0, the checks (`cfg_args`, the camera frame, the
  split, the loaded size), and per session the image, setup, job times against note 1's estimate, and host peaks
  against note 1's model.
- **What FINDINGS section 20 reports per scene:**
  - the bytes after fine-tuning and their ratio;
  - the quantizer records (Amendment 18 note 2);
  - C3DGS's evaluation against protocol ii;
  - SSIM and LPIPS, with E5's BD fit on them;
  - time per row.
- **New:** the fine-tuning curves. BD-PSNR and BD-rate of `ogc_gram_ft` against `c3dgs_ft` over the three seed-0
  points (prediction 3), and both fine-tuned rows' bytes at every point.

**Part (b):** the primary with every part (c), the three secondaries (c), and as report-only measures:
- `ogc_gram_ft` - `c3dgs_ft` at each point;
- C3DGS's evaluation of every row;
- SSIM and LPIPS;
- per-array bytes, codewords used and index entropy;
- note ii's fidelity per angle;
- time and memory per row and process.

### f. Feasibility and sessions

- **Amendment 19 note 1, dated and committed alone before any E6 code** (17 e.3's method). It gives:
  - **the covered loaded sizes:** flowers and treehill at data factor 4, train at data factor 1, each with its source;
  - **per scene, the GPU and host figures** by Note 1's GPU model with Note 3's host model and margin, also times E5's
    largest observed host miss (bonsai, x 1.094 of Note 3's figure, FINDINGS section 19);
  - **the start devices;**
  - **the session plan for both parts:** E5's estimate model (`bench/gn/e5_estimate.py`) with each part's rows. The
    fine-tuned rows E5 did not run are taken at FINDINGS section 20's per-row fine-tuning times (365.2-698.4 s), with
    their C3DGS evaluation and decoded-row steps at the model's rates. E5's observed times are given as context only
    (every job but truck's came in below the estimate's low end, section 19).
- **One lane per session** unless the session RAM and 17 h's pairing rule (below 0.8 x the session's RAM even if
  either scene falls back to its CPU images, Note 1's rule as Note 3 restates it, with the x 1.094 miss) allow two
  (Note 2 C11).
- **Each session holds scenes of one part.** A part's deferred processes run in that part's next session, or in an
  added session of that part, whose notebook is built then (Note 4).

### g. Code (after this amendment and note 1; none yet)

- **E5's files stay byte-identical:** `kaggle/e5_scenes.py`, `kaggle/gn_e5_scene.py`, `bench/gn/e5.py`,
  `bench/gn/e5_verdict.py`, `bench/gn/e5_estimate.py`, `bench/gn/e5_feasibility.py`, `kaggle/build_gn_e5_bench.py` and
  E5's notebooks. `check_s19.py`, `check_s20.py` and E5's tests keep passing unchanged.
- **`kaggle/gn_e6_scene.py`,** copied from `kaggle/gn_e5_scene.py`. A test pins its diff against `gn_e5_scene.py` to the
  scene-module import and the lines that select the processes, the rows and the fine-tuned rows, and nothing else.
- **`kaggle/e6_scenes.py`,** the scene module for both parts: pins, splat counts, start devices, covered sizes,
  datasets, data factors, and each part's processes and rows.
  - **flowers' pins are new.** Its three members (`point_cloud.ply`, `cameras.json`, `cfg_args`) are pinned from the
    archive's zip directory (offset, sizes, CRC32) under Amendment 15 d's header-read rule, with no member fetched.
  - treehill's pins are Amendment 16 note i's (`kaggle/gn_e4q_scene.py`), and train's are E3p's.
  - E5's seven come from `kaggle/e5_scenes.py` by import.
- **Part (b)'s verdict** is a new module that imports `bench/gn/e5.py`'s functions (BD, curves, `j0_diffs`, `noise`,
  `r9`, `positives_needed`), with no copy and no edit.
- **Part (a)'s reader** takes part (a)'s bundles per scene, with no verdict.
- **E6's estimate and feasibility** go in a new module that imports E5's and reproduces note 1's tables by test.
- **The notebook builder** (h).
- **A dry run** on stand-ins, alone, never alongside the pytest gate, before any E6 run.

### h. Notebooks, titles and bundles

- **One Kaggle notebook per session**, titled "E6 OGC <part> S#": "E6 OGC descriptive S#" for part (a) and
  "E6 OGC FT-curves S#" for part (b).
- **Bundles `E6_bundle_S#.zip`, arcname `gn6/`.** Sessions are numbered across both parts in the order they run, which
  note 1 sets. A 17 i rerun after a dated bug-fix note adds `_a2` (Note 2 C8).
- Each session attaches every earlier E6 session's output of its part, E5p attempt 2's output for the wheel (pinned to
  that version), "E3p INRIA pilot" where train runs, and the private dataset "E5p OGC source 49ccae72".

### i. How E6 stands with the earlier amendments

- **E5's scenes in part (b).**
  - No rule in Amendment 17 d or 18 treats E5's scenes as used up or bars a later gate on them.
  - Amendment 16 a kept them untouched "until a later amendment registers a gate on them". Amendment 17 did, and this
    amendment registers another.
  - Part (b) departs from Amendment 17 d's statement for E5 that nothing was chosen on these scenes: its hypothesis was
    chosen on E5's results. That is disclosed (c), and part (b) claims nothing held out.
- **Amendments 9 b and 10 b:** flowers, treehill and train are development scenes, and no later held-out claim may use
  them. Part (a) makes no claim.
- **Amendment 16 b:** train and treehill can never be gate scenes. Part (a) has no gate.
- **Amendment 17 c:** no claim rests on E5p. E6 does not cite E5p; train is rerun.
- **Amendment 18 d:** `ogc_gram_ours` runs in every E5p and E5 process. Part (a) keeps it. Part (b) omits it, as an E6
  design that 18 d does not govern.
- **Amendment 17 a:** GN-VQ stays retired; E6 has no GN-VQ row.
- **Unchanged:** E5's scenes, rows, primaries, bars, verdict and bundles; Amendments 17 and 18 with all their notes;
  FINDINGS sections 19 and 20; Amendment 11 b's frozen method. E6 adds no scene, row or criterion to E5.

### Amendment 19 note 1 (2026-10-13, after Amendment 19 (`f7716485`) and before any E6 code): covered sizes, memory, start devices and the session plan (19 f)

Amendment 19 f asks for this dated note before any E6 code. It is an estimate, not a measurement. It reads no scene
data beyond what earlier work recorded (no member of INRIA's flowers checkpoint, no pixel, splat value, render or
metric of any E6 scene), and it changes no row, point, primary, bar or verdict of Amendment 19. Its arithmetic is E5's own
model, run by import with E6's inputs and with no edit to E5's files:
- `bench/gn/e5_feasibility.py` (Note 1's GPU model, Note 3's host model and margin) through `feasibility()`, with
  `scene_inputs` given E6's scenes;
- `bench/gn/e5_estimate.py` (17 g, 18 d, Note 4) through `scene_parts`, with E6's rows.

E6's estimate and feasibility module reproduces the tables below by test (19 g). GB are 10^9 bytes.

**Covered loaded sizes** (19 d, 17 d; Note 2 C3: a loaded size not covered makes the scene a drop):

| Scene | Splats (source) | Data factor | Loaded size, views (source) | Covered |
|---|---|---|---|---|
| flowers | 3,636,448 (the `.ply` member's 901,840,636 bytes at 248 per splat, `kaggle/E3_SCOUTING.md`) | 4 | 1256 x 828, 173 (E2's data-factor-4 size: `kaggle/gn_e2/gn2/gn2_meta_flowers.json`, `render_parity.view_size`, 151 train + 22 test views) | at most 1257 x 828 pixels (ceil(5025 / 4) x ceil(3312 / 4); the full size 5025 x 3312 and 173 images are `tilequant_run4_analysis.SCENE_META`), 173 views |
| treehill | 3,783,761 (`kaggle/E3_SCOUTING.md`; Amendment 16 note i) | 4 | 1267 x 832, 141 (E4q's loaded size from `cfg_args` `images_4` at `-r 1` and the first image: `kaggle/gn_e4q/gn4q/gn4q_meta_treehill.json`; E2's the same) | 1267 x 832, 141 views |
| train | 1,026,508 (E3p's pins) | 1 | 980 x 545, 301 (E5p's: `bench/gn/e5_feasibility.E5P`, from `gn5p_meta_train.json`) | 980 x 545, 301 views |

- **flowers' `cfg_args` has not been read;** treehill's names `images_4` at `-r 1`. The covered size allows one pixel of
  rounding on the width above E2's size, which is gsplat's own resize of the full image, not the dataset's `images_4`
  file that INRIA's loader reads.
- **Not covered: flowers at `images` with `-r -1`** (INRIA's cap of the full image, 1600 x 1054). With the images on the
  GPU its figure is 16.48 GB, above the T4, so it would start on the CPU (12.49 GB). If flowers' `cfg_args` names that
  set, flowers is reported dropped under C3, with the reason.
- **E5's seven** keep Amendment 17 Note 1's covered sizes and start devices (`kaggle/e5_scenes.py`).

**GPU and host per scene** (GB):
- **GPU:** Note 1's sensitivity pass (lower to upper end), then the upper end with OGC's colour step, x 1.14, against the
  T4's 15.64 GB. "Gap" is Note 1's check: the 0.37 GB by which E5p's train process exceeded the sensitivity pass's
  upper end, scaled per splat and added to the upper end, x 1.14.
- **Host:** Note 3's peak with its +11.92% margin; "x 1.094" multiplies it by E5's largest observed miss (bonsai: the
  C3DGS step's measured 10,144,792,576 bytes against Note 3's 9,272,390,285, FINDINGS section 19).

| Scene, covered size | Sensitivity: GPU images / CPU images | + colour x 1.14: GPU / CPU images | Start | Gap, GPU images | Host at start / x 1.094 | Host, CPU images (retry) / x 1.094 | Largest job step x 1.14 |
|---|---|---|---|---|---|---|---|
| flowers, 1257 x 828 | 9.35-11.42 / 7.19-9.26 | 14.93 / 12.47 | GPU | 16.43 | 20.56 / 22.49 | 20.56 / 22.49 | 7.24 (coverage) |
| treehill, 1267 x 832 | 9.25-11.42 / 7.47-9.64 | 14.93 / 12.90 | GPU | 16.49 | 21.25 / 23.25 | 21.25 / 23.25 | 7.28 (coverage) |
| train, 980 x 545 | 4.07-4.55 / 2.14-2.62 | 7.10 / 4.90 | GPU | 7.52 | 8.55 / 9.36 | 10.71 / 11.72 | 6.54 (coverage) |

- **Every job step is below the T4.** No step of the job (the runner's build, the GN pass, protocol ii, the orbit and
  fidelity renders, note ii's coverage) is flagged on any of the three. flowers' and treehill's host peaks come from
  `npz2ply` (Note 3's step), so they do not depend on where the images are.
- **Start devices:** flowers, treehill and train start with their images on the GPU, by Note 1's rule (the "+ colour"
  figure). flowers and treehill fit with 0.71 GB to spare.
- **The gap check would flip flowers and treehill to the CPU** (16.43 and 16.49 GB). Note 1's rule does not use it
  (for E5's seven it changed no start device). So they start on the GPU, and 17 d's memory rule decides at run time:
  - out of GPU memory before any results: one retry with `--data_device cpu`, and the scene's later runs on the CPU;
  - after results: that retry is 17 i's one rerun (Note 2 C9).
- **Measured context, not the model:**
  - treehill in E4q, images on the CPU, with GN-VQ's rows as well: the process peaked at 7.76 GB allocated (8.51
    reserved), and the job's step at 18.43 GB host (`npz2ply` 16.39). With the images on the GPU, the images term
    adds 141 x 1267 x 832 x 12 bytes = 1.78 GB.
  - train in E5p: 4.92 GB allocated (5.38 reserved) with the images on the GPU; host 10.20 GB in the CPU-image process.
- **Fine-tuning at j = -1 and j = +1 is new and not measured.** In E5 a j = 0 process, which fine-tunes two rows,
  peaked at -0.004 to +0.246 GB against the same scene's j = -1 and j = +1 processes, which do not (`max_memory_allocated`
  in the seven `gn5_meta_<scene>.json`). Every E5 process peak is below Note 1's figure. The host peak was set by the
  j = +1 process on every scene, not by fine-tuning.
- **Part (b)'s scenes:** Note 1's start devices and Note 3's host figures stand. Times 1.094 they read (start device /
  CPU retry): bonsai 10.14 / 17.46, counter 10.07 / 16.08, kitchen 13.23 / 19.33, room 11.89 / 19.19, truck 16.81 /
  16.81, drjohnson 22.43 / 22.43, playroom 16.83 / 18.31. Part (b) runs fewer rows (no second `[n, 16, 16]` copy, three
  saved states instead of six), so these are upper bounds.
- **Excluded (19 b),** at E2's data-factor-4 sizes (`gn2_meta_<scene>.json`):

  | Scene | Splats | Loaded size, views | + colour x 1.14: GPU / CPU images | Host / x 1.094 |
  |---|---|---|---|---|
  | bicycle | 6,131,954 | 1236 x 822, 194 | 22.39 / 19.69 | 32.39 / 35.44 |
  | garden | 5,834,784 | 1297 x 840, 185 | 21.59 / 18.83 | 30.98 / 33.89 |
  | stump | 4,961,797 | 1244 x 825, 125 | 18.06 / 16.31 | 26.84 / 29.37 |

  - All three are above the T4 with the images on the CPU, so they are infeasible under Note 1's rule.
  - bicycle's host figure times 1.094 is also above the session's 33.66 GB.

**Pairing** (17 h; Note 1's rule as Note 3 restates it, with the x 1.094 miss; the limit is 0.8 x 33,658,318,848 bytes =
26.93 GB):
- **Part (a): no pair fits even at the start devices.** flowers with treehill 42.31 GB, flowers with train 29.61,
  treehill with train 29.81 (46.30, 32.40 and 32.61 times 1.094).
- **Part (b):** Note 3's four retry-safe pairs, times 1.094, are above the limit: bonsai-counter 27.53, bonsai-room
  29.35, counter-kitchen 29.40, counter-room 29.26 GB.
- **So every E6 session runs one lane, one scene at a time** (19 f).

**Time per scene** (s; an estimate). The model is `e5_estimate.scene_parts`, with each part's rows:
- **part (a):** `extra_rows` 1, E5's five rows;
- **part (b):** `extra_rows` -2, so the model counts one OGC row, `ogc_gram`;
- **the j = 0 processes' fine-tuned rows** come from the model (17 g: E4p's fine-tuning scaled by pixels, and at the
  upper end also by splats);
- **the four fine-tuned rows E5 did not run** (two in each of the j = -1 and j = +1 processes) each take FINDINGS
  section 20's per-row fine-tuning time: 365.2 s (truck) at the low end and 698.4 s (kitchen) at the high end. To that
  are added its C3DGS evaluation and its decoded-row steps (`npz2ply`, the `.ply` load, protocol ii, the fidelity
  renders) at the model's rates;
- **drjohnson** runs on the CPU, so its figures are x 1.01255 (Note 4's `cpu_ratio`);
- **fetch times:** flowers' compressed `.ply` size is not in the repository, so its uncompressed 901.84 MB bounds the
  fetch. treehill's is Amendment 16 note i's pin (829.12 MB). train's members come from E3p's attached copies, with no
  fetch, as in E5p.

| Part | Scene | Low - high | Before the processes (high) | Processes at the high end: j = 0 seed 0, j = 0 seed 1, j = -1, j = +1 |
|---|---|---|---|---|
| (a) | flowers | 9,905 - 19,458 | 836 | 6,216, 6,216, 3,095, 3,095 |
| (a) | treehill | 9,649 - 19,587 | 831 | 6,373, 6,373, 3,004, 3,004 |
| (a) | train | 6,613 - 8,928 | 611 | 1,708, 1,708, 2,450, 2,450 |
| (b) | bonsai | 10,248 - 14,783 | 700 | 4,027, 4,027, 3,015, 3,015 |
| (b) | counter | 9,600 - 13,645 | 685 | 3,723, 3,723, 2,757, 2,757 |
| (b) | kitchen | 10,231 - 17,092 | 742 | 5,181, 5,181, 2,995, 2,995 |
| (b) | room | 10,507 - 16,571 | 729 | 4,801, 4,801, 3,120, 3,120 |
| (b) | truck | 5,613 - 9,852 | 741 | 2,391, 2,391, 2,164, 2,164 |
| (b) | drjohnson | 8,669 - 18,578 | 838 | 6,131, 6,131, 2,739, 2,739 |
| (b) | playroom | 7,599 - 14,124 | 752 | 4,244, 4,244, 2,442, 2,442 |

- **Totals:** part (a) 26,168-47,972 s, part (b) 62,467-104,645 s.
- **The per-process high figures are what Note 4 (a)'s guard compares** for E6. A process whose images are on the CPU
  after a retry is taken x 1.01255; drjohnson's figures already are.
- **E5's observed jobs, context only:** against E5's own model (`extra_rows` 1) six of the seven came in at 0.656
  (room) to 0.887 (playroom) of the low end; truck's came in at 1.104 of the low end, inside its range (FINDINGS
  section 19).

**The session plan** (times from setup's end; Note 4's limits: every C3DGS run ends by 39,180 s and every scene starts by
33,780 s, with setup taken at 420 s as in Note 4; E5's setups took 383.0-599.8 s):
- **Part (b) runs first,** as S1-S3: it is the pre-registered part. Part (a) follows as S4-S5. Each session holds one
  part (19 f).
- **The lanes:** part (b)'s high total (104,645 s) needs at least three lanes of 39,180 s, and part (a)'s (47,972 s) two.
- **Within each part,** the assignment is the one that leaves the most spare time in its tightest lane, of every
  assignment of the part's scenes to that many lanes that meets both limits at the high end.
- **Within a lane** the longer scene runs first (Note 4). Part (b)'s tightest session runs first, so that a deferred
  process carries into a later part (b) session.

| Session, part | Title | Scenes, in order | Later scenes start (low - high) | Lane ends (low - high) | Spare at the high end | Session hours, setup included |
|---|---|---|---|---|---|---|
| S1, (b) | E6 OGC FT-curves S1 | playroom, counter, truck | counter 7,599 - 14,124; truck 17,199 - 27,769 | 22,812 - 37,620 | 1,560 | 6.45 - 10.57 |
| S2, (b) | E6 OGC FT-curves S2 | drjohnson, room | room 8,669 - 18,578 | 19,176 - 35,149 | 4,031 | 5.44 - 9.88 |
| S3, (b) | E6 OGC FT-curves S3 | kitchen, bonsai | bonsai 10,231 - 17,092 | 20,479 - 31,876 | 7,304 | 5.81 - 8.97 |
| S4, (a) | E6 OGC descriptive S4 | flowers, train | train 9,905 - 19,458 | 16,518 - 28,386 | 10,794 | 4.71 - 8.00 |
| S5, (a) | E6 OGC descriptive S5 | treehill | - | 9,649 - 19,587 | 19,593 | 2.80 - 5.56 |

- **Every scene starts before 33,780 s, and every lane ends before 39,180 s,** at the high end with no retry. With
  setup at E5's longest (599.8 s) both limits move 180 s earlier, and every lane still fits (S1's spare 1,380 s).
- **25.20-42.98 session-hours in all,** against Kaggle's 30 GPU-hours a week. At the high end the plan spans at least
  two weeks of quota, and a session that does not fit the week's remaining quota waits for the next week (Note 4).
- **Bundles** `E6_bundle_S1.zip` to `E6_bundle_S5.zip`, arcname `gn6/` (19 h). Each part (b) session attaches the earlier
  part (b) sessions' outputs, and S5 attaches S4's.

**Known risks.**
- **S1:** a retry of a playroom or counter j = 0 process (4,244 or 3,723 s at the high end) exceeds S1's 1,560 s
  spare. Under Note 4 (a) truck's last processes are then deferred and carried into S2, after S2's own lane (truck's
  j = -1 and j = +1 processes take 2,164 s each, against S2's 4,031 s). S2 and S3 carry into the next part (b)
  session, and any process S3 leaves runs in an added part (b) session, whose notebook is built then (Note 4).
- **The wheel:** E5p attempt 2's output is attached for `wheels/`. A rebuild (3,922.0 s in E5p) exceeds S1's spare.
  The guard then defers S1's last processes, as above.
- **flowers and treehill on the GPU** have 0.71 GB of margin, and the gap check reads above the T4. An out-of-memory
  failure takes 17 d's CPU retry, with the time x 1.01255.
- **flowers' loaded size and `cfg_args`** are read at run time. A size above 1257 x 828 or `sh_degree` other than 3
  drops it (C3). S4 then runs train alone.

**Not changed:** Amendment 19's parts, rows, points, primary, criteria, verdict and measures; E5's scenes, start devices
and covered sizes (Note 1); Note 1's GPU model; Note 3's host model; Note 4's limits and rules.

### Amendment 19 note 1, erratum (2026-10-13, before any E6 code)

Note 1's pairing bullet for part (a) summed flowers' host peak at `images` with `-r -1` (21.06 GB), a size note 1 does
not cover, instead of its covered size, 1257 x 828 (20.56 GB, note 1's table). The correct sums are flowers with
treehill 41.81 GB (45.74 times 1.094; note 1 read 42.31 and 46.30) and flowers with train 29.11 GB (31.85; note 1 read
29.61 and 32.40). treehill with train, 29.81 GB (32.61), was right. Every pair is still above 26.93 GB, so every E6
session still runs one lane. No other figure, the start devices, the covered sizes and the session plan are unchanged.
The figures are `bench/gn/e6_feasibility.py`'s, committed with E6's code.

### Amendment 19 note 2 (2026-10-13, after E6's code and before any E6 run): flowers' metadata read

This note records how flowers' pins were taken. It changes no row, point, primary, criterion, verdict, covered size or
start device of Amendment 19 and note 1.

- **What 19 g said:** flowers' three members are pinned from the archive's zip directory "with no member fetched".
- **What was done instead,** before E6's code (`kaggle/gn_e6_flowers/header_read.py`, its output
  `header_read.json`; committed in `9f79e414`):
  - the archive's zip directory was read;
  - `cameras.json` and `cfg_args` were fetched whole (size and CRC32 checked), parsed and deleted;
  - the `.ply` member was inflated one output byte at a time up to and including `end_header`.
  - Only counts, sizes and options were kept, and no splat byte was decompressed. There were 13 HTTP requests to
    INRIA's archive and 4 to the dataset zip's directory (for the download path's check: names and sizes only).
- **Why it is allowed:**
  - **The rule:** Amendment 15 d's header-read rule: "Reading a scene's camera count, image sizes and splat count (from
    `cameras.json` and the `.ply` header), with no pixel, splat value, render or metric, does not count as touching
    the scene." That covers `cameras.json` and the `.ply` header.
  - **`cfg_args`:** the rule does not name it. It holds INRIA's training options only, with no pixel, splat value,
    render or metric.
  - **Gate scenes:** Amendments 16 a and 17 a protect only the seven gate scenes, and flowers is not one.
- **The values read:**
  - `cfg_args`: `images` = `images_4`, `resolution` = 1, `sh_degree` = 3, `eval` = True, `white_background` =
    False;
  - `cameras.json`: 173 cameras, every one 5025 x 3312;
  - the `.ply` header: `element vertex` 3,636,448, INRIA's 62 properties, a 1,532-byte header (header plus 248 bytes
    per splat equals the member's size);
  - the archive's directory matches E3p's pins, Amendment 15 note i's and Amendment 16 note i's.
- **The pins** (method 8, deflate; offsets are the local headers'):

| Member | Local header offset | Compressed bytes | Bytes | CRC32 |
|---|---|---|---|---|
| `flowers/cameras.json` | 4,262,105,030 | 22,533 | 69,212 | `a1754f07` |
| `flowers/cfg_args` | 4,262,127,613 | 137 | 169 | `f05f10c7` |
| `flowers/point_cloud/iteration_30000/point_cloud.ply` | 4,263,145,091 | 810,228,197 | 901,840,636 | `5aaeb803` |

- **Consequence: none for the plan.**
  - Note 1's covered size for flowers (at most 1257 x 828 pixels, 173 views) and its start device (the GPU) stand.
  - `images_4` at `-r 1` is the set note 1 covers, and `sh_degree` is 3, so flowers is not a drop under Note 2 C3.
  - The loaded size is still read from the first image at run time (17 d).
  - The `.ply` member's compressed size (810,228,197 bytes) is below the uncompressed 901,840,636 that note 1's
    estimate took as its fetch bound, so note 1's times stay upper bounds.

## Amendment 20 (2026-10-20, after FINDINGS sections 21-24 and before any E7 code or data): E7, a within-process dissection of why OGC's lead shrinks with fine-tuning, on E5's seven scenes

E6 ran on Kaggle in five sessions; its bundles are committed unchanged in `kaggle/gn_e6/S1/gn6/` to `S5/gn6/`
(`87cc6a59`, `94551278`, `13a95aa1`, `9ce9b36e`, `6ff4877e`). FINDINGS section 21 reports part (b)'s verdict, pass
(`6bd340a0`, `check_s21.py` `251c305c`), section 22 its descriptive follow-up (`4686acc0`, `check_s22.py` `faedf2dd`),
section 23 part (a) (`0049d81f`, `check_s23.py` `52b6ab0c`), and section 24 the analysis-only corrections from the
design of this experiment (`083fb93b`, `check_s24.py` `46695420`). This amendment registers **E7**: why it exists (a),
the disclosure (b), scenes and processes (c), rows and arms (d), the guards and logs (e), the primaries and their
tests (f), the secondaries (g), the outcomes, written before any data (h), the protocol (i), feasibility and sessions
(j), the code (k), notebooks and bundles (l), the limits (m) and how E7 stands with the earlier amendments (n). G0, G1,
G2a, H2b, G2c, E2b's criteria, E4p, E4q, E5p, E5, E6 and Amendments 1-19 with their notes are unchanged except as
stated here. This amendment's own dated notes are titled "Amendment 20 note 1" and so on.

### a. Why E7

- **OGC's lead shrinks with C3DGS's fine-tuning.** Before it, at equal rate over three colour thresholds, OGC's VQ leads
  C3DGS's by P1 replicated `P_bar` 0.3556 dB; after it, by P_FT `P_bar` 0.0425 dB (FINDINGS section 21). The gap
  closed is 0.3556 - 0.0425 = 0.3131 dB. Why is open (`paper/CLAIMS.md` gap 3).
- **What is known** (section 24): fine-tuning trains every colour row (the K codewords and the kept splats' own
  colours), opacity and the geometry tables, and not positions (code reading); both colour grids re-fit during it,
  OGC's AC grid widening x 1.59 to 3.16 and the DC grid narrowing more for C3DGS; the AC re-fit's documented effect is
  on bytes, and its effect on PSNR is untested; the exploratory correlations run against the re-fit as the cause; and
  fine-tuning closes most of whatever gap the VQ left (slope 0.73, partly an identity).
- **E7 holds the candidate factors fixed in turn, inside the same forked process,** so that each comparison is between
  fine-tunings that start from the same model, tables, quantizer state and random states (Amendment 17 b's fork and
  copy): the colour grids (arm G), the codewords under a fixed grid (arm CG), everything but the codewords (arm K) and
  each method's own grid (arm O), against C3DGS's own fine-tuning (arm R).
- **E7 does not re-judge E5 or E6.** Their verdicts, bundles and FINDINGS sections 19-24 stand as written.

### b. Disclosure (written before any E7 data)

- **The hypotheses were formed after seeing E5's and E6's results on these seven scenes,** and after section 24's
  exploratory analysis of E6 part (b)'s bundles. E7's primaries test interventions within each scene; **E7 makes no
  held-out claim.**
- The scenes' history is Amendment 19 c's disclosure, unchanged: E2 and E2c used bonsai, counter, kitchen, room and
  truck with this project's own checkpoints; OGC's paper reports bonsai, counter, kitchen and room in its C3DGS host;
  E5 and E6 part (b) ran all seven.
- **No E5 or E6 row is reused.** Seeded C3DGS runs are not reproduced on the GPU (FINDINGS section 15), so every E7
  number comes from E7's own processes.
- **The margin and the test form (f) were chosen from E6 part (b)'s noise** (`SD_pool` 0.0326, section 21; the
  across-scene SD of P_FT, 0.0373, section 22 a) and from E6's cross-run comparison (section 22 f), before any E7 data.
- **E7's standard error is `SD_pool` / sqrt(n), not E5's and E6's `SD_pool` / sqrt(2 n)** (f). Each primary is a mean
  over scenes of one BD per scene from the seed-0 curve; `SD_pool` estimates the noise of one process's paired
  difference, so the standard error of that mean is `SD_pool` / sqrt(n). E5's and E6's `SE_noise` is the standard error
  of a mean of two seeds per scene, which their BD values are not. Recomputed with `SD_pool` / sqrt(n) (FINDINGS section 25, `1b063523`), E5's P1 and P2
  and E6's P_FT still pass their criterion 3 (P_FT at 3.45 x the corrected standard error against the registered 4.9);
  E7's write-up reports this beside E7's own numbers, and it changes no earlier verdict.

### c. Scenes and processes

**Scenes:** E5's seven (bonsai, counter, kitchen, room, truck, drjohnson, playroom), INRIA's 30k checkpoints through
Amendment 15 note i's pins, with E5's start devices, covered sizes, datasets and data factors (`kaggle/e5_scenes.py`;
Amendment 17 Notes 1 and 2).

**Processes per scene,** each on the scene's start device (Note 2 C1), in this order:

| Process | j | seed | Rows |
|---|---|---|---|
| `j-1_p0` | -1 | 0 | every row of d |
| `p0` | 0 | 0 | every row of d, and the replicate R pair |
| `j+1_p0` | +1 | 0 | every row of d |
| `p1` | 0 | 1 | every row of d |
| `j-1_p1` | -1 | 1 | `c3dgs`, `ogc_gram`, `c3dgs_ft`, `ogc_gram_ft` (arm R) only |
| `j+1_p1` | +1 | 1 | `c3dgs`, `ogc_gram`, `c3dgs_ft`, `ogc_gram_ft` (arm R) only |

The seed-0 processes give every arm's curve; `p1` gives the j = 0 seed pair for the noise (f); `j±1_p1` with `p1` give
a second, seed-1 curve for the shared-grid rows and arm R, so that P1 and P_FT each have two BD values per scene (g.5;
CLAIMS gap 8).

### d. Rows and arms

**Unfine-tuned rows** (in the four full processes; the shared-grid pair in all six):
- `c3dgs` and `ogc_gram`: C3DGS's own `vq_features` and OGC's `gram_kmeans` with `metric="gram"` (Amendment 17 b's
  call), each saved with **the shared pre-fine-tuning grid**: the colour quantizers' state when `compress_gaussians`
  returns, which is the checkpoint's own feature range (section 24), as in E5 and E6.
- `c3dgs_own` and `ogc_gram_own`: the same tables, each saved with **its own grid**: each colour quantizer's scale and
  zero point set from that row's own table part (`_features_dc`, `_features_rest`; codewords and kept rows), computed
  as C3DGS's observer computes them (torch's min/max qparams for `qint8`, per-tensor affine) from the part's minimum
  and maximum, so that no value of the table lies outside it. No quantizer module is called to do this.

**Fine-tuned arms,** each a fine-tuning of 5,000 iterations through C3DGS's own `finetune`, started from the copy with
the row's table installed and the copy's random states (Amendment 17 b), one per method (`c3dgs`, `ogc_gram`) and arm:

| Arm | Row names | Colour grids (`features_dc_qa`, `features_rest_qa`) | What trains |
|---|---|---|---|
| **R** | `c3dgs_ft`, `ogc_gram_ft` | moving, as C3DGS does (observer on) | everything C3DGS trains (as E6) |
| **G** | `c3dgs_ft_g`, `ogc_gram_ft_g` | frozen at the restored pre-fine-tuning state (observer off) | everything C3DGS trains |
| **CG** | `c3dgs_ft_cg`, `ogc_gram_ft_cg` | as G | everything but the K codewords' DC and AC rows |
| **K** | `c3dgs_ft_k`, `ogc_gram_ft_k` | as G | only the K codewords' DC and AC rows |
| **O** | `c3dgs_ft_o`, `ogc_gram_ft_o` | frozen at the row's own grid (as `*_own`) | everything C3DGS trains |
| **R, replicate** (`p0` only) | `c3dgs_ft_r2`, `ogc_gram_ft_r2` | as R | as R |

- **"Everything C3DGS trains"** is its seven Adam groups (section 24): the colour table, `_opacity`, `_scaling`,
  `_rotation`, `_scaling_factor` and `_xyz` (whose learning rate is 0 when a trained checkpoint is loaded).
- **Freezing a grid:** after the restore and install and before `finetune`, `disable_observer()` on both colour
  quantizers (for O, after setting the own grid). Fake quantization stays on, so fine-tuning remains
  quantization-aware against the frozen grid. The next row's restore puts the observer flags back (the copy holds the
  quantizers' `state_dict`).
- **Freezing the codewords (CG):** a gradient hook on `_features_dc` and `_features_rest` that zeroes rows `[:K]`.
  Adam's state is new at each fine-tuning (`training_setup`), so those rows' moments stay 0 and their update is
  exactly 0.
- **Training only the codewords (K):** the same hook zeroing rows `[K:]` (the kept splats' colours), and
  `requires_grad_(False)` on `_opacity`, `_scaling`, `_rotation`, `_scaling_factor` and `_xyz` for that row; the next
  row's restore puts `requires_grad` back.
- **The geometry quantizers** (`opacity_qa`, `scaling_qa`, `scaling_factor_qa`, `rotation_qa`) run as C3DGS runs them in
  every arm; their state at save is recorded (e).
- **The replicate pair** repeats arm R from the same copy and random states, so that it differs from R only by the
  GPU's nondeterminism.
- **Not computed:** `ogc_plain`, `ogc_scalar` and `ogc_gram_ours` (settled by E5; Amendment 19 c's reasons).

Every row is saved before any row is evaluated, and evaluated by protocol ii and by C3DGS (17 b, 17 e.2). For a
frozen-grid arm, C3DGS's evaluation keeps the observer off, so it evaluates with the grid the row was saved with.

### e. Guards and logs

- **The inverted no-movement guard,** at every fine-tuned row's save, before `save_npz`: every tensor, row block and
  grid the arm freezes must be bit-identical to its state before `finetune` (host snapshots taken after the install;
  `torch.equal`; for a grid, E4p's `qa_snapshot` and `qa_changed`, empty). A failed guard fails the row with the
  differences recorded (`frozen_changed`), as Amendment 18 note 2's guard does; for a primary row it counts as a lost
  primary row (f).
- **The existing guard stays:** recording a row must not move a colour quantizer (Amendment 18 note 2).
- **Logged for every fine-tuned row** (report only): Amendment 18 note 2's `qa_at_save`, `table_range` and
  `codebook_int8`, and, new, the trained table against **the pre-fine-tuning grid** and against **the grid the row is
  saved with**, each for AC and DC and separately for the codewords (rows `[:K]`) and the kept rows (`[K:]`): the
  number of values outside the grid and the largest distance beyond it in grid steps. Also the geometry quantizers'
  scale and zero point at save, and the labels' survival.

### f. The primaries and their tests

For an arm X, **BD_X** is the BD-PSNR of `ogc_gram_ft_X` against `c3dgs_ft_X` (for R, `ogc_gram_ft` against
`c3dgs_ft`), computed exactly as E6's P_FT (Amendment 19 c): each curve the row's protocol ii test PSNR against its
`.npz` bytes at j = -1, 0 and +1, seed 0, one process per point; Amendment 9 a's domain-scaled fit of degree 2 through
the three points, averaged over the overlap of the two curves' byte ranges; a missing BD (no shared byte range) enters
as 0 and counts as not positive (Note 2 C2). r(x) = round(x, 9), every comparison strict (Note 2 C7).

**The two primaries,** per scene s:
1. **Δ_refit,s = BD_G,s - BD_R,s:** what holding both colour grids fixed during fine-tuning does to OGC's lead.
   Positive: the grids' re-fit reduces OGC's lead.
2. **Δ_cb,s = BD_CG,s - BD_G,s:** what freezing the K codewords does to OGC's lead, under the fixed grid. Positive:
   codebook training reduces OGC's lead.

**Noise, per primary,** in E5's form (Amendment 17 d), on the j = 0 seed pair of the primary's paired difference:
- for Δ_refit, `d_sp` = (`ogc_gram_ft_g` - `c3dgs_ft_g`) - (`ogc_gram_ft` - `c3dgs_ft`) in protocol ii's PSNR in the
  j = 0 process with seed p; for Δ_cb, the same with CG and G;
- `d_s` the mean of the two, `v_s` the sum of squared deviations (with two values, the sample variance of one
  process's paired difference), `SD_pool` = sqrt(mean of `v_s` over the n scenes), with n degrees of freedom (one per
  scene);
- **`SE` = `SD_pool` / sqrt(n).** Each primary averages one BD per scene, from the seed-0 curve (one process per point),
  so its standard error is that of a mean of n single-process values. E5's and E6's `SD_pool` / sqrt(2 n) would be the
  standard error of a mean over two seeds per scene, which the BD values are not (b). The j = 0 point's noise stands
  for the BD's (Amendment 17 d's reading); BD-level noise is checked by the robustness reading below.

**Each primary has two tests, superiority and equivalence. Each test type is one family of two hypotheses (one per
primary), Holm-corrected at a family-wise 0.05, with the two primaries ordered by that test's own p-value** (t(q, n)
is Student's quantile with n degrees of freedom; the statistics use r(`Δ_bar`) and r(`SE`)):
- **Superiority (two-sided),** in E5's criteria form.
  - **Order:** the primary with the larger |`Δ_bar`| / `SE` first.
  - **The first** is superior, with sign σ = sign of r(`Δ_bar`), if all three hold:
    1. r(`Δ_bar`) ≠ 0;
    2. #{s : sign(r(Δ_s)) = σ} >= (7 n + 9) // 10 (5 of 7);
    3. |r(`Δ_bar`)| > c_sup,1 x r(`SE`), c_sup,1 = t(1 - 0.0125, n) (two-sided 0.025; 2.841 at n = 7).
  - **The second** is tested only if the first is superior, with the same three criteria and
    c_sup,2 = t(1 - 0.025, n) (two-sided 0.05; 2.365 at n = 7). If the first is not superior, neither is the second.
- **Equivalence (two one-sided tests)** at margin **δ = 0.07 dB**, on the smaller of the two one-sided margins,
  m = (δ - |r(`Δ_bar`)|) / r(`SE`). Δ is equivalent at level α when m > t(1 - α, n), which is both
  r(`Δ_bar`) - t(1 - α, n) x r(`SE`) > -δ and r(`Δ_bar`) + t(1 - α, n) x r(`SE`) < δ.
  - **Order:** the primary with the larger m first.
  - **The first** is equivalent if m > c_eq,1 = t(1 - 0.025, n) (each one-sided test at 0.025; 2.365 at n = 7).
  - **The second** is tested only if the first is equivalent, with c_eq,2 = t(1 - 0.05, n) (each one-sided test at
    0.05; 1.895 at n = 7). If the first is not equivalent, neither is the second.

**Why δ = 0.07 dB** (22% of the 0.3131 dB gap). With `SE` = `SD_pool` / sqrt(n) and n = 7, a TOST at one-sided level
α has about 80% power at a true Δ of 0 when δ >= (t(1 - α, n) + t(0.90, n)) x `SE` (a normal-theory approximation
that treats `SE` as known), with t(0.90, 7) = 1.415. Under three assumptions about the noise of Δ, from E6 part (b):

| Assumption | Per-scene SD of Δ (dB) | `SE` (n = 7) | Smallest δ, first in Holm's order (α 0.025) | Second (α 0.05) |
|---|---|---|---|---|
| pessimistic: the two arms' fine-tunings independent, each as noisy as E6's paired difference (sqrt(2) x 0.0326) | 0.0461 | 0.0174 | 0.066 | 0.058 |
| scene spread: Δ varies across scenes as P_FT does (0.0373, section 22 a) | 0.0373 | 0.0141 | 0.053 | 0.047 |
| optimistic: the arms' noise as correlated as E6's cross-run comparison (sqrt(2) x 0.0120, section 22 f) | 0.0170 | 0.0064 | 0.024 | 0.021 |

Which primary comes first in Holm's order depends on the data, so δ must be powered in the first position. 0.07 dB is
the smallest round value powered there under both the pessimistic and the scene-spread assumptions (about 86% power
under the pessimistic one, 96% under the scene-spread one); 0.05 dB, the earlier proposal, would have about 37% and
72% there. A smaller margin would be powered only under the optimistic assumption, which E7 measures (g.6) but cannot
assume in advance.

**A pre-registered robustness reading for BD-level noise:** each primary's tests are recomputed with `SE` replaced by
`SE_BD` = sqrt(2) x `SD_BD` / sqrt(n), in the same convention as `SE`:
- `SD_BD` = sqrt(mean over the n scenes of (BD_R,s from the seed-0 curve - BD_R,s from the seed-1 curve)^2 / 2) (g.5):
  the pooled noise of one curve's BD, as `SD_pool` is of one process's paired difference (the two curves share no
  process);
- times sqrt(2) because each primary is the difference of two arms' BD values, taken as independent, with arm R's
  BD-level noise standing for every arm's;
- divided by sqrt(n) because each primary averages one BD difference per scene.

A primary whose outcome (h) differs between `SE` and `SE_BD` is reported **fragile**; the outcome with `SE` is the one
of record.

**Completeness:** a primary is `incomplete` if n < 5 after drops, or if any of its four arm rows (for Δ_refit
`c3dgs_ft`, `ogc_gram_ft`, `c3dgs_ft_g`, `ogc_gram_ft_g`; for Δ_cb the G and CG rows), or their unfine-tuned rows, is
missing in any of a non-dropped scene's four full processes after one rerun of that process, whole, with the same seed
(17 d, 17 i, Note 2 C9). A failed inverted guard on such a row is a missing row. `incomplete` comes before every
outcome of h.

The verdict is computed locally over every E7 session's committed bundle by E7's verdict module (k); a session's own
summary holds per-scene parts only (Note 2 C5). Every part is reported whatever the outcome.

### g. Secondaries (report only, no bars)

1. **The codebook-alone share:** BD_K - BD_CG and BD_K - BD_R per scene, their means and j = 0 paired differences with
   `SE` in the primaries' form (`SD_pool` / sqrt(n)). K trains only the codewords and CG everything but them, so K
   against CG separates codebook training from the compensation by opacity, geometry and the kept colours.
2. **The own grid:** BD_O - BD_G per scene: fine-tuning with each method's own grid against the shared
   pre-fine-tuning grid. The own grid removes the clamping (OGC's codebook lies outside the shared grid, section 24)
   **and changes the step**: OGC's own grid is wider than the shared one, so its step is coarser, and C3DGS's own grid
   is fitted to a table inside the shared range. O against G therefore measures the removed clamping and the changed
   step together, not clamping alone; g.7 gives the step ratios.
3. **P1 with each method's own grid:** P1_own = BD-PSNR(`ogc_gram_own` against `c3dgs_own`) beside P1 =
   BD-PSNR(`ogc_gram` against `c3dgs`), in the same processes, per scene and as means, with their j = 0 paired
   differences. As in g.2, the own grid removes OGC's clamping and also coarsens OGC's step (and changes C3DGS's), so
   P1_own against P1 measures both together; it does not by itself say whether P1 understates OGC.
4. **P1 and P_FT replicated** (BD_R), with E5's three criteria evaluated as a description, beside E5's P1 and E6's
   P_FT. They re-judge nothing.
5. **BD noise (gap 8):** P1 and P_FT (BD_R) from the seed-1 curve (`j-1_p1`, `p1`, `j+1_p1`) beside the seed-0 curve,
   per scene, with their difference and the pooled `SD_BD` of f (for P1 and for P_FT). This is E5's and E6's protocol,
   so it bears on their P1 and P_FT as an estimate of BD-level noise, labelled so.
6. **Within-process fine-tuning noise:** per scene, (`ogc_gram_ft_r2` - `c3dgs_ft_r2`) - (`ogc_gram_ft` - `c3dgs_ft`)
   in `p0`, and each method's replicate difference; their across-scene SD against the primaries' `SD_pool`.
7. **The logs of e,** per arm: values outside the pre-fine-tuning grid and outside the saved grid, for AC and DC,
   codewords and kept rows; each arm's AC and DC scale after over before; the geometry quantizers. **And, for every row
   with an own grid (`*_own`, arm O), the own grid's step over the shared grid's step, for DC and AC, per method** (the
   scale ratio; arm O keeps its own grid fixed, so its ratio is the `*_own` row's).
8. **Bytes per arm and point;** BD-rate per arm pair (undefined without a shared PSNR range, not interpretable below a
   0.1 dB shared PSNR range, section 21's convention); C3DGS's evaluation, SSIM and LPIPS; time and memory per row.

### h. Outcomes, written before any data

For each primary, with "superior" from f's superiority test and "equivalent" from its TOST:

| Outcome | Δ_refit (grids frozen minus moving) | Δ_cb (codewords frozen minus training, grids fixed) |
|---|---|---|
| superior, positive; not equivalent | the grids' re-fit reduces OGC's lead after fine-tuning, by more than δ | codebook training reduces OGC's lead by more than δ: it helps C3DGS's codebook more |
| superior, negative; not equivalent | the re-fit increases OGC's lead: holding the grids costs OGC more than C3DGS (for example through its clamped codewords, g.2) | codebook training increases OGC's lead |
| superior and equivalent | a real effect within ±δ: the factor matters, but by less than 22% of the gap | as for Δ_refit |
| equivalent; not superior | the re-fit does not explain the shrink beyond ±δ | codebook training does not explain the shrink beyond ±δ |
| neither | inconclusive at E7's noise: no claim either way | inconclusive |
| `incomplete` | no reading | no reading |

- If **both are equivalent to 0,** the shrink is carried mostly by what neither primary holds fixed (opacity, the
  geometry tables and the kept colours training against whatever codebook the VQ left), which g.1 reads directly.
- If **Δ_cb is superior and positive,** g.1 (K against CG) says how much of it codebook training does alone.
- A **fragile** outcome (f) is reported as such beside its reading.

### i. The protocol: E6 part (b)'s

As Amendment 19 d for part (b), unchanged: C3DGS at `2a234af5` with Amendment 13 b's build, the `<cstdint>` retry
where the image needs it (18 b), Amendment 13 g's chunked `eigh` and `det`, Amendment 14 f's seeding; the fork, the copy
and E4p's three checks (17 b); K = 4,096; the colour threshold 6e-7 x 3^j at j = -1, 0, +1; OGC's call with `lam` 1e-3,
15 iterations, seed 0, chunk 25,000; fine-tuning 5,000 iterations with the labels checked to survive; protocol ii and
C3DGS's evaluation with 17 e.2's fix (Note 2 C13); E5's harness phase per scene; the data, start devices, drop rules,
memory rules, 17 i, Note 2 C6, C9, C11 and C12, Note 4's guard and deadline-cut and its carry-over within E7; Amendment
18 c's chain and bundle guard with note 3's sources.

### j. Feasibility and sessions (an estimate, not a measurement)

**Per row, from E6 part (b)'s bundles** (`row_time_s`, `eval_ii_time_s`, `fidelity_time_s`, `npz2ply_time_s`,
`process_wall_s`, and each job's time less its processes' wall times for the harness): a fine-tuned row's fine-tuning
and save took 331-809 s by scene, its job-side evaluation 33-53 s, and C3DGS's evaluation about 60 s a row (E5p: 413.7 s
for 7 rows). So an added fine-tuned row costs about 430-920 s by scene, an added `*_own` row about 110 s, a full E7
process one E6 process plus 8 fine-tuned and 2 `*_own` rows, and a `j±1_p1` process about one E6 process.

| Scene | E6 part (b) job (s) | E7, whole scene (h) | Seed-0 half (h, high) | Seed-1 half (h, high) | Sessions |
|---|---|---|---|---|---|
| truck | 6,015 | 6.8-7.3 | | | one |
| playroom | 7,020 | 8.4-8.8 | | | one |
| bonsai | 8,115 | 9.7-10.3 | | | one |
| counter | 8,085 | 10.1-10.5 | | | one |
| drjohnson | 8,805 | 10.5-11.0 | 7.6 | 3.8 | **two** |
| room | 8,850 | 10.7-11.2 | 7.7 | 3.8 | **two** |
| kitchen | 10,095 | 12.7-13.4 | 9.2 | 4.5 | **two** |

- **The budget:** a session allows 11.5 h less the 1,800 s reserve, 39,600 s, less the setup (383-600 s in E5 and E6),
  about 39,000 s for the scenes. A scene whose high estimate exceeds it is split.
- **How a split scene runs:** the first session runs the harness and the seed-0 processes (`j-1_p0`, `p0` with the
  replicate, `j+1_p0`), so that every arm's curve comes from one session and one image; the second runs the harness
  again (the GN cache is per session; Amendment 17 Note 2's `gn_history`) and the seed-1 processes (`p1`, `j-1_p1`,
  `j+1_p1`). The j = 0 seed pair and the seed-1 curve then span two sessions, which Note 2 C6 reports if the images
  differ.
- **Sessions,** one lane each (no pair is below 0.8 x the session's RAM under Note 3's model with E6's x 1.094 miss,
  Amendment 19 note 1), scenes in sequence within a session: kitchen (seed 0), room (seed 0), drjohnson (seed 0),
  kitchen and room (seed 1), drjohnson (seed 1), truck, playroom, bonsai, counter. Nine sessions.
- **Total: about 69-73 GPU-hours of jobs, plus about 1.1 h for the three repeated harness phases and about 1-1.5 h of
  setup, so about 71-75 GPU-hours,** two and a half weeks or more of a 30 h per week Kaggle quota.
- **Amendment 20 note 1,** dated and committed alone before any E7 code, recomputes this from E5's estimate model
  (`bench/gn/e5_estimate.py`) with E7's rows, by test, and fixes the session order and the split.

### k. Code (after this amendment and its note 1; none yet)

- **E5's and E6's files stay byte-identical,** by test (sha256): E5's list (Amendment 19 g) and `kaggle/e6_scenes.py`,
  `kaggle/gn_e6_scene.py`, `bench/gn/e6.py`, `bench/gn/e6_estimate.py`, `bench/gn/e6_feasibility.py`,
  `kaggle/build_gn_e6_bench.py` and E6's notebooks. `check_s19.py` to `check_s24.py` keep passing unchanged.
- **The one shared file that changes is `kaggle/e4p_hooks.py`:** an opt-in per-row hook in the fine-tuning branch
  (`:447-500`), called after the restore and install and before C3DGS's `finetune`, and again just before the save;
  its default does nothing. A test runs E4p's, E5's and E6's forks on the CPU stand-in with and without the change and
  asserts that the saved arrays and records are bit-identical; their dry runs pass unchanged.
- **New files beside E6's:**
  - `kaggle/e7_hooks.py`: the arms of d through that hook (freezing grids and row blocks, the own grids, the replicate),
    the guards and the logs of e;
  - `kaggle/e7_scenes.py`: E5's seven by import, and the processes and rows of c and d;
  - `kaggle/gn_e7_scene.py`: copied from `gn_e6_scene.py`, its diff pinned by test;
  - `bench/gn/e7.py`: the verdict of f, importing `bench/gn/e5.py`'s BD and noise functions, the t quantiles by
    `scipy.stats`;
  - `bench/gn/e7_estimate.py`: note 1's table, reproduced by test;
  - `kaggle/build_gn_e7_bench.py` and the notebooks (l).
- **Tests,** on the CPU stand-in: each arm's guard passes on an honest run and fails when a frozen value is moved by
  hand; a frozen grid stays bit-identical through a stand-in `finetune`; the own grid leaves no table value outside
  it; Adam leaves zero-gradient rows bit-identical; the verdict on constructed data reaches every outcome of h, Holm's
  order and the fragile flag; the diff pin; E5's and E6's byte identity.
- **A dry run** on the stand-ins, alone, never alongside the pytest gate, before any E7 run, including a split scene
  across two sessions.

### l. Notebooks, titles and bundles

- One Kaggle notebook per session, titled "E7 OGC FT-dissection S#"; bundles `E7_bundle_S#.zip`, arcname `gn7/`; a 17 i
  rerun after a dated bug-fix note adds `_a2` (Note 2 C8).
- Each session attaches every earlier E7 session's output, E5p attempt 2's output for the wheel (pinned to that
  version) and the private dataset "E5p OGC source 49ccae72".

### m. Limits, stated before any data

- **Compensation:** in CG, opacity, the geometry tables and the kept colours still train and can make up for frozen
  codewords; K against CG (g.1) measures part of this, not all of it.
- **Clamping under a fixed grid:** in G, CG and K, OGC's codewords outside the pre-fine-tuning grid stay clamped and get
  no gradient through the fake quantizer. O (g.2) and the `*_own` rows (g.3) remove the clamping but also change the
  step (OGC's own grid is wider, so its step is coarser), so they measure the two together and cannot separate
  clamping from step size.
- **The standard error:** `SE` = `SD_pool` / sqrt(n) takes the j = 0 point's noise for the BD's and leaves out how Δ
  varies from scene to scene; the robustness reading (f) and g.5 check the first, and the scene-spread row of f's power
  table bounds the second.
- **The geometry quantizers re-fit in every arm;** E7 records them and does not hold them.
- **BD noise:** only arm R and the shared-grid rows have a seed-1 curve; the other arms' BD values rest on one process
  per point, and their BD-level noise is taken from R's (f's robustness reading).
- **GPU nondeterminism:** fine-tunings from the same state differ; the replicate pair (g.6) measures it at one point per
  scene.
- **One GPU type (T4);** seven scenes; K = 4,096; INRIA's checkpoints; a split scene's seed pair can span two images
  (j).

### n. How E7 stands with the earlier amendments

- **E5's scenes:** no rule bars a later registration on them (Amendment 19 i); E7 discloses that its hypotheses came
  from E5's, E6's and section 24's results (b) and makes no held-out claim.
- **Amendment 17 a:** GN-VQ stays retired; E7 has no GN-VQ row.
- **Amendment 18 d:** `ogc_gram_ours` is not computed, as in E6 part (b).
- **Amendment 19:** E6's verdict, rows and bundles are untouched; E7's arm R repeats E6's fine-tuning and is reported
  beside it (g.4) without re-judging it.
- **Unchanged:** everything not named here.

### Amendment 20 note 1 (2026-10-20, after Amendment 20 (`53dde708`) and before any E7 code): the estimate from E5's model, the split and the session plan (20 j)

Amendment 20 j asks for this dated note before any E7 code. It is an estimate, not a measurement. It reads no scene data,
and it changes no scene, process, row, arm, guard, primary, test, margin or outcome of Amendment 20. It replaces 20 j's
time table, its nine-session list and its 71-75 GPU-hour total with the figures below. 20 j's rule is applied unchanged:
a scene whose high estimate exceeds the session's budget is split into its seed-0 half and its seed-1 half. Dace chose,
on 2026-10-20, to apply that rule to the model's figures as written.

**The model** is E6's (`bench/gn/e6_estimate.py`, Amendment 19 note 1), by import. That is E5's
`bench/gn/e5_estimate.py` with E6 part (b)'s rows and no edit to E5's or E6's files. E7's estimate module reproduces this
note's tables by test (20 k). E7's rows are added to it as follows:
- **every E7 process starts from E6's process with the same j and seed** (`c3dgs`, `ogc_gram` and arm R). The j = 0
  processes' fine-tuned rows are the model's, and the j = -1 and +1 ones are at FINDINGS section 20's per-row time;
- **a full process** (`j-1_p0`, `p0`, `j+1_p0`, `p1`) adds:
  - the eight fine-tuned rows of arms G, CG, K and O, each at E6's figure for a fine-tuned row E5 did not run: section
    20's per-row fine-tuning time (365.2 s at the low end, 698.4 s at the high end), its C3DGS evaluation and its
    decoded-row steps. That is 449-956 s per row by scene at the low to high end, before the CPU ratio;
  - the two `*_own` rows. They have no VQ and no fine-tuning: each is the model's save per splat, its C3DGS evaluation
    and its decoded-row steps, 87-260 s per row by scene;
- **`p0`** also adds the replicate pair, two more fine-tuned rows at the same figure;
- **`j-1_p1` and `j+1_p1`** are E6's j = -1 and j = +1 processes;
- **the harness before the processes** (fetch, download, runner, protocol ii of the uncompressed model, the GN pass and
  note ii) is E6's. A split scene runs it once in each of its two sessions;
- **drjohnson** runs with its images on the CPU (Amendment 17 Note 1), so its figures are x 1.01255
  (`e5_estimate.cpu_ratio()`).

**Time per scene** (s; the process figures are Note 4 (a)'s guard values for E7, each process with its decoded rows):

| Scene | Whole scene, one harness (low - high) | Harness (high) | Processes at the high end: `j-1_p0`, `p0`, `j+1_p0`, `p1`, `j-1_p1`, `j+1_p1` | Seed-0 half (low - high) | Seed-1 half (low - high) |
|---|---|---|---|---|---|
| bonsai | 35,733 - 54,704 | 700 | 11,018, 13,909, 11,018, 12,030, 3,015, 3,015 | 23,636 - 36,645 | 12,231 - 18,760 |
| counter | 33,098 - 51,238 | 685 | 10,328, 13,087, 10,328, 11,295, 2,757, 2,757 | 21,880 - 34,430 | 11,348 - 17,493 |
| kitchen | 35,478 - 56,798 | 742 | 10,956, 15,012, 10,956, 13,142, 2,995, 2,995 | 23,457 - 37,666 | 12,169 - 19,873 |
| room | 36,716 - 57,387 | 729 | 11,286, 14,878, 11,286, 12,967, 3,120, 3,120 | 24,288 - 38,180 | 12,571 - 19,937 |
| truck | 24,391 - 42,048 | 741 | 8,734, 10,551, 8,734, 8,960, 2,164, 2,164 | 16,483 - 28,759 | 8,056 - 14,030 |
| drjohnson | 31,904 - 56,178 | 838 | 10,320, 15,510, 10,320, 13,713, 2,739, 2,739 | 21,228 - 36,988 | 10,855 - 20,028 |
| playroom | 28,696 - 48,989 | 752 | 9,514, 13,008, 9,514, 11,317, 2,442, 2,442 | 19,148 - 32,789 | 9,700 - 16,952 |

- **The budget** is Note 4's: from setup's end (setup taken at 420 s), every C3DGS run ends by 39,180 s and every scene
  starts by 33,780 s.
- **Every scene's whole high estimate is above 39,180 s, so all seven scenes are split.** Every half fits a session
  alone. No seed-0 half fits beside any other half: the shortest seed-0 half (28,759 s) and the shortest seed-1 half
  (14,030 s) together are above the budget. So each seed-0 half has a session of its own.
- **The seed-1 halves**, 127,073 s in all at the high end, are above three sessions' budget (117,540 s), so they need
  four sessions.
- **Against 20 j:** j's table took E6 part (b)'s measured jobs and added E7's rows. Those jobs (`timings_s.job` in
  each scene's meta) came in at 0.79-1.07 of E6's model's low end and 0.47-0.61 of its high end. That is why j split only
  kitchen, room and drjohnson, and why the model's high end splits all seven. Context only.

**The session plan** (one lane per session, as 20 j: no pair fits under Note 3's model with E6's x 1.094 miss,
Amendment 19 note 1):
- **The seed-0 halves come first,** one per session, the longest first (the tightest session first, so that a
  deferred process carries into a later session, as in Amendment 19 note 1).
- **Then the seed-1 halves,** packed two to a session where both fit. Of every assignment to four sessions that meets
  both limits at the high end, the plan takes the one that leaves the most spare time in its tightest session. These
  sessions also run tightest first, and within a lane the longer half runs first.
- **Every scene's seed-1 half runs in a later session than its seed-0 half.** So each scene's j = 0 seed pair (`p0`
  against `p1`) spans two sessions, and its seed-1 curve and arm R's seed-1 points come from one session. Note 2 C6
  reports a pair that spans two Kaggle images.

| Session | Kaggle title | Halves, in order | Later half starts (low - high) | Lane ends (low - high) | Spare at the high end | Session hours, setup included |
|---|---|---|---|---|---|---|
| S1, seed 0 | E7 OGC FT-dissection S1 | room seed 0 | - | 24,288 - 38,180 | 1,000 | 6.86 - 10.72 |
| S2, seed 0 | E7 OGC FT-dissection S2 | kitchen seed 0 | - | 23,457 - 37,666 | 1,514 | 6.63 - 10.58 |
| S3, seed 0 | E7 OGC FT-dissection S3 | drjohnson seed 0 | - | 21,228 - 36,988 | 2,192 | 6.01 - 10.39 |
| S4, seed 0 | E7 OGC FT-dissection S4 | bonsai seed 0 | - | 23,636 - 36,645 | 2,535 | 6.68 - 10.30 |
| S5, seed 0 | E7 OGC FT-dissection S5 | counter seed 0 | - | 21,880 - 34,430 | 4,750 | 6.19 - 9.68 |
| S6, seed 0 | E7 OGC FT-dissection S6 | playroom seed 0 | - | 19,148 - 32,789 | 6,391 | 5.44 - 9.22 |
| S7, seed 0 | E7 OGC FT-dissection S7 | truck seed 0 | - | 16,483 - 28,759 | 10,421 | 4.70 - 8.11 |
| S8, seed 1 | E7 OGC FT-dissection S8 | kitchen seed 1, playroom seed 1 | playroom 12,169 - 19,873 | 21,869 - 36,825 | 2,355 | 6.19 - 10.35 |
| S9, seed 1 | E7 OGC FT-dissection S9 | bonsai seed 1, counter seed 1 | counter 12,231 - 18,760 | 23,579 - 36,253 | 2,927 | 6.67 - 10.19 |
| S10, seed 1 | E7 OGC FT-dissection S10 | room seed 1, truck seed 1 | truck 12,571 - 19,937 | 20,627 - 33,967 | 5,213 | 5.85 - 9.55 |
| S11, seed 1 | E7 OGC FT-dissection S11 | drjohnson seed 1 | - | 10,855 - 20,028 | 19,152 | 3.13 - 5.68 |

- **Eleven sessions.** Every half starts before 33,780 s and every lane ends before 39,180 s, at the high end with no
  retry.
- **The jobs come to 227,051-372,530 s (63.07-103.48 GPU-hours), the seven repeated harnesses included.** With setup,
  that is **64.35-104.76 session-hours**: at the high end at least four weeks of Kaggle's 30 GPU-hours a week. A session
  that does not fit the week's remaining quota waits for the next week (Note 4).
- **Titles and bundles** (20 l): "E7 OGC FT-dissection S1" to "S11", bundles `E7_bundle_S1.zip` to `E7_bundle_S11.zip`,
  arcname `gn7/`. Each session attaches every earlier E7 session's output.

**Known risks.**
- **S1's spare is 1,000 s at the high end.** A retry of one of room's seed-0 processes (11,286-14,878 s), or a wheel
  rebuild (3,922.0 s in E5p), does not fit it. Under Note 4 (a) the guard then defers room's last processes. They carry
  into the next session after its own lane, and any process S11 leaves runs in an added E7 session, whose notebook is
  built then (Note 4).
- **The tight sessions:** S2, S3, S4, S8 and S9 have 1,514-2,927 s spare, so the same applies to them.

**Erratum to Amendment 20:** its heading should read "after FINDINGS sections 21-25". Section 25 (`1b063523`) was
committed before the amendment.

### Amendment 20 note 2 (2026-10-21, after E7's code and dry run, before any E7 run): readings the code implements that Amendment 20 and note 1 do not state

This note records choices E7's code already implements where Amendment 20 and its note 1 are silent. It is written
before any E7 data and changes no code, scene, process, row, arm, guard, primary, test, margin, outcome or session. The
code it cites is at `17161955` (E7's dry-run commit).

**a. One complete primary.** 20 f orders each test type's family of two by its own statistic and tests the second only
if the first passes; it does not say what happens when one primary is `incomplete`. The code tests the other primary
alone, at the first Holm position's critical values: superiority at c_sup,1 = t(1 - 0.0125, n), equivalence at
c_eq,1 = t(1 - 0.025, n). This is the conservative reading.
- **Code:** `bench/gn/e7.py`, `superiority` and `equivalence` (each takes the first position's value when only one
  primary is in the family), called by `run_tests`; commit `37836004`.
- **Test:** `test_e7_verdict_reaches_every_outcome_both_holm_orders_and_the_fragile_flag`. With Delta_refit incomplete
  (a missing row), Delta_cb is tested at position 1 with critical value t(1 - 0.0125, 7). Its statistic lies between
  t(1 - 0.025, 7) and t(1 - 0.0125, 7), so it is superior in second position when both are complete and not superior
  alone. The test asserts the superiority value only; the equivalence value follows the same rule in `equivalence` and
  is not asserted separately.

**b. The own grid.** 20 d sets each `*_own` row's colour quantizers (and arm O's) "from the part's minimum and maximum,
so that no value of the table lies outside it", computed as torch's min/max qparams for qint8, per-tensor affine. Those
qparams round the zero point, so one end of the part's range can lie up to half a grid step beyond the representable
end. That value rounds to the end code. **"No value lies outside it" is read as "no value is clamped"**: every value is
within half a step of the grid's representable range, and its fake-quantization error is at most half a step.
- **Code:** `kaggle/e7_hooks.py`, `own_qparams` (the qparams as `MinMaxObserver` computes them, no quantizer module
  called) and `own_grid`; commit `433ec4db`.
- **Tests:** `test_e7_own_grid_is_torchs_qparams_and_clamps_nothing` (the qparams equal `MinMaxObserver`'s; at most
  half a step beyond; fake-quantization error at most half a step) and `test_e7_fork_arms_on_the_stand_in` (every
  `*_own` row's logged `max_steps_beyond` is at most 0.5).
- **Also in `own_grid`:** it writes the observer's minimum and maximum (the part's) as well as the scale and zero point.
  C3DGS's evaluation of an `*_own` row runs with the observer on, as for every unfine-tuned row (20 d turns it off only
  for the frozen-grid arms). The observer then sees the same table and keeps the row's own grid (tested in
  `test_e7_own_grid_is_torchs_qparams_and_clamps_nothing`).

**c. Other choices the amendment and note 1 do not state:**
1. **`j-1_p1` and `j+1_p1` have no primary rows.** 20 f's completeness names the four full processes; these two serve
   g.5 only. So a failure there is recorded and does not rerun the process (`kaggle/e7_scenes.py`, `primary_rows`,
   `433ec4db`; `test_e7_scenes_processes_rows_and_arms`).
2. **Holm's order on a tie:** Delta_refit first (`bench/gn/e7.py`, `ORDER`, `37836004`).
3. **A zero `SE`:** the superiority statistic is +inf when r(Delta_bar) != 0 and 0 when it is 0; the equivalence
   margin m is +inf when |r(Delta_bar)| < delta and -inf otherwise (`e7._stat_sup`, `e7._margin`, `37836004`).
4. **The noise's n:** `SD_pool` and `SE` count the scenes with both j = 0 values (E5's `e5.noise`). A scene without
   them is incomplete for that primary in any case.
5. **`SD_BD`:** a scene without a seed-1 BD_R is left out of the mean of squared differences, and the count is
   reported (`n_used`); `SE_BD` still divides by the primaries' n (`e7.sd_bd`, `e7.verdict_e7`, `37836004`).
6. **Note 1's packing tie:** two packings of the seed-1 halves leave 2,355 s in the tightest session. Note 1's table has
   the one with more spare in the next-tightest session (5,213 s against 5,122 s) (`test_e7_estimate_reproduces_
   amendment_20_note_1`, `b7a8e84f`).
7. **The carry-over within E7** (20 i: Note 4's): a half that note 1 plans for an earlier session, of a restored scene
   neither dropped nor stopped, with a process of that half not settled (or never started), is appended after this
   session's own lane (`kaggle/build_gn_e7_bench.py`, `CARRIED_E7`, `318d50cc`; `test_e7_carry_over_of_halves`).
8. **The restore** takes each scene's result files and INRIA members from earlier E7 outputs and no work directory. A
   later process re-lays out its model and reruns the harness (`318d50cc`).
9. **A seed-1 half's harness** includes note ii's reference renders and coverage as well as the GN pass, because the
   per-session cache holds both (`kaggle/gn_e7_scene.py`, as E6's job; shown in the dry run).
10. **What each row records:** two CSV columns, `arm` and `e7_record` (the arm's settings, the guard's
    `frozen_changed`, the logs of 20 e, an `*_own` row's own grid), and an `*_own` row's cost as its save
    (`kaggle/e7_scenes.py`, `row_record`; `kaggle/gn_e7_scene.py`, `433ec4db`, `37836004`).
11. **Per-scene image spans** (Note 2 C6): each primary's per-scene part reports whether its seed-0 curve or its j = 0
    seed pair spans Kaggle images (`bench/gn/e7.py`, `52785c26`).

Beyond these, the code implements no choice that Amendment 20 and note 1 leave open.

### Amendment 20 note 3 (2026-10-23, after E7 S1's bundle (`b592a57e`) and before any further E7 run): an earlier session's output that does not mount

This note records an input failure and the substitute that meets Amendment 20 l with no code change. It changes no
scene, process, row, arm, guard, test, margin, outcome or session.

**The event.** E7 S2 ("E7 OGC FT-dissection S2") was started twice with S1's output version attached
(`gs://kaggle-script-versions/360810926/output`, mounted at `/kaggle/input/notebooks/daceyy/e7-ogc-ft-dissection-s1`).
Both times Kaggle stopped at input mounting with `ERRORED_MOUNTING_DATASET` ("retry budget exhausted (30 attempts) ...
dataset loading failed"). Nothing ran in either attempt: no cell, no row, no bundle. Neither counts as an attempt in
17 i's sense (no data).

**The rule.** For any earlier E7 session whose output version fails to mount, Amendment 20 l's "each session attaches
every earlier E7 session's output" is met by a private Kaggle dataset titled "E7 S# bundle" holding that session's
`E7_bundle_S#.zip` unchanged, its sha256 equal to the committed bundle's.
- **No code changes.** The restore (step 2, cell 3 of `kaggle/gn_e7_bench_S#.ipynb`; `discover` and `attempt_of`, as
  `kaggle/build_gn_e7_bench.py:103-110` substitutes them into E5's cell) walks `/kaggle/input` and takes any `gn7/`
  whose `gn5_attempt.json` says `"e7": true` and this attempt, wherever it is mounted: it finds an output by its
  contents, not by its name. Kaggle unpacks an uploaded zip (E5s found the private OGC dataset unpacked, Amendment 18
  note 3), so the bundle's arcname puts its files in `<dataset>/gn7/`, which the restore reads as it would an output's
  `gn7/`: each scene's `gn5_meta_<scene>.json` and `gn5_results_<scene>.csv` (`kaggle/build_gn_e7_bench.py:109-110`).
  The restore's log line (`restoring <scene> from <dir>`) names the path each scene came from.
- **INRIA members.** The bundle holds no `e7_inria/`. A scene whose members are not restored has them fetched again by
  its job through their pins, with the existing size and CRC32 checks, the path every first session of a scene takes.
  No earlier session's work directory is restored in any case (`kaggle/build_gn_e7_bench.py:111-112`).
- **Both attached** (the dataset and a working output of the same session) is harmless: the two hold the same `gn7/`
  files, and the restore takes each scene from one of them.

**Applied now to S1.** Dataset "E7 S1 bundle", private, holding `E7_bundle_S1.zip` (254,046 bytes, sha256
`cd25fba9c666924520e5cd3c07f808dbebbd208c0b3d732f55f26ef57b37e729`), whose `gn7/` is the one committed in `b592a57e`
(`kaggle/gn_e7/S1/gn7/`). Every later session, S2 to S11, attaches it in place of S1's output version.

**Verification at ingest.** From this note on, at each session's ingest the carried scenes' result files
(`gn5_meta_<scene>.json`, `gn5_results_<scene>.csv`) in its bundle must be byte-identical to the copies in the bundle
that first committed them, compared as the zip's bytes (the working copies), not as git's LF-normalized blobs. This is
how a dataset substitute is verified.

### Amendment 20 note 4 (2026-10-23, after E7 S2's bundle (`d0d6df8a`) and before any further E7 run): the bundle dataset for every earlier session

This note extends note 3's rule to every earlier E7 session. It changes no code, scene, process, row, arm, guard, test,
margin, outcome or session.

**The rule.** For any earlier E7 session, whether or not its output version mounts, Amendment 20 l's "each session
attaches every earlier E7 session's output" is met by attaching the private Kaggle dataset "E7 S# bundle" holding that
session's `E7_bundle_S#.zip` unchanged, its sha256 equal to the committed bundle's, in place of the output version or
beside it. The restore finds the dataset's `gn7/` by its contents, as note 3 states; members not restored are fetched
through their pins with the existing size and CRC32 checks; attaching both the dataset and the output version is
harmless.

**Why.** S1's output version failed to mount twice (note 3), and each failed mount cost a session start. E7's output
versions hold every row's `.npz` and the model folders, none of which a later session restores (no work directory is
restored, `kaggle/build_gn_e7_bench.py:111-112`); a bundle dataset holds only the files the restore reads.

**Verification, unchanged from note 3:** at each ingest, the carried scenes' result files (`gn5_meta_<scene>.json`,
`gn5_results_<scene>.csv`) in the session's bundle must be byte-identical to the copies in the bundle that first
committed them, compared as the zip's bytes.

### Amendment 17, erratum (2026-10-23, after E7 S2's bundle (`d0d6df8a`) and before E7 S3): the scope of 17 a's statement about the seven scenes

Amendment 17 a ("When") says:

> No pixel, splat value, render or metric of bonsai, counter, kitchen, room, truck, drjohnson or playroom has been read.

**Read literally, this is not accurate.** Before Amendment 17, E2 (Amendment 7; bundle `kaggle/gn_e2/gn2/`, `9287eb47`;
FINDINGS section 10) and E2c (Amendment 11; bundle `kaggle/gn_e2c/gn2c/`, `b1163f24`; FINDINGS section 12) had read the
test images of bonsai, counter, kitchen, room and truck, and rendered and measured those scenes, with this project's own
gsplat MCMC checkpoints. Amendment 15 d and Amendment 19 c disclose this.

**The correct scope:** before E5's code, no splat value, render or metric of **INRIA's checkpoints** of these seven
scenes had been read, beyond camera counts, image sizes and splat counts read under the header-read rule (Amendment
15 d; Amendment 15 note i for drjohnson and playroom). Amendment 15 d's own wording is that these checkpoints had not
been fetched, loaded or rendered. Amendment 16 a's "When" carries the same sentence, and the same scope applies to it.

This erratum corrects the record's wording only. It changes no rule, scene, process, row, criterion, outcome or verdict.

### Amendment 20 note 5 (2026-10-26, after E7 S6's bundle (`75d0209b`) and before any seed-1 session): the carried-scene check for a scene extended in the ingested session

This note changes how notes 3 and 4's verification reads for one kind of scene. It changes no code, scene, process,
row, arm, guard, primary, test, margin, outcome, session or verdict rule.

**Why.** Notes 3 and 4 require each carried scene's `gn5_meta_<scene>.json` and `gn5_results_<scene>.csv` in a session's
bundle to be byte-identical to the copies in the bundle that first committed them. A split scene's seed-1 half (S8
kitchen and playroom, S9 bonsai and counter, S10 room and truck, S11 drjohnson) runs in a later session than its seed-0
half. That session restores the scene's files, appends the seed-1 rows to its CSV (`append_row`,
`kaggle/gn_e7_scene.py:113-119`) and rewrites its meta (`:204-209`), so on a clean run those files cannot be
byte-identical.

**a. Scope.** This note applies to a scene extended in the ingested session: its seed-1 half runs there, or a process of
it planned for an earlier session runs there (note 2 c.7). A scene is extended when its meta records a session entry of
the ingested session. Every other carried scene keeps notes 3 and 4's byte-identity rule unchanged. "The first bundle"
below is the bundle that first committed the scene. The processes an extended scene ran in the session must belong to
halves that `kaggle/e7_sessions.json` puts in that session or an earlier one, and every scene the committed bundles hold
must be in the session's bundle.

**b. The results file.**
1. The first bundle's `gn5_results_<scene>.csv` is an exact byte prefix of the ingested bundle's, compared as the zip's
   bytes.
2. Every row after that prefix has `session` equal to the ingested session and a `config` belonging to a process the
   session ran for the scene (a process absent from the first bundle's meta or unsettled there): one of the scene's 22
   seed-1 configs (`p1_*`, `j-1_p1_*`, `j+1_p1_*`) for a seed-1 half, or a carried process's configs.
3. No (scene, config) appears twice in the file.

**c. The meta,** compared as parsed JSON against the first bundle's. Every key falls in one class below; a key in no
class fails.
1. **Exactly equal:** every process settled before the session (for a seed-1 half, `j-1_p0`, `j0_p0` and `j+1_p0`);
   `scene`, `dataset`, `scene_set`, `data_factor`, `k`, `threshold`, `processes_planned`, `rows`, `secondary_rows`,
   `ogc_metric`, `lam`, `ogc_chunk`, `ft_rows`, `c3dgs_commit`, `ogc_commit`, `reserve_s`, `n_splats`, `start_device`,
   `covered`, `eval_device_fix`, `inria_cfg_args`, `cfg_check`, `camera_frame_check`, `split_check`, `n_train_views`,
   `n_even_views`, `n_odd_views`, `total_train_pixels`, `even_pixels`, `settings`, `loaded_size_check`; and
   `c3dgs_build`'s `ok`, `failed_step` and `missing` (its `path` is the session's output path, report only: c.6).
2. **Grow only:** `sessions` (gaining one entry, the ingested session's), `ogc_sources`, `steps`, `deviations`,
   `failed_steps`, `skipped_steps`, `deadline_cuts` and `gn_history` keep the old list as a prefix; `processes` and `runs`
   keep every earlier settled process and every earlier run equal, and add only the session's processes and runs.
3. **Set changes:** `rows_ok` is a superset of the old list, its additions configs from b.2; `missing_or_failed` is a
   subset, its removals configs from b.2; `unsettled_processes` names only processes the session ran.
4. **Scalar transitions only:** `results_exist` true -> true; `done` false -> false or true; `scene_device` unchanged,
   or cuda -> cpu with its 17 d deviation recorded in the session; `timings_s` holds only `job`, not smaller; `dropped`
   absent -> absent; `stopped_17i` absent, or newly present naming a process the session ran. A new `stopped_17i` is
   recorded at ingest and is not a check failure.
5. **Replaced by the session's record, partly compared:** `inria`: every member's `sha1`, `crc32` and `bytes` equal;
   `ogc_clone`: head `49ccae72` and tree `9feebced` when `ogc_source` is `url` or `dataset`; `gn.full`: `cache_key`,
   `M_shape`, `n_views`, `total_pixels` and `bands` equal the old `gn.full`, and the one new entry of `gn_history` is
   the old `gn.full` with `replaced_in_session` (the ingested session) and `reason` added; `note_ii.angles` equal.
6. **Report only** (recorded at ingest, a difference is not a failure): `deadline`, `data_deleted`, `ogc_preflight`,
   `ogc_source`, `c3dgs_build.path`, and `note_ii`'s `geometry`, `orbit_reference` and `coverage`. Neither
   `bench/gn/e7.py` nor any module of the verdict path (`bench/gn/e5.py`, `bench/gn/e5_verdict.py`,
   `kaggle/e7_scenes.py`, `paper/figs/e7_*.py`) reads `note_ii` (checked 2026-10-26).

**d. Failure.** If any check of a, b or c fails, the bundle is not committed and the scene's half reruns in a later
session, as for any failed ingest check.

**e. What this replaces.** This note replaces only how notes 3 and 4's verification reads for a scene extended in the
ingested session. The verdict rules (Amendment 20 f, h; `bench/gn/e7.py`) are unchanged, including the refusal of two
different rows for one (scene, config) in one attempt.

**Checked before this note on E7's dry run** (`bench/gn/dryrun/dryrun_gn_e7.py`, its bundles kept, on the CPU
stand-in): room's seed-0 half in S1 extended by its seed-1 half in S10 meets every check of a-c, and counter, carried
into S10, is byte-identical. The only difference first found, `c3dgs_build.path` (the dry run gives each session its own
output directory; on Kaggle it is one constant path, equal in all 21 metas of S1-S6), is why `path` is report only. The
dry run cannot exercise the INRIA fetch record, a real GN cache, a cuda -> cpu retry, a deadline cut, a 17 i stop, a
carried process or a `derived` OGC source.

### Amendment 20 note 6 (2026-11-02, after E7 S8's bundle (`64fd4494`) and before E7 S9's run): the reference copy of a carried or extended scene

This note changes which committed copy notes 3, 4 and 5 compare against. It changes no verdict rule, scene, process,
row, arm, guard, primary, test, margin, outcome or session.

**The reference copy.** At an ingest, the reference copy of a scene is its `gn5_meta_<scene>.json` and
`gn5_results_<scene>.csv` in the latest committed E7 bundle that holds it, latest by session number among the bundles
of sessions before the ingested one.
- Notes 3 and 4's byte-identity check of a carried scene compares against the reference copy, in place of "the copies
  in the bundle that first committed them".
- Note 5's extension check (b, c) of an extended scene compares against the reference copy. Wherever note 5 says "the
  first bundle" or "the first bundle's", read "the reference copy".
- Everything else in notes 3-5 is unchanged: the comparison is of the zip's bytes, the scope of note 5 (a scene
  extended in the ingested session) and every class of c.

**Why.** A scene extended in session k (its seed-1 half, or a carried process) is carried in every later session, and
its earliest copy, from its seed-0 half, is no longer what later bundles carry: kitchen and playroom, extended in S8,
are carried from S9 on as S8 left them. Compared against the first bundle, an honest later bundle fails (shown on S8's
bundle relabeled as S9: kitchen's and playroom's CSV and meta checks fail). Every copy in a scene's chain passed its own
ingest check (byte identity, or note 5 for an extension), so the latest copy carries the whole verification chain. For
a scene not yet extended, every committed copy is byte-identical to the first, so the reference copy is the first
bundle's and no earlier ingest (S2-S8) reads differently.

**Code.** `bench/check_e7_ingest.py` takes, per scene, the earliest bundle (`:217-222` at `8c1d6d16`); it takes the
latest from the commit after this note, with a test. The checker is outside the code-identity paths.

## Redaction note (2026-11-08)

This note redacts one detail of a third party's private correspondence from Amendment 18 c, whose second sentence
under "Use" now reads "[redacted: private correspondence; see the redaction note of 2026-11-08]". No rule, design, analysis or result of this
registration depends on that detail. The research-use permission recorded in the same item and the public PolyForm
Noncommercial License 1.0.0, under which OGC's code was used, are unchanged. The item's "that statement" refers to
text that the derived code's headers no longer carry (`3d07de3a`). The original text remains in this file's git
history.

## Amendment 21 (2026-11-25, after FINDINGS sections 29-32 and before any R33 code change or data): R33, a training-views-only transfer ratio against OGC's lead on the ten scenes with an OGC row (exploratory)

FINDINGS section 32 (R29; declared at `98d1aba8` before computing, results `b9fba742`, `check_s32.py` `f3885087`) found
that GN-VQ's E2 test/train gain ratio ranks almost as P1 on the eight scenes with both (Spearman +0.9524, exact p
0.0011), with set membership not separated. This amendment registers **R33**, an exploratory measurement on the ten
scenes that have an OGC row: whether a ratio that reads no test view behaves like E2's. Its draft history is
`kaggle/drafts/R33_DECLARATION_DRAFT.md` (v1 `f8048cd0`, v2 `4a3fc325`); this text supersedes it. The items: why (a),
the disclosure (b), the scenes (c), the ratio (d), the usefulness rule (e), the secondary (f), what R33 can and cannot
see (g), what is computed (h), the guard (i), run order and the smoke (j), code identity (k), cost (l), and how R33
stands with the earlier amendments (m). Every earlier amendment, note, verdict and FINDINGS section is unchanged.
This amendment's own dated notes are titled "Amendment 21 note 1" and so on.

### a. Why R33

- R29's ratio needs a test view (E2's ratio is test-view gain over train-view gain), so it cannot be used as a
  predictor on new scenes before their test views are read. R33 replaces the test views by training views held out
  of the metric (not of the model; g), so it can be computed on any scene before its evaluation.
- It is the first look on INRIA's scenes. E9's predictor (draft, `kaggle/drafts/E9_DL3DV_DRAFT.md`) is a different,
  model-unseen ratio; R33 does not decide E9.

### b. Disclosure (written before any R33 data)

- **Not blind, and exploratory.** The ten scenes' P1, P2 and P_FT are committed (FINDINGS section 29) and have been
  read; R29 (section 32) was computed and read before this question was posed. Nothing here can confirm a predictor.
- **Selected scenes:** the gate scenes were kept and the development scenes chosen on GN-VQ's transfer outcomes
  (section 30); set membership cannot be separated from any correlation here.
- **C3DGS's reader opens every image, test images included, before the split.** `readColmapCameras`
  (`scene/dataset_readers.py:99` at C3DGS `2a234af`) calls `PIL.Image.open` on each image and keeps the handle in its
  `CameraInfo`; `readColmapSceneInfo` splits train and test only afterwards (`:148-150`, every 8th image by sorted name
  is a test view). `Image.open` reads the file's header (format, mode, size), not its pixels, which are decoded only
  when `Scene` builds a camera (`loadCam`); R33's wrapper drops the test infos between the two (i), so no test image's
  pixels are decoded, and no value derived from a test image's header is used (a camera's width and height come from
  COLMAP's intrinsics, `:78-79`). The test files are opened; their content is not read.

### c. Scenes

bonsai, counter, kitchen, room, truck, drjohnson, playroom, flowers, treehill, train: every scene with an OGC row
(sections 29-32), INRIA's 30k checkpoints (Amendment 15 note i's pins), the datasets as E5-E6 fetched them, the images
at `cfg_args`' resolution (protocol ii), each scene's start device as E6 (`e6_scenes.START_DEVICE`).

### d. The ratio (the only primary quantity)

- **Views:** the scene's training views only (INRIA's split: C3DGS's `Scene` with `--eval`, sorted by image name).
  **Folds:** k = 4, `numpy.random.default_rng(0).permutation`, the view at permuted position p in fold p % 4.
- **The GN metric, one full pass per scene:** for each fold g, the 16 x 16 GN metric (`gn_metric.compute_gn`,
  `with_dc`, 16 probes, probe seed g) summed over fold g's views only, `M_g` (`[n, 136]`, packed). `M` is a sum over
  views (`gn_metric.py:298`), so the in-fold metric of fold f is `M_in(f) = sum_{g != f} M_g` and the held-out metric
  `M_out(f) = M_f`. **Implementation:** `M_total = sum_g M_g` is accumulated first (one [n, 136] array kept in host
  memory instead of four); in fold f's loop, `M_f` is recomputed on fold f's views with the same probe seed, and
  `M_in(f) = M_total - M_f`. The recomputation equals the first up to the GPU's floating-point summation order; the
  relative difference of their checksums (the sum of every packed entry) is recorded per fold. Rows of splats that no
  in-fold view sees (from the exact visible-view counts) are set to exactly 0 in `M_in(f)`.
- **Per fold f:** in-fold = the other three folds, held-out = fold f. C3DGS's sensitivity pass on the in-fold views
  only; C3DGS's colour and geometry VQ at E5's middle rate point (j = 0, C3DGS's default colour threshold, K = 4,096),
  seed 0, with E3r's recording hooks; OGC's Gram VQ by this project's derived code (`ogc_derived.gram_kmeans_ours`,
  metric "gram", 15 iterations, lam 1e-3, chunk 25,000) on the same quantizer input with `M_in(f)`'s rows for the
  colour-quantized splats; both codebooks through C3DGS's int8 table quantizer, substituted into the uncompressed
  model's colours for the colour-quantized splats (geometry and the other splats' colours unchanged, as E3r's and E4q's
  training-view scoring); each row rendered by C3DGS's rasterizer on every in-fold and held-out view, quantized to 8
  bits, PSNR against the view's image as `Scene` loads it.
- **gain_in(f), gain_out(f):** the mean over the in-fold and the held-out views of PSNR(ogc_gram) - PSNR(c3dgs).
- **The scene's ratio:** r_s = the mean over folds of r_f = gain_out(f) / gain_in(f), over the folds with
  gain_in(f) > 0 (k_s of them); a fold with gain_in(f) <= 0 has no r_f (a legitimate outcome, reported, not a fault);
  a scene with k_s = 0 has no ratio. The ratio of the fold means is reported beside it.
- **Why j = 0 and colour only:** E5's middle rate point is the one rate point every E5-E7 process shares. Scoring with
  the colours substituted isolates the colour VQ, which is what OGC's metric changes; it differs from P1, a BD over
  three rate points of C3DGS's whole pipeline on test views.

### e. The usefulness rule, applied before any correlation is computed

- **Per scene:** r_f, k_s, r_s, and two standard errors of r_s: SE_naive = sd(r_f) / sqrt(k_s); **SE_s = sd(r_f) x
  sqrt(1/k_s + n_out/n_in)** (n_out/n_in = 1/3; Nadeau and Bengio's correction for estimates whose training sets
  overlap: the folds share two thirds of their in-fold views and the model, so the naive SE is low; no unbiased
  estimator of k-fold variance exists, Bengio and Grandvalet 2004, so the correction is a stated heuristic). sd uses
  k_s - 1. A scene with k_s < 2 has no SE and is left out of the median below.
- **R33 is uninformative if** (1) fewer than **8** of the ten scenes have a ratio, or (2) **S_between < 2 x the
  median over scenes of SE_s**, with S_between = 1.4826 x MAD of the scenes' r_s (the sample SD reported beside, not
  used).
- **Why:** the observed between-scene variance is about tau^2 + SE^2 for a true spread tau; S_between < 2 SE means
  tau^2 < 3 SE^2, a reliability below 0.75, at which a true rank correlation is attenuated by more than sqrt(0.75) =
  0.87 before n <= 10's coarse exact test. MAD, because one scene far from the rest (E2's treehill was -1.06) would
  alone inflate the SD. The median SE, because each SE has at most 3 degrees of freedom.
- **Order:** the checker computes and prints the rule's inputs and outcome first. **If R33 is uninformative, no
  correlation of r_s is computed** (the FINDINGS section says "uninformative" with the rule's numbers; the bundle stays
  committed). The same rule, with D_f in place of r_f (and k_s the folds with a finite D_f), decides independently
  whether the secondary (f) is read.
- The rule is code before data: `usefulness` in `kaggle/drafts/r33_cv_ratio.py`, with a test, in the commit that
  follows this amendment.

### f. Secondary: Gram stability (no VQ, no rendering; from the same GN pass)

- **Per fold f,** with per-view means M-bar_in,i = M_in(f)_i / n_in and M-bar_out,i = M_out(f)_i / n_out (n = the
  number of views in the set), and Q_f the colour-quantized splats of fold f:

      D_f = sum_{i in Q_f} || M-bar_in,i - M-bar_out,i ||_F  /  sum_{i in Q_f} || M-bar_in,i ||_F

  ||A||_F over the full symmetric 16 x 16 matrix (from the packed 136: diagonal terms once, off-diagonal terms twice).
  **D_s** = the mean of D_f over the four folds; its SEs as e.
- **Why this form:** without the per-view division the held-out fold's third of the views would make every splat read
  about 0.67, measuring the view count. The ratio of sums is the ||M-bar_in||_F-weighted mean of the per-splat relative
  differences, so splats the in-fold views barely see (tiny norm, unbounded relative difference) weigh least, as they
  pull least on OGC's codebook; a splat seen in-fold and never held-out has M-bar_out = 0 and counts with relative
  difference 1. Frobenius, because an affine-invariant distance needs full-rank matrices, which a splat seen from few
  directions does not have (each view adds a rank-1 term).
- **Noise floor, reported beside:** D_probe, the same statistic between fold 0's metric (probe seed 0) and a second
  pass over fold 0's views with probe seed 100, over Q_0 (one extra 25% pass per scene); n_train per scene; and
  Spearman(D_s, n_train) across scenes. A D_s that tracks n_train is not read as Gram stability.
- **Read:** Spearman(D_s, P1), one-sided negative (a less stable metric, a smaller lead), exact p; Spearman(D_s, r_s)
  descriptive. Secondary only; no multiplicity claim.

### g. What R33 can and cannot see

R33's held-out views are held out from the metric (C3DGS's sensitivity, the GN metric and both VQs), **not from the
model**: INRIA's checkpoints were trained on every training view and no test view (`eval=True` in all 13 models'
`cfg_args`, `kaggle/E3_SCOUTING.md:49`), so on a held-out training view the model fits as well as on an in-fold one.
The test views behind P1 and E2's ratio are every 8th image by sorted name (`dataset_readers.py:148-150`; gsplat's
parser does the same, `examples/datasets/colmap.py:459-461`), interleaved with the training views and **unseen by the
model and by the metric**. So E2's ratio mixes two things R33 separates: whether the metric transfers to views it was
not computed on, at training-level model fit (R33 measures this), and how the model does on views it never saw (R33
cannot see this).

**A ratio below 1 can come from the model's error alone; a negative ratio cannot.** The same reduction in quantization
error is fewer dB where the model's own error on the view is larger: gain = 10 log10((m + q_c3dgs) / (m + q_ogc)) falls
toward 0 as m grows but keeps its sign. So larger model error on test views shrinks a test/train ratio toward 0 without
any change in the metric's transfer, while E2's treehill ratio (-1.06) needs the metric to point the wrong way on
model-unseen views: a metric effect, though perhaps one that arises only where the model generalizes poorly.

**A flat R33** (uninformative by e, or informative with r_s near 1 everywhere and no rank relation with P1) would mean
that at training-level model fit OGC's Gram metric transfers about equally well across these scenes' views, so whatever
makes E2's ratio and P1 co-vary is not metric transfer at fixed fit; what is left is the model's fit to unseen views
(with the dB arithmetic above) and set membership (section 30). It would **not** mean that R29's correlation is an
artefact, that a model-unseen validation ratio would be flat, that the scenes' P1 differences are unpredictable, or
that the metric transfers to test views. **A non-flat R33 that ranks as P1** would say metric transfer at fixed fit
co-varies with OGC's lead on these selected scenes; set membership still cannot be separated from it.

### h. What is computed (after the bundles are committed)

0. e's rule, first, for r_s and, separately, for D_s.
1. Per scene: the four folds' gains, r_f, r_s, the ratio of means, SE_naive and SE_s; D_f, D_s, D_probe, n_train.
2. If r_s is informative: Spearman's rho of r_s with P1, P2 and P_FT (section 29's registered values) over the scenes
   with a ratio (n <= 10), exact two-sided p over all n! orderings; PCHIP's values beside. Descriptive: Spearman's rho
   of r_s with E2's ratio on the eight scenes with both (section 32's).
3. If D_s is informative: f's read.
4. Report only: no criterion, no verdict, no correction for multiplicity. A FINDINGS section with its checker.

### i. The guard (no test view)

Before any scene is loaded, `r33_cv_ratio.install_guards` wraps C3DGS's scene readers (`drop_test_infos`) so the test
camera infos are dropped, and counted, before `Scene` decodes any image, and makes `Scene.getTestCameras`, C3DGS's
`render_and_eval`, both `psnr` bindings and the LPIPS entry point raise `Forbidden`; `guard_scene` replaces the loaded
`Scene`'s `test_cameras` with a mapping that raises on any access. A guard that fires stops the job with a `Forbidden`
traceback; there is no silent firing. Tested by `test_r33_guards_raise_on_any_test_view_access`.

### j. Run order and the smoke

- **Session 1 ("R33 S1"):** counter alone. Dace checks its log for mechanics only, against
  `kaggle/drafts/R33_SMOKE_CHECKLIST.md`. **Session 2 ("R33 S2"):** the other nine, largest first (treehill, flowers,
  drjohnson, playroom, truck, kitchen, room, bonsai, train). Both run the same pinned commit (k). One notebook per
  session, both built from the same builder at the same pin; the scene list is the only difference.
- **Counter counts.** Its results are R33's counter results; its per-fold gains appear in its log, so they will have
  been seen before session 2, which is allowed only because the code cannot change between the sessions.
- **What forces counter to re-run:** any change between the sessions to a file in k's list or to the pin, and any
  change of the Kaggle environment that changes the wheel key (torch version or GPU) or C3DGS's build. Then counter
  re-runs in session 2 with the nine, the session-2 counter is the one that counts, and session 1's values are reported
  beside it, labelled. A notebook-only change that leaves the pin and the environment unchanged (a fetch retry, an
  attached dataset) does not, and is recorded. No value from an attempt that did not finish is read.

### k. Code identity

Every R33 session runs one pinned commit; no file the job imports (`kaggle/drafts/r33_cv_ratio.py`,
`kaggle/e3r_hooks.py`, `kaggle/e3q_c3dgs_run.py`, `kaggle/e3q_c3dgs.py`, `kaggle/e3p_inria.py`, `kaggle/e5_data.py`,
`kaggle/e6_scenes.py`, `bench/gn/gn_metric.py`, `bench/gn/ogc_derived.py`, `bench/gn/e3r.py`, `gsplat/`) changes
between its sessions, except as j allows (and then counter re-runs). The pin, the wheel key's inputs (the `gsplat`
tree and `setup.py` blob at the pin) and the expected GPU are recorded in HANDOFF before session 1; the wheel key itself
is read from each session's `setup.json`.

### l. Cost (estimate; nothing measured for this job)

Per fold: C3DGS sensitivity on 75% of the training views 1-2 min (E5's processes), C3DGS's colour and geometry VQ 2-4
min (128-139 s per process, D1 draft), OGC's Gram VQ 25-110 s (E4q), renders of 2 rows on all training views 0.5-2
min; per scene: the GN passes (two full passes with the recomputation, plus D_probe's 25%) 30-90 s, scene load and data
5-15 min. **About 0.5-0.9 h per scene; 5-9 h for the ten,** in two sessions, each with setup (C3DGS build about 10-15
min; the gsplat wheel restored, or about 73 min to build); sequential (E5 ran its scenes one at a time for host RAM).

### m. How R33 stands with the earlier amendments

R33 runs no test view and computes no BD value; it changes no registered quantity, verdict or criterion. Its results go
into a new FINDINGS section with a checker; whether they enter the paper is decided after that section exists.

## Amendment 22 (2026-11-29, after Amendment 21 (`c697bcd6`) and before any E10 code or data): E10, a training-free 2 x 2 of labels and codeword rules (R39) and a Schur-complement diagnostic of per-splat compensation (R40), on the gate scenes (exploratory)

This amendment registers **E10**, two exploratory measurements on the seven gate scenes, whose P1, P2 and P_FT are known
(FINDINGS sections 19-21, 29) and whose E7 results (section 26, CLAIMS H1-H15) motivated both questions. Its draft
history is `kaggle/drafts/CROSS_SCHUR_DRAFT.md` (v1 `4962ef47`, v2 `fd555397`, the size sentence `a709c671`); this text
supersedes it. The items: why (a), the disclosure (b), scenes and processes (c), R39's four rule cells (d), R39's
contrasts, identity and outcomes (e), R40's diagnostic and its two drop rules (f), guards and code identity (g), cost
(h), and what E10 does not settle (i). Every earlier amendment, note, verdict and FINDINGS section is unchanged; E10
runs no test view in R40, changes no registered quantity, and its results go into a new FINDINGS section with a
checker. Experiment ID E10 (`paper/CLAIMS.md` also has a row E10, as its group-E rows have always shared names with the
experiments). Sessions "E10 S1" (drjohnson, playroom, truck) and "E10 S2" (kitchen, room, bonsai, counter); bundles
"E10 S1 bundle", "E10 S2 bundle". E10's code is written after this amendment, committed locally and pushed only after
R33's sessions have ended (no push while R33 runs); Amendment 21 k is unaffected, since E10 adds files only and changes
none of R33's identity-list files. This amendment's own dated notes are titled "Amendment 22 note 1" and so on.

### a. Why

- **R39 (where does OGC's training-free lead live?).** P1 compares two whole VQs: C3DGS's (Euclidean assignment,
  importance-weighted EMA codewords) and OGC's (Gram-metric assignment, Gram-weighted ridge solve). E7 says what
  fine-tuning does to the lead; nothing yet says whether the lead itself comes from **which splats share a codeword**
  (the labels) or **where each codeword is put given its members** (the codeword rule).
- **R40 (could per-splat compensation recover it?).** Ideas B (a compensation-aware metric) and C (closed-form
  compensation of non-quantized attributes) both depend on how much of the colour VQ's quadratic error a splat's own free
  attributes can absorb. CLAIMS H5 points the shrink under fine-tuning at what neither E7 primary held fixed (`_opacity`,
  `_scaling`, `_rotation`, `_scaling_factor`, the kept splats' colours); R40 measures the first-order, per-splat part of
  that before any method is built.

### b. Disclosure (written before any E10 data)

- Not blind: P1, P2, P_FT per gate scene and E7's H1-H15 were read. The 2 x 2 and the diagnostic were chosen after them.
- Selected scenes: the gate scenes were kept on GN-VQ's E2 outcomes (section 30).
- Exploratory, report only: no verdict on any registered hypothesis changes.

### c. Scenes, processes, host

The seven gate scenes (bonsai, counter, kitchen, room, truck, drjohnson, playroom), INRIA's 30k checkpoints
(Amendment 15 note i's pins), the C3DGS host and fork as E5 (Amendments 15 b, 17 b), K = 4,096, protocol ii. **Four
processes per scene, training-free (no fine-tuning):** j = -1, 0, +1 at seed 0 (the BD curve) and j = 0 at seed 1 (the
seed-noise reading), as E5's. **R40 runs in the scene's job right after the j = 0, seed 0 process,** from that
process's record of its colour VQ (the quantizer input x, the colour-quantized ids, C3DGS's codebook and labels, the
colour int8 grid, and the opacity and scaling-factor quantizers' scales and zero points at the `c3dgs` row's save), on
the harness's renderer and training views: gsplat's renderer on the INRIA model at the scene's data factor, the views
and renderer of M (E5's full-train-view GN pass). The record is deleted after the pass and never bundled.

### d. R39: the four rule cells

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
  new file (`kaggle/e10_cells.py`, written after this amendment), `ogc_rule(x48, labels, M_rows, K, lam)`: the layout as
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
  codewords. **A literal-codebook variant that is informative (not run in E10; adding it needs a dated note before
  E10's code):** each method's
  literal codebook re-assigned under the other's assignment metric, nothing re-fit: C3DGS's codebook with the Gram-metric
  assignment (`ogc_arith()`'s `assign`, derived) and OGC's codebook with Euclidean assignment. It splits "where the
  codewords are" from "which metric assigns to them", a different factorization from R39's.

### e. R39: contrasts, identity, outcomes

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

### f. R40: the Schur-complement diagnostic (training views only)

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
- **Ridge on H_gg (declared):** lambda_i = (tr H_gg,i / 2) x max(1e-3, 1 / sqrt(64 n_vis,i)), with n_vis,i the splat's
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
    over the training views' pixel-channels, MSE_c the C3DGS j = 0 row's training-view MSE (one render on the
    training views of the uncompressed model with the `c3dgs` row's int8 colours substituted for the colour-quantized
    splats, as E3r's and E4q's training-view scoring; gsplat's renderer; the harness's training images);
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

### g. Guards and code identity

- R39: the fork's per-row checks (keep mask and set equal to row 1's, labels equal to the cell's, geometry SHA-1) for
  every cell; each cell's labels equal its source row's; the diagonal cells' codebooks against the literal rows' (mean
  and max L2 distance, reported).
- R40: no test view. It runs in the job process on the harness (gsplat's parser and runner), whose test split is used
  by E5's evaluation of the uncompressed model; the R40 pass takes its views from the parser's training indices only,
  inside a context in which the runner's test set, the protocol ii view list and the harness's evaluation function
  raise (restored after the pass), and it records the image names it read, checked against the training split (no name
  of the test split). No parameter changes (the model's SHA-1 before and after the pass).
- **Code identity:** every E10 session runs one pinned commit; no file the job imports changes between its sessions. E10
  adds new files only and imports R33's identity-list files unchanged (`bench/gn/ogc_derived.py`, `bench/gn/gn_metric.py`,
  `kaggle/e3r_hooks.py`, ...): while R33 runs, none of them may change for E10's sake.

### h. Cost (estimate; nothing measured for this job)

| Part | Per scene | Seven scenes | Source |
|---|---|---|---|
| Data and checkpoint fetch | 5-15 min | 0.6-1.8 h | E5-E7 |
| R39: 4 processes x (sensitivity 1-2 min, C3DGS colour and geometry VQ 2-4, GN pass 0.3-0.7, OGC's VQ 0.4-1.8, copy 0.5) | 17-36 min | 2.0-4.2 h | E5's and E4q's components |
| R39: 4 processes x 6 rows (2 existing + 4 cells) x 15-48 s per row (save and evaluation) | 6-19 min | 0.7-2.3 h | E7's unfine-tuned row times |
| R40: the 64-probe pass (one forward, 64 backwards per view: about 32 x the GN pass's 14-40 s) + one training-view render + Schur | 9-26 min | 1.0-3.0 h | E5/E6 GN pass |
| **Total** | **37-96 min** | **4.3-11.3 h** | |
| R40's secondary set with xyz (reported for C only) | +1-3 min | +0.1-0.4 h | |
| (Not run: the literal-codebook variant, 2 more rows per process) | (2-6 min) | (0.2-0.7 h) | |

**Two sessions** (each under 12 h at the high end): S1 drjohnson, playroom, truck (the three largest, 2.5-3.4 M
splats); S2 kitchen, room, bonsai, counter; each with setup (C3DGS build 10-15 min; the cached cu130 wheel, or 73 min).
**Memory (drjohnson, 3,405,153 splats, images on the CPU as E5):** R40's accumulators M (136) + H_cg (96) + H_gg (3) =
235 floats per splat, **3.2 GB** in fp32 on the GPU (5.3 GB with xyz: 136 + 240 + 15); one view's probe graph retained
for its 64 backwards; the model about 0.8 GB. Under E5's drjohnson peak plus these, on a 15.6 GB T4.

### i. Not settled by it

Whether a compensation-aware metric (B) or closed-form compensation (C) would help as a method: R40 bounds the per-splat
first-order part only. Whether labels or rule carry the lead after fine-tuning: R39 is training-free; E7's K arm (codeword
training keeps the lead) and E8 speak to that.

### Amendment 22 note 1 (2026-11-29, after Amendment 22 (`2dbc5a36`) and before any E10 code): R40's two estimators, and three implementation records

**a. The declared readings mix two independent estimates.** R40's declared rho_e, rho_tr, f and g take H_cc = I_3 (x) M
from the full-train-view GN pass (16 probes per view) and H_cg, H_gg from R40's own pass (64 probes per view). Each is
unbiased, but they are independent, so a splat's estimated block matrix [[H_cc, H_cg], [H_gc, H_gg]] need not be
positive semi-definite: e^T S e can be negative for a splat, and rho_e can fall outside [0, 1]. The declared readings
stand as registered; each reading also reports the number and share of colour-quantized splats with e^T S e < 0.

**b. Beside them, report only: the probe-consistent reading.** The same 64 probes also give, per splat, the mean of
(g_c^T e)^2 (an estimate of e^T H_cc e) and of ||g_c||^2 (of tr H_cc). With these, every per-splat block is an average
of outer products of the same probe gradients, so e^T S e >= 0 and rho_e is in [0, 1] (with the ridge). The
probe-consistent rho_e, rho_tr, f and g are reported for every ridge and both halves; they enter neither rule. **If the
declared and the probe-consistent readings disagree on a rule (one drops an idea, the other does not), that idea is
"undecided" and stays held,** as Amendment 22 f's ridge rule already treats a disagreement; this only makes dropping
harder.

**c. Implementation records (no change to the design):**
1. The int8 steps are the opacity and scaling-factor fake quantizers' scales, read when the `c3dgs` row is saved (the
   record says when they were read); the colour grid is the one recorded at the colour call (`qa_at_colour_vq`).
2. R40's training views are the harness's training set (gsplat's colmap parser at the scene's data factor, the views of
   M); SSE_c is summed over its images, one at a time.
3. The probe pass computes the secondary set {alpha, u, xyz} and takes the primary blocks as its first two rows and
   columns; if that pass runs out of GPU memory it is rerun with {alpha, u} only and the xyz readings are recorded as not
   computed, with the reason.

## Amendment 23 (2026-12-05, after FINDINGS section 35 and its dated note (`d876010f`) and before any E11 code or data): E11, a fine-tuned OGC colour-VQ seed check on the gate scenes (post hoc, sensitivity only)

This amendment registers **E11**, a measurement of OGC's colour-VQ seed SD (sigma_O) on the rows of E6's fine-tuning and
of E7's arm G, on the seven gate scenes. It is **post hoc and openly so**: it was drafted after FINDINGS section 35 read
the declared 2 x proxy rule as "rule not applicable" on every fine-tuned decision (its dated note, `d876010f`), and its
variant was chosen by Dace after reading the draft's cost (`kaggle/drafts/OGC_SEED_FT_DRAFT.md`, `6bb56855`, `49c68cc7`);
this text supersedes the draft. **It is a sensitivity only: no registered verdict, test of record, CLAIMS status or
earlier FINDINGS section changes through it.** The items: why and disclosure (a), design (b), how the seed reaches
OGC's function (c), the decisions it reaches (d), the analysis (e), sessions, deadline, reserve and failures (f), guards
and code identity (g), cost (h), a smoke-checklist draft (i), and what it does not settle (j). Experiment ID E11
(`paper/CLAIMS.md`'s group E also has a row E11, as its rows have always shared names with the experiments). One
session, "E11 S1", and its bundle "E11 S1 bundle"; a second session "E11 S2" only under f. Its code is written after this
amendment and committed locally; nothing is pushed while a Kaggle session runs. This amendment's own dated notes are
titled "Amendment 23 note 1" and so on.

### a. Why, and disclosure

- **Why.** OGC's colour VQ ran at its default seed 0 in every process of E5, E6 and E7 (CLAIMS' E29 row), so every noise
  measured from the j = 0 seed pair holds none of its variation. Section 35 found the break-even sigma_O of the fine-tuned
  decisions between 0.0278 and 0.0804 dB (E6) and 0.0405 and 0.0440 dB (E7), and its dated note found OGC's fine-tuned
  row varying about 0.035 dB per process with its seed fixed: the same order. sigma_O on fine-tuned rows is undetermined,
  not shown to be small. E11 measures it.
- **Disclosure.** Every input of every decision is printed (sections 19, 21, 22, 25, 26 and 35), and so are section 35's
  break-evens and proxies. No row of OGC's at a seed other than 0 has ever been run, so no E11 value is known. The
  variant (k = 3, two scenes at a time, no repeat control, with E7's arm G) was chosen after the draft's cost table.

### b. Design

- **Scenes:** E5's seven gate scenes (bonsai, counter, kitchen, room, truck, drjohnson, playroom), with E5's pins, splat
  counts, start devices, datasets and data factors (`kaggle/e5_scenes.py`, by import, as E7's `kaggle/e7_scenes.py`).
- **One point, one process seed:** j = 0, process seed 0, so the geometry's and the fine-tuning's seeds are those of E6's
  and E7's `j0_p0` processes.
- **OGC colour-VQ seeds:** v = 0, 1, 2 (k = 3), one process each, in that order: three processes per scene, 21 in all.
  **No repeat control:** no process repeats a seed, so the seed-to-seed variance also holds the GPU's nondeterminism
  (seeded runs do not reproduce on the GPU, FINDINGS sections 15 and 33), and sigma_O is overstated by that share: the
  estimate is conservative.
- **Rows per process:** `c3dgs` and `ogc_gram` at the colour call, then the fine-tuned rows `c3dgs_ft` and `ogc_gram_ft`
  (arm R: E6's fine-tuning, moving grid) and `ogc_gram_ft_g` (arm G: both colour grids frozen at the restored
  pre-fine-tuning state), each by E7's fork (`kaggle/e7_hooks.py`, Amendment 20 d and e: each fine-tuned row restored from
  the process's copy with the copy's random states, arm G's inverted guard). C3DGS's own rows keep E6's process path;
  C3DGS's arm G row is not run (it does not depend on OGC's seed). No `*_own` row, no arm CG, K, O or replicate.
- **Measurement:** protocol ii (PSNR, SSIM, LPIPS on the protocol ii views; bytes; the fidelity renders), as E6 and E7.
  The quantity is each row's protocol ii PSNR, x.
- **Host:** Kaggle, one 2x T4 session; **two scenes at a time, one per T4**: lane 0 (GPU 0) runs bonsai, counter, truck,
  playroom; lane 1 (GPU 1) runs kitchen, room, drjohnson, each lane one scene at a time (the draft's packing, `49c68cc7`).
  Each lane is its own job process with its own work and OGC directories; both write to the session's one output
  directory, each scene to its own files.
- **Sources:** OGC at `49ccae72` by Amendment 18 note 3's chain (the URL, then the private dataset), C3DGS at `2a234af5`;
  no OGC file is committed, pushed or bundled.

### c. How the seed reaches OGC's function (OGC's code not edited)

- OGC's `gram_kmeans` takes `seed` (default 0) and makes its own generator from it (`vq.py:17`, `:21` at `49ccae72`;
  `paper/QUOTES.md` row `pietroszek2026ogccode`).
- This project's call passes none: `kaggle/e4p_ogc.py:418` builds the call from `e4p.OGC_CALL` (`bench/gn/e4p.py:55`), and
  `:427` calls `vqmod.gram_kmeans(X, G, int(K), device=device, **kw)`; `:432` records `"seed": 0` regardless.
- The fork loads OGC's module through the `e4p_ogc` module object: `kaggle/e5_hooks.py:99` (`self.ogc.load_vq(...)`, with
  `self.ogc` the imported `e4p_ogc`, `kaggle/e4p_hooks.py:147`), then `:100` calls `self.ogc.ogc_codebook(vqmod, ...)`.
- **E11's process wrapper**, a new file `kaggle/e11_run.py`, runs in C3DGS's process in place of `kaggle/e3q_c3dgs_run.py`
  as the command's script. It reads `ogc_seed` from the fork config, replaces the attribute `e4p_ogc.load_vq` in its
  process with a function that calls the original and returns OGC's module with `gram_kmeans` wrapped: the wrapper calls
  OGC's function with `seed=v` set (any other argument as given) and appends each call's seed, K and argument names to a
  call log; then it calls `e3q_c3dgs_run.main()` with the remaining arguments. No file is edited; `e4p_ogc.py`,
  `e5_hooks.py`, `e4p_hooks.py` and `e3q_c3dgs_run.py` are imported only.
- **The seed record:** the fork report's `"seed": 0` is kept as written; E11's own record per process is the config's
  `ogc_seed` and the call log, and the job checks after each process that every logged call has `seed` = v and that there
  is at least one call. A process whose log fails this check has its OGC rows set failed, reason "seed not bound", and is
  rerun once under f.

### d. The decisions it reaches (section 35's list)

| Decision (section 35) | OGC rows in its paired difference | Reached? |
|---|---|---|
| E5's P1, criterion 3 | `ogc_gram` (k = 1) | reached (the unfine-tuned row, recorded on the way) |
| E5's P2, criterion 3 | `ogc_gram` and `ogc_scalar` (k = 2) | partly (`ogc_scalar` is not run; its seed effect and correlation with `ogc_gram`'s stay unmeasured) |
| E6's P_FT, criterion 3 | `ogc_gram_ft` (k = 1) | reached |
| E6's leave-one-out cases | `ogc_gram_ft` (k = 1) | reached |
| E7's Delta_refit (tests of record, robustness, sensitivity, replicate readings) | `ogc_gram_ft_g` and `ogc_gram_ft` | **reached in full**: both arms' OGC rows under each seed, and so their correlation |
| E7's Delta_cb | arm G's and arm CG's OGC rows | not reached (arm CG not run) |

Out of reach: every count (each scene's registered value stays one draw at OGC's seed 0; E11 measures the spread, it
does not re-draw E5's, E6's or E7's values), every statistic across scenes, the j = -1 and +1 points (section 35's
assumption that a j = 0 point's sigma_O stands for the BD's is kept, not tested), R33's and E10's readings.

### e. The analysis (sensitivity only; no registered verdict changes)

For scene s, row r and seed v, x_{s,r,v} is the row's protocol ii PSNR. The rows: U = `ogc_gram`, R = `ogc_gram_ft`,
G = `ogc_gram_ft_g`. The scenes in the analysis are those with all three seeds' rows ok for that quantity (f); n_s is
reported.

1. **Per scene, per row:** V_{s,r} = the sample variance of x_{s,r,0}, x_{s,r,1}, x_{s,r,2} (2 degrees of freedom).
2. **Pooled sigma_O per row:** sigma_r^2 = mean over s of V_{s,r}, with df = 2 n_s; sigma_r = sqrt(sigma_r^2). Its 90%
   interval: [df x sigma_r^2 / chi^2_{0.95, df}, df x sigma_r^2 / chi^2_{0.05, df}] for sigma_r^2, and the square roots
   for sigma_r. Reported for U, R and G.
3. **The arms' correlation:** C_s = the sample covariance of (x_{s,R,v}, x_{s,G,v}) over v; pooled rho = mean_s C_s /
   sqrt(sigma_R^2 x sigma_G^2), df = 2 n_s; its 90% interval by Fisher's z with standard error 1 / sqrt(df - 2)
   (approximate: the pooled within-scene correlation treated as one from df + 1 pairs).
4. **Delta_refit's OGC term:** D_{s,v} = x_{s,G,v} - x_{s,R,v}; sigma_D^2 = mean_s of D's sample variance, df = 2 n_s, its
   90% interval as in 2. Section 35 adds k x sigma_O^2 with k = 2 to Delta_refit's per-measurement variance, treating the
   arms as independent; the measured counterpart is sigma_eq = sqrt(sigma_D^2 / 2), with the interval's ends likewise.
5. **Section 35's comparisons:** each decision's break-even sigma_O* (from `kaggle/e29_breakeven/e29_breakeven.json`,
   unchanged, both standard-error forms where it has two) against the matching measured value: sigma_U for E5's P1 and P2
   (P2 marked partly), sigma_R for E6's P_FT and leave-one-out cases, sigma_eq for E7's readings (marked "Delta_refit's
   term measured, Delta_cb's not"). Each is read at the estimate and at the 90% upper bound as "below sigma_O*" or "not
   below"; a decision with no break-even is reported so. A measured value at or above a break-even is disclosed in
   FINDINGS and CLAIMS as that decision's noise being underestimated by the registered standard error, **not as a changed
   outcome**.
6. **Reported beside it, descriptive:** each scene's seed-0 rows against E6's (`kaggle/gn_e6/S1/gn6/`-`S3/gn6/`) and
   E7's (`kaggle/gn_e7/S*/gn7/`) committed `j0_p0` rows of the same names, as differences (another session and image;
   GPU nondeterminism and the image together, not separated).
7. **Not estimated:** GPU nondeterminism on its own (no repeat control).

The rows are read only after the session's bundle is ingested; per-process mechanics (rows ok, the seed record, the
guard of arm G) are checked at ingest. The write-up is a new FINDINGS section with its own checker.

### f. Sessions, deadline, reserve and failures

- **The job:** `kaggle/gn_e11_scene.py`, E7's scene job (`kaggle/gn_e7_scene.py`) run with E11's scenes, processes and
  wrapper (b, c) and its own process keys and config names (`j0_p0_o<v>` and `<row>` under it), so E7's step, attempt
  and deadline machinery applies unchanged: E5's attempt rules (`e5.process_action`: 17 d's CPU retry after a GPU
  out-of-memory, 17 i's one rerun when a primary row is lost after results), Note 4 a's guard and Note 4 b's
  deadline-cut. E11's primary rows are `ogc_gram`, `ogc_gram_ft` and `ogc_gram_ft_g`.
- **Deadline and reserve:** the session's deadline is 11 h after its start; no new C3DGS run starts within the reserve,
  1,800 s, of it; the guard (Note 4 a) defers a process whose high estimate exceeds the time left, and the scene's later
  processes with it. E11's high estimate per process is 1.5 x (E6's recorded `j0_p0` block + E7's recorded
  `ogc_gram_ft_g` row cost at `j0_p0`), per scene, the draft's basis (h).
- **A deferred or deadline-cut process** runs whole in "E11 S2", at the same pinned commit, with the settled processes
  carried over from S1's bundle (E7's carry-over).
- **A scene that fails:** a scene dropped before any result (17 d) or stopped (17 i) leaves the analysis, reported with
  its reason; a process whose OGC rows fail after its one rerun leaves that scene out of the quantities that need them
  (a scene needs all three seeds of a row, and of both R and G for 3 and 4). The pooled readings are formed when n_s >= 5;
  with fewer, only the per-scene values are reported and no comparison in 5 is read.
- **The lanes:** a lane whose job ends early does not take the other lane's scenes; each lane's scenes stay on its GPU.

### g. Guards and code identity

- **Code identity:** both lanes and any S2 run one pinned commit, recorded with the wheel key's inputs and the expected
  GPU in HANDOFF before S1. E11's identity list: `kaggle/e11_run.py`, `kaggle/e11_scenes.py`, `kaggle/gn_e11_scene.py`,
  the notebook builder and notebooks, and their repository imports (among them `kaggle/gn_e7_scene.py`,
  `kaggle/e7_scenes.py`, `kaggle/e7_hooks.py`, `bench/gn/e7_estimate.py`). **R33's and E10's identity-list files
  (Amendment 21 k; Amendment 22 g and `kaggle/drafts/E10_SMOKE_CHECKLIST.md:128-132`) are imported only, never changed;
  E11 adds files only.**
- **OGC:** never edited, copied, committed or bundled (Amendment 18 c's guards: no OGC path under an output directory).
- **Arm G's inverted guard** (20 e) as E7's: a frozen value that moves fails the row.

### h. Cost (estimate from recorded timings; nothing measured for this job)

From the draft (`kaggle/drafts/OGC_SEED_FT_DRAFT.md` section 4, `49c68cc7`): per process, E6's recorded `j0_p0` block plus
E7's recorded `ogc_gram_ft_g` row at `j0_p0` (434-890 s by scene); jobs 15.88 h; one session, lanes 8.15 h and 7.73 h,
8.29 session-hours with the setup. **A lower bound:** E6 and E7 timed one process alone, and two processes share the VM's
CPU cores, disk and PCIe. Peaks (E7's, every arm in one process on one T4): VRAM 9.12-11.00 GB against 15.64 GB per T4;
the two largest host peaks 19.79 GB against 31.69 GB available.

### i. Smoke-checklist draft (for E11 S1; the final checklist is a draft file, written with the code)

1. The notebook's pinned commit, the wheel key and the GPU (2x T4) match HANDOFF's record; the OGC preflight passes
   (`49ccae72`, tree verified).
2. Both lanes start: lane 0 on GPU 0 with bonsai, lane 1 on GPU 1 with kitchen; each lane's log names its scene and GPU.
3. After each scene's first process (`j0_p0_o0`): its fork config holds `ogc_seed` 0; the call log has at least one
   `gram_kmeans` call, every one with seed 0; the rows `c3dgs`, `ogc_gram`, `c3dgs_ft`, `ogc_gram_ft`, `ogc_gram_ft_g` are
   ok; arm G's `frozen_changed` is empty.
4. After `j0_p0_o1`: the call log's seed is 1, and `ogc_gram`'s PSNR_ii differs from `j0_p0_o0`'s (equal values on every
   row would mean the seed did not reach the function: stop and report).
5. Peaks: each lane's CUDA reserved peak below 15 GB; the VM's available RAM never below 2 GB (the job's RSS records).
6. Timing: each lane's elapsed time against h's lanes (8.15 h and 7.73 h); a process the guard defers is listed for S2.
7. The bundle: per scene `gn5_meta_<scene>.json`, `gn5_results_<scene>.csv` and the call logs; no OGC file; ingested as
   data only through `gated_commit.py`.

### j. Not settled by it

E11 does not re-draw any registered value, so it cannot change a count or an outcome; Delta_cb's OGC terms, OGC's
`ogc_scalar` row and the j = -1 and +1 points stay unmeasured; GPU nondeterminism is not separated from the seed's
effect; and the assumption that a j = 0 point's sigma_O stands for a BD's is kept.

### Amendment 23 note 1 (2026-12-07, after E11's code and dry run (`4b9ce5bb`, `5d739340`) and the pre-flight of E11 S1, before any E11 run): the pin, the identity list, S2's resume, the call logs in the bundle, the guard, two added secondaries, a memory sampler and the smoke checklist

The pre-flight of E11 S1 (2026-12-07, read-only) found three faults in the code at `5d739340`. None of them touches the
fine-tuning, the evaluation or how a row is constructed, and no E11 data exists: (1) the notebooks check out the
branch's head (`FETCH_HEAD`) and pin no commit, so 23 f and g's one pinned commit is not enforced; (2) in S2, a process
that S1 settled has its seed check run again on a call log that S2 does not have, fails it and is rerun whole, with
S1's rows left in the CSV beside the rerun's; (3) the call logs stay in the work directory, outside the bundle,
although 23 i(7) bundles them and 23 c and e make them the seed record checked at ingest. This note declares their
fixes, the guard's formula, two added secondaries, a memory sampler and the smoke checklist's changes, all before any
E11 data; the code follows it. `kaggle/gn_e7_scene.py` and every file of E5's, E7's, R33's and E10's stay untouched.
Nothing else in Amendment 23 changes.

**a. The pin.** Both lanes of S1 and any S2 run one pinned commit. Each notebook holds `PIN`; its install step (step 3)
fetches the branch, checks out `PIN` and asserts that the checked-out commit starts with it, before gsplat is installed
and before any job starts (E10's form, `kaggle/build_gn_e10_bench.py`); a mismatch stops the notebook. S2 runs S1's
pin, its notebook built by the same builder with the same pin. The pin is the last code commit of the fixes this note
declares. Note 2 records it, with the wheel key's inputs (the `gsplat/` tree and the `setup.py` blob at the pin) and the
expected GPU (2x Tesla T4): the record 23 g put in HANDOFF.

**b. The identity list (23 g), by rule.** E11's identity list is:
- every repository file in the import closure, at the pin, of the job (`kaggle/gn_e11_scene.py`, with
  `kaggle/gn_e7_scene.py`, which it loads as a private copy under another name), the process wrapper
  (`kaggle/e11_run.py`, with `kaggle/e3q_c3dgs_run.py` and the fork's hooks), the scene module and the notebook builder,
  as `kaggle/e11_identity.py` computes it (Python's own and installed modules excluded; `gsplat/` counted by its tree);
- the `gsplat/` tree and the `setup.py` blob at the pin;
- the blob ids of the two notebooks as committed with `PIN` set to the pin.

Note 2 records the list from the tool at the pin, never by hand. None of these files changes until E11's analysis
(23 e) has run. R33's and E10's identity-list files stay imported only (23 g).

**c. S2's resume (23 f).** A process that an earlier session settled is neither checked again nor rerun: the job checks
only a process it settles in that run, and returns at once, as E7's job does, for a process settled before it (its
check stays in the restored meta's `ogc_seed_checks`). S2 attaches the private dataset "E11 S1 bundle"
(`E11_bundle_S1.zip` unchanged; Amendment 20 notes 3 and 4's practice), not S1's notebook output, and its restore
copies, per carried scene, the meta, the results CSV and the bundled call logs (d); S2's bundle carries them unchanged,
checked at ingest against S1's committed copies (Amendment 20 note 6). **Rows are never duplicated**, by this
mechanism: each session writes rows only for the processes it runs; a process's rows are written once, by the attempt
whose call log passes the check (a failed check's rows are moved out of the CSV before its rerun, as now); and the job
refuses, stopping with an error, a second row of any process row's config (`p0_o<v>_<row>`) in the scene's CSV. The
`uncompressed` row keeps E7's rule (written only while no ok row exists).

**d. The call logs, bundled (23 i(7)).** After each process, the job copies the call log of every attempt it ran from the
work directory to the output directory as `gn11/gn_e11_<scene>_<key>_a<k>_ogc_seed.json` (kept or not; a top-level
JSON file, so the bundle takes it, through its guard). The seed check reads that copy, for the attempt whose rows are
kept (the settled attempt, `final_attempt`, which the rows' `attempt` column names). At ingest the bundled call log is
the seed record (23 c): per process, the kept attempt's log must exist, hold at least one call, have every call's seed
and the log's `ogc_seed` equal to v, and agree with the meta's `ogc_seed_checks`.

**e. The guard (23 f).** The high estimate is exactly 23 f's formula on every device: 1.5 x (E6's recorded `j0_p0`
block + E7's recorded `ogc_gram_ft_g` row at `j0_p0`), per scene. The CPU ratio (1.0126) that the code at `5d739340`
applied to a process whose images are on the CPU is dropped everywhere: drjohnson's E6 and E7 timings were already
taken with its images on the CPU (their `data_device` is `cpu`), so it counted the CPU twice; for a process of a
GPU-start scene moved to the CPU after a GPU out-of-memory (17 d), 23 f's formula likewise applies unchanged.

**f. Two added secondaries (reporting only; declared before any E11 data).** Write C = `c3dgs` (unfine-tuned) and
C_R = `c3dgs_ft` (fine-tuned, arm R); U, R and G are as in 23 e.
1. **C3DGS's GPU nondeterminism, measured.** A scene's three processes run C3DGS with the same seeds (process seed 0;
   OGC's seed does not reach C3DGS's pipeline, 23 c), so a C3DGS row's spread across them is the pipeline's GPU
   nondeterminism within one session, image and lane. For each C3DGS row c in {C, C_R}: V_{s,c} = the sample variance
   of its protocol ii PSNR over the three processes (2 degrees of freedom); sigma_c^2 = mean over s of V_{s,c}, with
   df = 2 n_s and its 90% interval as in 23 e 2; both reported as SDs. 23 e 7 stands for OGC's rows: their own GPU
   noise is not measured.
2. **A secondary sigma_O.** For each OGC row r in {U, R, G}: sigma'_r = sqrt(max(0, sigma_r^2 - sigma_{c(r)}^2)), with
   c(U) = C and c(R) = c(G) = C_R (C3DGS's arm G row is not run, 23 b, so arm R's C3DGS row stands for both fine-tuned
   arms), under the stated assumption that an OGC row carries the same GPU noise as its C3DGS row. It is a point
   estimate, with no interval. sigma'_U and sigma'_R are read against the break-evens that 23 e 5 reads sigma_U and
   sigma_R against, as "below" or "not below", labelled secondary, beside the registered readings; sigma'_G is reported
   only (E7's readings use sigma_eq). It decides nothing: no reading, disclosure, status or verdict follows from it.
   **The registered sigma_O (23 e 2: conservative, GPU noise included) stays primary.** sigma_D and sigma_eq (23 e 4)
   have no secondary form. Each quantity uses the scenes with all three processes' rows ok for both rows of its
   difference, and 23 f's n_s >= 5 rule.

**g. A memory sampler.** Each session's notebook starts, before its lanes, a sampler thread that every 30 s appends one
line to `gn11/gn_e11_monitor_<session>.csv` (bundled): the time, the VM's available and total RAM
(`psutil.virtual_memory()`) and each GPU's memory used and total (`nvidia-smi`). It takes a last sample and stops before
the bundle is written. A failed sample writes its error in its line and the sampler goes on; a sampler that cannot
start or dies is reported and the run goes on: it never stops a job or the notebook. 23 i(5)'s "the VM's available RAM
never below 2 GB" is read from this file.

**h. The smoke checklist (`kaggle/drafts/E11_SMOKE_CHECKLIST.md`, 23 i).** It changes as follows:
- the seed-log item covers o0, o1 and o2, each tied to the kept attempt (the bundled call log of the attempt the rows
  name);
- arm G's rows (`ogc_gram_ft_g`: ok, arm G, `frozen_changed` empty) for o0, o1 and o2;
- the c3dgs rows are not required to be equal across the three processes (seeded C3DGS runs do not reproduce on the
  GPU): their spread is reported, and every row identical across the processes is an alarm (stop and report);
- the call log, not a difference between rows, is the evidence that the seed was bound (23 i(4)'s row comparison is no
  longer that evidence);
- per process, the C3DGS process's VRAM peak from `meta.runs[...].wrapper.max_memory_reserved`, beside the steps'
  `cuda_peak.reserved`; per lane, the host RSS; the VM's available RAM from the monitor CSV (g);
- OGC's HEAD `49ccae72` and tree `9feebced`;
- S2 reads the "E11 S1 bundle" dataset, not S1's notebook output (c);
- the restore cell's comment that still says `"e7"` is corrected.

### Amendment 23 note 2 (2026-12-09, after note 1's fixes, before any E11 run): the pin, the identity list and the notebooks

Recorded as note 1 a and b require, before E11 S1. Nothing in the design changes.

- **The pin** (note 1 a): `498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8`, the last code commit of note 1's fixes.
  S1's two lanes and any S2 run this commit.
- **The notebooks:** `kaggle/gn_e11_bench_S1.ipynb` (blob `f67a2f0045bd3d7c613f90f22efccba363a302ec`) and
  `kaggle/gn_e11_bench_S2.ipynb` (blob `6a2f6bbed4f69e5c6a6e3ae816e1312f8526a1f3`), as committed in `9de115cd`,
  both holding `PIN = "498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8"`. They are the output of
  `kaggle/build_gn_e11_bench.py` at that pin. Their step 3 checks the pin out and asserts it before the install. Kaggle
  imports them from `9de115cd`.
- **The wheel key's inputs and the GPU** (23 g, note 1 a): at the pin, the `gsplat/` tree is
  `33734f894b0ae35d94d212a293adff814041bb90` and the `setup.py` blob is `95f8de51f1f430e1d114b14688979142856fe710`;
  the expected GPU is 2x Tesla T4.
- **The identity list** (note 1 b): from `python kaggle/e11_identity.py --at 498c2fe2 --blobs`, not written by hand.
  It holds 58 repository files, each with its blob id at the pin; with them come the `gsplat/` tree, the `setup.py` blob
  and the two notebooks' blob ids above. None of them changes until E11's analysis (23 e) has run.

```
40292e5c92c762f0f61f59880eabc10563fd00c2  bench/gn/batched.py
ab68d26a712465a8987600ce28e01069ceda0d30  bench/gn/diagnostics.py
95d87f60a4fcde6e26266c85c49630f8720a726f  bench/gn/e2b.py
5c6fee88b4737858efed6c5d03bc98922a941091  bench/gn/e2c.py
a1b7e9d25f853cfbc9a6187ae5a5d4bf160413b6  bench/gn/e3r.py
312f97def6c9f0dc497dfd4d2ed6a8fca3857ec3  bench/gn/e4p.py
701225dbb98213aae7466554f454a058da7ee9f1  bench/gn/e4q.py
f07d3204651971e0c0d914c59e34341a2e858492  bench/gn/e5.py
62ba504ee9e12b1928cc57d4a616b43aab1bf82a  bench/gn/e5_estimate.py
7c42a3427eea4e0fd34731246846fcb02fd163a6  bench/gn/e5_verdict.py
c9d7f98a6707fc3ea9f6dd83c1dd62b039ff6b21  bench/gn/e6_estimate.py
547ae3915b72d14b1eec9b149ecdd30e4eab50d6  bench/gn/e7.py
50ceafa6dba59ac0d0e2325e711d95c5d15d6859  bench/gn/e7_estimate.py
23746fd3b972f0955e857ccad7b43e2359f64fe7  bench/gn/g1.py
797a3d4a535bcc58e7118b0c91eacad9685370a8  bench/gn/g2.py
4e64b7a23d39d66990850e5c91dc79a3320133fb  bench/gn/gn_metric.py
ec96f2a2f9ca2b76db989a8621cfba3f77531d48  bench/gn/gn_vq.py
860ba5fce51547627a07fa106904b339652da871  bench/gn/metric_store.py
67a63f93cfa1ca87aa10c3c2b798a51d5ef4ccb8  bench/gn/ogc_derived.py
1078681f2b7442d45b3a28c423df30b5b7e50449  bench/gn/sh_basis.py
db9003b2dbab4750856cf2b0eca147e3c52a3607  kaggle/build_gn_e11_bench.py
8c88a81f967f7fcae1a2a5d7e5bc5abc1d33fcd4  kaggle/build_gn_e5_bench.py
bb2607279130477ba954c8dfc8e839e4b93ae65c  kaggle/build_gn_e7_bench.py
2a5cb835af66c817cfc9dfb754cb3140003bb3b8  kaggle/e11_run.py
0d2204fa27c2c43607e571ed612704035b021359  kaggle/e11_scenes.py
43ab561f4d9a6d9b5a67b78530222d61e7f8c526  kaggle/e3p_inria.py
a9e9f515f687221c8752c86de5071ca76fb3589b  kaggle/e3q_c3dgs.py
e489d71bb498542e6a2fbe55452afaf92ac4148b  kaggle/e3q_c3dgs_run.py
4bdf941b48e79073cd344cc80ca6d78b39e15275  kaggle/e3r_hooks.py
f40b9c758af3d3317ef4604cc1da1a99d40e3606  kaggle/e4p_hooks.py
a47c6f59968b2dbfb59c31ce6dcd60a2f42ffe87  kaggle/e4p_ogc.py
8df7aa10f1e602a0250dfcda93e6b6fa35792302  kaggle/e5_data.py
ab1d8efebe3d660ac6811fce50f29c205da0f501  kaggle/e5_hooks.py
e8dc3b33659ad3c1b4e7da926d3d73ed5bbaf2d1  kaggle/e5_scenes.py
1d4a4f2a8362757f624ea79b9187f5e1a9df8837  kaggle/e6_scenes.py
90c79d103a33e6fa93ee3a0f8f322d1ef75315c4  kaggle/e7_hooks.py
530bc389c3a6ae1b98407097e42874541b2a440b  kaggle/e7_scenes.py
f8b92f1b55fab9c36c72e8bc479b691e7e9357bd  kaggle/gn_e0_scene.py
730f298cd779939bd542e7259c22e22d8aacac4d  kaggle/gn_e11_scene.py
0da8bef7f2204192ae7b00cf46e12fe8d471c8b8  kaggle/gn_e1_scene.py
27b34603a0a0b87c5f903e6320ee5cf42521f594  kaggle/gn_e2_scene.py
2c6bf029a18dccabfc8042084e0d9565069693c9  kaggle/gn_e2b_scene.py
0f5174e7008e45cf351e809eb798aa1b843bdc1f  kaggle/gn_e2c_scene.py
e66a62a21185d6d5e8a0de06f8fe35bd122aa7b3  kaggle/gn_e3p_scene.py
091aaf59b631819b1fcfd81ca66f388b85c81b92  kaggle/gn_e3q_scene.py
c8183b66eb527942e56432ea42eb463b5f9ca860  kaggle/gn_e3r_scene.py
e42f5052e3d57eb7053b313de2bfd321145793fe  kaggle/gn_e4p_scene.py
1859675ec16f9614864501592f9a469394e4c341  kaggle/gn_e5p_scene.py
8eaa4549038768f4e4009a2f79bb5de58b59a8eb  kaggle/gn_e7_scene.py
c7d4074a28a8221fe3270275e256b7cba2a1a099  kaggle/tilequant_analysis.py
89a96411e9db1bde763d10f57863776023e75642  kaggle/tilequant_run3.py
14c917ef945fd4540d4950ce22f35636bebec963  kaggle/tilequant_run3_analysis.py
a2a422f88a5ca8c2275bfe77886c00ab2488f6a6  kaggle/tilequant_run4.py
b994bacc6d90d8ef7e72c823b8aa8735234922ce  kaggle/tilequant_run4_analysis.py
542096a25a6b60b022192a3853f87cd18cb7485a  kaggle/tilequant_run5_analysis.py
6080ddb65485ece08cd8e05f6a531f8aadbff164  kaggle/tilequant_shn.py
061c17cb5d8d5c53cf9ef49ec1a566f041174c58  kaggle/tilequant_shn_analysis.py
ee2e85ed9968eb213a8fb6dedec70e62c0731ba8  kaggle/tilequant_sweep.py
```

### Amendment 23 note 3 (2026-12-09, after note 2 (`9784195c`), before any E11 run): the rows of a process that fails its seed check twice, and the run-time imports by trace

No code changes with this note: the pin (`498c2fe2`) and the notebooks (`9de115cd`) stand.

**a. The rows of a process that fails its seed check after its rerun.** Since `4b9ce5bb` (and at the pin), when a
process's seed check fails again after its one rerun (23 c), the job writes all five of the rerun's rows failed, reason
"seed not bound (Amendment 23 c)": its two C3DGS rows (`c3dgs`, `c3dgs_ft`) as well as its three OGC rows, where 23 c
says its OGC rows. The code's behaviour is the rule. (After a first failed check, every row of that attempt is moved
out of the results, kept in the meta, before the rerun.) Consequence: such a process's C3DGS rows are not ok, so its
scene drops out of note 1 f.1 for each of them (f's quantities use the scenes with all three processes' rows ok), and
out of note 1 f.2's differences that use them; 23 f's rule for its OGC rows is unchanged.

**b. Run-time imports, by trace.** Note 1 b's rule also covers repository files that E11's code imports only at run
time, inside a function (for example `kaggle/gn_e3p_scene.py:268-269`: `build_runner` imports
`examples/simple_trainer.py`, and with it what that imports), which the tool's import closure does not reach. They
are enumerated by trace.
- **The trace.** The S1 dry run (`bench/gn/dryrun/dryrun_gn_e11.py --part s1`), run alone at the pin, from a worktree
  checked out at `498c2fe2`, with every Python process of the run (the dry run's own and its C3DGS stand-in processes)
  loading, through `PYTHONPATH`, an audit hook that records each `.py` file under the worktree that the process opens (a
  cached `.pyc` is mapped back to its source). The hook is not in the repository and no pinned file changes; its text
  (`sitecustomize.py`, 32 lines, sha256 `69e24102ecabc570b63e2d818e52a59d095e48b915157fcc9084bc4b25c55c9c`):

```python
# Amendment 23 note 3 b: the run-time import trace. Loaded by every Python process of the dry run through PYTHONPATH,
# it records each .py file under E11_TRACE_ROOT that the process opens (an audit hook on "open"; a cached .pyc is
# mapped back to its source), one "<pid>\t<path>" line per file and process, appended to E11_TRACE_LOG.
import os
import sys

_ROOT = os.path.normcase(os.path.realpath(os.environ["E11_TRACE_ROOT"])) + os.sep
_OUT = open(os.environ["E11_TRACE_LOG"], "a", buffering=1, encoding="utf-8")
_SEEN = set()


def _hook(event, args):
    if event != "open" or not args:
        return
    try:
        p = args[0]
        if isinstance(p, bytes):
            p = p.decode(errors="replace")
        if not isinstance(p, str):
            p = os.fspath(p)
        p = os.path.normcase(os.path.abspath(p))
        d, f = os.path.split(p)
        if f.endswith(".pyc") and os.path.basename(d) == "__pycache__":
            p = os.path.join(os.path.dirname(d), f.split(".")[0] + ".py")
        if p.endswith(".py") and p.startswith(_ROOT) and p not in _SEEN:
            _SEEN.add(p)
            _OUT.write(f"{os.getpid()}\t{p[len(_ROOT):]}\n")
    except Exception:  # the hook never stops the process it traces
        pass


sys.addaudithook(_hook)
```

  The command (Git Bash; the hook in `F:/e11_preflight/trace/hook`, OGC's clone in `F:/ogc_restore/ogc-3dgs`):

```
git worktree add --detach F:/e11_trace_wt 498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8
cd F:/e11_trace_wt && PYTHONPATH=F:/e11_preflight/trace/hook E11_TRACE_ROOT=F:/e11_trace_wt \
    E11_TRACE_LOG=F:/e11_preflight/trace/trace_s1.log GN_DRYRUN_OGC_SRC=F:/ogc_restore/ogc-3dgs \
    F:/gsplat/.venv/Scripts/python.exe bench/gn/dryrun/dryrun_gn_e11.py --part s1
```

- **The result** (2026-12-09; `F:\pytest_logs\dryrun_20261209_232628_e11_s1_trace.log`, exit 0, 247 s; 71 processes):
  91 repository files were loaded:
  - 53 of note 2's 58 (the five the dry run does not load are the three notebook builders, `bench/gn/e7.py` and
    `bench/gn/e5_verdict.py`);
  - 33 files under `gsplat/`, counted by its tree in note 2;
  - the dry run's own three (`bench/gn/dryrun/dryrun_gn_e11.py`, `fake_env.py` and `fake_db.py`);
  - two more, each loaded only by the dry run's own process and imported only by dry-run code, not by E11's job,
    wrapper or hooks:

  | File | Blob at the pin | Imported by |
  |---|---|---|
  | `kaggle/tilequant_run5.py` | `a52685bc2de23784b54538f2bb6eef6acd2a5abe` | `bench/gn/dryrun/dryrun_gn_e11.py:79` (and the other dry runs) |
  | `bench/gn/toy_render.py` | `cb67d77f662a290350b3f554ea18a8d61d5390d5` | `bench/gn/dryrun/fake_env.py:30` |

  So the trace finds **no file that E11's code loads at run time outside note 2's 58**, and neither of the two joins
  the identity list.
- **The limit.** The trace sees only the paths the CPU dry run takes. Paths only the GPU run takes are fixed by the pin
  alone. Among them are the harness's runner, which the dry run replaces with a stand-in (`gn_e3p_scene.build_runner`,
  so `examples/simple_trainer.py`, blob `4d9a178172de8544ccbb8da662fafc41f818f84d` at the pin, and what it imports
  are not in the trace), and C3DGS's own scripts (outside the repository, at its pinned commit `2a234af5`). S1 and any
  S2 check out the pin, so a change to such a file after the pin does not reach them.

### Amendment 23 note 4 (2026-12-11, after E11 S1's bundle was checked and before its ingest): the mechanics checker's lane item (h), a defect and its fix

E11's mechanics checker, `bench/gn/e11_mechanics.py` (`914e172e`), is frozen: it changes only through a dated note of
this amendment that names the change. This note names one. No code changes with it; the fix follows it.

- **How it was found.** On 2026-12-10 the checker ran on E11 S1's bundle (`E11_bundle_S1.zip`, sha256
  `03faa2531839b3e35fce5d644ef185bdb804b63980c47b18b81fdcc3b7fe7ad1`, extracted before its ingest) and passed 276 of its
  277 checks. The one failure was item h (the lanes): "not as planned and not explained by C11", because it found three
  pairs of scenes overlapping.
- **The defect.** Item h took a job's end as its recorded start (the job's `sessions[...]["started"]`) plus the
  notebook's run time for it (`timings_<S>.json`). That run time counts from the job's launch, which comes 2 to 3 s
  before the job records its start (2.00 to 2.80 s in S1). So a job's end was placed that much too late, and each pair
  of back-to-back jobs where the earlier job's lag was the longer showed an overlap of under a second (S1: counter and
  truck 0.20 s, truck and playroom 0.14 s, playroom and kitchen 0.16 s). The jobs' own records show them in series:
  each job recorded its start 6 to 15 s after the previous job's last step ended, and GPU 1 used 0 MiB in every
  sample.
- **The fix.** A job's end is its own recorded end: the end of its last step in the session (the step's timestamp
  plus its time). Two jobs overlap only if their intervals intersect by more than a floor of 60 s, declared here. The
  floor is far above the records' one-second resolution and a job's start-up, and far below a scene's length (hours).
- **Nothing else changes:** no other item or check, no threshold other than item h's new floor, and no analysis
  value (the checker computes none). Item c's time rules keep the notebook's run times, as before.

### Amendment 23 note 5 (2026-12-11, after E11 S1 and before any E11 S2 run): S1's lanes under Note 2 C11, and S2's carry-over of the scenes S1 never started

E11 S1 ran on 2026-12-09/10 (`E11_bundle_S1.zip`, sha256
`03faa2531839b3e35fce5d644ef185bdb804b63980c47b18b81fdcc3b7fe7ad1`), and its bundle was checked by
`bench/gn/e11_mechanics.py` before its ingest (note 4). Dace's review of the notebooks at `9de115cd` found two
things. Both were confirmed read-only, the second also by running the pinned S2 notebook's own restore and carry-over
cells on a stub of S1's output. No code changes with this note; the code follows it, and a later note records the
changed files' blobs.

**(i) S1 ran its scenes one at a time: Note 2 C11's fallback.** Step 5 of S1's notebook sets `SEQUENTIAL` when the
VM's total RAM (`psutil`) is below `NOTE1_SESSION_RAM` = 33,658,318,848 bytes, and `run_lanes(..., sequential=True)`
then puts every scene of the session in one queue on GPU 0 (Amendment 17 Note 2 C11). The threshold is Amendment 17
Note 1's figure, the RAM of E5p's and E4q's sessions (Note 1's "Host totals for pairing"); E7's sessions had the same
total. S1's VM had 33,658,155,008 bytes, 163,840 bytes (160 KiB) less (the sampler's `vm_total_bytes` and every job's
`session_ram`), so its scenes ran in series on GPU 0 and GPU 1 used 0 MiB throughout. C11 worked as registered. Its
threshold, a previous VM's exact total, had no margin: the same fallback happened in E5 S1, 8,192 bytes short (FINDINGS
section 19). It has now occurred twice. For future multi-lane sessions, a RAM rule needs a margin set from measured
peaks, not a previous VM's exact total. That rule is not used in E11: S2 is one lane (iv), and no further multi-lane
E11 session is planned. The science is unaffected: a process's rows, seeds, fine-tuning and evaluation are the same in
a lane or in the queue. Only time was lost: S1 left kitchen part-done (its `j0_p0_o1` deferred by the guard, `o2`
behind it) and room and drjohnson unstarted (the 9.5 h start cutoff).

**(ii) S2's carry-over skipped the scenes S1 never started; the fix.** `carried_scenes`, in step 5 of S2's notebook at
`9de115cd`, walks the restored metas and `continue`s for a scene with no restored `gn5_meta_<scene>.json`. Room and
drjohnson never started in S1, so they have no meta and no results. S2 would have carried kitchen alone, and room and
drjohnson would never have run. The pinned notebook's own restore and carry-over cells, run on a stub of S1's output
(the four complete scenes settled, kitchen part-done, nothing for room and drjohnson) with the job's modules extracted
from the pin (`F:\e11_s1_work\stub4b.py`, 2026-12-11), printed
`carried over from an earlier session, after this session's lane (Note 4): [{'scene': 'kitchen', 'half': 0}]`: kitchen
alone. The S2 dry run at the pin covered only a deferred process of a scene S1 had started.
**The fix:** S2 carries every (scene, half) planned for an earlier session that is not settled, in the plan's order
(`kaggle/e11_sessions.json`), including a scene with no restored meta (never started). A restored scene dropped or
stopped is not carried, as before. S2 does this only for an earlier session whose output it restored (that output's
`gn5_attempt.json` found under its input, E11's and this attempt's). If no earlier session's output was restored, S2
stops with an error before any job. A process an earlier session settled is still neither checked again nor rerun
(note 1 c). For S1's bundle this carries kitchen, then room, then drjohnson.

**(iii) What changes.** Of E11's identity list (note 1 b, note 2), only the notebook builder
(`kaggle/build_gn_e11_bench.py`) and S2's notebook (`kaggle/gn_e11_bench_S2.ipynb`) change, and the builder's change
applies to S2 alone. S2's notebook is rebuilt with it, in the same commit as the builder, as the gate requires (every
committed notebook equals the builder's output at the pin it carries). S2 still checks out the pin `498c2fe2`: note 1 a
holds for the job code (the job, the wrapper, the scene module and their imports are those at the pin). S1's committed
notebook stays byte for byte what ran (blob `f67a2f0045bd3d7c613f90f22efccba363a302ec`), and the builder's output for
S1 stays equal to it. The tests and the dry run, which are not on the list, gain the new cases. A later note updates
note 1 b's list for the builder and S2's notebook, with their new blob ids.

**(iv) S2 stays one lane**, as `kaggle/e11_sessions.json` at the pin plans it (`"S2": {"lanes": [[]]}`): the carried
scenes run one after another on GPU 0.

### Amendment 23 note 6 (2026-12-11, after note 5's code, before any E11 S2 run): the changed files' blobs

Recorded as note 1 b requires, for the two files note 5 (iii) changes, from `git ls-files -s` at `df95b065`, not by
hand. Nothing else in note 2 changes: the pin `498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8`, the wheel key's inputs, the
expected GPU (2x Tesla T4), and the other 57 files of note 2's list with their blobs.

- `kaggle/build_gn_e11_bench.py`: `db9003b2dbab4750856cf2b0eca147e3c52a3607` at the pin (note 2), now
  `69e1ac25a675192491f8bf1cae62e7448552646f` (`df95b065`).
- `kaggle/gn_e11_bench_S2.ipynb`: `6a2f6bbed4f69e5c6a6e3ae816e1312f8526a1f3` (note 2), now
  `3a7dc896a55ba65abe54d68a97023cce84302b9d` (`df95b065`), the builder's output at the pin, still holding
  `PIN = "498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8"`. Kaggle imports S2 from `df95b065`.
- `kaggle/gn_e11_bench_S1.ipynb`: unchanged, `f67a2f0045bd3d7c613f90f22efccba363a302ec`, the notebook S1 ran.

The job code S2 runs is the pin's (note 1 a): S2's step 3 checks out `498c2fe2`, so the job, the wrapper, the scene
module and their imports are note 2's files at their blobs. The builder is not loaded at run time, and the notebook is
what Kaggle imports.
