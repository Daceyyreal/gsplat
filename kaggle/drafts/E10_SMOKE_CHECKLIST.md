# E10 smoke checklist: what to confirm in E10 S1's drjohnson output before trusting the rest of S1 and starting S2 (Amendment 22)

E10 S1 runs `kaggle/gn_e10_bench_S1.ipynb` (Kaggle title "E10 S1"; GPU T4 x2, Internet on; attach the dataset that
holds `wheels/` (the cached cu130 wheel) and the private dataset "E5p OGC source 49ccae72"). Its one lane is drjohnson,
playroom, truck, in that order; **drjohnson is the smoke scene.** Everything below is read from the notebook's output
(the job's `[drjohnson] ...` lines and any `Traceback` / `Error` line are printed there), from the job's full log in
`gn10_work/` (in the session's output, not bundled; the bundle keeps its last 200 lines in `*_log_tail.json`), from
`gn10/gn5_env_S1.json`, `gn10/gn5_meta_drjohnson.json`, `gn10/gn5_results_drjohnson.csv` and
`gn10/gn10_r40_drjohnson.json`, or from the zip `E10_bundle_S1.zip`. **This is a
mechanics check.** The BD values, d_rel, g, f and rho print and will be seen; E10 is exploratory and they are not judged
here (no value decides anything about S2). The pin is **`7a72fded`** (it moved from `0197b9b2` on 2026-11-29 for the
report-only gradient-norm and block records below; nothing ran at the old pin).

## 1. Setup

- [ ] The notebook prints `gsplat commit: 7a72fded...` and the pin assertion does not fire; `gn5_env_S1.json`:
  `"gsplat_commit"` starts with `7a72fded`, `"session": "S1"`, the GPU a Tesla T4.
- [ ] `gn5_env_S1.json`: `"wheel_key"` and `"wheel_restored"`. Expected with the cached wheel:
  `33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5` restored (the pin's gsplat tree and `setup.py` blob are unchanged).
  `"wheel_restored": false` means it was built (about 73 min; not a fault, but record it: S2 must have the same key,
  section 7).
- [ ] `gn5_meta_drjohnson.json`: `"c3dgs_build"` has `"ok": true` (and `failed_step` null); the notebook did not print
  `THE C3DGS BUILD STEP CRASHED`.
- [ ] The OGC preflight lines (one per source, `OGC PREFLIGHT <source> ok|FAIL HEAD <head> tree <tree> ...`): `url`
  ok and `dataset` ok, each with HEAD `49ccae72e75eec9877354ed72074827531f7fd79` and tree
  `9feebced57d11c6204077baa717528952be811ce` (the attached copy's hash matches the pinned commit and tree), then
  `OGC PREFLIGHT the chain will use: url`. A dataset line `FAIL` while the
  URL is ok is not a fault for this run (the chain takes the URL), but record it; `derived` as the chain's choice is a
  stop (E10's OGC rows would not be OGC's code). `gn5_meta_drjohnson.json`: `"ogc_source"` is `url` (or `dataset`).

## 2. The 24-row job

- [ ] `gn5_results_drjohnson.csv`: `uncompressed` plus 4 processes x 6 rows (`c3dgs`, `ogc_gram`, `e10_cc`, `e10_co`,
  `e10_oc`, `e10_oo`) for j = -1, 0, +1 at seed 0 and j = 0 at seed 1: **25 rows, every one `status` ok**, each with
  `npz_bytes` > 0 and `PSNR_ii`. The meta's `"missing_or_failed"` is empty, `"unsettled_processes"` empty, and the log
  ends with `[drjohnson] E10 job DONE` (not `E10 job FINISHED: missing or failed ...`).
- [ ] Each process's line `process <key> attempt 0 on cpu (S1): oom False, results True, primary missing False ->
  ...` (drjohnson starts with its images on the CPU, as in E5). An OOM retry or a rerun is legitimate under 17 d / 17 i
  but is recorded in `"deviations"`: write it down.
- [ ] **The sanity line in every process:** `gn5_meta_drjohnson.json` → `processes.<key>.fork.<attempt>.e10.sanity`
  has both pairs, `e10_oo_vs_ogc_gram` and `e10_cc_vs_c3dgs`, each with a finite `d_rel`, and the verdict `ok`
  (`d_rel` < 0.5). The meta is the record; the line itself, `E10 sanity (bound d_rel < 0.5): e10_oo_vs_ogc_gram: d_rel
  ...; e10_cc_vs_c3dgs: d_rel ... -> ok`, prints inside the C3DGS process (its output, in `gn10_work/`; the meta's
  `runs.<name>.tail` keeps only the last 30 lines). **Record the 8 values** (4 processes x 2 pairs). `check the wiring` on
  any pair is a stop: the cells are mis-wired (mismatched indices give about 1.41); fixing it is a code change
  (section 7).
- [ ] No fork check failed: every attempt's `checks_failed` is empty (keep mask and set, labels per cell, geometry SHA-1).

## 3. R40 on the real GPU (`gn10_r40_drjohnson.json` and the `[drjohnson] R40 ...` lines)

The CPU dry run cannot show these: its toy renderer detaches the blending weights, so opacity and scale have no gradient
there and the primary blocks are zero by construction. On gsplat's rasterizer they must not be.
- [ ] **The guard:** the line `R40: training-view guard installed (runner.valset, protocol ii views, the harness's
  evaluation (eval_views))` is there; the word `Forbidden` appears nowhere in the job's log (nor in the meta's
  `"steps"` errors: a guard that fires raises and fails the R40 step); the meta's `"r40"` has `"ok": true`.
- [ ] `"train_test_overlap": 0`, `"n_train_views": 230` (drjohnson: 263 images, 33 in test, E5's `split_check`),
  `"model_unchanged": true` (SHA-1 before = after), `"probes": 64`, `"geometry_qa_read_at": "c3dgs_save"`, and
  `"int8_steps"` with both `opacity` and `scaling_factor` positive.
- [ ] `"n_colour_quantized"` about 2.84 M (E5's j = 0, seed 0 process quantized 2,841,542 at the same threshold; seeded
  C3DGS runs are not bit-reproducible on the GPU, E3r, so a small difference is not a fault).
- [ ] **Gradient norms** (line `R40 gradient norms (RMS over probe-views; all splats / colour-quantized rows; absent):
  ...`, JSON `"grad_norms"`): `opacity` and `log_scaling_factor_u` have `rms_all` and `rms_rows` > 0 and finite, and
  `n_none` 0 of 14,720 probe-views (230 x 64); `colour` likewise. A zero or absent opacity or scale gradient on the GPU
  is a stop: the primary blocks would be empty and g 0 by construction, as in the dry run.
- [ ] **The blocks** (line `R40 blocks: finite True, nonzero True; ...`, JSON `"blocks_check"`): `finite` true, `nonzero`
  true (H_gg's opacity and u diagonal sums positive in both halves); `n_zero_trace` well below `n` (some splats are seen
  by no training view: E5's full metric had 390,703 zero-trace splats among 3.41 M; their share among the colour-quantized
  rows should be smaller).
- [ ] **g nonzero:** `primary.primary.g_db` is a finite number > 0 (Delta > 0 and < SSE_c). `None` means Delta >=
  SSE_c, the first-order prediction is not usable: a stop to look at, not a value to read. Likewise present and finite
  for `fixed_0.001` and `fixed_0.01`, and in `half_A` and `half_B`.
- [ ] **The negative count reported** (Amendment 22 note 1 a): every declared reading (primary, half_A, half_B; each
  ridge) has `n_negative_eSe` and `share_negative_eSe`; the R40 line prints `negative e^T S e on <n> splats (share ...)`.
  Any value is legitimate (independent estimates); record it.
- [ ] **Both readings present** (note 1 b): every declared reading has a `"consistent"` block with `rho_e` and `f` in
  [0, 1] and a `g_db`; the R40 line prints `probe-consistent g ..., rho_e ...`.
- [ ] `"xyz"`: `"computed": true` with its three readings, or `false` with the out-of-memory reason (the fallback to
  {alpha, u} is declared, note 1 c: not a fault, record it).

## 4. Memory against the T4 and the host

- [ ] Each C3DGS run: `gn5_meta_drjohnson.json` → `runs.<name>.wrapper.max_memory_reserved`. E5's drjohnson runs
  reserved 5.1-5.9 GB (with fine-tuning on j = 0); E10's have no fine-tuning, so expect about E5's j = +-1 runs
  (5.1-5.2 GB). Well under the T4's 15.6 GB.
- [ ] R40: the JSON's `"cuda_peak"` / `"cuda_peak_reserved"` (also on the R40 line). **Projection, correcting Amendment
  22 h's 5.3 GB:** the probe pass keeps its two halves apart, so per colour-quantized row it holds 2 x H_cg (48 x 5) +
  2 x H_gg (5 x 5) + 4 = 534 floats, **6.1 GB** for drjohnson's 2.84 M rows (M is not on the GPU there), and after the
  pass the merged H_cg adds 2.7 GB; with the model (0.8 GB) and one view's probe graph and gradients (about 2 GB), the
  peak is **about 10-11 GB**. It must stay under about 14 GB reserved. The xyz fallback (d = 2) needs 2.3 GB for the
  accumulators. Playroom and truck have 2.55 M and 2.54 M splats, so they peak lower.
- [ ] Host: each step's `host_rss.rss_peak_bytes` in the meta's `"steps"` stays under the session's RAM (`session_ram`,
  about 31 GB) with a few GB to spare. R40 adds on the host about 1.9 GB (the metric's cache) + 1.6 GB (its rows) +
  0.6 GB (e) over E5's peak (4.6 GB at the GN pass).
- If a projection does not fit, **do not start S2**: write it down; a fix is a code change (section 7).

## 5. Timing, and the projection for the rest of S1 and for S2

- [ ] Per process: each C3DGS run's `wrapper.wall_s` (E5's drjohnson j = +-1 runs, without fine-tuning: 16.1 and 16.8
  min; E10 adds 4 cells, each saved and evaluated, 15-48 s per row). R40: `"pass_time_s"` (Amendment 22 h: 9-26 min per
  scene). The scene's total: the meta's `timings_s.job` (T_dj).
- [ ] **Projection** from T_dj, scaling each scene by E5's own job times relative to drjohnson's (E5: drjohnson 8,336 s;
  playroom 0.84, truck 0.74; kitchen 0.95, room 0.90, bonsai 0.88, counter 0.81 of it; a rough proxy, since E5's jobs
  include fine-tuning and drjohnson runs with its images on the CPU):
  - the rest of S1 (playroom, truck): about **1.58 x T_dj**; S1 in all: setup + 2.58 x T_dj;
  - S2 (kitchen, room, bonsai, counter): setup + **3.53 x T_dj**, setup being the C3DGS build (10-15 min) and the cached
    wheel (or 73 min to build).
- [ ] Each must fit one Kaggle session (12 h) with an hour to spare: S2, the binding one, needs T_dj under about
  **2.9 h** with the cached wheel. If S1's lane overruns, the deadline guard defers processes (Note 4) and the scene is
  carried into S2 after S2's own lane: that is the declared procedure, not a fault, but write it down. If S2 does not fit,
  **do not start it**: a split of S2 is a departure from Amendment 22 h and needs a dated note first (same pin, no code
  change, so drjohnson does not rerun).

## 6. The bundle

- [ ] The notebook's output holds `E10_bundle_S1.zip` (arcname `gn10/`) with, per scene, `gn5_meta_<scene>.json`,
  `gn5_results_<scene>.csv`, `gn10_r40_<scene>.json`, the log tails, and `gn5_env_S1.json`; the bundle guard did not
  fire (no `BUNDLE GUARD` line: nothing of OGC's in it).
- [ ] Create the Kaggle dataset **"E10 S1 bundle"** from it. Attach it to S2 only if a scene of S1 is carried over (S2's
  own scenes do not read S1's output).
- [ ] Ingest into the repository as data only (`kaggle/gn_e10/S1/`, through `gated_commit.py`, EOL-exact as the E7
  bundles: the zip entry and the committed blob byte-identical).

## 7. What forces drjohnson to rerun

drjohnson (and with it every scene run at the old pin: E10's code identity, Amendment 22 g, is one pinned commit for
both sessions) re-runs under the new pin, with the S1 values reported beside it, labelled, if between its run and the
end of S2 **any** of these changes:
- **the pin** (`7a72fded`), or any file in E10's identity list: `kaggle/e10_cells.py`, `e10_run.py`, `e10_schur.py`,
  `gn_e10_scene.py`, `e10_sessions.json`, `e5_hooks.py`, `e4p_hooks.py`, `e3r_hooks.py`, `e3q_c3dgs_run.py`,
  `e3q_c3dgs.py`, `e3p_inria.py`, `e5_data.py`, `e5_scenes.py`, `e4p_ogc.py`, `gn_e3p_scene.py`, `gn_e3r_scene.py`,
  `gn_e4p_scene.py`, `gn_e5p_scene.py`, `gn_e5_scene.py`, `tilequant_run4.py`, `tilequant_run5_analysis.py`;
  `bench/gn/e5.py`, `e5_estimate.py`, `e4p.py`, `e4q.py`, `e3r.py`, `gn_metric.py`, `ogc_derived.py`, `sh_basis.py`;
  `gsplat/`; and their repository imports;
- **the environment**, so that the wheel key differs (torch version or GPU capability), or C3DGS's build differs (its
  commit or the `c3dgs_build` record; a build that fails in S2 is a stop, not a rerun);
- **OGC's source**: a different HEAD or tree from the preflight (the pin fixes both, so this would be a fault).

**Not** a code change (recorded in HANDOFF, drjohnson does not rerun): a notebook-only change that leaves the pin and
the environment as they were, such as attaching a dataset, a fetch retry, a restart that resumes settled processes
from an attached bundle, or building S2's notebook from the same builder at the same pin (the declared procedure).

**If S1 does not reach `[drjohnson] E10 job DONE`:** read nothing from drjohnson's values; if the cause is in the
code, fix, commit, re-pin both notebooks, and S1 runs again under the new pin; if it is a deadline cut or an
unsettled process, the declared carry-over applies (Note 4) at the same pin.
