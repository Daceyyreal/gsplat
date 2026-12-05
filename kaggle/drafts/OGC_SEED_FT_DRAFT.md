# A fine-tuned OGC colour-VQ seed check: DRAFT (not registered, not run)

**Status:** a draft for Dace's decision (2026-12-05). Nothing here is in `kaggle/PREREG_GN.md`; it has no experiment or
amendment number; no code is written and nothing has run. **Openly post hoc:** it was written after FINDINGS section 35
and its output (`kaggle/e29_breakeven/`, `774b9f19`) its dated note (`d876010f`) and its results block (`b8bf45c3`, checked by `bench/gn/check_s35.py`, `9bdb9023`), so every break-even, proxy and
count distance it would be read against is known. Dace decides whether to register it after reading.

**Why.** E29 (`paper/CLAIMS.md`; FINDINGS sections 34 and 35): OGC's colour VQ ran at its function's default seed 0 in
every process, so no record holds OGC's colour-VQ seed variation sigma_O. Section 35's dated note: the fine-tuned proxy's
assumption failed (pooled proxy^2 -6.927e-04 dB^2, negative on 4 of 7 scenes), so the 2 x proxy rule is not applicable
to the fine-tuned decisions, and OGC's fine-tuned row varies about 0.035 dB per process with its colour-VQ seed fixed,
the same order as their break-evens (0.0278 to 0.0804 dB for E6's, 0.0405 to 0.0440 dB for E7's). sigma_O on fine-tuned
rows is undetermined, not small. This check measures it directly.

## 1. Design

- **Scenes:** E5's seven gate scenes (bonsai, counter, kitchen, room, truck, drjohnson, playroom), as in E5 and E6 part (b).
- **One point, one process seed:** j = 0 only, process seed 0, so the geometry's seed and the fine-tuning's seed are
  those of E6's `j0_p0` process; nothing but OGC's colour-VQ seed is varied on purpose.
- **OGC colour-VQ seeds:** 0, 1, ..., k-1 (k = 3 or 5, Dace's choice), plus **one repeat of seed 0** in its own process:
  the control for GPU nondeterminism (seeded C3DGS runs do not reproduce on the GPU, FINDINGS section 15; GPU runs are not
  bit-reproducible, section 33). So k + 1 processes per scene.
- **Rows per process:** `ogc_gram` (unfine-tuned, recorded on the way) and `ogc_gram_ft` (fine-tuned exactly as E6: C3DGS's
  5,000-iteration fine-tuning, Amendment 19's settings), each evaluated under protocol ii (PSNR, with bytes and the
  fidelity renders as in E6). C3DGS's own rows (`c3dgs`, `c3dgs_ft`) are not needed; whether the runner can skip them
  without changing the OGC rows' path is a build question (section 5).
- **The runner:** a new runner that passes the seed into OGC's call. OGC's code is not edited: `vq.gram_kmeans` takes a
  `seed` argument (default 0, `vq.py:17`, with its own generator from it, `:21`; `paper/QUOTES.md` row
  `pietroszek2026ogccode`), and `kaggle/e4p_ogc.py:ogc_codebook` calls it without one (`kw = dict(e4p.OGC_CALL)`), so the
  new runner supplies the seed by wrapping the loaded module's `gram_kmeans` (the seed bound in), not by changing any
  file. `ogc_codebook` records `"seed": 0` in its call record regardless, so the new runner records the seed it passed
  in its own record and checks it against the wrapper's call log. **R33's (`1d7ec069`) and E10's (`7a72fded`) identity-list
  files are imported only, never changed** (`e4p_ogc.py`, `e5_hooks.py`, `gn_e5_scene.py` and the rest of the list in
  `kaggle/drafts/E10_SMOKE_CHECKLIST.md:128-132`).
- **Sources and environment:** OGC at `49ccae72` from the URL or the private dataset (Amendment 18 note 3's chain), C3DGS
  at `2a234af5`; one Kaggle image for all sessions if possible, and the image recorded per session.
- **No OGC file** is committed, pushed or bundled; the bundles hold rows, records and logs only, as E6's.

## 2. Decision map: what the check reaches

The check measures sigma_O on the OGC row of E6's fine-tuning (and of the unfine-tuned pipeline) at j = 0. A decision is
**reached** if the OGC rows in its paired differences are those rows; **partly** if only some are.

| Decision (section 35) | OGC rows in its paired difference | Reached? | Why |
|---|---|---|---|
| E5's P1, criterion 3 | `ogc_gram` (k = 1) | reached (unfine-tuned) | the unfine-tuned row, recorded on the way |
| E5's P2, criterion 3 | `ogc_gram` and `ogc_scalar` (k = 2) | partly | `ogc_scalar` is not run; its seed effect and its correlation with `ogc_gram`'s (same seed, same splats) stay unmeasured |
| E6's P_FT, criterion 3 | `ogc_gram_ft` (k = 1) | **reached** | the same fine-tuning as E6 |
| E6's leave-one-out cases | `ogc_gram_ft` (k = 1) | **reached** | as P_FT |
| E7's tests of record, Δ_refit | arm G's `ogc_gram_ft_g` and arm R's `ogc_gram_ft` | partly | arm R repeats E6's fine-tuning (`kaggle/PREREG_GN.md:4258`), so its term is reached; arm G (grids frozen) is a different fine-tuning, and the two arms' correlation (both from the same OGC codebook in a process) is not measured |
| E7's tests of record, Δ_cb | arm G's and arm CG's OGC rows | not reached | neither is E6's fine-tuning; sigma_O transfers only by assumption |
| E7's robustness reading | `SD_BD` is arm R's BD noise, standing for every arm's (20 f) | partly | arm R's term reached; the other arms by 20 f's own assumption |
| E7's exploratory sensitivity | as the tests of record | partly | as above |
| E7's replicate reading | as the tests of record | partly | as above |

**Out of reach:** every count (each scene's value stays one draw at OGC's seed 0; the check measures the spread, it does
not re-draw E5's, E6's or E7's values), every statistic across scenes (already one OGC draw per scene, not biased; CLAIMS'
E29 row), the j = -1 and +1 points (each BD rests on three points; the check measures one, and section 35's assumption
that a j = 0 point's sigma_O stands for the BD's is kept, not tested), E10's and R33's readings, and the correlation
between two OGC rows in one paired difference (k = 2 stays the cautious side).

## 3. Analysis (written as a declaration; to be committed alone, before any value, if registered)

For each scene s and pipeline (fine-tuned `ogc_gram_ft`, unfine-tuned `ogc_gram`), with x_{s,v} the row's protocol ii PSNR
under OGC colour-VQ seed v (v = 0, ..., k-1) and x_{s,0'} the repeat of seed 0:

1. **Seed-to-seed variance:** V_s = the sample variance of x_{s,0}, ..., x_{s,k-1} (k - 1 degrees of freedom). The repeat
   does not enter V_s.
2. **Repeat-control variance:** R_s = (x_{s,0} - x_{s,0'})^2 / 2 (1 degree of freedom): GPU nondeterminism with every seed
   fixed.
3. **sigma_O^2 per scene:** V_s - R_s, reported per scene, flagged where <= 0.
4. **Pooled:** sigma_O^2 = mean_s V_s - mean_s R_s over the seven scenes (equal weights; the same k on every scene).
   sigma_O = sqrt(sigma_O^2), reported as 0 and flagged where sigma_O^2 <= 0.
5. **Degrees of freedom and a 90% interval:** Satterthwaite's df_eff = (mean V - mean R)^2 / ((mean V)^2 / (7 (k - 1)) +
   (mean R)^2 / 7); the 90% interval for sigma_O^2 is [df_eff x sigma_O^2 / chi^2_{0.95, df_eff}, df_eff x sigma_O^2 /
   chi^2_{0.05, df_eff}], and sigma_O's is its square root. Where sigma_O^2 <= 0 no interval is formed from it; the 90%
   upper bound is then the conservative one from mean V alone (7 (k - 1) df), which ignores the repeat control.
6. **GPU nondeterminism on its own:** sqrt(mean_s R_s), 7 degrees of freedom, per pipeline, with its 90% interval.
7. **Section 35's comparisons with the measured sigma_O (sensitivity only):** for each decision in section 35, its
   break-even sigma_O* (from `kaggle/e29_breakeven/`, unchanged) against the matching measured sigma_O (fine-tuned for
   E6's and E7's, unfine-tuned for E5's): the point estimate and the 90% upper bound, each read as "below sigma_O*" or
   "not below". The decision map (section 2) is printed beside each line: "reached" or "partly".
8. **How it is read:** post hoc and report only. **No registered verdict, test of record or claim's status changes
   through it**; a sigma_O at or above a break-even would be disclosed in FINDINGS and CLAIMS as that decision's noise
   being underestimated, not as a changed outcome.

The rows are read only after all sessions are in; per-session mechanics (rows ok, the seed record, the repeat's
process) are checked at ingest, as E6's.

## 4. Cost

From E6's recorded timings (`kaggle/gn_e6/S1/gn6/`-`S3/gn6/`, `gn5_meta_<scene>.json`): per scene, the steps before the
first process (fetch, data, `build_runner`, the uncompressed evaluation, the GN pass, note ii) plus (k + 1) times E6's
`j0_p0` process block (the C3DGS process and its rows' evaluations, up to the next process). That block includes
C3DGS's own rows, so this is an upper bound for a runner that skips them; no measurement of the OGC rows alone exists.
Per session add the setup (OGC preflight, restore, install, C3DGS build): at most 500 s in E6's S1-S3. E6 ran its scenes
**one at a time** on a 2x T4 session (variant (a) below runs two at a time, one per T4).

| Scene | Before the first process (s) | E6's `j0_p0` block (s) | k = 3: 4 processes (s) | k = 5: 6 processes (s) |
|---|---|---|---|---|
| bonsai | 473 | 1,885 | 8,014 | 11,785 |
| counter | 421 | 1,902 | 8,028 | 11,831 |
| kitchen | 496 | 2,382 | 10,022 | 14,785 |
| room | 530 | 2,028 | 8,642 | 12,698 |
| truck | 359 | 1,401 | 5,961 | 8,762 |
| drjohnson | 517 | 2,055 | 8,737 | 12,846 |
| playroom | 368 | 1,651 | 6,973 | 10,276 |
| **all seven (jobs only)** | | | **56,377 s = 15.66 h** | **82,984 s = 23.05 h** |

**Sessions and session-hours per variant.** Each session must fit Kaggle's 12 h with its setup (500 s) and a 30-minute
reserve, so a session's jobs get at most 40,900 s (11.36 h). Scenes are packed whole (a scene's processes stay in one
session and on one T4), searched exhaustively for the fewest sessions, then the fewest session-hours; session-hours are
setup plus the longest lane, summed over sessions (Kaggle counts a 2x T4 session's wall time once).

| Variant | Processes per scene | k = 3: sessions, session-hours | k = 5: sessions, session-hours |
|---|---|---|---|
| As designed: one scene at a time, with the repeat control | k + 1 | 2, 15.9 h (bonsai, counter, kitchen, truck, drjohnson: 11.32 h; room, playroom: 4.34 h); E6's own three-session grouping also fits, 16.1 h | 3, 23.5 h (bonsai, counter, kitchen: 10.67 h; room, truck, drjohnson: 9.53 h; playroom: 2.85 h) |
| (a) Two scenes at a time, one per T4, with the repeat control | k + 1 | 1, 8.2 h (lanes: bonsai, counter, truck, playroom / kitchen, room, drjohnson; 8.05 h) | 2, 12.4 h (bonsai, truck, playroom / kitchen, drjohnson: 8.56 h; counter / room: 3.53 h) |
| (b) One scene at a time, no repeat control | k | 2, 12.2 h (six scenes: 10.49 h; playroom: 1.48 h) | 2, 19.6 h (bonsai, counter, kitchen, truck: 11.00 h; room, drjohnson, playroom: 8.36 h) |
| (a) and (b) together | k | 1, 6.3 h (6.15 h) | 1, 10.1 h (9.95 h) |
| (a) and (b) with E7's arm G: arm G's OGC row added to every process | k | 1, 8.3 h (lanes: bonsai, counter, truck, playroom / kitchen, room, drjohnson; 8.15 h) | 2, 13.7 h (bonsai, truck, playroom / kitchen, drjohnson: 9.53 h; counter / room: 3.93 h) |

The first k = 3 row uses 11.32 h of the 11.36 h a session's jobs may take; with E6's grouping (three sessions: playroom,
counter, truck 5.8 h; drjohnson, room 4.8 h; kitchen, bonsai 5.0 h) the margin is wide for 0.2 h more. k + 1 = 4 processes
per scene is E6 part (b)'s own count, so the design as drafted costs about what E6 part (b) did.

**(a) Two scenes at a time: does it fit?** From E6's recorded peaks (`cuda_peak.reserved` and `host_max_rss_bytes`, the
maximum over every step of each scene's job), in GB (10^9 bytes):
- **VRAM, one process per T4:** the largest reserved peak is 11.00 GB (drjohnson), against the T4's 15.64 GB
  (`total_memory` 15,636,037,632 in E6's environment record): each scene fits on its own T4, as it did in E6. Each process
  uses one device, so the two do not share VRAM.
- **Host RAM, two processes at once:** the two largest host peaks are drjohnson 10.22 GB (its images start on the CPU)
  and playroom 8.78 GB, 19.00 GB together, against the VM's 33.66 GB in all and 31.69 GB available at E6 S1's start
  (`session_ram`). Two processes fit with about 12.7 GB to spare even if both peaks coincide; the setup's own memory is in
  each scene's peak already (the peaks are of the job's process).
- **Not measured:** E6's timings are of one process alone. Two processes share the VM's CPU cores, disk and PCIe, so
  each may run slower than its E6 time; the variant's session-hours are a lower bound, and its packing keeps the
  12 h guard for that reason. E6's runner runs scenes one at a time; a runner that starts one job per T4 is new code.
- **Saved:** k = 3, 7.75 session-hours (15.94 -> 8.19) and one session; k = 5, 11.10 session-hours (23.47 -> 12.37)
  and one session.

**(b) No repeat control.** Without the repeat of seed 0, R_s is not measured, and the estimate in section 3 becomes
sigma_O^2 = mean_s V_s (7 (k - 1) degrees of freedom), with no Satterthwaite step. The seed-to-seed variance then also
holds the GPU's nondeterminism (seeded runs do not reproduce on the GPU), so sigma_O is overstated by that share: the
estimate is **conservative** (a larger sigma_O makes "below sigma_O*" more likely, so a decision found safe stays safe),
and GPU nondeterminism is not reported on its own. Saved: one process per scene (k = 3, 3.70 session-hours, 15.94 -> 12.24; k = 5, 3.84, 23.47 -> 19.63).

**(a) and (b) together.** Two scenes at a time and no repeat control: jobs 11.97 h (k = 3) and 19.36 h (k = 5), one
session each, 6.29 and 10.09 session-hours. Saved against the design: 9.65 session-hours (15.94 -> 6.29) and 13.38
(23.47 -> 10.09). Both caveats hold: a lower bound (two processes share the VM), and sigma_O holds GPU nondeterminism
(conservative).

**With E7's arm G, so that Δ_refit is reached in full.** Δ_refit's OGC terms are arm R's `ogc_gram_ft` (E6's
fine-tuning) and arm G's `ogc_gram_ft_g` (both colour grids frozen), both from the same OGC codebook in a process. Adding
arm G's OGC row to every process measures both terms under each OGC seed, and so their correlation (the covariance of
the two rows across seeds, per scene); C3DGS's arm G row is not needed, since it does not depend on OGC's seed. The
cheapest variant that does this is (a) and (b) with arm G (the table's last row). Its added cost per process, per scene,
is E7's recorded `ogc_gram_ft_g` row at `j0_p0` (`kaggle/gn_e7/S*/gn7/gn5_results_<scene>.csv`, `row_time_s`, the
fine-tuning and save: 341.8 s on truck to 782.8 s on kitchen), its job-side steps (`npz_stats`, `npz2ply`, `load_ply`,
`eval_ii`, `fidelity` in `kaggle/gn_e7/S11/gn7/gn5_meta_<scene>.json`: 33.5-53.1 s) and C3DGS's evaluation of the row
(59.1 s, Amendment 20 j's figure: E5p 413.7 s for 7 rows; no per-row record exists): 434 s (truck) to 890 s (kitchen).
Jobs 15.88 h (k = 3) and 25.88 h (k = 5); 8.29 and 13.74 session-hours, against 6.29 and 10.09 without arm G (+2.00
and +3.65) and 15.94 and 23.47 as designed. **Fit:** E7's own processes held every arm's rows, arm G's among them, on
one T4: their peaks per scene (the maximum over every step of the scene's E7 jobs) are VRAM 9.12 GB (truck) to 11.00
GB (drjohnson), against 15.64 GB, and host 5.52 GB (counter) to 10.90 GB (drjohnson); the two largest host peaks,
drjohnson 10.90 and playroom 8.89 GB, are 19.79 GB together against 31.69 GB available, so two at a time fits as in
(a). **Not reached even so:** Δ_cb (arm CG's OGC row would be one more row per process), the counts, the j = +-1
points. **New code:** arm G's frozen-grid fine-tuning from the same forked state as arm R is E7's runner's; a runner
that runs E6's process with E7's fork for arm G only, and the analysis lines for the arms' difference (section 3 has
none), would be written before any registration. The same basis as the rows above: E6's timings for E6's process, E7's
for the added row; a lower bound where two processes run at once.

**Memory** (E6's peaks per scene, as above): CUDA reserved 9.12 GB (truck) to 11.00 GB (drjohnson), allocated 5.76 to
6.28 GB; host RSS 5.50 GB (counter) to 10.22 GB (drjohnson, which starts with its images on the CPU, as in E5 and E6). A
15.6 GB T4 and Kaggle's 32 GB host held all of them one at a time; the check's processes are E6's, so nothing new is
expected one at a time, and a dry run on stand-in scenes would come first, as E6's.

## 5. Open before any registration (Dace's)

1. Register it or not; k = 3 or 5; the variant (as designed, (a), (b), or both; with or without E7's arm G).
2. Whether the runner may skip C3DGS's own rows (shorter, but a different process path from E6's before OGC's VQ), or
   must run E6's process unchanged and use only the OGC rows (E6's path, the cost above).
3. Whether the j = 0 unfine-tuned reading is reported beside the fine-tuned one as declared in section 3, or left out.
4. Where it is written up (a FINDINGS section of its own; CLAIMS' E29 lines).
