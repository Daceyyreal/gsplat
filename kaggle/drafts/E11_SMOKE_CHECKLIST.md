# E11 S1 smoke checklist (DRAFT; kaggle/PREREG_GN.md Amendment 23 i)

For the session "E11 OGC seed check S1" (`kaggle/gn_e11_bench_S1.ipynb`). Each item is checked from the notebook's
printed output or the files it writes; the session is not started until Dace says so. Nothing here changes Amendment 23.

## 1. Before the run

- [ ] HANDOFF records the pinned commit, the wheel key's inputs (the `gsplat` tree and `setup.py` blob at the pin) and the
  expected GPU (2x Tesla T4), per Amendment 23 g.
- [ ] The notebook is the builder's output at the pin (`kaggle/build_gn_e11_bench.py`; the gate's
  `test_build_gn_e11_bench_notebooks`).
- [ ] Kaggle settings: GPU T4 x2, Internet on; attached: "E5p OGC dissection pilot" (pinned, `wheels/`) and "E5p OGC
  source 49ccae72" (private).
- [ ] No other Kaggle session runs; nothing is pushed while this one runs.

## 2. The first minutes

- [ ] Step 1b, the OGC preflight: `first_ok` is the URL or the dataset, HEAD `49ccae72`, tree verified (not `derived`:
  with `derived` the seed check fails by design, 23 c).
- [ ] Step 5 prints both lanes and "lanes in parallel" (not "one scene at a time": the VM's RAM is at least Note 1's
  33,658,318,848 bytes); lane 0 starts `gn_e11_bonsai_h0` on GPU 0 and lane 1 `gn_e11_kitchen_h0` on GPU 1.

## 3. After each scene's first process (`j0_p0_o0`)

- [ ] `gn11_work/<scene>/j0_p0_o0_a0_fork.json` holds `"e11": true`, `"ogc_seed": 0`, `"own_rows": []` and the
  fine-tuned rows `c3dgs_ft`, `ogc_gram_ft`, `ogc_gram_ft_g`.
- [ ] `j0_p0_o0_a0_fork_ogc_seed.json` has at least one `gram_kmeans` call, every one with seed 0; the meta's
  `ogc_seed_checks["j0_p0_o0"]` is ok.
- [ ] The five rows `p0_o0_c3dgs`, `p0_o0_ogc_gram`, `p0_o0_c3dgs_ft`, `p0_o0_ogc_gram_ft`, `p0_o0_ogc_gram_ft_g` are ok;
  `ogc_gram_ft_g`'s `e7_record` has `frozen_changed` empty and arm G.

## 4. After `j0_p0_o1`

- [ ] The call log's seeds are all 1, and the meta's check is ok.
- [ ] `p0_o1_ogc_gram`'s `PSNR_ii` differs from `p0_o0_ogc_gram`'s. If every OGC row equals the seed-0 process's, the
  seed did not reach OGC's function: **stop and report** (do not read any value).

## 5. Resources and time (as the lanes run)

- [ ] Each lane's CUDA reserved peak stays below 15 GB (the steps' `cuda_peak.reserved`); the host's available RAM never
  below 2 GB (the job's RSS records; E7's peaks: 19.79 GB for the two largest scenes together, of 31.69 GB).
- [ ] Elapsed time per lane against Amendment 23 h (8.15 h and 7.73 h, a lower bound); a process the guard defers
  (Note 4 a, with 23 f's high estimate) is listed for "E11 OGC seed check S2" and nothing is read from it.

## 6. The end

- [ ] `E11_bundle_S1.zip`: every file under `gn11/`; per scene `gn5_meta_<scene>.json`, `gn5_results_<scene>.csv` and the
  log tail `gn_e11_<scene>_h0_log_tail.json`; no `.npz`, `.ply`, `.pt` or `.py`; no OGC file (the bundle guard).
- [ ] The summary (`gn5_summary_S1.json`) reports parts only, no reading.
- [ ] Ingest into the repository as data only (`kaggle/gn_e11/S1/`, through `gated_commit.py`), EOL-exact as the E7
  bundles; the call logs (`*_ogc_seed.json`) are in the work directory, not the bundle, so their check is the meta's
  `ogc_seed_checks` (bundled).
- [ ] If any process is deferred or deadline-cut: S2's notebook (`kaggle/gn_e11_bench_S2.ipynb`) attaches S1's output and
  runs only what is unsettled, at the same pin.
