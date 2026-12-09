# E11 S1 smoke checklist (DRAFT; kaggle/PREREG_GN.md Amendment 23 i, note 1 h)

For the session "E11 OGC seed check S1" (`kaggle/gn_e11_bench_S1.ipynb`). Each item is checked from the notebook's
printed output or the files it writes; the session is not started until Dace says so. Nothing here changes Amendment 23
or its note 1.

## 1. Before the run

- [ ] Note 2 records the pin (the last code commit of note 1's fixes), the identity list from `kaggle/e11_identity.py`
  at the pin, the wheel key's inputs (the `gsplat/` tree and `setup.py` blob at the pin), the notebooks' blob ids and the
  expected GPU (2x Tesla T4), per note 1 a-b.
- [ ] The notebook's `PIN` is note 2's pin, and the notebook is the builder's output at that pin
  (`kaggle/build_gn_e11_bench.py <pin>`; the gate's `test_build_gn_e11_bench_notebooks`). It is imported from the
  pushed commit that note 2 names.
- [ ] Kaggle settings: GPU T4 x2, Internet on; attached: "E5p OGC dissection pilot" (pinned, `wheels/`) and "E5p OGC
  source 49ccae72" (private).
- [ ] No other Kaggle session runs; nothing is pushed while this one runs.

## 2. The first minutes

- [ ] Step 1b, the OGC preflight: `first_ok` is the URL or the dataset, with HEAD `49ccae72` **and** tree `9feebced`
  (not `derived`: with `derived` the seed check fails by design, 23 c).
- [ ] Step 3 prints `gsplat commit:` with the pin, after the assertion `COMMIT.startswith(PIN)` passed (note 1 a).
- [ ] Step 5 prints both lanes and "lanes in parallel" (not "one scene at a time": the VM's RAM is at least Note 1's
  33,658,318,848 bytes); lane 0 starts `gn_e11_bonsai_h0` on GPU 0 and lane 1 `gn_e11_kitchen_h0` on GPU 1.
- [ ] The sampler started: `gn11/gn_e11_monitor_S1.csv` exists with its header and a first line (no "MONITOR NOT
  STARTED"); a line with an error is reported, not a stop (note 1 g).

## 3. After each process, per scene: `j0_p0_o0`, `j0_p0_o1` and `j0_p0_o2`

For process `j0_p0_o<v>`, with k its kept attempt (the meta's `final_attempt`, the attempt its rows name):
- [ ] `gn11_work/<scene>/j0_p0_o<v>_a<k>_fork.json` holds `"e11": true`, `"ogc_seed": <v>`, `"own_rows": []` and the
  fine-tuned rows `c3dgs_ft`, `ogc_gram_ft`, `ogc_gram_ft_g`.
- [ ] **The seed record:** the bundled call log `gn11/gn_e11_<scene>_j0_p0_o<v>_a<k>_ogc_seed.json` has at least one
  `gram_kmeans` call, every call's seed v and its `ogc_seed` v; the meta's last `ogc_seed_checks["j0_p0_o<v>"]` entry is
  ok, with attempt k and that log's name (note 1 d).
- [ ] The five rows `p0_o<v>_c3dgs`, `p0_o<v>_ogc_gram`, `p0_o<v>_c3dgs_ft`, `p0_o<v>_ogc_gram_ft`,
  `p0_o<v>_ogc_gram_ft_g` are ok, each once, with attempt k.
- [ ] **Arm G:** `p0_o<v>_ogc_gram_ft_g` is ok, its `arm` G, its `e7_record` with arm G and `frozen_changed` empty.

## 4. Evidence that the seed was bound (note 1 h)

- [ ] The call log, not a difference between rows, is the evidence (section 3's seed record, for o0, o1 and o2).
- [ ] The `c3dgs` rows are **not** required to be equal across the three processes (seeded C3DGS runs do not reproduce
  on the GPU, FINDINGS sections 15 and 33): report the spread of `c3dgs`'s and `c3dgs_ft`'s `PSNR_ii` across them, read
  nothing from it here.
- [ ] **Alarm:** if every row is identical across the three processes of a scene, stop and report (do not read any
  value).

## 5. Resources and time (as the lanes run)

- [ ] Per process: the C3DGS process's VRAM peak, `meta.runs["j0_p0_o<v>_a<k>"].wrapper.max_memory_reserved`, below
  15 GB, beside the steps' `cuda_peak.reserved`.
- [ ] Per lane: the host RSS (the steps' `host_rss.rss_peak_bytes`, the job and its children).
- [ ] The VM's available RAM never below 2 GB: the minimum of `vm_available_bytes` in `gn_e11_monitor_S1.csv` (note
  1 g); each GPU's `gpu_used_mib` there beside the per-process peaks (E7's peaks: 19.79 GB for the two largest scenes
  together, of 31.69 GB).
- [ ] Elapsed time per lane against Amendment 23 h (8.15 h and 7.73 h, a lower bound); a process the guard defers
  (Note 4 a, with 23 f's high estimate, no CPU ratio: note 1 e) is listed for "E11 OGC seed check S2" and nothing is
  read from it.

## 6. The end

- [ ] `E11_bundle_S1.zip`: every file under `gn11/`; per scene `gn5_meta_<scene>.json`, `gn5_results_<scene>.csv`, the
  log tail `gn_e11_<scene>_h0_log_tail.json` and the call logs `gn_e11_<scene>_j0_p0_o<v>_a<k>_ogc_seed.json` (every
  attempt); `gn_e11_monitor_S1.csv`; no `.npz`, `.ply`, `.pt` or `.py`; no OGC file (the bundle guard).
- [ ] The summary (`gn5_summary_S1.json`) reports parts only, no reading.
- [ ] Ingest into the repository as data only (`kaggle/gn_e11/S1/`, through `gated_commit.py`), EOL-exact as the E7
  bundles; at ingest the bundled call logs are the seed record (note 1 d).
- [ ] If any process is deferred or deadline-cut: section 7.

## 7. S2, only if S1 left a process unsettled (note 1 c)

- [ ] The private dataset **"E11 S1 bundle"** holds `E11_bundle_S1.zip` unchanged (its sha256 equal to the committed
  bundle's) and is attached to S2; S1's notebook output is not (it may not mount: Amendment 20 note 3).
- [ ] S2's notebook carries the same `PIN` as S1's (both built at the pin; note 1 a).
- [ ] Step 2 restores each carried scene's meta, results and call logs from "E11 S1 bundle"; step 5 runs only the
  carried scenes.
- [ ] A process S1 settled is neither checked again nor rerun: its attempts and its `ogc_seed_checks` in S2's meta are
  S1's; S2's processes write their own rows only, and no config has a second row (the job refuses one).
- [ ] S2's bundle carries S1's files for the carried scenes unchanged (checked at ingest against S1's committed copy,
  Amendment 20 note 6), with S2's own call logs and `gn_e11_monitor_S2.csv`.
