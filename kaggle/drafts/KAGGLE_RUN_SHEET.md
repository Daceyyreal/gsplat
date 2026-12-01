# Kaggle run sheet: R33 S1, R33 S2, E10 S1, E10 S2 (for Dace; written 2026-12-01, R33 guards added the same day)

Read from the notebooks and builders as pushed on 2026-12-01 (`kaggle/drafts/build_r33_notebook.py`,
`kaggle/build_gn_e10_bench.py`, the four `.ipynb` files), not from memory. Run them in this order: R33 S1, check it,
R33 S2, then E10 S1, check it, E10 S2. **No push from the repository while any of them runs.**

## 0. Before any session: what must already exist on Kaggle

| Item | Used by | Required? | How the notebook finds it | How to check it exists |
|---|---|---|---|---|
| **The cached gsplat wheel**: any input holding a folder `wheels/33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5/` with one `gsplat-*.whl` in it | all four | optional (without it the wheel is built: about 73 min, 4,035 s in E7 S11) | **by folder, not by name**: R33 globs `/kaggle/input/**/wheels/<key>/gsplat-*.whl`; E10 walks `/kaggle/input` (6 levels) for every folder named `wheels` and merges them | **Simplest: attach the output of the notebook "E7 OGC FT-dissection S11"** (the version that ran 2026-11-03): Add Input → Your Work → Notebooks → that notebook. In its Output tab (or in the attached input's file browser) verify `wheels/33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5/gsplat-*.whl` is there (E7's notebooks write the wheel to `/kaggle/working/wheels/<key>/`). Its other folders (`gn7/`, E7's work files) are ignored by all four notebooks. A dataset made from it works the same (`kaggle/drafts/WHEEL_CACHE_CU130.md` suggested "gsplat wheel cu130 33734f89"); no such dataset's name is recorded in the repository |
| **"E5p OGC source 49ccae72"** (private; slug `e5p-ogc-source-49ccae72`, as E5 S2 mounted it under `/kaggle/input/datasets/<owner>/e5p-ogc-source-49ccae72/ogc-3dgs-49ccae72/ogc-3dgs`) | E10 only | required by E10's checklist (the job takes OGC's URL first, then this dataset, then `derived`) | `e4p_ogc.find_dataset` walks `/kaggle/input` (8 levels) for `ogc-3dgs*` folders with `.git` or `vq.py`, or the uploaded zip | Datasets → Your Work → "E5p OGC source 49ccae72" (private). E10's preflight prints `OGC PREFLIGHT dataset ok HEAD 49ccae72e75e... tree 9feebced57d1...` if it is attached and intact |
| Nothing else | | | Scene images and INRIA's checkpoints are **downloaded from the internet** in every session (below) | |

No earlier R33 or E10 output is needed for a first run. Fetched from the internet in every session (Internet must be
on): the fork (`https://github.com/Daceyyreal/gsplat.git`, branch `bench/gn-vq`, then the pin); INRIA's pretrained models
(`https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip`, only each scene's pinned
members, by range requests); MipNeRF360 images (`https://storage.googleapis.com/gresearch/refraw360/360_v2.zip`, and
`360_extra_scenes.zip` for flowers and treehill); Tanks and Temples and Deep Blending images
(`https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip`); C3DGS's source (built in the
session); pip packages; for E10, OGC's repository at `49ccae72` (the URL is tried first).

**Common to all four:** Settings → Accelerator **GPU T4 x2**, Internet **On**; the default (latest) environment. The
wheel key includes torch's version and the GPU's capability: if a session prints a key other than
`33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5`, Kaggle's image changed. That is not a fault in a first session, but
the second session of the same experiment must print the same key as the first (see each section). Run with **Save
Version → Save & Run All (Commit)**, so the output is kept; download the bundle zip from the version's Output tab.

---

## R33 S1 (counter, the smoke)

- **Notebook:** `kaggle/drafts/gn_r33_s1_counter.ipynb`
  (raw: `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/drafts/gn_r33_s1_counter.ipynb`;
  File → Import Notebook → URL).
- **Pin:** `1d7ec069` (cell 1 clones `bench/gn-vq`, checks out the pin and asserts `HEAD` starts with it). On the fork:
  yes (an ancestor of the fork head `6608ab49`, checked 2026-12-01).
- **Kaggle title:** **"R33 training-view ratio S1"** (as HANDOFF's ninth-session entry names it; the notebook's own
  heading is "R33 S1 (counter, smoke)").
- **Settings:** GPU T4 x2, Internet On. The notebook asserts only the pin and that C3DGS's build is ok
  (`assert build["ok"]`); it runs one scene on GPU 0 (`PARALLEL = False`).
- **Guards (notebooks rebuilt 2026-12-01 at the same pin; notebook-only changes):** the bundle zip is rewritten after
  every scene (passed or failed; a failed download now fails only its scene), so the latest `r33_s1_bundle.zip` always
  holds every finished scene; no scene starts if elapsed + 0.9 h (its high estimate, Amendment 21 l) + 15 min for the
  zip would pass 11 h, and each such scene prints `DEFERRED <scene>` (recorded in `r33/session_s1.json`; nothing runs a
  third session).
- **Inputs to attach:** the wheel (optional). Nothing else: no OGC dataset (R33 uses this project's derived
  code), no earlier output.
- **Expected runtime:** counter 0.5-0.9 h (Amendment 21 l) + setup (C3DGS build 10-15 min; the wheel restored in
  seconds, or about 73 min to build): **about 0.8-1.2 h, or 2-2.4 h with a wheel build.** Far under 12 h.
- **Outputs (`/kaggle/working/`):** `r33/setup.json`, `r33/session_s1.json`, `r33/log_counter.txt`,
  `r33/counter/r33_counter.json`, `wheels/<key>/` (the wheel, also if built), and **`r33_s1_bundle.zip`** (a zip of
  `r33/`, rewritten after the scene and once more at the end).
- **S1's wheel key, for S2:** `r33/setup.json` → `"wheel_key"`, also printed as the line `wheel key <key> restored|built`
  at the end of the setup cell. **Keep it: S2 needs it pasted in.**
- **Paste back:** the line `wheel key <key> restored|built`; the line `counter gpu 0 exit <code>`; the last printed line
  `r33_counter.json <ratio>`; and the zip itself (put it on F: for the ingest). If you can, the whole notebook log.
- **Dataset to create from the output:** **"R33 S1 bundle"** (from `r33_s1_bundle.zip`). Not attached to S2.
- **Check before S2:** `kaggle/drafts/R33_SMOKE_CHECKLIST.md` (mechanics only: guards, no test camera, 210 training
  views and fold sizes 53/53/52/52, memory, the projection for the nine, values finite).
- **If it fails partway:** there is no resume. A failed download fails the scene (`counter gpu 0 exit prepare failed`,
  the traceback in `log_counter.txt`); the zip is still rewritten. Read nothing from a run that did not print
  `counter: finished`. A fix in the code means commit, re-pin, and counter runs in S2 under the new pin (Amendment 21 j;
  S2's notebook would then be rebuilt at the new pin with counter in it: ask first). A notebook-only retry (the same
  pin, a fetch retry) is not a code change.

## R33 S2 (the other nine)

- **Notebook:** `kaggle/drafts/gn_r33_s2_nine.ipynb`
  (raw: `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/drafts/gn_r33_s2_nine.ipynb`).
- **Pin:** `1d7ec069`, as S1 (on the fork: yes). The scene list is the only difference from S1's notebook.
- **Kaggle title:** **"R33 training-view ratio S2"** (heading "R33 S2 (the other nine)").
- **Settings and inputs:** as S1: GPU T4 x2, Internet On, the wheel. S1's bundle is not attached.
- **THE CELL TO EDIT (the first code cell):** `EXPECTED_WHEEL_KEY = ""` → paste S1's key between the quotes, e.g.
  `EXPECTED_WHEEL_KEY = "33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5"` (copy it from S1's `r33/setup.json`
  `"wheel_key"` or its printed `wheel key ...` line). Left empty, the notebook stops in that cell with
  `EXPECTED_WHEEL_KEY is empty: paste session 1's wheel key ...`, before any setup.
- **What it does with the key:** after setup, if this session's key differs from the pasted one, or C3DGS's checkout is
  not the pinned C3DGS commit, it prints `WHEEL/BUILD CHANGED: counter re-runs (Amendment 21 j): <reasons>` and puts
  **counter first**, so ten scenes run (Amendment 21 j: then S2's counter is the one that counts). S2 does not read S1's
  full C3DGS build record (that would need S1's bundle attached); it compares the C3DGS commit its own build checked
  out with the commit the pin fixes, and torch's version and CUDA build are in the key. It prints
  `scenes, in run order: [...]` either way.
- **Run order:** treehill, flowers, drjohnson, playroom, truck, kitchen, room, bonsai, train (counter first if the line
  above fired), one at a time on GPU 0.
- **Expected runtime:** about 0.5-0.9 h per scene (Amendment 21 l), **about 4.5-8.1 h for the nine** + setup:
  **about 4.8-8.4 h with the cached wheel; up to about 9.6 h if the wheel is built** (counter adds 0.5-0.9 h if it
  re-runs). **The guard** (as S1): no scene starts after elapsed + 0.9 h + 15 min would pass 11 h; each one skipped prints
  `DEFERRED <scene>` and is listed in `r33/session_s2.json` `"deferred"`; the zip is rewritten after every scene, so a
  stop at 12 h still leaves every finished scene in the latest zip. A deferred scene is reported, not run: a third
  session would be a departure from Amendment 21 and needs a dated note first. Attach the wheel; do not start S2 if
  S1's projection (checklist section 5) does not fit with an hour to spare.
- **Outputs:** `r33/setup.json`, `r33/session_s2.json`, `r33/log_<scene>.txt` and `r33/<scene>/r33_<scene>.json` for
  each scene run, and **`r33_s2_bundle.zip`** (rewritten after each scene).
- **Paste back:** the `wheel key ...` line; the `WHEEL/BUILD CHANGED ...` line if any; the `scenes, in run order` line;
  each `<scene> gpu 0 exit <code>` line; any `DEFERRED ...` lines; the closing `r33_<scene>.json <ratio>` lines; the zip.
- **Dataset to create:** **"R33 S2 bundle"**.
- **If it fails partway:** no resume and no skip of finished scenes: a scene whose job exits non-zero, or whose download
  fails, is logged and the next one starts; the zip is rewritten after each. The scenes that finished are usable as
  data; re-running the rest needs a notebook with only those scenes, which is a change to the declared session plan:
  ask first. R33's values are not judged before both sessions are in (Amendment 21 h: computed after the bundles are
  committed).

---

## E10 S1 (drjohnson, playroom, truck; drjohnson is the smoke scene)

- **Notebook:** `kaggle/gn_e10_bench_S1.ipynb`
  (raw: `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e10_bench_S1.ipynb`).
- **Pin:** `7a72fded` (step 3 fetches `bench/gn-vq`, checks out the pin and asserts it; on the fork: yes).
- **Kaggle title:** **"E10 S1"** (the notebook's first cell says so).
- **Settings:** GPU T4 x2, Internet On. The notebook raises if `kaggle/e10_sessions.json` is missing at the pin or names
  a non-gate scene; it runs the lane one scene at a time (one lane; with less than 33.66 GB of RAM it is sequential
  anyway).
- **Inputs to attach:** the wheel (the "E7 OGC FT-dissection S11" output, or a dataset made from it; optional, strongly advised) and **"E5p OGC source 49ccae72"**. Nothing else
  on a first run.
- **Expected runtime:** Amendment 22 h: 37-96 min per scene; the three largest scenes here: **about 1.9-4.8 h** + setup
  (C3DGS build 10-15 min; the wheel restored, or about 73 min to build). Guards: no new scene starts after **9.5 h**
  (`START_CUTOFF_S`), no new C3DGS run after **11.5 h** less a reserve (`DEADLINE_S`), and the job's deadline guard
  defers a process whose high estimate does not fit (deferred processes are carried over, below).
- **Outputs (`/kaggle/working/`):** `gn10/` (bundled: `gn5_env_S1.json`, `gn5_attempt.json`, `gn5_ogc_preflight.json`,
  per scene `gn5_meta_<scene>.json`, `gn5_results_<scene>.csv`, `gn10_r40_<scene>.json`, `gn_e10_<scene>_log_tail.json`,
  `gn5_summary_S1.json`, `timings_S1.json`); `gn10_work/` (models, `.npz` files, the full job logs, R40's working
  record: **not bundled**); `e10_inria/`; `wheels/`; and **`E10_bundle_S1.zip`** (arcname `gn10/`).
- **Paste back:** the `OGC PREFLIGHT ...` lines (one per source, and `the chain will use: ...`); `gsplat commit: ...`;
  the `[drjohnson] ...` lines, above all the four `R40 ...` lines; step 6's summary (`== <scene>: ...` blocks); the
  `exit codes:` line; the `E10_bundle_S1.zip: [...]` line; and the zip.
- **Dataset to create:** **"E10 S1 bundle"** (from `E10_bundle_S1.zip`).
- **Check before S2:** `kaggle/drafts/E10_SMOKE_CHECKLIST.md` on drjohnson (setup, the 24-row job and its 8 sanity
  values, R40 on the GPU, memory, the timing projection, the bundle).
- **If it fails partway (resume rules):**
  - A job that crashes does not stop the others; the bundle is still written, and the notebook raises only at the end
    (`E10 job failed: ...`).
  - **Resume** = run the same notebook again (`SESSION = "S1"`, `ATTEMPT = 1`, the same pin) with "E10 S1 bundle"
    attached as well: step 2 restores each scene's meta and results from attached E10 outputs of attempt 1 (the copy
    with the most settled processes); settled processes are not re-run, unsettled ones are. `ATTEMPT = 2` only after a
    dated bug-fix note.
  - **Carry-over** (Note 4): a scene of S1 left with an unsettled process (a deadline cut, the start cutoff) runs in
    **S2, after S2's own lane**, if "E10 S1 bundle" is attached to S2.
  - **A known gap (accepted by Dace 2026-12-01; no code change):** R40 reads a record that each scene's j = 0, seed 0
    process writes into `gn10_work/`, which the bundle does not hold. If a session ends after that process settled but
    before the scene's R40 ran, a resume from the bundle settles the scene without R40. **If any scene ends with
    `"r40": {"ok": false, "reason": "no record"}` in its `gn5_meta_<scene>.json` (the log says `R40` skipped: "no R40
    record"), report it: a dated note will decide.** Do not try to fix it on Kaggle.
  - **Not to read:** E10 gives no verdict per session; R39's contrasts and R40's drop rules are computed locally over
    both sessions' committed bundles. The per-scene P values and R40's g printed here are seen, not judged.
  - A code fix (a re-pin) means S1 runs again under the new pin (checklist section 7).

## E10 S2 (kitchen, room, bonsai, counter)

- **Notebook:** `kaggle/gn_e10_bench_S2.ipynb`
  (raw: `https://raw.githubusercontent.com/Daceyyreal/gsplat/bench/gn-vq/kaggle/gn_e10_bench_S2.ipynb`).
- **Pin:** `7a72fded` (on the fork: yes); only the session and its scene list differ from S1's notebook.
- **Kaggle title:** **"E10 S2"**.
- **Settings and inputs:** GPU T4 x2, Internet On; the wheel (as S1); "E5p OGC source 49ccae72"; **plus "E10 S1 bundle"
  only if S1 left a scene unsettled** (its carry-over runs after S2's lane).
- **Expected runtime:** 37-96 min per scene x 4: **about 2.5-6.4 h** + setup, plus any carried scene. The smoke
  checklist's projection (section 5) is the better number once S1 has run: setup + 3.53 x drjohnson's job time, which
  must stay under 11 h.
- **Wheel key and C3DGS build:** must equal S1's (`gn5_env_S1.json`, the `c3dgs_build` record). If either differs, S1's
  scenes re-run under the same rule as a code change: stop and ask before S2.
- **Outputs:** as S1 with `S2`: `gn10/` files for its scenes, `gn5_env_S2.json`, `gn5_summary_S2.json`, and
  **`E10_bundle_S2.zip`**.
- **Paste back:** as S1 (preflight lines, `gsplat commit`, the `[<scene>] ...` lines with the R40 lines, the summary, the
  exit codes, the bundle line) and the zip.
- **Dataset to create:** **"E10 S2 bundle"**.
- **If it fails partway:** as S1: a resume is the same notebook again with "E10 S2 bundle" (and "E10 S1 bundle" if
  carried scenes are involved) attached; a scene left unsettled after S2 has no later session in the plan: report it
  rather than starting a third session (a third session is a departure from Amendment 22 h and needs a dated note).
  The R40 "no record" rule of S1 applies here too: report it.

---

## After each session

Give the zip (put it on F:) and the pasted lines to the next Claude session for the ingest: data only, through
`kaggle/gated_commit.py`, EOL-exact (each committed blob byte-identical to its zip entry), under `kaggle/gn_r33/S1/`,
`kaggle/gn_r33/S2/`, `kaggle/gn_e10/S1/`, `kaggle/gn_e10/S2/`. Pushes resume only after you report R33 S1 and S2 (and
E10's sessions, if running) finished.
