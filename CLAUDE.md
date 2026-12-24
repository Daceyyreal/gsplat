# CLAUDE.md: gsplat fork, branch `bench/gn-vq`

This branch benchmarks vector quantization of the SH colour codebook in 3DGS compression: gsplat's `PngCompression`, and
OGC's Gram-metric VQ inside C3DGS. It holds the pre-registration, the Kaggle jobs, the results, their checkers and the
paper. It never goes upstream.

**Where the state is:** `kaggle/HANDOFF.md` has the current status, the next action, open items and the temporary rules;
read it before starting work. `kaggle/HANDOFF_ARCHIVE.md` is the full history: search it, don't read it through. Results
are in `kaggle/FINDINGS.md`, the pre-registration in `kaggle/PREREG_GN.md`, the claims in `paper/CLAIMS.md`.

## How to work

- Do what was asked. List other problems you notice at the end instead of fixing them.
- Run the tests for what you changed while working. The gate is the one full run; don't run the whole suite besides it.
- Work only on the branch the task names.

## Permanent rules, each with its reason

**The record**
- Commit notes, declarations and amendments alone, before their code and before any data they govern: the history has to
  show that the plan came first. Declare a post hoc analysis before computing it.
- Give an amendment its number only when it is committed into `kaggle/PREREG_GN.md`: another amendment can take
  a number that a draft carries.
- Take every number from a result file or an actual run, never from an estimate or memory, and label the numbers Dace
  reported: every number has to be traceable to its source.
- Treat a run's values as seen, not judged, until its bundles are committed and the declared analysis has run through a
  checker: otherwise the reading can shape the analysis.
- Confirm Dace's readings against the files before they go into any document: a reading can turn out wrong when it is
  checked.
- Never correct or shorten the archive, the audits or a bundle: they are evidence. Move each ingested bundle zip to
  `F:\bundles_archive\`, re-hash it there, record its sha256 in HANDOFF and FINDINGS, and never delete one.
- Never rewrite pushed history: documents and checkers cite its commit hashes. Ask before any destructive git operation.

**Wording**
- Never sum up runs 1-3 as "nothing found": runs 1 and 2 found no win, but run 3 found `lloyd_wopa_area` (FINDINGS
  section 4), which run 4 validated.
- Say "identical metrics and sizes", not "byte-identical", unless the files were hashed: equal numbers don't show equal
  bytes.
- Add a `paper/QUOTES.md` row before any external claim goes into the paper: check_tex checks the claim against it.

**OGC and upstream**
- Never commit, push or bundle an OGC file, and keep the Kaggle dataset "E5p OGC source 49ccae72" private: OGC's licence
  is noncommercial and this fork is public.
- Never quote the OGC author's email; paraphrase only: it is private correspondence.
- Propose no Gram-weighted VQ upstream to gsplat: same licence.
- Open no PR and post no comment unless Dace asks: they appear in public under Dace's name. The `gh` CLI is signed in and
  defaults to the upstream repository in this clone, so always pass `--repo`.

**Pushing**
- Push only to `fork`, never to `origin` (upstream). First ask Dace whether a Kaggle session is running, and hold the
  push if one is: the notebooks fetch this branch from the fork.
- Fast-forward only, after `git merge-base --is-ancestor fork/bench/gn-vq bench/gn-vq` against the fetched fork head.

## Committing

- Stage the change (nothing else may differ from HEAD), then
  `.venv/Scripts/python.exe kaggle/gated_commit.py <label> -F <message file>`. It is the only way to commit: it tests
  exactly what is staged and writes the result into the message. Raw `git commit` is denied. Run it from Git Bash: from
  PowerShell, `bash` is WSL's and the gate does not start.
- It picks the gate from the index: a change to only `kaggle/HANDOFF.md` or its archive gets the short gate, anything else
  the full one (7-9 minutes; run it in the background).
- If a gate fails, retry at most once per commit and log it in HANDOFF (test, time, scratch path). On a second failure, stop
  and report: a flake is not to be retried away.

## Local traps

- No NVIDIA GPU here: GPU work runs on Kaggle, started by Dace. Use the venv, `.venv/Scripts/python.exe` (CPU torch).
- C: is nearly full, so scratch goes to F:. A full gate adds up to about 2.9 GB of memory commit; check the free commit
  charge and C: first, since Windows grows its pagefile on C:.
- Never run a dry run and the pytest gate at the same time: together they raised MemoryError here
  (`kaggle/HANDOFF_ARCHIVE.md`, search "one at a time").
- Working copies may be CRLF: normalize line endings when matching text. Bundles and audits are stored byte for byte.
- Write scripts to files: Bash heredocs with nested quotes break. Set `PYTHONIOENCODING=utf-8` for console output.
- With pytest in a pipe, use `set -o pipefail`: its exit code decides, not the summary line.
- Notebooks are built: edit `kaggle/build_*.py`, never the `.ipynb`.
