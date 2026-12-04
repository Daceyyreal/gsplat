# E10 ingest audit records (2026-12-04)

**Records of the completed 2026-12-04 audit**, kept as evidence. The audit ran after E10's first ingest gate failed on
`bench/gn/check_s30.py`'s glob (`kaggle/gn_e[0-4]*` also matched `kaggle/gn_e10`) and before the fix was committed:
**the scripts ran before `5116ab8c`**, on `4568e333` with the fix in the working copy, uncommitted (`kaggle/HANDOFF.md`,
"E10 ingest and analysis (2026-12-04)", "The audit before the fix"). **These are not checkers and are not maintained:**
nothing imports or runs them, no test covers them, and the paths they name (two audit worktrees, since removed, and a
session scratchpad) are outside the repository.

- `E10_ingest_audit_table.md`: the 328-row static table, with the hooks' record of the run with E10's bundles staged
  (written by `audit_records/audit_table.py`).
- `audit_records/static_audit.py`, `static_audit.tsv`: the static scan of discovery calls and its rows.
- `audit_records/audit_run.py`: the 51 checker and generator runs, in worktree A (no `kaggle/gn_e10`) and B (the ingest
  staged). `audit_sitecustomize.py` holds the discovery hooks; `audit_run.py` put its folder on `PYTHONPATH`, where it ran
  as the `sitecustomize` module. It is stored under this name, so Python never imports it automatically.
- `audit_records/audit_compare.py`, `audit_compare_report.txt`: the comparison of A and B (0 differences).
- `audit_records/runs/summary_A.json`, `summary_B.json`, `hook_sites_B.json`: the runs' summaries and the merged hooks.
- `audit_records/import_closure.py`, `closure_e10.txt`, `closure_r33.txt`: the import closures at `7a72fded` and `1d7ec069`.
- `audit_records/trace_torch_listing.py`: the trace of the folder listing that `import torch` makes (torch's
  `importlib.metadata` lookup lists every `sys.path` folder by name).

Stored byte for byte (`audits/** -text`, `.gitattributes`): six of these files hold CRLF as they were written on Windows.
