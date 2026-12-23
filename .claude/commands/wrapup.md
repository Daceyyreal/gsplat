---
description: Flush session state to HANDOFF before /clear
disable-model-invocation: true
---
Before /clear in this repo (F:\gsplat, branch bench/gn-vq, push only to fork):
1. List everything this session did: commits (hash + one line), decisions made, findings, open items, and anything I said to remember. Compare with `kaggle/HANDOFF.md` and add whatever is missing as a dated entry at its end. Update "Status", "Next action" and "Open items".
2. If HANDOFF is already current, say so and change nothing.
3. If the live file now has more than three session entries, move the oldest, word for word, to the end of `kaggle/HANDOFF_ARCHIVE.md`, until three are left. Change nothing else in the archive.
4. If you changed anything: stage HANDOFF (and the archive), nothing else, and commit through `.venv/Scripts/python.exe kaggle/gated_commit.py <label> -F <message file>`. It runs the short gate.
5. Ask me whether a Kaggle session is running. Push to fork only on "no", fast-forward, after the ancestor check; otherwise hold and say so.
6. Report: local HEAD, fork head, anything unpushed, scratch dirs I should delete, then a 5-line cold-start summary (branch and heads; current phase and status; next action; open items; temporary rules that apply right now).
