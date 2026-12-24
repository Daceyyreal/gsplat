---
description: Cold start after /clear — read state, change nothing
---
After /clear in this repo:
1. Read `kaggle/HANDOFF.md`, all of it (the live state; CLAUDE.md holds the permanent rules). Don't read `kaggle/HANDOFF_ARCHIVE.md` through: search it when something you need is only there. Read FINDINGS/CLAIMS/PREREG only where HANDOFF points.
2. git status; git log --oneline -10; git log fork/bench/gn-vq..HEAD; git ls-remote fork bench/gn-vq. Do the local head and the fork head agree, with each other and with HANDOFF's latest entry?
3. Report briefly, so I can scan it: branch and heads (agree or not); phase and status; the next action as HANDOFF states it; open items; the temporary rules in HANDOFF that bear on the next action; and anything unexpected, such as low disk space or files that don't match HANDOFF.
4. Change nothing, run no gate, start no work. Wait for my instruction.
