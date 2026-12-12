# E11 S2's carry-over: the stub run behind Amendment 23 note 5 (records, 2026-12-11)

**Records of a completed check, kept as evidence** (HANDOFF's open item (b) of 2026-12-11; Dace's step 6, committed
2026-12-12). They are the records behind Amendment 23 note 5 (ii)'s confirmation (`e66e4411`): run on a stub of S1's
output, the cells of S2's notebook as committed for S1 (`9de115cd`, `PIN = 498c2fe2`) carried kitchen alone, so room
and drjohnson, which S1 never started, would never have run. The fix is `df95b065` (note 6, `fa37c9d9`, gives the
changed files' blobs), its dry run of the never-started case is `bench/gn/dryrun/dryrun_gn_e11.py --part s2n`, and S2
ran with it (FINDINGS section 36).

**Not a checker and not a gate test:** nothing imports or runs `stub4b.py`, no test covers it, and no run-path file
depends on it. It writes only into the scratch folder it is given.

- `stub4b.py`: extracts the pin's `kaggle/*.py`, `kaggle/*.json` and `bench/gn/*.py` (`git archive`, then Python's
  `tarfile`) into the scratch folder; writes a stub of S1's output as the dataset "E11 S1 bundle" mounts it (bonsai,
  counter, truck and playroom settled; kitchen with `j0_p0_o0` settled, `j0_p0_o1` deferred by the guard and
  `j0_p0_o2` deferred behind it; room and drjohnson with no file at all, as the 9.5 h start cutoff left them); then
  runs S2's notebook cells from `9de115cd` on it (step 2's restore, and step 5's carry-over part, up to the RAM line)
  and prints what S2 would restore and carry:
  `.venv/Scripts/python.exe audits/e11_s2_carry_20261211/stub4b.py <repo> <scratch folder>`
- `stub4b_output.txt`: its output as run on 2026-12-11 (scratch folder `F:\e11_s1_work\stub4b_run\`): five scenes
  restored, `CARRIED: [{'scene': 'kitchen', 'half': 0}]`, "never-started scenes not carried: ['room', 'drjohnson']",
  "4b CONFIRMED". The RAM it prints is this machine's: the stub ran locally, not on Kaggle.

Stored byte for byte (`audits/** -text`, `.gitattributes`).
