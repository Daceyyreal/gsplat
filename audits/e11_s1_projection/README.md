# E11 S2's projection: its script, its output and S1's times (records, 2026-12-11)

**Records kept as evidence** (Dace's step B, committed 2026-12-13). FINDINGS section 36's note on S1's mechanics
(2026-12-11) quotes S2's projection and cites its script by its path on this machine,
`F:\e11_s1_work\s2_projection.py`, a line left as written; section 36's dated note of 2026-12-13 says that the script is
here. Each file below is a byte-for-byte copy of its original.

| File | Original path | sha256 | Role |
|---|---|---|---|
| `s2_projection.py` | `F:\e11_s1_work\s2_projection.py` | `d6ffbfb83f003bbc95a01b8869697da091de64d16d7c80016303dbc47a1293a3` | S2's projected timeline, in series on GPU 0 (Amendment 23 note 5 iv), from S1's bundle with E6's, E7's and E10's records, against 9.5 h, 10.5 h, 11 h and the guard: the source of section 36's projection |
| `s2_projection.txt` | `F:\e11_s1_work\s2_projection.txt` | `e454c9fc8118a1e6bedb5a4b801194856b4767a7d80ac291dc5635b46f521c6a` | its output as run on 2026-12-11, on the extracted S1 bundle (`F:/e11_s1_work/e11_s1/S1/gn11`, the same bytes as `kaggle/gn_e11/S1/gn11/`) |
| `s1_times.py` | `F:\e11_s1_work\s1_times.py` | `c858a2f04e901fd59d91142679499f247e18e951f8e12f1b9064c4c91d5a91ed` | S1's measured times per scene and per process, from S1's bundle, and each process's ratio to 23 f's basis (E6's `j0_p0` block + E7's arm G row) |

Usage, as their docstrings give it: `python s2_projection.py <S1 gn11 dir> <repo>` and `python s1_times.py <gn11 dir>`.
Mechanics only: neither reads a row's value.

**Not checkers and not gate tests:** nothing imports or runs them, no test covers them, and no run-path file depends on
them. Stored byte for byte (`audits/** -text`, `.gitattributes`).
