# The review of E11's committed output: post hoc quantities computed before declaration (records, 2026-12-20)

**Records of a completed review, kept as evidence** (FINDINGS' process note of 2026-12-21, `fd581bdc`; Dace's step 2,
committed 2026-12-22). They are the review of `kaggle/e11_analysis/e11_analysis.json` that Claude Code ran in a scratch
folder outside the repository on 2026-12-20, to check Dace's readings of it. The quantities of block B, of the six-scene
lines and of block C below were computed before any declaration, contrary to FINDINGS' rule that a post hoc analysis is
declared before it is computed: they are post hoc, enter no verdict, test of record or CLAIMS status, and the registered
readings (Amendment 23 e 5) stay primary.

**Not a checker and not a gate test:** nothing imports or runs `review.py`. `review_out.txt` is the record that
`bench/gn/test_gn.py` compares `bench/gn/e11_posthoc.py`'s output with, value by value.

**The input.** Git objects of commit `911980a6`, read with `git show`: `kaggle/e11_analysis/e11_analysis.json` (that
blob: 33,771 bytes, sha256 `6a16b89fcf35d8c6e3ed1df06cece3475eef73d40fb85bbb88fee954cfa2a1fa`), and, for block C and the
cross-checks, the scenes' `gn5_results_<scene>.csv` and `gn5_meta_<scene>.json` under `kaggle/gn_e11/S1/gn11/` and
`S2/gn11/`. The script also writes a copy of the JSON into its output folder; the copy is not committed, as the blob is.

- `review.py` (9,840 bytes, sha256 `bbd24268c82fbf11390f14efc675ca598b7649c10fdccecba64e8141c3d7ad13`): the script. It
  has the repository's path on this machine written in (`REPO = "F:/gsplat"`), takes the output folder as its argument
  and prints to stdout.
- `review_out.txt` (23,821 bytes, CRLF, sha256 `71cb1479e4075f502fc77a4174d949def44853a44b6d32599185de8aa23410ca`): its
  output, as run on 2026-12-20 at 21:26 with the repository's `.venv` (Python 3.13.14, scipy 1.17.1, numpy 2.2.5). A
  first run stopped at the scipy import (`python -I`) before printing any value, and its traceback was overwritten; this
  is the second run, complete.
  - **A:** the 24 registered readings, copied from the JSON, and the sums, shares and ratios behind Dace's readings.
  - **B:** per row, Bartlett's test, Cochran's C, Satterthwaite's df_eff and the 90% upper bound at df_eff, with and
    without kitchen; the registered readings re-marked at that bound; each leave-one-out case's own six-scene sigma_R,
    its bound at df 12 and the re-marks.
  - **C:** each scene's processes by session, the cross-checks (the per-scene variances recomputed from the bundles
    equal the JSON's, largest difference 0; `scipy.stats.bartlett` on the raw values), and kitchen's and bonsai's
    PSNR_ii per process.

**Print precision.** Floats are printed in full (`repr`), except: the shares (4 decimals), the per-scene ratios of R6 (2
decimals), and the numbers on the re-mark and six-scene lines (6 decimals). The six-scene sigma_R and its bound are
printed nowhere else, except kitchen's case, which block B's "no kitchen" line of `ogc_gram_ft` has in full. The lines
"meta sessions" are cut at 600 characters.

Stored byte for byte (`audits/** -text`, `.gitattributes`).
