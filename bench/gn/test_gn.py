# Parts of this file are derived from moholo-founder/ogc-3dgs at commit 49ccae72e75eec9877354ed72074827531f7fd79
# (``vq.py``), which is licensed under the PolyForm Noncommercial License 1.0.0: <https://polyformproject.org/licenses/noncommercial/1.0.0>.
# Those parts are distributed under those terms, for noncommercial research only (see NOTICE); the rest of this file
# is under the repository's licence. Those parts are:
#   - the ``gram_kmeans`` signature in ``_FAKE_OGC_VQ`` (``vq.py:17``);
#   - the metric matrices in ``test_e5_ogc_metric_modes_are_their_whole_algorithm`` (``vq.py:26-29``).
#
# Required Notice: Copyright (c) 2026 Krzysztof Pietroszek
# Required Notice: Licensee: Moholo Inc. Commercial licences: founders@moholo.co
"""CPU tests for bench/gn (E0). The CUDA checks run in the notebook's smoke-test cell.

    python -m pytest bench/gn/test_gn.py -q
"""

import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root, for gsplat
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle"))  # the jobs
import batched as bl  # noqa: E402
import diagnostics as gd  # noqa: E402
import g0  # noqa: E402
import g1  # noqa: E402
import gn_metric as gm  # noqa: E402
import gn_vq as vq  # noqa: E402
from handoff_files import handoff_text  # noqa: E402
import sh_basis as sb  # noqa: E402
import toy_render as tr  # noqa: E402


def _classic_3dgs(dirs, coeffs):
    """The usual 3DGS SH_C0..SH_C3 formulas (an independent writing of the same basis)."""
    C0 = 0.28209479177387814
    C1 = 0.4886025119029199
    C2 = [
        1.0925484305920792,
        -1.0925484305920792,
        0.31539156525252005,
        -1.0925484305920792,
        0.5462742152960396,
    ]
    C3 = [
        -0.5900435899266435,
        2.890611442640554,
        -0.4570457994644658,
        0.3731763325901154,
        -0.4570457994644658,
        1.445305721320277,
        -0.5900435899266435,
    ]
    d = torch.nn.functional.normalize(dirs, dim=-1)
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    c = coeffs
    r = C0 * c[:, 0] - C1 * y * c[:, 1] + C1 * z * c[:, 2] - C1 * x * c[:, 3]
    r = (
        r
        + C2[0] * xy * c[:, 4]
        + C2[1] * yz * c[:, 5]
        + C2[2] * (2 * zz - xx - yy) * c[:, 6]
    )
    r = r + C2[3] * xz * c[:, 7] + C2[4] * (xx - yy) * c[:, 8]
    r = r + C3[0] * y * (3 * xx - yy) * c[:, 9] + C3[1] * xy * z * c[:, 10]
    r = (
        r
        + C3[2] * y * (4 * zz - xx - yy) * c[:, 11]
        + C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * c[:, 12]
    )
    r = r + C3[4] * x * (4 * zz - xx - yy) * c[:, 13] + C3[5] * z * (xx - yy) * c[:, 14]
    r = r + C3[6] * x * (xx - 3 * yy) * c[:, 15]
    return r


# ---------------------------------------------------------------------------- SH basis


def test_sh_basis_matches_gsplat_reference():
    r = sb.reference_check(n=20000, seed=1)
    assert r["pass"], r


def test_sh_basis_matches_classic_3dgs_formulas():
    g = torch.Generator().manual_seed(2)
    dirs = torch.randn(5000, 3, generator=g, dtype=torch.float64)
    coeffs = torch.randn(5000, 16, 3, generator=g, dtype=torch.float64)
    assert torch.allclose(
        sb.eval_sh(coeffs, dirs), _classic_3dgs(dirs, coeffs), atol=1e-10
    )


def test_sh_lower_degrees_are_prefixes():
    dirs = torch.randn(100, 3, dtype=torch.float64)
    full = sb.sh_basis(dirs, 3)
    for deg in range(3):
        assert torch.equal(sb.sh_basis(dirs, deg), full[:, : (deg + 1) ** 2])
    assert torch.equal(sb.shn_basis(dirs), full[:, 1:])


def test_camera_positions_match_inverse():
    q, _ = torch.linalg.qr(torch.randn(4, 3, 3, dtype=torch.float64))
    vm = torch.eye(4, dtype=torch.float64).repeat(4, 1, 1)
    vm[:, :3, :3] = q
    vm[:, :3, 3] = torch.randn(4, 3, dtype=torch.float64)
    assert torch.allclose(
        sb.camera_positions(vm), torch.linalg.inv(vm)[:, :3, 3], atol=1e-12
    )


# ------------------------------------------------------------------------ packing, GN


def test_pack_unpack_trace_frobenius():
    a = torch.randn(7, 15, 15, dtype=torch.float64)
    a = a + a.transpose(1, 2)
    b = torch.randn(7, 15, 15, dtype=torch.float64)
    b = b + b.transpose(1, 2)
    assert torch.equal(gm.unpack(gm.pack(a)), a)
    assert torch.allclose(
        gm.trace_packed(gm.pack(a)), torch.diagonal(a, dim1=1, dim2=2).sum(-1)
    )
    w = gm.frobenius_weights("cpu", torch.float64)
    assert torch.allclose((w * gm.pack(a) * gm.pack(b)).sum(-1), (a * b).sum((1, 2)))
    y = torch.randn(5, 15, dtype=torch.float64)
    assert torch.allclose(gm.unpack(gm.pack_outer(y)), y[:, :, None] * y[:, None, :])


def test_accumulator_matches_explicit_sum():
    torch.manual_seed(0)
    n, views = 50, 4
    means = torch.randn(n, 3)
    coeffs = torch.randn(n, 16, 3) * 0.3
    acc = gm.GNAccumulator(n, "cpu", chunk=7)
    M_ref = torch.zeros(n, 15, 15, dtype=torch.float64)
    F_ref = torch.zeros(n, dtype=torch.float64)
    c3_ref = torch.zeros(n, 15, dtype=torch.float64)
    neg = tot = 0
    for v in range(views):
        s, f = torch.rand(n), torch.randn(n)
        vis = torch.rand(n) > 0.3
        campos = torch.randn(3) * 5
        acc.add_view(s, f, vis, means, campos, coeffs, n_pixels=100)
        for i in range(n):
            if not vis[i]:
                continue
            basis = sb.sh_basis((means[i] - campos)[None].double(), 3)[0]
            y = basis[1:]
            M_ref[i] += float(s[i]) * torch.outer(y, y)
            F_ref[i] += float(f[i])
            c3_ref[i] += (float(f[i]) * y).abs()
            col = (basis[:, None] * coeffs[i].double()).sum(0) + 0.5
            neg += int((col < 0).sum())
            tot += 3
    res = acc.result()
    assert torch.allclose(gm.unpack(res["M_packed"].double()), M_ref, atol=1e-5)
    assert torch.allclose(res["F"], F_ref, atol=1e-5)
    assert torch.allclose(res["c3dgs"].double(), (c3_ref / views).amax(-1), atol=1e-5)
    assert res["clamp_neg"] == neg and res["clamp_total"] == tot
    assert res["total_pixels"] == views * 100 and res["n_views"] == views


# ------------------------------------------------------------- chunked batched linalg


def _psd_batch(n=1000, rank_mod=7, dtype=torch.float64):
    """PSD 15x15 matrices including zero (rank 0) and rank-deficient ones; ``n`` is not a multiple
    of the max batches the tests use."""
    g = torch.Generator().manual_seed(3)
    a = torch.randn(n, 15, 6, generator=g, dtype=dtype)
    rank = torch.arange(n) % rank_mod
    a = a * (torch.arange(6)[None, None, :] < rank[:, None, None])
    return a @ a.transpose(1, 2)


def test_batched_linalg_equals_the_unchunked_call():
    m = _psd_batch()
    n = m.shape[0]
    spd = m + 1e-3 * torch.eye(15, dtype=torch.float64)  # solvable even where m is zero
    rhs = torch.randn(n, 15, 3, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    assert n % 7 and n % 128 and n % 997  # the batch never divides the problem evenly

    def same(a, b):
        # not bitwise: LAPACK's eigenvalues of a near-singular matrix move by ~1e-15 with the
        # batch's internal blocking, so the results agree to precision, not to the last bit
        return torch.allclose(a, b, rtol=1e-12, atol=1e-12)

    for max_batch in (1, 7, 128, 997, 10_000):
        chunked = bl.batched_linalg(torch.linalg.eigvalsh, m, max_batch=max_batch, log=None)
        assert same(chunked, torch.linalg.eigvalsh(m)), max_batch
        got = bl.batched_linalg(torch.linalg.solve, spd, rhs, max_batch=max_batch, log=None)
        assert same(got, torch.linalg.solve(spd, rhs)), max_batch
    for op in (torch.linalg.cholesky, torch.linalg.inv, torch.linalg.eigvalsh):
        assert same(bl.batched_linalg(op, spd, max_batch=97, log=None), op(spd)), op
    # a struct-sequence return type survives chunking, fields and all
    ref = torch.linalg.inv_ex(spd)
    got = bl.batched_linalg(torch.linalg.inv_ex, spd, max_batch=97, log=None)
    assert type(got) is type(ref) and same(got.inverse, ref.inverse)
    assert torch.equal(got.info, ref.info)
    # keyword arguments reach every chunk
    assert same(
        bl.batched_linalg(torch.linalg.cholesky, spd, max_batch=97, upper=True, log=None),
        torch.linalg.cholesky(spd, upper=True),
    )


def test_batched_linalg_halves_the_batch_on_a_backend_error():
    x = torch.arange(30.0).reshape(30, 1)
    calls = []

    def flaky(t):  # a backend that refuses batches above 4, as cuSOLVER refused 65,536
        calls.append(t.shape[0])
        if t.shape[0] > 4:
            raise RuntimeError(
                "cusolver error: CUSOLVER_STATUS_INVALID_VALUE, when calling "
                "`cusolverDnXsyevBatched_bufferSize(...)`"
            )
        return t * 2

    before = len(bl.linalg_fallbacks())
    out = bl.batched_linalg(flaky, x, max_batch=16, log=None)
    assert torch.equal(out, x * 2)
    assert [c for c in calls if c > 4] == [16, 8]  # 16 -> 8 -> 4, then it stays at 4
    assert sum(c for c in calls if c <= 4) == 30
    fell = bl.linalg_fallbacks()[before:]
    assert [f["batch"] for f in fell] == [16, 8]
    assert fell[-1]["retry_batch"] == 4 and "cusolver" in fell[-1]["error"].lower()
    assert fell[-1]["op"] == "flaky"

    def broken(t):  # anything else is a real failure, raised as it is
        raise RuntimeError("linalg.eigh: (Batch element 3): The algorithm failed to converge")

    with pytest.raises(RuntimeError, match="failed to converge"):
        bl.batched_linalg(broken, x, max_batch=16, log=None)


def test_batched_linalg_remembers_the_batch_that_worked():
    """E0 rediscovered the same reduction on every chunk; now the working batch is reused."""
    bl.reset_linalg_state()
    try:
        x = torch.arange(24.0).reshape(24, 1)
        calls = []

        def flaky(t):
            calls.append(t.shape[0])
            if t.shape[0] > 4:
                raise RuntimeError("cusolver error: CUSOLVER_STATUS_INVALID_VALUE")
            return t * 2

        bl.batched_linalg(flaky, x, max_batch=16, log=None)
        assert [c for c in calls if c > 4] == [16, 8]
        assert bl.linalg_working_batches()["flaky"] == 4
        calls.clear()
        bl.batched_linalg(flaky, x, log=None)  # no max_batch: starts at what worked
        assert calls == [4, 4, 4, 4, 4, 4]
        # the eigendecomposition starts at the batch E0 found on a T4; other ops at the default
        assert bl.OP_MAX_BATCH["linalg_eigvalsh"] == 8192
        assert bl.op_max_batch("linalg_eigvalsh") == 8192
        assert bl.op_max_batch("linalg_solve") == bl.LINALG_MAX_BATCH
    finally:
        bl.reset_linalg_state()


def test_batched_linalg_argument_checks():
    m = _psd_batch(n=10)
    with pytest.raises(ValueError, match="at least one"):
        bl.batched_linalg(torch.linalg.eigvalsh)
    with pytest.raises(ValueError, match="batch sizes differ"):
        bl.batched_linalg(torch.linalg.solve, m, m[:5], log=None)
    empty = m[:0]
    assert bl.batched_linalg(torch.linalg.eigvalsh, empty, log=None).shape == (0, 15)
    assert bl.LINALG_MAX_BATCH <= 65535  # below the batch cuSOLVER refused


def test_finite_report():
    m = _psd_batch(n=20).clone()
    r = bl.finite_report(m, "M")
    assert r["finite"] and r["n_nonfinite_rows"] == 0 and r["name"] == "M"
    assert r["n_rows"] == 20 and r["n_nan_entries"] == 0 and r["n_inf_entries"] == 0
    m[3, 0, 0] = float("nan")
    m[7, 2, 1] = float("inf")
    m[7, 1, 2] = float("-inf")
    r = bl.finite_report(m)
    assert not r["finite"] and r["n_nonfinite_rows"] == 2
    assert r["n_nan_entries"] == 1 and r["n_inf_entries"] == 2
    assert r["n_nonfinite_entries"] == 3 and r["first_nonfinite_rows"] == [3, 7]
    flat = bl.finite_report(torch.tensor([1.0, float("nan")]))
    assert not flat["finite"] and flat["n_nonfinite_rows"] == 1


def test_routed_call_sites_go_through_the_helper(monkeypatch):
    """The two batched linalg calls that run at 65,536 on Kaggle: the spectrum and the refines."""
    seen = []
    real = bl.batched_linalg

    def spy(op, *tensors, **kwargs):
        seen.append((getattr(op, "__name__", str(op)), tensors[0].shape[0]))
        return real(op, *tensors, **kwargs)

    monkeypatch.setattr(bl, "batched_linalg", spy)
    M = gm.pack(_psd_batch(n=300).float())
    gd.eigen_stats(M, chunk=128)
    assert seen == [  # torch names its ops linalg_<op>
        ("linalg_eigvalsh", 128),
        ("linalg_eigvalsh", 128),
        ("linalg_eigvalsh", 44),
    ], seen
    seen.clear()
    x, _, C = _problem(n=300, k=20, seed=9)
    labels = torch.cdist(x, C).argmin(dim=1)
    gd.update_centroids(x, labels, M, C, "prox")
    assert [s[0] for s in seen] == ["linalg_solve"] and seen[0][1] <= 20, seen
    # routing the GN pass's own (batch 1) inverse changed no value, so the GN cache stays valid
    monkeypatch.undo()
    c2w = torch.eye(4, dtype=torch.float64)
    c2w[:3, 3] = torch.tensor([0.3, -0.2, 1.5], dtype=torch.float64)
    assert torch.equal(
        gm.viewmat_of(c2w), torch.linalg.inv_ex(c2w.reshape(1, 4, 4)).inverse
    )
    assert gm.CACHE_VERSION == 1  # M is computed exactly as before


def test_toy_exactness_on_cpu_renderer():
    logged = []
    r = gm.toy_exactness(
        render=tr.render_bruteforce, device="cpu", seed=0, log=logged.append
    )
    assert r["pass"], r
    assert r["n_probes"] == 64 and r["n_splats"] == 256
    assert r["scene_fixture"] == "toy_scene_seed0"
    assert r["scene_sha256"] == gm.TOY_SCENE_SHA256
    assert (
        r["overlap_fraction"] > 0.5
    )  # the toy blends splats, it is not a set of isolated blobs
    # report-only noise diagnostic (Amendment 4), logged before the check is judged
    nd = r["noise_diagnostic"]
    assert nd["report_only"] and nd["n_probes"] == 64 and nd["tol_rel"] == 0.05
    assert 0 < nd["sigma_rel"] < 1 and 0 <= nd["false_fail_probability_normal"] <= 1
    assert nd["false_fail_probability_normal"] == gm.false_fail_probability(
        nd["sigma_rel"], 0.05
    )
    assert len(logged) == 1 and "report only" in logged[0]


def test_hutchinson_rel_std_matches_monte_carlo():
    """sigma_rel of Amendment 4 against the spread of simulated probe estimates of S = sum w^2."""
    g = torch.Generator().manual_seed(11)
    views = []
    for _ in range(2):
        w = torch.rand(40, 6, generator=g, dtype=torch.float64)  # [pixels, splats]
        views.append(w * (torch.rand(40, 6, generator=g) < 0.5))  # partial overlap
    n_probes = 4
    sigma = gm.hutchinson_rel_std(views, n_probes)
    total = sum(float(w.pow(2).sum()) for w in views)
    n_draws = 40000
    est = torch.zeros(n_draws, dtype=torch.float64)
    for w in views:
        r = torch.randint(0, 2, (n_draws, n_probes, w.shape[0]), generator=g).double()
        proj = torch.einsum("tcp,pi->tci", r * 2 - 1, w)  # sum_p w_pi r_p, per probe
        est += proj.pow(2).sum(dim=2).mean(dim=1)
    assert abs(float(est.mean()) / total - 1) < 0.01  # unbiased
    mc = float(est.std()) / total
    assert abs(mc / sigma - 1) < 0.03, (mc, sigma)
    # a single view equals the formula written out for it
    w = views[0]
    gram = w.t() @ w
    direct = math.sqrt(
        2 * (float(gram.pow(2).sum()) - float(w.pow(2).sum(1).pow(2).sum())) / n_probes
    ) / float(w.pow(2).sum())
    assert abs(gm.hutchinson_rel_std([w], n_probes) - direct) < 1e-15


def test_false_fail_probability():
    assert gm.false_fail_probability(0.0) == 0.0
    assert abs(gm.false_fail_probability(0.05 / 1.959963984540054) - 0.05) < 1e-9
    assert gm.false_fail_probability(0.01) < gm.false_fail_probability(0.02) < 1


def test_fixtures_match_pinned_hashes_and_a_fresh_cpu_draw():
    """Provenance (Amendment 4): bitwise when the fixture's CPU capability and torch version match
    this machine, otherwise within 1e-5 with the difference reported."""
    for name, pinned, fresh in (
        (gm.TOY_SCENE_FIXTURE, gm.TOY_SCENE_SHA256, gm.toy_scene(256, 0, "cpu")),
        (gd.E2E_SCENE_FIXTURE, gd.E2E_SCENE_SHA256, gd.e2e_fixture_tensors(0)),
    ):
        fx, meta = gm.load_fixture(name, pinned)
        assert meta["sha256"] == pinned and gm.tensors_sha256(fx) == pinned
        assert all(meta[k] for k in ("cpu_capability", "torch_version", "platform"))
        assert {k: list(v.shape) for k, v in fx.items()} == meta["shapes"]
        prov = gm.fixture_provenance(fx, fresh, meta)
        if prov["mode"] == "tolerance":
            warnings.warn(
                f"{name}: drawn under {prov['fixture_cpu_capability']} / torch "
                f"{prov['fixture_torch_version']}, this machine is {prov['cpu_capability']} / "
                f"torch {prov['torch_version']}: compared within {prov['tol_abs']} (max abs "
                f"difference {prov['max_abs_diff']:.3g}), not bitwise"
            )
        assert prov["ok"], prov
    _, toy_meta = gm.load_fixture(gm.TOY_SCENE_FIXTURE, gm.TOY_SCENE_SHA256)
    assert toy_meta["rederived_from_commit"] == "c69ba388"  # toy_noise.py / .json
    assert toy_meta["rederived_sha256"] == gm.TOY_SCENE_SHA256


def test_fixture_provenance_modes():
    fx, meta = gm.load_fixture(gm.TOY_SCENE_FIXTURE, gm.TOY_SCENE_SHA256)
    here = gm.cpu_environment()
    same = {**meta, "cpu_capability": here["cpu_capability"], "torch_version": here["torch_version"]}
    other = {**same, "cpu_capability": "AVX2" if here["cpu_capability"] != "AVX2" else "DEFAULT"}
    exact = gm.fixture_provenance(fx, fx, same)
    assert exact["mode"] == "bitwise" and exact["ok"] and exact["max_abs_diff"] == 0.0
    nudged = {k: v + 1e-6 if k == "means" else v for k, v in fx.items()}
    assert not gm.fixture_provenance(fx, nudged, same)["ok"]  # bitwise: any change fails
    tol = gm.fixture_provenance(fx, nudged, other)
    assert tol["mode"] == "tolerance" and tol["ok"] and 0 < tol["max_abs_diff"] <= 1e-5
    far = {k: v + 1e-4 if k == "means" else v for k, v in fx.items()}
    assert not gm.fixture_provenance(fx, far, other)["ok"]
    fewer = {k: v for k, v in fx.items() if k != "sh0"}
    assert not gm.fixture_provenance(fx, fewer, other)["ok"]
    other_torch = {**same, "torch_version": "0.0.0"}  # a torch mismatch alone also relaxes
    assert gm.fixture_provenance(fx, nudged, other_torch)["mode"] == "tolerance"


def test_fixture_hash_mismatch_stops_before_rendering(tmp_path, monkeypatch):
    import selftest

    calls = []

    def spy(*a, **k):
        calls.append(1)
        return tr.render_bruteforce(*a, **k)

    # a tampered file (one value changed, metadata untouched) fails its hash
    src_npz, src_js = gm.fixture_paths(gm.TOY_SCENE_FIXTURE)
    with np.load(src_npz) as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays["opacities"][0] += np.float32(1e-3)
    monkeypatch.setattr(gm, "FIXTURE_DIR", str(tmp_path))
    np.savez(os.path.join(tmp_path, gm.TOY_SCENE_FIXTURE + ".npz"), **arrays)
    with open(src_js) as f, open(os.path.join(tmp_path, gm.TOY_SCENE_FIXTURE + ".json"), "w") as g:
        g.write(f.read())
    with pytest.raises(gm.FixtureHashMismatch, match="toy_scene_seed0"):
        gm.toy_exactness(render=spy, device="cpu", log=None)
    assert calls == []
    monkeypatch.undo()
    # a pinned hash that the committed files do not have stops the selftest before any render
    monkeypatch.setattr(gm, "TOY_SCENE_SHA256", "0" * 64)
    with pytest.raises(gm.FixtureHashMismatch):
        gm.toy_exactness(render=spy, device="cpu", log=None)
    path = tmp_path / "gn_selftest.json"
    monkeypatch.setattr(sb, "reference_check", lambda: calls.append("sh") or {"pass": True})
    with pytest.raises(SystemExit, match="FIXTURE HASH MISMATCH"):
        selftest.main(["--device", "cpu", "--out", str(path)])
    out = json.load(open(path))
    assert out["pass"] is False
    assert not out["fixtures"]["toy_scene_seed0"]["ok"]
    assert out["fixtures"]["e2e_scene_seed0"]["ok"]
    assert "toy_exactness" not in out and "sh_basis" not in out
    monkeypatch.setattr(gd, "E2E_SCENE_SHA256", "0" * 64)
    with pytest.raises(gm.FixtureHashMismatch, match="e2e_scene_seed0"):
        gd.e2e_exactness(render=spy, device="cpu")
    assert calls == []  # nothing rendered, not even the SH check ran


def test_e2e_exactness_on_cpu_renderer():
    r = gd.e2e_exactness(render=tr.render_bruteforce, device="cpu")
    ex = r["non_overlapping"]
    assert r["pass"] and r["status"] == "pass" and ex["status"] == "pass", ex
    assert r["scene_sha256"] == gd.E2E_SCENE_SHA256 and "message" not in r
    assert ex["preconditions_ok"] and all(ex["preconditions"].values())
    assert set(ex["preconditions"]) == set(gd.E2E_PRECONDITIONS)
    assert ex["rel_err"] <= 1e-4
    assert ex["max_splats_per_pixel"] == 1 and ex["overlap_fraction"] == 0.0
    assert ex["n_splats"] == 48 and ex["n_visible_per_view"] == [48, 48]
    assert ex["n_with_sole_pixel_per_view"] == [48, 48]
    # the colour read from the render is gsplat's max(SH + 0.5, 0); it matches the basis value
    assert 0 < ex["rendered_colour_min"] and ex["rendered_colour_max"] < 1
    assert abs(ex["rendered_colour_min"] - ex["sh_plus_half_min_basis"]) < 1e-5
    assert abs(ex["rendered_colour_max"] - ex["sh_plus_half_max_basis"]) < 1e-5
    assert 0 < ex["render_min_covered"] and ex["render_max_covered"] < 1
    assert ex["render_max_abs_uncovered"] == 0.0
    assert ex["measured_clamped"] == ex["measured_raw"]  # nothing to clamp
    assert r["amplitude"] == 0.1 and r["n_views"] == 2
    # the overlapping variants are reported, not asserted on; they do blend splats
    for key in ("overlapping", "overlapping_shared_delta"):
        ov = r[key]
        assert ov["status"] == "reported_only" and ov["max_splats_per_pixel"] >= 2
        assert not ov["preconditions_ok"]
        assert math.isfinite(ov["ratio_raw"]) and math.isfinite(ov["cross_diagonal"])


def test_e2e_exactness_detects_a_render_mismatch():
    """An SH render 0.1% brighter than the GN pass's render fails the 1e-4 check."""

    def skewed(act, colors, *args, sh_degree=None):
        img, info = tr.render_bruteforce(act, colors, *args, sh_degree=sh_degree)
        return (img * 1.001 if sh_degree is not None else img), info

    r = gd.e2e_exactness(render=skewed, device="cpu")
    assert not r["pass"] and r["status"] == "mismatch"
    assert r["non_overlapping"]["preconditions_ok"]
    assert r["non_overlapping"]["rel_err"] > 1e-4


def test_e2e_precondition_failure_is_not_a_mismatch():
    import selftest

    def darkened(act, colors, *args, sh_degree=None):
        if sh_degree is not None:  # splat 0's SH + 0.5 < 0: the renderer clamps its colour to 0
            colors = colors.clone()
            colors[0, 0, :] = -5.0
        return tr.render_bruteforce(act, colors, *args, sh_degree=sh_degree)

    r = gd.e2e_exactness(render=darkened, device="cpu")
    ex = r["non_overlapping"]
    assert not r["pass"] and r["status"] == ex["status"] == "preconditions_failed"
    assert not ex["preconditions"]["sh_plus_half_in_0_1"]
    assert not ex["preconditions"]["rendered_in_0_1"]
    assert ex["preconditions"]["one_splat_per_pixel"]
    assert "rel_err" not in ex and "predicted" not in ex  # nothing was compared
    assert "does not apply" in r["message"] and "not a prediction mismatch" in r["message"]
    msg = selftest.failure_message(
        {
            "fixtures": {"x": {"ok": True}},
            "sh_basis": {"pass": True},
            "toy_exactness": {"pass": True},
            "e2e_exactness": r,
        }
    )
    assert "PRECONDITIONS FAILED" in msg and "MISMATCH" not in msg.replace("not a prediction mismatch", "")
    # overlap is a failed precondition too, when the case is judged
    scene, _ = gm.load_fixture(gd.E2E_SCENE_FIXTURE, gd.E2E_SCENE_SHA256)
    delta = scene.pop("delta")
    wide = {**scene, "scales": scene["scales"] + math.log(gd.E2E_OVERLAP_SCALE)}
    settings = gm.RenderSettings(False, "classic", "pinhole", False, False, 0.01, 1e10, 3)
    case = gd.e2e_case(wide, delta, tr.render_bruteforce, settings, gd.e2e_views(), judged=True)
    assert case["status"] == "preconditions_failed"
    assert not case["preconditions"]["one_splat_per_pixel"]


def test_selftest_cpu_writes_json_and_stops_on_a_failed_check(tmp_path, monkeypatch):
    import selftest

    path = tmp_path / "gn_selftest.json"
    selftest.main(["--device", "cpu", "--out", str(path)])
    out = json.load(open(path))
    assert out["pass"] and out["device"] == "cpu"
    assert all(v["ok"] for v in out["fixtures"].values()) and len(out["fixtures"]) == 2
    assert all(out[k]["pass"] for k in selftest.VALIDITY)
    assert selftest.VALIDITY == ("sh_basis", "toy_exactness", "e2e_exactness")
    assert out["toy_exactness"]["noise_diagnostic"]["report_only"]
    assert out["lifted_random"]["criterion_version"] == gd.LIFTED_CHECK_VERSION
    # the engineering scale test of the batched linalg helper (not a G0 validity entry)
    scale = out["linalg_scale"]
    assert selftest.ENGINEERING == ("linalg_scale",)
    assert scale["pass"] and scale["max_batch"] == bl.LINALG_MAX_BATCH
    assert scale["eigvalsh"]["ok"] and scale["eigvalsh"]["n_zero_trace"] > 0
    assert scale["solve"]["ok"] and scale["solve"]["variants"] == list(gd.REFINE_VARIANTS)
    assert scale["fallbacks"] == []  # the default batch was enough
    msg = selftest.failure_message(
        {
            "fixtures": {"x": {"ok": True}},
            "linalg_scale": {"pass": False, "error": "cusolver error: CUSOLVER_STATUS_INVALID_VALUE"},
            "sh_basis": {"pass": True},
            "toy_exactness": {"pass": True},
            "e2e_exactness": {"pass": True},
        }
    )
    assert "linalg_scale" in msg and "not a G0 validity check" in msg
    # a failed end-to-end check exits non-zero (the notebook's sh() then stops the run)
    monkeypatch.setattr(gm, "toy_exactness", lambda **k: {"pass": True})
    monkeypatch.setattr(selftest, "lifted_random", lambda device: {})
    monkeypatch.setattr(
        gd,
        "e2e_exactness",
        lambda **k: {
            "pass": False,
            "status": "mismatch",
            "tol_rel": 1e-4,
            "non_overlapping": {"rel_err": 0.5},
        },
    )
    with pytest.raises(SystemExit, match="e2e_exactness: MISMATCH"):
        selftest.main(["--device", "cpu", "--out", str(path)])
    assert json.load(open(path))["pass"] is False


def test_compute_gn_f_is_exact_footprint_and_cache_roundtrip(tmp_path):
    splats = gm.toy_scene(64, seed=3)
    cam = gm.toy_camera()
    views = [
        cam,
        {
            **cam,
            "camtoworld": torch.tensor(
                [[1.0, 0, 0, 0.1], [0, 1, 0, -0.1], [0, 0, 1, 0.2], [0, 0, 0, 1]]
            ),
        },
    ]
    settings = gm.RenderSettings(
        False, "classic", "pinhole", False, False, 0.01, 1e10, 3
    )
    res = gm.compute_gn(
        splats, views, settings, seed=0, render=tr.render_bruteforce, log=None
    )
    act = gm.activated(splats)
    exact_f = torch.zeros(64, dtype=torch.float64)
    for v in views:
        with torch.no_grad():
            img, _ = tr.render_bruteforce(
                act,
                torch.eye(64),
                v["camtoworld"],
                v["K"],
                v["width"],
                v["height"],
                settings,
            )
        exact_f += img.double().sum((0, 1))
    assert torch.allclose(res["F"], exact_f, rtol=1e-5, atol=1e-8)
    assert (
        res["n_views"] == 2 and res["total_pixels"] == 2 * gm.TOY_WIDTH * gm.TOY_HEIGHT
    )
    key = gm.cache_key("sha", settings, 2, 0)
    gm.save_cache(str(tmp_path / "c.pt"), res, key)
    back = gm.load_cache(str(tmp_path / "c.pt"), key, "cpu")
    assert torch.equal(back["M_packed"], res["M_packed"]) and back["n_views"] == 2
    assert gm.load_cache(str(tmp_path / "c.pt"), key + "x", "cpu") is None


# ------------------------------------------------------------------------ diagnostics


def test_eigen_stats():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(40, 15, 6, generator=g, dtype=torch.float64)
    m = a @ a.transpose(1, 2)  # rank 6
    packed = gm.pack(m).float()
    packed[3] = 0
    st = gd.eigen_stats(packed, chunk=16)
    lam = np.clip(np.linalg.eigvalsh(gm.unpack(packed.double()).numpy()), 0, None)
    tr_ = lam.sum(-1)
    ok = tr_ > 0
    lam, tr_ = lam[ok], tr_[ok]
    assert np.allclose(st["trace"].numpy()[ok], tr_, rtol=1e-6)
    assert np.allclose(st["pr"].numpy()[ok], tr_**2 / (lam**2).sum(-1), rtol=1e-6)
    assert np.allclose(st["top1"].numpy()[ok], lam[:, -1] / tr_, rtol=1e-6)
    assert math.isnan(float(st["pr"][3])) and float(st["pr"][ok].max()) <= 6.0 + 1e-6
    summary, hist = gd.spectrum_tables(st, "toy")
    assert {r["weighting"] for r in summary} == {"unweighted", "trace_weighted"}
    assert all(r["n_splats"] == 39 for r in summary)
    per_metric = {}
    for r in hist:
        per_metric.setdefault(r["metric"], 0.0)
        per_metric[r["metric"]] += r["count_fraction"]
    assert all(abs(v - 1.0) < 1e-9 for v in per_metric.values())


def test_rank_and_spearman():
    x = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
    assert np.allclose(gd.rank_average(x), [4.0, 1.0, 2.5, 2.5, 5.0])
    a = np.random.default_rng(0).normal(size=1000)
    assert abs(gd.spearman(a, a**3) - 1.0) < 1e-12
    assert abs(gd.spearman(a, -a) + 1.0) < 1e-12
    ties = np.zeros(10)
    assert math.isnan(gd.spearman(ties, a[:10]))


def test_predicted_dmse_matches_loop():
    g = torch.Generator().manual_seed(1)
    n = 30
    a = torch.randn(n, 15, 4, generator=g)
    M = gm.pack(a @ a.transpose(1, 2))
    delta = torch.randn(n, 15, 3, generator=g)
    d64, m64 = delta.double(), gm.unpack(M.double())  # float64 reference (fp32 varies by CPU)
    ref = sum(
        float(d64[i, :, c] @ m64[i] @ d64[i, :, c]) for i in range(n) for c in range(3)
    )
    assert abs(gd.predicted_dmse(M, delta, 1000, chunk=7) - ref / 3000) < 1e-9


def test_measure_dmse_counts_clamp_and_out_of_range():
    ref_img = torch.tensor([[[0.5, 1.2, -0.1], [0.3, 0.4, 0.2]]])  # 1 x 2 pixels
    q_img = torch.tensor([[[0.7, 1.5, -0.3], [0.3, 0.4, 0.2]]])

    def render(view, splats):
        return q_img if splats["shN"].sum() > 0 else ref_img

    out = gd.measure_dmse(render, [{}], {"shN": torch.zeros(1)}, {"q": torch.ones(1)})
    q = out["q"]
    assert q["n_values"] == 6 and q["n_views"] == 1
    assert abs(q["raw"] - (0.04 + 0.09 + 0.04) / 6) < 1e-7
    assert abs(q["clamped"] - 0.04 / 6) < 1e-7
    ref = out["_reference"]
    assert ref["n_pixels"] == 2
    assert np.allclose(ref["below_0_fraction_rgb"], [0, 0, 0.5])
    assert np.allclose(ref["above_1_fraction_rgb"], [0, 0.5, 0])
    assert np.allclose(ref["outside_fraction_rgb"], [0, 0.5, 0.5])


def _problem(n=2000, k=256, seed=0):
    """Random shN-like data in the [N, 45] layout, with M_i of every rank 0..15 (rank-deficient
    and zero included) and a codebook near the data."""
    g = torch.Generator().manual_seed(seed)
    x3 = torch.randn(n, 15, 3, generator=g) * 0.3 + 0.2
    a = torch.randn(n, 15, 15, generator=g, dtype=torch.float64)
    rank = torch.arange(n) % 16
    a = a * (torch.arange(15)[None, None, :] < rank[:, None, None])
    M = gm.pack(a @ a.transpose(1, 2)).float()
    C3 = (
        x3[torch.randperm(n, generator=g)[:k]]
        + torch.randn(k, 15, 3, generator=g) * 0.05
    )
    return x3.reshape(n, 45), M, C3.reshape(k, 45)


def _brute(x, M, C, chunk=100):
    """Independent float64 direct distances [N, K]."""
    x3, C3 = x.double().view(-1, 15, 3), C.double().view(-1, 15, 3)
    out = []
    for s in range(0, x3.shape[0], chunk):
        diff = C3[None] - x3[s : s + chunk, None]
        mf = gm.unpack(M[s : s + chunk].double())
        out.append(torch.einsum("nkac,nab,nkbc->nk", diff, mf, diff))
    return torch.cat(out)


def test_lifted_identity_and_argmin_achieve_brute_force_minimum():
    x, M, C = _problem()
    d = _brute(x, M, C)
    # the lifted form is exact: d(i, k) = const_i + u_i . v_k
    x3, C3 = x.view(-1, 15, 3), C.view(-1, 15, 3)
    const = torch.einsum(
        "nac,nab,nbc->n", x3.double(), gm.unpack(M.double()), x3.double()
    )
    lifted = const[:, None] + gd.lifted_u(x3, M) @ gd.lifted_v(C3).t()
    assert torch.allclose(lifted, d, rtol=1e-9, atol=1e-9)
    # fp32 argmin: the achieved distance equals the brute-force minimum (ties allowed)
    lab = gd.lifted_argmin(x, M, C, chunk=333)
    achieved = d.gather(1, lab[:, None])[:, 0]
    best = d.min(dim=1).values
    assert torch.all(achieved <= best * (1 + 1e-5) + 1e-12)
    dmin, arg = gd.brute_force_min(x, M, C, chunk=64)
    assert torch.allclose(dmin, best, rtol=1e-12, atol=1e-15)
    # the sample is drawn from all splats; tr(M) = 0 splats are counted and not evaluated
    chk = gd.lifted_check(x, M, C, n_sample=500, seed=1)
    assert chk["pass"] and chk["n_sample"] == 500, chk
    assert chk["n_zero_trace_in_sample"] > 0
    assert chk["n"] + chk["n_zero_trace_in_sample"] == 500
    assert chk["n_excess_over_tol_scale"] == 0
    assert chk["criterion_version"] == gd.LIFTED_CHECK_VERSION
    assert torch.allclose(
        gd.direct_distance(x, M, C, lab), achieved, rtol=1e-12, atol=1e-15
    )


def _near_tie_problem(n_tie=200, n_normal=1000, n_near=16, rank=3, seed=0):
    """fp32 near-ties on rank-deficient M_i. Tie splats have ``M_i = diag(l_1..l_rank, 0, ...)`` and
    share the range coordinates of one of ``n_near`` centroids exactly (d_min = 0); those centroids
    agree with each other to 1e-4 in the range coordinates and differ by O(1) in the null ones. A far
    group puts the codebook mean far away, so the fp32 product cancels large terms and cannot tell the
    near group apart. Normal splats: random full-rank M_i, O(1) away from every centroid."""
    g = torch.Generator().manual_seed(seed)
    base = torch.zeros(15, 3)
    base[:rank] = 20.0
    near = base + torch.zeros(n_near, 15, 3)
    near[:, :rank] += torch.randn(n_near, rank, 3, generator=g) * 1e-4
    near[:, rank:] += torch.randn(n_near, 15 - rank, 3, generator=g)
    far = -base + torch.randn(n_near, 15, 3, generator=g) * 3.0
    mid = torch.randn(32, 15, 3, generator=g) * 3.0
    C3 = torch.cat([near, far, mid])
    x_tie = near[torch.randint(0, n_near, (n_tie,), generator=g)].clone()
    x_tie[:, rank:] = torch.randn(n_tie, 15 - rank, 3, generator=g) * 2
    M_tie = torch.zeros(n_tie, 15, 15)
    idx = torch.arange(rank)
    M_tie[:, idx, idx] = torch.rand(n_tie, rank, generator=g) + 0.5
    x_norm = torch.randn(n_normal, 15, 3, generator=g) * 3.0
    a = torch.randn(n_normal, 15, 15, generator=g) / 4
    x = torch.cat([x_tie, x_norm]).reshape(-1, 45)
    M = gm.pack(torch.cat([M_tie, a @ a.transpose(1, 2)]))
    return x, M, C3.reshape(-1, 45), n_tie


def test_lifted_check_passes_fp32_near_ties_on_rank_deficient_M():
    x, M, C, n_tie = _near_tie_problem()
    lab = gd.lifted_argmin(x, M, C)
    d_min, _ = gd.brute_force_min(x, M, C)
    excess = gd.direct_distance(x, M, C, lab) - d_min
    # fp32 rounding really picks farther centroids at the near-ties, where d_min is exactly 0 ...
    assert bool((d_min[:n_tie] == 0).all())
    assert int((excess[:n_tie] > 0).sum()) > n_tie // 4
    # ... so the Amendment-2 criterion (excess relative to d_min) fails there
    assert float((excess / d_min.clamp_min(1e-300)).max()) > 1e-4
    chk = gd.lifted_check(x, M, C, n_sample=10**6, seed=0)
    assert chk["pass"] and chk["aggregate_pass"] and chk["per_splat_pass"], chk
    assert chk["n"] == x.shape[0] and chk["n_zero_trace_in_sample"] == 0
    assert chk["n_dmin_zero"] >= n_tie and chk["n_dmin_below_1e-3_scale"] >= n_tie
    assert chk["max_excess_over_scale"] <= 1e-4
    assert chk["sum_excess_over_sum_dmin"] <= 1e-4


def test_lifted_check_fails_a_wrong_assignment(monkeypatch):
    x, M, C = _problem(n=600, k=64, seed=7)
    real = gd.lifted_argmin
    monkeypatch.setattr(
        gd,
        "lifted_argmin",
        lambda x_, M_, C_, chunk=2048: (real(x_, M_, C_, chunk) + 1) % C_.shape[0],
    )
    chk = gd.lifted_check(x, M, C, n_sample=600, seed=0)
    assert not chk["pass"], chk
    assert not chk["aggregate_pass"] and not chk["per_splat_pass"]
    assert chk["n_excess_over_tol_scale"] > 0 and chk["max_excess_over_scale"] > 1e-4


def test_lifted_criterion_branches():
    f64 = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    both = gd.lifted_criterion(f64(1e-5, 0.0, 0.0), f64(1.0, 1.0, 0.0), f64(1e4, 1e4, 1e4))
    assert both["pass"] and both["aggregate_pass"] and both["per_splat_pass"]
    # aggregate fails, every splat within its scale bound
    agg = gd.lifted_criterion(f64(0.5, 0.0, 0.0), f64(1.0, 1.0, 0.0), f64(1e4, 1e4, 1e4))
    assert not agg["pass"] and not agg["aggregate_pass"] and agg["per_splat_pass"]
    # one splat over its scale bound, the aggregate within 1e-4
    per = gd.lifted_criterion(f64(0.0, 0.0, 0.5), f64(1e6, 1.0, 0.0), f64(1e4, 1.0, 1.0))
    assert not per["pass"] and per["aggregate_pass"] and not per["per_splat_pass"]
    assert per["n_excess_over_tol_scale"] == 1 and per["max_excess_over_scale"] == 0.5
    # every minimum exactly 0: no excess passes, any excess fails
    assert gd.lifted_criterion(f64(0.0, 0.0), f64(0.0, 0.0), f64(1.0, 1.0))["pass"]
    zero = gd.lifted_criterion(f64(1e-9, 0.0), f64(0.0, 0.0), f64(1.0, 1.0))
    assert not zero["aggregate_pass"] and zero["sum_excess_over_sum_dmin"] == math.inf


def test_lifted_check_version_mismatch_reruns():
    v = gd.LIFTED_CHECK_VERSION
    assert gd.lifted_check_needed(None)
    assert gd.lifted_check_needed({"pass": True})  # an Amendment-2 record has no version
    assert gd.lifted_check_needed({"pass": True, "criterion_version": v - 1})
    assert gd.lifted_check_needed({"pass": False, "criterion_version": v})
    assert not gd.lifted_check_needed({"pass": True, "criterion_version": v})


def test_assign_exact_guard_and_zero_trace():
    x, M, C = _problem(n=600, k=64, seed=2)
    d = _brute(x, M, C)
    zero = gm.trace_packed(M) <= 0
    assert bool(zero.any())
    best_idx = d.argmin(dim=1)
    new, info = gd.assign_exact(x, M, C, best_idx.clone())
    assert torch.equal(new[~zero], best_idx[~zero])  # an optimal current label is kept
    assert info["zero_trace"] == int(zero.sum())
    l2 = torch.cdist(x.double(), C.double()).argmin(dim=1)
    assert torch.equal(new[zero], l2[zero])
    rand = torch.randint(0, 64, (600,), generator=torch.Generator().manual_seed(3))
    new2, _ = gd.assign_exact(x, M, C, rand)
    achieved = d.gather(1, new2[:, None])[:, 0]
    assert torch.all(achieved[~zero] <= d.min(1).values[~zero] * (1 + 1e-5) + 1e-12)


def test_share_in_l2_topk():
    x, M, C = _problem(n=300, k=40, seed=4)
    l2 = torch.cdist(x, C).argmin(dim=1)
    assert gd.share_in_l2_topk(x, C, l2, M, topk=1)["share_all"] == 1.0
    far = torch.cdist(x, C).argmax(dim=1)
    s = gd.share_in_l2_topk(x, C, far, M, topk=1)
    assert s["share_all"] == 0.0 and s["share_trace_gt_0"] == 0.0
    assert gd.share_in_l2_topk(x, C, far, M, topk=40)["share_all"] == 1.0


def test_update_variants_match_closed_form():
    x, M, C = _problem(n=500, k=20, seed=5)
    labels = torch.cdist(x, C).argmin(dim=1)
    labels[labels == 3] = 4  # cluster 3 empty -> keeps its centroid
    for variant in gd.REFINE_VARIANTS:
        new, kept = gd.update_centroids(x, labels, M, C, variant, eps=1e-4)
        assert kept >= 1
        for k in range(C.shape[0]):
            members = labels == k
            A = gm.unpack(M[members].double()).sum(0)
            tr = float(torch.trace(A))
            if tr <= 0:
                assert torch.equal(new[k], C[k])
                continue
            mu = 1e-4 * tr / 15
            b = torch.einsum(
                "nab,nbc->ac",
                gm.unpack(M[members].double()),
                x[members].double().view(-1, 15, 3),
            )
            if variant == "prox":
                b = b + mu * C[k].double().view(15, 3)
            q = torch.linalg.solve(A + mu * torch.eye(15, dtype=torch.float64), b)
            assert torch.allclose(new[k].double().view(15, 3), q, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        gd.update_centroids(x, labels, M, C, "shortlist")


def test_update_keeps_q_old_when_trace_of_cluster_M_is_zero():
    x, M, C = _problem(n=500, k=20, seed=8)
    labels = torch.cdist(x, C).argmin(dim=1)
    labels[labels == 3] = 4  # cluster 3: empty
    M = M.clone()
    unseen = labels == 5
    assert bool(unseen.any())
    M[unseen] = 0.0  # cluster 5: every member unseen, tr(M_i) = 0
    zero = [
        k
        for k in range(C.shape[0])
        if float(gm.trace_packed(M[labels == k].double()).sum()) == 0.0
    ]
    assert {3, 5} <= set(zero)
    for variant in gd.REFINE_VARIANTS:
        new, kept = gd.update_centroids(x, labels, M, C, variant, eps=1e-4)
        assert kept == len(zero)
        for k in range(C.shape[0]):
            assert torch.equal(new[k], C[k]) == (k in zero), (variant, k)


def test_gn_refine_variants_log_every_step_and_prox_is_monotone(monkeypatch):
    x, M, C = _problem(n=800, k=32, seed=6)
    labels = torch.cdist(x, C).argmin(dim=1)
    for variant in gd.REFINE_VARIANTS:
        _, _, hist, rises = gd.gn_refine(
            x,
            C,
            labels,
            M,
            total_pixels=1000,
            variant=variant,
            iters=3,
            topk=8,
            log=None,
        )
        assert [h["step"] for h in hist] == ["start"] + ["assign", "update"] * 3
        assert rises == []
        objs = [h["objective"] for h in hist]
        if variant == "prox":
            assert all(b <= a * (1 + 1e-6) for a, b in zip(objs, objs[1:])), objs
        for h in hist[1::2]:
            assert 0.0 <= h["top64_share_all"] <= 1.0
    # an injected rise in the proximal update is recorded, not raised, and the iterations go on
    real = gd.update_centroids
    monkeypatch.setattr(
        gd, "update_centroids", lambda *a, **k: (real(*a, **k)[0] + 1.0, 0)
    )
    logged = []
    _, _, hist, rises = gd.gn_refine(
        x, C, labels, M, total_pixels=1000, variant="prox", iters=2, topk=8, log=logged.append
    )
    assert [h["step"] for h in hist] == ["start"] + ["assign", "update"] * 2
    assert rises and all(r["after"] > r["before"] * (1 + 1e-6) for r in rises)
    assert {(r["iter"], r["step"]) for r in rises} >= {(1, "update"), (2, "update")}
    assert any("invalid" in m for m in logged)
    _, _, _, rises = gd.gn_refine(
        x, C, labels, M, total_pixels=1000, variant="ridge", iters=1, topk=8, log=None
    )
    assert rises == []  # only the proximal variant is held to monotonicity


# ----------------------------------------------------------------------------- G0 rule


def _g0_rows(values, raw_train=None):
    """values[(scene, K, config)] = (P, D_train, D_test) -> result rows. Unclamped = clamped, except
    ``raw_train[(scene, K, config)]`` overrides the unclamped train measurement."""
    raw_train = raw_train or {}
    return [
        {
            "scene": s,
            "config": c,
            "n_clusters": str(k),
            "seed": "0",
            "predicted": p,
            "measured_train_clamped": a,
            "measured_test_clamped": b,
            "measured_train_raw": raw_train.get((s, k, c), a),
            "measured_test_raw": b,
        }
        for (s, k, c), (p, a, b) in values.items()
    ]


def _separated(p_factor=1.1):
    """Every pair separated by far more than 5%, P = p_factor x D_train."""
    base = {"upstream_l1": 1.0, "plain_l2": 1.3, "lloyd_wopa_area": 0.7}
    out = {}
    for s_i, s in enumerate(g0.SCENES):
        for k_i, k in enumerate(g0.K_VALUES):
            f = 1.0 + 0.5 * k_i + 0.2 * s_i
            for c, v in base.items():
                out[(s, k, c)] = (p_factor * v * f, v * f, 1.05 * v * f)
    return out


OK = {"sh_basis": True, "toy_exactness": True, "e2e_exactness": True}


def _book(res, scene, k, config):
    return next(
        b
        for b in res["calibration"]["codebooks"]
        if (b["scene"], b["K"], b["config"]) == (scene, k, config)
    )


def test_g0_pass_and_misordered_pairs_fail():
    v = _separated()
    res = g0.judge_g0(_g0_rows(v), OK)
    assert res["verdict"] == "pass" and "if_inconclusive" not in res
    assert res["clamped"]["n_non_tied"] == 36 and res["clamped"]["n_pairs"] == 36
    assert res["raw"]["outcome"] == "pass"
    # one non-tied pair misordered by P -> fail
    bad = dict(v)
    p, a, b = bad[("bicycle", 16384, "plain_l2")]
    bad[("bicycle", 16384, "plain_l2")] = (0.1, a, b)
    res = g0.judge_g0(_g0_rows(bad), OK)
    assert res["verdict"] == "fail" and res["clamped"]["n_disagree"] >= 1
    # equal P on a non-tied pair counts as misordered -> fail
    eq = dict(v)
    p0 = eq[("garden", 4096, "upstream_l1")][0]
    _, a, b = eq[("garden", 4096, "plain_l2")]
    eq[("garden", 4096, "plain_l2")] = (p0, a, b)
    assert g0.judge_g0(_g0_rows(eq), OK)["verdict"] == "fail"
    # a measured tie (< 5%) with P reversed is exempt
    tie = dict(v)
    p1, a1, b1 = tie[("garden", 65536, "upstream_l1")]
    tie[("garden", 65536, "plain_l2")] = (p1 * 0.9, a1 * 1.03, b1 * 1.03)
    res = g0.judge_g0(_g0_rows(tie), OK)
    assert res["verdict"] == "pass" and res["clamped"]["n_non_tied"] == 34


def test_g0_ratio_is_reported_not_judged():
    v = _separated()
    raw = {("garden", 4096, "plain_l2"): v[("garden", 4096, "plain_l2")][1] * 1.21}
    res = g0.judge_g0(_g0_rows(v, raw), OK)
    cal = res["calibration"]
    assert cal["range"] == [0.5, 2.0] and cal["summary"]["n_codebooks"] == 18
    assert cal["summary"]["all_calibrated_train_clamped"]
    assert cal["summary"]["all_calibrated_train_raw"]
    book = _book(res, "garden", 4096, "plain_l2")
    assert abs(book["ratio_train_clamped"] - 1.1) < 1e-12
    assert abs(book["ratio_train_raw"] - 1.1 / 1.21) < 1e-12
    assert abs(book["ratio_test_clamped"] - 1.1 / 1.05) < 1e-12
    assert abs(book["cross_diagonal_train"] - (1.21 / 1.1 - 1)) < 1e-12
    assert abs(_book(res, "bicycle", 65536, "upstream_l1")["cross_diagonal_train"] - (1 / 1.1 - 1)) < 1e-12
    # every ratio far outside [0.5, 2] (P = 3 D): no codebook calibrated, the verdict still pass
    res = g0.judge_g0(_g0_rows(_separated(p_factor=3.0)), OK)
    assert res["verdict"] == "pass"
    assert res["calibration"]["summary"]["n_calibrated_train_clamped"] == 0
    assert not res["calibration"]["summary"]["all_calibrated_train_raw"]
    # one codebook out of range (its P stays the lowest of its K): flagged, nothing else changes
    one = dict(v)
    _, a, b = one[("garden", 16384, "lloyd_wopa_area")]
    one[("garden", 16384, "lloyd_wopa_area")] = (0.55 * a, a, b)  # calibrated
    res = g0.judge_g0(_g0_rows(one), OK)
    assert _book(res, "garden", 16384, "lloyd_wopa_area")["calibrated_train_clamped"]
    one[("garden", 16384, "lloyd_wopa_area")] = (0.3 * a, a, b)  # not calibrated
    res = g0.judge_g0(_g0_rows(one), OK)
    assert res["verdict"] == "pass"
    assert not _book(res, "garden", 16384, "lloyd_wopa_area")["calibrated_train_clamped"]
    assert res["calibration"]["summary"]["n_calibrated_train_clamped"] == 17
    # the range is inclusive
    assert g0.calibrated(0.5) and g0.calibrated(2.0)
    assert not g0.calibrated(0.4999) and not g0.calibrated(2.0001)
    assert not g0.calibrated(math.inf) and not g0.calibrated(math.nan)


def test_g0_inconclusive_invalid_incomplete_and_tie_boundary():
    near = {}
    for s in g0.SCENES:
        for k in g0.K_VALUES:
            for i, c in enumerate(g0.CONFIG_ORDER):
                d = 1.0 + 0.01 * i  # all pairs tie (< 5%)
                near[(s, k, c)] = (d, d, d)
    # separate one config on garden K=4096 train views only: 2 non-tied pairs, both agree
    near[("garden", 4096, "lloyd_wopa_area")] = (1.5, 1.5, 1.02)
    res = g0.judge_g0(_g0_rows(near), OK)
    assert res["clamped"]["n_non_tied"] == 2 and res["verdict"] == "inconclusive"
    assert res["if_inconclusive"] == g0.IF_INCONCLUSIVE and "E1" in res["if_inconclusive"]
    # a ratio outside [0.5, 2] no longer changes it (under Amendment 2 it was a fail)
    near[("bicycle", 65536, "plain_l2")] = (5.0, 1.01, 1.01)
    res = g0.judge_g0(_g0_rows(near), OK)
    assert res["verdict"] == "inconclusive"
    assert not _book(res, "bicycle", 65536, "plain_l2")["calibrated_train_clamped"]
    # a misordered non-tied pair outranks inconclusive
    near[("garden", 4096, "lloyd_wopa_area")] = (0.5, 1.5, 1.02)
    res = g0.judge_g0(_g0_rows(near), OK)
    assert res["clamped"]["n_non_tied"] == 2 and res["verdict"] == "fail"
    # invalid outranks fail and pass; incomplete outranks invalid
    v = _separated()
    assert (
        g0.judge_g0(_g0_rows(v), {**OK, "render_parity_garden": False})["verdict"]
        == "invalid"
    )
    assert g0.judge_g0(_g0_rows(near), {**OK, "e2e_exactness": False})["verdict"] == "invalid"
    missing = {
        key: val for key, val in v.items() if key != ("bicycle", 4096, "plain_l2")
    }
    res = g0.judge_g0(_g0_rows(missing), OK)
    assert res["verdict"] == "incomplete" and res["missing"] == [
        "bicycle plain_l2 K=4096 seed=0"
    ]
    assert g0.judge_g0(_g0_rows(missing), {})["verdict"] == "incomplete"
    assert not g0.is_tie(1.0, 1.05) and g0.is_tie(1.0, 1.0499) and g0.is_tie(0.0, 0.0)
    assert not g0.is_tie(0.0, 1e-9)


def test_g0_degenerate_cases():
    v = _separated()
    # an empty validity dict: the selftest results were never recorded -> invalid
    res = g0.judge_g0(_g0_rows(v), {})
    assert res["verdict"] == "invalid" and not res["valid"]
    # zero train error for one codebook, the lowest of its K: its pairs are non-tied and ordered
    # by P as by D -> still pass; its ratio is +inf and not calibrated
    z = dict(v)
    p, a, b = z[("garden", 4096, "lloyd_wopa_area")]
    z[("garden", 4096, "lloyd_wopa_area")] = (p, 0.0, b)
    res = g0.judge_g0(_g0_rows(z), OK)
    assert res["verdict"] == "pass" and res["clamped"]["n_non_tied"] == 36
    book = _book(res, "garden", 4096, "lloyd_wopa_area")
    assert book["ratio_train_clamped"] == math.inf and not book["calibrated_train_clamped"]
    assert book["cross_diagonal_train"] == -1.0  # D_raw = 0 < P
    # ... and with P misordered against that zero it fails like any other pair
    z[("garden", 4096, "lloyd_wopa_area")] = (10.0, 0.0, b)
    assert g0.judge_g0(_g0_rows(z), OK)["verdict"] == "fail"
    # zero measured errors everywhere: every pair is a tie -> inconclusive (never pass)
    zeros = {key: (p, 0.0, 0.0) for key, (p, _, _) in v.items()}
    res = g0.judge_g0(_g0_rows(zeros), OK)
    assert res["clamped"]["n_non_tied"] == 0 and res["verdict"] == "inconclusive"
    assert res["calibration"]["summary"]["n_calibrated_train_clamped"] == 0
    # P = 0 and D = 0: ratio and cross/diagonal ratio undefined (NaN), not calibrated
    both = dict(zeros)
    both[("bicycle", 16384, "upstream_l1")] = (0.0, 0.0, 0.0)
    book = _book(g0.judge_g0(_g0_rows(both), OK), "bicycle", 16384, "upstream_l1")
    assert math.isnan(book["ratio_train_clamped"]) and math.isnan(book["cross_diagonal_train"])
    assert not book["calibrated_train_raw"]
    # P = 0 < D: ratio 0 (not calibrated), cross/diagonal ratio +inf
    assert g0.ratio(0.0, 1.0) == 0.0 and g0.cross_diagonal(0.0, 1.0) == math.inf


def test_g0_same_rule_over_other_rungs():
    """E1 re-judges an inconclusive G0 over four non-GN rungs with the same rule."""
    rungs = ("upstream_l1", "plain_l2", "lloyd_wopa_area", "c3dgs")
    base = {"upstream_l1": 1.0, "plain_l2": 1.3, "lloyd_wopa_area": 0.7, "c3dgs": 0.5}
    vals = {
        (s, k, c): (1.1 * d, d, d) for s in g0.SCENES for k in g0.K_VALUES for c, d in base.items()
    }
    res = g0.judge_g0(_g0_rows(vals), OK, configs=rungs)
    assert res["verdict"] == "pass" and res["configs"] == list(rungs)
    assert res["clamped"]["n_pairs"] == 2 * 3 * 6 * 2
    assert res["calibration"]["summary"]["n_codebooks"] == 24


# ------------------------------------------------------------------- GN-VQ (Amendment 5)


def _vq_problem(n=2000, k=64, seed=11, narrow=0.05):
    """A warm start whose ridge update wants to leave the codebook's range: the codebook is squeezed
    into [-narrow, narrow] while the data sit around 0.2, so the update pulls every centroid out."""
    x, M, C = _problem(n=n, k=k, seed=seed)
    C = C.clamp(-narrow, narrow)
    labels = torch.cdist(x, C).argmin(dim=1)
    return x, M, C, labels


def test_gn_vq_quantizer_matches_the_codec(tmp_path):
    """gn_vq's quantizer is the codec's: the writer must produce exactly these codes, and the
    decoder exactly these values."""
    import gn_e0_scene as job

    g = torch.Generator().manual_seed(21)
    n, k = 1024, 32  # a square number of splats, as PngCompression needs
    splats = {
        "means": torch.randn(n, 3, generator=g),
        "quats": torch.randn(n, 4, generator=g),
        "scales": torch.randn(n, 3, generator=g) - 3,
        "opacities": torch.randn(n, generator=g),
        "sh0": torch.randn(n, 1, 3, generator=g),
        "shN": torch.randn(n, 15, 3, generator=g) * 0.2,
    }
    centroids = torch.randn(k, 45, generator=g) * 0.3
    labels = torch.randint(0, k, (n,), generator=g)
    wd = job.write_and_decode(str(tmp_path / "out"), splats, centroids, labels)
    codes, rng = vq.quantize_codebook(centroids)
    check = vq.check_writer_codes(str(tmp_path / "out"), codes)
    assert check["equal"] and check["n_differing"] == 0, check
    meta = json.load(open(tmp_path / "out" / "meta.json"))["shN"]
    assert meta["quantization"] == vq.QUANT_BITS == 6
    assert abs(meta["mins"] - rng["mins"]) < 1e-12 and abs(meta["maxs"] - rng["maxs"]) < 1e-12
    deq = vq.dequantize_codebook(codes, rng)
    assert torch.allclose(wd["decoded"]["shN"].reshape(n, 45), deq[labels], atol=0, rtol=0)
    # the step is the codec's float32 arithmetic, so it agrees with a float64 recomputation
    # from the stored range only to float32 precision
    assert abs(rng["step"] / ((rng["maxs"] - rng["mins"]) / 63) - 1) < 1e-6


def test_accept_by_cluster_keeps_the_old_centroid_when_it_is_better():
    x, M, C, labels = _vq_problem(n=400, k=16, seed=12)
    worse = C + 5.0  # far from every member
    kept, rejected = vq.accept_by_cluster(x, labels, M, C, worse)
    assert rejected == C.shape[0] and torch.equal(kept, C)
    # a cluster that improves is taken: move one centroid onto its members' mean
    better = C.clone()
    members = labels == 0
    better[0] = x[members].mean(dim=0)
    kept, rejected = vq.accept_by_cluster(x, labels, M, C, better)
    assert rejected == C.shape[0] - 1 and torch.equal(kept[0], better[0])
    assert torch.equal(kept[1:], C[1:])


def test_gn_vq_clips_to_the_warm_range_and_never_raises_the_objective():
    x, M, C, labels = _vq_problem()
    lo, hi = float(C.min()), float(C.max())
    C_out, labels_out, rep = vq.gn_vq(
        x, C, labels, M, total_pixels=1000, max_iters=4, rel_tol=0.0, log=None
    )
    assert float(C_out.min()) >= lo and float(C_out.max()) <= hi  # the clip holds
    objs = [h["objective"] for h in rep["history"]]
    assert all(b <= a * (1 + 1e-12) for a, b in zip(objs, objs[1:])), objs
    assert rep["iterations"] == 4 and rep["stopped_because"] == "max_iters"
    assert rep["clip"] and rep["final_quantized_assignment"]
    assert rep["warm_start"]["range"] == [lo, hi]
    assert rep["quantizer"]["bits"] == 6 and rep["quantizer"]["step"] > 0
    assert rep["objective_before_quantization"] <= objs[0]
    assert rep["fraction_outside_warm_range_final"] == 0.0
    # the update wanted to leave the range, and the clip caught it
    outs = [h["fraction_outside_warm_range"] for h in rep["history"] if h["step"] == "update"]
    assert max(outs) > 0
    assert rep["clusters_rejected_by_clip_total"] >= 0
    # the top-64 diagnostic runs at iteration 1 only (it costs more than the assignment)
    withshare = [h["iter"] for h in rep["history"] if "share_all" in h]
    assert withshare == [1]


def test_gn_vq_stopping_rule_and_ablations():
    x, M, C, labels = _vq_problem()
    _, _, rep = vq.gn_vq(x, C, labels, M, 1000, max_iters=10, rel_tol=1.0, log=None)
    assert rep["iterations"] == 1 and rep["stopped_because"] == "rel_tol"
    # without the clip, coordinates leave the warm-start range
    lo, hi = float(C.min()), float(C.max())
    C_noclip, _, rep_noclip = vq.gn_vq(
        x, C, labels, M, 1000, max_iters=3, rel_tol=0.0, clip=False, log=None
    )
    assert not rep_noclip["clip"] and rep_noclip["clusters_rejected_by_clip_total"] == 0
    assert rep_noclip["fraction_outside_warm_range_final"] > 0
    assert float(C_noclip.min()) < lo or float(C_noclip.max()) > hi
    # without the final quantized assignment, the labels are the ones the loop ended with
    _, labels_a, rep_a = vq.gn_vq(x, C, labels, M, 1000, max_iters=2, rel_tol=0.0, log=None)
    _, labels_b, rep_b = vq.gn_vq(
        x, C, labels, M, 1000, max_iters=2, rel_tol=0.0,
        final_quantized_assignment=False, log=None,
    )
    assert rep_b["final_assignment_labels_changed_fraction"] == 0.0
    assert rep_a["final_assignment_labels_changed_fraction"] >= 0.0
    assert not torch.equal(labels_a, labels_b) or rep_a["final_assignment_labels_changed_fraction"] == 0.0


def test_gn_vq_ridge_eps_is_a_knob_and_both_quantizer_ranges_are_reported():
    """Amendment 6: two exploratory rows that differ from the pre-registered variant in the ridge
    alone, and the final codebook's own quantizer range logged beside the warm start's."""
    x, M, C, labels = _vq_problem()
    reports = {}
    for eps in (1e-4, 1e-3, 1e-2):
        C_out, _, rep = vq.gn_vq(
            x, C, labels, M, total_pixels=1000, max_iters=3, rel_tol=0.0, eps=eps, log=None
        )
        reports[eps] = (C_out, rep)
        assert rep["ridge_eps"] == eps
        # the report carries both ranges: the final codebook's own, and the warm start's
        warm = rep["warm_start"]["quantizer"]
        final = rep["quantizer"]
        for r in (warm, final):
            assert r["bits"] == 6 and r["levels"] == 63 and r["step"] > 0
            assert abs(r["step"] - (r["maxs"] - r["mins"]) / 63) <= 1e-6 * abs(r["step"])
        assert warm == vq.codec_range(C)  # the warm start's is the warm-start codebook's
        assert final == vq.codec_range(C_out)  # the final one is the codebook that gets written
        # with the clip on, the written range never grows past the warm start's
        assert warm["mins"] <= final["mins"] and final["maxs"] <= warm["maxs"]
    # the default is the pre-registered value, and a bigger ridge really does change the codebook
    assert vq.RIDGE_EPS == 1e-4
    _, _, rep_default = vq.gn_vq(x, C, labels, M, 1000, max_iters=3, rel_tol=0.0, log=None)
    assert rep_default["ridge_eps"] == 1e-4
    assert not torch.equal(reports[1e-4][0], reports[1e-2][0])
    assert not torch.equal(reports[1e-4][0], reports[1e-3][0])
    # The ridge acts in the update, before the clip and the per-cluster acceptance: `q = (A + mu
    # I)^-1 A c` shrinks toward 0 as mu grows. (The finished codebook is not monotone in eps - the
    # clip and the acceptance rule both intervene - so the knob is checked where it applies.)
    norms = {}
    for eps in (1e-4, 1e-3, 1e-2):
        upd, _ = gd.update_centroids(x, labels, M, C, "ridge", eps)
        norms[eps] = float(upd.double().norm())
    assert norms[1e-2] < norms[1e-3] < norms[1e-4], norms


def test_e1_job_configs_match_amendment_6():
    """The job's table of GN-VQ variants: the pre-registered one at the pre-registered ridge, and
    Amendment 6's two rows differing in the ridge alone."""
    import gn_e1_scene as job

    assert "eps" not in job.VQ_CONFIGS["gn_vq"]  # uses --eps, i.e. vq.RIDGE_EPS
    assert job.VQ_CONFIGS["gn_vq_eps1e3"]["eps"] == 1e-3
    assert job.VQ_CONFIGS["gn_vq_eps1e2"]["eps"] == 1e-2
    for name in ("gn_vq_eps1e3", "gn_vq_eps1e2"):
        spec = dict(job.VQ_CONFIGS[name])
        spec.pop("eps")
        assert spec == job.VQ_CONFIGS["gn_vq"], (name, spec)  # identical otherwise
    # every GN-VQ variant but the pre-registered one is seed 0 at G1's K
    args = argparse.Namespace(n_clusters=job.N_CLUSTERS)
    for name in job.VQ_CONFIGS:
        wanted = _wanted_for(job, args, name, seeds=[0, 1, 2], k_values=[4096, 16384, 65536])
        if name == "gn_vq":
            assert (job.N_CLUSTERS, 1) in wanted and (4096, 0) in wanted
        else:
            assert wanted == [(job.N_CLUSTERS, 0)], (name, wanted)
    # the warm-start quantizer columns Amendment 6 adds, beside the final codebook's
    for col in ("quant_mins", "quant_maxs", "quant_step", "warm_quant_mins", "warm_quant_maxs",
                "warm_quant_step", "ridge_eps"):
        assert col in job.COLUMNS, col


def _wanted_for(job, args, name, seeds, k_values):
    """`gn_e1_scene.main`'s `wanted`, which is a closure, re-stated for the test."""
    if name in job.VQ_CONFIGS and name != "gn_vq":
        return [(args.n_clusters, 0)]
    out = [(args.n_clusters, s) for s in seeds]
    if name in ("lloyd_wopa_area", "gn_vq"):
        out += [(k, 0) for k in k_values if k != args.n_clusters]
    return out


# --------------------------------------------------------------------------- G1 rule


def _g1_row(scene, config, seed, psnr, size, k=65536):
    return {
        "scene": scene,
        "config": config,
        "n_clusters": str(k),
        "seed": str(seed),
        "PSNR": psnr,
        "size_bytes": size,
    }


def _g1_rows(dpsnr=0.06, size_ratio=1.0, k=65536):
    """Baseline rows plus GN-VQ rows offset by dpsnr and size_ratio, on both scenes and 3 seeds."""
    rows = []
    for scene in g1.SCENES:
        for seed in g1.SEEDS:
            base = 26.0 + 0.1 * seed
            size = 16_000_000 + 1000 * seed
            rows.append(_g1_row(scene, g1.BASELINE, seed, base, size, k))
            rows.append(
                _g1_row(scene, g1.GNVQ, seed, base + dpsnr, int(size * size_ratio), k)
            )
    return rows


def test_g1_passes_when_the_gain_holds_on_both_scenes():
    res = g1.judge_g1_only(_g1_rows(dpsnr=0.06))
    assert res["verdict"] == "pass" and res["complete"]
    for scene in g1.SCENES:
        s = res["per_scene"][scene]
        assert abs(s["mean_dPSNR"] - 0.06) < 1e-9 and s["n_negative_seeds"] == 0
        assert s["passes"] and s["n_size_violations"] == 0
    assert res["rule"].startswith("PREREG_GN.md G1 with Amendment 5 b")


def test_g1_fails_on_a_small_mean_a_negative_seed_or_an_oversized_seed():
    # the mean gain is below +0.05 dB
    res = g1.judge_g1_only(_g1_rows(dpsnr=0.04))
    assert res["verdict"] == "fail" and not res["per_scene"]["garden"]["mean_gain_ok"]
    assert res["per_scene"]["garden"]["n_negative_seeds"] == 0
    # one seed loses PSNR, although the mean is far above the threshold
    rows = _g1_rows(dpsnr=0.2)
    row = next(r for r in rows if r["config"] == g1.GNVQ and r["scene"] == "bicycle" and r["seed"] == "1")
    row["PSNR"] = 26.0 + 0.1 * 1 - 0.01
    res = g1.judge_g1_only(rows)
    assert res["verdict"] == "fail"
    assert res["per_scene"]["bicycle"]["n_negative_seeds"] == 1
    assert res["per_scene"]["garden"]["passes"] and not res["per_scene"]["bicycle"]["passes"]
    # a seed more than 0.5% larger counts as negative even with a PSNR gain
    rows = _g1_rows(dpsnr=0.2)
    row = next(r for r in rows if r["config"] == g1.GNVQ and r["scene"] == "garden" and r["seed"] == "0")
    row["size_bytes"] = int(16_000_000 * 1.006)
    res = g1.judge_g1_only(rows)
    assert res["verdict"] == "fail"
    seed0 = next(s for s in res["per_scene"]["garden"]["seeds"] if s["seed"] == 0)
    assert seed0["negative"] and not seed0["size_ok"] and seed0["dPSNR"] > 0
    assert res["per_scene"]["garden"]["n_size_violations"] == 1


def test_g1_size_rule_boundary_and_no_credit_for_being_smaller():
    # exactly +0.5% is allowed, a hair more is not
    ok = g1.compare_seed(  # 16,080,000 is exactly +0.5% of 16,000,000
        _g1_row("garden", g1.GNVQ, 0, 26.1, 16_080_000),
        _g1_row("garden", g1.BASELINE, 0, 26.0, 16_000_000),
    )
    assert ok["size_ok"] and not ok["negative"] and not ok["dominates"]
    assert abs(ok["size_ratio"] - 0.005) < 1e-15
    over = g1.compare_seed(
        _g1_row("garden", g1.GNVQ, 0, 26.1, 16_080_001),
        _g1_row("garden", g1.BASELINE, 0, 26.0, 16_000_000),
    )
    assert not over["size_ok"] and over["negative"]
    # much smaller is compared on PSNR alone: no credit for the bytes, and it can still be negative
    small_worse = g1.compare_seed(
        _g1_row("garden", g1.GNVQ, 0, 25.9, 15_000_000),
        _g1_row("garden", g1.BASELINE, 0, 26.0, 16_000_000),
    )
    assert small_worse["size_ok"] and small_worse["negative"] and not small_worse["dominates"]
    small_better = g1.compare_seed(
        _g1_row("garden", g1.GNVQ, 0, 26.2, 15_000_000),
        _g1_row("garden", g1.BASELINE, 0, 26.0, 16_000_000),
    )
    assert small_better["dominates"] and not small_better["negative"]
    assert abs(small_better["size_ratio"] + 0.0625) < 1e-12
    # a smaller-and-better run passes G1, which is the case Amendment 5 b exists for
    res = g1.judge_g1_only(_g1_rows(dpsnr=0.06, size_ratio=0.96))
    assert res["verdict"] == "pass"
    assert all(v["n_dominating_seeds"] == 3 for v in res["per_scene"].values())


def test_g1_incomplete_when_a_row_is_missing():
    rows = [r for r in _g1_rows() if not (r["config"] == g1.GNVQ and r["seed"] == "2")]
    res = g1.judge_g1_only(rows)
    assert res["verdict"] == "incomplete" and not res["complete"]
    assert res["missing"] == [f"{s} {g1.GNVQ} K=65536 seed=2" for s in g1.SCENES]


def test_bd_rate_and_rd_curves():
    psnr = [25.0, 25.5, 26.0]
    ref = [1.0e7, 1.4e7, 2.0e7]
    assert abs(g1.bd_rate(ref, psnr, ref, psnr)) < 1e-9  # a curve against itself
    cheaper = [b * 0.9 for b in ref]  # 10% fewer bytes at every PSNR
    assert abs(g1.bd_rate(ref, psnr, cheaper, psnr) + 10.0) < 1e-6
    assert abs(g1.bd_rate(cheaper, psnr, ref, psnr) - 100 / 0.9 + 100) < 1e-6
    assert math.isnan(g1.bd_rate(ref, [25.0, 25.5, 26.0], ref, [30.0, 30.5, 31.0]))  # no overlap
    rows = []
    for scene in g1.SCENES:
        for i, k in enumerate(g1.K_VALUES):
            rows.append(_g1_row(scene, g1.BASELINE, 0, psnr[i], int(ref[i]), k))
            rows.append(_g1_row(scene, g1.GNVQ, 0, psnr[i], int(cheaper[i]), k))
    rd = g1.rd_curves(rows)
    for scene in g1.SCENES:
        s = rd["scenes"][scene]
        assert s["complete"] and len(s["points"][g1.GNVQ]) == 3
        assert abs(s["bd_rate_vs_lloyd_wopa_area"][g1.GNVQ] + 10.0) < 1e-6
    full = g1.judge_g1(rows + _g1_rows(dpsnr=0.06))
    assert full["verdict"] == "pass" and set(full["secondary"]) == set(g1.SECONDARIES)
    assert all(r["verdict"] == "incomplete" for r in full["secondary"].values())
    assert len(full["dominance"]) == 6


def test_exploratory_rows_never_enter_g1_or_a_secondary_comparison():
    """Amendment 5 e and Amendment 6: the exploratory rows are reported only. Adding them, with
    absurd numbers, changes no verdict, no mean and no rate-distortion point."""
    rows = _g1_rows(dpsnr=0.06)
    before = g1.judge_g1(rows)
    loud = []
    for scene in g1.SCENES:
        for config in g1.EXPLORATORY:
            for k in g1.K_VALUES:
                loud.append(_g1_row(scene, config, 0, 99.0, 1, k))
    after = g1.judge_g1(rows + loud)
    assert after["verdict"] == before["verdict"] == "pass"
    assert after["per_scene"] == before["per_scene"]
    assert after["seeds_compared"] == before["seeds_compared"]
    assert after["secondary"] == before["secondary"]
    assert after["rd"] == before["rd"]
    assert g1.check_rows(rows + loud)["n_rows"] == len(rows) + len(loud)


def test_check_rows_refuses_rows_e1_did_not_produce():
    """G1's input must hold only E1's rows, even though E0's output is attached to the run."""
    rows = _g1_rows(dpsnr=0.06)
    assert g1.check_rows(rows)["n_rows"] == len(rows)
    counts = g1.check_rows(rows)["per_scene"]["garden"]
    assert counts[g1.BASELINE] == len(g1.SEEDS) and counts[g1.GNVQ] == len(g1.SEEDS)
    # an E0 row: E0's own configs and its refine variants are not E1's
    for config in ("upstream_l1", "plain_l2", "gn_refine_ridge", "gn_refine_prox"):
        with pytest.raises(RuntimeError, match="not E1 rows"):
            g1.check_rows(rows + [_g1_row("garden", config, 0, 26.0, 16_000_000)])
    with pytest.raises(RuntimeError, match="not E1 rows"):
        g1.check_rows(rows + [_g1_row("stump", g1.GNVQ, 0, 26.0, 16_000_000)])
    assert set(g1.KNOWN_CONFIGS) == {g1.BASELINE, g1.GNVQ, g1.UNCOMPRESSED} | set(
        g1.SECONDARIES
    ) | set(g1.EXPLORATORY)


def test_e1_job_refuses_a_results_csv_that_is_not_its_own(tmp_path):
    """The other half of the isolation: E1 appends to and resumes from its own CSV only, so an E0
    file under E1's name stops the job before any GPU work instead of reaching G1 or the bundle."""
    import csv as _csv

    import gn_e0_scene as e0job
    import gn_e1_scene as job

    path = tmp_path / "gn1_results_garden.csv"
    job.assert_e1_csv(str(path))  # missing file: nothing to check
    with open(path, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=job.COLUMNS)
        w.writeheader()
    job.assert_e1_csv(str(path))  # E1's own header
    with open(path, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=e0job.COLUMNS)
        w.writeheader()
        w.writerow({k: "" for k in e0job.COLUMNS})
    with pytest.raises(RuntimeError, match="not an E1 result file"):
        job.assert_e1_csv(str(path))
    assert os.path.exists(path)  # it refuses; it deletes nothing


# --------------------------------------------------------------------------- G2 rules (E2, Amendment 7)

import g2  # noqa: E402

_G2_BASE_BYTES = [14_000_000, 14_500_000, 15_200_000, 16_400_000]  # K = 1,024 ... 65,536
_G2_BASE_PSNR = [25.00, 25.12, 25.21, 25.27]


def _g2_curve_rows(scene, config, byte_factor=1.0, dpsnr=0.0):
    """One scene's four rows for a config: the base curve with bytes scaled and PSNR shifted."""
    return [
        _g1_row(scene, config, 0, p + dpsnr, int(round(b * byte_factor)), k)
        for k, b, p in zip(g2.K_VALUES, _G2_BASE_BYTES, _G2_BASE_PSNR)
    ]


def _g2_rows(gnvq=None, trace=None, scenes=g2.HELD_OUT):
    """Rows for every scene in `scenes`: lloyd_wopa_area, lloyd_trace and upstream_l1 on the base curve,
    GN-VQ transformed by gnvq[scene] = (byte_factor, dpsnr) (default: 10% fewer bytes); lloyd_trace by
    trace[scene] when given."""
    rows = []
    for s in scenes:
        rows += _g2_curve_rows(s, g2.BASELINE)
        rows += _g2_curve_rows(s, g2.UPSTREAM)
        rows += _g2_curve_rows(s, g2.SCALAR, *((trace or {}).get(s, (1.0, 0.0))))
        rows += _g2_curve_rows(s, g2.GNVQ, *((gnvq or {}).get(s, (0.9, 0.0))))
    return rows


def test_g2_bd_measures_on_exact_shifts():
    b, p = _G2_BASE_BYTES, _G2_BASE_PSNR
    # same PSNR at 10% fewer bytes: the fitted log-byte curves differ by a constant, so -10% up to
    # the cubic fit's rounding (about 1e-7 percentage points with PSNR near 25)
    assert abs(g2.bd_rate(b, p, [x * 0.9 for x in b], p) - (-10.0)) < 1e-6
    assert abs(g2.bd_rate(b, p, [x * 1.1 for x in b], p) - 10.0) < 1e-6
    # same bytes at +0.5 dB: exactly +0.5 dB BD-PSNR
    assert abs(g2.bd_psnr(b, p, b, [x + 0.5 for x in p]) - 0.5) < 1e-6
    assert abs(g2.bd_psnr(b, p, b, [x - 0.2 for x in p]) - (-0.2)) < 1e-6
    # no PSNR overlap: BD-rate undefined; no byte overlap: BD-PSNR undefined
    assert math.isnan(g2.bd_rate(b, p, b, [x + 1.0 for x in p]))
    assert math.isnan(g2.bd_psnr(b, p, [x * 10 for x in b], p))
    # degree 3 on four points interpolates exactly, unlike E1's degree 2 default
    assert g2.DEGREE == 3


def test_g2_scene_outcomes_and_the_fallbacks():
    rows = _g2_rows({
        "stump": (0.9, 0.0),  # BD-rate -10%: win on BD-rate
        "bonsai": (1.1, 0.0),  # +10%: loss on BD-rate
        "counter": (1.0, 1.0),  # entirely above in PSNR: BD-rate undefined, BD-PSNR +1 dB: win
        "kitchen": (1.0, -1.0),  # entirely below: BD-rate undefined, BD-PSNR -1 dB: loss
        "room": (10.0, 1.0),  # neither overlaps: loss
    })
    out = {s: g2.judge_scene(rows, s) for s in ("stump", "bonsai", "counter", "kitchen", "room")}
    assert out["stump"]["outcome"] == "win" and out["stump"]["decided_by"] == "bd_rate"
    assert abs(out["stump"]["bd_rate"] + 10.0) < 1e-6
    assert out["bonsai"]["outcome"] == "loss" and out["bonsai"]["decided_by"] == "bd_rate"
    assert out["counter"]["outcome"] == "win" and out["counter"]["decided_by"] == "bd_psnr"
    assert math.isnan(out["counter"]["bd_rate"]) and abs(out["counter"]["bd_psnr"] - 1.0) < 1e-6
    assert out["kitchen"]["outcome"] == "loss" and out["kitchen"]["decided_by"] == "bd_psnr"
    assert out["room"]["outcome"] == "loss" and out["room"]["decided_by"] == "neither_defined"
    assert math.isnan(out["room"]["bd_rate"]) and math.isnan(out["room"]["bd_psnr"])
    # a BD-rate of exactly 0 is not below 0
    zero = g2.judge_scene(_g2_rows({"stump": (1.0, 0.0)}, scenes=("stump",)), "stump")
    assert zero["outcome"] == "loss" and abs(zero["bd_rate"]) < 1e-6


def test_g2a_passes_fails_on_breadth_and_fails_on_magnitude():
    res = g2.judge_g2a(_g2_rows())  # 9 wins at -10%
    assert res["verdict"] == "pass" and res["n_wins"] == 9 and res["complete"]
    assert abs(res["mean_bd_rate"] + 10.0) < 1e-6 and res["mean_ok"] and res["n_bd_rate_defined"] == 9
    assert res["rule"].startswith("PREREG_GN.md Amendment 7 f")
    # breadth: 7 wins fails even with a mean below -5% (7 x -10 and 2 x +10 average -5.56%)
    res = g2.judge_g2a(_g2_rows({"train": (1.1, 0.0), "truck": (1.1, 0.0)}))
    assert res["n_wins"] == 7 and not res["wins_ok"] and res["mean_ok"] and res["verdict"] == "fail"
    # 8 wins pass
    res = g2.judge_g2a(_g2_rows({"truck": (1.1, 0.0)}))
    assert res["n_wins"] == 8 and res["mean_ok"] and res["verdict"] == "pass"
    # magnitude: 9 wins at -2% each fail the mean condition
    res = g2.judge_g2a(_g2_rows({s: (0.98, 0.0) for s in g2.HELD_OUT}))
    assert res["n_wins"] == 9 and res["wins_ok"] and not res["mean_ok"] and res["verdict"] == "fail"


def _pts(*bp):
    """Curve points from (bytes, PSNR) pairs; K is only a label here."""
    return [{"K": 1024 * 4 ** i, "bytes": b, "PSNR": p} for i, (b, p) in enumerate(bp)]


def test_g2_mean_substitute_every_branch():
    """Amendment 8 a: a, b and c, the cheapest point, the strict and inclusive comparisons, the tie."""
    base = _pts((14_000_000, 25.00), (14_500_000, 25.12), (15_200_000, 25.21), (16_400_000, 25.27))
    # a: gn_vq entirely above; three of its points reach the baseline's best PSNR at fewer bytes than
    # the baseline's best point (16.4 MB), and the cheapest of them decides
    gn = _pts((14_200_000, 25.40), (14_600_000, 25.45), (15_000_000, 25.50), (16_800_000, 25.60))
    s = g2.mean_substitute(gn, base)
    assert s["source"] == "substitute_a" and s["new_point"]["bytes"] == 14_200_000
    assert s["ref_point"]["bytes"] == 16_400_000
    assert abs(s["value"] - (-(1 - 14_200_000 / 16_400_000) * 100)) < 1e-12 and s["value"] < 0
    # a: PSNR equal to the baseline's best counts (>=); bytes equal to its best point do not (strict)
    gn = _pts((16_400_000, 25.30), (16_500_000, 25.40), (13_000_000, 25.27), (17_000_000, 25.50))
    s = g2.mean_substitute(gn, base)
    assert s["source"] == "substitute_a" and s["new_point"]["bytes"] == 13_000_000
    gn = _pts((16_400_000, 25.30), (16_500_000, 25.40), (16_600_000, 25.45), (17_000_000, 25.50))
    assert g2.mean_substitute(gn, base)["source"] == "substitute_c"  # a fails on bytes, b on PSNR
    # b: the baseline entirely above gn_vq; the cheapest baseline point that reaches gn_vq's best PSNR
    # (24.60 at 15.9 MB) at fewer bytes, against gn_vq's best point
    gn = _pts((13_000_000, 24.30), (14_000_000, 24.45), (15_000_000, 24.55), (15_900_000, 24.60))
    s = g2.mean_substitute(gn, base)
    assert s["source"] == "substitute_b" and s["ref_point"]["bytes"] == 14_000_000
    assert s["new_point"]["bytes"] == 15_900_000
    assert abs(s["value"] - (15_900_000 / 14_000_000 - 1) * 100) < 1e-12 and s["value"] > 0
    # c, the other side: the baseline entirely above, but no baseline point is cheaper than gn_vq's best
    gn = _pts((10_000_000, 24.00), (11_000_000, 24.10), (12_000_000, 24.20), (13_000_000, 24.30))
    assert g2.mean_substitute(gn, base) == {"value": 0.0, "source": "substitute_c", "new_point": None,
                                            "ref_point": None}
    # a tie on the best PSNR goes to fewer bytes: the baseline's best is then the 15.0 MB point
    tie = _pts((14_000_000, 25.00), (15_000_000, 25.27), (15_500_000, 25.10), (16_400_000, 25.27))
    gn = _pts((14_800_000, 25.40), (15_100_000, 25.45), (16_000_000, 25.50), (16_900_000, 25.55))
    s = g2.mean_substitute(gn, tie)
    assert s["ref_point"]["bytes"] == 15_000_000 and s["new_point"]["bytes"] == 14_800_000


def test_g2_mean_substitute_on_e1_garden_is_minus_9_77_percent():
    """Amendment 8's worked example, from E1's committed bundle: garden has no defined BD-rate, and
    gn_vq at K = 4,096 (14,803,113 B) reaches lloyd_wopa_area's best (16,405,132 B)."""
    repo = os.path.dirname(os.path.dirname(HERE))
    rd = json.load(open(os.path.join(repo, "kaggle", "gn_e1", "gn1", "gn1_g1.json")))["rd"]["scenes"]
    garden = rd["garden"]["points"]
    assert math.isnan(rd["garden"]["bd_rate_vs_lloyd_wopa_area"]["gn_vq"])
    s = g2.mean_substitute(garden["gn_vq"], garden["lloyd_wopa_area"])
    assert s["source"] == "substitute_a" and s["new_point"]["K"] == 4096 and s["ref_point"]["K"] == 65536
    assert s["new_point"]["bytes"] == 14_803_113 and s["ref_point"]["bytes"] == 16_405_132
    assert abs(s["value"] - (-(1 - 14_803_113 / 16_405_132) * 100)) < 1e-12
    assert round(s["value"], 2) == -9.77


def test_g2a_mean_over_all_nine_with_substitutes():
    """Amendment 8 a: every held-out scene enters the mean, with its BD-rate or its substitute."""
    # 4 scenes above the baseline in PSNR at the same bytes (substitute a: the 14.0 MB gn_vq point
    # against the baseline's 16.4 MB best), 5 at -6% BD-rate
    sub_a = -(1 - 14_000_000 / 16_400_000) * 100
    gnvq = {s: (1.0, 1.0) for s in g2.HELD_OUT[:4]} | {s: (0.94, 0.0) for s in g2.HELD_OUT[4:]}
    res = g2.judge_g2a(_g2_rows(gnvq))
    assert res["n_wins"] == 9 and res["n_bd_rate_defined"] == 5
    assert res["n_substituted"] == {"substitute_a": 4, "substitute_b": 0, "substitute_c": 0}
    assert abs(res["mean_bd_rate"] - (4 * sub_a + 5 * -6.0) / 9) < 1e-6 and res["verdict"] == "pass"
    for s in g2.HELD_OUT[:4]:
        v = res["per_scene"][s]
        assert v["mean_term_source"] == "substitute_a" and abs(v["mean_term"] - sub_a) < 1e-9
        assert v["decided_by"] == "bd_psnr" and v["outcome"] == "win"  # the win rule is unchanged
    # a losing scene below the baseline enters with substitute b (+17.1%) and can sink the mean:
    # 8 wins at -6% and one such scene average -3.43%, so G2a fails with 8 wins
    sub_b = (16_400_000 / 14_000_000 - 1) * 100
    res = g2.judge_g2a(_g2_rows({s: (0.94, 0.0) for s in g2.HELD_OUT[:8]} | {"truck": (1.0, -1.0)}))
    v = res["per_scene"]["truck"]
    assert v["outcome"] == "loss" and v["mean_term_source"] == "substitute_b"
    assert abs(v["mean_term"] - sub_b) < 1e-9
    assert res["n_wins"] == 8 and abs(res["mean_bd_rate"] - (8 * -6.0 + sub_b) / 9) < 1e-6
    assert not res["mean_ok"] and res["verdict"] == "fail"
    # the 0% fallback: a scene above in PSNR but never cheaper (bytes x 10, no overlap either way) is a
    # loss and enters with 0%: 8 x -6% and 0% average -5.33%, so G2a passes with 8 wins
    res = g2.judge_g2a(_g2_rows({s: (0.94, 0.0) for s in g2.HELD_OUT[:8]} | {"truck": (10.0, 1.0)}))
    v = res["per_scene"]["truck"]
    assert v["outcome"] == "loss" and v["decided_by"] == "neither_defined"
    assert v["mean_term_source"] == "substitute_c" and v["mean_term"] == 0.0
    assert abs(res["mean_bd_rate"] - 8 * -6.0 / 9) < 1e-6 and res["verdict"] == "pass"


def test_g2a_all_undefined_passes_now_and_failed_under_amendment_7():
    """The case Amendment 8 was written for: every held-out scene like E1's garden (GN-VQ entirely
    above). Under Amendment 7 the mean over defined BD-rates did not exist, so G2a failed with 9 of 9
    wins; now each scene enters with substitute a and the mean is defined."""
    res = g2.judge_g2a(_g2_rows({s: (1.0, 1.0) for s in g2.HELD_OUT}))
    assert res["n_wins"] == 9 and res["n_bd_rate_defined"] == 0
    assert res["n_substituted"]["substitute_a"] == 9
    # what Amendment 7 computed: the mean over the scenes with a defined BD-rate - none
    old_defined = [v["bd_rate"] for v in res["per_scene"].values() if not math.isnan(v["bd_rate"])]
    assert old_defined == []
    sub_a = -(1 - 14_000_000 / 16_400_000) * 100
    assert abs(res["mean_bd_rate"] - sub_a) < 1e-9 and res["mean_ok"] and res["verdict"] == "pass"
    # and the mirror image, every scene entirely below: 9 losses, substitute b everywhere
    res = g2.judge_g2a(_g2_rows({s: (1.0, -1.0) for s in g2.HELD_OUT}))
    assert res["n_wins"] == 0 and res["n_substituted"]["substitute_b"] == 9
    assert res["mean_bd_rate"] > 0 and res["verdict"] == "fail"


def test_g2a_boundaries_are_inclusive(monkeypatch):
    """At least 8 wins; the mean at most -5%: both boundaries included."""
    table = {}

    def fake_judge_scene(rows, scene, config, baseline, k_values, seed):
        outcome, term = table[scene]
        return {"scene": scene, "missing": [], "outcome": outcome, "bd_rate": term,
                "bd_psnr": math.nan, "mean_term": term, "mean_term_source": "bd_rate"}

    monkeypatch.setattr(g2, "judge_scene", fake_judge_scene)
    table.update({s: ("win", -5.0) for s in g2.HELD_OUT[:8]} | {g2.HELD_OUT[8]: ("loss", -5.0)})
    res = g2.judge_g2a([])
    assert res["n_wins"] == 8 and res["mean_bd_rate"] == -5.0 and res["verdict"] == "pass"
    table[g2.HELD_OUT[8]] = ("loss", -4.99)
    assert g2.judge_g2a([])["verdict"] == "fail"  # mean -4.998...
    table.update({g2.HELD_OUT[7]: ("loss", -5.0), g2.HELD_OUT[8]: ("loss", -5.0)})
    assert g2.judge_g2a([])["n_wins"] == 7 and g2.judge_g2a([])["verdict"] == "fail"


def test_g2_h2b_mean_uses_the_substitutes_and_upstream_has_none():
    """Amendment 8 a, 'same construction elsewhere': H2b's reported mean takes the substitutes (its
    verdict is still the win count); the upstream_l1 comparison reports per-scene terms, no mean."""
    trace = {s: (1.0, -1.0) for s in g2.HELD_OUT[:3]}  # lloyd_trace below GN-VQ by 1 dB, same bytes
    res = g2.judge_h2b(_g2_rows(trace=trace))
    assert res["n_bd_rate_defined"] == 6 and res["n_substituted"]["substitute_a"] == 3
    assert res["mean_bd_rate"] is not None and "mean_ok" not in res
    assert res["verdict"] == "pass" and res["n_wins"] == 9
    out = g2.judge_e2(_g2_rows(trace=trace))
    up = out["reported"]["vs_upstream_l1"]["stump"]
    assert up["mean_term_source"] == "bd_rate" and "mean_bd_rate" not in out["reported"]


def test_g2_exploratory_rows_dev_only_and_never_read():
    """Amendment 8 b: gn_vq_eps1e4 exists on garden and bicycle only, and no verdict reads it."""
    rows = _g2_rows()
    dev = _g2_rows(scenes=g2.DEV)
    explore = [dict(r, config=g2.EPS1E4, PSNR=r["PSNR"] - 0.5) for r in dev if r["config"] == g2.GNVQ]
    before, after = g2.judge_e2(rows + dev), g2.judge_e2(rows + dev + explore)
    for key in ("g2a", "h2b"):
        assert json.dumps(before[key], sort_keys=True, default=str) == json.dumps(
            after[key], sort_keys=True, default=str)
    ex = after["reported"]["exploratory"]["garden"]
    assert ex[f"{g2.EPS1E4}_vs_{g2.BASELINE}"]["outcome"] in ("win", "loss")
    assert ex[f"{g2.GNVQ}_vs_{g2.EPS1E4}"]["outcome"] == "win"  # eps 1e-2 is 0.5 dB above here
    assert before["reported"]["exploratory"]["garden"][f"{g2.GNVQ}_vs_{g2.EPS1E4}"]["outcome"] == "incomplete"
    assert g2.check_rows(rows + dev + explore)["per_scene"]["garden"][g2.EPS1E4] == 4
    stray = [dict(explore[0], scene="stump")]
    with pytest.raises(RuntimeError, match="exploratory"):
        g2.check_rows(rows + stray)


def test_g2_incomplete_and_the_development_scenes_are_never_read():
    rows = _g2_rows()
    drop = next(r for r in rows if r["scene"] == "flowers" and r["config"] == g2.GNVQ
                and r["n_clusters"] == "16384")
    res = g2.judge_g2a([r for r in rows if r is not drop])
    assert res["verdict"] == "incomplete" and res["missing"] == ["flowers gn_vq K=16384 seed=0"]
    assert res["per_scene"]["flowers"]["outcome"] == "incomplete"
    # a missing lloyd_trace row leaves G2a complete and makes H2b incomplete
    drop_t = next(r for r in rows if r["scene"] == "truck" and r["config"] == g2.SCALAR)
    kept = [r for r in rows if r is not drop_t]
    assert g2.judge_g2a(kept)["verdict"] == "pass" and g2.judge_h2b(kept)["verdict"] == "incomplete"
    # garden and bicycle: absurd rows change neither verdict, and they are reported as development
    dev = _g2_rows({s: (100.0, -5.0) for s in g2.DEV}, scenes=g2.DEV)
    before, after = g2.judge_e2(rows), g2.judge_e2(rows + dev)
    for key in ("g2a", "h2b"):
        assert json.dumps(before[key], sort_keys=True, default=str) == json.dumps(
            after[key], sort_keys=True, default=str)
    assert set(after["reported"]["development"]) == set(g2.DEV)
    assert after["reported"]["development"]["garden"][g2.BASELINE]["outcome"] == "loss"
    assert set(g2.HELD_OUT) & set(g2.DEV) == set() and len(g2.HELD_OUT) == 9


def test_h2b_threshold_and_independence_from_g2a():
    # GN-VQ vs lloyd_trace: lloyd_trace at 5% fewer bytes than the baseline, GN-VQ at 10%: a win
    trace = {s: (0.95, 0.0) for s in g2.HELD_OUT}
    res = g2.judge_h2b(_g2_rows(trace=trace))
    assert res["verdict"] == "pass" and res["n_wins"] == 9 and "mean_ok" not in res
    # lloyd_trace better than GN-VQ on 3 scenes: 6 wins, H2b fails while G2a still passes
    worse = trace | {s: (0.8, 0.0) for s in g2.HELD_OUT[:3]}
    rows = _g2_rows(trace=worse)
    assert g2.judge_h2b(rows)["n_wins"] == 6 and g2.judge_h2b(rows)["verdict"] == "fail"
    assert g2.judge_g2a(rows)["verdict"] == "pass"
    worse = trace | {s: (0.8, 0.0) for s in g2.HELD_OUT[:2]}
    assert g2.judge_h2b(_g2_rows(trace=worse))["verdict"] == "pass"  # 7 wins
    assert g2.judge_e2(rows)["verdict"] == g2.judge_g2a(rows)["verdict"]  # the gate is G2a


def test_g2_reported_extras_and_input_check():
    rows = _g2_rows()
    out = g2.judge_e2(rows)
    eq = out["reported"]["equal_k"]["stump"]
    assert len(eq) == 12  # 4 K x 3 baselines
    one = next(x for x in eq if x["K"] == 4096 and x["baseline"] == g2.BASELINE)
    assert abs(one["size_ratio"] + 0.1) < 1e-6 and one["dPSNR"] == 0.0 and one["dominates"]
    assert out["reported"]["vs_upstream_l1"]["stump"]["outcome"] == "win"
    # only E2's own rows: E1's exploratory and secondary configs, and E0's, are refused
    for config in ("gn_vq_eps1e2", "lloyd_c3dgs", "plain_l2", "gn_refine_ridge"):
        with pytest.raises(RuntimeError, match="not E2 rows"):
            g2.check_rows(rows + [_g1_row("stump", config, 0, 26.0, 16_000_000)])
    with pytest.raises(RuntimeError, match="not E2 rows"):
        g2.check_rows(rows + [_g1_row("playroom", g2.GNVQ, 0, 26.0, 16_000_000)])
    assert g2.check_rows(rows)["n_rows"] == len(rows)


def test_e2_job_constants_columns_and_foreign_csv(tmp_path):
    """Amendment 7's variant and grid as the job's defaults; E1's columns plus the E2 ones; a CSV that
    is not E2's (E1's, for instance) refused before any work."""
    import csv as _csv

    import gn_e1_scene as e1job
    import gn_e2_scene as job

    assert job.VQ_EPS == 1e-2 and job.VQ_MAX_ITERS == 20
    assert job.K_VALUES == "1024,4096,16384,65536" and tuple(job.CONFIGS) == g2.CONFIGS
    assert job.ROW_ORDER[:2] == (g2.BASELINE, g2.GNVQ)  # the G2a pair first at every K
    # Amendment 8 b: one exploratory variant, differing from gn_vq in the ridge alone
    assert job.EXPLORATORY == {g2.EPS1E4: {"eps": 1e-4}} and job.VQ_VARIANTS == (g2.GNVQ, g2.EPS1E4)
    assert g2.EPS1E4 not in job.CONFIGS and g2.EPS1E4 not in job.ROW_ORDER
    assert set(e1job.COLUMNS) < set(job.COLUMNS)
    assert set(job.COLUMNS) - set(e1job.COLUMNS) == {"dataset", "scene_set", "data_factor", "vq_max_iters"}
    assert job.COLUMNS.index("vq_max_iters") == job.COLUMNS.index("vq_iterations") - 1
    assert [job.scene_set(s) for s in ("stump", "truck", "garden")] == ["held_out", "held_out", "development"]
    with pytest.raises(ValueError, match="not an E2 scene"):
        job.scene_set("playroom")
    path = tmp_path / "gn2_results_stump.csv"
    job.assert_e2_csv(str(path))
    with open(path, "w", newline="") as f:
        _csv.DictWriter(f, fieldnames=job.COLUMNS).writeheader()
    job.assert_e2_csv(str(path))
    with open(path, "w", newline="") as f:
        _csv.DictWriter(f, fieldnames=e1job.COLUMNS).writeheader()
    with pytest.raises(RuntimeError, match="not an E2 result file"):
        job.assert_e2_csv(str(path))
    assert os.path.exists(path)


def test_e2_pinned_checkpoints_match_run5_and_amendment_7():
    """The checkpoint sha1s the E2 notebook pins are the ones runs 4-5 measured, and Amendment 7's."""
    import csv as _csv
    import re

    repo = os.path.dirname(os.path.dirname(HERE))
    rows = list(_csv.DictReader(open(os.path.join(repo, "kaggle", "run5", "tilequant", "run5_results.csv"), newline="")))
    run5 = {r["scene"]: r["ckpt_sha1"] for r in rows}
    assert set(run5) == set(g2.SCENES)
    builder = open(os.path.join(repo, "kaggle", "build_gn_e2_bench.py"), encoding="utf-8").read()
    pinned = dict(re.findall(r'"(\w+)": \("(?:tandt|mipnerf360)", "\w+", "([0-9a-f]{40})"\)', builder))
    assert pinned == run5
    amendment = open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read().split("## Amendment 7")[1]
    table = dict(re.findall(r"\| (\w+) \| (?:held-out|development) \| [^|]+ \| `([0-9a-f]{40})` \|", amendment))
    assert table == run5
    # the queue: the held-out scenes first, garden and bicycle last
    order = list(pinned)
    assert set(order[:9]) == set(g2.HELD_OUT) and order[9:] == list(g2.DEV)


# ---------------------------------------------------------------- E2b (Amendment 9) and the BD computation

import bd_sensitivity as bds  # noqa: E402
import e2b  # noqa: E402


def test_bd_scaled_matches_the_exact_cubic_on_all_of_e2s_curves():
    """Amendment 9 a: g2.bd_rate_scaled / g2.bd_psnr_scaled (numpy.polynomial.Polynomial.fit) against
    the 50-digit exact interpolating cubic, on every ordered pair of E2's curves within a scene, to 1e-8
    (percentage points and dB). g2.bd_rate / g2.bd_psnr, which produced E2's recorded values, stay as they
    were: at H2b treehill they are further off, in a machine-dependent way."""
    import itertools

    rows = bds.load_rows()
    n = 0
    for s in g2.SCENES:
        cfgs = list(g2.CONFIGS) + (list(g2.EXPLORATORY) if s in g2.DEV else [])
        for a, b in itertools.permutations(cfgs, 2):
            ref, new = bds.points(rows, s, a), bds.points(rows, s, b)
            args = (ref[0], ref[1], new[0], new[1])
            for fn, exact in ((g2.bd_rate_scaled, bds.exact_bd_rate), (g2.bd_psnr_scaled, bds.exact_bd_psnr)):
                got, want = fn(*args), exact(*args)
                assert math.isnan(got) == math.isnan(want), (s, a, b, fn.__name__)
                if not math.isnan(want):
                    assert abs(got - want) <= 1e-8, (s, a, b, fn.__name__, got, want)
            n += 1
    assert n == 9 * 12 + 2 * 20  # 4 configs on 11 scenes, plus the eps = 1e-4 curve on garden and bicycle
    # undefined exactly where the old functions are, and exact on exact shifts
    b, p = _G2_BASE_BYTES, _G2_BASE_PSNR
    assert math.isnan(g2.bd_rate_scaled(b, p, b, [x + 1.0 for x in p]))
    assert math.isnan(g2.bd_psnr_scaled(b, p, [x * 10 for x in b], p))
    assert abs(g2.bd_rate_scaled(b, p, [x * 0.9 for x in b], p) + 10.0) < 1e-10
    assert abs(g2.bd_psnr_scaled(b, p, b, [x + 0.5 for x in p]) - 0.5) < 1e-12


def test_bd_sensitivity_reproduces_e2_within_tolerance_and_refuses_beyond_it():
    """bench/gn/bd_sensitivity.py: E2's gn2_g2.json reproduces with g2's own code (every categorical field
    identical, values within 2e-3 pp and 1e-6 dB); a value moved beyond the tolerance, or a changed
    outcome, raises. The committed output agrees with a fresh run on everything that is not rounding."""
    import copy

    rows = bds.load_rows()
    bundle = json.load(open(os.path.join(bds.BUNDLE, "gn2_g2.json")))
    out = bds.analyse(rows, bundle)
    assert out["reproduction"]["ok"] and out["reproduction"]["n_comparisons"] == 39
    assert out["sign_disagreement"]["flagged"]["cubic_bundle"] == ["h2b/treehill"]
    assert out["pchip"]["g2a"]["n_wins"] == 8
    assert out["held_out_without_flagged_scenes_post_hoc"]["h2b"]["n_wins"] == 8
    committed = json.load(open(bds.OUT))
    for key in ("sign_disagreement", "held_out_without_flagged_scenes_post_hoc", "pchip", "monotonicity"):
        assert json.dumps(committed[key], sort_keys=True) == json.dumps(out[key], sort_keys=True), key
    for path, delta in ((("h2b", "per_scene", "treehill", "bd_rate"), -0.003),
                        (("g2a", "per_scene", "stump", "bd_psnr"), 2e-6), (("g2a", "mean_bd_rate"), 0.01)):
        t = copy.deepcopy(bundle)
        d = t
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] += delta
        with pytest.raises(AssertionError, match="do not reproduce"):
            bds.analyse(rows, t)
    t = copy.deepcopy(bundle)
    t["g2a"]["per_scene"]["room"]["outcome"] = "loss"
    with pytest.raises(AssertionError, match="outcome"):
        bds.analyse(rows, t)


def test_e2b_floored_metric():
    """M_i + rho tr(M_i) / 15 I: the input itself at rho = 0; otherwise only the diagonal moves, the
    trace scales by 1 + rho, zero-trace splats stay zero, and every eigenvalue rises by rho tr / 15."""
    _, M, _ = _problem(n=300, k=8)
    assert e2b.floored_metric(M, 0.0) is M
    off = gm.TRIU_I != gm.TRIU_J
    for rho in (1e-3, 1e-2, 1e-1):
        F = e2b.floored_metric(M, rho)
        assert F.dtype == M.dtype and F.shape == M.shape and not torch.equal(F, M)
        assert torch.equal(F[:, off], M[:, off])
        tr, trf = gm.trace_packed(M.double()), gm.trace_packed(F.double())
        assert torch.allclose(trf, (1 + rho) * tr, rtol=1e-6, atol=0)
        zero = tr == 0
        assert bool(zero.any()) and torch.equal(F[zero], M[zero])
        lam = torch.linalg.eigvalsh(gm.unpack(M.double()))
        lamf = torch.linalg.eigvalsh(gm.unpack(F.double()))
        assert torch.allclose(lamf - lam, (rho * tr / 15)[:, None].expand_as(lam), rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        e2b.floored_metric(M, -1e-3)


def test_e2b_floored_metric_goes_through_the_lifted_assignment_exactly():
    """The lifted fp32 assignment on a floored metric achieves the brute-force minimum, and the lifted
    check passes, as for the pure metric (Amendment 9 b.g runs it per floored metric)."""
    x, M, C = _problem()
    F = e2b.floored_metric(M, 1e-1)
    d = _brute(x, F, C)
    lab = gd.lifted_argmin(x, F, C, chunk=333)
    assert torch.all(d.gather(1, lab[:, None])[:, 0] <= d.min(dim=1).values * (1 + 1e-5) + 1e-12)
    assert gd.lifted_check(x, F, C, n_sample=500, seed=1)["pass"]
    # the floor changes which centroid is nearest for some splats: it is not a no-op
    assert not torch.equal(lab, gd.lifted_argmin(x, M, C, chunk=333))


def test_e2b_rho_zero_is_gn_vq_and_report_metrics_changes_nothing():
    x, M, C, labels = _vq_problem()
    kw = dict(total_pixels=1000, max_iters=3, rel_tol=0.0, eps=1e-2, log=None)
    Ca, La, ra = vq.gn_vq(x, C, labels, M, **kw)
    Cb, Lb, rb = vq.gn_vq(x, C, labels, e2b.floored_metric(M, 0.0), report_metrics={"M": (M, 1000)}, **kw)
    assert torch.equal(Ca, Cb) and torch.equal(La, Lb)
    assert [h["objective"] for h in ra["history"]] == [h["objective"] for h in rb["history"]]
    assert "objectives_under" not in ra
    under = rb["objectives_under"]["M"]
    assert under["objective_before_quantization"] == rb["objective_before_quantization"]
    assert under["objective_after_quantization"] == rb["objective_after_quantization"]
    # a floored run reports the unfloored objective below its own (the floor only adds)
    F = e2b.floored_metric(M, 1e-1)
    _, _, rf = vq.gn_vq(x, C, labels, F, report_metrics={"M": (M, 1000)}, **kw)
    assert rf["objectives_under"]["M"]["objective_after_quantization"] < rf["objective_after_quantization"]


def test_e2b_views_labels_and_selection():
    views = list(range(7))
    assert e2b.even_odd(views) == ([0, 2, 4, 6], [1, 3, 5])
    assert [e2b.rho_label(r) for r in e2b.RHOS] == ["0", "1e-3", "1e-2", "1e-1"]
    assert e2b.RHOS == (0.0, 1e-3, 1e-2, 1e-1) and e2b.K_VALUES == (4096, 65536)
    assert e2b.select_rho_cv({0.0: 3.0, 1e-3: 2.0, 1e-2: 2.5, 1e-1: 4.0}) == 1e-3
    assert e2b.select_rho_cv({0.0: 2.0, 1e-3: 2.0, 1e-2: 2.0, 1e-1: 1.0}) == 1e-1
    assert e2b.select_rho_cv({0.0: 1.0, 1e-3: 1.0, 1e-2: 2.0, 1e-1: 1.0}) == 0.0  # exact tie: the smaller rho
    assert e2b.select_rho_cv({0.0: 1.0, 1e-3: 1.0, 1e-2: 2.0}) is None
    assert e2b.select_rho_cv({0.0: 1.0, 1e-3: float("nan"), 1e-2: 2.0, 1e-1: 1.0}) is None


def _e2b_fixture(treehill_psnr=None, garden_psnr=None, odd=None, full_dmse=None, rho0=None, drop=()):
    """E2 rows (lloyd_wopa_area, lloyd_trace, gn_vq) and E2b rows for the four scenes at both K.

    E2: lloyd_trace at 23.30 dB with test dMSE 2e-4, gn_vq at 23.20 dB with test dMSE 1e-4 and
    15,000,000 B. E2b's own rho = 0 full-M row reproduces E2's gn_vq exactly unless `rho0(scene, k)`
    returns overrides. Full-M rows at rho > 0: PSNR from `treehill_psnr` / `garden_psnr` (rho -> PSNR,
    default 23.25), test dMSE from `full_dmse(scene, k, rho)` (default 1.2 x the odd score). `odd` maps
    rho -> odd-view dMSE (default: rho 1e-2 lowest). `drop` removes (scene, config, K, rho) rows."""
    odd = odd or {0.0: 4e-4, 1e-3: 3e-4, 1e-2: 2e-4, 1e-1: 5e-4}
    e2_rows, rows = [], []
    for s in e2b.SCENES:
        for k in e2b.K_VALUES:
            for c, p, d in ((g2.BASELINE, 23.10, 3e-4), (g2.SCALAR, 23.30, 2e-4), (g2.GNVQ, 23.20, 1e-4)):
                e2_rows.append({**_g1_row(s, c, 0, repr(p), "15000000", k), "measured_test_clamped": repr(d)})
            for rho in e2b.RHOS:
                common = {"scene": s, "n_clusters": str(k), "seed": "0", "rho": repr(rho),
                          "m_source": "restored_cache", "warm_start_source": "e2_work_cache"}
                rows.append({**common, "config": e2b.CV, "measured_odd_clamped": repr(odd[rho]),
                             "measured_test_clamped": repr(odd[rho] * 1.1), "size_bytes": "15000000"})
                if rho == 0:
                    full = {"PSNR": repr(23.2), "size_bytes": "15000000", "measured_test_clamped": repr(1e-4)}
                    full.update((rho0 or (lambda s_, k_: {}))(s, k))
                else:
                    table = {"treehill": treehill_psnr, "garden": garden_psnr}.get(s) or {}
                    d = (full_dmse or (lambda s_, k_, r_: None))(s, k, rho)
                    full = {"PSNR": repr(table.get(rho, 23.25)), "size_bytes": "15010000",
                            "measured_test_clamped": repr(d if d is not None else odd[rho] * 1.2)}
                rows.append({**common, "config": e2b.FULL, "train_PSNR": "24.0", **full})
    rows = [r for r in rows if (r["scene"], r["config"], int(r["n_clusters"]), float(r["rho"])) not in set(drop)]
    return e2_rows, rows


def test_e2b_psnr_criterion_every_path():
    """Amendment 9 b.e, as Amendment 10 e keeps it (reported): treehill must beat E2's lloyd_trace at both
    K (strictly), garden must stay within 0.02 dB of E2's gn_vq at both K (inclusive); at rho_cv = 0 the
    codebook is E2's gn_vq row; a missing row is incomplete."""
    e2_rows, rows = _e2b_fixture(treehill_psnr={1e-2: 23.31}, garden_psnr={1e-2: 23.19})
    res = e2b.judge_e2b(rows, e2_rows)
    c = res["criterion_psnr"]
    assert res["verdicts"]["psnr"] == "works" and c["treehill_ok"] and c["garden_ok"]
    assert c["caveat"] == e2b.CROSS_TERM_CAVEAT
    v = res["per_scene"]["treehill"]["65536"]
    assert v["rho_cv"] == 1e-2 and v["rho_cv_label"] == "1e-2" and v["missing"] == []
    assert v["rho_cv_vs_e2"][g2.SCALAR]["dPSNR"] == round(23.31 - 23.30, 9)
    # equal to lloyd_trace is not "higher"
    e2_rows, rows = _e2b_fixture(treehill_psnr={1e-2: 23.30}, garden_psnr={1e-2: 23.19})
    c = e2b.judge_e2b(rows, e2_rows)["criterion_psnr"]
    assert c["verdict"] == "does not work" and not c["treehill_ok"] and c["garden_ok"]
    # garden exactly 0.02 dB below E2's gn_vq passes; a hair more fails
    e2_rows, rows = _e2b_fixture(treehill_psnr={1e-2: 23.31}, garden_psnr={1e-2: 23.18})
    assert e2b.judge_e2b(rows, e2_rows)["criterion_psnr"]["garden_ok"]
    e2_rows, rows = _e2b_fixture(treehill_psnr={1e-2: 23.31}, garden_psnr={1e-2: 23.1799999})
    assert not e2b.judge_e2b(rows, e2_rows)["criterion_psnr"]["garden_ok"]
    # rho_cv = 0: Amendment 9's codebook is E2's gn_vq row, even when E2b's own rho = 0 row differs
    e2_rows, rows = _e2b_fixture(odd={0.0: 1e-4, 1e-3: 3e-4, 1e-2: 2e-4, 1e-1: 5e-4},
                                 rho0=lambda s, k: {"PSNR": repr(23.5)})
    t = e2b.judge_e2b(rows, e2_rows)["per_scene"]["treehill"]["4096"]
    assert t["rho_cv"] == 0.0 and t["rho_cv_codebook"]["source"] == "e2_gn_vq_row"
    assert t["rho_cv_codebook"]["PSNR"] == 23.20
    # a missing CV row: no rho_cv, incomplete
    e2_rows, rows = _e2b_fixture(treehill_psnr={1e-2: 23.31}, drop=[("treehill", e2b.CV, 4096, 1e-3)])
    res = e2b.judge_e2b(rows, e2_rows)
    assert res["verdicts"]["psnr"] == "incomplete" and res["per_scene"]["treehill"]["4096"]["rho_cv"] is None
    assert any("treehill gn_vq_floor_cv K=4096 rho=1e-3" in m for m in res["criterion_psnr"]["missing"])


def test_e2b_fidelity_criterion_every_path():
    """Amendment 10 d: R = test dMSE at rho_cv / E2's lloyd_trace; works if R is below E2b's own rho = 0
    R in >= 5 of the 6 cells of treehill, flowers and stump, and treehill's R at K = 65,536 is below 1.
    Garden control (reported): test dMSE at rho_cv at most 5% above its own rho = 0."""
    better = lambda s, k, r: 0.8e-4 if r == 1e-2 else None  # below own rho = 0 (1e-4) everywhere
    e2_rows, rows = _e2b_fixture(full_dmse=better)
    res = e2b.judge_e2b(rows, e2_rows)
    f = res["criterion_fidelity"]
    assert res["verdicts"]["fidelity"] == "works" and f["n_cells_below_own_rho0"] == 6 and f["n_cells"] == 6
    assert f["treehill_R_at_max_K"] == pytest.approx(0.4) and f["treehill_R_below_1"]
    assert f["cells"]["stump/4096"] == {"rho_cv": 1e-2, "R_rho_cv": pytest.approx(0.4), "R_rho0": pytest.approx(0.5),
                                        "below_own_rho0": True}
    assert "train/4096" not in f["cells"] and set(e2b.FIDELITY_SCENES) == {"treehill", "flowers", "stump"}
    assert res["verdicts"]["garden_control"] is True
    assert f["garden_control"]["65536"]["test_dmse_rho_cv_over_rho0"] == pytest.approx(0.8)
    # the default fixture: R at rho_cv is 1.2, above own rho = 0 (0.5) everywhere and above 1 on treehill
    e2_rows, rows = _e2b_fixture()
    f = e2b.judge_e2b(rows, e2_rows)["criterion_fidelity"]
    assert f["verdict"] == "does not work" and f["n_cells_below_own_rho0"] == 0 and not f["treehill_R_below_1"]
    assert f["garden_control_ok"] is False  # 2.4e-4 is 140% above 1e-4
    # 4 of 6 cells: flowers' two cells no better than its own rho = 0
    e2_rows, rows = _e2b_fixture(full_dmse=lambda s, k, r: (1e-4 if s == "flowers" else 0.8e-4) if r == 1e-2 else None)
    f = e2b.judge_e2b(rows, e2_rows)["criterion_fidelity"]
    assert f["n_cells_below_own_rho0"] == 4 and f["verdict"] == "does not work"
    # 5 of 6 is enough
    e2_rows, rows = _e2b_fixture(full_dmse=lambda s, k, r: (1e-4 if (s, k) == ("flowers", 4096) else 0.8e-4)
                                 if r == 1e-2 else None)
    assert e2b.judge_e2b(rows, e2_rows)["criterion_fidelity"]["verdict"] == "works"
    # 6 of 6 below own rho = 0, but treehill's R at K = 65,536 is not below 1: own rho = 0 at 3e-4 there
    e2_rows, rows = _e2b_fixture(
        full_dmse=lambda s, k, r: (2e-4 if (s, k) == ("treehill", 65536) else 0.8e-4) if r == 1e-2 else None,
        rho0=lambda s, k: {"measured_test_clamped": repr(3e-4)} if (s, k) == ("treehill", 65536) else {})
    f = e2b.judge_e2b(rows, e2_rows)["criterion_fidelity"]
    assert f["n_cells_below_own_rho0"] == 6 and f["treehill_R_at_max_K"] == pytest.approx(1.0)
    assert not f["treehill_R_below_1"] and f["verdict"] == "does not work"
    # rho_cv = 0: R equals its own rho = 0 value, which is not below it; garden then costs 0%
    e2_rows, rows = _e2b_fixture(odd={0.0: 1e-4, 1e-3: 3e-4, 1e-2: 2e-4, 1e-1: 5e-4})
    f = e2b.judge_e2b(rows, e2_rows)["criterion_fidelity"]
    assert f["n_cells_below_own_rho0"] == 0 and f["verdict"] == "does not work" and f["garden_control_ok"]
    # garden control: exactly 5% above passes, a hair more fails; neither changes the fidelity verdict
    for d, ok in ((1.05e-4, True), (1.0500001e-4, False)):
        e2_rows, rows = _e2b_fixture(
            full_dmse=lambda s, k, r, d=d: (d if s == "garden" else 0.8e-4) if r == 1e-2 else None)
        res = e2b.judge_e2b(rows, e2_rows)
        assert res["verdicts"]["garden_control"] is ok and res["verdicts"]["fidelity"] == "works"
    # E2b's own rho = 0 row missing on stump: incomplete; a missing garden row leaves the verdict alone
    e2_rows, rows = _e2b_fixture(full_dmse=better, drop=[("stump", e2b.FULL, 65536, 0.0)])
    assert e2b.judge_e2b(rows, e2_rows)["verdicts"]["fidelity"] == "incomplete"
    e2_rows, rows = _e2b_fixture(full_dmse=better, drop=[("garden", e2b.FULL, 65536, 0.0)])
    res = e2b.judge_e2b(rows, e2_rows)
    assert res["verdicts"]["fidelity"] == "works" and res["verdicts"]["garden_control"] is None


def test_e2b_reproduction_check():
    """Amendment 10 c: E2b's own rho = 0 full-M row against E2's gn_vq row."""
    e2_rows, rows = _e2b_fixture()
    rep = e2b.judge_e2b(rows, e2_rows)["reproduction_rho0"]
    assert set(rep["cells"]) == {f"{s}/{k}" for s in e2b.SCENES for k in e2b.K_VALUES}
    assert all(v["status"] == "identical" for v in rep["cells"].values()) and rep["flagged"] == []
    cases = {
        ("treehill", 4096): ({"PSNR": repr(23.2005)}, "within_tolerance"),  # 5e-4 dB
        ("treehill", 65536): ({"measured_test_clamped": repr(1.0005e-4)}, "within_tolerance"),
        ("flowers", 4096): ({"PSNR": repr(23.21)}, "not_reproduced"),  # 0.01 dB
        ("flowers", 65536): ({"measured_test_clamped": repr(1.01e-4)}, "not_reproduced"),  # 1% dMSE
        ("stump", 4096): ({"size_bytes": "15000001"}, "within_tolerance"),  # bytes alone
        ("stump", 65536): ({"PSNR": repr(23.3), "m_source": "recomputed"}, "inputs_differ"),
        ("garden", 4096): ({"warm_start_source": "recomputed"}, "inputs_differ"),
    }
    e2_rows, rows = _e2b_fixture()
    for r in rows:
        key = (r["scene"], int(r["n_clusters"]))
        if r["config"] == e2b.FULL and float(r["rho"]) == 0 and key in cases:
            r.update(cases[key][0])
    rep = e2b.judge_e2b(rows, e2_rows)["reproduction_rho0"]
    for (s, k), (_over, status) in cases.items():
        assert rep["cells"][f"{s}/{k}"]["status"] == status, (s, k, rep["cells"][f"{s}/{k}"])
    assert rep["cells"]["garden/65536"]["status"] == "identical"
    assert rep["flagged"] == ["flowers/4096", "flowers/65536"]
    assert rep["cells"]["stump/65536"]["dPSNR"] == pytest.approx(0.1)  # still reported
    assert rep["tolerance"] == {"PSNR_db": 1e-3, "test_dmse_rel": 1e-3}


def test_e2b_spearman_is_reported_not_judged():
    e2_rows, rows = _e2b_fixture(treehill_psnr={1e-2: 23.31}, garden_psnr={1e-2: 23.19},
                                 rho0=lambda s, k: {"measured_test_clamped": repr(6e-4)})
    v = e2b.judge_e2b(rows, e2_rows)["per_scene"]["flowers"]["4096"]
    odd = [4e-4, 3e-4, 2e-4, 5e-4]
    # CV test dMSE is 1.1 x the odd-view score: a perfect rank agreement
    assert v["spearman_odd_vs_cv_test"] == pytest.approx(1.0)
    # Amendment 9's version takes E2's gn_vq row (1e-4) at rho = 0; the own-row version E2b's (6e-4)
    assert v["spearman_odd_vs_full_test"] == pytest.approx(gd.spearman(np.array(odd), np.array([1e-4, 3.6e-4, 2.4e-4, 6e-4])))
    assert v["spearman_odd_vs_full_test_own_rho0"] == pytest.approx(
        gd.spearman(np.array(odd), np.array([6e-4, 3.6e-4, 2.4e-4, 6e-4])))


def test_e2b_check_rows_and_the_job():
    """Only E2b's rows reach the criteria (its scenes, configs and rho grid, rho = 0 full-M rows included
    since Amendment 10 c); the job's scenes, grid, columns and pins are Amendment 10's, and a foreign CSV
    is refused."""
    import csv as _csv
    import re

    import gn_e2_scene as e2job
    import gn_e2b_scene as job

    e2_rows, rows = _e2b_fixture()
    assert e2b.check_rows(rows)["per_scene"]["stump"] == {e2b.CV: 8, e2b.FULL: 8}
    for bad in ({**rows[0], "scene": "train"}, {**rows[0], "config": g2.GNVQ}, {**rows[0], "rho": "0.5"}):
        with pytest.raises(RuntimeError, match="not E2b rows"):
            e2b.check_rows(rows + [bad])
    assert e2b.SCENES == ("treehill", "flowers", "stump", "garden") and "train" not in e2b.SCENES
    assert job.K_VALUES == "4096,65536" and job.VQ_EPS == 1e-2 and job.VQ_MAX_ITERS == 20
    assert job.wanted_rows([4096], list(e2b.RHOS)) == [(e2b.CV, 4096, r) for r in e2b.RHOS] + \
        [(e2b.FULL, 4096, r) for r in e2b.RHOS]
    assert len(job.wanted_rows(list(e2b.K_VALUES), list(e2b.RHOS))) == 16
    assert job.COLUMNS[:6] == ["scene", "config", "n_clusters", "seed", "rho", "metric_views"]
    assert set(e2job.COLUMNS) < set(job.COLUMNS) and "measured_odd_clamped" in job.COLUMNS
    repo = os.path.dirname(os.path.dirname(HERE))
    builder = open(os.path.join(repo, "kaggle", "build_gn_e2b_bench.py"), encoding="utf-8").read()
    pinned = dict(re.findall(r'"(\w+)": \("(?:tandt|mipnerf360)", "\w+", "([0-9a-f]{40})"\)', builder))
    run5 = {r["scene"]: r["ckpt_sha1"] for r in _csv.DictReader(
        open(os.path.join(repo, "kaggle", "run5", "tilequant", "run5_results.csv"), newline=""))}
    assert pinned == {s: run5[s] for s in e2b.SCENES} and list(pinned)[:2] == ["treehill", "garden"]
    with pytest.raises(ValueError, match="not an E2b scene"):
        job.main(["--scene", "train", "--dataset", "tandt", "--benchmark_sh", "x", "--data_root", "x",
                  "--ckpt", "x", "--expected_sha1", "x", "--sort_cache_dir", "x", "--warm_dir", "x",
                  "--gn_cache", "x", "--gn_cache_even", "x", "--work_dir", "x", "--runs_dir", "x",
                  "--out_dir", "x", "--examples_dir", "x"])
    path = os.path.join(repo, "kaggle", "gn_e2", "gn2", "gn2_results_treehill.csv")
    with pytest.raises(RuntimeError, match="not an E2b result file"):
        job.assert_e2b_csv(path)  # E2's own CSV is refused


# --------------------------------------------------------------------------- E2c (Amendment 11)

import e2c  # noqa: E402

_E2C_ODD = {0.0: 5e-4, 1e-3: 4e-4, 1e-2: 2e-4, 1e-1: 3e-4, 3e-1: 3.5e-4, 1.0: 6e-4, 3.0: 7e-4}  # rho_cv = 1e-2
_E2C_DMSE = {g2.UPSTREAM: 4e-4, g2.BASELINE: 3e-4, g2.SCALAR: 2e-4, g2.GNVQ: 1e-4}


def _e2c_fixture(final=None, trace=None, wopa=None, odd=None, final_rho=None, drop=(), final_over=None):
    """E2 rows for the five scenes and E2c rows on top of them.

    E2: upstream_l1, lloyd_wopa_area and lloyd_trace on the base curve (``_g2_curve_rows``), gn_vq at 10%
    fewer bytes; ``trace`` / ``wopa`` map a scene to (byte_factor, dpsnr) for those curves. E2c: per K the 7
    CV rows with odd-view scores ``odd`` (rho -> score, default rho 1e-2 lowest; a callable (scene, k) ->
    dict also works), then the final row at their argmin (or ``final_rho``), equal to E2's gn_vq row unless
    ``final[scene]`` = (byte_factor, dpsnr) against the base curve or ``final_over(scene, k)`` overrides
    fields. ``drop`` removes (scene, config, K, rho) rows, rho None for a final row."""
    e2_rows, rows = [], []
    for s in e2c.SCENES:
        for c in g2.CONFIGS:
            bf, dp = {g2.SCALAR: (trace or {}).get(s, (1.0, 0.0)), g2.BASELINE: (wopa or {}).get(s, (1.0, 0.0)),
                      g2.GNVQ: (0.9, 0.0)}.get(c, (1.0, 0.0))
            for r in _g2_curve_rows(s, c, bf, dp):
                e2_rows.append({**r, "PSNR": repr(r["PSNR"]), "size_bytes": str(r["size_bytes"]),
                                "measured_test_clamped": repr(_E2C_DMSE[c]), "SSIM": "0.8", "LPIPS": "0.2"})
        for k in e2c.K_VALUES:
            sc = odd(s, k) if callable(odd) else (odd or _E2C_ODD)
            for rho in e2c.RHOS:
                rows.append({"scene": s, "config": e2c.CV, "n_clusters": str(k), "seed": "0", "rho": repr(rho),
                             "measured_odd_clamped": repr(sc[rho]), "measured_test_clamped": repr(sc[rho] * 1.1),
                             "size_bytes": "15000000"})
            rho_cv = final_rho if final_rho is not None else min(e2c.RHOS, key=lambda r: (sc[r], r))
            gv = next(r for r in e2_rows if r["scene"] == s and r["config"] == g2.GNVQ and r["n_clusters"] == str(k))
            fr = {**gv, "config": e2c.FINAL, "rho": repr(rho_cv), "train_PSNR": "26.0",
                  "m_source": "restored_cache", "warm_start_source": "e2_work_cache"}
            if final and s in final:
                bf, dp = final[s]
                i = list(e2c.K_VALUES).index(k)
                fr.update(PSNR=repr(_G2_BASE_PSNR[i] + dp), size_bytes=str(int(round(_G2_BASE_BYTES[i] * bf))))
            fr.update((final_over or (lambda s_, k_: {}))(s, k))
            rows.append(fr)

    def key(r):
        return (r["scene"], r["config"], int(r["n_clusters"]), None if r["config"] == e2c.FINAL else float(r["rho"]))

    return e2_rows, [r for r in rows if key(r) not in set(drop)]


def test_e2c_grid_labels_and_selection():
    assert e2c.RHOS == (0.0, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0) and e2c.K_VALUES == g2.K_VALUES
    assert e2c.SCENES == ("bonsai", "counter", "kitchen", "room", "truck")
    assert not set(e2c.SCENES) & (set(g2.DEV) | set(e2b.SCENES) | {"train"})  # no scene a decision used
    assert [e2c.rho_label(r) for r in e2c.RHOS] == ["0", "1e-3", "1e-2", "1e-1", "3e-1", "1", "3"]
    assert e2c.select_rho_cv(_E2C_ODD) == 1e-2
    assert e2c.select_rho_cv({**_E2C_ODD, 1e-1: 2e-4}) == 1e-2  # exact tie: the smaller rho
    assert e2c.select_rho_cv({**_E2C_ODD, 3.0: 1e-5}) == 3.0
    assert e2c.select_rho_cv({r: v for r, v in _E2C_ODD.items() if r != 3.0}) is None
    assert e2c.select_rho_cv({**_E2C_ODD, 1.0: float("nan")}) is None
    assert e2c.on_grid(0.30000000000000004) == 0.3 and e2c.on_grid(0.5) is None


def test_e2c_g2c_every_path():
    """Amendment 11 d: (1) all 5 scenes win against lloyd_trace (G2a's rule), (2) mean BD-rate against
    lloyd_wopa_area <= -5% (Amendment 8's substitutes), (3) BD-PSNR against E2's gn_vq >= -0.01 dB on every
    scene, undefined failing; domain-scaled fit, 9-decimal rounding; incomplete > fail > pass."""
    e2_rows, rows = _e2c_fixture()  # the final curve is E2's gn_vq: 10% fewer bytes than both baselines
    res = e2c.judge_e2c(rows, e2_rows)
    c = res["conditions"]
    assert res["verdict"] == "pass" and res["missing"] == []
    assert c["1_all_win_vs_lloyd_trace"]["n_wins"] == 5 and c["1_all_win_vs_lloyd_trace"]["ok"]
    assert c["2_mean_bd_rate_vs_lloyd_wopa_area"]["mean"] == pytest.approx(-10.0, abs=1e-6)
    assert all(b == pytest.approx(0.0, abs=1e-9) for b in c["3_no_harm_vs_gn_vq"]["bd_psnr"].values())
    v = res["per_scene"]["room"]["vs"][g2.SCALAR]
    assert v["bd_rate"] == g2.bd_rate_scaled(_G2_BASE_BYTES, _G2_BASE_PSNR,
                                             [int(round(b * 0.9)) for b in _G2_BASE_BYTES], _G2_BASE_PSNR)
    assert res["rho_cv"]["truck"] == {str(k): "1e-2" for k in e2c.K_VALUES}
    assert res["n_cells"] == 20 and res["n_cells_rho_cv_above_0"] == 20 and res["n_cells_rho_cv_at_top_of_grid"] == 0
    # (1) fails alone: lloyd_trace 15% cheaper than the base on one scene, so gn_vq_cvfloor loses there
    e2_rows, rows = _e2c_fixture(trace={"counter": (0.85, 0.0)})
    c = e2c.judge_e2c(rows, e2_rows)["conditions"]
    assert not c["1_all_win_vs_lloyd_trace"]["ok"] and c["1_all_win_vs_lloyd_trace"]["per_scene"]["counter"] == "loss"
    assert c["2_mean_bd_rate_vs_lloyd_wopa_area"]["ok"] and c["3_no_harm_vs_gn_vq"]["ok"]
    # (2) fails alone: lloyd_wopa_area only 3% more expensive than the final curve
    e2_rows, rows = _e2c_fixture(wopa={s: (0.93, 0.0) for s in e2c.SCENES})
    res = e2c.judge_e2c(rows, e2_rows)
    c = res["conditions"]
    assert res["verdict"] == "fail" and not c["2_mean_bd_rate_vs_lloyd_wopa_area"]["ok"]
    assert c["1_all_win_vs_lloyd_trace"]["ok"] and c["3_no_harm_vs_gn_vq"]["ok"]
    # (3): exactly 0.01 dB below E2's gn_vq holds, a hair more does not
    for dp, ok in ((-0.01, True), (-0.0100001, False)):
        e2_rows, rows = _e2c_fixture(final={"kitchen": (0.9, dp)})
        res = e2c.judge_e2c(rows, e2_rows)
        c3 = res["conditions"]["3_no_harm_vs_gn_vq"]
        assert c3["per_scene_ok"]["kitchen"] is ok and c3["ok"] is ok and res["verdict"] == ("pass" if ok else "fail")
    # (3): no shared byte range with E2's gn_vq (half the bytes) -> BD-PSNR undefined -> not met
    e2_rows, rows = _e2c_fixture(final={"bonsai": (0.5, 0.0)})
    res = e2c.judge_e2c(rows, e2_rows)
    assert math.isnan(res["conditions"]["3_no_harm_vs_gn_vq"]["bd_psnr"]["bonsai"])
    assert not res["conditions"]["3_no_harm_vs_gn_vq"]["per_scene_ok"]["bonsai"] and res["verdict"] == "fail"
    assert res["conditions"]["1_all_win_vs_lloyd_trace"]["ok"]  # its BD-rate against lloyd_trace is defined
    # (1) with no PSNR overlap: the BD-PSNR decides; (2) takes Amendment 8's substitute
    e2_rows, rows = _e2c_fixture(final={"room": (1.0, 1.0)})
    res = e2c.judge_e2c(rows, e2_rows)
    v = res["per_scene"]["room"]["vs"]
    assert math.isnan(v[g2.SCALAR]["bd_rate"]) and v[g2.SCALAR]["decided_by"] == "bd_psnr" and v[g2.SCALAR]["win"]
    assert v[g2.BASELINE]["mean_term_source"] == "substitute_a"
    assert v[g2.BASELINE]["mean_term"] == pytest.approx(-(1 - _G2_BASE_BYTES[0] / _G2_BASE_BYTES[-1]) * 100)
    assert res["conditions"]["2_mean_bd_rate_vs_lloyd_wopa_area"]["terms"]["room"]["source"] == "substitute_a"


def test_e2c_incomplete_and_the_final_rows_rho():
    # a missing final row, a missing CV row, and a final row at a rho its CV rows do not select
    cases = (
        ([("truck", e2c.FINAL, 16384, None)], None, "truck gn_vq_cvfloor K=16384"),
        ([("room", e2c.CV, 4096, 3.0)], None, "room gn_vq_cvfloor_cv K=4096 rho=3"),
        ((), lambda s, k: {"rho": repr(1e-1)} if (s, k) == ("bonsai", 1024) else {}, "the CV rows select 1e-2"),
    )
    for drop, over, text in cases:
        e2_rows, rows = _e2c_fixture(drop=drop, final_over=over)
        res = e2c.judge_e2c(rows, e2_rows)
        assert res["verdict"] == "incomplete" and any(text in m for m in res["missing"]), res["missing"]
        assert not res["conditions"]["1_all_win_vs_lloyd_trace"]["ok"]
        assert not res["conditions"]["3_no_harm_vs_gn_vq"]["ok"]
    # a missing E2 gate comparator is incomplete; a missing upstream_l1 row (reported only) is not
    e2_rows, rows = _e2c_fixture()
    no_trace = [r for r in e2_rows
                if not (r["scene"] == "kitchen" and r["config"] == g2.SCALAR and r["n_clusters"] == "4096")]
    assert e2c.judge_e2c(rows, no_trace)["verdict"] == "incomplete"
    no_up = [r for r in e2_rows if not (r["scene"] == "kitchen" and r["config"] == g2.UPSTREAM)]
    res = e2c.judge_e2c(rows, no_up)
    assert res["verdict"] == "pass" and g2.UPSTREAM not in res["per_scene"]["kitchen"]["vs"]


def test_e2c_reported_items():
    """Amendment 11 e: rho_cv and the top of the grid, dMSE ratios, LPIPS / SSIM changes, bytes, the CV
    Spearman, the reproduction at rho_cv = 0, the sign and monotonicity flags; none changes the verdict."""
    def top(s, k):
        return {**_E2C_ODD, 3.0: 1e-5} if s == "room" else _E2C_ODD

    e2_rows, rows = _e2c_fixture(odd=top, final_over=lambda s, k: {
        "measured_test_clamped": repr(0.8e-4), "LPIPS": "0.201", "SSIM": "0.799"})
    res = e2c.judge_e2c(rows, e2_rows)
    assert res["verdict"] == "pass" and res["n_cells_rho_cv_at_top_of_grid"] == 4
    cell = res["cells"]["room"]["65536"]
    assert cell["rho_cv"] == 3.0 and cell["rho_cv_at_top_of_grid"] and cell["rho_cv_label"] == "3"
    assert cell["test_dmse_over_gn_vq"] == pytest.approx(0.8) and cell["test_dmse_over_lloyd_trace"] == pytest.approx(0.4)
    assert cell["dLPIPS_vs_gn_vq"] == pytest.approx(0.001) and cell["dSSIM_vs_gn_vq"] == pytest.approx(-0.001)
    assert cell["bytes_ratio"][g2.GNVQ] == 0.0 and cell["bytes_ratio"][g2.SCALAR] == pytest.approx(-0.1, abs=1e-6)
    assert cell["spearman_cv_odd_vs_cv_test"] == pytest.approx(1.0)  # CV test dMSE is 1.1 x the odd score
    assert cell["reproduction_rho0"]["status"] == "not_applicable"
    flags = res["per_scene"]["room"]["vs"][g2.SCALAR]
    assert not flags["sign_disagreement"] and flags["new_rises_with_K"] and flags["ref_rises_with_K"]
    # rho_cv = 0: the final row is E2's gn_vq run again, identical here; a 0.01 dB change is flagged
    zero = {**_E2C_ODD, 0.0: 1e-5}
    e2_rows, rows = _e2c_fixture(odd=zero)
    res = e2c.judge_e2c(rows, e2_rows)
    assert res["n_cells_rho_cv_above_0"] == 0 and res["verdict"] == "pass"
    assert all(v["status"] == "identical" for v in res["reproduction_rho0"]["cells"].values())
    e2_rows, rows = _e2c_fixture(odd=zero, final_over=lambda s, k: {"PSNR": repr(_G2_BASE_PSNR[0] + 0.01)}
                                 if (s, k) == ("truck", 1024) else {})
    rep = e2c.judge_e2c(rows, e2_rows)["reproduction_rho0"]
    assert rep["cells"]["truck/1024"]["status"] == "not_reproduced" and rep["flagged"] == ["truck/1024"]


def test_e2c_check_rows_and_the_job(tmp_path):
    """Only E2c's rows reach G2c; the job's scenes, grid, columns and pins are Amendment 11's; E2's and
    E2b's CSVs are refused; E2's inputs are required before any download."""
    import csv as _csv
    import re

    import gn_e2b_scene as e2bjob
    import gn_e2c_scene as job

    e2_rows, rows = _e2c_fixture()
    assert e2c.check_rows(rows)["per_scene"]["room"] == {e2c.CV: 28, e2c.FINAL: 4}
    for bad in ({**rows[0], "scene": "garden"}, {**rows[0], "config": e2b.CV}, {**rows[0], "rho": "0.5"},
                {**rows[0], "rho": ""}):
        with pytest.raises(RuntimeError, match="not E2c rows"):
            e2c.check_rows(rows + [bad])
    assert job.K_VALUES == "1024,4096,16384,65536" and job.VQ_EPS == 1e-2 and job.VQ_MAX_ITERS == 20
    assert job.wanted_rows([4096], list(e2c.RHOS)) == [(e2c.CV, 4096, r) for r in e2c.RHOS] + [(e2c.FINAL, 4096, None)]
    assert len(job.wanted_rows(list(e2c.K_VALUES), list(e2c.RHOS))) == 32
    assert job.COLUMNS[:len(e2bjob.COLUMNS)] == e2bjob.COLUMNS and job.COLUMNS[-2:] == ["rho_cv", "cv_odd_scores"]
    assert job.row_key({"config": e2c.FINAL, "n_clusters": "4096", "rho": "0.1"}) == (e2c.FINAL, 4096, None)
    repo = os.path.dirname(os.path.dirname(HERE))
    builder = open(os.path.join(repo, "kaggle", "build_gn_e2c_bench.py"), encoding="utf-8").read()
    pinned = dict(re.findall(r'"(\w+)": \("(?:tandt|mipnerf360)", "\w+", "([0-9a-f]{40})"\)', builder))
    run5 = {r["scene"]: r["ckpt_sha1"] for r in _csv.DictReader(
        open(os.path.join(repo, "kaggle", "run5", "tilequant", "run5_results.csv"), newline=""))}
    assert pinned == {s: run5[s] for s in e2c.SCENES} and "ALLOW_WITHOUT" not in builder
    prereg = open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read()
    a11 = prereg[prereg.index("## Amendment 11"):]
    assert dict(re.findall(r"\| (\w+) \| [^|]+ \| `([0-9a-f]{40})` \|", a11)) == pinned
    with pytest.raises(ValueError, match="not an E2c scene"):
        job.main(["--scene", "treehill", "--dataset", "mipnerf360", "--benchmark_sh", "x", "--data_root", "x",
                  "--ckpt", "x", "--expected_sha1", "x", "--sort_cache_dir", "x", "--warm_dir", "x",
                  "--gn_cache", "x", "--gn_cache_even", "x", "--work_dir", "x", "--runs_dir", "x",
                  "--out_dir", "x", "--examples_dir", "x"])
    for path in (os.path.join(repo, "kaggle", "gn_e2", "gn2", "gn2_results_room.csv"),
                 os.path.join(repo, "kaggle", "gn_e2b", "gn2b", "gn2b_results_garden.csv")):
        with pytest.raises(RuntimeError, match="not an E2c result file"):
            job.assert_e2c_csv(path)
    args = argparse.Namespace(gn_cache=str(tmp_path / "none.pt"), warm_dir=str(tmp_path), n_clusters=65536, seed=0)
    with pytest.raises(RuntimeError, match="MISSING E2 INPUT"):
        job.check_inputs_exist(args, [1024, 65536])
    (tmp_path / "e2_kmeans").mkdir()
    (tmp_path / "e2_kmeans" / "lloyd_wopa_area_s0.pt").write_bytes(b"")
    (tmp_path / "none.pt").write_bytes(b"")
    with pytest.raises(RuntimeError, match="K=1024") as exc:
        job.check_inputs_exist(args, [1024, 65536])
    assert "K=65536" not in str(exc.value)  # E2's copied run-4 cache covers K = 65,536


def test_findings_section_11_numbers_recheck_from_the_repo():
    import check_s11

    res = check_s11.run()
    assert res["fails"] == [] and res["n_numbers"] > 100


def test_findings_section_12_numbers_recheck_from_the_repo():
    import check_s12

    res = check_s12.run()
    assert res["fails"] == [] and res["n_numbers"] > 50


# --------------------------------------------------------------------------------- E3p (Amendment 12)


def _e3p_problem(n=2100, n_coded=2025, k=32, seed=5):
    """A problem shaped like an INRIA scene: n splats of which the codec keeps n_coded (a square), in a
    permuted order, two unsorted metrics (M_even, M) and a warm start in the sorted order."""
    g = torch.Generator().manual_seed(seed)
    shn = torch.randn(n, 15, 3, generator=g) * 0.3 + 0.2
    mats = []
    for s in (seed, seed + 1):
        a = torch.randn(n, 15, 15, generator=torch.Generator().manual_seed(s), dtype=torch.float64)
        rank = torch.arange(n) % 16
        a = a * (torch.arange(15)[None, None, :] < rank[:, None, None])
        mats.append(gm.pack(a @ a.transpose(1, 2)).float())
    order = torch.randperm(n, generator=g)[:n_coded]
    x = shn[order].reshape(n_coded, 45).contiguous()
    C0 = (x[torch.randperm(n_coded, generator=g)[:k]] + 0.05 * torch.randn(k, 45, generator=g)).clamp(-0.4, 0.8)
    L0 = torch.cdist(x, C0).argmin(dim=1)
    return shn, {"even": mats[0], "full": mats[1]}, order, x, C0, L0


def test_e3p_metric_store_is_bit_identical_to_e2cs_path():
    """Amendment 12 a: one device copy of M changes no number. For every rho of the grid and both
    metrics, E2c's path (``M[order]`` copies, ``e2b.floored_metric`` on the whole tensor, the unfloored
    sorted copy in ``report_metrics``, ``predicted_dmse`` on the unsorted tensor) and metric_store's (host
    metrics, one buffer filled in slices that do not divide the problem, ``HostMetric`` reads) give the same
    buffer, codebook, labels, report, P and lifted check, bit for bit."""
    import e2c
    import metric_store as ms

    shn, Ms, order, x, C0, L0 = _e3p_problem()
    px = {"even": 5000, "full": 9000}
    kw = dict(max_iters=3, rel_tol=0.0, eps=1e-2, topk_at_iter=1, topk=8, log=None)
    store = ms.MetricStore("cpu", order, slice_rows=97)  # 2,025 rows: 20 full slices and a remainder
    for kind, M in Ms.items():
        store.add(kind, M)
    assert store.host["even"] is Ms["even"]  # a host tensor is kept, not copied
    old_sorted = {kind: M[order] for kind, M in Ms.items()}
    for kind in ("even", "full"):
        for rho in e2c.RHOS:
            Mf_old = e2b.floored_metric(old_sorted[kind], rho)
            Mf_new = store.floored(kind, rho)
            assert torch.equal(Mf_new, Mf_old), (kind, rho)
            a = vq.gn_vq(x, C0, L0, Mf_old, px[kind], report_metrics={"M": (old_sorted[kind], px[kind])}, **kw)
            b = vq.gn_vq(x, C0, L0, Mf_new, px[kind], report_metrics={"M": (store.sorted(kind), px[kind])}, **kw)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (kind, rho)
            assert json.dumps(a[2], sort_keys=True) == json.dumps(b[2], sort_keys=True), (kind, rho)
            shn_q = shn.clone()
            shn_q[order] = vq.quantized_codebook(b[0])[0][b[1]].view(-1, 15, 3)
            delta = (shn - shn_q).view(-1, 15, 3)
            for chunk in (262144, 333):
                assert gd.predicted_dmse(Ms[kind], delta, px[kind], chunk) == \
                    gd.predicted_dmse(store.unsorted(kind), delta, px[kind], chunk)
            ca = gd.lifted_check(x, Mf_old, C0, n_sample=400, seed=0)
            cb = gd.lifted_check(x, Mf_new, C0, n_sample=400, seed=0)
            assert ca == cb, (kind, rho)
    assert store.device_bytes() == order.numel() * 120 * 4  # one [n_coded, 120] float32 buffer
    assert store.host_bytes() == {k: v.numel() * 4 for k, v in Ms.items()}
    store.release()
    assert store.device_bytes() == 0


def test_e3p_host_metric_reads_slices_only():
    import metric_store as ms

    M = torch.arange(60 * 120, dtype=torch.float32).reshape(60, 120)
    idx = torch.randperm(60, generator=torch.Generator().manual_seed(0))[:49]
    h = ms.HostMetric(M, "cpu", idx)
    assert h.shape == (49, 120) and len(h) == 49 and h.device == torch.device("cpu")
    assert torch.equal(h[10:30], M[idx[10:30]]) and torch.equal(h[40:1000], M[idx[40:]])
    assert torch.equal(ms.HostMetric(M, "cpu")[5:9], M[5:9])
    for bad in (slice(0, 10, 2), 3, idx):
        with pytest.raises(TypeError):
            h[bad]
    with pytest.raises(ValueError):
        ms.HostMetric(M.to("meta"), "cpu")
    # quad_form over a HostMetric equals quad_form over the tensor, in several chunks
    d = torch.randn(49, 15, 3, generator=torch.Generator().manual_seed(1))
    Mp = gm.pack(torch.randn(60, 15, 15, generator=torch.Generator().manual_seed(2)).pow(2)).float()
    assert torch.equal(gd.quad_form(Mp[idx], d, chunk=7), gd.quad_form(ms.HostMetric(Mp, "cpu", idx), d, chunk=7))


def _sha1(data: bytes) -> str:
    import hashlib

    return hashlib.sha1(data).hexdigest()


def _e3p_zip(tmp_path, n=300):
    """A local archive laid out like INRIA's (zip64 records forced on the .ply), with the pins zipfile itself
    reports for it: an independent reading of the same directory."""
    import zipfile

    import e3p_inria as ei

    g = torch.Generator().manual_seed(7)
    splats = {"means": torch.randn(n, 3, generator=g), "quats": torch.randn(n, 4, generator=g),
              "scales": torch.randn(n, 3, generator=g) - 3, "opacities": torch.randn(n, generator=g),
              "sh0": torch.randn(n, 1, 3, generator=g), "shN": torch.randn(n, 15, 3, generator=g)}
    ply = tmp_path / "src.ply"
    ei.write_inria_ply(str(ply), splats)
    cfg = ("Namespace(eval=True, images='images_4', model_path='./eval/bicycle', resolution=1, sh_degree=3, "
           "source_path='x', white_background=False)")
    cams = json.dumps([{"id": 0, "img_name": "a", "width": 8, "height": 6, "position": [0, 0, 0],
                        "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "fx": 5.0, "fy": 5.0}])
    path = tmp_path / "models.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bonsai/cfg_args", "Namespace(eval=True)")
        z.writestr("bicycle/cameras.json", cams)
        z.writestr("bicycle/cfg_args", cfg)
        with z.open("bicycle/point_cloud/iteration_30000/point_cloud.ply", "w", force_zip64=True) as f:
            f.write(ply.read_bytes())
    members = {}
    with zipfile.ZipFile(path) as z:
        for kind, name in (("ply", "bicycle/point_cloud/iteration_30000/point_cloud.ply"),
                           ("cameras", "bicycle/cameras.json"), ("cfg_args", "bicycle/cfg_args")):
            i = z.getinfo(name)
            members[kind] = dict(name=name, header_offset=i.header_offset, compress_size=i.compress_size,
                                 file_size=i.file_size, crc32=i.CRC, method=i.compress_type)
    return path, members, splats


def test_e3p_fetch_checks_the_directory_and_every_member(tmp_path):
    import e3p_inria as ei

    path, members, splats = _e3p_zip(tmp_path)
    url, size = f"file://{path}", os.path.getsize(path)
    reader = ei.RangeReader(url)
    d = ei.read_directory(reader)
    pins = {k: d[k] for k in ("n_entries", "cd_offset", "cd_size")}
    assert d["n_entries"] == 4 and ei.check_directory(d, members, size, pins) == []
    for pin in members.values():  # the directory reader agrees with zipfile on every pinned field
        assert {k: d["entries"][pin["name"]][k] for k in pin if k != "name"} == {k: v for k, v in pin.items() if k != "name"}
    out = tmp_path / "out"
    rec = ei.fetch_scene(url, "bicycle", str(out), members, size, pins)
    for kind, r in rec["members"].items():
        data = (out / ei.FILE_NAMES[kind]).read_bytes()
        assert r["source"] == "fetched" and r["bytes"] == len(data) == members[kind]["file_size"]
        assert r["sha1"] == _sha1(data) and r["crc32"] == f"{members[kind]['crc32']:08x}"
    got, info = ei.read_inria_ply(str(out / "point_cloud.ply"), 300)
    assert info["n_splats"] == 300 and all(torch.equal(got[k], splats[k].reshape(got[k].shape)) for k in got)
    # a second fetch keeps the files (their size and CRC32 checked)
    again = ei.fetch_scene(url, "bicycle", str(out), members, size, pins)
    assert all(r["source"] == "present" for r in again["members"].values())
    # any pin that differs stops everything before a member is fetched
    for field, val in (("crc32", 1), ("header_offset", 5), ("file_size", 9)):
        bad = {**members, "cfg_args": {**members["cfg_args"], field: val}}
        with pytest.raises(RuntimeError, match="INRIA ARCHIVE MISMATCH"):
            ei.fetch_scene(url, "bicycle", str(tmp_path / "x"), bad, size, pins)
        assert not (tmp_path / "x").exists()
    with pytest.raises(RuntimeError, match="archive size"):
        ei.fetch_scene(url, "bicycle", str(tmp_path / "x"), members, 1, pins)
    # a member whose bytes do not inflate to the pinned CRC32 is not kept
    with pytest.raises(RuntimeError, match="CRC32"):
        ei.fetch_member(reader, {**members["cameras"], "crc32": members["cameras"]["crc32"] ^ 1},
                        str(tmp_path / "c.json"))
    assert not (tmp_path / "c.json").exists() and not (tmp_path / "c.json.part").exists()
    with pytest.raises(RuntimeError, match="local header"):
        ei.fetch_member(reader, {**members["cameras"], "name": "bicycle/other"}, str(tmp_path / "c.json"))


def test_e3p_ply_layout_cfg_args_and_protocol_ii_helpers(tmp_path):
    import e3p_inria as ei

    # INRIA's f_rest is channel-major: coefficient k of channel c is f_rest_{c * 15 + k}
    n = 5
    shn = torch.arange(n * 45, dtype=torch.float32).reshape(n, 15, 3)
    s = {"means": torch.zeros(n, 3), "quats": torch.ones(n, 4), "scales": torch.zeros(n, 3),
         "opacities": torch.zeros(n), "sh0": torch.zeros(n, 1, 3), "shN": shn}
    p = str(tmp_path / "p.ply")
    ei.write_inria_ply(p, s)
    raw = np.fromfile(p, dtype="<f4", offset=os.path.getsize(p) - n * 248).reshape(n, 62)
    rest = ei.PLY_PROPERTIES.index("f_rest_0")
    assert raw[1, rest + 2 * 15 + 4] == float(shn[1, 4, 2])
    assert torch.equal(ei.read_inria_ply(p)[0]["shN"], shn)
    with pytest.raises(RuntimeError, match="pinned 6"):
        ei.read_inria_ply(p, 6)
    assert len(ei.PLY_PROPERTIES) == 62 and ei.PLY_PROPERTIES[54:58] == ["opacity", "scale_0", "scale_1", "scale_2"]
    cfg = ei.parse_cfg_args("Namespace(eval=True, images='images_4', model_path='./eval/bicycle', resolution=1, "
                            "sh_degree=3, source_path='f:/x', white_background=False)")
    assert ei.check_cfg_args(cfg, ei.CFG_ARGS["bicycle"]) == []
    assert ei.check_cfg_args(cfg, ei.CFG_ARGS["train"]) == ["images='images_4', expected 'images'"]
    # INRIA's loadCam sizes
    assert ei.inria_image_size(1237, 822, 1) == (1237, 822) and ei.inria_image_size(4946, 3286, 4) == (1236, 822)
    assert ei.inria_image_size(1959, 1090, -1) == (1600, 890) and ei.inria_image_size(980, 545, -1) == (980, 545)
    # save_image's rounding: values land on k / 255, halves round up, the range is clamped
    q = ei.quantize_8bit(torch.tensor([0.0, 1.0, -0.2, 1.3, 0.5 / 255, 0.49 / 255, 100.5 / 255]))
    assert torch.equal(q * 255, torch.tensor([0.0, 255.0, 0.0, 255.0, 1.0, 0.0, 101.0]))


def test_e3p_camera_frame_and_split_checks():
    import e3p_inria as ei

    names = [f"im{i:03d}.JPG" for i in range(17)]
    c2w = []
    for i in range(17):
        m = np.eye(4)
        m[:3, 3] = [i, 2.0 * i, -1.0]
        c2w.append(m)
    test = [i for i in range(17) if i % 8 == 0]
    listed = test + [i for i in range(17) if i % 8]  # INRIA writes the test cameras first
    cams = [{"img_name": f"im{i:03d}", "position": c2w[i][:3, 3].tolist(), "rotation": c2w[i][:3, :3].tolist()}
            for i in listed]
    r = ei.camera_frame_check(names, c2w, cams)
    assert r["pass"] and r["n_matched"] == 17 and r["max_position_diff"] == 0.0
    shifted = [dict(c, position=[v * 1.01 for v in c["position"]]) for c in cams]
    assert not ei.camera_frame_check(names, c2w, shifted)["pass"]
    assert not ei.camera_frame_check(names[:-1], c2w[:-1], cams)["pass"]  # every camera matched both ways
    assert ei.split_check(names, test, cams)["equals_cameras_json_head"]
    assert not ei.split_check(names, test, cams[1:] + cams[:1])["equals_cameras_json_head"]


def test_e3p_pins_and_amendment_12():
    """The job's pins are Amendment 12's table; each .ply is its header plus 248 bytes per splat; the
    published PSNRs are the paper's."""
    import re

    import e3p_inria as ei

    repo = os.path.dirname(os.path.dirname(HERE))
    prereg = open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read()
    a12 = prereg[prereg.index("## Amendment 12"):prereg.index("## Amendment 13")]  # (Amendment 15 i pins other scenes)
    rx = r"\| `([\w/.]+)` \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \| `([0-9a-f]{8})` \|"
    table = {m[0]: tuple(int(v.replace(",", "")) for v in m[1:4]) + (int(m[4], 16),) for m in re.findall(rx, a12)}
    pins = {p["name"]: (p["header_offset"], p["compress_size"], p["file_size"], p["crc32"])
            for s in ei.MEMBERS.values() for p in s.values()}
    assert table == pins and len(pins) == 6 and set(ei.MEMBERS) == {"bicycle", "train"}
    assert f"{ei.ARCHIVE_BYTES:,}" in a12 and all(p["method"] == 8 for s in ei.MEMBERS.values() for p in s.values())
    for s, n in ei.N_SPLATS.items():
        assert ei.MEMBERS[s]["ply"]["file_size"] == 1525 + len(str(n)) + 248 * n
    assert ei.PUBLISHED_PSNR == {"bicycle": 25.246, "train": 21.097}
    assert "Table 5" in ei.PUBLISHED_SOURCE["bicycle"] and "Table 8" in ei.PUBLISHED_SOURCE["train"]


def _raise(e):
    raise e


def test_e3p_job_constants_steps_and_refusals():
    import e2c
    import gn_e2c_scene as e2cjob
    import gn_e3p_scene as job

    assert job.K == 65536 and job.RHOS == e2c.RHOS and job.VQ_EPS == 1e-2 and job.VQ_MAX_ITERS == 20
    assert set(job.SCENES) == {"bicycle", "train"}  # Amendment 12 a: development scenes only
    assert job.COLUMNS[:len(e2cjob.COLUMNS)] == e2cjob.COLUMNS and len(set(job.COLUMNS)) == len(job.COLUMNS)
    w = job.wanted_rows(65536, list(e2c.RHOS))
    assert w[:3] == [("uncompressed", 0, None), ("upstream_l1", 65536, None), ("lloyd_wopa_area", 65536, None)]
    assert w[3:10] == [(e2c.CV, 65536, r) for r in e2c.RHOS] and w[-1] == (e2c.FINAL, 65536, None) and len(w) == 11
    assert job.row_key({"config": e2c.CV, "n_clusters": "65536", "rho": "0.01"}) == (e2c.CV, 65536, 0.01)
    assert job.row_key({"config": "uncompressed", "n_clusters": "0", "rho": ""}) == ("uncompressed", 0, None)
    for scene in ("bonsai", "truck", "garden", "drjohnson"):
        with pytest.raises(ValueError, match="not an E3p scene"):
            job.main(["--scene", scene, "--benchmark_sh", "x", "--data_root", "x", "--inria_dir", "x",
                      "--gn_cache_dir", "x", "--work_dir", "x", "--runs_dir", "x", "--out_dir", "x",
                      "--examples_dir", "x"])
    repo = os.path.dirname(os.path.dirname(HERE))
    with pytest.raises(RuntimeError, match="not an E3p result file"):
        job.assert_e3p_csv(os.path.join(repo, "kaggle", "gn_e2c", "gn2c", "gn2c_results_room.csv"))
    # an out-of-memory error is recorded with where it happened and the job goes on; anything else stops it
    meta, saves = {}, []
    steps = job.Steps(meta, "cpu", lambda: saves.append(1))
    oom = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    assert steps.run("a", lambda: 3) == 3 and steps.run("b", lambda: _raise(oom)) is None
    assert steps.run("c", lambda: _raise(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED"))) is None
    with pytest.raises(ValueError):
        steps.run("d", lambda: _raise(ValueError("a bug")))
    steps.skip("e", "needs b")
    got = {r["name"]: r for r in meta["steps"]}
    assert [r["status"] for r in meta["steps"]] == ["ok", "oom", "oom", "error", "skipped"] and len(saves) == 5
    assert got["b"]["where"][-1].startswith("test_gn.py:") and "Tried to allocate" in got["b"]["error"]
    assert got["a"]["time_s"] >= 0 and "cuda_peak" not in got["a"]  # no device memory on the CPU
    assert job.is_oom(MemoryError()) and not job.is_oom(RuntimeError("shape mismatch"))


def test_e3p_timed_writer_equals_e0s_writer(tmp_path):
    """E3p's writer is E0's with timers: the same files byte for byte and the same decoded splats."""
    import gn_e0_scene as e0job
    import gn_e3p_scene as job

    g = torch.Generator().manual_seed(4)
    n, k = 1024, 16
    s = {"means": torch.randn(n, 3, generator=g), "quats": torch.randn(n, 4, generator=g),
         "scales": torch.randn(n, 3, generator=g) - 3, "opacities": torch.randn(n, generator=g),
         "sh0": torch.randn(n, 1, 3, generator=g), "shN": torch.randn(n, 15, 3, generator=g) * 0.2}
    C = torch.randn(k, 45, generator=g) * 0.2
    L = torch.randint(0, k, (n,), generator=g)
    a = e0job.write_and_decode(str(tmp_path / "a"), s, C, L)
    b = job.write_and_decode_timed(str(tmp_path / "b"), s, C, L)
    names = sorted(os.listdir(tmp_path / "a"))
    assert names == sorted(os.listdir(tmp_path / "b"))
    assert all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in names)
    assert a["files"] == b["files"] and a["npz_members"] == b["npz_members"]
    drop = {"zip_bytes"}  # zip -r stores the run directory's path, which differs (a vs b)
    assert {k_: v for k_, v in a["sizes"].items() if k_ not in drop} == {k_: v for k_, v in b["sizes"].items() if k_ not in drop}
    assert all(torch.equal(a["decoded"][k_], b["decoded"][k_]) for k_ in a["decoded"])
    assert b["encode_time_s"] > 0 and b["decode_time_s"] > 0


# ------------------------------------------------ direct_distance chunked over splats (2026-09-28, before E3p)


def _direct_distance_unchunked(x, M, C, labels, chunk=262144):
    """``diagnostics.direct_distance`` as it was through E2c: the float64 difference for all splats at once."""
    delta = gd._x3(x).double() - gd._x3(C).double()[labels]
    return gd.quad_form(M, delta, chunk)


def test_direct_distance_chunked_over_splats_is_bit_identical():
    """The float64 difference built chunk by chunk (now) against built for all splats at once (through E2c):
    bit-identical, on 2,003 splats (no chunk below except 1 and 2,003 divides it) with M_i of every rank 0-15,
    zero included, for chunks from 1 splat to more than N, for both input layouts and through HostMetric.

    Both versions evaluate quad_form's einsum over the same chunks (the ``chunk`` argument), which is what
    makes this exact. It has to be the same chunks: on this machine quad_form's einsum itself can move a
    splat's distance by 1 ulp with the splat's position inside its chunk (measured 2026-09-28: chunks of 1, 3,
    7 and 333 differ from one chunk of 2,003 by up to 2.05e-16 relative, in the old code as much as in the new).
    The job's default chunk, 262,144, is quad_form's default, so E2c's and E3p's chunks are the ones E2c had."""
    import metric_store as ms

    n, k = 2003, 64
    x, M, C = _problem(n=n, k=k, seed=3)
    rank0 = gm.trace_packed(M) == 0
    assert bool(rank0.any()) and bool((~rank0).any())
    labels = torch.randint(0, k, (n,), generator=torch.Generator().manual_seed(9))
    whole = _direct_distance_unchunked(x, M, C, labels)  # the default chunk: one chunk at this N
    assert torch.equal(gd.direct_distance(x, M, C, labels), whole)
    assert torch.equal(whole[rank0], torch.zeros(int(rank0.sum()), dtype=torch.float64))
    for chunk in (1, 2, 7, 333, 1000, 2002, 2003, 4096, 262144):
        got = gd.direct_distance(x, M, C, labels, chunk)
        assert got.dtype == torch.float64 and got.shape == (n,)
        want = _direct_distance_unchunked(x, M, C, labels, chunk)
        assert torch.equal(got, want), chunk
        assert torch.equal(gd.direct_distance(x.view(n, 15, 3), M, C.view(k, 15, 3), labels, chunk), want)
        assert torch.allclose(got, whole, rtol=1e-15, atol=0)  # other boundaries: within an ulp, not exact
    order = torch.randperm(n, generator=torch.Generator().manual_seed(2))[:1936]
    host = ms.HostMetric(M, "cpu", order)
    assert torch.equal(gd.direct_distance(x[order], host, C, labels[order], 97),
                       _direct_distance_unchunked(x[order], M[order], C, labels[order], 97))


def test_direct_distance_chunking_changes_nothing_downstream(monkeypatch):
    """GN-VQ's codebook, labels and report, the lifted check, gn_objective, the clusters' objectives and the
    exact assignment with the new direct_distance equal E2c's code path, bit for bit, at the default chunk and
    at 333 (six chunks and a remainder, both versions chunked alike)."""
    import functools

    x, M, C, labels = _vq_problem(n=2003, k=48)
    kw = dict(total_pixels=1000, max_iters=4, rel_tol=0.0, eps=1e-2, topk_at_iter=1, topk=8, log=None)
    new_fn = gd.direct_distance
    for chunk in (262144, 333):
        outs = {}
        for mode, fn in (("old", functools.partial(_direct_distance_unchunked, chunk=chunk)),
                         ("new", functools.partial(new_fn, chunk=chunk))):
            monkeypatch.setattr(gd, "direct_distance", fn)
            F = e2b.floored_metric(M, 1e-2)
            C1, L1, rep = vq.gn_vq(x, C, labels, F, report_metrics={"M": (M, 1000)}, **kw)
            chk = gd.lifted_check(x, F, C, n_sample=300, seed=0)
            outs[mode] = (C1, L1, json.dumps(rep, sort_keys=True), json.dumps(chk, sort_keys=True),
                          gd.gn_objective(x, C1, L1, M, 1000), vq.cluster_objectives(x, L1, F, C1, C1.shape[0]),
                          gd.assign_exact(x, F, C1, L1))
        a, b = outs["old"], outs["new"]
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2] and a[3] == b[3], chunk
        assert a[4] == b[4] and torch.equal(a[5], b[5]) and torch.equal(a[6][0], b[6][0]) and a[6][1] == b[6][1]


def test_chunked_difference_keeps_p_bit_identical():
    """E3p's P reads its difference one quad_form chunk at a time (metric_store.ChunkedDifference): the same
    value as the full [N, 15, 3] difference, bit for bit, for every chunk, also through HostMetric."""
    import metric_store as ms

    n = 2003
    g = torch.Generator().manual_seed(12)
    a, b = torch.randn(n, 15, 3, generator=g), torch.randn(n, 15, 3, generator=g)
    _, M, _ = _problem(n=n, k=8, seed=4)
    full = (a - b).view(-1, 15, 3)
    lazy = ms.ChunkedDifference(a, b, (15, 3))
    assert len(lazy) == n and torch.equal(lazy[5:900], full[5:900])
    for chunk in (7, 333, 2003, 262144):
        want = gd.predicted_dmse(M, full, 777, chunk)
        assert gd.predicted_dmse(M, lazy, 777, chunk) == want
        assert gd.predicted_dmse(ms.HostMetric(M, "cpu"), lazy, 777, chunk) == want
    with pytest.raises(TypeError):
        lazy[3]
    with pytest.raises(ValueError):
        ms.ChunkedDifference(a, b[:-1])


# --------------------------------------------------------------------------------- E3q (Amendment 13)


def _fake_commands(fail=None, plyfile_ok=True, scatter_source=False, int_error=False, commit=None):
    """A stand-in for e3q_c3dgs.run_command: records each command and answers like the real tools would."""
    import e3q_c3dgs as c3

    calls = []
    commit = commit or c3.C3DGS_COMMIT

    def run(cmd, cwd=None, env=None, timeout=None):
        calls.append({"cmd": cmd, "env": dict(env or {})})
        text, code = "ok\n", 0
        if "rev-parse HEAD" in cmd:
            text = "" if not any("git clone" in c["cmd"] for c in calls) else commit + "\n"
            code = 0 if text else 128
        elif "submodule status" in cmd:
            text = " 673a963a0f1eb82f5fcef00b7b873371555e5814 submodules/diff-gaussian-rasterization/third_party/glm\n"
        elif "PLYFILE_OK" in cmd:
            ok = plyfile_ok or "-U plyfile" in " ".join(c["cmd"] for c in calls)
            text, code = ("PLYFILE_OK 1.1\n", 0) if ok else ("AttributeError: module 'numpy' has no attribute\n", 1)
        elif "torch-scatter" in cmd:
            text = "Building wheel for torch-scatter (setup.py)\n" if scatter_source else "Using cached torch_scatter-2.1.2.whl\n"
        elif "diff-gaussian-rasterization" in cmd and int_error and "NVCC_APPEND_FLAGS" not in (env or {}):
            text, code = "rasterizer_impl.h:39: error: 'uint32_t' was not declared in this scope\n", 1
        elif "C3DGS_IMPORTS" in cmd:
            text = "C3DGS_IMPORTS " + json.dumps({m: {"ok": True} for m in c3.IMPORTS}) + "\n"
        if fail and fail in cmd:
            text, code = "ERROR: failed\n", 1
        return {"cmd": cmd, "cwd": cwd, "returncode": code, "time_s": 0.01, "tail": text.splitlines()[-60:],
                "output_lines": 1, "_text": text}

    return run, calls


def test_e3q_build_records_every_step_and_the_two_fallbacks(monkeypatch, tmp_path):
    """Amendment 13 b: --no-deps on every pip install, the README deviations recorded, and each fallback used
    only when its trigger occurs and then recorded; a failed step stops the build there."""
    import e3q_c3dgs as c3

    d = str(tmp_path / "c3dgs")
    run, calls = _fake_commands()
    monkeypatch.setattr(c3, "run_command", run)
    b = c3.build("PY", d, "2.10.0+cu128", "12.8")
    assert b["ok"] and b["failed_step"] is None and b["head"] == c3.C3DGS_COMMIT
    pips = [c["cmd"] for c in calls if " -m pip install" in c["cmd"]]
    assert pips and all("--no-deps" in c for c in pips)
    assert any(c3.PLYFILE_PIN in c for c in pips) and not any("-U plyfile" in c for c in pips)
    assert any("https://data.pyg.org/whl/torch-2.10.0+cu128.html" in c for c in pips)
    assert sum("--no-build-isolation" in c for c in pips) == 3  # torch-scatter and the two extensions
    assert all(dev in b["deviations"] for dev in c3.README_DEVIATIONS) and len(b["deviations"]) == len(c3.README_DEVIATIONS) + 1
    assert [s["name"] for s in b["steps"]] == ["clone", "checkout", "plyfile", "plyfile_check", "tqdm", "torch_scatter",
                                               "diff_gaussian_rasterization", "weighted_distance", "imports"]
    assert all("_text" not in s for s in b["steps"]) and b["imports"]["weighted_distance._C"]["ok"]
    # the fallbacks, and torch-scatter built from source
    run, calls = _fake_commands(plyfile_ok=False, scatter_source=True, int_error=True)
    monkeypatch.setattr(c3, "run_command", run)
    b = c3.build("PY", d, "2.10.0+cu128", "12.8")
    names = [s["name"] for s in b["steps"]]
    assert b["ok"] and "plyfile_current" in names and "diff_gaussian_rasterization_cstdint" in names
    assert "weighted_distance_cstdint" not in names  # only the extension whose log named the type is retried
    retry = next(c for c in calls if c["env"].get("NVCC_APPEND_FLAGS") == "-include cstdint")
    assert "diff-gaussian-rasterization" in retry["cmd"] and retry["env"]["CXXFLAGS"] == "-include cstdint"
    extra = b["deviations"][len(c3.README_DEVIATIONS) + 1:]
    assert len(extra) == 3 and any("plyfile" in x for x in extra) and any("from source" in x for x in extra)
    assert any("<cstdint>" in x and "not edited" in x for x in extra)
    # a failed step ends the build: nothing after it runs
    for i, (step, marker) in enumerate((("clone", "git clone"), ("torch_scatter", "torch-scatter"),
                                        ("weighted_distance", os.path.join("submodules", "weighted_distance")))):
        run, calls = _fake_commands(fail=marker)
        monkeypatch.setattr(c3, "run_command", run)
        b = c3.build("PY", str(tmp_path / f"checkout{i}"), "2.10.0+cu128", "12.8")
        assert not b["ok"] and b["failed_step"] == step and b["steps"][-1]["name"] == step, step
    assert c3.INT_TYPE_ERROR.search("error: 'uint32_t' does not name a type") and not c3.INT_TYPE_ERROR.search("error: foo")
    assert c3.torch_tags("2.9.1+cu126", "12.6")["pyg_index"] == "https://data.pyg.org/whl/torch-2.9.1+cu126.html"


def test_e3q_layout_run_and_wrapper(monkeypatch, tmp_path):
    """The model directory from E3p's three members; compress.py through the wrapper (argv, peak memory, a
    raised error); a run's outputs parsed with its size in MiB and MB."""
    import subprocess as sp

    import e3q_c3dgs as c3

    inria = tmp_path / "inria"
    inria.mkdir()
    for n, body in (("cfg_args", "Namespace(eval=True)"), ("cameras.json", "[]"), ("point_cloud.ply", "x" * 100)):
        (inria / n).write_text(body)
    model = c3.layout_model(str(inria), str(tmp_path / "model"))
    assert (tmp_path / "model" / "point_cloud" / "iteration_30000" / "point_cloud.ply").read_text() == "x" * 100
    assert (tmp_path / "model" / "cfg_args").exists() and c3.layout_model(str(inria), model) == model
    # the wrapper runs compress.py as __main__ in its own directory, with the arguments after "--"
    c3d = tmp_path / "c3dgs"
    c3d.mkdir()
    (c3d / "compress.py").write_text(
        "import sys, json, os\n"
        "if __name__ == '__main__':\n"
        "    json.dump({'argv': sys.argv, 'cwd': os.getcwd()}, open('seen.json', 'w'))\n"
        "    if '--boom' in sys.argv: raise ValueError('boom')\n")
    wrapper = os.path.join(os.path.dirname(HERE), "..", "kaggle", "e3q_c3dgs_run.py")
    for extra, code in (([], 0), (["--boom"], 1)):
        out = tmp_path / f"w{code}.json"
        p = sp.run([sys.executable, wrapper, "--c3dgs_dir", str(c3d), "--out_json", str(out), "--", "--model_path", "m"] + extra)
        rec = json.load(open(out))
        assert p.returncode == code and rec["status"] == ("ok" if code == 0 else "error") and rec["wall_s"] >= 0
        seen = json.load(open(c3d / "seen.json"))
        assert seen["argv"] == ["compress.py", "--model_path", "m"] + extra and os.path.samefile(seen["cwd"], c3d)
        if code:
            assert "ValueError: boom" in rec["error"]
    # run_compress: the command, then results.json, times.json and the npz of iteration 30000 + finetune
    out_dir = tmp_path / "out"

    def fake(cmd, cwd=None, env=None, timeout=None):
        assert "--finetune_iterations 5000" in cmd and "--source_path" in cmd and "--data_device cuda" in cmd
        npz = out_dir / "point_cloud" / "iteration_35000" / "point_cloud.npz"
        npz.parent.mkdir(parents=True)
        npz.write_bytes(b"\0" * 3_000_000)
        (out_dir / "results.json").write_text(json.dumps({"ours_35000": {"PSNR": 21.8, "SSIM": 0.79, "LPIPS": 0.23, "size": 2.86}}))
        (out_dir / "times.json").write_text(json.dumps({"finetune": 600.0, "total": 700.0}))
        json.dump({"status": "ok", "max_memory_allocated": 5}, open(str(out_dir) + "_wrapper.json", "w"))
        return {"cmd": cmd, "returncode": 0, "time_s": 1.0, "tail": [], "_text": ""}

    monkeypatch.setattr(c3, "run_command", fake)
    r = c3.run_compress("PY", str(c3d), model, "/data/train", str(out_dir), 5000, "wrap.py")
    assert r["ok"] and r["npz_bytes"] == 3_000_000 and r["size_MB"] == 3.0 and r["size_MiB"] == 3_000_000 / 2 ** 20
    assert r["results"]["ours_35000"]["PSNR"] == 21.8 and r["times"]["finetune"] == 600.0 and r["wrapper"]["max_memory_allocated"] == 5


def test_e3q_job_constants_published_numbers_and_refusals():
    """Train only, the two runs, the columns; the published numbers and the commit are Amendment 13's; E3p's
    Steps with any error caught."""
    import re

    import e3q_c3dgs as c3
    import gn_e3q_scene as job

    assert set(job.SCENES) == {"train"} and job.FINETUNE == (0, 5000)
    assert job.wanted_configs() == ["uncompressed", "c3dgs_ft0", "c3dgs_ft5000"] and len(set(job.COLUMNS)) == len(job.COLUMNS)
    repo = os.path.dirname(os.path.dirname(HERE))
    prereg = re.sub(r"\s+", " ", open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read())
    a13 = prereg[prereg.index("## Amendment 13"):]
    assert c3.C3DGS_COMMIT in a13 and "Table 9" in a13 and "2401.02436v2" in a13
    p = c3.PUBLISHED_TRAIN
    c, g = p["c3dgs"], p["3dgs"]
    assert f'"Ours" {c["PSNR"]:.3f} dB PSNR, {c["SSIM"]:.3f} SSIM, {c["LPIPS"]:.3f} LPIPS, {c["size_MiB"]:.3f}' in a13
    assert f'{g["PSNR"]:.3f} / {g["SSIM"]:.3f} / {g["LPIPS"]:.3f} / {g["size_MiB"]:.3f}' in a13
    import e3p_inria as ei

    assert round(ei.MEMBERS["train"]["ply"]["file_size"] / 2 ** 20, 3) == p["3dgs"]["size_MiB"]  # "MB" is MiB
    with pytest.raises(ValueError, match="not an E3q scene"):
        job.main(["--scene", "bicycle", "--benchmark_sh", "x", "--data_root", "x", "--inria_dir", "x", "--c3dgs_dir", "x",
                  "--work_dir", "x", "--out_dir", "x", "--examples_dir", "x"])
    with pytest.raises(RuntimeError, match="not an E3q result file"):
        job.assert_e3q_csv(os.path.join(repo, "kaggle", "gn_e3p", "gn3p", "gn3p_results_train.csv"))
    meta = {}
    steps = job.Steps(meta, "cpu", lambda: None)
    assert steps.run("bug", lambda: _raise(ValueError("any error"))) is None and steps.run("fine", lambda: 1) == 1
    assert [r["status"] for r in meta["steps"]] == ["error", "ok"] and "any error" in meta["steps"][0]["error"]


def _symmetric_batch(n, dtype, seed=5):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, 3, 3, generator=g, dtype=dtype)
    return a @ a.transpose(1, 2) + torch.eye(3, dtype=dtype) * 1e-8


def test_e3q_chunked_linalg_equals_the_unpatched_call():
    """Amendment 13 g: the wrapper's eigh and det, chunked, equal the unpatched ops on random symmetric batches
    whose size the chunk does not divide: values, eigenvector layout, and C3DGS's R.det() on the result; other
    shapes pass through; the global random stream is untouched; every call is recorded with its check."""
    import e3q_c3dgs_run as wr

    for n, max_batch, dtype in ((1000, 64, torch.float32), (1000, 64, torch.float64), (20037, 8192, torch.float32)):
        assert n % max_batch
        bl.reset_linalg_state()  # a batch that worked is remembered per process; each case starts afresh
        a = _symmetric_batch(n, dtype)
        ref = {u: torch.linalg.eigh(a, UPLO=u) for u in ("U", "L")}
        ref_det = {u: ref[u].eigenvectors.det() for u in ref}
        ref_det_a = a.det()
        rng = torch.get_rng_state()
        p = wr.ChunkedLinalg(max_batch=max_batch, log=None).install()
        try:
            got = {u: torch.linalg.eigh(a, UPLO=u) for u in ("U", "L")}
            got_pos = torch.linalg.eigh(a, "U")  # UPLO by position is chunked too
            got_det = {u: got[u].eigenvectors.det() for u in got}  # C3DGS's R.det(), a method call
            got_det_a = a.det()
            single = torch.linalg.eigh(a[0], UPLO="U")  # not a batch: passes through
            nested = a[:12].reshape(3, 4, 3, 3).det()  # two batch dimensions: passes through
        finally:
            p.uninstall()
        assert torch.linalg.eigh is p.orig["eigh"] and torch.Tensor.det is p.orig["det"]
        assert torch.equal(rng, torch.get_rng_state())
        for u in ("U", "L"):
            assert type(got[u]) is type(ref[u])
            assert torch.equal(got[u].eigenvalues, ref[u].eigenvalues) and torch.equal(got[u].eigenvectors, ref[u].eigenvectors)
            assert got[u].eigenvectors.stride() == ref[u].eigenvectors.stride()  # the op's column-major layout
            assert torch.equal(got_det[u], ref_det[u]), (n, dtype, u)
        assert torch.equal(got_pos.eigenvectors, ref["U"].eigenvectors) and torch.equal(got_det_a, ref_det_a)
        assert torch.equal(single.eigenvalues, torch.linalg.eigh(a[0], UPLO="U").eigenvalues)
        assert torch.equal(nested, a[:12].reshape(3, 4, 3, 3).det())
        rec = p.record()
        assert rec["n_chunked_calls"] == {"eigh": 3, "det": 3} and rec["n_passthrough_calls"] == {"eigh": 1, "det": 1}
        assert rec["fallbacks"] == [] and rec["max_batch"] == max_batch and "not edited" in rec["deviation"]
        for c in rec["calls"]:
            assert c["n"] == n and c["reductions"] == 0 and c["start_batch"] == max_batch and c["dtype"] == str(dtype)
            chk = c["check"]
            assert chk["n_sampled"] == min(n, wr.CHECK_SAMPLE) and chk["nonfinite_in_sample"] == 0, chk
            tol = 1e-4 if dtype == torch.float32 else 1e-10
            if c["op"] == "linalg_eigh":
                assert chk["max_abs_eigenvalue_diff"] < tol * chk["max_abs_eigenvalue"]
                assert chk["max_abs_reconstruction_residual"] < tol * chk["max_abs_eigenvalue"]
            else:
                assert c["op"] == "det" and chk["max_abs_det_diff"] < tol * max(1.0, chk["max_abs_det"])
    bl.reset_linalg_state()


def test_e3q_chunked_linalg_halves_on_a_refusal_and_records_it():
    """A backend that refuses batches above 4 (as cuSOLVER refused attempt 1's): the chunked eigh halves from 16 to
    4, records both reductions, remembers 4 for the next call, and still equals the unpatched op."""
    import e3q_c3dgs_run as wr

    bl.reset_linalg_state()
    a = _symmetric_batch(37, torch.float32)
    ref = torch.linalg.eigh(a, UPLO="U")
    p = wr.ChunkedLinalg(max_batch=16, log=None).install()
    real = p.orig["eigh"]
    sizes = []

    def linalg_eigh(t, **kw):  # refuses float32 batches above 4; the float64 CPU reference of the check runs
        if t.dtype == torch.float64:
            return real(t, **kw)
        sizes.append(t.shape[0])
        if t.shape[0] > 4:
            raise torch._C._LinAlgError("cusolver error: CUSOLVER_STATUS_INVALID_VALUE, when calling "
                                        "`cusolverDnXsyevBatched_bufferSize(...)`")
        return real(t, **kw)

    p.orig["eigh"] = linalg_eigh
    try:
        got = torch.linalg.eigh(a, UPLO="U")
        again = torch.linalg.eigh(a, UPLO="U")
    finally:
        p.orig["eigh"] = real
        p.uninstall()
    try:
        assert torch.equal(got.eigenvalues, ref.eigenvalues) and torch.equal(again.eigenvectors, ref.eigenvectors)
        rec = p.record()
        assert [f["batch"] for f in rec["fallbacks"]] == [16, 8] and rec["fallbacks"][-1]["retry_batch"] == 4
        assert all(f["op"] == "linalg_eigh" and "cusolver" in f["error"].lower() for f in rec["fallbacks"])
        assert [c["reductions"] for c in rec["calls"]] == [2, 0] and [c["start_batch"] for c in rec["calls"]] == [16, 4]
        assert rec["working_batches"]["linalg_eigh"] == 4 and sizes[:3] == [16, 8, 4] and max(sizes[3:]) == 4
        assert all("error" not in c["check"] and c["check"]["n_sampled"] == 37 for c in rec["calls"])
    finally:
        bl.reset_linalg_state()


def test_e3q_wrapper_installs_the_chunked_linalg(tmp_path):
    """The wrapper chunks compress.py's eigh and R.det() in its own process (the results equal the unpatched ops),
    records every call, the deviation and the check, and keeps them when compress.py raises afterwards."""
    import subprocess as sp

    import e3q_c3dgs_run as wr

    c3d = tmp_path / "c3dgs"
    c3d.mkdir()
    (c3d / "compress.py").write_text(
        "import sys, torch\n"
        "g = torch.Generator().manual_seed(5)\n"
        "a = torch.randn(20037, 3, 3, generator=g)\n"
        "cov = a @ a.transpose(1, 2)\n"
        "S, R = torch.linalg.eigh(cov + torch.eye(3) * 1e-8, UPLO='U')\n"
        "torch.save({'S': S, 'R': R, 'det': R.det(), 'stride': R.stride()}, 'out.pt')\n"
        "if '--boom' in sys.argv: raise ValueError('boom')\n")
    g = torch.Generator().manual_seed(5)
    a = torch.randn(20037, 3, 3, generator=g)
    S, R = torch.linalg.eigh(a @ a.transpose(1, 2) + torch.eye(3) * 1e-8, UPLO="U")
    wrapper = os.path.join(os.path.dirname(HERE), "..", "kaggle", "e3q_c3dgs_run.py")
    for extra, code in (([], 0), (["--boom"], 1)):
        out = tmp_path / f"w{code}.json"
        p = sp.run([sys.executable, wrapper, "--c3dgs_dir", str(c3d), "--out_json", str(out), "--"] + extra)
        rec = json.load(open(out))
        assert p.returncode == code and rec["status"] == ("ok" if code == 0 else "error")
        got = torch.load(c3d / "out.pt")
        assert torch.equal(got["S"], S) and torch.equal(got["R"], R) and torch.equal(got["det"], R.det())
        assert tuple(got["stride"]) == R.stride()
        lp = rec["linalg_patch"]
        assert rec["deviations"] == [wr.DEVIATION] and lp["deviation"] == wr.DEVIATION and lp["max_batch"] == 8192
        assert [(c["op"], c["n"], c["reductions"]) for c in lp["calls"]] == [("linalg_eigh", 20037, 0), ("det", 20037, 0)]
        assert lp["fallbacks"] == [] and lp["calls"][0]["check"]["n_sampled"] == 4096
        if code:
            assert "ValueError: boom" in rec["error"]


def test_findings_section_13_numbers_recheck_from_the_repo():
    import check_s13

    res = check_s13.run()
    assert res["fails"] == [] and res["n_numbers"] > 100


def test_handoff_text_reads_the_live_file_and_the_archive(tmp_path):
    """bench/gn/handoff_files.py (FINDINGS' process note of 2026-12-23): the live file alone without an archive, both with
    one, an error without the live file."""
    (tmp_path / "kaggle").mkdir()
    with pytest.raises(FileNotFoundError):
        handoff_text(str(tmp_path))
    (tmp_path / "kaggle" / "HANDOFF.md").write_text("live\n", encoding="utf-8")
    assert handoff_text(str(tmp_path)) == "live\n"
    (tmp_path / "kaggle" / "HANDOFF_ARCHIVE.md").write_text("archived \u2013\n", encoding="utf-8")
    assert handoff_text(str(tmp_path)).split("\n") == ["live", "", "archived \u2013", ""]


def test_findings_section_14_numbers_recheck_from_the_repo():
    import check_s14

    res = check_s14.run()
    assert res["fails"] == [] and res["n_numbers"] > 40


def test_findings_section_15_numbers_recheck_from_the_repo():
    import check_s15

    res = check_s15.run()
    assert res["fails"] == [] and res["n_numbers"] > 130


def test_findings_section_16_numbers_recheck_from_the_repo():
    import check_s16

    res = check_s16.run()
    assert res["fails"] == [] and res["n_numbers"] > 190


def test_findings_section_17_numbers_recheck_from_the_repo():
    import check_s17

    res = check_s17.run()
    assert res["fails"] == [] and res["n_numbers"] > 175


def test_findings_section_18_numbers_recheck_from_the_repo():
    import check_s18

    res = check_s18.run()
    assert res["fails"] == [] and res["n_numbers"] > 110


def test_findings_section_19_numbers_recheck_from_the_repo():
    import check_s19

    res = check_s19.run()
    assert res["fails"] == [] and res["n_numbers"] > 70


def test_findings_section_20_numbers_recheck_from_the_repo():
    import check_s20

    res = check_s20.run()
    assert res["fails"] == [] and res["n_numbers"] > 95


def test_findings_section_21_numbers_recheck_from_the_repo():
    import check_s21

    res = check_s21.run()
    assert res["fails"] == [] and res["n_numbers"] > 50


def test_findings_section_22_numbers_recheck_from_the_repo():
    import check_s22

    res = check_s22.run()
    assert res["fails"] == [] and res["n_numbers"] > 85


def test_findings_section_23_numbers_recheck_from_the_repo():
    import check_s23

    res = check_s23.run()
    assert res["fails"] == [] and res["n_numbers"] > 85


def test_findings_section_24_numbers_recheck_from_the_repo():
    import check_s24

    res = check_s24.run()
    assert res["fails"] == [] and res["n_numbers"] > 30


def test_findings_section_25_numbers_recheck_from_the_repo():
    import check_s25

    res = check_s25.run()
    assert res["fails"] == [] and res["n_numbers"] >= 10


def test_findings_section_26_numbers_recheck_from_the_repo():
    import check_s26

    res = check_s26.run(check_s26.REAL_ROOT, check_s26.FINDINGS)
    assert res["fails"] == [] and res["n_numbers"] >= 200 and res["n_post_hoc"] >= 8
    assert check_s26.declaration_commit() == "c95c369f"


def test_section_27_perceptual_bd_computation():
    """check_s27's computation (FINDINGS section 27, declared at cf26643f): the tool's BD and the independent polyfit
    agree on every perceptual and PSNR value, the PSNR values equal the registered P1, P2, P_FT and E7 Deltas, E5's
    perceptual BDs equal section 20's, and no value is missing."""
    import check_s27

    out, F = check_s27.facts()
    assert len(F["agree_fit"]) == 126 and all(F["agree_fit"])
    assert F["psnr_match"] and all(F["psnr_match"]) and F["s20_equal"]
    assert all(v is not None for d in F["V"].values() for v in d.values())
    assert len(out["rows"]) == 5 * 8 and check_s27.DECLARATION == "cf26643f"
    # the text, its summary and Sources entry (added with the results), and CLAIMS A13, F12, H15 restate it
    res = check_s27.run()
    assert res["fails"] == [] and res["n_numbers"] >= 50
    import re

    claims = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "paper", "CLAIMS.md"), encoding="utf-8").read()
    txt = open(check_s27.FINDINGS, encoding="utf-8").read()
    sec = txt[txt.index("## 27. Perceptual BD secondaries"):]
    for rid in ("A13", "F12", "H15"):
        (body,) = re.findall(rf"^\| {rid} \|(.*)$", claims, re.M)
        cells = [x.strip() for x in body.split(" | ")]
        assert cells[3].startswith("`check_s27.py`") and "declared at `cf26643f`" in cells[1], rid
        for tok in check_s27.NUM.findall(cells[0] + " " + cells[5]):
            assert tok in sec or tok.lstrip("+-") in sec, (rid, tok)


def _c3dgs_modules(monkeypatch, src):
    """C3DGS's ``compression/vq.py`` and ``scene/gaussian_model.py`` from a checkout at ``src``, loaded on the CPU: its
    CUDA-only extensions (``torch_scatter``, ``weighted_distance._C``) are stubbed, and the ``scene``, ``utils`` and
    ``compression`` packages are entered without running their ``__init__`` (which load datasets and renderers)."""
    import importlib
    import types

    for name in ("torch_scatter", "weighted_distance", "weighted_distance._C", "simple_knn", "simple_knn._C"):
        stub = types.ModuleType(name)
        stub.scatter = stub.weightedDistance = stub.distCUDA2 = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, name, stub)
    for pkg in ("scene", "utils", "compression"):
        mod = types.ModuleType(pkg)
        mod.__path__ = [os.path.join(src, pkg)]
        monkeypatch.setitem(sys.modules, pkg, mod)
    for sub in ("utils.general_utils", "utils.system_utils", "utils.splats", "utils.sh_utils", "scene.gaussian_model",
                "compression.vq"):
        monkeypatch.delitem(sys.modules, sub, raising=False)
    gm = importlib.import_module("scene.gaussian_model")
    vq = importlib.import_module("compression.vq")
    return gm, vq


def test_c3dgs_color_compress_non_dir_false_loses_the_dc(monkeypatch):
    """Repro of a C3DGS behaviour at 2a234af5 (needs a checkout in GN_C3DGS_SRC; skipped without it): with
    ``color_compress_non_dir=False``, ``compress_color`` clusters the 15 AC coefficients only (``compression/vq.py:164-169``)
    and passes them to ``set_color_indexed``, which still takes ``features[:, :1]`` as the DC (``scene/gaussian_model.py:796-
    799``), so the decoded model has 15 coefficients, the DC replaced by the first AC coefficient. With the default
    (``True``) a kept splat decodes exactly. The clustering itself (``vq_features``) is stubbed: the behaviour is in the code
    around it, which runs unchanged. This test passes when the behaviour reproduces."""
    import types

    src = os.environ.get("GN_C3DGS_SRC")
    if not src or not os.path.isfile(os.path.join(src, "compression", "vq.py")):
        pytest.skip("needs C3DGS's source at 2a234af5 in GN_C3DGS_SRC")
    import torch

    gm, vq = _c3dgs_modules(monkeypatch, src)
    torch.manual_seed(0)
    n, k = 64, 8
    feats = torch.randn(n, 16, 3)
    importance = torch.rand(n)

    def stub_vq(features, importance, codebook_size, *a, **kw):  # the first k rows as codebook, round-robin indices
        return features[:codebook_size].clone(), torch.arange(len(features)) % codebook_size

    monkeypatch.setattr(vq, "vq_features", stub_vq)

    def decoded(non_dir):
        g = types.SimpleNamespace(_feature_indices=None, color_index_mode=None,
                                  features_dc_qa=lambda x: x, features_rest_qa=lambda x: x)
        g.get_features = feats  # what compress_color reads
        g.set_color_indexed = lambda f, i: gm.GaussianModel.set_color_indexed(g, f, i)
        settings = vq.CompressionSettings(codebook_size=k, importance_prune=None, importance_include=0.5, steps=1,
                                          decay=0.8, batch_size=16)
        vq.compress_color(g, importance, settings, non_dir)
        return gm.GaussianModel.get_features.fget(g), importance > 0.5

    full, kept = decoded(True)
    assert full.shape == (n, 16, 3) and torch.equal(full[kept], feats[kept])  # the default path keeps kept rows exactly
    ac_only, kept = decoded(False)
    assert ac_only.shape == (n, 15, 3)  # one coefficient short
    assert torch.equal(ac_only[kept][:, 0], feats[kept][:, 1])  # the decoded "DC" is the first AC coefficient
    assert not torch.allclose(ac_only[kept][:, 0], feats[kept][:, 0])  # the DC is gone


def test_section_29_scene_heterogeneity():
    """check_s29 (FINDINGS section 29, report only): every committed meta copy of a scene agrees, the sets are labelled as
    E5 and E6 part (a) label them, the P values are section 28's, every development P1 is below every gate P1, the
    selecting amendments predate the first OGC row on each development scene, and every number in the text is
    recomputed."""
    import check_s29 as c

    F = c.facts()
    assert all(F["agree"]) and F["sets_ok"] and len(F["rows"]) == 10
    g, d = F["means"]["gate"], F["means"]["development"]
    assert round(g[0][0], 4) == 0.3558 and round(g[2][0], 4) == 0.0425 and round(d[0][0], 4) == 0.0929
    assert round(d[2][0], 4) == 0.0005 and max(F["vals"][s][0][0] for s in c.DEV) < min(F["vals"][s][0][0] for s in c.GATE)
    res = c.run()
    assert res["fails"] == [] and res["n_numbers"] >= 20


def test_section_30_scene_selection():
    """check_s30 (FINDINGS section 30, report only): every quotation is in the cited PREREG or gn_metric.py lines, the
    amendments' first commits and dates are git's, the ratios are section 10's, Amendment 9's three are the lowest ratios
    and the five kept gate scenes the rest, and drjohnson and playroom have no GN-VQ row in any committed E0-E4q bundle."""
    import check_s30 as c

    R = c.ratios(open(c.FINDINGS, encoding="utf-8").read().replace("\r\n", "\n"))
    assert sorted(R, key=lambda s: float(R[s]))[:3] == ["treehill", "flowers", "train"] and R["truck"] == "0.56"
    scenes, db_csv = c.gnvq_scenes()
    assert scenes == set(R) and not ({"drjohnson", "playroom"} & scenes) and db_csv == []
    res = c.run()
    assert res["fails"] == [] and res["n_checked"] >= 40


def test_check_s30_scan_scope_frozen_to_e0_e4q(tmp_path):
    """check_s30's bundle scan (FINDINGS section 30) reads exactly the thirteen E0-E4q folders frozen at dd997723: later
    folders that the old glob kaggle/gn_e[0-4]* also matched (gn_e10, gn_e11), each holding a Deep Blending CSV and a
    GN-VQ-named file, are not read, the scan's check holds on the fixture, a missing frozen folder is an error, and the
    real check passes on the repository."""
    import glob

    import check_s30 as c

    assert len(c.E0_E4Q_DIRS) == 13 and len(set(c.E0_E4Q_DIRS)) == 13

    def fixture(root, skip=()):
        k = root / "kaggle"
        for d in c.E0_E4Q_DIRS:
            if d not in skip:
                (k / d).mkdir(parents=True)
        (k / "gn_e2" / "gn2_gn_vq_results_bonsai.csv").write_text("scene,config\nbonsai,gn_vq\n", encoding="utf-8")
        for d in ("gn_e10", "gn_e11"):
            (k / d / "S1").mkdir(parents=True)
            (k / d / "S1" / "gn5_results_drjohnson.csv").write_text("scene,config\ndrjohnson,p0_c3dgs\n", encoding="utf-8")
            (k / d / "S1" / "gn_vq_x_playroom.json").write_text("{}", encoding="utf-8")
        return str(root)

    root = fixture(tmp_path / "a")
    old = {os.path.basename(p) for p in glob.glob(os.path.join(root, "kaggle", "gn_e[0-4]*"))}
    assert {"gn_e10", "gn_e11"} <= old  # the old glob would have read them
    dirs = c.scan_dirs(root)
    assert [os.path.basename(d) for d in dirs] == list(c.E0_E4Q_DIRS)  # the scan set is exactly the thirteen
    scenes, db_csv = c.gnvq_scenes(root)
    assert scenes == {"bonsai"} and db_csv == [] and not ({"drjohnson", "playroom"} & scenes)
    with pytest.raises(AssertionError, match="frozen scope is missing"):
        c.scan_dirs(fixture(tmp_path / "b", skip=("gn_e4q_note_i",)))
    scenes, db_csv = c.gnvq_scenes()  # the repository, whatever later gn_e* folders it holds
    R = c.ratios(open(c.FINDINGS, encoding="utf-8").read().replace("\r\n", "\n"))
    assert scenes == set(R) and not ({"drjohnson", "playroom"} & scenes) and db_csv == []
    assert c.run()["fails"] == []


def test_short_hashes_independent_of_git_abbreviation(monkeypatch):
    """check_s29 and check_s30 (sections 29 and 30), and check_s26's declaration_commit() and bundle_commits() (section
    26), read git's full hash and keep its first 8 characters (FINDINGS' process note of 2026-12-18, item (b)), so they
    hold with core.abbrev forced to 7 (git's automatic length in a fresh clone of the fork, under 16,384 objects) and
    to 12. The forced setting is checked to reach git (``%h`` comes out at that length), so the test is not vacuous."""
    import check_s26
    import check_s29
    import check_s30

    findings = open(check_s26.FINDINGS, encoding="utf-8").read()
    for n in (7, 12):
        monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
        monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.abbrev")
        monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(n))
        assert len(check_s29.git("log", "-1", "--format=%h", "1ae0c05b")) == n
        assert check_s29.run()["fails"] == [], n
        assert check_s30.run()["fails"] == [], n
        assert check_s26.declaration_commit() == "c95c369f", n
        for b in check_s26.bundles(check_s26.REAL_ROOT):
            hs = check_s26.bundle_commits(b)
            assert hs and all(len(h) == 8 for h in hs), (n, b, hs)
            assert f"`kaggle/gn_e7/{b}/gn7/` (`{hs[0]}`)" in findings, (n, b)


def test_section_31_indoor_outdoor():
    """check_s31 (FINDINGS section 31, post hoc, report only): the indoor and outdoor means are section 28's values
    averaged, every indoor P1 is above every outdoor P1 under both fits, every scene has a QUOTES.md label row agreeing
    with the split, apart from truck the split is the gate/development split, and every number in the text is recomputed."""
    import check_s31 as c

    m = c.facts()["means"]
    assert round(m["indoor"][0][0], 4) == 0.3904 and round(m["indoor"][2][0], 4) == 0.0467
    assert round(m["outdoor"][0][0], 4) == 0.1068 and round(m["outdoor"][2][0], 4) == 0.0047
    res = c.run()
    assert res["fails"] == [] and res["n_numbers"] >= 7


def test_section_32_transfer_against_lead():
    """check_s32 (FINDINGS section 32, declared at 98d1aba8 before computing): the ratio is section 10's gains' quotient,
    the exact Spearman p is an enumeration over all n! orderings (checked here against a hand case), and every row of
    the section's two tables is recomputed."""
    import check_s32 as c

    rho, p, hits, tot, ties = c.spearman_exact([1, 2, 3, 4], [1, 2, 3, 4])
    assert rho == 1.0 and tot == 24 and hits == 2 and abs(p - 2 / 24) < 1e-12 and not ties  # rho = +1 or -1
    F = c.facts()
    n, rho, p, hits, tot, ties = F["res"][(None, "P1", "reg")]
    assert (n, tot, hits, ties) == (8, 40320, 46, False) and round(rho, 4) == 0.9524
    res = c.run()
    assert res["fails"] == [] and res["n_numbers"] == 14


def test_section_33_r33_rule_first_and_gated_reads():
    """check_s33 (FINDINGS section 33, R33, Amendment 21): the vectorized exact Spearman equals check_s32's enumeration
    (ties included) and counts every ordering once; the rule matches the pinned ``usefulness`` and decides at the
    threshold as registered (equality is informative); an uninformative measure gets no correlation, and D_s's read never
    includes r_s unless r_s is informative too; the mechanics hold on all ten scenes; every per-scene value equals the
    pinned functions and the stored records; every number of the section and its summary is recomputed."""
    import random

    import check_s32 as c32
    import check_s33 as c

    assert c.all_perms(6).shape == (720, 6) and len({tuple(r) for r in c.all_perms(6).tolist()}) == 720
    rng = random.Random(5)
    for n in (4, 6, 7):
        for t in range(3):
            x = [rng.random() for _ in range(n)]
            y = [rng.choice([1, 2, 2, 3]) if t == 2 else rng.random() for _ in range(n)]
            a, b = c.spearman_exact(x, y), c32.spearman_exact(x, y)
            assert abs(a["rho"] - b[0]) < 1e-12 and a["hits_two"] == b[2] and a["tot"] == b[3] and a["ties"] == b[4]
    v = c.spearman_exact([1, 2, 3, 4], [4, 3, 2, 1])
    assert v["rho"] == -1.0 and v["hits_neg"] == 1 and v["hits_two"] == 2 and v["tot"] == 24
    # the rule at its edge: S_between equal to the threshold is informative, a hair below is not (as registered)
    vals = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # MAD 0.5 -> S_between 0.7413
    assert c.rule(vals, [0.7413 / 2] * 10)["informative"] and not c.rule(vals, [0.7413 / 2 + 1e-9] * 10)["informative"]
    assert not c.rule(vals[:7], [0.01] * 7)["informative"]  # fewer than 8 scenes
    F = c.facts()
    assert F["mech_problems"] == [] and F["mismatches"] == [] and F["env"]["ok"]
    assert not F["R"]["r_s"]["informative"] and F["R"]["D_s"]["informative"]
    assert F["reads"]["r_s"] is None and ("r_s", "-") not in F["reads"]["D_s"]
    assert set(F["reads"]["D_s"]) == {("P1", "reg"), ("P1", "pchip"), ("n_train", "-")}
    # the gate itself: with r_s informative the r_s reads appear, with both uninformative nothing is computed
    R_on = {"r_s": {**F["R"]["r_s"], "informative": True}, "D_s": F["R"]["D_s"]}
    on = c.reads(F["P"], R_on)
    assert set(on["r_s"]) == {(t, f) for t in c.TARGETS for f in ("reg", "pchip")} | {("E2 ratio", "-")}
    assert ("r_s", "-") in on["D_s"]
    off = c.reads(F["P"], {"r_s": F["R"]["r_s"], "D_s": {**F["R"]["D_s"], "informative": False}})
    assert off == {"r_s": None, "D_s": None}
    res = c.run()
    assert res["fails"] == [] and res["n_numbers"] == 25


def test_make_arxiv_cleaner_and_checks():
    """paper/make_arxiv.py's pure parts: the comment cleaner keeps \\%, verbatim and line joins, drops comment-only lines,
    leaves no comment text; the content checks find e-mails, sensitive terms, OGC code and ../ paths; and the packaged file
    list at HEAD has no .py, CLAIMS, FINDINGS or PREREG file."""
    import importlib.util

    repo = os.path.dirname(os.path.dirname(HERE))
    spec = importlib.util.spec_from_file_location("make_arxiv", os.path.join(repo, "paper", "make_arxiv.py"))
    ma = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ma)
    src = ("% a comment-only line\n"
           "A sentence. % s19; A2\n"
           "Fifty \\% of it. % s21\n"
           "   % indented comment\n"
           "\\begin{verbatim}\n"
           "keep % this\n"
           "\\end{verbatim}\n"
           "Joined%\n"
           "line.")
    out = ma.clean_tex(src)
    assert out.split("\n") == ["A sentence. %", "Fifty \\% of it. %", "\\begin{verbatim}", "keep % this",
                               "\\end{verbatim}", "Joined%", "line."]
    assert ma.comment_text_left(out) == 0 and ma.comment_text_left(src) > 0
    ok = ma.check_text({"main.tex": "x \\texttt{taifurrahman0606@gmail.com} PolyForm Noncommercial"})
    assert ok["emails_ok"] and ok["licence_note"] and not ok["sensitive_hits"] and not ok["ogc_code_files"]
    bad = ma.check_text({"a.tex": "mail me@example.org, private correspondence, see ../x", "b.py": "def gram_kmeans(): pass"})
    assert not bad["emails_ok"] and bad["parent_paths"] == 1 and bad["ogc_code_files"] == ["b.py"]
    assert {w for _, w in bad["sensitive_hits"]} >= {"private", "correspondence"}


def test_gated_commit_blocks_a_failing_gate(tmp_path):
    """kaggle/gated_commit.py (R35): a failing gate, a log whose summary has failures or errors, a skip list that does not
    name every skipped test, and unstaged or untracked changes each block the commit; a clean pass commits the staged
    files with the gate's log name in the message. The gate is a stand-in script (GATE_CMD), in a throwaway repository."""
    import shutil
    import subprocess as sp

    if shutil.which("git") is None:
        pytest.skip("needs git")
    script = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "gated_commit.py")
    repo = tmp_path / "repo"
    repo.mkdir()
    g = lambda *a: sp.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout
    g("init", "-q")
    g("config", "user.name", "t")
    g("config", "user.email", "t@example.org")
    (repo / "a.txt").write_text("0\n")
    g("add", "a.txt")
    g("commit", "-q", "-m", "init")
    gate = tmp_path / "fake_gate.py"
    gate.write_text(
        "import os, sys\n"
        "label = sys.argv[-1]\n"
        "log = os.path.join(os.environ['FAKE_LOGDIR'], f'gate_x_{label}.log')\n"
        "open(log, 'w').write(os.environ['FAKE_LOG'])\n"
        "open(os.path.join(os.environ['FAKE_LOGDIR'], 'addopts.txt'), 'w').write(os.environ.get('PYTEST_ADDOPTS', ''))\n"
        "print('log: ' + log.replace(os.sep, '/'))\n"
        "sys.exit(int(os.environ['FAKE_RC']))\n")
    clean = "x\n10 passed, 1 warning in 1.0s\n----\ntests: 10; skipped: 0\nexit: 0\n"

    def run(rc, log, label="t"):
        env = dict(os.environ, GATE_CMD=f'"{sys.executable}" "{gate.as_posix()}"', GATE_TMP=(tmp_path / "tmp").as_posix(),
                   FAKE_LOGDIR=str(tmp_path), FAKE_RC=str(rc), FAKE_LOG=log,
                   GATE_MIN_FREE_BYTES="0")  # the real disk's free space is the scratch test's business
        env.pop("PYTEST_ADDOPTS", None)
        r = sp.run([sys.executable, script, label, "-m", "change GATE_LOG"], cwd=repo, env=env, capture_output=True, text=True)
        return r.returncode, g("rev-list", "--count", "HEAD").strip()

    (repo / "a.txt").write_text("1\n")
    assert run(0, clean)[0] == 2  # unstaged change
    g("add", "a.txt")
    (repo / "b.txt").write_text("new\n")
    assert run(0, clean)[0] == 2  # untracked file
    (repo / "b.txt").unlink()
    assert run(1, clean.replace("exit: 0", "exit: 1")) == (3, "1")  # the gate's exit code
    assert run(0, clean.replace("10 passed", "1 failed, 9 passed")) == (4, "1")  # failures in the summary
    assert run(0, clean.replace("10 passed,", "10 passed, 2 errors,")) == (4, "1")  # errors in the summary
    assert run(0, clean.replace("skipped: 0", "skipped: 1")) == (4, "1")  # a skip not named
    assert run(0, clean.replace("exit: 0\n", "")) == (4, "1")  # no exit line
    assert run(0, clean) == (0, "2")
    assert "Gate: 10 passed, 0 skipped (gate_x_t.log)" in g("log", "-1", "--format=%B")
    # the basetemp pytest gets, after its shell-style split: forward slashes and a separator between the root and the
    # label (a backslash there was once lost, gluing the label onto the root)
    import shlex

    opts = shlex.split((tmp_path / "addopts.txt").read_text())
    base = next(o for o in opts if o.startswith("--basetemp="))[len("--basetemp="):]
    assert "\\" not in base and base.startswith((tmp_path / "tmp").as_posix() + "/t_")


def test_gated_commit_scope_and_ogc_files(tmp_path):
    """kaggle/gated_commit.py: only modifications of HANDOFF and its archive get the short gate, and the commit message
    says so; any other file, an add, a delete or a rename gets the full one, whatever GATE_SCOPE is inherited. A staged,
    non-empty file with an OGC file's bytes (line endings aside) is refused before the gate; OGC's licence text is
    allowed with a note; without the checkout the output says that nothing was compared."""
    import shutil
    import subprocess as sp

    gc, script = _gated_commit_module()
    if shutil.which("git") is None:
        pytest.skip("needs git")
    repo, ogc = tmp_path / "repo", tmp_path / "ogc"
    (repo / "kaggle").mkdir(parents=True)
    (ogc / "sub").mkdir(parents=True)
    (ogc / "sub" / "vq.py").write_bytes(b"def f():\n    return 1\n")
    (ogc / "LICENSE").write_bytes(b"a licence\n")
    (ogc / "__init__.py").write_bytes(b"")
    g = lambda *a: sp.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout  # noqa: E731
    g("init", "-q")
    for k, v in (("user.name", "t"), ("user.email", "t@example.org"), ("core.autocrlf", "false")):
        g("config", k, v)
    live, arch, other, md = (repo / p for p in (*gc.HANDOFF_FILES, "a.txt", "kaggle/FINDINGS.md"))
    for p in (live, arch, other, md):
        p.write_text("0\n" * 50)
    g("add", "-A")
    g("commit", "-q", "-m", "init")
    gate = tmp_path / "fake_gate.py"
    gate.write_text(
        "import os, sys\n"
        "log = os.path.join(os.environ['FAKE_LOGDIR'], f'gate_x_{sys.argv[-1]}.log')\n"
        "open(log, 'w').write('10 passed in 1.0s\\n----\\ntests: 10; skipped: 0\\nexit: 0\\n')\n"
        "open(os.path.join(os.environ['FAKE_LOGDIR'], 'scope.txt'), 'w').write(os.environ.get('GATE_SCOPE', 'unset'))\n"
        "print('log: ' + log.replace(os.sep, '/'))\n")

    def run(inherited=None, src=ogc):
        """(exit code, the scope the gate got or None if it did not run, the message's gate line, the output)"""
        (tmp_path / "scope.txt").unlink(missing_ok=True)
        env = dict(os.environ, GATE_CMD=f'"{sys.executable}" "{gate.as_posix()}"', GATE_TMP=(tmp_path / "tmp").as_posix(),
                   FAKE_LOGDIR=str(tmp_path), GATE_MIN_FREE_BYTES="0", GN_OGC_SRC=str(src))
        for k in ("PYTEST_ADDOPTS", "GATE_SCOPE"):
            env.pop(k, None)
        if inherited is not None:
            env["GATE_SCOPE"] = inherited
        g("add", "-A")
        r = sp.run([sys.executable, script, "t", "-m", "GATE_LOG"], cwd=repo, env=env, capture_output=True, text=True)
        ran = (tmp_path / "scope.txt").read_text() if (tmp_path / "scope.txt").exists() else None
        return r.returncode, ran, g("log", "-1", "--format=%B").strip(), r.stdout

    def change(*paths):
        for p in paths:
            p.write_text(p.read_text() + "x\n")

    short, full = "Gate (HANDOFF-only): 10 passed, 0 skipped (gate_x_t.log)", "Gate: 10 passed, 0 skipped (gate_x_t.log)"
    for paths in ((live,), (arch,), (live, arch)):
        change(*paths)
        assert run()[:3] == (0, "handoff", short), paths
    for paths in ((live, other), (md,), (other,)):
        change(*paths)
        assert run(inherited="handoff")[:3] == (0, "full", full), paths
    live.unlink()
    assert run()[:3] == (0, "full", full)  # a delete
    live.write_text("0\n" * 50)
    assert run()[:3] == (0, "full", full)  # an add
    os.replace(arch, repo / "kaggle" / "OLD.md")
    assert run()[:3] == (0, "full", full)  # a rename
    os.replace(repo / "kaggle" / "OLD.md", arch)
    assert run()[:3] == (0, "full", full)

    head = g("rev-parse", "HEAD")
    for content in (b"def f():\n    return 1\n", b"def f():\r\n    return 1\r\n"):
        (repo / "mine.py").write_bytes(content)
        rc, ran, _, out = run()
        assert (rc, ran) == (2, None) and "refused" in out and "mine.py (OGC's sub/vq.py)" in out, out
        assert g("rev-parse", "HEAD") == head
    rc, ran, _, out = run(src=tmp_path / "missing")
    assert (rc, ran) == (0, "full") and "WARNING: no OGC source checkout" in out and "NOT compared" in out, out
    (repo / "empty.py").write_bytes(b"")
    (repo / "THEIR_LICENSE").write_bytes(b"a licence\n")
    rc, ran, _, out = run()
    assert (rc, ran) == (0, "full") and "THEIR_LICENSE has the bytes of OGC's LICENSE, allowed" in out, out


def _gated_commit_module():
    import importlib.util

    p = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "gated_commit.py")
    spec = importlib.util.spec_from_file_location("gated_commit_under_test", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, p


def _tree_snapshot(top):
    """Every path under ``top`` with its size and mtime (directories by name only)."""
    out = {}
    for d, dirs, files in os.walk(top):
        for n in dirs:
            out[os.path.join(d, n)] = "dir"
        for n in files:
            st = os.stat(os.path.join(d, n))
            out[os.path.join(d, n)] = (st.st_size, st.st_mtime_ns)
    return out


def test_gated_commit_free_space_refusal(tmp_path, monkeypatch, capsys):
    """kaggle/gated_commit.py: below 2 GB free on the scratch root's disk (a fake disk-usage function) the gate does not
    start, the refusal states the free and the needed space, and nothing is committed; at or above it, no refusal."""
    import shutil
    import subprocess as sp
    from collections import namedtuple

    gc, _ = _gated_commit_module()
    du = namedtuple("du", "total used free")
    fake = lambda free: (lambda path: du(10 * 2 ** 30, 10 * 2 ** 30 - free, free))  # noqa: E731
    assert gc.MIN_FREE_BYTES == 2 * 2 ** 30
    why = gc.free_space_refusal(str(tmp_path), disk_usage=fake(int(1.5 * 2 ** 30)))
    assert "only 1.50 GB (1610612736 bytes) free" in why and "at least 2.00 GB (2147483648 bytes)" in why
    assert gc.free_space_refusal(str(tmp_path), disk_usage=fake(2 * 2 ** 30)) == ""
    assert gc.free_space_refusal(str(tmp_path), disk_usage=fake(2 * 2 ** 30 - 1)) != ""
    if shutil.which("git") is None:
        pytest.skip("needs git")
    repo = tmp_path / "repo"
    repo.mkdir()
    g = lambda *a: sp.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout  # noqa: E731
    g("init", "-q")
    g("config", "user.name", "t")
    g("config", "user.email", "t@example.org")
    (repo / "a.txt").write_text("0\n")
    g("add", "a.txt")
    g("commit", "-q", "-m", "init")
    (repo / "a.txt").write_text("1\n")
    g("add", "a.txt")
    ran = tmp_path / "gate_ran.txt"
    gate = tmp_path / "gate.py"
    gate.write_text(f"open({str(ran)!r}, 'w').write('ran')\n")
    monkeypatch.setenv("GATE_CMD", f'"{sys.executable}" "{gate.as_posix()}"')
    monkeypatch.setenv("GATE_TMP", (tmp_path / "scratch").as_posix())
    monkeypatch.delenv("GATE_MIN_FREE_BYTES", raising=False)
    monkeypatch.chdir(repo)
    rc = gc.main(["lowdisk", "-m", "x"], disk_usage=fake(int(1.25 * 2 ** 30)))
    out = capsys.readouterr().out
    assert rc == 2 and "refused: only 1.25 GB" in out and "2.00 GB" in out, out
    assert not ran.exists() and g("rev-list", "--count", "HEAD").strip() == "1"
    assert os.listdir(tmp_path / "scratch") == []  # no run folder was made


def test_gated_commit_scratch_cleanup(tmp_path):
    """kaggle/gated_commit.py: a committed run's basetemp folder is deleted; a failed run's is kept and marked, and every
    older failed run's is deleted, so one failed run's scratch remains; nothing else under the scratch root (a folder of
    another name, an unmarked run folder, a file, a link to a folder outside) and nothing outside it is touched; the path
    check refuses anything that is not a run-id folder directly under the root."""
    import shutil
    import subprocess as sp

    gc, script = _gated_commit_module()
    if shutil.which("git") is None:
        pytest.skip("needs git")
    root = tmp_path / "scratch"
    outside = tmp_path / "outside"
    for d in (root, outside / "old_20250101_000000"):
        d.mkdir(parents=True)
    (outside / "data.txt").write_text("keep\n")
    (outside / "old_20250101_000000" / gc.FAILED_MARKER).write_text("a marked folder outside the root\n")
    (root / "pytest-of-x").mkdir()
    (root / "pytest-of-x" / "f.txt").write_text("other\n")
    (root / "keep_20250101_000000").mkdir()  # a run folder from before the cleanup (no marker): left alone
    (root / "keep_20250101_000000" / "f.txt").write_text("old pass\n")
    (root / "old_20250102_000000").mkdir()  # an earlier failed run: deleted by the next failure
    (root / "old_20250102_000000" / gc.FAILED_MARKER).write_text("x\n")
    (root / "loose_20250101_000000").write_text("a file with a run-id name\n")
    link = root / "link_20250101_000000"
    try:
        os.symlink(str(outside / "old_20250101_000000"), str(link), target_is_directory=True)
    except (OSError, NotImplementedError):
        r = sp.run(["cmd", "/c", "mklink", "/J", str(link), str(outside / "old_20250101_000000")], capture_output=True) \
            if os.name == "nt" else None
        if r is None or r.returncode != 0:
            link = None
    snap_out = _tree_snapshot(str(outside))

    # the path check alone
    assert gc.run_dir_or_none(str(root), str(root / "keep_20250101_000000")) is not None
    for p in (root, tmp_path, outside / "old_20250101_000000", root / "pytest-of-x", root / "loose_20250101_000000",
              root / "pytest-of-x" / "nested_20250101_000000"):
        assert gc.run_dir_or_none(str(root), str(p)) is None, p
    assert not gc.remove_run_dir(str(root), str(outside / "old_20250101_000000"))
    if link is not None:
        assert gc.run_dir_or_none(str(root), str(link)) is None
    drive = os.path.abspath(os.sep)
    assert gc.run_dir_or_none(drive, os.path.join(drive, "x_20250101_000000")) is None  # never a drive's root

    repo = tmp_path / "repo"
    repo.mkdir()
    g = lambda *a: sp.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout  # noqa: E731
    g("init", "-q")
    g("config", "user.name", "t")
    g("config", "user.email", "t@example.org")
    (repo / "a.txt").write_text("0\n")
    g("add", "a.txt")
    g("commit", "-q", "-m", "init")
    gate = tmp_path / "fake_gate.py"
    gate.write_text(  # as pytest would: the basetemp folder with a file in it, then the log
        "import os, shlex, sys\n"
        "base = next(o for o in shlex.split(os.environ['PYTEST_ADDOPTS']) if o.startswith('--basetemp='))[11:]\n"
        "os.makedirs(os.path.join(base, 'test0'), exist_ok=True)\n"
        "open(os.path.join(base, 'test0', 'f.bin'), 'wb').write(b'x' * 1000)\n"
        "label = sys.argv[-1]\n"
        "log = os.path.join(os.environ['FAKE_LOGDIR'], f'gate_x_{label}.log')\n"
        "open(log, 'w').write('10 passed in 1.0s\\n----\\ntests: 10; skipped: 0\\nexit: 0\\n')\n"
        "print('log: ' + log.replace(os.sep, '/'))\n"
        "sys.exit(int(os.environ['FAKE_RC']))\n")

    def run(rc, label):
        env = dict(os.environ, GATE_CMD=f'"{sys.executable}" "{gate.as_posix()}"', GATE_TMP=root.as_posix(),
                   FAKE_LOGDIR=str(tmp_path), FAKE_RC=str(rc), GATE_MIN_FREE_BYTES="0")
        env.pop("PYTEST_ADDOPTS", None)
        r = sp.run([sys.executable, script, label, "-m", "change"], cwd=repo, env=env, capture_output=True, text=True)
        return r.returncode, r.stdout

    def runs(prefix):
        return sorted(n for n in os.listdir(root) if n.startswith(prefix + "_"))

    others = {"pytest-of-x", "keep_20250101_000000", "loose_20250101_000000"} | ({link.name} if link is not None else set())
    (repo / "a.txt").write_text("1\n")
    g("add", "a.txt")
    rc, out = run(1, "fail1")
    assert rc == 3 and "scratch kept (failed run)" in out, out
    (f1,) = runs("fail1")
    assert os.path.isfile(root / f1 / gc.FAILED_MARKER) and os.path.isfile(root / f1 / "test0" / "f.bin")
    assert not (root / "old_20250102_000000").exists() and "old_20250102_000000" in out  # the older failure went
    rc, out = run(1, "fail2")
    (f2,) = runs("fail2")
    assert rc == 3 and runs("fail1") == [] and os.path.isfile(root / f2 / gc.FAILED_MARKER), out
    rc, out = run(0, "pass1")
    assert rc == 0 and "scratch removed" in out and runs("pass1") == [], out
    assert g("rev-list", "--count", "HEAD").strip() == "2"
    assert set(os.listdir(root)) == others | {f2}  # one failed run's scratch; everything else as it was
    assert (root / "pytest-of-x" / "f.txt").read_text() == "other\n"
    assert (root / "keep_20250101_000000" / "f.txt").read_text() == "old pass\n"
    assert _tree_snapshot(str(outside)) == snap_out  # nothing outside the root touched (the link's target included)
    if link is not None:
        assert os.path.isdir(link)


def _r33():
    import importlib.util

    p = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "drafts", "r33_cv_ratio.py")
    spec = importlib.util.spec_from_file_location("r33_cv_ratio", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, open(p, encoding="utf-8").read()


def test_r33_folds_ratio_psnr_and_camera_view():
    """R33's pure parts (kaggle/drafts/r33_cv_ratio.py, a draft, not run): the seeded k = 4 folds are balanced,
    deterministic and change with the seed; the ratio leaves out folds whose in-fold gain is not positive and reports
    the ratio of means beside the mean of ratios; PSNR quantizes the render to 8 bits; a C3DGS-style camera becomes
    compute_gn's view (camtoworld the inverse of the transposed world-view matrix, K from the field of view)."""
    import math

    m, _ = _r33()
    f = m.folds(203, 4, 0)
    assert f == m.folds(203, 4, 0) and f != m.folds(203, 4, 1)
    assert sorted({f.count(i) for i in range(4)}) == [50, 51]
    r = m.ratio([(0.2, 0.1), (0.1, 0.1), (-0.05, 0.02), (0.1, 0.0)])
    assert r["per_fold"] == [0.5, 1.0, None, 0.0] and r["undefined_folds"] == [2]
    assert abs(r["mean_of_ratios"] - 0.5) < 1e-12 and abs(r["ratio_of_means"] - (0.055 / 0.0875)) < 1e-12
    assert m.ratio([(-0.1, 0.1), (0.0, 0.2)])["mean_of_ratios"] is None
    q = round(0.501 * 255) / 255
    assert m.psnr8(torch.full((3, 4, 4), 0.501), torch.full((3, 4, 4), q)) > 100  # equal up to float32
    assert abs(m.psnr8(torch.full((3, 2, 2), 0.6), torch.full((3, 2, 2), 0.5)) - (-10 * math.log10((round(0.6 * 255) / 255 - 0.5) ** 2))) < 1e-3
    c2w = torch.eye(4)
    c2w[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    cam = type("Cam", (), {"world_view_transform": torch.linalg.inv(c2w).transpose(0, 1), "image_width": 200,
                           "image_height": 100, "FoVx": 2 * math.atan(1.0), "FoVy": 2 * math.atan(0.5)})()
    v = m.camera_view(cam)
    assert torch.allclose(v["camtoworld"], c2w, atol=1e-6) and (v["width"], v["height"]) == (200, 100)
    assert abs(float(v["K"][0, 0]) - 100.0) < 1e-4 and abs(float(v["K"][1, 1]) - 100.0) < 1e-4


def test_r33_guards_raise_on_any_test_view_access():
    """R33's guards: after install_guards, Scene.getTestCameras, C3DGS's render_and_eval, both psnr bindings and the LPIPS
    entry point raise; the scene readers return no test camera info (counted); guard_scene's test cameras raise on every access; and the script names test cameras only inside
    its guards (no other getTestCameras, test_cameras or render_and_eval in its source)."""
    import re
    import types

    m, src = _r33()
    c3, iu, lp = types.SimpleNamespace(), types.SimpleNamespace(), types.SimpleNamespace()
    import collections

    Scene = type("Scene", (), {"getTestCameras": lambda self: ["view"]})
    Info = collections.namedtuple("Info", "train_cameras test_cameras")
    callbacks = {"Colmap": lambda *a, **k: Info(["t1", "t2"], ["v1", "v2", "v3"])}
    m.install_guards(c3, types.SimpleNamespace(Scene=Scene, sceneLoadTypeCallbacks=callbacks), iu, lp)
    info = callbacks["Colmap"]("src", "images", True)
    assert info.test_cameras == [] and info.train_cameras == ["t1", "t2"] and m.DROPPED[-1] == 3
    for call in (lambda: Scene().getTestCameras(), lambda: c3.render_and_eval(), lambda: iu.psnr(1, 1),
                 lambda: c3.psnr(1, 1), lambda: c3.lpips(1, 1), lambda: lp.lpips(1, 1)):
        with pytest.raises(m.Forbidden):
            call()
    sc = m.guard_scene(types.SimpleNamespace(test_cameras={1.0: ["view"]}))
    for call in (lambda: sc.test_cameras[1.0], lambda: list(sc.test_cameras), lambda: len(sc.test_cameras),
                 lambda: sc.test_cameras.get(1.0), lambda: 1.0 in sc.test_cameras):
        with pytest.raises(m.Forbidden):
            call()
    body = src[src.index("def main():"):]
    assert not re.search(r"getTestCameras|test_cameras|render_and_eval", body)



def test_r33_gram_stability_se_and_usefulness():
    """Amendment 21 e-f's pure parts (kaggle/drafts/r33_cv_ratio.py): frob_packed is the full symmetric Frobenius norm
    from the packed upper triangle; gram_stability divides each metric by its view count (an in-fold sum of three views
    of the same per-view metric against one held-out view reads 0, where the unnormalized form would read 2/3), weights
    splats by their in-fold norm, counts a splat the held-out views never see with relative difference 1, and does not
    depend on the chunk; fold_se gives the naive and the Nadeau-Bengio corrected SE over the finite folds; usefulness
    applies the rule (fewer than 8 scenes, or 1.4826 x MAD < 2 x median SE, is uninformative) and is robust to one
    outlying scene."""
    import math

    m, src = _r33()
    g = torch.Generator().manual_seed(0)
    A = torch.randn(5, 16, 16, generator=g, dtype=torch.float64)
    S = A + A.transpose(1, 2)
    i, j = torch.triu_indices(16, 16)
    P = S[:, i, j]
    assert P.shape == (5, 136)
    assert torch.allclose(m.frob_packed(P), torch.linalg.norm(S, dim=(1, 2)), atol=1e-10)
    X = (S @ S.transpose(1, 2))[:, i, j]  # per-view metrics (PSD)
    assert abs(m.gram_stability(3 * X, X, 3, 1)) < 1e-12  # the same per-view metric: stable
    unnorm = float((m.frob_packed(3 * X - X)).sum() / m.frob_packed(3 * X).sum())
    assert abs(unnorm - 2 / 3) < 1e-12  # what the unnormalized form would read
    out = X.clone()
    out[4] = 0.0  # splat 4 is never seen by the held-out views
    f = m.frob_packed(X)
    expect = float(f[4] / f.sum())
    assert abs(m.gram_stability(2 * X, out, 2, 1) - expect) < 1e-12
    assert abs(m.gram_stability(2 * X, out, 2, 1, chunk=2) - expect) < 1e-12
    assert math.isnan(m.gram_stability(torch.zeros(3, 136), torch.zeros(3, 136), 3, 1))
    se = m.fold_se([1.0, 2.0, None, 4.0, 3.0])
    sd = math.sqrt(sum((x - 2.5) ** 2 for x in (1, 2, 3, 4)) / 3)
    assert se["k"] == 4 and abs(se["sd"] - sd) < 1e-12 and abs(se["se_naive"] - sd / 2) < 1e-12
    assert abs(se["se"] - sd * math.sqrt(1 / 4 + 1 / 3)) < 1e-12 and abs(se["se"] / se["se_naive"] - 1.5275) < 1e-4
    assert m.fold_se([1.0, None, float("nan")])["se"] is None
    sc = [f"s{k}" for k in range(10)]
    spread = dict(zip(sc, [0.1 * k for k in range(10)]))  # MAD 0.25 -> S_between 0.3707
    u = m.usefulness(spread, dict.fromkeys(sc, 0.1))
    assert u["informative"] and abs(u["s_between"] - 1.4826 * 0.25) < 1e-12 and u["median_se"] == 0.1
    assert not m.usefulness(spread, dict.fromkeys(sc, 0.2))["informative"]  # 0.3707 < 0.4
    flat = dict(zip(sc, [1.0 + 0.01 * k for k in range(9)] + [-1.06]))  # one outlier: the SD is large, the MAD is not
    u = m.usefulness(flat, dict.fromkeys(sc, 0.05))
    assert not u["informative"] and u["sd"] > 2 * 0.05 and u["s_between"] < 2 * 0.05
    few = dict(spread, s0=None, s1=None, s2=None)
    u = m.usefulness(few, dict.fromkeys(sc, 0.01))
    assert not u["informative"] and u["n_with_value"] == 7 and "fewer than 8" in u["reason"]
    assert m.MIN_SCENES == 8 and m.PROBE_SEED_D == 100
    body = src[src.index("def main():"):]
    for tok in ("gn_fold(out_cams, f)", "gram_stability(in_rows, out_rows", "gn_fold(out_cams, PROBE_SEED_D)",
                "M_total.index_select(0, ids) - out_rows", "(vis_total - vf.long())", '"D_f": D_f', "fold_se("):
        assert tok in body, tok


def test_r33_session_notebooks_order_and_wheel_key(tmp_path, monkeypatch):
    """Amendment 21 j-k: the builder writes two notebooks at one pin, session 1 counter alone and session 2 the other
    nine largest first (e6_scenes.N_SPLATS), together the ten scenes; both run the scene list in the order given; the
    wheel key's GPU part is 'major.minor' as the E5-E7 keys (a T4 gives 'sm7.5'); every committed R33 notebook equals the
    builder's output at the pin it carries."""
    import ast
    import importlib.util
    import json
    import re

    import e6_scenes

    repo = os.path.dirname(os.path.dirname(HERE))
    p = os.path.join(repo, "kaggle", "drafts", "build_r33_notebook.py")
    spec = importlib.util.spec_from_file_location("build_r33_notebook", p)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    s1, s2 = b.SESSIONS["s1"][2], b.SESSIONS["s2"][2]
    assert s1 == ["counter"]
    assert s2 == sorted(s2, key=lambda s: -e6_scenes.N_SPLATS[s]) and "counter" not in s2
    assert sorted(s1 + s2) == sorted(["bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom",
                                      "flowers", "treehill", "train"])
    monkeypatch.setattr(b, "HERE", str(tmp_path))
    b.build("0123abcd")
    for sess, (name, _, scenes) in b.SESSIONS.items():
        nb = json.load(open(tmp_path / name, encoding="utf-8"))
        setup, run = nb["cells"][-2]["source"], nb["cells"][-1]["source"]
        ast.parse(setup)
        ast.parse(run)
        assert 'PIN, REPO, C3DGS, WORK = "0123abcd"' in setup and f'"session": "{sess}"' in setup
        assert f"SCENES = {scenes!r}" in run and "N_SPLATS" not in run and f"r33_{sess}_bundle" in run
        assert 'cap = ".".join(map(str, torch.cuda.get_device_capability(0)))' in setup
        assert '-sm{cap}"' in setup and 'TORCH_CUDA_ARCH_LIST"] = cap' in setup
    cap = ".".join(map(str, (7, 5)))
    assert re.fullmatch(r"[0-9a-f]{12}-[0-9a-f]{8}-torch2\.11\.0_cu130-sm7\.5",
                        f"{'33734f894b0a'}-{'95f8de51'}-torch{'2.11.0+cu130'.replace('+', '_')}-sm{cap}")
    for name, _, _ in b.SESSIONS.values():
        committed = os.path.join(repo, "kaggle", "drafts", name)
        if os.path.exists(committed):
            text = open(committed, encoding="utf-8").read()
            (pin,) = re.findall(r'PIN, REPO, C3DGS, WORK = "([0-9a-f]+)"', json.loads(text)["cells"][-2]["source"])
            b.build(pin)
            assert open(tmp_path / name, encoding="utf-8").read() == text, name


def _r33_builder(tmp_path=None):
    import importlib.util

    p = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "drafts", "build_r33_notebook.py")
    spec = importlib.util.spec_from_file_location("build_r33_notebook_guards", p)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return b


def test_r33_notebook_deadline_guard_arithmetic():
    """R33's notebooks (2026-12-01): a scene starts only if elapsed + its high estimate (Amendment 21 l: 0.9 h) + 15 min
    for the zip stays within 11 h; the run cell defers the rest with a DEFERRED line and runs no third session."""
    b = _r33_builder()
    assert b.HIGH_S == 0.9 * 3600 and b.ZIP_S == 15 * 60 and b.LIMIT_S == 11 * 3600
    edge = 11 * 3600 - 0.9 * 3600 - 15 * 60  # 9.85 h
    assert b.may_start(0) and b.may_start(edge) and not b.may_start(edge + 1)
    assert abs(edge / 3600 - 9.85) < 1e-12
    assert not b.may_start(10 * 3600) and b.may_start(5 * 3600, high_s=0, zip_s=0, limit_s=5 * 3600)
    # nine scenes at the high end from a 0.25 h setup: the guard defers none (setup + 9 x 0.9 h = 8.35 h)
    t, started = 0.25 * 3600, []
    for s in b.SESSIONS["s2"][2]:
        if b.may_start(t):
            started.append(s)
            t += b.HIGH_S
    assert len(started) == 9
    # a slow session (1.5 h per scene, a 1.2 h wheel build): the guard stops before the scene that would cross 11 h
    t, started, deferred = 1.2 * 3600, [], []
    for s in b.SESSIONS["s2"][2]:
        if b.may_start(t):
            started.append(s)
            t += 1.5 * 3600
        else:
            deferred.append(s)
    assert started == b.SESSIONS["s2"][2][:6] and deferred == b.SESSIONS["s2"][2][6:]
    assert 1.2 + 6 * 1.5 <= 11 + 1e-9  # the last started scene ends at 10.2 h at that pace
    for sess in ("s1", "s2"):
        run = b.cells_for(sess, "0123abcd")[-1]["source"]
        for tok in ("if not may_start(elapsed):", 'print(f"DEFERRED {scene}:', 'STATUS["deferred"].append(scene)',
                    "A third session would be a departure from Amendment 21", "SESSION_T0"):
            assert tok in run, (sess, tok)
        assert "SESSION_T0 = time.time()" in b.cells_for(sess, "0123abcd")[-2]["source"]


def test_r33_notebook_zip_rewritten_after_every_scene(tmp_path):
    """R33's notebooks (2026-12-01): rewrite_bundle replaces the bundle zip with one holding everything in the work
    folder (through a temporary name, so no half-written zip), so after each scene the zip holds every finished scene;
    the run cell calls it after every scene, passed or failed (a failed download included), and once at the end."""
    import zipfile

    b = _r33_builder()
    work, bundle = tmp_path / "r33", tmp_path / "r33_s2_bundle.zip"
    work.mkdir()
    (work / "setup.json").write_text("{}")
    for i, scene in enumerate(("treehill", "flowers", "drjohnson")):
        (work / scene).mkdir()
        (work / scene / f"r33_{scene}.json").write_text(f'{{"ratio": {i}}}')
        (work / f"log_{scene}.txt").write_text("log")
        assert b.rewrite_bundle(str(work), str(bundle)) == str(bundle)
        names = set(zipfile.ZipFile(bundle).namelist())
        done = {"treehill", "flowers", "drjohnson"}.intersection(
            s for s in ("treehill", "flowers", "drjohnson")[: i + 1])
        assert {f"{s}/r33_{s}.json" for s in done} <= names and {f"log_{s}.txt" for s in done} <= names
        assert "setup.json" in names
        assert sorted(os.listdir(tmp_path)) == ["r33", "r33_s2_bundle.zip"]  # no temporary left
    with pytest.raises(AssertionError):
        b.rewrite_bundle(str(work), str(tmp_path / "no_suffix"))
    for sess in ("s1", "s2"):
        run = b.cells_for(sess, "0123abcd")[-1]["source"]
        body = run[run.index("def queue("):run.index("PARALLEL = False")]
        assert "except Exception:" in body and 'outcome = "prepare failed"' in body
        assert body.rstrip().endswith('print(f"{os.path.basename(BUNDLE)} rewritten after {scene}", flush=True)')
        assert body.count("save_and_zip()") == 2  # after a deferred scene and after every finished one
        assert f'BUNDLE = "/kaggle/working/r33_{sess}_bundle.zip"' in run and "rewrite_bundle(WORK, BUNDLE)" in run
        assert run.split("[t.start() for t in ts]; [t.join() for t in ts]")[1].lstrip().startswith("save_and_zip()")


def test_r33_notebook_session2_wheel_key_and_counter():
    """R33's session 2 notebook (2026-12-01, Amendment 21 j): a first code cell EXPECTED_WHEEL_KEY = "" that stops the
    notebook while empty; after setup, a key other than session 1's, or a C3DGS checkout other than the pinned commit,
    puts counter first (once) and prints WHEEL/BUILD CHANGED; equal key and build leave the nine as they are. Session 1
    has no such cell."""
    b = _r33_builder()
    nine = b.SESSIONS["s2"][2]
    k, c = "33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5", "c3" * 20
    ok = {"ok": True, "head": c}
    assert b.session_scenes(nine, k, k, ok, c) == (nine, [])
    assert b.session_scenes(nine, " " + k + "\n", k, ok, c) == (nine, [])  # pasted with whitespace
    s, why = b.session_scenes(nine, k.replace("2.11.0", "2.12.0"), k, ok, c)
    assert s == ["counter"] + nine and len(why) == 1 and "wheel key" in why[0]
    s, why = b.session_scenes(nine, k, k, {"ok": True, "head": "d" * 40}, c)
    assert s == ["counter"] + nine and "C3DGS checkout" in why[0]
    s, why = b.session_scenes(nine, "", k, {}, c)
    assert s == ["counter"] + nine and len(why) == 2
    assert b.session_scenes(["counter"] + nine, "x", k, ok, c)[0] == ["counter"] + nine  # never twice
    cells2, cells1 = b.cells_for("s2", "0123abcd"), b.cells_for("s1", "0123abcd")
    assert [x["cell_type"] for x in cells2] == ["markdown", "code", "code", "code"]
    assert [x["cell_type"] for x in cells1] == ["markdown", "code", "code"]
    first = cells2[1]["source"]
    assert 'EXPECTED_WHEEL_KEY = ""' in first and "raise RuntimeError" in first
    with pytest.raises(RuntimeError, match="EXPECTED_WHEEL_KEY is empty"):
        exec(first, {})
    exec(first.replace('EXPECTED_WHEEL_KEY = ""', f'EXPECTED_WHEEL_KEY = "{k}"'), {})
    run2 = cells2[-1]["source"]
    assert "session_scenes(SCENES, EXPECTED_WHEEL_KEY, key, build, e3q_c3dgs.C3DGS_COMMIT)" in run2
    assert 'print("WHEEL/BUILD CHANGED: counter re-runs (Amendment 21 j):"' in run2
    assert run2.index("SCENES, CHANGED = session_scenes(") < run2.index("qs = [SCENES[0::2]")
    run1 = cells1[-1]["source"]
    assert "EXPECTED_WHEEL_KEY" not in "".join(x["source"] for x in cells1) and "CHANGED = []" in run1
    assert "session_scenes(SCENES" not in run1


def test_r33_notebook_session2_run_cell_end_to_end(tmp_path, monkeypatch, capsys):
    """R33's session 2 run cell, executed as written against stand-ins (the downloads, the layout, r33_cv_ratio.py's
    process) and a fake clock (setup ends at 1.2 h, each scene takes 1.5 h): a changed key puts counter first; a failed
    download fails that scene and the next one starts; the zip is rewritten after every scene and holds each finished
    one; the scenes that could not finish by 11 h print DEFERRED and are recorded; nothing else is run."""
    import json
    import subprocess as real_sp
    import sys as real_sys
    import threading
    import types
    import zipfile

    b = _r33_builder()
    run = b.cells_for("s2", "0123abcd")[-1]["source"]
    root = tmp_path.as_posix()
    run = run.replace('"/kaggle/working/', f'"{root}/kaggle_working/').replace('f"/tmp/', f'f"{root}/tmp/')
    (tmp_path / "kaggle_working").mkdir()
    work = tmp_path / "kaggle_working" / "r33"
    work.mkdir()
    clock = {"t": 1.2 * 3600}
    fake_time = types.SimpleNamespace(time=lambda: clock["t"])
    calls = []

    def fake_run(cmd, **k):
        scene = cmd[cmd.index("--scene") + 1]
        calls.append(scene)
        os.makedirs(work / scene, exist_ok=True)
        (work / scene / f"r33_{scene}.json").write_text(json.dumps({"ratio": 0.5}))
        clock["t"] += 1.5 * 3600
        return types.SimpleNamespace(returncode=0, stdout=f"{scene}: finished\n", stderr="")

    def fetch_scene(url, scene, inria, members=None):
        if scene == "flowers":
            raise OSError("range request failed")
        os.makedirs(inria, exist_ok=True)
        open(os.path.join(inria, "cfg_args"), "w").write("Namespace(images='images')")

    nine = b.SESSIONS["s2"][2]
    scenes = ["counter"] + nine
    fakes = {
        "e3p_inria": types.SimpleNamespace(ARCHIVE_URL="u", fetch_scene=fetch_scene,
                                           parse_cfg_args=lambda s: {"images": "images"}),
        "e5_data": types.SimpleNamespace(ensure_data=lambda a, f: 0.0),
        "e6_scenes": types.SimpleNamespace(DATASET={s: "d" for s in scenes}, DATA_FACTOR={s: 1 for s in scenes},
                                           INRIA_PINS={s: [] for s in scenes}, START_DEVICE={s: "cuda" for s in scenes}),
    }
    for name, mod in fakes.items():
        monkeypatch.setitem(real_sys.modules, name, mod)
    k = "33734f894b0a-95f8de51-torch2.11.0_cu130-sm7.5"
    ns = {"glob": __import__("glob"), "json": json, "os": os, "shutil": __import__("shutil"), "sys": real_sys,
          "threading": threading, "time": fake_time, "subprocess": types.SimpleNamespace(run=fake_run, PIPE=real_sp.PIPE),
          "REPO": "repo", "C3DGS": "c3dgs", "WORK": work.as_posix(), "SESSION_T0": 0.0, "key": k,
          "build": {"ok": True, "head": "c" * 40}, "EXPECTED_WHEEL_KEY": k.replace("cu130", "cu128"),
          "e3q_c3dgs": types.SimpleNamespace(C3DGS_COMMIT="c" * 40, layout_model=lambda i, m: os.makedirs(m, exist_ok=True))}
    exec(run, ns)
    out = capsys.readouterr().out
    assert "WHEEL/BUILD CHANGED: counter re-runs (Amendment 21 j): wheel key" in out
    ran = ["counter", "treehill", "drjohnson", "playroom", "truck", "kitchen"]
    assert calls == ran  # flowers failed in its download; room, bonsai and train deferred (10.2 h > 9.85 h)
    assert "flowers gpu 0 exit prepare failed" in out and "OSError: range request failed" in out
    assert all(f"DEFERRED {s}: elapsed 10.20 h" in out for s in ("room", "bonsai", "train"))
    assert "A third session would be a departure from Amendment 21" in out
    st = json.load(open(work / "session_s2.json"))
    assert st["scenes"] == scenes and st["deferred"] == ["room", "bonsai", "train"] and st["changed"]
    assert st["finished"]["flowers"]["exit"] == "prepare failed" and st["finished"]["kitchen"]["exit"] == 0 and "room" not in st["finished"]
    assert out.count("r33_s2_bundle.zip rewritten after") == 7  # every scene that started, the failed one included
    names = set(zipfile.ZipFile(tmp_path / "kaggle_working" / "r33_s2_bundle.zip").namelist())
    assert {f"{s}/r33_{s}.json" for s in ran} <= names and {f"log_{s}.txt" for s in ran + ["flowers"]} <= names
    assert "session_s2.json" in names and not any(n.startswith(("room", "bonsai", "train", "log_room", "log_bonsai", "log_train")) for n in names)


def test_section_28_bd_robustness_computation():
    """check_s28 (FINDINGS section 28, declared at 39d41733): on all 86 BD values the registered BD's tool and own parabola
    agree, scipy's PCHIP and the own PCHIP agree, the registered values are reproduced, the slope-sign recount equals the
    vertex count, and no registered decision would differ under PCHIP; the own PCHIP also matches scipy on hand curves."""
    import check_s28 as c

    out, F = c.facts()
    assert len(F["agree_reg"]) == 86 and all(F["agree_reg"]) and all(F["agree_pchip"])
    assert F["reg_match"] and all(F["reg_match"]) and all(F["recount_same"])
    assert [r[1] == r[2] for r in F["decisions"]["rows"]] == [True] * 5
    assert c.DECLARATION == "39d41733" and c.TAU == 1.0
    # hand curves: rising, falling at one end, and a peak in the middle (scipy's end and interior rules)
    from scipy.interpolate import PchipInterpolator

    for ys in ((20.0, 20.4, 20.6), (20.0, 20.5, 20.4), (20.3, 20.0, 20.6), (21.0, 20.2, 20.1)):
        p = {j: (b, y) for j, b, y in zip((-1, 0, 1), (1.0e7, 1.4e7, 2.3e7), ys)}
        q = {j: (b, y) for j, b, y in zip((-1, 0, 1), (1.1e7, 1.5e7, 2.0e7), (20.1, 20.3, 20.5))}
        lo, hi = c.shared(p, q)
        x, y = c._sorted_xy(p)
        assert abs(c._hermite_integral(x, y, c._slopes(x, y), lo, hi) - PchipInterpolator(x, y).integrate(lo, hi)) < 1e-12
        assert abs(c.own_pchip_mean(p, q) - c.pchip_tool(p, q)) < 1e-12
    # the text, its summary and Sources entry, and CLAIMS E20 and E21 restate it
    res = c.run()
    assert res["fails"] == [] and res["n_numbers"] >= 40
    import re

    claims = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "paper", "CLAIMS.md"), encoding="utf-8").read()
    txt = open(c.FINDINGS, encoding="utf-8").read()
    sec = txt[txt.index("## 28. BD robustness"):]
    for rid in ("E20", "E21"):
        (body,) = re.findall(rf"^\| {rid} \|(.*)$", claims, re.M)
        cells = [x.strip() for x in body.split(" | ")]
        assert len(cells) == 7 and cells[3].startswith("`check_s28.py`"), rid
        for tok in c.NUM.findall(cells[0] + " " + cells[5]):
            assert tok in sec or tok.lstrip("+-") in sec, (rid, tok)


def test_claims_group_h_restates_section_26():
    """paper/CLAIMS.md group H (E7): every number in a row's claim and limits is in FINDINGS section 26 (the two the limits
    quote from Amendment 20 f are there or in section 22), each row's check is check_s26.py, the post-hoc rows are labelled
    so, Gap 3 points to them, and paper/tex/check_tex.py reads H rows as citations."""
    import importlib.util
    import re

    import check_s26 as c

    repo = os.path.dirname(os.path.dirname(HERE))
    claims = open(os.path.join(repo, "paper", "CLAIMS.md"), encoding="utf-8").read()
    txt = open(c.FINDINGS, encoding="utf-8").read()
    sec = txt[txt.index("## 26. E7"):]
    rows = re.findall(r"^\| (H\d+) \|(.*)$", claims, re.M)
    assert [r[0] for r in rows] == [f"H{i}" for i in range(1, 16)]
    # H15 restates section 27 (perceptual secondaries, check_s27.py), checked in test_section_27_perceptual_bd_computation
    rows = [r for r in rows if r[0] != "H15"]
    for rid, body in rows:
        cells = [x.strip() for x in body.split(" | ")]
        assert cells[3].startswith("`check_s26.py`"), rid
        for tok in c.NUM.findall(cells[0] + " " + cells[5]):
            assert tok.lstrip("+-") in sec or tok in txt, (rid, tok)
    status = {rid: body.split(" | ")[1] for rid, body in rows}
    assert status["H1"].startswith("confirmatory") and status["H2"].startswith("confirmatory")
    for rid in ("H4", "H5", "H7", "H8", "H9", "H10"):
        assert c.POST_HOC_LABEL in status[rid], rid
    assert "declared at `c95c369f` before unblinding" in status["H6"]
    assert "~~**Amendment 18 note 2's quantizer records, and why OGC's lead shrinks with fine-tuning.**~~" in claims

    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(repo, "paper", "tex", "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    assert ct.cited_ids(" s26; H1, H5") == (["H1", "H5"], [])


def test_claims_numbers_in_their_cited_sources():
    """bench/gn/check_claims_numbers.py (2026-12-05, from the report-only audit in audits/claims_numbers_20261205/):
    every number in every CLAIMS row of groups A-H is, sign included, in a FINDINGS section, the summary or a PREREG
    amendment the row cites, exactly or as the cited value rounded to the decimals CLAIMS prints; identifiers are in an
    allowlist with a reason each. Small integers pass trivially; counts are verified by the section checkers. From
    2026-12-11 an unsigned number matches only a non-negative source; MAGNITUDE (an unsigned number whose row's words
    carry its sign) is empty from 2026-12-13, E13 being written with signed values, and stays empty. It passes on the
    committed CLAIMS and fails on a planted wrong digit, a flipped sign, a dropped minus (also E13's -25.9%) and a
    number from an uncited section; the summary citation is read (C1's -0.10% needs it)."""
    import check_claims_numbers as cn

    res = cn.run()
    assert res["fails"] == [] and res["n_rows"] == 99 and res["n_numbers"] >= 700
    claims = cn.read(cn.CLAIMS)
    rows = dict(cn.rows(claims))
    for (rid, tok), why in cn.ALLOW.items():  # every allowlist entry is used, and says why
        assert why and (None, tok) in {(None, v) for s, v in cn.numbers(rows[rid])}, (rid, tok)
    secs, front = cn.findings_parts()
    amends = cn.prereg_amendments()
    for rid, tok in cn.ALLOW:  # and only an identifier its row's citations cannot verify stays (2026-12-10)
        src, names = cn.cited_text(rows[rid], secs, front, amends)
        assert not (names and cn.matches("", tok, cn.numbers(src))), (rid, tok)
    assert cn.MAGNITUDE == {}  # 2026-12-13 (FINDINGS' process note): E13 written signed; an entry needs pinned support
    # E13 with the minus of its -25.9% dropped fails: no entry lets an unsigned number match a negative source
    e13 = "size changes by -25.9% to"
    assert claims.count(e13) == 1
    assert cn.run(claims.replace(e13, "size changes by 25.9% to"))["fails"] == [
        "E13: 25.9 is not in its cited sources s20, Am18"]

    def plant(old, new):
        assert claims.count(old) == 1, old
        return cn.run(claims.replace(old, new))["fails"]

    # a wrong digit
    bad = plant("`Δ_bar` -0.020086807 dB", "`Δ_bar` -0.020086817 dB")
    assert bad == ["H1: -0.020086817 is not in its cited sources s26, s35, Am20"], bad
    # a flipped sign (s23 b prints -0.042281; the magnitude alone would pass)
    bad = plant("(-0.0262; -0.0423 with j = 0 seed 1)", "(-0.0262; +0.0423 with j = 0 seed 1)")
    assert bad == ["G2: +0.0423 is not in its cited sources s23"], bad
    # a dropped minus (2026-12-11): unsigned, 0.0423 must match a non-negative source, and s23 has none
    bad = plant("(-0.0262; -0.0423 with j = 0 seed 1)", "(-0.0262; 0.0423 with j = 0 seed 1)")
    assert bad == ["G2: 0.0423 is not in its cited sources s23"], bad
    # a number from an uncited section: 0.006479600 is E5's 2 x SE_noise, in section 19 only
    secs, front = cn.findings_parts()
    assert [k for k, v in secs.items() if "0.006479600" in v] == ["19"] and "0.006479600" not in front
    bad = plant("statistic 3.612 against 2.841", "statistic 0.006479600 against 2.841")
    assert bad == ["H1: 0.006479600 is not in its cited sources s26, s35, Am20"], bad
    # the summary citation is a source: without it C1's -0.10% (summary "Run 4") fails
    bad = plant('| s5 "Verdict"; summary "Run 4" |', '| s5 "Verdict" |')
    assert any(b.startswith("C1: -0.10 is not in its cited sources s5") for b in bad), bad
    # the matcher: rounding to the printed decimals, the sign rules, sentence-final numbers
    assert cn.matches("-", "0.0423", [("-", "0.042281")]) and not cn.matches("+", "0.0423", [("-", "0.042281")])
    assert not cn.matches("", "0.0423", [("-", "0.042281")]) and not cn.matches("-", "0.0423", [("", "0.042281")])
    assert cn.matches("", "0.0423", [("-", "0.042281")], magnitude=True) and cn.matches("", "0.0423", [("", "0.042281")])
    assert cn.matches("", "0.0423", [("+", "0.042281")]) and not cn.matches("-", "0.0423", [("+", "0.042281")])
    assert cn.matches("", "77.7", [("", "77.66")]) and not cn.matches("", "77.6", [("", "77.66")])
    assert cn.numbers("t = 6.16. And 1,063 runs; -0.10%") == [("", "6.16"), ("", "1,063"), ("-", "0.10")]


def test_paper_figs_recheck_from_the_repo():
    """paper/figs/check_figs.py: every table cell and plotted value in paper/figs/out/ recomputed independently from
    the committed bundles and matched against the FINDINGS values it mirrors. The outputs are committed after the
    scripts, so without paper/figs/out/ (that one commit) the test is skipped, not passed."""
    import importlib.util

    repo = os.path.dirname(os.path.dirname(HERE))
    path = os.path.join(repo, "paper", "figs", "check_figs.py")
    if not os.path.isdir(os.path.join(repo, "paper", "figs", "out")):
        pytest.skip("paper/figs/out/ not generated (run paper/figs/make_all.py)")
    spec = importlib.util.spec_from_file_location("check_figs", path)
    cf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cf)
    res = cf.run()
    assert res["fails"] == [] and res["n_checks"] > 900


def test_paper_tex_numbers_and_claims_references(tmp_path):
    """paper/tex/check_tex.py: every number in the paper's LaTeX sources appears in the FINDINGS sections and CLAIMS
    rows its line cites (or is a listed constant), and every result sentence cites a CLAIMS row. It passes on the
    committed sources, and fails on a copy with one planted wrong number and on a copy with one citation removed."""
    import importlib.util
    import shutil

    repo = os.path.dirname(os.path.dirname(HERE))
    tex = os.path.join(repo, "paper", "tex")
    if not os.path.isfile(os.path.join(tex, "check_tex.py")):
        pytest.skip("paper/tex/ not present")
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(tex, "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    res = ct.run()
    assert res["fails"] == [] and res["n_numbers"] >= 60 and res["n_result_lines"] >= 30

    for name in os.listdir(tex):
        if name.endswith(".tex"):
            shutil.copy(os.path.join(tex, name), tmp_path / name)
    sec3 = (tmp_path / "sec3_replication.tex").read_text(encoding="utf-8")
    assert sec3.count("$\\bar P_1 = 0.3558$ dB") == 1
    (tmp_path / "sec3_replication.tex").write_text(sec3.replace("$\\bar P_1 = 0.3558$ dB", "$\\bar P_1 = 0.3585$ dB"),
                                                   encoding="utf-8")
    bad = ct.run(str(tmp_path))["fails"]
    assert len(bad) == 1 and "0.3585 is not in its cited sources s19, A2" in bad[0]

    (tmp_path / "sec3_replication.tex").write_text(sec3.replace("% s19 per-scene table; B1", "% s19 per-scene table"),
                                                   encoding="utf-8")
    bad = ct.run(str(tmp_path))["fails"]  # also 0.0003, which only B1 holds
    line = next(i for i, ln in enumerate(sec3.splitlines(), 1) if ln.endswith("% s19 per-scene table; B1"))
    assert any("without a CLAIMS row" in b for b in bad) and all(b.startswith(f"sec3_replication.tex:{line}:") for b in bad)
    (tmp_path / "sec3_replication.tex").write_text(sec3, encoding="utf-8")

    # a count: "6 of 7" positive scenes planted as "5 of 7" (both integers pass the 0-10 allowance as numbers)
    sec5 = (tmp_path / "sec5_finetuning.tex").read_text(encoding="utf-8")
    assert sec5.count("positive on 6 of 7 scenes") == 1
    (tmp_path / "sec5_finetuning.tex").write_text(sec5.replace("positive on 6 of 7 scenes", "positive on 5 of 7 scenes"),
                                                  encoding="utf-8")
    bad = ct.run(str(tmp_path))["fails"]
    assert len(bad) == 1 and "the count 5 of 7 is not in its cited sources s21, F1" in bad[0]

    # a figure named in a comment is not a CLAIMS row: a result line citing only "Fig.1" lacks one
    (tmp_path / "sec5_finetuning.tex").write_text(sec5.replace('% s21 "The verdict"; F1\n', "% Fig.1\n", 1),
                                                  encoding="utf-8")
    bad = ct.run(str(tmp_path))["fails"]
    assert any("without a CLAIMS row" in b for b in bad)


def test_paper_tex_claims_ids_are_explicit_citation_items(tmp_path):
    """check_tex.cited_ids: a CLAIMS row is cited only as its own ';'-separated item (optionally with one
    parenthetical); an ID inside a phrase ("common E5 limits") fails as ambiguous instead of resolving to that row,
    and quoted FINDINGS titles ("What E5 settles") are ignored."""
    import importlib.util
    import shutil

    repo = os.path.dirname(os.path.dirname(HERE))
    tex = os.path.join(repo, "paper", "tex")
    if not os.path.isfile(os.path.join(tex, "check_tex.py")):
        pytest.skip("paper/tex/ not present")
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(tex, "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)

    assert ct.cited_ids(" Am15 d; CLAIMS common E5 limits") == ([], ["E5"])
    assert ct.cited_ids(" Am15 d; A1 (the common limits block)") == (["A1"], [])
    assert ct.cited_ids(' s19 "What E5 settles"; A2; CLAIMS Gap 8') == (["A2"], [])
    assert ct.cited_ids(" s19, s21; A4, A5") == (["A4", "A5"], [])
    assert ct.cited_ids(" Am17 Note 2 C2, C7") == ([], ["C2", "C7"])

    # planted in a real source: Section 2's A1 comment written back as the old phrase fails, on that line only
    for name in os.listdir(tex):
        if name.endswith(".tex"):
            shutil.copy(os.path.join(tex, name), tmp_path / name)
    sec2 = (tmp_path / "sec2_setup.tex").read_text(encoding="utf-8")
    old = "; Am15 d; A1 (the common limits block)\n"
    assert sec2.count(old) == 1
    (tmp_path / "sec2_setup.tex").write_text(sec2.replace(old, "; Am15 d; CLAIMS common E5 limits\n"), encoding="utf-8")
    line = next(i for i, ln in enumerate(sec2.splitlines(), 1) if ln.endswith(old.rstrip("\n")))
    bad = ct.run(str(tmp_path))["fails"]
    assert len(bad) == 1 and bad[0].startswith(f"sec2_setup.tex:{line}: 'E5'") and "ambiguous ID" in bad[0]


def test_check_tex_accepts_a_rounded_number_only_when_unambiguous(tmp_path, monkeypatch):
    """paper/tex/check_tex.py's rounding, on hand-made FINDINGS and CLAIMS: a prose number rounded from a more precise cited
    number passes; a wrong digit, too few significant digits and two different numbers rounding to it each fail; one
    quantity printed at two precisions is not ambiguous; rows decide before sections; uncited lines stay exact; a number
    more precise than its source fails; a count stays exact. A prose number carries its source's sign (rule 6, from
    2026-12-12: an unsigned number matches only a non-negative source)."""
    import importlib.util

    repo = os.path.dirname(os.path.dirname(HERE))
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(repo, "paper", "tex", "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    claims, findings = tmp_path / "CLAIMS.md", tmp_path / "FINDINGS.md"
    claims.write_text("| H1 | mean -0.020086807, SE 0.005561656, 2.365, and 0.01231 and 0.01234; twice 0.254563023 and 0.2546 |\n"
                      "| H2 | 1,117.42 and 3 of 7 |\n| H3 | 0.0208 |\n", encoding="utf-8")
    findings.write_text("## 26. E7\nvalues 7.77777, and -0.020086111 only here\n", encoding="utf-8")
    monkeypatch.setattr(ct, "CLAIMS", str(claims))
    monkeypatch.setattr(ct, "FINDINGS", str(findings))
    tex = tmp_path / "tex"
    tex.mkdir()

    def res(line):
        (tex / "a.tex").write_text(line + "\n", encoding="utf-8")
        return ct.run(str(tex))

    # a rounded number passes, and is counted as rounded; an exact one is not
    r = res("The mean was $-0.0201$ dB. % H1")
    assert r["fails"] == [] and r["n_rounded"] == 1
    assert res("The mean was $-0.020086807$ dB. % H1")["n_rounded"] == 0
    assert res("The SE was 0.00556. % H1")["fails"] == []
    # a wrong digit fails
    assert res("The mean was 0.0202 dB. % H1")["fails"][0].endswith("0.0202 is not in its cited sources H1")
    assert res("The SE was 0.00557. % H1")["fails"]
    # too few significant digits fails
    bad = res("The mean was $-0.02$ dB. % H1")["fails"]
    assert len(bad) == 1 and "too few significant digits" in bad[0]
    assert ct.significant("0.020") == 2 and ct.significant("0.02") == 1 and ct.significant("790") == 2
    # two different numbers round to it: ambiguous, and the report names both
    bad = res("The value was 0.0123. % H1")["fails"]
    assert len(bad) == 1 and "is ambiguous" in bad[0] and "0.01231" in bad[0] and "0.01234" in bad[0]
    # but each is exact, and one quantity printed at two precisions is one number
    assert res("The value was 0.01231. % H1")["fails"] == []
    assert res("The value was 0.255. % H1")["fails"] == []
    # ties may round either way, and thousands separators are read
    assert res("A value of 2.37, and 2.36. % H1")["fails"] == []
    assert res("A value of 1,117. % H2")["fails"] == []
    # a cited row decides before a cited section: the section's other number makes no ambiguity
    assert res("The mean was $-0.0201$ dB. % s26; H1")["fails"] == []
    assert res("A value of 7.78. % s26; H1")["fails"] == []
    assert res("A value of 7.78. % H1")["fails"]
    # an uncited line stays exact; more precise than its source fails; a count stays exact
    assert any("is not in FINDINGS or CLAIMS" in x for x in res("It read 7.78.")["fails"])
    assert res("A value of 0.02080. % H3")["fails"]
    assert res("On 3 of 8 scenes. % H2")["fails"]
    # the real sources: no line changes its verdict
    monkeypatch.undo()
    assert ct.run()["fails"] == []


def test_paper_tex_references_use_ref():
    """No prose line of paper/tex names a section, table or figure by a hard-coded number; each goes through \\ref.
    A citation's optional argument (``\\citep[Table~8]{key}``) points into another work and is not read."""
    import glob
    import re

    tex = os.path.join(os.path.dirname(os.path.dirname(HERE)), "paper", "tex")
    hard = re.compile(r"\b(?:Sections?|Sec\.|Tables?|Figures?|Figs?\.|Appendix)[~ ]*[A-Z]?\d")
    for path in glob.glob(os.path.join(tex, "*.tex")):
        for i, line in enumerate(open(path, encoding="utf-8").read().splitlines(), 1):
            text = re.sub(r"\\cite[pt]?\[[^\]]*\]", " ", re.split(r"(?<!\\)%", line)[0])
            if "\\TODO" not in text:
                assert not hard.search(text), f"{os.path.basename(path)}:{i}"


def test_paper_tex_quoted_numbers_check_the_quote_ledger(tmp_path, monkeypatch):
    """check_tex rule 5: a ``quoted <bibkey>`` item lets a line's numbers come from paper/QUOTES.md's Number cells for
    that key (exactly as printed) and stands in for the CLAIMS row; an unknown key, a key outside references.bib, a
    number not in the key's cells and a quoted number on a line without the item fail. A ``\\code{...}`` file:line
    pointer states nothing. The real ledger's keys are all bib entries."""
    import importlib.util
    import re

    repo = os.path.dirname(os.path.dirname(HERE))
    tex = os.path.join(repo, "paper", "tex")
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(tex, "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    assert set(ct.quotes()) <= set(re.findall(r"@\w+\{([^,\s]+),", open(ct.BIB, encoding="utf-8").read()))
    q = tmp_path / "QUOTES.md"
    q.write_text("| Key | Number | Where | Read |\n|---|---|---|---|\n| k1 | 0.12 | Table 8, 3.5 elsewhere | x |\n"
                 "| k1 | 18.58 | Table 8 | x |\n| k2 | +0.09 | Table 1 | x |\n", encoding="utf-8")
    bib = tmp_path / "references.bib"
    bib.write_text("@misc{k1,\n title={a}}\n@misc{k3,\n title={b}}\n", encoding="utf-8")
    monkeypatch.setattr(ct, "QUOTES", str(q))
    monkeypatch.setattr(ct, "BIB", str(bib))
    d = tmp_path / "tex"
    d.mkdir()

    def fails(line):
        (d / "a.tex").write_text(line + "\n", encoding="utf-8")
        return ct.run(str(d))["fails"]

    assert fails("Accuracy reached 0.12 and 18.58 (quoted). % quoted k1 (Table 8)") == []
    assert any("0.13 is not in" in x for x in fails("Accuracy 0.13. % quoted k1"))
    assert any("3.5 is not in" in x for x in fails("A value 3.5. % quoted k1"))  # only the Number cell is a source
    assert any("no row in paper/QUOTES.md" in x for x in fails("A value 0.12. % quoted k3"))
    assert any("not a references.bib entry" in x for x in fails("A gain of +0.09. % quoted k2"))
    assert any("without a CLAIMS row" in x for x in fails("Accuracy 18.58. % k1"))
    assert fails("See \\code{scene/gaussian\\_model.py:69} and \\code{compress.py:135-137}.") == []


def test_paper_tex_h_tokens_are_only_claims_rows():
    """The paper's questions are Q1, Q2 and Q3, so an "H#" in paper/tex can only be a CLAIMS row: none in the prose or in a
    whole-line comment, and in a trailing comment only as a citation item check_tex resolves to an existing row."""
    import glob
    import importlib.util
    import re

    repo = os.path.dirname(os.path.dirname(HERE))
    tex = os.path.join(repo, "paper", "tex")
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(tex, "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    rows = ct.sources()[3]
    h = re.compile(r"\bH\d{1,2}\b")
    for path in glob.glob(os.path.join(tex, "*.tex")):
        for i, line in enumerate(open(path, encoding="utf-8").read().splitlines(), 1):
            text, comment = ct.split_comment(line)
            where = f"{os.path.basename(path)}:{i}"
            assert not h.search(text), where
            if not text.strip():
                assert not h.search(comment), where
                continue
            ids, ambiguous = ct.cited_ids(comment)
            assert not [x for x in ambiguous if x.startswith("H")], where
            assert all(x in rows for x in ids if x.startswith("H")), where


def test_paper_tex_q_tokens_are_only_the_three_questions():
    """Q1, Q2 and Q3 are the only "Q#" tokens in paper/tex, prose or comment. Each is defined once, in the introduction's
    Questions paragraph; Q3 is tagged in the four places that ask or answer it; and the arms' "what carries it" reading
    stays outside Q3's answer, in the introduction and in Section 5.3."""
    import glob
    import re

    repo = os.path.dirname(os.path.dirname(HERE))
    tex = os.path.join(repo, "paper", "tex")
    text = {os.path.basename(p): open(p, encoding="utf-8").read() for p in glob.glob(os.path.join(tex, "*.tex"))}
    assert {t for body in text.values() for t in re.findall(r"\bQ\d+\b", body)} == {"Q1", "Q2", "Q3"}
    for q in ("Q1", "Q2", "Q3"):
        assert sum(body.count(f"\\textbf{{{q}}}") for body in text.values()) == 1, q
        assert f"\\textbf{{{q}}}" in text["sec1_introduction.tex"], q
    for name in ("sec1_introduction.tex", "sec5_2_e7design.tex", "sec5_3_e7results.tex", "sec5_finetuning.tex"):
        assert "Q3" in text[name], name
    assert "Outside Q3's answer, report only and post hoc:" in text["sec1_introduction.tex"]
    assert "Nothing in this paragraph is part of Q3's answer." in text["sec5_3_e7results.tex"].split("What neither primary holds fixed")[1]


def _appendix_failures(out):
    """Recompute every cell of the appendix's tables (paper/figs/out/app_*.csv) by a different route from the generator:
    session, image and seed from the result CSVs' rows rather than the log tails and env files; a commit by what it holds
    (present at it, absent at its parent) rather than a log search."""
    import csv as _csv
    import glob
    import re
    import subprocess
    from datetime import date

    repo = os.path.dirname(os.path.dirname(HERE))

    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace")

    def table(name):
        with open(os.path.join(out, f"{name}.csv"), encoding="utf-8", newline="") as f:
            return list(_csv.DictReader(f))

    def text(rel):
        with open(os.path.join(repo, rel), encoding="utf-8") as f:
            return f.read()

    bad, handoff, prereg = [], handoff_text(repo), text("kaggle/PREREG_GN.md")
    lines = prereg.split("\n")
    # ------------------------------------------------------------------- the registration history
    rows = table("app_prereg")
    want = [s for s in lines if re.match(r"#{2,3} Amendment (17|18|19|20)\b", s)]
    if len(rows) != len(want):
        bad.append(f"app_prereg: {len(rows)} rows, {len(want)} headings")
    for r in rows:
        tag = f"app_prereg {r['item']}"
        hits = [i for i, s in enumerate(lines) if re.match(r"#{2,3} ", s) and s.split(" ", 1)[1].startswith(r["item"] + " (")]
        if len(hits) != 1:
            bad.append(f"{tag}: {len(hits)} headings")
            continue
        head = lines[hits[0]]
        if not head.split(" (", 1)[1].startswith(r["date"]):
            bad.append(f"{tag}: date {r['date']}")
        if f"({r['date']}, {r['state']})" not in head and f"({r['date']})" not in head:
            bad.append(f"{tag}: state {r['state']!r}")
        end = next((j for j in range(hits[0] + 1, len(lines)) if lines[j].startswith("## ") or lines[j].startswith("### Amendment")),
                   len(lines))
        if r["what_changed"] not in " ".join(" ".join(lines[hits[0]:end]).split()):
            bad.append(f"{tag}: what_changed is not in its section")
        prefix = f"{head.split(' (')[0]} ({r['date']}"
        at, before = git("show", f"{r['commit']}:kaggle/PREREG_GN.md"), git("show", f"{r['commit']}^:kaggle/PREREG_GN.md")
        if at.returncode or prefix not in at.stdout or prefix in before.stdout:
            bad.append(f"{tag}: commit {r['commit']} did not add the heading")
        if r["commit"] not in handoff and r["commit"] not in prereg:
            bad.append(f"{tag}: commit {r['commit']} is in neither HANDOFF nor PREREG")
        when = git("log", "-1", "--format=%ad", "--date=short", r["commit"]).stdout.strip()
        if when and abs((date.fromisoformat(when) - date.fromisoformat(r["date"])).days) > 1:
            bad.append(f"{tag}: dated {r['date']}, committed {when}")
    registered = {r["item"]: r["commit"] for r in rows}
    # ------------------------------------------------------------------- the sessions
    rows = table("app_sessions")
    # the amendment registering each experiment is an ancestor of that experiment's first bundle
    for item, exp in (("Amendment 17", "E5"), ("Amendment 19", "E6"), ("Amendment 20", "E7")):
        first = next(r["bundle_commit"] for r in rows if r["experiment"].startswith(exp) and r["session"] == "S1")
        if git("merge-base", "--is-ancestor", registered.get(item, "HEAD"), first).returncode:
            bad.append(f"app_prereg {item}: not committed before {exp}'s first bundle {first}")
    if [r["experiment"][:2] for r in rows] != ["E5"] * 3 + ["E6"] * 5 + ["E7"] * 11:
        bad.append("app_sessions: not E5's 3, E6's 5 and E7's 11")
    labels = {}
    for r in rows:
        exp, tag = r["experiment"][:2], f"app_sessions {r['experiment']} {r['session']}"
        d = f"kaggle/gn_e{exp[1]}/{r['session']}/gn{exp[1]}"
        scenes, images, seeds = set(), set(), set()
        for p in glob.glob(os.path.join(repo, d, "gn5_results_*.csv")):
            with open(p, encoding="utf-8", newline="") as f:
                for row in _csv.DictReader(f):
                    if row["session"] != r["session"]:
                        continue
                    scenes.add(row["scene"])
                    images.add(row["image"])
                    m = re.match(r"(?:j[+-]1_)?p(\d)_", row["config"])
                    if m:
                        seeds.add(m.group(1))
        if ", ".join(sorted(scenes)) != r["scenes"]:
            bad.append(f"{tag}: scenes {r['scenes']!r}, rows say {sorted(scenes)}")
        if images != {r["image"]}:
            bad.append(f"{tag}: image {r['image']!r}, rows say {sorted(images)}")
        if labels.setdefault(r["image"], "ABCDEFGH"[len(labels)]) != r["image_label"]:
            bad.append(f"{tag}: image label {r['image_label']}")
        seed = f"seed {seeds.copy().pop()} half" if exp == "E7" and len(seeds) == 1 else "seeds 0 and 1"
        if seed != r["seed_or_half"] or (exp != "E7" and seeds != {"0", "1"}):
            bad.append(f"{tag}: {r['seed_or_half']!r}, rows say {sorted(seeds)}")
        with open(os.path.join(repo, d, "gn5_attempt.json"), encoding="utf-8") as f:
            part = json.load(f).get("part")
        if r["experiment"] != (f"{exp} ({part})" if part else exp):
            bad.append(f"{tag}: part {part}")
        attempt = f"{d}/gn5_attempt.json"
        c = r["bundle_commit"]
        if git("cat-file", "-e", f"{c}:{attempt}").returncode or not git("cat-file", "-e", f"{c}^:{attempt}").returncode:
            bad.append(f"{tag}: commit {c} did not add the bundle")
        if c not in handoff:
            bad.append(f"{tag}: commit {c} is not in HANDOFF")
    # ------------------------------------------------------------------- the checkers
    rows = table("app_checkers")
    found = {os.path.basename(p) for p in glob.glob(os.path.join(repo, "bench", "gn", "check_s*.py"))}
    if {os.path.basename(r["checker"]) for r in rows} != found:
        bad.append("app_checkers: not the checkers in bench/gn")
    findings = text("kaggle/FINDINGS.md").split("\n")
    papers = "".join(text(os.path.relpath(p, repo)) for p in glob.glob(os.path.join(repo, "paper", "tex", "*.tex"))
                     if os.path.basename(p) != "appendix.tex")
    for r in rows:
        tag = f"app_checkers {r['checker']}"
        if not os.path.isfile(os.path.join(repo, r["checker"])) or f"check_s{r['section']}.py" not in r["checker"]:
            bad.append(f"{tag}: section {r['section']}")
        if not any(s.startswith(f"## {r['section']}. {r['title']}") for s in findings):
            bad.append(f"{tag}: title {r['title']!r}")
        if ("yes" if re.search(rf"\bs{r['section']}\b", papers) else "no") != r["cited_by_paper"]:
            bad.append(f"{tag}: cited_by_paper {r['cited_by_paper']}")
    # ------------------------------------------------------------------- BD robustness (section 28)
    # a different route from the generator's tool values: check_s28's own parabola and own PCHIP, the gaps from the rows
    import check_s28 as c28

    rows = table("app_bd_robust")
    S, _, _ = c28.spec()
    by = {(e, n): (Rs, a, b, seed) for e, n, Rs, sc, a, b, seed in S}
    want = {}
    for (e, n), (Rs, a, b, seed) in by.items():
        for s in Rs:
            if not (pa := c28.points(Rs[s], a, seed)) or not (pb := c28.points(Rs[s], b, seed)):
                continue
            m = {j: d for j, (g, d) in c28.pointwise(pa, pb).items() if abs(g) <= c28.TAU}
            want[(e, n, s)] = (c28.reg_own(pa, pb), c28.own_pchip_mean(pa, pb), m)
    for k, x, y in c28.DELTAS:
        for s in c28.SCENES:
            gx, gy = want[("E7", f"BD_{x}", s)], want[("E7", f"BD_{y}", s)]
            both = {j: gx[2][j] - gy[2][j] for j in gx[2] if j in gy[2]}
            want[("E7", k, s)] = (gx[0] - gy[0], gx[1] - gy[1], both)
    keys = [(r["experiment"], r["value"], r["scene"]) for r in rows]
    if len(rows) != 100 or len(set(keys)) != 100 or not set(keys) <= set(want):
        bad.append("app_bd_robust: not the 86 BD values and the 14 primary values")
    for r in rows:
        k = (r["experiment"], r["value"], r["scene"])
        if k not in want:
            continue
        reg, pch, m = want[k]
        cells = (f"{reg:+.4f}", f"{pch:+.4f}", f"{abs(reg - pch):.4f}", str(len(m)),
                 f"{sum(m.values()) / len(m):+.4f}" if m else "")
        if (r["registered"], r["pchip"], r["abs_diff"], r["rate_matched"], r["pointwise"]) != cells:
            bad.append(f"app_bd_robust {k}: {r} != {cells}")
    return bad


def test_paper_appendix_tables_recompute_every_cell(tmp_path):
    """Every cell of the appendix's generated tables is recomputed, a planted error in each table is caught, and a fresh
    run of the generator equals the committed outputs; drjohnson's two halves are on the two images."""
    import importlib.util
    import shutil

    repo = os.path.dirname(os.path.dirname(HERE))
    if shutil.which("git") is None or not os.path.exists(os.path.join(repo, ".git")):
        pytest.skip("needs the repository's history")
    out = os.path.join(repo, "paper", "figs", "out")
    assert _appendix_failures(out) == []
    # a fresh run equals the committed outputs (line endings aside: a checkout may hold CRLF)
    spec = importlib.util.spec_from_file_location("appendix_tables", os.path.join(repo, "paper", "figs", "appendix_tables.py"))
    at = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(at)
    fresh = tmp_path / "fresh"
    prereg, sessions, checkers = at.main(str(fresh))
    assert (len(sessions), len(checkers)) == (19, 25)  # check_s27 and check_s28 added 2026-11-08, check_s29 2026-11-09, check_s30 2026-11-14, check_s31 and check_s32 2026-11-24, check_s33 2026-12-02, check_s35 2026-12-05, check_s36 2026-12-22
    for name in os.listdir(fresh):
        a, b = (fresh / name).read_bytes(), open(os.path.join(out, name), "rb").read()
        assert a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n"), name
    # Amendment 20's six notes are all there, and each file's cells reach the printed table
    items = [r["item"] for r in prereg]
    assert [f"Amendment 20 note {i}" for i in range(1, 7)] == [x for x in items if x.startswith("Amendment 20 note")]
    printed = open(os.path.join(out, "app_sessions.tex"), encoding="utf-8").read()
    assert all(r["bundle_commit"] in printed for r in sessions)
    # drjohnson: seed 0 on the first image (S3), seed 1 on the second (S11); nothing else in E7 spans
    by = {(r["experiment"], r["session"]): r for r in sessions}
    assert (by[("E7", "S3")]["scenes"], by[("E7", "S3")]["image_label"]) == ("drjohnson", "A")
    assert (by[("E7", "S11")]["scenes"], by[("E7", "S11")]["image_label"]) == ("drjohnson", "B")
    assert [r["session"] for r in sessions if r["image_label"] == "B"] == ["S11"]
    # planted errors: one cell in each table is caught
    for name, old, new in (("app_prereg", "53dde708", "2d8056ec"), ("app_prereg", "2026-11-02", "2026-11-03"),
                           ("app_sessions", "b592a57e", "d0d6df8a"), ("app_sessions", "seed 0 half", "seed 1 half"),
                           ("app_checkers", "check_s26.py,26", "check_s26.py,25"),
                           ("app_bd_robust", "bonsai,+0.4841,+0.4883", "bonsai,+0.4841,+0.4884")):
        planted = tmp_path / f"planted_{name}_{new}"
        shutil.copytree(fresh, planted)
        path = planted / f"{name}.csv"
        body = path.read_text(encoding="utf-8")
        assert old in body, old
        path.write_text(body.replace(old, new, 1), encoding="utf-8", newline="")
        assert _appendix_failures(str(planted)), (name, old)


def test_paper_tex_amendment_items_verify_design_lines_only(tmp_path):
    """check_tex's amendment items (rule 4): an Am20 item, with its exact PREREG lines, verifies a design line's numbers
    in Section 5.2's file, sec5_2_e7design.tex, only (the same line in 5.1's sec5_finetuning.tex or another section's
    file is checked as without items, and failures name the file and its own line); a wrong number against the item, an unknown item and a cited line outside the item fail; the guard: an item never
    verifies a number on a result line, a result line citing only an Am item fails, and a line citing a CLAIMS row is
    checked against that row only (an item's number does not pass there); a cite of another amendment (Am18 c) is no
    source, so Section 2's licence line still needs E12; Section 5.2's design numbers verify, with no TODO left."""
    import importlib.util
    import shutil

    repo = os.path.dirname(os.path.dirname(HERE))
    tex = os.path.join(repo, "paper", "tex")
    if not os.path.isfile(os.path.join(tex, "check_tex.py")):
        pytest.skip("paper/tex/ not present")
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(tex, "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    items = ct.amendment_items()
    assert "2.841 at n = 7" in items[("20", "f")][4064] and "0.07 dB" in items[("20", "f")][4067]
    assert ct.cited_items(" Am20 f (PREREG_GN.md:4064, 4066); s25") == [("20", "f", [4064, 4066])]

    def fails(line, name="sec5_2_e7design.tex", before=""):  # Section 5.2's file, the only one in DESIGN_FILES
        for p in tmp_path.glob("*.tex"):
            p.unlink()
        (tmp_path / name).write_text(before + line + "\n", encoding="utf-8")
        return ct.run(str(tmp_path))["fails"]

    assert ct.DESIGN_FILES == {"sec5_2_e7design.tex"}
    # a design number verifies through its item and line; the whole item when no line is given
    design = "At $n = 7$ the critical values are 2.841 and 2.365. % Am20 f (PREREG_GN.md:4064, 4066)"
    assert fails(design) == []
    # the file restriction: a design line with its Am20 citation in 5.1's file (sec5_finetuning.tex, which \inputs 5.2's)
    # or in another section's file is checked as without the extension (1.415 is only in the pre-registration, while
    # section 26 quotes 2.841 and 2.365, and the line has no CLAIMS row); a failure names that file and the line's number
    only_prereg = "The power factor at $n = 7$ is 1.415. % Am20 f (PREREG_GN.md:4077)"
    assert fails(only_prereg) == []
    for other in ("sec5_finetuning.tex", "sec2_setup.tex"):
        bad = fails(only_prereg, other, before="\\input{sec5_2_e7design}\n\n")
        assert any(x.startswith(f"{other}:3: 1.415 is not in FINDINGS or CLAIMS") for x in bad)
        assert any(x.startswith(f"{other}:3: states a result without a CLAIMS row") for x in bad)
    # a failure inside the \input file names it and its own line
    bad = fails("At $n = 7$ the critical value is 2.842. % Am20 f (PREREG_GN.md:4064)", before="%\n")
    assert len(bad) == 1 and bad[0].startswith("sec5_2_e7design.tex:2: 2.842 is not in its cited amendment items")
    assert any("item 'z', which does not exist" in x for x in fails("The margin is 0.07 dB. % Am20 z"))
    assert not any("item 'z'" in x for x in fails("The margin is 0.07 dB. % Am20 z", "sec4_dissection.tex"))
    assert fails("The margin is $\\delta = 0.07$ dB. % Am20 f") == []
    # a wrong number against the item
    bad = fails("At $n = 7$ the critical value is 2.842. % Am20 f (PREREG_GN.md:4064)")
    assert len(bad) == 1 and "2.842 is not in its cited amendment items Am20 f (PREREG_GN.md:4064)" in bad[0]
    # a real number of the item, but not on the cited line
    assert any("2.365 is not in" in x for x in fails("The value is 2.365. % Am20 f (PREREG_GN.md:4064)"))
    # an unknown item; a cited line outside the item
    assert any("item 'z', which does not exist" in x for x in fails("The margin is 0.07 dB. % Am20 z"))
    assert any("PREREG_GN.md:4200 is outside Amendment 20 item 'f'" in x
               for x in fails("The margin is 0.07 dB. % Am20 f (PREREG_GN.md:4200)"))
    # the guard: a result line citing only an Am item fails, and its number is checked against FINDINGS / CLAIMS, not
    # the item (0.066 is only in the pre-registration)
    bad = fails("The lead fell by 0.066 dB. % Am20 f (PREREG_GN.md:4081)")
    assert any("states a result citing only amendment items (Am20 f (PREREG_GN.md:4081))" in x for x in bad)
    assert any("0.066 is not in FINDINGS or CLAIMS" in x for x in bad)
    # a line with a CLAIMS row is a result line: an item's number does not pass there
    bad = fails("The gap is 0.3131 dB. % Am20 f (PREREG_GN.md:4075); F1")
    assert len(bad) == 1 and "0.3131 is not in its cited sources F1" in bad[0]
    # another amendment's item is no source: Section 2's licence line (its "1.0" is also in Am18 c) needs E12
    for name in os.listdir(tex):
        if name.endswith(".tex"):
            shutil.copy(os.path.join(tex, name), tmp_path / name)
    sec2 = (tmp_path / "sec2_setup.tex").read_text(encoding="utf-8")
    old = "; Am18 c; E12 (its licence statement only)\n"
    assert sec2.count(old) == 1 and "1.0" in " ".join(items[("18", "c")].values())
    assert ct.run(str(tmp_path))["fails"] == []
    (tmp_path / "sec2_setup.tex").write_text(sec2.replace(old, "; Am18 c\n"), encoding="utf-8")
    bad = ct.run(str(tmp_path))["fails"]
    assert len(bad) == 1 and "states a result without a CLAIMS row" in bad[0]
    # Section 5.2: no \TODO{verify}, and its design lines cite Am20 items with lines
    sec52 = open(os.path.join(tex, "sec5_2_e7design.tex"), encoding="utf-8").read()
    assert "TODO{verify}" not in sec52 and sec52.count("% Am20 f (PREREG_GN.md:") >= 4
    sec5 = open(os.path.join(tex, "sec5_finetuning.tex"), encoding="utf-8").read()
    assert sec5.rstrip().endswith("\\input{sec5_2_e7design}\n\n\\input{sec5_3_e7results}\n\n\\input{sec5_4_perceptual}"
                                  "\n\n\\input{sec5_5_robustness}") and ("Am20 f (PREREG_GN.md:" not in sec5)
    # Sections 5.4 (the perceptual secondaries, FINDINGS section 27) and 5.5 (the BD fit, section 28) cite no amendment item
    for f in ("sec5_4_perceptual.tex", "sec5_5_robustness.tex"):
        body = open(os.path.join(tex, f), encoding="utf-8").read()
        assert "Am20" not in body and f not in ct.DESIGN_FILES
    # Section 5.3 (E7's results) is no design file and cites no amendment item
    sec53 = open(os.path.join(tex, "sec5_3_e7results.tex"), encoding="utf-8").read()
    assert "Am20" not in sec53 and "sec5_3_e7results.tex" not in ct.DESIGN_FILES
    # the real sources: the \input file is read under its own name
    res = ct.run()
    assert res["fails"] == [] and res["n_numbers"] == 313  # 231 + 2026-11-08: the equal-size sentence, the BD-shape limit, Section 5.4, Section 5.5, the limits; 2026-11-09: the development scenes (R16); 2026-11-24: the selection and indoor/outdoor sentences (R24, R25), the scope sentences (R26); 2026-12-05: Delta_refit's basis of "not superior" and E29's pointer (s35); 2026-12-05: the sqrt(2) consistency (s25), the matching SE beside the registered multiple


# --------------------------------------------------------------------------------- E3r (Amendment 14)


def test_e3r_16x16_metric_block_is_the_frozen_metric():
    """Amendment 14 b: the same render, probes and s_iv; the 16 x 16 metric's lower-right 15 x 15 block is the frozen
    metric entry for entry, and its DC row is C0 times the first moments (C0^2 sum_v s_iv on the diagonal)."""
    splats = gm.toy_scene(64, seed=3)
    cam = gm.toy_camera()
    views = [cam, {**cam, "camtoworld": torch.tensor([[1.0, 0, 0, 0.1], [0, 1, 0, -0.1], [0, 0, 1, 0.2], [0, 0, 0, 1]])}]
    settings = gm.RenderSettings(False, "classic", "pinhole", False, False, 0.01, 1e10, 3)
    m15 = gm.compute_gn(splats, views, settings, seed=0, render=tr.render_bruteforce, log=None)
    m16 = gm.compute_gn(splats, views, settings, seed=0, render=tr.render_bruteforce, log=None, with_dc=True)
    assert m15["M_packed"].shape == (64, 120) and m16["M_packed"].shape == (64, 136)
    assert m15["bands"] == "1-3" and m16["bands"] == "0-3"
    assert torch.equal(gm.ac_block(m16["M_packed"]), m15["M_packed"])
    full = gm.unpack(m16["M_packed"]).double()
    c0 = 0.2820947917738781
    assert torch.allclose(full[:, 0, 0], c0 ** 2 * m16["s_sum"], rtol=1e-5, atol=1e-10)
    assert torch.equal(m16["s_sum"], m15["s_sum"]) and torch.equal(m16["F"], m15["F"])
    # the packed helpers read the width: round trips, traces and the diagonal at 15 and 16
    for d in (15, 16):
        a = torch.randn(5, d, d, dtype=torch.float64)
        a = a + a.transpose(1, 2)
        p = gm.pack(a)
        assert gm.dim_of_packed(p.shape[1]) == d and torch.equal(gm.unpack(p), a)
        assert torch.allclose(gm.trace_packed(p), torch.diagonal(a, dim1=1, dim2=2).sum(1))
    assert gm.dim_of_packed(120) == 15 and gm.dim_of_packed(136) == 16 and gm.diag_positions(15) is gm.DIAG
    with pytest.raises(ValueError):
        gm.dim_of_packed(121)


def _psd16(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, 16, 5, generator=g, dtype=torch.float64)
    return gm.pack(a @ a.transpose(1, 2)).float()


def test_e3r_generic_dimension_floor_update_and_assignment():
    """At 16 the floor is tr / 16, the ridge update solves the 16 x 16 systems, the lifted assignment equals the
    exhaustive one; at 15 nothing changed (the rest of this file)."""
    import e2b

    M = _psd16(300)
    Mf = e2b.floored_metric(M, 0.3)
    tr = gm.trace_packed(M.double())
    d = gm.diag_positions(16)
    assert torch.allclose(Mf[:, d].double(), M[:, d].double() + (0.3 * tr / 16)[:, None], rtol=1e-6)
    off = torch.ones(136, dtype=torch.bool)
    off[d] = False
    assert torch.equal(Mf[:, off], M[:, off]) and e2b.floored_metric(M, 0.0) is M
    g = torch.Generator().manual_seed(1)
    x = torch.randn(300, 48, generator=g)
    C = torch.randn(12, 48, generator=g)
    lab = gd.lifted_argmin(x, M, C)
    dmin, arg = gd.brute_force_min(x, M, C)
    assert torch.allclose(gd.direct_distance(x, M, C, lab), dmin, rtol=1e-5, atol=1e-6)
    labels = arg
    new, _ = gd.update_centroids(x, labels, M, C, "ridge", eps=1e-2)
    k = int(labels[0])
    mem = labels == k
    A = gm.unpack(M[mem].double()).sum(0)
    mu = 1e-2 * float(torch.trace(A)) / 16
    q = torch.linalg.solve(A + mu * torch.eye(16, dtype=torch.float64),
                           torch.einsum("nab,nbc->ac", gm.unpack(M[mem].double()), x[mem].double().reshape(-1, 16, 3)))
    assert torch.allclose(new[k].double(), q.reshape(-1), rtol=1e-4, atol=1e-6)


def test_e3r_quantizer_is_c3dgs_int8_table_quantizer():
    """C3DGSQuantizer gives what C3DGS's fake quantizers render and what its save_npz writes, DC and AC apart."""
    import e3r

    g = torch.Generator().manual_seed(2)
    C = torch.randn(64, 48, generator=g) * 0.4
    fq_dc = torch.ao.quantization.FakeQuantize(dtype=torch.qint8)
    fq_rest = torch.ao.quantization.FakeQuantize(dtype=torch.qint8)
    fq_dc(C[:, :3].reshape(64, 1, 3))
    fq_rest(C[:, 3:].reshape(64, 15, 3) * 1.5)  # an observer range wider than this codebook's
    q = e3r.C3DGSQuantizer(float(fq_dc.scale), int(fq_dc.zero_point), float(fq_rest.scale), int(fq_rest.zero_point))
    Cq, codes, rng = q.quantize(C)
    fq_dc.disable_observer()
    fq_rest.disable_observer()
    want = torch.cat([fq_dc(C[:, :3].reshape(64, 1, 3)), fq_rest(C[:, 3:].reshape(64, 15, 3))], 1).reshape(64, 48)
    assert torch.equal(Cq, want) and codes.dtype == torch.int8
    written = torch.quantize_per_tensor(C[:, 3:].reshape(64, 15, 3), fq_rest.scale, fq_rest.zero_point, torch.qint8).int_repr()
    assert torch.equal(codes[:, 3:], written.reshape(64, 45))
    assert rng["dc"]["scale"] == float(fq_dc.scale) and rng["rest"]["zero_point"] == int(fq_rest.zero_point)


def test_e3r_gn_vq_16x16_runs_and_does_not_raise_the_objective():
    import e3r

    g = torch.Generator().manual_seed(4)
    n, k = 400, 16
    x = torch.randn(n, 48, generator=g) * 0.3
    M = _psd16(n, seed=5)
    C0 = x[torch.randperm(n, generator=g)[:k]].clone()
    L0 = torch.cdist(x, C0).argmin(1)
    q = e3r.C3DGSQuantizer(0.01, 0, 0.005, 0)
    warm = gd.gn_objective(x, C0, L0, M, 1000)
    for rho in (0.0, 0.1):
        C, L, rep = e3r.run_gn_vq(x, C0, L0, M, rho, 1000, q, log=None)
        assert C.shape == (k, 48) and L.shape == (n,) and int(L.max()) < k
        assert rep["floor"].endswith("/ 16 * I") and rep["metric_dim"] == 16 and rep["quantizer"]["dtype"] == "qint8"
        if rho == 0:
            assert rep["objective_before_quantization"] <= warm * (1 + 1e-9)
    with pytest.raises(ValueError):
        e3r.run_gn_vq(x[:, :45], C0[:, :45], L0, M, 0.0, 1000, q, log=None)
    share = e3r.trace_shares(M, torch.arange(100))
    tr16 = gm.trace_packed(M.double())
    assert math.isclose(share["16x16"]["share"], float(tr16[:100].sum() / tr16.sum()), rel_tol=1e-12)
    assert 0 < share["15x15"]["share"] < 1


def test_e3r_one_device_copy_is_bit_identical_at_16():
    """E3r's memory layout (metric_store: the floored metric in one buffer filled slice by slice, the unfloored one
    read from host memory) gives GN-VQ's codebook, labels and report, P and the lifted check bit for bit as the
    full-copy path does, at 16 x 16, with slices that do not divide the problem."""
    import e3r
    import metric_store as ms

    g = torch.Generator().manual_seed(8)
    n_all, k = 700, 16
    M_all = _psd16(n_all, seed=9)
    ids = torch.randperm(n_all, generator=g)[:523].sort().values
    x = torch.randn(len(ids), 48, generator=g) * 0.3
    C0 = x[:k].clone()
    L0 = torch.cdist(x, C0).argmin(1)
    q = e3r.C3DGSQuantizer(0.01, 0, 0.005, 0)
    for rho in (0.0, 0.1, 3.0):
        ref = e3r.run_gn_vq(x, C0, L0, M_all[ids], rho, 5000, q, log=None)
        store = ms.MetricStore("cpu", ids, slice_rows=97)
        store.add("even", M_all)
        got = e3r.run_gn_vq(x, C0, L0, store.floored("even", rho), rho, 5000, q, log=None,
                            report_metric=store.sorted("even"))
        assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1])
        strip = lambda r: {kk: v for kk, v in r.items() if kk != "time_s"}  # noqa: E731
        assert strip(ref[2]) == strip(got[2])
        d = (q.quantize(ref[0])[0][ref[1]] - x)
        assert e3r.predicted_colour_dmse(M_all[ids], d, 5000) == e3r.predicted_colour_dmse(store.sorted("even"), d, 5000)
        assert gd.lifted_check(x, e2b_floor(M_all[ids], rho), ref[0], n_sample=100) ==             gd.lifted_check(x, store.floored("even", rho), ref[0], n_sample=100)


def e2b_floor(M, rho):
    import e2b

    return e2b.floored_metric(M, rho)


def test_e3r_pruned_trace_check():
    """Amendment 14 h: on a scene with hand-set zero-weight splats (behind the camera), some pruned and some not, the
    counts are exact; the zero traces are exactly the zero-weight splats; bicycle is not_applicable, a missing probe
    record or metric not_computed; the field is no CSV column."""
    import e3r
    import gn_e3r_scene as job

    splats = gm.toy_scene(64, seed=3)
    splats["means"][:6, 2] = -3.0  # splats 0-5 behind the camera: zero blending weight in every view
    cam = gm.toy_camera()
    views = [cam, {**cam, "camtoworld": torch.tensor([[1.0, 0, 0, 0.1], [0, 1, 0, -0.1], [0, 0, 1, 0.2], [0, 0, 0, 1]])}]
    settings = gm.RenderSettings(False, "classic", "pinhole", False, False, 0.01, 1e10, 3)
    g = gm.compute_gn(splats, views, settings, seed=0, render=tr.render_bruteforce, log=None, with_dc=True)
    zero_w = g["F"] == 0  # the all-ones channel: exact sum of weights
    zero_tr = gm.trace_packed(g["M_packed"]) == 0
    assert torch.equal(zero_w, zero_tr) and bool(zero_w[:6].all())
    n_zero = int(zero_w.sum())
    non_prune = torch.ones(64, dtype=torch.bool)
    non_prune[[0, 1, 2, 10, 11]] = False  # three zero-weight splats pruned, two visible ones pruned; 3-5 kept
    assert not bool(zero_w[10]) and not bool(zero_w[11])
    got = e3r.pruned_trace_check(g["M_packed"], non_prune, chunk=7)
    assert got == {"n_splats": 64, "n_pruned": 5, "n_pruned_tr0": 3, "n_tr0_all": n_zero}
    with pytest.raises(ValueError):
        e3r.pruned_trace_check(g["M_packed"], non_prune[:10])
    rec = {"non_prune": non_prune}
    ok = job.pruned_trace_record("train", rec, g["M_packed"])
    assert ok["status"] == "ok" and ok["n_pruned_tr0"] == 3 and ok["mask_source"] == "probe"
    assert job.pruned_trace_record("bicycle", rec, g["M_packed"])["status"] == "not_applicable"
    miss = job.pruned_trace_record("train", None, g["M_packed"])
    assert miss["status"] == "not_computed" and "probe record" in miss["reason"]
    nom = job.pruned_trace_record("train", rec, None, "no metric")
    assert nom == {"status": "not_computed", "reason": "no metric", "mask_source": "probe"}
    assert not {"pruned_trace_check", "n_pruned_tr0", "n_tr0_all"} & set(job.COLUMNS)


def test_e3r_memory_tiles_and_the_committed_check():
    """The tile count follows the rasterizer's formulas on a splat whose footprint is known by hand; the committed
    memory check (kaggle/gn_e3r_memory/e3r_memory.json) is what report() computes from its tiles, and Amendment 14 g
    quotes its numbers."""
    import re

    import e3r_memory as em

    W, H, f, z, sig = 160, 96, 100.0, 4.0, 0.08
    s = {"means": torch.tensor([[0.0, 0.0, z], [0.0, 0.0, -1.0]]), "quats": torch.tensor([[1.0, 0, 0, 0]] * 2),
         "scales": torch.log(torch.full((2, 3), sig))}
    cam = {"img_name": "a", "rotation": torch.eye(3).tolist(), "position": [0.0, 0.0, 0.0], "width": W, "height": H,
           "fx": f, "fy": f}
    got = em.tile_instances(s, cam, W, H, em.cov3d(s))
    var = (f * sig / z) ** 2 + 0.3  # the projected variance plus the low-pass; the splat behind the camera is culled
    r = math.ceil(3 * math.sqrt(var))
    cx, cy = (W - 1) / 2, (H - 1) / 2
    nx = min(10, int((cx + r + 15) / 16)) - max(0, int((cx - r) / 16))
    ny = min(6, int((cy + r + 15) / 16)) - max(0, int((cy - r) / 16))
    assert got["num_rendered"] == nx * ny and got["visible"] == 1
    repo = os.path.dirname(os.path.dirname(HERE))
    chk = json.load(open(os.path.join(repo, "kaggle", "gn_e3r_memory", "e3r_memory.json")))
    rep = em.report(chk["tiles"])
    assert json.loads(json.dumps(rep)) == chk["report"]
    assert chk["inputs"]["train"]["point_cloud.ply"] == "187b6095ffe3135c7769d73a9caefcd03a5273d8"
    assert chk["inputs"]["bicycle"]["point_cloud.ply"] == "a05ba7756af3b3eed9e92d266af9ba025f84dc15"
    a14g = re.sub(r"\s+", " ", open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read())
    a14g = a14g[a14g.index("### g. Note (2026-09-29, after E3r"):]
    t, b, G = rep["train_tie"], rep["bicycle"], 1e9
    for q in (f"{sum(x for _k, _w, x in em.C3DGS_PER_SPLAT):,} bytes per splat",
              f"{chk['tiles']['train']['max_num_rendered']:,} per train view on train and "
              f"{chk['tiles']['bicycle']['max_num_rendered']:,} on bicycle",
              f"gives {t['total'] / G:.3f} GB against E3q's measured {t['measured'] / G:.3f} GB, explaining "
              f"{t['explained_fraction'] * 100:.1f}%", f"The rest, {t['residual'] / G:.3f} GB",
              f"it is {t['residual_per_splat']:.0f} bytes each",
              f"| {b['cuda']['code_only'] / G:.2f} GB | {b['cuda']['with_train_residual_per_splat'] / G:.2f} GB |",
              f"| {b['cpu']['code_only'] / G:.2f} GB | {b['cpu']['with_train_residual_per_splat'] / G:.2f} GB |",
              f"{chk['tiles']['bicycle']['seen_in_any_train_view']:,} of 6,131,954",
              f"at most {rep['m16']['bicycle_all_splats'] / G:.2f} GB on bicycle"):
        assert q in a14g, q
    e = rep["e3r"]
    m = e["bicycle_mitigated_images_cuda"]
    for q in (f"{e['bicycle_as_coded_images_cuda']['cv_gn_vq'] / G:.2f} GB", f"{m['gn_pass'] / G:.2f} GB",
              f"{m['cv_gn_vq'] / G:.2f} GB, and its scoring {m['cv_scoring'] / G:.2f} GB",
              f"{m['injected_colour_step'] / G:.2f} GB with images on the GPU, or "
              f"{e['bicycle_mitigated_images_cpu']['injected_colour_step'] / G:.2f} GB"):
        assert q in a14g, q


def _fake_model(tmp_path, n=600, seed=0):
    """A small model directory (INRIA layout) for the fake C3DGS, and its splats."""
    import e3p_inria as ei

    g = torch.Generator().manual_seed(seed)
    s = {"means": torch.randn(n, 3, generator=g), "quats": torch.randn(n, 4, generator=g),
         "scales": torch.randn(n, 3, generator=g) * 0.2 - 3, "opacities": torch.randn(n, generator=g),
         "sh0": torch.randn(n, 1, 3, generator=g) * 0.5, "shN": torch.randn(n, 15, 3, generator=g) * 0.2}
    d = tmp_path / "model" / "point_cloud" / "iteration_30000"
    d.mkdir(parents=True)
    ei.write_inria_ply(str(d / "point_cloud.ply"), s)
    return str(tmp_path / "model"), s


def _run_fake(tmp_path, c3d, model, name, flags=(), ft=0, k=16, env=None):
    import subprocess as sp

    wrapper = os.path.join(os.path.dirname(HERE), "..", "kaggle", "e3q_c3dgs_run.py")
    out = tmp_path / name
    js = tmp_path / f"{name}.json"
    e = {**os.environ, "E3R_FAKE_KAGGLE": os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle"), **(env or {})}
    p = sp.run([sys.executable, wrapper, "--c3dgs_dir", c3d, "--out_json", str(js), "--seed", "0", *flags, "--", "--model_path", model,
                "--source_path", "x", "--output_vq", str(out), "--finetune_iterations", str(ft),
                "--color_codebook_size", str(k)], env=e, capture_output=True, text=True)
    rec = json.load(open(js))
    npz = out / "point_cloud" / f"iteration_{30000 + ft}" / "point_cloud.npz"
    arrays = None
    if npz.exists():  # the arrays, not the zip's bytes (its entries carry timestamps)
        import numpy as np

        with np.load(npz) as z:
            arrays = {k: z[k].tobytes() for k in sorted(z.files)}
    return p, rec, arrays, out


def test_e3r_hooks_observe_record_and_inject_in_a_fake_c3dgs(tmp_path):
    """The hooks in C3DGS's process (a stand-in with its structure, fake quantizers and random streams): observe and
    record change nothing C3DGS writes and never call get_features; the probe record holds the colour VQ's input;
    injection keeps the random streams paired (the same geometry), replaces the labels with GN-VQ's, records the set
    against the probe's, and the labels survive a fine-tune; a missing metric is an error, never C3DGS's own codebook."""
    import shutil

    import e3r

    c3d = str(tmp_path / "c3dgs")
    shutil.copytree(os.path.join(HERE, "dryrun", "fake_c3dgs"), c3d)
    model, s = _fake_model(tmp_path)
    p0, r0, b0, o0 = _run_fake(tmp_path, c3d, model, "plain")
    assert p0.returncode == 0, p0.stderr[-2000:]
    rec_path = str(tmp_path / "probe.pt")
    p1, r1, b1, o1 = _run_fake(tmp_path, c3d, model, "probe", ["--observe", "--record", rec_path])
    assert p1.returncode == 0 and b1 == b0, p1.stderr[-2000:]  # nothing C3DGS writes changed
    calls = [json.load(open(o / "fake_calls.json"))["get_features_calls"] for o in (o0, o1)]
    assert calls[0] == calls[1]
    e = r1["e3r"]
    c = e["counts"]
    assert c["n_ckpt"] == 600 and c["n_pruned"] == 67 and c["n_kept_colour"] + c["n_colour_quantized"] == 600 - 67
    assert e["errors"] == [] and "geometry_sha1" in e and e["qa_at_colour_vq"]["dc_scale"] > 0
    rec = torch.load(rec_path, weights_only=False)
    assert rec["x"].shape == (c["n_colour_quantized"], 48) and rec["codebook"].shape == (16, 48)
    assert rec["vq_ids"].numel() == c["n_colour_quantized"] and not bool((torch.arange(600) % 9 == 0)[rec["vq_ids"]].any())
    # a metric for every checkpoint splat, as the harness's cache file holds it
    m_path = str(tmp_path / "full16.pt")
    torch.save({"M_packed": _psd16(600, seed=7), "total_pixels": 10000, "key": "k"}, m_path)
    cfg = tmp_path / "inject_cfg.json"
    cfg.write_text(json.dumps({"m_path": m_path, "rho": 0.1, "probe_record": rec_path, "n_lifted_check": 200}))
    p2, r2, b2, o2 = _run_fake(tmp_path, c3d, model, "inject", ["--observe", "--inject", str(cfg)])
    assert p2.returncode == 0 and r2["status"] == "ok", (p2.stderr[-3000:], r2.get("error"))
    inj = r2["e3r"]["inject"]
    assert inj["set_vs_probe"]["same_set"] and inj["set_vs_probe"]["features_equal"]
    assert inj["gn_vq"]["floor"].endswith("/ 16 * I") and inj["lifted_check"]["n_sample"] == min(200, c["n_colour_quantized"])
    assert r2["e3r"]["geometry_sha1"] == e["geometry_sha1"]  # the random streams stayed paired
    assert r2["e3r"]["save_check"]["labels_survived"] and b2 != b1
    # with fine-tuning: the indices survive, the table moves
    p3, r3, _, _ = _run_fake(tmp_path, c3d, model, "inject_ft", ["--observe", "--inject", str(cfg)], ft=5000)
    sc = r3["e3r"]["save_check"]
    assert p3.returncode == 0 and sc["labels_survived"] and sc["n_labels_changed"] == 0 and sc["codebook_max_abs_change"] > 0
    # no metric: an error, and nothing is reported as injected
    cfg.write_text(json.dumps({"m_path": str(tmp_path / "missing.pt"), "rho": 0.1}))
    p4, r4, b4, _ = _run_fake(tmp_path, c3d, model, "broken", ["--observe", "--inject", str(cfg)])
    assert p4.returncode == 1 and r4["status"] == "error" and b4 is None and "inject" not in r4["e3r"]
    assert e3r.C3DGSQuantizer.from_state(e["qa_at_colour_vq"]).state() == e["qa_at_colour_vq"]


def test_e3r_job_constants_and_the_estimate():
    """Amendment 14's grids and scenes; the thresholds 0.6e-6 x 3^j; (ii) and the fine-tuned run on train only;
    the pre-run estimate's numbers as the amendment quotes them; refusals."""
    import re

    import e3r_estimate
    import gn_e3r_scene as job

    assert set(job.SCENES) == {"train", "bicycle"} and job.KS == (1024, 4096, 16384, 65536) and job.K_DEFAULT == 4096
    assert job.THRESHOLD_SCENES == ("train",) and job.FT5000_SCENES == ("train",) and job.C3DGS_SCENES == ("train",)
    assert [job.threshold_value(j) for j in (-2, -1, 0, 1, 2)] == pytest.approx([0.6e-6 / 9, 0.2e-6, 0.6e-6, 1.8e-6, 5.4e-6])
    tr_specs, bi_specs = job.run_specs("train"), job.run_specs("bicycle")
    assert [s["name"] for s in tr_specs] == ["c3dgs_k4096", "gnvq_k4096", "gnvq_k4096_ft5000", "c3dgs_k1024", "c3dgs_k16384",
                                            "c3dgs_k65536", "c3dgs_k4096_j-2", "c3dgs_k4096_j-1", "c3dgs_k4096_j+1",
                                            "c3dgs_k4096_j+2"]
    assert bi_specs == [] and job.wanted_configs("bicycle") == ["uncompressed"]  # Amendment 14 g
    assert len(job.wanted_configs("train")) == 1 + 7 + 10 and len(set(job.COLUMNS)) == len(job.COLUMNS)
    e = e3r_estimate.estimate()
    repo = os.path.dirname(os.path.dirname(HERE))
    a14 = re.sub(r"\s+", " ", open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read())
    a14 = a14[a14.index("## Amendment 14"):]
    f = lambda t: f"{t[0]:,.0f}-{t[1]:,.0f} s"  # noqa: E731
    assert f"| train | {f(e['train'])} |" in a14
    assert f"| bicycle, (ii) included | {f(e['bicycle_with_thresholds'])} ({e['bicycle_with_thresholds'][0] / 3600:.1f}-" \
           f"{e['bicycle_with_thresholds'][1] / 3600:.1f} h) |" in a14
    assert f"| bicycle, without (ii) | {f(e['bicycle_without_thresholds'])} |" in a14
    assert f"| session setup (restore, install, build) | {e['setup_s']:,.0f} s |" in a14
    assert f"{e['session'][0] / 3600:.1f}-{e['session'][1] / 3600:.1f} h" in a14
    assert e["exceeds_one_session_with_thresholds_on_both"] and e["thresholds_on"] == list(job.THRESHOLD_SCENES)
    g = e3r_estimate.estimate_g()
    a14g = a14[a14.index("### g. Note"):]
    assert f"| train | {f(g['train'])}, unchanged |" in a14g and f"| bicycle | {f(g['bicycle_gn_only'])} |" in a14g
    assert f"| the session | {f(g['session'])} ({g['session'][0] / 3600:.1f}-{g['session'][1] / 3600:.1f} h) |" in a14g
    with pytest.raises(ValueError, match="not an E3r scene"):
        job.main(["--scene", "room", "--c3dgs_dir", "x", "--out_dir", "x"])
    with pytest.raises(RuntimeError, match="not an E3r result file"):
        job.assert_e3r_csv(os.path.join(repo, "kaggle", "gn_e3q", "attempt2", "gn3q", "gn3q_results_train.csv"))


# ------------------------------------------------------------------------------ E4p (PREREG_GN.md Amendment 15)
_FAKE_OGC_VQ = '''import torch


def gram_kmeans(X, G, K, metric="gram", iters=20, device="mps", chunk=150000, seed=0, verbose=False, lam=1e-3):
    """A stand-in with gram_kmeans's signature and layout: [n, 3, q] in, [K, 3, q] and [n] out."""
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randperm(X.shape[0], generator=gen)[:K]
    C = X[ids].clone() * (1.0 + lam)
    d = ((X[:, None] - C[None]) ** 2).sum((2, 3))
    return C, d.argmin(1)
'''

_C3DGS_MODULES = ("compression", "scene", "utils", "finetune", "compress")


def _purge_c3dgs_modules():
    for name in list(sys.modules):
        if name.split(".")[0] in _C3DGS_MODULES:
            del sys.modules[name]


def _fork_in_process(tmp_path, monkeypatch, rho_cv=0.01, hooks_cls=None, ft_rows=("c3dgs", "ogc", "gnvq_cv"),
                     cfg_extra=None, ogc_src=None):
    """The fork in this process on the CPU stand-in (C3DGS's call structure), as the wrapper runs it."""
    import random
    import runpy
    import shutil
    import types

    import e4p_hooks

    c3d = tmp_path / "c3dgs"
    shutil.copytree(os.path.join(HERE, "dryrun", "fake_c3dgs"), c3d)
    model, _ = _fake_model(tmp_path)
    m_path = tmp_path / "full16.pt"
    torch.save({"M_packed": _psd16(600, seed=7), "total_pixels": 10000}, m_path)
    ogc = tmp_path / "ogc"
    ogc.mkdir()
    (ogc / "vq.py").write_text(ogc_src or _FAKE_OGC_VQ)
    cfg = {"m_path": str(m_path), "rho_cv": rho_cv, "rows_dir": str(tmp_path / "rows"),
           "report_path": str(tmp_path / "report.json"), "ogc": {"clone": str(ogc), "device": "cpu"},
           "finetune": {"rows": list(ft_rows), "iterations": 5000}, **(cfg_extra or {})}
    (tmp_path / "fork.json").write_text(json.dumps(cfg))
    monkeypatch.setenv("E3R_FAKE_KAGGLE", os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle"))
    _purge_c3dgs_modules()
    sys.path.insert(0, str(c3d))
    try:
        hooks = (hooks_cls or e4p_hooks.ForkHooks)(fork=str(tmp_path / "fork.json")).install()
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        ns = runpy.run_path(str(c3d / "compress.py"), run_name="fake_compress")
        model_p = types.SimpleNamespace(model_path=model, source_path="x", data_device="cpu", white_background=False,
                                        sh_degree=3)
        comp = types.SimpleNamespace(output_vq=str(tmp_path / "out"), finetune_iterations=0, color_codebook_size=16,
                                     color_importance_include=0.6e-6, gaussian_codebook_size=16,
                                     gaussian_importance_include=0.3e-5, load_iteration=30000, not_sort_morton=False)
        ns["run_vq"](model_p, types.SimpleNamespace(lambda_dssim=0.2), types.SimpleNamespace(debug=False), comp)
    finally:
        sys.path.remove(str(c3d))
        _purge_c3dgs_modules()
    return hooks, hooks.report()


def test_e4p_copy_restore_round_trip():
    """copy_state / restore_state: tensors and parameters by value, device and requires_grad; a fake quantizer's
    observers restored after they moved; an attribute added since (an optimizer) removed; a value restored; the RNG
    states restored. states_equal and state_sha1 agree."""
    import random

    import e4p

    class M:
        pass

    m = M()
    m._xyz = torch.nn.Parameter(torch.randn(5, 3))
    m._idx = torch.nn.Parameter(torch.arange(5), requires_grad=False)
    m.plain = torch.ones(2)
    m.qa = torch.ao.quantization.FakeQuantize(dtype=torch.qint8)
    m.qa(torch.randn(10))
    m.mode = "indexed"
    m.optimizer = None
    m.act = torch.sigmoid
    snap = e4p.copy_state(m)
    sha = e4p.state_sha1(m)
    rng = e4p.rng_state()
    r0 = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    with torch.no_grad():
        m._xyz += 1
    m._idx = torch.nn.Parameter(torch.arange(5).flip(0), requires_grad=False)
    m.qa(torch.randn(10) * 9)
    m.mode = "other"
    m.optimizer = object()
    m.extra = torch.zeros(3)
    assert e4p.state_sha1(m) != sha
    e4p.restore_state(m, snap)
    e4p.set_rng_state(rng)
    assert e4p.states_equal(e4p.copy_state(m), snap)["equal"] and e4p.state_sha1(m) == sha
    assert not hasattr(m, "extra") and m.optimizer is None and m.mode == "indexed" and m.act is torch.sigmoid
    assert isinstance(m._xyz, torch.nn.Parameter) and m._xyz.requires_grad and not m._idx.requires_grad
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == r0
    assert e4p.copy_bytes(snap) > 0


def test_e4p_fork_installs_rows_into_the_pre_save_copy(tmp_path, monkeypatch):
    """Dace's condition (2026-10-01): every row is installed into a restore of the copy taken when compression
    returned, never into a saved (Morton-sorted) state. Each row's installed state just before its save, as the fork
    hashed it, equals the same row installed into an untouched model (a deep copy taken at that moment), in the
    pre-sort order; so do the fine-tuned rows' states before fine-tuning. The per-process checks pass, one geometry
    SHA-1 holds, every row is saved before any is evaluated, and the saved state of row 1 is not the pre-save one."""
    import copy as _copy

    import e4p
    import e4p_hooks

    class Twin(e4p_hooks.ForkHooks):
        def compress_gaussians(self, *a, **k):
            out = super().compress_gaussians(*a, **k)
            self.twin = _copy.deepcopy(self._bind("compress_gaussians", a, k)["gaussians"])
            return out

    hooks, rep = _fork_in_process(tmp_path, monkeypatch, hooks_cls=Twin)
    fr = rep["fork"]
    assert fr["phase"] == "done" and fr["checks_failed"] == []
    assert set(hooks.tables) == set(e4p.ROWS)
    for row in e4p.ROWS:
        t = _copy.deepcopy(hooks.twin)
        if row != "c3dgs":
            hooks._install(t, row)
        assert fr["rows"][row]["pre_save_sha1"] == e4p.state_sha1(t), row
        assert fr["rows"][row]["checks"]["ok"], (row, fr["rows"][row]["checks"])
        assert os.path.exists(fr["rows"][row]["npz"]) or row == "c3dgs"
    for row in e4p.FT_ROWS:
        t = _copy.deepcopy(hooks.twin)
        hooks._install(t, row)
        ft = fr["rows"][e4p.ft_name(row)]
        assert ft["status"] == "ok" and ft["labels_survived"] and ft["pre_finetune_sha1"] == e4p.state_sha1(t), row
    g = hooks.state["gaussians"]  # after the fork: row 1's saved state, sorted by the save
    assert e4p.state_sha1(g) != fr["rows"]["c3dgs"]["pre_save_sha1"]
    assert not torch.equal(g._feature_indices, hooks.twin._feature_indices)
    order = list(fr["cost"])
    assert max(order.index(f"save_{r}") for r in e4p.FORK_ROWS) < min(order.index(f"eval_{r}") for r in e4p.ROWS)
    assert all(fr["cost"][r]["host"]["available"] and fr["cost"][r]["time_s"] >= 0 for r in e4p.ROWS)
    assert fr["rows"]["ogc"]["ogc"]["call"]["iters"] == 15 and fr["rows"]["ogc"]["ogc"]["call"]["chunk"] == 100000
    assert fr["rows"]["ogc"]["ogc"]["call"]["lam"] == 1e-3 and fr["rows"]["ogc_lam1e6"]["ogc"]["call"]["lam"] == 1e-6
    assert fr["rows"]["gnvq_cv"]["rho"] == 0.01 and fr["rows"]["gnvq_rho0"]["rho"] == 0.0
    assert fr["copy"]["taken"].startswith("when compress_gaussians returned")
    assert json.load(open(tmp_path / "report.json"))["fork"]["phase"] == "done"


def test_e4p_fork_rho_cv_zero_and_a_failed_check(tmp_path, monkeypatch):
    """rho_cv = 0: row 5 is not run (row 3 stands for it, its fine-tuned row uses row 3's table). A row whose
    installed labels are not its own fails the check, which lists it."""
    import e4p
    import e4p_hooks

    _, rep = _fork_in_process(tmp_path / "a", monkeypatch, rho_cv=0.0)
    fr = rep["fork"]
    assert fr["rows"]["gnvq_cv"]["status"] == "alias" and fr["rows"]["gnvq_cv"]["alias_of"] == "gnvq_rho0"
    assert "gnvq_cv" not in fr["cost"] and "save_gnvq_cv" not in fr["cost"]
    assert fr["rows"]["gnvq_cv_ft"]["table_of"] == "gnvq_rho0" and fr["rows"]["gnvq_cv_ft"]["status"] == "ok"

    class Wrong(e4p_hooks.ForkHooks):
        def _install(self, g, row):
            super()._install(g, row)
            if row == "scalar":
                g._feature_indices = torch.nn.Parameter(g._feature_indices.flip(0), requires_grad=False)

    _, rep = _fork_in_process(tmp_path / "b", monkeypatch, hooks_cls=Wrong)
    assert rep["fork"]["checks_failed"] == ["scalar"]
    assert not rep["fork"]["rows"]["scalar"]["checks"]["labels_equal"]


def test_e4p_attempt_rules():
    """Amendment 15 d, as e4p.next_action applies it: done; a GPU out-of-memory retried on the CPU (not the one
    rerun); out of memory on the CPU in the first process before any result drops the scene, later it is a primary
    loss; one whole rerun, then incomplete."""
    import e4p

    A = lambda dev, oom=False, lost=False, kind="first", res=False: {"device": dev, "oom": oom, "primary_lost": lost,  # noqa: E731
                                                                      "kind": kind, "results_exist": res}
    assert e4p.next_action([A("cuda")], True)["action"] == "done"
    assert e4p.next_action([A("cuda", oom=True)], True) == {"action": "retry_cpu", "device": "cpu", "kind": "cpu_retry"}
    assert e4p.next_action([A("cuda", oom=True), A("cpu", oom=True, kind="cpu_retry")], True)["action"] == "drop_scene"
    assert e4p.next_action([A("cuda", oom=True), A("cpu", oom=True, kind="cpu_retry", res=True)], True)["action"] == "rerun"
    assert e4p.next_action([A("cpu", oom=True)], False)["action"] == "rerun"
    assert e4p.next_action([A("cuda", lost=True)], False) == {"action": "rerun", "device": "cuda", "kind": "rerun"}
    assert e4p.next_action([A("cuda", lost=True), A("cuda", lost=True, kind="rerun")], False)["action"] == "incomplete"
    assert e4p.next_action([A("cuda", lost=True), A("cuda", kind="rerun")], False)["action"] == "done"
    assert e4p.PRIMARY_ROWS == ("ogc", "gnvq_rho0", "gnvq_cv") and e4p.FT_ROWS == ("c3dgs", "ogc", "gnvq_cv")
    assert e4p.row_alias("gnvq_cv", 0.0) == "gnvq_rho0" and e4p.row_alias("gnvq_cv", 0.01) == "gnvq_cv"


def test_e4p_bar_components_and_power_check():
    """Amendment 15 c's components (SD_pool the root mean of the per-scene variances; a zero-by-rule scene with
    variance 0 and not positive; ceil(0.7 n); n < 5 incomplete) and note ii d's power check."""
    import e4p

    v = {"a": [0.1, 0.2, 0.3], "b": [0.0, -0.1, 0.1], "c": [0.5, 0.5, 0.5]}
    c = e4p.bar_components(v, zero_rule=["c"], with_conditions=True)
    assert c["per_scene"]["c"]["D_sp"] == [0.0] * 3 and not c["per_scene"]["c"]["positive"] and c["per_scene"]["c"]["v_s"] == 0
    assert c["D_bar"] == pytest.approx((0.2 + 0.0 + 0.0) / 3)
    assert c["SD_pool"] == pytest.approx(math.sqrt((0.01 + 0.01 + 0.0) / 3))
    assert c["SE_noise"] == pytest.approx(c["SD_pool"] / 3) and c["n_positive"] == 1 and c["positive_needed"] == 3
    assert c["verdict"] == "incomplete"  # n = 3 < 5
    seven = {str(i): [0.2, 0.3, 0.25] for i in range(7)}
    c7 = e4p.bar_components(seven, with_conditions=True)
    assert c7["positive_needed"] == 5 and c7["verdict"] == "pass"
    assert e4p.bar_components({"x": [0.1, None, 0.2]})["incomplete_scenes"] == ["x"]
    assert "verdict" not in e4p.bar_components(v)
    p = e4p.power_check(0.3, 0.05)
    assert p["threshold"] == pytest.approx(2 * 0.3 / math.sqrt(21)) and p["observed_below_threshold"]
    P = p["proposal"]
    assert 2 * 0.3 / math.sqrt(7 * P) < 0.05 <= 2 * 0.3 / math.sqrt(7 * (P - 1))
    assert e4p.power_check(0.01, 0.5)["proposal"] is None and e4p.power_check(0.3, 0.0)["proposal"] is None


def test_e4p_npz_stats_and_isotropic_metric():
    """Per-array compressed / uncompressed sizes from the .npz's zip entries, the zero-order entropy and distinct
    values of the colour indices; row 4's metric is tr(M_i) / 16 * I, and the floor changes nothing GN-VQ does on it."""
    import tempfile

    import e3r
    import e4p

    d = tempfile.mkdtemp()
    p = os.path.join(d, "x.npz")
    idx = np.array([0, 0, 1, 1, 2, 2, 2, 2, 20], dtype=np.int32)
    np.savez_compressed(p, feature_indices=idx, xyz=np.zeros((9, 3), np.float16))
    st = e4p.npz_stats(p, codebook_size=16)
    q = np.array([2, 2, 4, 1]) / 9
    assert st["index_entropy_bits"] == pytest.approx(float(-(q * np.log2(q)).sum())) and st["distinct_indices"] == 4
    assert st["codebook_entries"]["n"] == 8 and st["codebook_entries"]["distinct"] == 3
    assert set(st["arrays"]) == {"feature_indices", "xyz"} and st["arrays"]["xyz"]["uncompressed_bytes"] > 54
    M = _psd16(200, seed=3)
    iso = e4p.isotropic_packed(M)
    assert torch.allclose(gm.unpack(iso), torch.diag_embed((gm.trace_packed(M) / 16)[:, None].expand(-1, 16)))
    g = torch.Generator().manual_seed(1)
    x = torch.randn(200, 48, generator=g) * 0.1
    C0 = x[:8].clone()
    L0 = torch.cdist(x, C0).argmin(1)
    qz = e3r.C3DGSQuantizer(0.01, 0, 0.002, 0)
    a = e3r.run_gn_vq(x, C0, L0, iso, 0.0, 1000, qz, log=None)
    b = e3r.run_gn_vq(x, C0, L0, iso, 0.3, 1000, qz, log=None)
    assert torch.equal(a[1], b[1]) and torch.allclose(a[0], b[0], rtol=1e-5, atol=1e-7)


def test_e4p_note_ii_geometry_and_coverage():
    """Note ii: the centre of converging cameras is their target; orbits keep the distance to it; the conditioning
    report; terciles as numpy.array_split; effective rank 1 for a rank-one M_i and 16 for tr / 16 I; the coverage
    report's low tercile share."""
    import e4p

    tgt = np.array([0.5, -0.2, 3.0])
    cams = []
    for a in np.linspace(-0.6, 0.6, 9):
        pos = tgt + 2.0 * np.array([np.sin(a), 0.1 * np.cos(3 * a), -np.cos(a)])
        z = (tgt - pos) / np.linalg.norm(tgt - pos)
        x = np.cross([0, -1.0, 0], z)
        x /= np.linalg.norm(x)
        m = np.eye(4)
        m[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
        m[:3, 3] = pos
        cams.append(m)
    cams = np.stack(cams)
    geo = e4p.scene_centre(cams[1:])
    assert np.allclose(geo["centre"], tgt, atol=1e-6) and geo["up"][1] > 0.9 and geo["lambda_min_over_n"] > 0  # camera y is world -y here
    o = e4p.orbit_camtoworld(cams[0], geo["centre"], geo["up"], 40)
    assert np.linalg.norm(o[:3, 3] - tgt) == pytest.approx(np.linalg.norm(cams[0][:3, 3] - tgt))
    assert np.allclose(o[:3, :3] @ o[:3, :3].T, np.eye(3), atol=1e-12)
    c = e4p.conditioning(cams[1:], cams[:1], geo)
    assert c["orbit_share_beyond_farthest_train"] == c["test_share_beyond_farthest_train"] and c["n_orbit_cameras"] == 6
    ang = e4p.nearest_train_angles(cams[:2], cams[1:], tgt)
    assert ang[1] == pytest.approx(0, abs=1e-4) and ang[0] > 1  # degrees; arccos near 1
    assert e4p.terciles([3.0, 1.0, 2.0, 1.0, 5.0]) == [[1, 3], [2, 0], [4]]
    y = torch.randn(1, 16, dtype=torch.float64)
    M = torch.cat([gm.pack((y.T @ y)[None]), gm.pack(torch.eye(16, dtype=torch.float64)[None]),
                   torch.zeros(1, 136, dtype=torch.float64)]).float()
    r = e4p.effective_rank(M)
    assert r[0] == pytest.approx(1.0, abs=1e-3) and r[1] == pytest.approx(16.0, abs=1e-4) and torch.isnan(r[2])
    rep = e4p.coverage_report(r, M)
    assert rep["n_zero_trace_left_out"] == 1 and rep["low_tercile"]["n"] == 1
    assert rep["low_tercile"]["trace_share"] == pytest.approx(float(gm.trace_packed(M[:1])) / float(gm.trace_packed(M[:2]).sum()))


def test_e4p_host_rss_includes_children():
    """HostRss samples this process and its children: a child holding about 200 MB raises the peak."""
    import subprocess

    import e4p

    with e4p.HostRss(interval=0.05) as h:
        subprocess.run([sys.executable, "-c", "import time; b = bytearray(200 * 2**20); b[::4096] = b'x' * len(b[::4096]); "
                        "time.sleep(1.5)"], check=True)
    r = h.record()
    assert r["available"] and r["n_samples"] > 3 and r["rss_peak_bytes"] - r["rss_start_bytes"] > 100 * 2 ** 20
    assert r["scope"] == "process and its children" and e4p.session_ram()["total_bytes"] > 0


def test_e4p_ogc_dependencies_never_touch_the_session(monkeypatch, tmp_path):
    """Dace's condition: OGC's missing dependencies go only into an isolated --target; a resolution that would replace
    any session package installs nothing and skips Table 19 with the reason; nothing missing installs nothing."""
    import e4p_ogc as og

    state = {"missing": {"lpips"}, "report": [("lpips", "0.1.4")], "session": {}, "cmds": []}

    def run(cmd, cwd=None, env=None, timeout=None):
        import shlex

        state["cmds"].append(cmd)
        argv = shlex.split(cmd)
        text = ""
        if "OGC_MODS" in cmd:
            import ast
            import re

            names = ast.literal_eval(re.search(r"for m in (\[.*?\])", argv[argv.index("-c") + 1]).group(1))
            text = "OGC_MODS " + json.dumps({m: m not in state["missing"] for m in names})
        elif "OGC_DISTS" in cmd:
            import ast
            import re

            names = ast.literal_eval(re.search(r"for n in (\[.*?\])", argv[argv.index("-c") + 1]).group(1))
            text = "OGC_DISTS " + json.dumps({n: state["session"].get(n) for n in names})
        elif "--dry-run" in cmd:
            json.dump({"install": [{"metadata": {"name": n, "version": v}} for n, v in state["report"]]},
                      open(argv[argv.index("--report") + 1], "w"))
        elif "--target" in cmd:
            t = argv[argv.index("--target") + 1]
            os.makedirs(os.path.join(t, "lpips"), exist_ok=True)
        return {"returncode": 0, "_text": text, "tail": [], "time_s": 0.0}

    monkeypatch.setattr(og, "_run", run)
    d = og.plan_deps("PY", str(tmp_path / "t1"), str(tmp_path / "w1"))
    assert d["ok"] and d["installed"] == ["lpips==0.1.4"] and d["pythonpath"] == str(tmp_path / "t1")
    inst = [c for c in state["cmds"] if "pip install" in c]
    assert all("--dry-run" in c or ("--no-deps" in c and "--target" in c) for c in inst) and len(inst) == 2
    state.update(report=[("lpips", "0.1.4"), ("numpy", "9.0")], session={"numpy": "2.2.0"}, cmds=[])
    d = og.plan_deps("PY", str(tmp_path / "t2"), str(tmp_path / "w2"))
    assert not d["ok"] and d["skip_table19"] and "numpy (session 2.2.0, would be 9.0)" in d["reason"]
    assert not os.path.exists(tmp_path / "t2") and not any("--target" in c for c in state["cmds"])
    state.update(missing=set(), cmds=[])
    d = og.plan_deps("PY", str(tmp_path / "t3"), str(tmp_path / "w3"))
    assert d["ok"] and d["installed"] == [] and not any("pip install" in c for c in state["cmds"])


def test_e4p_ogc_codebook_layout_and_gram_comparison(tmp_path):
    """Rows 2 / 2b hand gram_kmeans X as [n, 3, 16] (channel-major) and take its codebook back to C3DGS's [K, 48]
    (index k * 3 + channel); the comparison of our M with their A is 0 for equal Grams, with its counts."""
    import e4p_ogc as og

    (tmp_path / "vq.py").write_text(_FAKE_OGC_VQ)
    mod = og.load_vq(str(tmp_path))
    assert mod.__name__ == "ogc_vq"
    g = torch.Generator().manual_seed(0)
    x48 = torch.randn(50, 48, generator=g)
    C48, L, info = og.ogc_codebook(mod, x48, _psd16(50, seed=1), 8, None, "cpu")
    ids = torch.randperm(50, generator=torch.Generator().manual_seed(0))[:8]
    assert torch.allclose(C48, x48[ids] * (1 + 1e-3)) and L.shape == (50,)
    assert info["call"] == {"K": 8, "device": "cpu", "metric": "gram", "iters": 15, "chunk": 100000, "lam": 1e-3,
                            "seed": 0, "init": info["call"]["init"]}
    _, _, info6 = og.ogc_codebook(mod, x48, _psd16(50, seed=1), 8, 1e-6, "cpu")
    assert info6["call"]["lam"] == 1e-6
    M = _psd16(40, seed=2)
    M[3] = 0
    A = gm.unpack(M.double()).float()
    c = og.compare_gram(A, M)
    assert c["relative_error"] == pytest.approx(0, abs=1e-6) and c["n_tr_A_positive"] == 39
    assert c["n_exactly_one_trace_zero"] == 0 and c["trace_ratio_M_over_A"] == pytest.approx(1.0)
    c2 = og.compare_gram(A, M * 1.1)
    assert c2["relative_error"] == pytest.approx(0.1, rel=1e-4) and c2["per_splat_relative_error"]["median"] == pytest.approx(0.1, rel=1e-4)


def test_e4p_wrapper_probe_deferral_and_eval_npz(tmp_path):
    """Through the real wrapper on the stand-in: the probe's evaluation deferred (render_and_eval replaced at the
    save; results.json written), then C3DGS's evaluation of its loaded .npz (the run stopped there, a success)."""
    import shutil

    c3d = str(tmp_path / "c3dgs")
    shutil.copytree(os.path.join(HERE, "dryrun", "fake_c3dgs"), c3d)
    model, _ = _fake_model(tmp_path)
    rec_path = str(tmp_path / "probe.pt")
    p, r, arrays, out = _run_fake(tmp_path, c3d, model, "probe", ["--observe", "--record", rec_path, "--defer_eval"])
    assert p.returncode == 0 and r["status"] == "ok", p.stderr[-2000:]
    assert r["e4p"]["mode"] == "fork" or r["e4p"]["deferred_eval"]["evaluated"] is False
    assert json.load(open(out / "results.json"))["ours_30000"]["deferred"] is True and os.path.exists(rec_path)
    assert r["host_rss"]["available"] and "e3r" not in r
    npz = str(out / "point_cloud" / "iteration_30000" / "point_cloud.npz")
    p2, r2, _, _ = _run_fake(tmp_path, c3d, model, "evalnpz", ["--eval_npz", npz])
    assert p2.returncode == 0 and r2["status"] == "ok", (p2.stderr[-2000:], r2.get("error"))
    assert r2["e4p"]["mode"] == "eval_npz" and r2["e4p"]["eval_npz"]["c3dgs_eval"]["PSNR"] > 0


def test_e4p_job_constants_and_refusals():
    """Amendment 15's constants as the code holds them (train only, seeds 0-2, K 4,096, the default threshold, OGC's
    pin and host call, Table 19's train row as note f quotes it); refusals."""
    import re

    import e4p
    import e4p_ogc as og
    import gn_e4p_scene as job

    assert list(job.SCENES) == ["train"] and job.SEEDS == (0, 1, 2) and job.K_DEFAULT == 4096
    assert job.THRESHOLD_DEFAULT == 0.6e-6 and len(set(job.COLUMNS)) == len(job.COLUMNS)
    assert og.OGC_COMMIT == "49ccae72e75eec9877354ed72074827531f7fd79" and e4p.OGC_CALL == {"metric": "gram", "iters": 15,
                                                                                            "chunk": 100000}
    assert e4p.OGC_LAM == {"ogc": None, "ogc_lam1e6": 1e-6} and e4p.FINETUNE_ITERATIONS == 5000
    assert e4p.ANGLES == (-40, -20, -10, 0, 10, 20, 40)
    repo = os.path.dirname(os.path.dirname(HERE))
    a15 = re.sub(r"\s+", " ", open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read())
    a15 = a15[a15.index("## Amendment 15"):]
    t = og.TABLE19_TRAIN
    assert f"the full model: {t['full']:.2f}" in a15
    for L in (2, 1, 0):
        assert f"{t[f'trunc{L}']:.2f} / {t[f'ours{L}']:.2f}" in a15
    assert "iters=15, device=\"cuda\", chunk=100000" in a15 and "seeded 0, 1 and 2" in a15
    with pytest.raises(ValueError, match="not an E4p scene"):
        job.main(["--job", "fork", "--scene", "bonsai", "--c3dgs_dir", "x", "--out_dir", "x"])
    with pytest.raises(RuntimeError, match="not an E4p result file"):
        job.assert_e4p_csv(os.path.join(repo, "kaggle", "gn_e3r", "gn3r", "gn3r_results_train.csv"))


# --------------------------------------------------------------------------------- E4q (Amendment 16)


def _e4q_case(n=300, K=12, seed=3, rank=5):
    """x [n, 48] (C3DGS's layout), a packed 16 x 16 metric of rank ``rank`` per splat (five splats unseen), a warm start
    with three entries far away (empty after the first assignment), C3DGS's quantizer."""
    import e3r

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 48, generator=g) * 0.3
    x[:, :3] *= 4.0
    a = torch.randn(n, 16, rank, generator=g, dtype=torch.float64)
    M = gm.pack(a @ a.transpose(1, 2)).float()
    M[:5] = 0
    C0 = x[torch.randperm(n, generator=g)[:K]].clone()
    C0[K - 3:] += 50.0
    L0 = gd.assign_exact(x, M, C0, torch.zeros(n, dtype=torch.long))[0]
    return x, M, C0, L0, e3r.C3DGSQuantizer(0.06, -60, 0.008, -4)


def _run_spec(row, x, M, C0, L0, q, rho=0.01, **over):
    import e2b
    import e3r
    import e4q

    spec = e4q.ladder_spec(row)
    r = rho if spec["rho"] == "cv" else 0.0
    Mf = e2b.floored_metric(M, r)
    if spec["start"] == "ogc_init":
        Cs, _ = e4q.ogc_init(x, M, C0.shape[0], seed=0)
        Ls = e4q.start_labels(x, Mf, Cs)
    else:
        Cs, Ls = C0, L0
    opts = {**e4q.ladder_options(spec, x, Mf, C0), **over}
    return e3r.run_gn_vq(x, Cs, Ls, Mf, r, 1000, q, log=None, report_metric=M, **opts)


def test_e4q_gn_vq_defaults_and_explicit_frozen_options_are_bit_identical():
    """The frozen path is unchanged: gn_vq with E4q's options set to the frozen method's (the ridge toward zero, the
    warm start's global range as explicit bounds, the default arithmetic) gives the same codebook, labels and objectives
    bit for bit."""
    x, M, C0, L0, q = _e4q_case()
    a = vq.gn_vq(x, C0, L0, M, 1000, max_iters=6, eps=1e-2, topk=8, log=None, quantizer=q)
    b = vq.gn_vq(x, C0, L0, M, 1000, max_iters=6, eps=1e-2, topk=8, log=None, quantizer=q, update="ridge",
                 clip_bounds=(float(C0.min()), float(C0.max())), assign_fn=gd.assign_exact, update_fn=gd.update_centroids)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert a[2]["objective_after_quantization"] == b[2]["objective_after_quantization"]
    assert [h["objective"] for h in a[2]["history"]] == [h["objective"] for h in b[2]["history"]]
    assert "update" not in a[2] and b[2]["warm_start"]["clip_bounds"] == [float(C0.min()), float(C0.max())]


def test_e4q_ridge_toward_the_cluster_mean():
    """update_centroids' ridge_mean is OGC's form: (sum M + mu I)^-1 (sum M c + mu cbar), mu = eps tr(sum M) / 16, per
    cluster and channel; a cluster with a zero summed metric keeps its entry; a huge eps gives the members' mean."""
    x, M, C0, L0, _ = _e4q_case(n=120, K=6)
    new, _ = gd.update_centroids(x, L0, M, C0, "ridge_mean", 1e-3)
    x3 = x.reshape(-1, 16, 3).double()
    for k in range(6):
        m = L0 == k
        if not bool(m.any()):
            assert torch.equal(new[k], C0[k])
            continue
        Mk = gm.unpack(M[m].double())
        A = Mk.sum(0)
        mu = 1e-3 * torch.trace(A) / 16
        rhs = torch.einsum("nkl,nlc->kc", Mk, x3[m]) + mu * x3[m].mean(0)
        want = torch.linalg.solve(A + mu * torch.eye(16, dtype=torch.float64), rhs).reshape(48).float()
        assert torch.allclose(new[k], want, atol=1e-5), k
    big, _ = gd.update_centroids(x, L0, M, C0, "ridge_mean", 1e9)
    k = int(torch.bincount(L0).argmax())
    assert torch.allclose(big[k], x[L0 == k].mean(0), atol=1e-4)
    with pytest.raises(ValueError):
        gd.update_centroids(x, L0, M, C0, "nope", 1e-3)


def test_e4q_reseed_draw_and_part_clip():
    """lad_reseed: every cluster empty in an assignment takes the input of a splat of largest distortion (its distance to
    the centroid that assignment used), in topk's order; lad_init_tr: OGC's draw (probabilities tr(G) + 1e-12 from a
    generator seeded 0) with the clip range kept from C3DGS's codebook; lad_clip_part: per-part bounds, held;
    lad_no_clip: no clamp, no acceptance."""
    import e4q

    x, M, C0, L0, q = _e4q_case()
    K = C0.shape[0]
    hook = e4q.make_reseed(x, M)
    empty = torch.bincount(L0, minlength=K) == 0
    assert int(empty.sum()) >= 3
    C1, info = hook(1, C0, C0.clone(), L0)
    d = gd.direct_distance(x, M, C0, L0)
    worst = torch.topk(d, int(empty.sum())).indices
    assert info["reseeded"] == int(empty.sum()) and torch.equal(C1[empty], x[worst]) and torch.equal(C1[~empty], C0[~empty])
    _, _, rep = _run_spec("lad_reseed", x, M, C0, L0, q)
    assert any(h.get("reseeded") for h in rep["history"] if h["step"] == "update")
    p = e4q.ogc_init_probs(M)
    tr = torch.einsum("nii->n", gm.unpack(M.float())).clamp(min=0) + 1e-12
    assert torch.equal(p, tr / tr.sum()) and float(p[:5].max()) < 1e-6
    Cs, ids = e4q.ogc_init(x, M, K, seed=0)
    assert torch.equal(ids, torch.multinomial(tr / tr.sum(), K, replacement=False,
                                              generator=torch.Generator().manual_seed(0)))
    assert torch.equal(Cs, x[ids]) and not bool((ids < 5).any())
    _, _, rep_i = _run_spec("lad_init_tr", x, M, C0, L0, q)
    assert rep_i["warm_start"]["clip_bounds"] == [float(C0.min()), float(C0.max())]
    lo, hi = e4q.part_bounds(C0)
    assert float(lo[0]) == float(C0[:, :3].min()) and float(hi[47]) == float(C0[:, 3:].max())
    C, _, rep_p = _run_spec("lad_clip_part", x, M, C0, L0, q)
    assert bool((C >= lo).all()) and bool((C <= hi).all()) and len(rep_p["warm_start"]["clip_bounds"][0]) == 48
    _, _, rep_n = _run_spec("lad_no_clip", x, M, C0, L0, q)
    assert rep_n["clip"] is False and rep_n["clusters_rejected_by_clip_total"] == 0


def test_e4q_ladder_specs_iterations_and_final_assignment():
    """Each single-factor row changes one thing of gnvq_cv (lad_ridge_mean the floor and the ridge's form: rho, update,
    eps); the iteration caps hold; lad_no_final_int8 keeps the last iteration's labels; lad_all has every change, 15
    iterations with no early stop and a final assignment against the float codebook."""
    import e4q

    base = e4q.ladder_spec("gnvq_cv")
    for r in e4q.LADDER:
        changed = {k for k, v in e4q.ladder_spec(r).items() if base[k] != v}
        assert len(changed) == (3 if r == "lad_ridge_mean" else 1), (r, changed)
        assert e4q.CHANGES[r] == (2 if r == "lad_ridge_mean" else 1)
    assert e4q.ladder_spec("lad_ridge_mean")["update"] == "ridge_mean" and e4q.ladder_spec("lad_ridge_mean")["rho"] == 0.0
    a = e4q.ladder_spec(e4q.LAD_ALL)
    assert a["reseed"] and a["start"] == "ogc_init" and a["clip"] is None and a["update"] == "ridge_mean"
    assert a["eps"] == 1e-3 and a["max_iters"] == 15 and a["rel_tol"] == float("-inf") and a["final"] == "float"
    x, M, C0, L0, q = _e4q_case()
    _, _, r15 = _run_spec("lad_iters15", x, M, C0, L0, q, rel_tol=-1.0)
    _, _, r50 = _run_spec("lad_iters50", x, M, C0, L0, q, rel_tol=-1.0)
    assert r15["iterations"] == 15 and r50["iterations"] == 50
    _, _, rn = _run_spec("lad_no_final_int8", x, M, C0, L0, q)
    assert rn["final_quantized_assignment"] is False and rn["final_assignment_labels_changed_fraction"] == 0.0
    C, L, ra = _run_spec(e4q.LAD_ALL, x, M, C0, L0, q)
    assert ra["iterations"] == 15 and ra["stopped_because"] == "max_iters" and ra["update"] == "ridge_mean"
    assert "final_float_assignment_labels_changed_fraction" in ra
    assert torch.equal(L, gd.assign_exact(x, M, C, L)[0])  # the final assignment is against the returned codebook
    with pytest.raises(ValueError):
        e4q.ladder_spec("scalar")


from ogc_derived import ogc_arith as _ogc_arith, ogc_layout as _ogc_layout  # noqa: E402 (PolyForm Noncommercial 1.0.0)


def e4q_lad_all_against_ogc(vqmod, x, M, K, q):
    """``lad_all`` (GN-VQ's loop with every OGC choice) run with OGC's arithmetic swapped in, against their released
    ``gram_kmeans`` on the same inputs; the dry run calls this too."""
    import e4q

    assign, update, distance = _ogc_arith()
    C_ogc, L_ogc = vqmod.gram_kmeans(_ogc_layout(x), gm.unpack(M.float()), K, metric="gram", iters=15, device="cpu",
                                     chunk=x.shape[0], seed=0, lam=1e-3)
    Cs, _ = e4q.ogc_init(x, M, K, seed=0)
    Ls = e4q.start_labels(x, M, Cs, assign_fn=assign)
    opts = e4q.ladder_options(e4q.ladder_spec(e4q.LAD_ALL), x, M, Cs)
    opts["after_update"] = e4q.make_reseed(x, M, distance_fn=distance)
    eps = opts.pop("eps")
    C, L, rep = vq.gn_vq(x, Cs, Ls, M, 1000, eps=eps, topk=min(64, K), log=None, quantizer=q, assign_fn=assign,
                         update_fn=update, **opts)
    C48 = C_ogc.permute(0, 2, 1).reshape(K, 48)
    return {"labels_equal": bool(torch.equal(L, L_ogc.long())), "codebook_equal": bool(torch.equal(C, C48)),
            "n_labels_differ": int((L != L_ogc.long()).sum()), "codebook_max_abs_diff": float((C - C48).abs().max()),
            "reseeded_total": sum(h.get("reseeded", 0) for h in rep["history"] if h["step"] == "update"),
            "zero_trace": int((gm.trace_packed(M) == 0).sum())}


def _ogc_clone(tmp_path):
    """OGC's clone at the pin from ``GN_OGC_SRC`` (a local clone or the URL); None when unset."""
    import subprocess

    import e4p

    src = os.environ.get("GN_OGC_SRC")
    if not src:
        return None
    dest = str(tmp_path / "ogc-3dgs")
    subprocess.run(["git", "clone", "--quiet", src, dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "--quiet", e4p.OGC_COMMIT], check=True)
    return dest


def test_e4q_lad_all_with_ogcs_arithmetic_reproduces_their_gram_kmeans(tmp_path):
    """lad_all is GN-VQ's loop with every OGC choice (Amendment 16 b). With OGC's own arithmetic swapped in (gn_vq's
    assign_fn / update_fn, the reseed's distance) it gives their released gram_kmeans's labels and codebook exactly, on a
    case with empty clusters, zero-trace splats and reseeding: the listed factors account for the whole algorithm, and
    lad_all minus ogc measures the arithmetic alone. Needs OGC's clone (GN_OGC_SRC); the dry run always runs it."""
    import e4p_ogc as og

    clone = _ogc_clone(tmp_path)
    if clone is None:
        pytest.skip("GN_OGC_SRC is not set (a local clone of moholo-founder/ogc-3dgs or its URL)")
    x, M, q = _e4q_dup_case()
    res = e4q_lad_all_against_ogc(og.load_vq(clone), x, M, 24, q)
    assert res["labels_equal"] and res["codebook_equal"], res
    assert res["reseeded_total"] == 4 and res["zero_trace"] == 5


def _e4q_dup_case():
    """40 distinct inputs repeated over 400 splats (half with a little noise): OGC's draw then picks equal points, whose
    clusters empty and are reseeded (4 reseedings over the 15 iterations)."""
    x, M, _, _, q = _e4q_case(n=400, K=24, seed=2)
    g = torch.Generator().manual_seed(102)
    x = x[torch.randint(0, 40, (400,), generator=g)].clone()
    x[200:] += torch.randn(200, 48, generator=g) * 0.05
    return x, M, q


def test_e4q_selection_rules_and_measures():
    """lam_cv (lowest score, ties to the smaller lam, None if any is missing); the best ladder row (9 decimals, ties to
    fewer changes then the ladder's order, lad_all never chosen); ogc_lamcv aliased only at 1e-3; the pooled-MSE PSNR;
    labels agreement; a table's values outside its int8 grid; the chunk check; the attempt rules; BD over five points."""
    import e3r
    import e4q

    s = {l: 1.0 for l in e4q.LAMS}
    s[1e-2] = s[1e-4] = 0.5
    assert e4q.select_lam_cv(s) == 1e-4 and e4q.select_lam_cv({**s, 1.0: None}) is None
    m = {r: 20.0 for r in e4q.LADDER}
    m["lad_ridge_mean"] = m["lad_iters50"] = 20.5
    assert e4q.best_ladder_row(m) == "lad_iters50"  # fewer changes than lad_ridge_mean
    m["lad_reseed"] = 20.5 + 1e-12  # equal at 9 decimals: the ladder's order then
    assert e4q.best_ladder_row(m) == "lad_reseed"
    assert e4q.best_ladder_row({**m, e4q.LAD_ALL: 99.0}) == "lad_reseed" and e4q.best_ladder_row({}) is None
    assert e4q.lamcv_alias(1e-3) and not e4q.lamcv_alias(1e-4) and not e4q.lamcv_alias(None)
    assert e4q.pooled_psnr([20.0, 20.0]) == pytest.approx(20.0)
    assert e4q.pooled_psnr([10.0, 30.0]) == pytest.approx(-10 * math.log10((0.1 + 0.001) / 2))
    assert e4q.pooled_psnr([10.0, 30.0], [3, 1]) == pytest.approx(-10 * math.log10((0.3 + 0.001) / 4))
    assert e4q.pooled_psnr([10.0, None]) is None
    a = e4q.labels_agreement(torch.tensor([0, 1, 2, 2]), torch.tensor([0, 1, 3, 3]), 5)
    assert a["n_equal"] == 2 and a["used_a"] == 3 and a["used_b"] == 3 and a["used_both"] == 2
    q = e3r.C3DGSQuantizer(0.1, 0, 0.01, 0)
    C = torch.zeros(4, 48)
    C[0, 0], C[1, 5], C[2, 7] = 20.0, 2.0, -0.5
    tr = e4q.table_range(C, q)
    assert tr["dc"]["n_outside_grid"] == 1 and tr["rest"]["n_outside_grid"] == 1 and tr["rest"]["codebook_max"] == 2.0
    cc = e4q.chunk_check(torch.tensor([1, 2, 3]), torch.tensor([1, 2, 4]), torch.zeros(2, 3), torch.ones(2, 3))
    assert cc["n_labels_differ"] == 1 and not cc["labels_equal"] and cc["codebook_max_abs_diff"] == 1.0
    na = e4q.next_action
    assert na([{"device": "cuda", "oom": True}], True)["action"] == "retry_cpu"
    assert na([{"device": "cuda", "oom": True}, {"device": "cpu", "oom": True}], True)["action"] == "drop_scene"
    assert na([{"device": "cpu", "oom": True, "results_exist": True}], True)["action"] == "done"
    assert na([{"device": "cuda", "oom": False}], False)["action"] == "done"
    b = [1e6, 1.2e6, 1.4e6, 1.7e6, 2e6]
    curves = {"gnvq_cv": (b, [20.0, 20.4, 20.7, 21.0, 21.2]), "ogc": (b, [20.1, 20.5, 20.8, 21.1, 21.3]),
              "c3dgs": (b[:3], [19.0, 19.5, 19.8])}
    out = e4q.bd(curves, [("ogc", "gnvq_cv"), ("c3dgs", "gnvq_cv"), ("x", "gnvq_cv")])
    assert out["ogc_vs_gnvq_cv"]["bd_psnr_db"] == pytest.approx(0.1, abs=1e-6) and out["ogc_vs_gnvq_cv"]["bd_rate_percent"] < 0
    assert not out["c3dgs_vs_gnvq_cv"]["computed"] and not out["x_vs_gnvq_cv"]["computed"]
    assert e4q.config_name(0, 1, "ogc") == "p1_ogc" and e4q.config_name(-2, 0, "ogc") == "j-2_p0_ogc"
    assert [e4q.threshold(j) for j in (-2, 2)] == [pytest.approx(0.6e-6 / 9), pytest.approx(5.4e-6)]


def test_e4q_fork_on_the_stand_in(tmp_path, monkeypatch):
    """E4q's fork in C3DGS's call structure: every default-point row computed, installed, checked and saved before any
    is evaluated, with its table range and the quantizer state at its save; OGC at chunk 25,000; the chunk check against
    100,000; lad_all's labels against ogc's; ogc_lamcv aliased at lam_cv = 1e-3; no fine-tuning; at a sweep point only
    the rows listed."""
    import e4q
    import e4q_hooks

    def extra(sub, **over):
        return {"e4q": True, "rows": list(e4q.DEFAULT_ROWS), "lam_cv": 1e-4, "chunk_check": True,
                "ogc": {"clone": str(tmp_path / sub / "ogc"), "device": "cpu", "chunk": 25000}, **over}

    hooks, rep = _fork_in_process(tmp_path / "a", monkeypatch, hooks_cls=e4q_hooks.E4qHooks, ft_rows=(),
                                  cfg_extra=extra("a"))
    fr = rep["fork"]
    assert fr["phase"] == "done" and fr["checks_failed"] == [] and set(hooks.tables) == set(e4q.DEFAULT_ROWS)
    for row in e4q.DEFAULT_ROWS:
        r = fr["rows"][row]
        assert r["status"] == "ok" and r["checks"]["ok"] and "qa_at_save" in r and "table_range" in r, row
        assert "c3dgs_eval" in r, row
    order = list(fr["cost"])
    assert max(order.index(f"save_{r}") for r in e4q.FORK_ROWS) < min(order.index(f"eval_{r}") for r in e4q.DEFAULT_ROWS)
    assert fr["rows"]["ogc"]["ogc"]["call"]["chunk"] == 25000 and fr["rows"]["ogc_lamcv"]["ogc"]["call"]["lam"] == 1e-4
    assert fr["chunk_check"]["labels_equal"] and fr["chunk_check"]["call"]["chunk"] == 100000
    assert fr["lad_all_vs_ogc"]["comparable"] and not any(k.endswith("_ft") for k in fr["rows"])
    assert fr["rows"]["lad_all"]["gn_vq"]["iterations"] == 15 and fr["rows"]["lad_all"]["rho"] == 0.0
    assert fr["rows"]["lad_init_tr"]["start"]["drawn"] == 16 and fr["rows"]["gnvq_cv"]["rho"] == 0.01
    assert "cuda_peak_reserved_process" in rep
    _, rep = _fork_in_process(tmp_path / "b", monkeypatch, hooks_cls=e4q_hooks.E4qHooks, ft_rows=(),
                              cfg_extra=extra("b", lam_cv=1e-3, chunk_check=False,
                                              rows=["c3dgs", "gnvq_cv", "ogc", "ogc_lamcv", "lad_iters50"]))
    fr = rep["fork"]
    assert set(fr["rows"]) == {"c3dgs", "gnvq_cv", "ogc", "ogc_lamcv", "lad_iters50"} and "chunk_check" not in fr
    assert fr["rows"]["ogc_lamcv"]["status"] == "alias" and fr["rows"]["ogc_lamcv"]["alias_of"] == "ogc"
    assert "save_ogc_lamcv" not in fr["cost"] and fr["checks_failed"] == []


def test_e4q_job_constants_pins_and_refusals(tmp_path):
    """Amendment 16's constants as the code holds them, treehill's pins equal note i's header read, the loaded-size
    check (note i) passes only at 1267 x 832, and refusals: a gate scene, E4p's CSV."""
    from PIL import Image

    import e4q
    import gn_e4q_scene as job

    repo = os.path.dirname(os.path.dirname(HERE))
    assert list(job.SCENES) == ["train", "treehill"] and job.START_DEVICE == {"train": "cuda", "treehill": "cpu"}
    assert e4q.DEFAULT_SEEDS == (0, 1) and e4q.SWEEP_JS == (-2, -1, 1, 2) and e4q.SWEEP_SCENES == ("train",)
    assert e4q.LAMS == (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0) and e4q.OGC_CHUNK == 25000 and e4q.OGC_CHUNK_CHECK == 100000
    assert len(set(job.COLUMNS)) == len(job.COLUMNS) and job.K_DEFAULT == 4096
    hr = json.load(open(os.path.join(repo, "kaggle", "gn_e4q_note_i", "header_read.json")))
    for kind, pin in job.INRIA_PINS["treehill"].items():
        h = hr["pins"][kind]
        assert (pin["name"], pin["header_offset"], pin["compress_size"], pin["file_size"], f"{pin['crc32']:08x}") == (
            h["name"], h["header_offset"], h["compress_size"], h["file_size"], h["crc32"]), kind
    assert job.N_SPLATS["treehill"] == hr["header"]["ply_header"]["n_vertex"]
    feas = json.load(open(os.path.join(repo, "kaggle", "gn_e4q_note_i", "feas.json")))
    assert feas["runs"] and feas["start_device"] == "cpu" and [feas["rows"][0]["W"], feas["rows"][0]["H"]] == [1267, 832]
    d = tmp_path / "d"
    (d / "images_4").mkdir(parents=True)
    Image.new("RGB", (1267, 832)).save(d / "images_4" / "a.JPG")
    ok = job.loaded_size_check("treehill", job.CFG_EXPECTED["treehill"], str(d))
    assert ok["ok"] and ok["loaded_size"] == [1267, 832]
    bad = job.loaded_size_check("treehill", {**job.CFG_EXPECTED["treehill"], "images": "images_2"}, str(d))
    assert not bad["ok"]
    with pytest.raises(ValueError, match="not an E4q scene"):
        job.main(["--scene", "bonsai", "--c3dgs_dir", "x", "--out_dir", "x"])
    with pytest.raises(RuntimeError, match="not an E4q result file"):
        job.assert_csv(os.path.join(repo, "kaggle", "gn_e4p", "gn4p", "gn4p_results_train.csv"), job.COLUMNS)


def test_e4q_estimate_matches_amendment_16_e():
    """Amendment 16 e quotes bench/gn/e4q_estimate.py; the script's numbers, rounded as quoted, are in its table."""
    import re

    import e4q_estimate as est

    repo = os.path.dirname(os.path.dirname(HERE))
    a16 = re.sub(r"\s+", " ", open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read())
    a16 = a16[a16.index("## Amendment 16"):]
    r = est.estimate()
    rng = lambda v: f"{v[0]:,.0f}-{v[1]:,.0f}"  # noqa: E731
    th = r["treehill_parts_s"]
    for s in (f"| {r['train_pre_s']:,.0f} s | {th[0]['pre_s']:,.0f}-{th[1]['pre_s']:,.0f} s |",
              f"| {rng(r['train_j0_process_s'])} s (the seed-0 one, with the chunk check) | "
              f"{th[0]['one_default_process_s']:,.0f}-{th[1]['one_default_process_s']:,.0f} s |",
              f"| {rng(r['train_sweep_s'])} s | |", f"| {rng(r['train_s'])} s | {rng(r['treehill_s'])} s |",
              f"| {rng(r['train_s_without_c3dgs_eval'])} s | {rng(r['treehill_s_without_c3dgs_eval'])} s |",
              f"{rng(r['session_s'])} s, {r['session_h'][0]:.1f}-{r['session_h'][1]:.1f} h",
              f"{r['gpu_hours'][0]:.1f}-{r['gpu_hours'][1]:.1f} GPU-hours", f"(429.0 s in E4p)"):
        assert s in a16, s
    assert f"{r['inputs']['setup']:.1f}" == "429.0" and f"{r['inputs']['per_iteration']:.2f}" == "4.99"


# --------------------------------------------------------------------------------- E5p (Amendment 17)


def test_e5_rows_processes_and_names():
    """Amendment 17 b-c: the four rows (C3DGS's VQ and OGC's three metrics), fine-tuning of c3dgs and ogc_gram in the
    two j = 0 processes, the second forced onto the CPU, j = -1 and +1 with the four rows; E4q's names."""
    import e5

    assert e5.ROWS == ("c3dgs", "ogc_plain", "ogc_scalar", "ogc_gram") and e5.FT_ROWS == ("c3dgs", "ogc_gram")
    assert e5.OGC_METRIC == {"ogc_plain": "plain", "ogc_scalar": "scalar", "ogc_gram": "gram"}
    assert e5.LAM == 1e-3 and e5.OGC_CHUNK == 25_000 and e5.K_DEFAULT == 4096 and e5.FINETUNE_ITERATIONS == 5000
    assert [(p["j"], p["seed"], p["device"], p["finetune"]) for p in e5.E5P_PROCESSES] == [
        (0, 0, None, True), (0, 1, "cpu", True), (-1, 0, None, False), (1, 0, None, False)]
    w = e5.wanted_configs()
    # Amendment 18 d adds ogc_gram_ours to every process (not fine-tuned)
    assert len(w) == 2 * 7 + 2 * 5 and "p1_ogc_gram_ft" in w and "j-1_p0_ogc_plain" in w and "j+1_p0_c3dgs_ft" not in w
    assert "j+1_p0_ogc_gram_ours" in w and "p0_ogc_gram_ours_ft" not in w
    assert e5.process_key(0, 1) == "j0_p1" and e5.process_key(-1, 0) == "j-1_p0"
    assert e5.threshold(1) == pytest.approx(1.8e-6) and e5.threshold(-1) == pytest.approx(0.2e-6)


def test_e5_one_status_rule_and_c3dgs_eval_record():
    """One rule for every row: ok when protocol ii measured it and the process's checks held; C3DGS's evaluation never
    sets the status, and its presence is recorded per process."""
    import e5

    assert e5.row_status(21.1, []) == ("ok", None)
    assert e5.row_status("", [])[0] == "failed" and e5.row_status(None, [])[0] == "failed"
    s, why = e5.row_status(21.1, ["ogc_gram"])
    assert s == "failed" and "checks failed" in why
    rec = e5.c3dgs_eval_presence({"c3dgs": {"c3dgs_eval": {"PSNR": 21.0}}, "ogc_gram": {"c3dgs_eval_error": "E"},
                                  "ogc_plain": {"c3dgs_eval_error": "E"}, "c3dgs_ft": {}})
    assert rec["evaluated"] == ["c3dgs"] and rec["raised"] == ["ogc_gram", "ogc_plain"] and rec["errors"] == ["E"]
    assert rec["neither"] == ["c3dgs_ft"] and not rec["all_evaluated"]
    assert e5.c3dgs_eval_presence({"c3dgs": {"c3dgs_eval": {"PSNR": 1.0}}})["all_evaluated"]


def test_e5_bd_over_three_points():
    """Amendment 17 d: Amendment 9 a's fit over three points is of degree 2, through every point; the same curve gives
    0, a curve 0.1 dB higher everywhere +0.1 dB of BD-PSNR, and curves sharing no byte range no BD-PSNR."""
    import e5

    b = [1.0e7, 1.4e7, 2.0e7]
    p = [21.0, 21.1, 21.15]
    r = e5.bd({"a": (b, p), "b": (b, p), "c": (b, [x + 0.1 for x in p]), "d": ([3e7, 4e7, 5e7], p)},
              [("a", "b"), ("c", "b"), ("d", "b"), ("a", "zz")])
    assert r["a_vs_b"]["degree"] == 2 and r["a_vs_b"]["n_points"] == [3, 3] and r["a_vs_b"]["computed"]
    assert abs(r["a_vs_b"]["bd_psnr_db"]) < 1e-9 and abs(r["a_vs_b"]["bd_rate_percent"]) < 1e-6
    assert r["c_vs_b"]["bd_psnr_db"] == pytest.approx(0.1, abs=1e-9) and r["c_vs_b"]["bd_rate_percent"] < 0
    assert not r["d_vs_b"]["computed"] and "share no byte range" in r["d_vs_b"]["reason"]
    assert not r["a_vs_zz"]["computed"]
    assert e5.bd({"a": (b[:2], p[:2]), "b": (b, p)}, [("a", "b")])["a_vs_b"]["computed"] is False
    assert len(e5.bd_pairs()) == 6 and ("ogc_gram", "c3dgs") in e5.bd_pairs() and ("ogc_gram", "ogc_scalar") in e5.bd_pairs()


def test_e5_ogc_codebook_passes_the_metric():
    """kaggle/e4p_ogc.py's ogc_codebook takes OGC's metric (Amendment 17 b): None keeps E4p's call; "scalar" and "plain"
    reach their gram_kmeans and record the second [n, 16, 16] copy they build (vq.py:29); anything else is refused."""
    import e4p_ogc as og

    seen = []

    class FakeVQ:
        @staticmethod
        def gram_kmeans(X, G, K, **kw):
            seen.append(kw)
            return X[:K].clone(), torch.zeros(X.shape[0], dtype=torch.long)

    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 48, generator=g)
    M = gm.pack(torch.eye(16).expand(50, 16, 16).contiguous())
    _, _, i0 = og.ogc_codebook(FakeVQ, x, M, 8, None, "cpu")
    _, _, i1 = og.ogc_codebook(FakeVQ, x, M, 8, 1e-3, "cpu", chunk=25000, metric="scalar")
    _, _, i2 = og.ogc_codebook(FakeVQ, x, M, 8, 1e-3, "cpu", chunk=25000, metric="gram")
    assert seen[0]["metric"] == "gram" and "host_bytes_metric_copy" not in i0
    assert seen[1]["metric"] == "scalar" and seen[1]["chunk"] == 25000 and i1["host_bytes_metric_copy"] == 50 * 256 * 4
    assert i2["host_bytes_metric_copy"] == 0 and i1["call"]["metric"] == "scalar"
    with pytest.raises(ValueError):
        og.ogc_codebook(FakeVQ, x, M, 8, 1e-3, "cpu", metric="euclid")


def test_e5_ogc_metric_modes_are_their_whole_algorithm(tmp_path):
    """Amendment 17 b, read from vq.py at 49ccae72: "scalar" is gram_kmeans with tr(G_i) / 16 * I and "plain" with the
    identity, init, ridge and reseeding included; passing those matrices through "gram" gives the same labels and the
    codebook to float rounding. Needs OGC's clone (GN_OGC_SRC)."""
    import e4p_ogc as og

    clone = _ogc_clone(tmp_path)
    if clone is None:
        pytest.skip("GN_OGC_SRC is not set (a local clone of moholo-founder/ogc-3dgs or its URL)")
    vqmod = og.load_vq(clone)
    x, M, _ = _e4q_dup_case()
    X = _ogc_layout(x)
    G = gm.unpack(M.float())
    tr = torch.einsum("nii->n", G) / 16
    for metric, Gm in (("scalar", tr[:, None, None] * torch.eye(16)[None]),
                       ("plain", torch.eye(16).expand_as(G).contiguous())):
        Ca, La = vqmod.gram_kmeans(X, G, 24, metric=metric, iters=15, device="cpu", chunk=400, seed=0, lam=1e-3)
        Cb, Lb = vqmod.gram_kmeans(X, Gm, 24, metric="gram", iters=15, device="cpu", chunk=400, seed=0, lam=1e-3)
        assert torch.equal(La, Lb), metric
        assert float((Ca - Cb).abs().max()) < 1e-4, metric


def test_e5_eval_device_fix_moves_the_ground_truth_only_when_devices_differ():
    """Amendment 17 e.2: the fix replaces ssim, psnr and lpips in compress.py's namespace by calls that move the second
    image to the first's device; with the stand-in's emulated devices: C3DGS's error without it, the value with it,
    nothing moved when the devices already match, and nothing replaced when the fix is off."""
    import importlib.util
    import types

    import e4p_hooks

    fake = os.path.join(HERE, "dryrun", "fake_c3dgs", "utils", "fake_devices.py")
    old = os.environ.get("E3R_FAKE_DEVICES")
    os.environ["E3R_FAKE_DEVICES"] = "1"
    try:
        spec = importlib.util.spec_from_file_location("fake_devices_t", fake)
        fd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fd)
    finally:
        if old is None:
            os.environ.pop("E3R_FAKE_DEVICES")
        else:
            os.environ["E3R_FAKE_DEVICES"] = old

    def ssim(a, b):
        if a.device != b.device:
            raise RuntimeError(fd.MISMATCH)
        return float(((fd.plain(a) - fd.plain(b)) ** 2).mean())

    render = fd.Emu(torch.full((1, 3, 4, 4), 0.3), "cuda")
    gt_cpu = fd.Emu(torch.full((3, 4, 4), 0.1), "cpu")[0:3, :, :].unsqueeze(0)
    gt_gpu = fd.Emu(torch.full((3, 4, 4), 0.1), "cuda")[0:3, :, :].unsqueeze(0)
    with pytest.raises(RuntimeError, match="should be the same"):
        ssim(render, gt_cpu)
    globs = {"ssim": ssim, "psnr": ssim, "lpips": ssim, "render_and_eval": None}
    hooks = types.SimpleNamespace(eval_device_fix=True, rep={})
    e4p_hooks.ForkHooks._patch_eval_device(hooks, globs)
    e4p_hooks.ForkHooks._patch_eval_device(hooks, globs)  # once per namespace
    assert hooks.rep["eval_device_fix"]["names"] == ["ssim", "psnr", "lpips"]
    assert globs["ssim"](render, gt_cpu) == pytest.approx(0.04) and hooks.rep["eval_device_fix"]["moved_calls"] == 1
    assert globs["psnr"](render, gt_gpu) == pytest.approx(0.04) and hooks.rep["eval_device_fix"]["moved_calls"] == 1
    assert hooks.rep["eval_device_fix"]["calls"] == 2
    off = types.SimpleNamespace(eval_device_fix=False, rep={})
    g_off = {"ssim": ssim}
    e4p_hooks.ForkHooks._patch_eval_device(off, g_off)
    assert g_off["ssim"] is ssim and "eval_device_fix" not in off.rep


def test_e5_estimate_matches_amendment_17_g():
    """Amendment 17 g quotes bench/gn/e5_estimate.py; the script's numbers, rounded as quoted, are in its table. Its E5
    lower total is 59,873 s against the amendment's 59,872 (the amendment's sum came from the scratch script's
    rounded constants for the download, runner and GN-pass times)."""
    import re

    import e5_estimate as est

    repo = os.path.dirname(os.path.dirname(HERE))
    a17 = re.sub(r"\s+", " ", open(os.path.join(repo, "kaggle", "PREREG_GN.md"), encoding="utf-8").read())
    a17 = a17[a17.index("## Amendment 17"):]
    r = est.estimate()
    for s, spec in est.SCENES.items():
        lo, hi = r["scenes_s"][s]
        label = "train (E5p)" if s == "train" else s
        assert f"| {label} | {spec[0]:,} | {lo:,.0f}-{hi:,.0f} |" in a17, (s, lo, hi)
    assert f"{r['e5p_h'][0]:.1f}-{r['e5p_h'][1]:.1f} h plus setup" in a17
    assert f"-{r['e5_gpu_s'][1]:,.0f} GPU-seconds ({r['e5_gpu_h'][0]:.1f}-{r['e5_gpu_h'][1]:.1f} GPU-hours)" in a17
    assert abs(r["e5_gpu_s"][0] - 59_872) < 1.5


# ------------------------------------------------------------------------------ Amendment 18: OGC's source chain
def _git(*args, cwd=None):
    import subprocess

    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def _zip_dir(src, zpath, arc):
    """``src`` (with its .git) zipped under ``arc/``, as the dataset's zip is."""
    import zipfile

    os.makedirs(os.path.dirname(zpath), exist_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _dirs, files in os.walk(src):
            for n in files:
                full = os.path.join(dirpath, n)
                z.write(full, os.path.join(arc, os.path.relpath(full, src)))


def _toy_repo(path):
    """A one-commit repository standing in for OGC's (its commit and tree are the pins the chain checks)."""
    os.makedirs(os.path.join(path, "sub"))
    open(os.path.join(path, "vq.py"), "w", newline="\n").write("X = 1\n")
    open(os.path.join(path, "sub", "a.txt"), "w", newline="\n").write("a\n")
    _git("init", "-q", cwd=path)
    _git("add", "-A", cwd=path)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c", cwd=path)
    return _git("rev-parse", "HEAD", cwd=path), _git("cat-file", "-p", "HEAD", cwd=path).splitlines()[0].split()[1]


def test_ogc_source_chain_url_then_dataset_then_derived(tmp_path):
    """Amendment 18 c, on a stand-in repository: a URL that fails (git's output kept), then the dataset's zip (cloned
    out of its .git, verified by HEAD, tree and a clean copy; the file list written), an unpacked copy with its .git,
    an unpacked copy without (its files' tree), a copy at another tree (refused), and nothing verified -> derived."""
    import e4p_ogc as og

    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)
    kw = dict(commit=commit, tree=tree)
    bad_url = str(tmp_path / "no_such_repo")
    r = og.ensure_source(str(tmp_path / "ogc_a"), url=repo, **kw)
    assert r["ogc_source"] == "url" and r["verified"] and r["clone"] and r["attempts"][0]["clean"]
    zroot = tmp_path / "input"
    _zip_dir(repo, str(zroot / "ds" / og.OGC_ZIP), "ogc-3dgs")
    man = str(tmp_path / "ogc_b_manifest.json")
    r = og.ensure_source(str(tmp_path / "ogc_b"), url=bad_url, dataset_root=str(zroot), manifest_path=man, **kw)
    a0, a1 = r["attempts"]
    assert a0["source"] == "url" and not a0["verified"] and "git clone exited" in a0["error"] and a0["steps"][0]["tail"]
    assert r["ogc_source"] == "dataset" and a1["candidate"]["kind"] == "zip" and a1["source_hashes"] == {"head": commit, "tree": tree}
    assert open(os.path.join(r["clone"], "vq.py")).read() == "X = 1\n" and not os.path.exists(str(tmp_path / "ogc_b_dataset"))
    m = json.load(open(man))
    # the clone's files, then the dataset copy's own working files (Amendment 18 note 1)
    assert sorted(f["path"] for f in m["files"]) == ["sub/a.txt", "sub/a.txt", "vq.py", "vq.py"]
    assert r["manifest"]["n_files"] == 4
    # an unpacked copy, with and without its .git
    import shutil

    up = tmp_path / "input2" / "ds" / "ogc-3dgs"
    shutil.copytree(repo, str(up))
    r = og.ensure_source(str(tmp_path / "ogc_c"), url=bad_url, dataset_root=str(tmp_path / "input2"), **kw)
    assert r["ogc_source"] == "dataset" and r["attempts"][1]["candidate"]["kind"] == "dir"
    og._rmtree(str(up / ".git"))
    r = og.ensure_source(str(tmp_path / "ogc_d"), url=bad_url, dataset_root=str(tmp_path / "input2"), **kw)
    assert r["ogc_source"] == "dataset" and r["attempts"][1]["has_git"] is False and r["attempts"][1]["tree"] == tree
    open(str(up / "vq.py"), "w", newline="\n").write("X = 2\n")  # another tree: refused, and nothing else verifies
    r = og.ensure_source(str(tmp_path / "ogc_e"), url=bad_url, dataset_root=str(tmp_path / "input2"), **kw)
    assert r["ogc_source"] == "derived" and r["clone"] is None and not r["verified"] and len(r["attempts"]) == 2
    assert "MISMATCH" in r["attempts"][1]["error"] and not os.path.exists(str(tmp_path / "ogc_e"))
    r = og.ensure_source(str(tmp_path / "ogc_f"), url=bad_url, dataset_root=str(tmp_path / "none"), **kw)
    assert r["ogc_source"] == "derived" and "no " + og.OGC_ZIP in r["attempts"][1]["error"]
    # a URL at another commit is refused too
    r = og.ensure_source(str(tmp_path / "ogc_g"), url=repo, commit="0" * 40, tree=tree)
    assert r["ogc_source"] == "derived" and "MISMATCH" in r["attempts"][0]["error"]
    assert og.under(str(tmp_path / "out" / "x"), (None, str(tmp_path / "out"))) and not og.under(str(tmp_path / "o2"), (str(tmp_path / "out"),))


def test_ogc_source_chain_with_their_copy(tmp_path):
    """Amendment 18 c with OGC's own repository (GN_OGC_SRC, a local clone at the pin): a failing URL, then a zip of the
    copy with its .git (as the private dataset holds it) verifies by HEAD 49ccae72 and tree 9feebced."""
    import e4p_ogc as og

    clone = _ogc_clone(tmp_path)
    if clone is None:
        pytest.skip("GN_OGC_SRC is not set (a local clone of moholo-founder/ogc-3dgs or its URL)")
    _zip_dir(clone, str(tmp_path / "input" / "ds" / og.OGC_ZIP), "ogc-3dgs")
    r = og.ensure_source(str(tmp_path / "ogc_x"), url=str(tmp_path / "no_such"), dataset_root=str(tmp_path / "input"),
                         manifest_path=str(tmp_path / "m.json"))
    assert r["ogc_source"] == "dataset" and r["head"] == og.OGC_COMMIT and r["tree"] == og.OGC_TREE
    assert any(f["path"] == "vq.py" for f in json.load(open(str(tmp_path / "m.json")))["files"])
    r = og.ensure_source(str(tmp_path / "ogc_y"), url=clone)
    assert r["ogc_source"] == "url" and r["attempts"][0]["tree"] == og.OGC_TREE


def test_gram_kmeans_ours_reproduces_their_gram_kmeans(tmp_path):
    """Amendment 18 d, e: ogc_derived.gram_kmeans_ours gives their released gram_kmeans's codebook and labels exactly on
    the CPU, under the three metrics, whole and chunked, with reseeding, and with fewer splats than K (the padding).
    Needs OGC's clone (GN_OGC_SRC)."""
    import e4p_ogc as og
    import ogc_derived as od

    clone = _ogc_clone(tmp_path)
    if clone is None:
        pytest.skip("GN_OGC_SRC is not set (a local clone of moholo-founder/ogc-3dgs or its URL)")
    vqmod = og.load_vq(clone)
    x, M, _ = _e4q_dup_case()
    for metric in od.METRICS:
        for chunk in (x.shape[0], 97):
            C, L, info = od.gram_kmeans_ours(x, M, 24, 1e-3, "cpu", chunk=chunk, metric=metric)
            Co, Lo, _ = og.ogc_codebook(vqmod, x, M, 24, 1e-3, "cpu", chunk=chunk, metric=metric)
            assert torch.equal(C, Co) and torch.equal(L, Lo), (metric, chunk)
            assert sum(info["reseeded_per_iteration"]) > 0 and info["call"]["impl"] == "ogc_derived.gram_kmeans_ours"
    # fewer splats than K: the start padded by repeats (no iteration: their reseeding then asks topk for more splats
    # than exist, in their code as in ours)
    xs, Ms = x[:10], M[:10]
    C, L, _ = od.gram_kmeans_ours(xs, Ms, 16, 1e-3, "cpu", chunk=4, iters=0)
    Co, Lo = vqmod.gram_kmeans(_ogc_layout(xs), gm.unpack(Ms.float()), 16, iters=0, device="cpu", chunk=4, seed=0)
    assert C.shape == (16, 48) and torch.equal(C, Co.permute(0, 2, 1).reshape(16, 48)) and torch.equal(L, Lo.long())


def test_gram_kmeans_ours_modes_and_layout():
    """Without OGC's code: the three modes' matrices, C3DGS's layout in and out, labels in range, the second metric copy
    counted only for "plain" and "scalar", and an unknown mode refused."""
    import ogc_derived as od

    x, M, _, _, _ = _e4q_case(n=120, K=8, seed=3)
    G = gm.unpack(M.float())
    assert torch.equal(od.metric_matrices(G, "gram"), G)
    sc = od.metric_matrices(G, "scalar")
    assert torch.allclose(sc[0], torch.einsum("ii->", G[0]) / 16 * torch.eye(16))
    assert torch.equal(od.metric_matrices(G, "plain")[5], torch.eye(16))
    with pytest.raises(ValueError):
        od.metric_matrices(G, "euclid")
    for metric in od.METRICS:
        C, L, info = od.gram_kmeans_ours(x, M, 8, metric=metric, chunk=50)
        assert C.shape == (8, 48) and L.shape == (120,) and int(L.max()) < 8 and L.dtype == torch.long
        assert (info["host_bytes_metric_copy"] > 0) == (metric != "gram") and len(info["reseeded_per_iteration"]) == 15


def test_e5_ogc_gram_ours_row_and_its_comparisons():
    """Amendment 18 d: ogc_gram_ours is computed beside OGC's rows in every process when they come from their code, not
    when they are ogc_derived's (e); it is not fine-tuned and enters no BD pair or primary. Its comparisons: labels and
    codebooks, per-array bytes, the j = 0 difference; and E5p's ogc_gram against E4q's p0_ogc (report only)."""
    import e5
    import gn_e5p_scene as job

    assert e5.fork_rows("ogc") == ("ogc_plain", "ogc_scalar", "ogc_gram", "ogc_gram_ours")
    assert e5.fork_rows("derived") == e5.OGC_ROWS and e5.ROW_METRIC["ogc_gram_ours"] == "gram"
    with pytest.raises(ValueError):
        e5.fork_rows("theirs")
    p0, p2 = e5.E5P_PROCESSES[0], e5.E5P_PROCESSES[2]
    assert e5.process_rows(p0) == ["c3dgs", "ogc_plain", "ogc_scalar", "ogc_gram", "ogc_gram_ours", "c3dgs_ft", "ogc_gram_ft"]
    assert e5.process_rows(p2, "derived") == ["c3dgs", "ogc_plain", "ogc_scalar", "ogc_gram"]
    assert len(e5.wanted_configs()) == 2 * 7 + 2 * 5 and len(e5.wanted_configs(impl="derived")) == 2 * 6 + 2 * 4
    assert all("ogc_gram_ours" not in p for p in e5.bd_pairs()) and "ogc_gram_ours" not in json.dumps(e5.PRIMARY_PAIRS)
    assert e5.impl_of("url") == e5.impl_of("dataset") == "ogc" and e5.impl_of("derived") == "derived"
    C = torch.arange(12.0).reshape(3, 4)
    c = e5.compare_tables(C, torch.tensor([0, 1, 2, 2]), C + 0.5 * (C > 10), torch.tensor([0, 1, 2, 1]), 3)
    assert c["codebook_max_abs_diff"] == 0.5 and not c["codebook_equal"] and c["n_equal"] == 3 and not c["labels_equal"]
    assert e5.compare_tables(C, torch.tensor([1]), C, torch.tensor([1]), 3)["codebook_equal"]
    ab = e5.array_bytes({"feature_indices": {"compressed_bytes": 10}}, {"feature_indices": {"compressed_bytes": 7},
                                                                         "features": {"compressed_bytes": 3}})
    assert ab["feature_indices"]["ours_minus_ogc"] == 3 and ab["features"]["ours"] is None
    row = {"npz_bytes": "14350149", "PSNR_ii": "21.0", "index_entropy_bits": "", "distinct_indices": "1",
           "codebook_entropy_bits": "1", "codebook_distinct": "1", "n_colour_quantized": "803076"}
    cmp = job.ogc_gram_vs_e4q(row, "train")
    assert cmp["available"] and cmp["values"]["npz_bytes"]["e5p_minus_e4q"] == 0.0
    assert cmp["values"]["n_colour_quantized"]["e4q"] == 803076 and cmp["values"]["index_entropy_bits"]["e5p"] is None
    assert not job.ogc_gram_vs_e4q(None, "train")["available"]
    assert not job.ours_vs_ogc_gram({"ogc_source": "derived"}, {}, None)["available"]


def test_e5_estimate_with_ogc_gram_ours():
    """Amendment 18 d: the runtime estimate with one more OGC-sized row per process (ogc_gram_ours: computed, saved,
    evaluated by C3DGS and decoded like OGC's rows, not fine-tuned); extra_rows 0 is still Amendment 17 g's."""
    import e5_estimate as est

    a, b = est.estimate(0), est.estimate(1)
    assert abs(a["e5_gpu_s"][0] - 59_872) < 1.5 and b["extra_rows"] == 1
    assert [round(x) for x in b["e5p_s"]] == [4832, 5776] and [round(x) for x in b["e5_gpu_s"]] == [66193, 101091]
    assert all(b["scenes_s"][s][i] > a["scenes_s"][s][i] for s in est.SCENES for i in (0, 1))


def test_ogc_source_wrapped_zip_and_preflight(tmp_path):
    """Amendment 18 c on Kaggle's layouts: the uploaded wrapper (a zip holding only the copy's zip, stored) found deep
    under the input root and verified; an unpacked wrapper (the inner zip at <slug>/) found first; the preflight checks
    every source, the URL and each dataset copy, even when the URL verifies, one line each, and leaves no copy behind."""
    import zipfile

    import e4p_ogc as og

    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)
    kw = dict(commit=commit, tree=tree)
    inner = str(tmp_path / og.OGC_ZIP)
    _zip_dir(repo, inner, "ogc-3dgs")
    deep = tmp_path / "input" / "datasets" / "someone" / "e5p-ogc-source-49ccae72"
    deep.mkdir(parents=True)
    with zipfile.ZipFile(str(deep / og.WRAPPED_ZIP), "w", zipfile.ZIP_STORED) as z:
        z.write(inner, og.OGC_ZIP)
    bad = str(tmp_path / "no_such")
    r = og.ensure_source(str(tmp_path / "ogc_w"), url=bad, dataset_root=str(tmp_path / "input"), **kw)
    assert r["ogc_source"] == "dataset" and r["attempts"][1]["candidate"]["kind"] == "wrapped"
    assert [c["kind"] for c in r["dataset_candidates"]] == ["wrapped"] and not os.path.exists(str(tmp_path / "ogc_w_dataset"))
    (tmp_path / "input" / "slug").mkdir()
    import shutil

    shutil.copy2(inner, str(tmp_path / "input" / "slug" / og.OGC_ZIP))
    assert [c["kind"] for c in og.find_dataset(str(tmp_path / "input"))] == ["zip", "wrapped"]
    pf = og.preflight(str(tmp_path / "pf"), url=repo, dataset_root=str(tmp_path / "input"), **kw)
    assert [(x["source"], x["kind"], x["ok"]) for x in pf["sources"]] == [("url", "url", True), ("dataset", "zip", True),
                                                                          ("dataset", "wrapped", True)]
    assert pf["first_ok"] == "url" and len(pf["lines"]) == 4 and all(tree in ln for ln in pf["lines"][:3])
    assert not os.path.exists(str(tmp_path / "pf"))
    pf = og.preflight(str(tmp_path / "pf"), url=bad, dataset_root=str(tmp_path / "none"), **kw)
    assert pf["first_ok"] == "derived" and not any(x["ok"] for x in pf["sources"]) and "FAIL" in pf["lines"][0]
    assert "git clone exited" in pf["sources"][0]["reason"] and "no " + og.OGC_ZIP in pf["sources"][1]["reason"]


def test_ogc_source_unpacked_copy_is_copied_before_git_touches_it(tmp_path, monkeypatch):
    """Amendment 18 note 1: an unpacked copy in the attached dataset (on Kaggle read-only and another user's) is copied
    into the job's scratch directory first, and every git command runs on that copy, never on the attached files (E5p
    attempt 2's preflight: reading HEAD and tree with -c safe.directory=* worked, the local clone failed with "detected
    dubious ownership"). Ownership by another uid cannot be set up without root, so this checks the commands instead:
    none names the attached path. It fails on 27c7731b, which clones straight from the attached copy. The scratch copy
    is removed, the attached copy is untouched, and the copy's own working files are in the bundle guard's list."""
    import shutil

    import e4p_ogc as og

    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)
    up = tmp_path / "input" / "datasets" / "someone" / "slug" / "ogc-3dgs-49ccae72" / "ogc-3dgs"
    shutil.copytree(repo, str(up))
    cmds, real = [], og._run
    monkeypatch.setattr(og, "_run", lambda cmd, **k: (cmds.append(cmd), real(cmd, **k))[1])
    man = str(tmp_path / "m.json")
    r = og.ensure_source(str(tmp_path / "ogc_s"), url=str(tmp_path / "no_such"), dataset_root=str(tmp_path / "input"),
                         manifest_path=man, commit=commit, tree=tree)
    a = r["attempts"][1]
    assert r["ogc_source"] == "dataset" and a["candidate"]["kind"] == "dir" and a["verified"], a.get("error")
    touching = [c for c in cmds if os.path.normpath(str(up)) in os.path.normpath(c) or up.as_posix() in c]
    assert not touching, touching
    assert os.path.normpath(a["root"]).startswith(os.path.normpath(str(tmp_path / "ogc_s_dataset")))
    assert not os.path.exists(str(tmp_path / "ogc_s_dataset")) and os.path.isdir(str(up / ".git"))
    assert a["scratch_files_n"] == 2 and "scratch_files" not in a
    assert len(json.load(open(man))["files"]) == 4  # the clone's two files and the copy's two


def test_ogc_source_records_never_hold_ogcs_file_list(tmp_path):
    """Amendment 18 note 1: the records that are serialized (ensure_source's, into the meta; the preflight's, into
    gn5p_ogc_preflight.json and the meta) hold no file list and none of the copy's file hashes, for an unpacked copy
    and a zip alike; only a count. The manifest, outside the output, holds all four entries."""
    import shutil

    import e4p_ogc as og

    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)
    kw = dict(commit=commit, tree=tree)
    hashes = {h for f in og._file_hashes(repo) for h in (f["sha1"], f["git_blob"])}
    for layout in ("dir", "zip"):
        root = tmp_path / f"input_{layout}"
        if layout == "dir":
            shutil.copytree(repo, str(root / "slug" / "ogc-3dgs-49ccae72" / "ogc-3dgs"))
        else:
            _zip_dir(repo, str(root / "slug" / og.OGC_ZIP), "ogc-3dgs")
        man = str(tmp_path / f"m_{layout}.json")
        r = og.ensure_source(str(tmp_path / f"ogc_{layout}"), url=str(tmp_path / "no_such"), dataset_root=str(root),
                             manifest_path=man, **kw)
        pf = og.preflight(str(tmp_path / f"pf_{layout}"), url=str(tmp_path / "no_such"), dataset_root=str(root), **kw)
        assert r["ogc_source"] == "dataset" and pf["first_ok"] == "dataset", (layout, r["attempts"], pf["lines"])
        for rec in (r, pf):
            text = json.dumps(rec)
            assert '"scratch_files"' not in text, layout
            assert not [h for h in hashes if h in text], layout
        assert r["attempts"][1]["scratch_files_n"] == 2 and len(json.load(open(man))["files"]) == 4


def test_ogc_source_failed_dataset_copy_leaves_no_file_list(tmp_path):
    """Amendment 18 note 1, the failure path: an unpacked copy and, separately, a zip whose tree is not the pin (the
    stand-in repository with one more commit), and a URL that fails, so the chain ends at derived. Neither the chain's
    record nor the preflight's holds a file list or any of the copy's hashes; the failed attempt keeps only the count."""
    import shutil

    import e4p_ogc as og

    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)
    other = str(tmp_path / "other")
    shutil.copytree(repo, other)
    open(os.path.join(other, "extra.py"), "w", newline="\n").write("Y = 2\n")
    _git("add", "-A", cwd=other)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "more", cwd=other)
    hashes = {h for f in og._file_hashes(other) for h in (f["sha1"], f["git_blob"])}
    kw = dict(commit=commit, tree=tree)
    for layout in ("dir", "zip"):
        root = tmp_path / f"input_{layout}"
        if layout == "dir":
            shutil.copytree(other, str(root / "slug" / "ogc-3dgs-49ccae72" / "ogc-3dgs"))
        else:
            _zip_dir(other, str(root / "slug" / og.OGC_ZIP), "ogc-3dgs")
        r = og.ensure_source(str(tmp_path / f"ogc_{layout}"), url=str(tmp_path / "no_such"), dataset_root=str(root),
                             manifest_path=str(tmp_path / f"m_{layout}.json"), **kw)
        pf = og.preflight(str(tmp_path / f"pf_{layout}"), url=str(tmp_path / "no_such"), dataset_root=str(root), **kw)
        assert r["ogc_source"] == "derived" and pf["first_ok"] == "derived", (layout, r["attempts"])
        failed = r["attempts"][1]
        assert failed["source"] == "dataset" and not failed["verified"] and "MISMATCH" in failed["error"]
        assert failed["scratch_files_n"] == 3 and not os.path.exists(str(tmp_path / f"m_{layout}.json"))
        for rec in (r, pf):
            text = json.dumps(rec)
            assert '"scratch_files"' not in text, layout
            assert not [h for h in hashes if h in text], layout


def test_bundle_guard_with_the_copy_files_and_empty_files(tmp_path):
    """Amendment 18 note 1 with 7d2b3618: the manifest holds the clone's files and the dataset copy's own (CRLF)
    working files, an empty one among them. The notebook's guard (its config cell's ogc_matches, run from the built
    notebook) passes an empty file of ours, and refuses a non-empty OGC file in both its LF and its CRLF form."""
    import shutil

    import e4p_ogc as og

    repo = str(tmp_path / "repo")
    os.makedirs(os.path.join(repo, "tests"))
    open(os.path.join(repo, "vq.py"), "w", newline="\n").write("X = 1\nY = 2\n")
    open(os.path.join(repo, "tests", "__init__.py"), "w").close()
    crlf = str(tmp_path / "copy")  # the dataset copy as written on Windows
    os.makedirs(os.path.join(crlf, "tests"))
    open(os.path.join(crlf, "vq.py"), "w", newline="\r\n").write("X = 1\nY = 2\n")
    open(os.path.join(crlf, "tests", "__init__.py"), "w").close()
    ogc_root = tmp_path / "tmp"
    ogc_root.mkdir()
    og.write_manifest(str(ogc_root / "ogc_train_manifest.json"), repo, og._file_hashes(crlf))
    nb = json.load(open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "gn_e5p_bench.ipynb")))
    cfg = next(c["source"] for c in nb["cells"] if c["cell_type"] == "code" and "def write_bundle" in c["source"])
    for target in ('WORK = "/kaggle/working"', 'OGC_ROOT = "/tmp"', 'GN_CACHE = "/tmp/gn5p_cache"'):
        assert target in cfg, f"the config cell no longer has {target!r}: the test would run against real paths"
    ns = {}
    exec(cfg.replace('WORK = "/kaggle/working"', f"WORK = {str(tmp_path / 'work')!r}")
         .replace('OGC_ROOT = "/tmp"', f"OGC_ROOT = {str(ogc_root)!r}")
         .replace('GN_CACHE = "/tmp/gn5p_cache"', f"GN_CACHE = {str(tmp_path / 'cache')!r}"), ns)
    out = tmp_path / "work" / "gn5p"
    empty = out / "gn5p_empty.json"
    empty.write_bytes(b"")
    lf, cr = out / "gn5p_lf.json", out / "gn5p_crlf.json"
    shutil.copy2(os.path.join(repo, "vq.py"), str(lf))
    shutil.copy2(os.path.join(crlf, "vq.py"), str(cr))
    assert open(str(cr), "rb").read() != open(str(lf), "rb").read()
    assert ns["ogc_matches"]([str(empty)]) == []
    bad = dict(ns["ogc_matches"]([str(lf), str(cr), str(empty)]))
    assert set(bad) == {str(lf), str(cr)} and all("content" in v for v in bad.values()), bad


def test_ogc_source_url_mode_matches_27c7731b(tmp_path):
    """Amendment 18 note 1 changes nothing on the URL path: with a URL that verifies (and an attached copy that is
    listed, not tried), ensure_source returns the same keys and values (ogc_source, clone, verified, head, tree,
    manifest, dataset_candidates, the attempt's outcome, and the git commands but the tree read, which no longer prints
    the commit object) and writes the same manifest as the code at 27c7731b, loaded from git (E5p attempt 2 ran with
    it)."""
    import importlib.util
    import shutil
    import subprocess

    import e4p_ogc as og

    src = subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(HERE)), "show", "27c7731b:kaggle/e4p_ogc.py"],
                         check=True, capture_output=True).stdout
    path = tmp_path / "e4p_ogc_27c7731b.py"
    path.write_bytes(src)
    spec = importlib.util.spec_from_file_location("e4p_ogc_27c7731b", str(path))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)
    root = tmp_path / "input"
    shutil.copytree(repo, str(root / "slug" / "ogc-3dgs-49ccae72" / "ogc-3dgs"))
    out = {}
    for name, mod in (("27c7731b", old), ("draft", og)):
        man = str(tmp_path / f"m_{name}.json")
        r = mod.ensure_source(str(tmp_path / "ogc_u"), url=repo, dataset_root=str(root), manifest_path=man,
                              commit=commit, tree=tree)
        out[name] = (r, json.load(open(man)))
    (ro, mo), (rn, mn) = out["27c7731b"], out["draft"]
    assert ro["ogc_source"] == "url" and ro["verified"] and ro["manifest"]["n_files"] == 2
    assert set(ro) == set(rn), set(ro) ^ set(rn)
    for k in ("ogc_source", "clone", "verified", "ok", "head", "tree", "dataset_candidates", "commit_pinned",
              "tree_pinned", "dest", "licence"):
        assert ro[k] == rn[k], k
    assert ro["manifest"]["n_files"] == rn["manifest"]["n_files"] and mo == mn
    assert len(ro["attempts"]) == len(rn["attempts"]) == 1
    ao, an = ro["attempts"][0], rn["attempts"][0]
    assert set(ao) == set(an), set(ao) ^ set(an)
    assert all(ao[k] == an[k] for k in ("source", "url", "dest", "verified", "head", "tree", "clean"))
    # the one intended difference (3b): the tree is read with "rev-parse HEAD:", not "cat-file -p HEAD"
    co, cn = [s["cmd"] for s in ao["steps"]], [s["cmd"] for s in an["steps"]]
    assert len(co) == len(cn) and [i for i, (x, y) in enumerate(zip(co, cn)) if x != y] == [3], (co, cn)
    assert co[3].endswith("cat-file -p HEAD") and cn[3].endswith("rev-parse HEAD:")


def test_ogc_source_records_hold_no_commit_metadata(tmp_path):
    """The serialized records (ensure_source's, into the meta; the preflight's) hold HEAD and the tree id only: no
    "author " or "committer " line and no e-mail address from the commit object, for the URL, an unpacked copy and a
    zip, verified or refused (repo_hashes reads ``rev-parse HEAD:``, never ``cat-file -p HEAD``)."""
    import re
    import shutil

    import e4p_ogc as og

    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)  # committed as "t <t@t>"
    kw = dict(commit=commit, tree=tree)
    email = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)*")
    inputs = {}
    inputs["dir"] = tmp_path / "input_dir"
    shutil.copytree(repo, str(inputs["dir"] / "slug" / "ogc-3dgs-49ccae72" / "ogc-3dgs"))
    inputs["zip"] = tmp_path / "input_zip"
    _zip_dir(repo, str(inputs["zip"] / "slug" / og.OGC_ZIP), "ogc-3dgs")
    recs = [og.ensure_source(str(tmp_path / "ogc_url"), url=repo, **kw)]
    for name, root in inputs.items():
        recs.append(og.ensure_source(str(tmp_path / f"ogc_{name}"), url=str(tmp_path / "no_such"),
                                     dataset_root=str(root), **kw))
        recs.append(og.ensure_source(str(tmp_path / f"ogc_{name}_bad"), url=str(tmp_path / "no_such"),
                                     dataset_root=str(root), commit=commit, tree="0" * 40))
        recs.append(og.preflight(str(tmp_path / f"pf_{name}"), url=repo, dataset_root=str(root), **kw))
    assert [r.get("ogc_source", r.get("first_ok")) for r in recs] == ["url", "dataset", "derived", "url", "dataset",
                                                                       "derived", "url"]
    for r in recs:
        text = json.dumps(r)
        assert tree in text  # the tree id is recorded
        assert "author " not in text and "committer " not in text, text[:300]
        assert not email.search(text), email.search(text).group(0)


def test_ft_rows_record_their_quantizer_and_codebook(tmp_path, monkeypatch):
    """Amendment 18 note 2 (report only): every fine-tuned row records, right before its save, the colour quantizer the
    save uses (qa_at_save, equal to the scale and zero point written into its .npz), the trained codebook's range
    against that grid with the values outside it (table_range), and its int8 values at -128 or 127 and distinct int8
    codewords (codebook_int8)."""
    hooks, rep = _fork_in_process(tmp_path, monkeypatch)
    rows = rep["fork"]["rows"]
    ft = [r for r in rows if r.endswith("_ft")]
    assert ft and all(rows[r]["status"] == "ok" for r in ft), {r: rows[r].get("status") for r in ft}
    for name in ft:
        r = rows[name]
        assert set(r["qa_at_save"]) == {"dc_scale", "dc_zero_point", "rest_scale", "rest_zero_point"}
        assert "qa_changed_by_record" not in r
        K = r["codebook_int8"]["K"]
        with np.load(r["npz"]) as z:
            assert float(z["features_rest_scale"].reshape(-1)[0]) == pytest.approx(r["qa_at_save"]["rest_scale"])
            assert int(z["features_rest_zero_point"].reshape(-1)[0]) == r["qa_at_save"]["rest_zero_point"]
            # the ground truth: the int8 codebook actually written (the table's first K rows of each colour array)
            dc = z["features_dc"][:K].reshape(K, -1).astype(np.int64)
            rest = z["features_rest"][:K].reshape(K, -1).astype(np.int64)
        for part, a in (("dc", dc), ("rest", rest)):
            assert r["codebook_int8"]["at_limits"][part]["n_at_limits"] == int(((a == -128) | (a == 127)).sum()), part
            assert r["codebook_int8"]["at_limits"][part]["n_values"] == a.size, part
        assert r["codebook_int8"]["distinct_codewords"] == len({tuple(x) for x in np.concatenate([dc, rest], 1)})
        for part in ("dc", "rest"):
            tr = r["table_range"][part]
            assert tr["n_values"] > 0 and 0 <= tr["n_outside_grid"] <= tr["n_values"]
            assert tr["scale"] == pytest.approx(r["qa_at_save"][f"{part}_scale"])
            lim = r["codebook_int8"]["at_limits"][part]
            assert lim["n_values"] == tr["n_values"] and 0.0 <= lim["fraction_at_limits"] <= 1.0
        cb = r["codebook_int8"]
        assert 1 <= cb["distinct_codewords"] <= cb["K"] == 16


def test_ft_codebook_record_counts_values_at_the_int8_limits():
    """ft_codebook_record on a hand-made table: the values at -128 or 127 after C3DGS's int8 quantization, per part,
    and the distinct int8 codewords; nothing written to the model."""
    import types

    import e3r
    import e4p_hooks

    g = types.SimpleNamespace(
        features_dc_qa=torch.ao.quantization.FakeQuantize(dtype=torch.qint8),
        features_rest_qa=torch.ao.quantization.FakeQuantize(dtype=torch.qint8))
    g.features_dc_qa.scale.fill_(0.1)
    g.features_rest_qa.scale.fill_(0.01)
    dc = torch.zeros(5, 1, 3)
    rest = torch.zeros(5, 15, 3)
    dc[0, 0, 0] = 100.0   # far above the DC grid (127 * 0.1): clamped to 127
    rest[1, 0, 0] = -5.0  # far below the AC grid (-128 * 0.01): clamped to -128
    rest[2, 0, 0] = 0.05  # code 5: rows 0-3 all differ
    g._features_dc, g._features_rest = dc, rest
    before = (dc.clone(), rest.clone())
    r = e4p_hooks.ft_codebook_record(g, 4, e3r.C3DGSQuantizer)  # the first 4 rows are the codebook
    assert r["codebook_int8"]["at_limits"]["dc"] == {"n_at_limits": 1, "n_values": 12, "fraction_at_limits": 1 / 12}
    assert r["codebook_int8"]["at_limits"]["rest"]["n_at_limits"] == 1 and r["codebook_int8"]["at_limits"]["rest"]["n_values"] == 180
    assert r["table_range"]["dc"]["n_outside_grid"] == 1 and r["table_range"]["rest"]["n_outside_grid"] == 1
    assert r["codebook_int8"]["distinct_codewords"] == 4 and r["codebook_int8"]["K"] == 4
    assert torch.equal(g._features_dc, before[0]) and torch.equal(g._features_rest, before[1])


def test_ft_codebook_record_never_calls_the_quantizers():
    """Amendment 18 note 2: the record reads the colour quantizers' buffers and the raw table only. With real
    FakeQuantize modules, whose observer moves when one is called (shown first), the full state (scale, zero point,
    observer min and max) is unchanged by ft_codebook_record."""
    import types

    import e3r
    import e4p_hooks

    def model():
        g = types.SimpleNamespace(
            features_dc_qa=torch.ao.quantization.FakeQuantize(dtype=torch.qint8),
            features_rest_qa=torch.ao.quantization.FakeQuantize(dtype=torch.qint8))
        g._features_dc = torch.randn(6, 1, 3)
        g._features_rest = torch.randn(6, 15, 3) * 0.1
        g.features_dc_qa(g._features_dc)  # observed once, as after rendering
        g.features_rest_qa(g._features_rest)
        return g

    g = model()
    s0 = e4p_hooks.qa_snapshot(g)
    g.features_rest_qa(g._features_rest * 50)  # a call moves the observer and the scale
    assert set(e4p_hooks.qa_changed(s0, e4p_hooks.qa_snapshot(g))) >= {"features_rest_qa.scale", "features_rest_qa.max_val"}
    g = model()
    s0 = e4p_hooks.qa_snapshot(g)
    e4p_hooks.ft_codebook_record(g, 4, e3r.C3DGSQuantizer)
    assert e4p_hooks.qa_changed(s0, e4p_hooks.qa_snapshot(g)) == {}


def test_ft_branch_refuses_a_record_that_moves_the_quantizers(tmp_path, monkeypatch):
    """Amendment 18 note 2: if the record ever called a colour quantizer (here a record that does), the fine-tuning
    branch records what moved and raises, so the fine-tuned row fails with the reason and nothing wrong is saved."""
    import e4p_hooks

    real = e4p_hooks.ft_codebook_record

    def calling(g, K, q):
        g.features_rest_qa(g._features_rest * 50)  # what the record must never do
        return real(g, K, q)

    monkeypatch.setattr(e4p_hooks, "ft_codebook_record", calling)
    hooks, rep = _fork_in_process(tmp_path, monkeypatch)
    rows = rep["fork"]["rows"]
    ft = [r for r in rows if r.endswith("_ft")]
    assert ft and all(rows[r].get("status") == "failed" for r in ft), {r: rows[r].get("status") for r in ft}
    assert all("features_rest_qa" in "".join(rows[r]["qa_changed_by_record"]) for r in ft)
    assert all("changed the colour quantizers" in rows[r].get("error", "") for r in ft), {r: rows[r].get("error") for r in ft}


# ------------------------------------------------------------------------------ E5s: OGC's source preflight alone
def test_e5s_bundle_holds_no_ogc_file_and_no_commit_header(tmp_path, monkeypatch):
    """E5s (kaggle/gn_e5s_preflight.ipynb, run from the built notebook): on a stand-in repository whose commit has an
    author and a committer, with the URL and an unpacked read-only dataset copy both verifying, the bundle holds
    gn5s_env.json and gn5s_ogc_preflight.json only: no file whose name or hashes are one of the stand-in's files, no
    author or committer line, no file list; the manifest lies outside the output. The guard refuses a planted copy of
    their file and a planted committer line. Without manifest_path the preflight's record is unchanged. The committed
    notebook equals the builder's output."""
    import hashlib
    import re
    import shutil
    import stat
    import zipfile

    import e4p_ogc as og

    kaggle = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    sys.path.insert(0, kaggle)
    import build_gn_e5s_preflight as b5s

    built = str(tmp_path / "built.ipynb")
    b5s.build(built)
    assert open(built, "rb").read() == open(os.path.join(kaggle, "gn_e5s_preflight.ipynb"), "rb").read()
    repo = str(tmp_path / "repo")
    commit, tree = _toy_repo(repo)
    assert re.search(r"^(author|committer) t <t@t>", _git("cat-file", "-p", "HEAD", cwd=repo), re.M)
    monkeypatch.setattr(og, "OGC_URL", repo)
    monkeypatch.setattr(og, "OGC_COMMIT", commit)
    monkeypatch.setattr(og, "OGC_TREE", tree)
    inp = tmp_path / "input"
    copy = str(inp / "datasets" / "u" / "e5p-ogc-source-49ccae72" / "ogc-3dgs-49ccae72" / "ogc-3dgs")
    shutil.copytree(repo, copy)
    for dirpath, _dirs, files in os.walk(str(inp)):
        for n in files:
            os.chmod(os.path.join(dirpath, n), stat.S_IREAD)
    nb = json.load(open(built))
    cfg, pre, bun = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for target in ('WORK = "/kaggle/working"', 'OGC_ROOT = "/tmp"', 'INPUT_ROOT = "/kaggle/input"', 'SRC_DIR = "/tmp/gsplat"'):
        assert target in cfg, f"the config cell no longer has {target!r}: the test would run against real paths"
    ns = {}
    exec(cfg.replace('WORK = "/kaggle/working"', f"WORK = {str(tmp_path / 'work')!r}")
         .replace('OGC_ROOT = "/tmp"', f"OGC_ROOT = {str(tmp_path / 'tmp')!r}")
         .replace('INPUT_ROOT = "/kaggle/input"', f"INPUT_ROOT = {str(inp)!r}")
         .replace('SRC_DIR = "/tmp/gsplat"', f"SRC_DIR = {os.path.dirname(kaggle)!r}"), ns)
    exec(pre, ns)
    exec(bun, ns)
    pf = ns["PREFLIGHT"]
    assert [(r["source"], r["ok"]) for r in pf["sources"]] == [("url", True), ("dataset", True)], pf["lines"]
    man = json.load(open(ns["MANIFEST"]))
    assert not og.under(ns["MANIFEST"], [ns["WORK"]]) and pf["manifest"]["n_files"] == len(man["files"]) == 3 * 2
    names = {f["path"] for f in man["files"]} | {os.path.basename(f["path"]) for f in man["files"]}
    hashes = {f["sha1"] for f in man["files"]} | {f["git_blob"] for f in man["files"]}
    assert {"vq.py", "sub/a.txt"} <= names
    with zipfile.ZipFile(ns["BUNDLE"]) as z:
        assert sorted(z.namelist()) == ["gn5s/gn5s_env.json", "gn5s/gn5s_ogc_preflight.json"]
        for n in z.namelist():
            data = z.read(n)
            assert os.path.basename(n) not in names
            assert hashlib.sha1(data).hexdigest() not in hashes
            assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() not in hashes
            assert not re.search(rb"(author|committer) ", data), n
            assert b"t@t" not in data and b"scratch_files\"" not in data, n
    assert json.load(open(ns["ENV_FILE"]))["git_version"].startswith("git version")
    out = ns["GN5S_OUT"]
    planted = os.path.join(out, "gn5s_planted.json")
    shutil.copyfile(os.path.join(repo, "vq.py"), planted)
    with pytest.raises(RuntimeError, match="content is one of OGC's files"):
        ns["write_bundle"](out, ns["BUNDLE"])
    assert not os.path.exists(ns["BUNDLE"])
    with open(planted, "w") as f:
        json.dump({"tail": ["committer t <t@t> 1 +0000"]}, f)
    with pytest.raises(RuntimeError, match="author or committer"):
        ns["write_bundle"](out, ns["BUNDLE"])
    os.remove(planted)
    plain = og.preflight(str(tmp_path / "tmp" / "ogc_plain"), repo, dataset_root=str(inp))
    assert "manifest" not in plain and set(plain) == {"commit_pinned", "tree_pinned", "dataset_root", "candidates",
                                                       "sources", "first_ok", "lines", "time_s"}


# ------------------------------------------------------------------------------ Amendment 17 Note 1: E5's feasibility
def test_e5_feasibility_reproduces_note_i_where_the_inputs_are_unchanged():
    """Amendment 15 note i's sensitivity columns (kaggle/gn_e4_note_i/feas7.json) at note i's sizes, for all seven
    scenes: the splat counts, sizes, views, images and both ends on either device, exactly. Only the colour term
    changed (OGC's chunk at 25,000 alone, 17 e.3)."""
    import e5_feasibility as ef

    note_i = {r["scene"]: r for r in json.load(open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle",
                                                                 "gn_e4_note_i", "feas7.json")))["rows"]}
    f = ef.feasibility()
    assert [r["scene"] for r in f["rows"]] == list(note_i) == ef.SCENES
    assert ef.OGC_25K == 1_674_567_168 and f["t4"] == 15.64e9 and f["reserve"] == 1.14
    for r in f["rows"]:
        k, ni = r["cases"][0], note_i[r["scene"]]
        assert (r["n"], k["W"], k["H"], k["views"]) == (ni["n"], ni["W"], ni["H"], ni["n_images"])
        for key in ("images", "cuda_lo", "cuda_hi", "cpu_lo", "cpu_hi"):
            assert abs(k["gpu"][key] / 1e9 - ni[key]) < 1e-9, (r["scene"], key)
        for dev in ("cuda", "cpu"):
            assert k["gpu"][f"{dev}_colour"] == k["gpu"][f"{dev}_hi"] + ef.OGC_25K
        assert k["gpu"]["cuda_colour_reserved"] < ni["cuda_colour_reserved"] * 1e9  # 1.67 GB replaces 1.76 GB
    assert [r["start_device"] for r in f["rows"]] == ["cuda"] * 5 + ["cpu", "cuda"]
    assert all(r["feasible"] for r in f["rows"])


def test_e5_feasibility_measured_constants_match_the_bundles():
    """Every measured peak the model quotes equals the committed E5p attempt-2 and E4q bundles."""
    import csv
    import re

    import e5_feasibility as ef

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    for const, d, scene in ((ef.E5P, os.path.join(kg, "gn_e5p", "attempt2", "gn5p"), "train"),
                            (ef.E4Q_TREEHILL, os.path.join(kg, "gn_e4q", "gn4q"), "treehill")):
        pre = "gn5p" if scene == "train" else "gn4q"
        rows = [r for r in csv.DictReader(open(os.path.join(d, f"{pre}_results_{scene}.csv"), newline=""))
                if r["process_peak_allocated"]]
        meta_text = open(os.path.join(d, f"{pre}_meta_{scene}.json")).read()
        meta = json.loads(meta_text)
        assert meta["n_splats"] == const["n"] and meta["session_ram"]["total_bytes"] == ef.SESSION_RAM
        assert {r["resolution_ii"] for r in rows} == {f"[[{const['W']}, {const['H']}]]"}
        for dev in const["process_alloc"]:
            on = [r for r in rows if r["data_device"] == dev]
            ogc = [r for r in on if "_ogc" in r["config"] and not r["config"].endswith(("_ft", "_lamcv"))]
            assert const["process_alloc"][dev] == max(int(r["process_peak_allocated"]) for r in on)
            assert const["process_reserved"][dev] == max(int(r["process_peak_reserved"]) for r in on)
            assert const["c3dgs_rss_peak"][dev] == max(int(r["process_rss_peak"]) for r in on)
            got = [int(r["row_cuda_peak_allocated"]) for r in ogc]
            assert const["ogc_row_alloc"][dev] == (min(got), max(got))
            if scene == "train" and dev == "cuda":
                assert const["ogc_row_rss_start_cuda"] == max(int(r["row_rss_start_bytes"]) for r in ogc)
        steps = meta["steps"]
        c3 = [s for s in steps if re.match(r"c3dgs_j", s["name"])]
        assert const["job_rss_at_c3dgs_start"] == max(s["host_rss"]["rss_start_bytes"] for s in steps
                                                      if s["name"].startswith("c3dgs_"))
        for dev, peak in const["step_rss_peak"].items():
            dd = "cpu" if scene == "treehill" else dev
            assert peak == max(s["host_rss"]["rss_peak_bytes"] for s in c3
                               if (scene == "treehill" or ("_p1_" in s["name"]) == (dd == "cpu")))
        assert const["copy_bytes_max"] == max(int(x) for x in re.findall(r'"host_bytes": (\d+)', meta_text))
        for name, (alloc, res, rss) in const["job_steps"].items():
            s = next(s for s in steps if s["name"] == name)
            assert (s["cuda_peak"]["allocated"], s["cuda_peak"]["reserved"], s["host_rss"]["rss_peak_bytes"]) == (alloc, res, rss)
        # the job's own steps: each step's peak and the runner held before it (the trivial step preceding it)
        def held_before(i):  # the runner held: the last trivial step before step i
            return next(steps[j]["cuda_peak"]["allocated"] for j in range(i - 1, -1, -1)
                        if steps[j]["name"] in ("protocol_ii_views", "note_ii_geometry"))

        for step, by in ef.JOB_STEPS.items():
            peak, held = by[scene]
            if step == "build_runner":
                assert peak == next(s for s in steps if s["name"] == "build_runner")["cuda_peak"]["allocated"]
                continue
            got = [(s["cuda_peak"]["allocated"], held_before(i)) for i, s in enumerate(steps)
                   if s["name"] == step or (step in ("eval_ii", "fidelity") and s["name"].startswith(step + "_j"))]
            assert (peak, held) == max(got), (step, max(got))
        assert ef.RESIDENT[scene] == max(s["cuda_peak"]["allocated"] for s in steps if s["name"].startswith("npz_stats_"))
        nq = {r["config"].split("_")[0]: int(r["n_colour_quantized"]) for r in rows if r["config"].endswith("_c3dgs")}
        assert const["nq"]["j0"] == nq["p0"] == nq["p1"]
        if scene == "train":
            assert (const["nq"]["j-1"], const["nq"]["j+1"]) == (nq["j-1"], nq["j+1"])
            # ogc_gram_ours adds time, not peak: its row peak is at or below ogc_gram's in every process
            by = {r["config"]: int(r["row_cuda_peak_allocated"]) for r in rows}
            for p in ("p0", "p1", "j-1_p0", "j+1_p0"):
                assert by[f"{p}_ogc_gram_ours"] <= by[f"{p}_ogc_gram"]


def test_e5_feasibility_calibration_rows():
    """The model on E5p's train and E4q's treehill: the GPU model is above every measured process peak (no GPU
    margin); the host model is below every measured step peak, and the largest gap (train, images on the CPU,
    11.92%) is the stated host margin."""
    import e5_feasibility as ef

    cal = ef.calibration()
    tg, th = cal["train_gpu"], cal["treehill_gpu"]
    assert tg["model_cuda"] == 6_225_315_328 and tg["model_cpu"] == 4_296_146_128
    assert round(th["model_cpu"]) == 11_312_233_198
    assert tg["sensitivity_cuda"][1] == 4_550_748_160  # E3q's tie
    assert tg["sensitivity_hi_gap_cuda"] == 370_297_856
    assert not cal["gpu_under_predicted"]
    assert th["sensitivity_cpu"][0] < th["measured_process"]["cpu"] < th["sensitivity_cpu"][1]
    got = [(r["case"], round(r["model"]), r["measured"]) for r in cal["host"]]
    assert got == [("train, images on the CPU (j = 0, p1)", 9_114_323_248, 10_201_067_520),
                   ("train, images on the GPU (j = +1)", 7_339_931_648, 7_921_479_680),
                   ("treehill, images on the CPU (E4q p0)", 16_591_206_869, 18_432_110_592)]
    assert all(r["gap"] > 0 for r in cal["host"])
    assert abs(cal["host_margin"] - (10_201_067_520 / 9_114_323_248 - 1)) < 1e-12


def test_e5_feasibility_job_steps_and_the_contingency_size():
    """The job's own steps: each increment's per-splat and per-pixel parts give train's and treehill's measured
    increments back; the coverage's increment is the same on both scenes (its chunking); the runner's model is within
    0.3% of both builds; no step on any scene is flagged at x 1.14. The four indoor scenes carry a second, contingency
    size (INRIA's -r -1 cap) with its own GPU peaks, start device and host peaks."""
    import e5_feasibility as ef

    for step in ef.JOB_STEPS:
        f = ef.step_fit(step)
        for scene, c in (("train", ef.E5P), ("treehill", ef.E4Q_TREEHILL)):
            peak, held = ef.JOB_STEPS[step][scene]
            if f["kind"] == "splats+pixels":
                assert abs(f["per_splat"] * c["n"] + f["per_pixel"] * c["W"] * c["H"] - (peak - held)) < 1e-3
                assert f["per_splat"] >= 0 and f["per_pixel"] >= 0
            elif f["kind"] == "runner":
                assert abs(f["per_splat"] * c["n"] + f["fixed"] - peak) / peak < 0.003
            else:
                assert abs((peak - held) - f["increment"]) / f["increment"] < 1e-4
    f = ef.feasibility()
    assert f["job_flags"] == []
    for r in f["rows"]:
        want = 2 if r["scene"] in ("bonsai", "counter", "kitchen", "room") else 1
        assert len(r["cases"]) == want, r["scene"]
        for k in r["cases"]:
            assert set(k["job_gpu"]) == set(ef.JOB_STEPS)
            assert all(v["reserved"] < ef.T4 for v in k["job_gpu"].values())
            assert set(k["host"]) == {"cuda", "cpu"} and k["host_cpu"] >= k["host_at_start"]
        if want == 2:
            small, big = r["cases"]
            assert big["pixels"] > small["pixels"] and big["W"] == 1600 and big["H"] in (1066, 1067)
            assert big["gpu"]["cuda_colour_reserved"] > small["gpu"]["cuda_colour_reserved"]
            assert r["covered_max_pixels"] == big["pixels"]


# ------------------------------------------------------------------------------ E5's build: the seven scenes, Deep Blending
def _kaggle_path():
    k = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    if k not in sys.path:
        sys.path.insert(0, k)
    return k


def test_e5_scenes_constants_match_note_i_and_note_1():
    """kaggle/e5_scenes.py against Amendment 15 note i's header read (21 pins, 7 splat counts, Deep Blending's cameras),
    Amendment 17 Note 1 (start devices, covered pixels and views, via bench/gn/e5_feasibility.py) and the benchmark
    scripts' data factors (Note 2 C4: 1 for Deep Blending)."""
    k = _kaggle_path()
    import e3p_inria as ei
    import e5_feasibility as ef
    import e5_scenes as es
    import tilequant_run5_analysis as r5a

    hr = json.load(open(os.path.join(k, "gn_e4_note_i", "header_read.json")))
    assert set(es.SCENES) == set(hr["pins"]) == set(es.INRIA_PINS) == set(es.DATASET) == set(es.DATA_FACTOR)
    assert hr["archive_bytes"] == ei.ARCHIVE_BYTES and hr["directory_matches_e3p_pins"]
    for s, kinds in es.INRIA_PINS.items():
        for kind in ("ply", "cameras", "cfg_args"):
            want = {key: v for key, v in hr["pins"][s][kind].items()}
            want["crc32"] = int(want["crc32"], 16)
            assert kinds[kind] == want, (s, kind)
        assert set(kinds) == set(ei.FILE_NAMES)
    f = ef.feasibility()
    for r in f["rows"]:
        s = r["scene"]
        assert es.N_SPLATS[s] == r["n"]
        assert es.START_DEVICE[s] == r["start_device"]
        assert es.COVERED[s] == (r["covered_max_pixels"], r["covered_views"])
    assert es.START_DEVICE["drjohnson"] == "cpu" and sum(v == "cuda" for v in es.START_DEVICE.values()) == 6
    for ds, script in es.BENCHMARK_SH.items():
        p = r5a.parse_benchmark_sh(open(os.path.join(os.path.dirname(k), "examples", "benchmarks", "compression",
                                                      script)).read())
        for s in es.SCENES:
            if es.DATASET[s] == ds:
                assert es.DATA_FACTOR[s] == p["data_factors"][s]
    for s, m in es.DB_META.items():
        d = hr["deep_blending"][s]
        assert es.DATASET[s] == "db" and es.DATA_FACTOR[s] == 1
        assert (m["width"], m["height"], m["n_cameras"]) == (d["max_w"], d["max_h"], d["n_cameras"])
        assert es.COVERED[s] == (m["width"] * m["height"], m["n_cameras"])
        assert es.N_SPLATS[s] == d["ply_header"]["n_vertex"]
    assert es.RERUN_NOTES == {}


def test_e5_cfg_check_drops_only_on_sh_degree():
    """Note 2 C3: sh_degree != 3 drops the scene; eval and white_background are recorded, eval = False flagged."""
    _kaggle_path()
    import e5_scenes as es

    ok = es.cfg_check(dict(eval=True, images="images_2", resolution=1, sh_degree=3, white_background=False))
    assert ok["drop_reason"] is None and ok["flags"] == []
    assert "sh_degree 2" in es.cfg_check(dict(eval=True, sh_degree=2))["drop_reason"]
    no_eval = es.cfg_check(dict(eval=False, sh_degree=3, white_background=True))
    assert no_eval["drop_reason"] is None and no_eval["white_background"] is True
    assert len(no_eval["flags"]) == 1 and "seen in training" in no_eval["flags"][0]


def test_e5_loaded_size_check_against_note_1(tmp_path):
    """17 d with Notes 1 and 2: note i's size and the -r -1 contingency size are covered; the full size at -r 1, one
    pixel too many, more views than Note 1's, or no images are not (the scene is reported dropped)."""
    _kaggle_path()
    import e5_scenes as es
    from PIL import Image

    def scene(name, image_set, size, n_cams):
        d = tmp_path / name
        (d / image_set).mkdir(parents=True)
        Image.new("RGB", size, (90, 90, 90)).save(str(d / image_set / "000.jpg"))
        cams = tmp_path / f"{name}_cameras.json"
        cams.write_text(json.dumps([{"id": i} for i in range(n_cams)]))
        return str(d), str(cams)

    d, c = scene("b_i2", "images_2", (1559, 1039), 292)
    r = es.loaded_size_check("bonsai", dict(images="images_2", resolution=1), d, c)
    assert r["ok"] and r["loaded_size"] == [1559, 1039] and r["views"] == 292
    d, c = scene("b_full", "images", (3118, 2078), 292)
    r = es.loaded_size_check("bonsai", dict(images="images", resolution=-1), d, c)
    assert r["ok"] and r["loaded_size"] == [1600, 1066]  # the contingency row
    r = es.loaded_size_check("bonsai", dict(images="images", resolution=1), d, c)
    assert not r["ok"] and "above Note 1's covered" in r["reason"] and r["loaded_size"] == [3118, 2078]
    d, c = scene("k_full", "images", (3115, 2078), 279)
    assert es.loaded_size_check("kitchen", dict(images="images", resolution=-1), d, c)["loaded_size"] == [1600, 1067]
    d, c = scene("b_views", "images_2", (1559, 1039), 293)
    r = es.loaded_size_check("bonsai", dict(images="images_2", resolution=1), d, c)
    assert not r["ok"] and "293 views" in r["reason"]
    d, c = scene("dj", "images", (1332, 876), 263)
    assert es.loaded_size_check("drjohnson", dict(images="images", resolution=1), d, c)["ok"]
    d, c = scene("dj_big", "images", (1333, 876), 263)
    assert not es.loaded_size_check("drjohnson", dict(images="images", resolution=1), d, c)["ok"]
    r = es.loaded_size_check("playroom", dict(images="images_8", resolution=1), d, c)
    assert not r["ok"] and "no images" in r["reason"]


def test_e5_db_download_from_a_stand_in_zip(tmp_path, monkeypatch):
    """Amendment 17 j: Deep Blending's download on tandt_db's db/<scene> layout, against a local stand-in zip (synthetic
    images, a synthetic COLMAP model); no network (the remote opener raises). Only db/<scene>/{images,sparse} is
    written; the stand-in parser reads the model back; a second call fetches nothing; ensure_data dispatches db."""
    import types
    import zipfile

    _kaggle_path()
    if os.path.join(HERE, "dryrun") not in sys.path:
        sys.path.insert(0, os.path.join(HERE, "dryrun"))
    import e5_data as ed
    import fake_db
    import tilequant_run4 as r4

    def no_network(url):
        raise AssertionError(f"the test reached the network: {url}")

    monkeypatch.setattr(ed, "_remote", no_network)
    z = str(tmp_path / "tandt_db.zip")
    members = fake_db.make_db_zip(z, {"drjohnson": (12, 8, 5), "playroom": (10, 6, 4)})
    data = tmp_path / "data" / "drjohnson"
    ed.download_db_scene("drjohnson", str(data), str(tmp_path / ".lock"), url=z, opener=zipfile.ZipFile)
    got = sorted(os.path.relpath(os.path.join(dp, n), str(data)).replace(os.sep, "/")
                 for dp, _d, fs in os.walk(str(data)) for n in fs)
    want = sorted([m.split("db/drjohnson/", 1)[1] for m in members["drjohnson"]] + [r4.DATA_MARKER])
    assert got == want
    (W, H), poses = fake_db.read_colmap_bin(str(data / "sparse" / "0"))
    assert (W, H) == (12, 8) and sorted(poses) == sorted(os.listdir(str(data / "images")))
    assert all(np.allclose(p[:3, :3] @ p[:3, :3].T, np.eye(3), atol=1e-9) for p in poses.values())
    assert json.load(open(str(data / r4.DATA_MARKER)))["files"] == len(members["drjohnson"])
    opened = []

    def counting(path):
        opened.append(path)
        return zipfile.ZipFile(path)

    before = {n: os.path.getmtime(os.path.join(str(data / "images"), n)) for n in os.listdir(str(data / "images"))}
    ed.download_db_scene("drjohnson", str(data), str(tmp_path / ".lock"), url=z, opener=counting)
    assert opened == [z]
    assert before == {n: os.path.getmtime(os.path.join(str(data / "images"), n)) for n in os.listdir(str(data / "images"))}
    args = types.SimpleNamespace(scene="drjohnson", data_dir=str(data), data_root=str(tmp_path / "data"))
    assert ed.ensure_data(args, 1) == 0.0  # the marker is there
    with pytest.raises(ValueError):
        ed.download_db_scene("truck", str(tmp_path / "x"), str(tmp_path / ".lock"), url=z, opener=zipfile.ZipFile)


# ------------------------------------------------------------------------------ E5's verdict (Amendment 17 d, Note 2)
_E5_BYTES = {-1: 2.0e7, 0: 1.4e7, 1: 1.1e7}
_E5_PSNR = {-1: 21.15, 0: 21.00, 1: 20.85}


def _e5_scene(gram=0.15, scalar=0.07, plain=0.06, seed1=0.004, byte_scale=None, ft=(0.1, 0.12), ours=0.0, image=None):
    """A synthetic E5 scene: every row's curve at j = -1, 0, +1 (seed 0) as c3dgs's shifted up by the row's PSNR offset,
    the j = 0 process seeded 1 with ``seed1`` added to ``ogc_gram`` only, fine-tuned rows and ``ogc_gram_ours``."""
    import e5

    off = {"c3dgs": 0.0, "ogc_plain": plain, "ogc_scalar": scalar, "ogc_gram": gram, e5.OURS_ROW: gram + ours}
    scale = {"c3dgs": 1.0, "ogc_plain": 1.01, "ogc_scalar": 1.01, "ogc_gram": 1.03, e5.OURS_ROW: 1.03}
    scale.update(byte_scale or {})
    psnr, nbytes = {}, {}
    for p in e5.E5_PROCESSES:
        j, seed = p["j"], p["seed"]
        for r, o in off.items():
            psnr[(j, seed, r)] = _E5_PSNR[j] + o + (seed1 if (seed == 1 and r in ("ogc_gram", e5.OURS_ROW)) else 0.0)
            nbytes[(j, seed, r)] = int(_E5_BYTES[j] * scale[r])
        if p["finetune"]:
            psnr[(j, seed, "c3dgs_ft")], nbytes[(j, seed, "c3dgs_ft")] = 21.1, 14_000_000
            psnr[(j, seed, "ogc_gram_ft")] = 21.1 + ft[seed]
            nbytes[(j, seed, "ogc_gram_ft")] = 13_000_000
    img = image or {}
    return {"psnr": psnr, "bytes": nbytes, "image": {(p["j"], p["seed"]): img.get((p["j"], p["seed"]), "img-A")
                                                     for p in e5.E5_PROCESSES}}


def test_e5_processes_and_thresholds():
    """Note 2 C1: E5's four processes in 17 d's order, none with a forced device, fine-tuning in both j = 0 ones;
    17 d's ceil(0.7 n) in integers: 5 of 7, 5 of 6, 4 of 5."""
    import e5

    assert [(p["j"], p["seed"], p["device"], p["finetune"]) for p in e5.E5_PROCESSES] == [
        (0, 0, None, True), (0, 1, None, True), (-1, 0, None, False), (1, 0, None, False)]
    assert [e5.positives_needed(n) for n in range(1, 11)] == [math.ceil(0.7 * n - 1e-12) for n in range(1, 11)]
    assert (e5.positives_needed(7), e5.positives_needed(6), e5.positives_needed(5)) == (5, 5, 4)


def test_e5_noise_follows_17d():
    """D_s, v_s = sum of squared deviations over the two processes, SD_pool = sqrt(mean v_s), SE = SD_pool / sqrt(2n);
    a scene with a missing value is left out of the pool."""
    import e5

    nz = e5.noise({"a": [1.0, 0.8], "b": [0.5, 0.7], "c": [0.3, None]})
    assert nz["n"] == 2 and nz["per_scene"]["c"]["v_s"] is None
    assert abs(nz["per_scene"]["a"]["D_s"] - 0.9) < 1e-12 and abs(nz["per_scene"]["a"]["v_s"] - 0.02) < 1e-12
    assert abs(nz["SD_pool"] - math.sqrt(0.02)) < 1e-12 and abs(nz["SE_noise"] - math.sqrt(0.02) / 2) < 1e-12
    one = e5.noise({"train": [0.1637, 0.1742]})  # FINDINGS section 18's P1 pair: SE_noise 0.0052 (rounded)
    assert round(one["SE_noise"], 4) == 0.0052 and abs(one["per_scene"]["train"]["D_s"] - 0.16895) < 1e-12


def test_e5_criteria_branches_and_rounding():
    """17 d's three criteria with Note 2 C2 (a missing P enters P_bar as 0, not positive) and C7 (every compared value
    rounded to 9 decimals; strict comparisons). Branches: pass; criterion 2 alone; criterion 3 alone; criterion 1 cannot
    fail alone (criterion 3 implies it); P_bar exactly 0; P_bar below 1e-9; P_bar equal to 2 x SE after rounding; the
    count exactly at the threshold and one below, for n = 7, 6, 5; a P below 1e-9 not positive; a missing P."""
    import random

    import e5

    S7 = [f"s{i}" for i in range(7)]
    ok = e5.criteria(dict.fromkeys(S7, 0.1), 0.01)
    assert ok["pass"] and ok["c1_mean_positive"] and ok["c2_count"] and ok["c3_above_noise"]
    c2 = e5.criteria(dict(zip(S7, [1.0] * 4 + [-0.01] * 3)), 0.01)
    assert c2["c1_mean_positive"] and c2["c3_above_noise"] and not c2["c2_count"] and not c2["pass"]
    assert (c2["n_positive"], c2["positives_needed"]) == (4, 5)
    c3 = e5.criteria(dict.fromkeys(S7, 0.05), 0.03)
    assert c3["c1_mean_positive"] and c3["c2_count"] and not c3["c3_above_noise"] and not c3["pass"]
    rng = random.Random(0)
    for _ in range(2000):  # criterion 3 implies criterion 1, so no case fails criterion 1 alone
        r = e5.criteria({s: rng.uniform(-0.2, 0.2) for s in S7}, abs(rng.gauss(0, 0.05)))
        assert not (r["c3_above_noise"] and not r["c1_mean_positive"])
    zero = e5.criteria(dict(zip(S7, [0.1, -0.1] * 3 + [0.0])), 0.0)
    assert zero["P_bar"] == 0.0 and not zero["c1_mean_positive"] and not zero["pass"]
    tiny = e5.criteria(dict.fromkeys(S7, 4e-10), 0.0)
    assert tiny["P_bar"] > 0 and not tiny["c1_mean_positive"] and tiny["n_positive"] == 0
    tie = e5.criteria(dict.fromkeys(S7, 0.1), 0.05)  # r(P_bar) = 0.1, 2 x r(SE) = 0.1: not strictly above
    assert tie["c1_mean_positive"] and tie["c2_count"] and not tie["c3_above_noise"]
    tie2 = e5.criteria(dict.fromkeys(S7, 0.1000000004), 0.05)  # above 2 x SE unrounded, equal after rounding
    assert not tie2["c3_above_noise"]
    above = e5.criteria(dict.fromkeys(S7, 0.100000001), 0.05)
    assert above["c3_above_noise"] and above["pass"]
    for n, need in ((7, 5), (6, 5), (5, 4)):
        names = [f"s{i}" for i in range(n)]
        at = e5.criteria(dict(zip(names, [0.3] * need + [-0.01] * (n - need))), 0.001)
        below = e5.criteria(dict(zip(names, [0.3] * (need - 1) + [-0.01] * (n - need + 1))), 0.001)
        assert at["c2_count"] and at["pass"] and not below["c2_count"] and not below["pass"], n
    miss = e5.criteria(dict(zip(S7, [0.2] * 6 + [None])), 0.01)
    assert miss["P_missing"] == ["s6"] and miss["n_positive"] == 6 and abs(miss["P_bar"] - 1.2 / 7) < 1e-12
    assert miss["n"] == 7 and miss["pass"]


def test_e5_verdict_end_to_end_branches():
    """The verdict on synthetic scenes through the real BD fit: pass; fail (P2 alone); incomplete by n < 5 (three
    drops), by a primary row missing after the rerun, and over a fail; a scene whose curves share no byte range (its P
    missing, entering as 0); images spanning a curve and a pair (Note 2 C6); every part reported."""
    import e5

    scenes = {f"s{i}": _e5_scene(gram=0.15 + 0.01 * i) for i in range(7)}
    v = e5.verdict(scenes, {})
    p1, p2 = v["primaries"]["P1"]["criteria"], v["primaries"]["P2"]["criteria"]
    assert v["outcome"] == "pass" and p1["pass"] and p2["pass"] and v["n"] == 7 and not v["incomplete_reasons"]
    assert all(0.05 < x < 0.3 for x in p1["P"].values()) and p1["P_missing"] == []
    assert v["primaries"]["P1"]["noise"]["n"] == 7 and p1["SE_noise"] > 0
    for key in ("P", "P_bar", "n_positive", "positives_needed", "SE_noise"):
        assert key in p1
    assert set(v["primaries"]["P1"]["per_scene"]["s0"]) == {"bd", "curves", "spans_images", "P_missing_reason"}
    flat = {f"s{i}": _e5_scene(gram=0.07, scalar=0.07, seed1=0.02 * (-1) ** i) for i in range(7)}
    vf = e5.verdict(flat, {})
    assert vf["outcome"] == "fail" and vf["primaries"]["P1"]["criteria"]["pass"]
    assert not vf["primaries"]["P2"]["criteria"]["pass"]
    four = {k: scenes[k] for k in ("s0", "s1", "s2", "s3")}
    dropped = {"s4": "cfg_args gives sh_degree 2", "s5": "the loaded size is above Note 1's", "s6": "OOM on the CPU"}
    v4 = e5.verdict(four, dropped)
    assert v4["outcome"] == "incomplete" and v4["n"] == 4 and v4["dropped"] == dropped
    assert v4["primaries"]["P1"]["criteria"]["pass"]  # the parts are computed and reported anyway
    assert "n = 4" in v4["incomplete_reasons"][0]
    holed = dict(scenes)
    hole = _e5_scene()
    del hole["psnr"][(-1, 0, "ogc_scalar")]
    holed["s3"] = hole
    vh = e5.verdict(holed, {})
    assert vh["outcome"] == "incomplete" and vh["missing_primary_rows"] == {"s3": ["j-1_p0_ogc_scalar"]}
    assert e5.config_name(-1, 0, "ogc_scalar") == "j-1_p0_ogc_scalar"
    vfi = e5.verdict({k: flat[k] for k in ("s0", "s1", "s2", "s3")}, {})
    assert vfi["outcome"] == "incomplete"  # incomplete > fail
    apart = dict(scenes)
    apart["s6"] = _e5_scene(byte_scale={"ogc_gram": 2.5})  # ogc_gram's bytes above every c3dgs point: no shared range
    va = e5.verdict(apart, {})
    c = va["primaries"]["P1"]["criteria"]
    assert c["P_missing"] == ["s6"] and c["n_positive"] == 6
    assert va["primaries"]["P1"]["per_scene"]["s6"]["bd"]["computed"] is False
    spans = _e5_scene(image={(1, 0): "img-B", (0, 1): "img-C"})
    sp = e5.verdict({**scenes, "s0": spans}, {})["primaries"]["P1"]["per_scene"]["s0"]["spans_images"]
    assert sp == {"curves": True, "j0_pair": True}
    assert va["primaries"]["P1"]["per_scene"]["s1"]["spans_images"] == {"curves": False, "j0_pair": False}


def test_e5_verdict_secondaries():
    """17 d's secondaries and 18 d's: ogc_scalar - ogc_plain and ogc_plain - c3dgs (BD and the j = 0 noise), BD-rate
    for every pair, the fine-tuned difference's t-interval next to +0.09 (inside and outside), the pre-fine-tuning
    difference next to +0.49, and ogc_gram_ours - ogc_gram (unavailable where a session ran derived)."""
    from scipy.stats import t as student_t

    import e5

    scenes = {f"s{i}": _e5_scene(ft=(0.05 + 0.02 * i, 0.07 + 0.02 * i)) for i in range(6)}
    v = e5.verdict(scenes, {})
    sec = v["secondaries"]
    assert set(sec) >= {"ogc_scalar_vs_ogc_plain", "ogc_plain_vs_c3dgs", "bd_all_pairs",
                        "finetuned_ogc_gram_minus_c3dgs", "pre_finetuning_ogc_gram_minus_c3dgs",
                        "ogc_gram_ours_minus_ogc_gram"}
    assert len(sec["bd_all_pairs"]["s0"]) == 6 and all(x["computed"] for x in sec["bd_all_pairs"]["s0"].values())
    ft = sec["finetuned_ogc_gram_minus_c3dgs"]
    vals = [0.06 + 0.02 * i for i in range(6)]
    mean = sum(vals) / 6
    sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / 5)
    half = student_t.ppf(0.975, 5) * sd / math.sqrt(6)
    assert abs(ft["mean"] - mean) < 1e-12 and abs(ft["interval"][0] - (mean - half)) < 1e-12
    assert ft["paper_db"] == 0.09 and ft["paper_inside"] is bool(mean - half <= 0.09 <= mean + half)
    far = e5.verdict({f"s{i}": _e5_scene(ft=(0.5, 0.5 + 1e-3 * i)) for i in range(6)}, {})
    assert far["secondaries"]["finetuned_ogc_gram_minus_c3dgs"]["paper_inside"] is False
    pre = sec["pre_finetuning_ogc_gram_minus_c3dgs"]
    assert pre["paper_db"] == 0.49 and abs(pre["mean"] - (0.15 + 0.002)) < 1e-9
    ours = sec["ogc_gram_ours_minus_ogc_gram"]
    assert ours["n"] == 6 and all(ours["available"].values()) and abs(ours["mean_D_s"]) < 1e-12
    derived = _e5_scene()
    for key in [k for k in derived["psnr"] if k[2] == e5.OURS_ROW]:
        del derived["psnr"][key]
    vd = e5.verdict({**scenes, "s0": derived}, {})
    assert vd["secondaries"]["ogc_gram_ours_minus_ogc_gram"]["available"]["s0"] is False
    assert vd["outcome"] == "pass"  # ogc_gram_ours enters no rule (18 d)


def test_e5_scene_data_from_rows():
    """``scene_data`` reads E5's results rows: config names to (j, seed, row), rows not ``ok`` left out (so a primary
    row failed by protocol ii counts as missing), each process's image kept."""
    import e5

    rows = [{"config": "p0_c3dgs", "status": "ok", "PSNR_ii": "21.0", "npz_bytes": "14000000", "image": "A"},
            {"config": "j-1_p0_ogc_gram", "status": "ok", "PSNR_ii": "21.2", "npz_bytes": "2.06e7", "image": "B"},
            {"config": "p1_ogc_scalar", "status": "failed", "PSNR_ii": "", "npz_bytes": "", "image": "A"},
            {"config": "p0_ogc_gram_ft", "status": "ok", "PSNR_ii": "21.3", "npz_bytes": "13000000", "image": "A"},
            {"config": "uncompressed", "status": "ok", "PSNR_ii": "21.3", "npz_bytes": "", "image": "A"}]
    sd = e5.scene_data(rows)
    assert sd["psnr"] == {(0, 0, "c3dgs"): 21.0, (-1, 0, "ogc_gram"): 21.2, (0, 0, "ogc_gram_ft"): 21.3}
    assert sd["bytes"][(-1, 0, "ogc_gram")] == 20_600_000 and sd["image"] == {(0, 0): "A", (-1, 0): "B"}
    assert "p1_ogc_scalar" in e5.missing_primary(sd) and len(e5.missing_primary(sd)) == 10


def test_e5_missing_p_reasons_and_the_noise_they_keep():
    """A missing P is reported with its reason, per scene and in the summary: "no shared byte range" (Note 2 C2) or "row
    missing after rerun" (17 d); the outcome logic is unchanged. A scene with no shared byte range for P1 keeps its
    j = 0 pairs: its v_s enters SD_pool and n is unchanged in SE_noise = SD_pool / sqrt(2n)."""
    import e5

    scenes = {f"s{i}": _e5_scene(gram=0.15 + 0.01 * i, seed1=0.003 * (i + 1)) for i in range(7)}
    scenes["s6"] = _e5_scene(byte_scale={"ogc_gram": 2.5}, seed1=0.02)
    v = e5.verdict(scenes, {})
    p1 = v["primaries"]["P1"]
    assert v["missing_P"]["P1"] == {"s6": e5.MISSING_NO_RANGE} and p1["criteria"]["P_missing_reason"] == {"s6": e5.MISSING_NO_RANGE}
    assert p1["per_scene"]["s6"]["P_missing_reason"] == e5.MISSING_NO_RANGE and p1["P"]["s6"] is None
    assert p1["per_scene"]["s0"]["P_missing_reason"] is None
    nz = p1["noise"]
    assert nz["n"] == 7 and nz["per_scene"]["s6"]["v_s"] is not None
    d = [e5.j0_diffs(sd, "ogc_gram", "c3dgs") for sd in scenes.values()]
    v_s = [(x - (x + y) / 2) ** 2 + (y - (x + y) / 2) ** 2 for x, y in d]
    assert abs(nz["SD_pool"] - math.sqrt(sum(v_s) / 7)) < 1e-15
    assert abs(nz["SE_noise"] - nz["SD_pool"] / math.sqrt(14)) < 1e-15
    assert abs(p1["criteria"]["SE_noise"] - nz["SE_noise"]) < 1e-15 and p1["criteria"]["n"] == 7
    holed = dict(scenes)
    hole = _e5_scene()
    del hole["psnr"][(-1, 0, "ogc_scalar")]
    holed["s3"] = hole
    vh = e5.verdict(holed, {})
    assert vh["missing_P"]["P2"] == {"s3": e5.MISSING_ROW, "s6": e5.MISSING_NO_RANGE}
    assert vh["outcome"] == "incomplete" and vh["missing_P"]["P1"] == {"s6": e5.MISSING_NO_RANGE}


def test_e5_db_stand_in_through_gsplats_real_parser(tmp_path):
    """Amendment 17 j: gsplat's real COLMAP parser (``examples/datasets/colmap.py``, pycolmap) on the Deep Blending
    stand-in at data factor 1 (Note 2 C4): it loads every image and the one PINHOLE camera; the camera-frame check
    against the stand-in's INRIA-style cameras.json passes; the split check (every 8th by sorted name, INRIA's test
    cameras first) agrees; the loaded-size check passes. Skipped where pycolmap, cv2 or piexif is not installed."""
    pytest.importorskip("pycolmap")
    pytest.importorskip("cv2")
    pytest.importorskip("piexif")
    k = _kaggle_path()
    ex = os.path.join(os.path.dirname(k), "examples")
    for path in (ex, os.path.join(HERE, "dryrun")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import e3p_inria as ei
    import e5_scenes as es
    import fake_db
    from datasets.colmap import Dataset, Parser

    for scene, (W, H, n) in {"drjohnson": (133, 88, 26), "playroom": (126, 83, 22)}.items():
        d = str(tmp_path / scene)
        sd = fake_db.make_db_dir(d, W, H, n)
        cams = str(tmp_path / f"{scene}_cameras.json")
        json.dump(sd["cameras_json"], open(cams, "w"))
        p = Parser(d, factor=es.DATA_FACTOR[scene], normalize=False, test_every=8)
        assert len(p.image_names) == n and p.imsize_dict == {1: (W, H)} and len(p.points) == n
        assert all(len(x) == 0 for x in p.params_dict.values())  # PINHOLE: no distortion
        val = Dataset(p, split="val")
        frame = ei.camera_frame_check(p.image_names, p.camtoworlds, sd["cameras_json"])
        assert frame["pass"] and frame["n_matched"] == n
        split = ei.split_check(p.image_names, list(val.indices), sd["cameras_json"])
        assert split["equals_cameras_json_head"] and split["n_test"] == (n + 7) // 8
        assert es.loaded_size_check(scene, dict(images="images", resolution=1), d, cams)["ok"]


def test_e5_process_action_branches():
    """E5's attempt rules (17 d, 17 i; Note 2 C9): the CPU retry before results; the CPU retry after results as 17 i's
    one rerun, and no second; a drop only for the first process out of memory on the CPU before any result; a scene
    already on the CPU (drjohnson) rerun on the CPU once after results; a non-OOM failure before any result stops the
    scene (17 i, never a drop); after results one whole rerun with the same seed, then done (incomplete)."""
    import e5

    A = lambda device, oom=False, res=False, miss=False, after=False: dict(  # noqa: E731
        device=device, oom=oom, results_exist=res, primary_missing=miss, after_results=after)
    act = e5.process_action
    assert act([A("cuda", oom=True)], True, False) == {"action": "retry_cpu", "device": "cpu", "kind": "cpu_retry",
                                                        "after_results": False}
    r = act([A("cuda", oom=True, res=True)], True, False)
    assert r["action"] == "retry_cpu" and r["kind"] == "rerun" and r["after_results"]
    r = act([A("cuda", oom=True)], False, True)  # a later process: the scene has results
    assert r["action"] == "retry_cpu" and r["after_results"]
    assert act([A("cuda", oom=True), A("cpu", oom=True)], True, False)["action"] == "drop_scene"
    assert act([A("cpu", oom=True)], True, False)["action"] == "drop_scene"  # drjohnson's first process, no result
    r = act([A("cpu", oom=True, res=True)], True, False)  # drjohnson after its rows were saved: no CPU fallback
    assert r == {"action": "rerun", "device": "cpu", "kind": "rerun", "after_results": True}
    assert act([A("cpu", oom=True, res=True), A("cpu", oom=True, after=True)], True, False)["action"] == "done"
    assert act([A("cuda", oom=True, res=True), A("cpu", oom=True, after=True)], True, False)["action"] == "done"
    assert act([A("cpu", oom=True)], False, True)["action"] == "rerun"  # a later process on the CPU, results exist
    assert act([A("cuda", miss=True)], True, False)["action"] == "stop_scene"
    assert act([A("cuda", miss=True, res=True)], True, False) == {"action": "rerun", "device": "cuda", "kind": "rerun",
                                                                  "after_results": True}
    assert act([A("cuda", miss=True, res=True), A("cuda", miss=True, after=True)], True, False)["action"] == "done"
    assert act([A("cuda", miss=True)], False, True)["action"] == "rerun"
    assert act([A("cuda", oom=True), A("cpu", miss=True, res=True)], True, False)["action"] == "rerun"  # retry != rerun
    assert act([A("cuda")], True, False) == {"action": "done"}
    k = e5.image_key({"python": "3.13.15", "torch": "2.11.0+cu128", "torch_cuda": "12.8", "cudnn": 91900,
                      "nvidia_smi": "Tesla T4, 580.178.04, 15360 MiB"})
    assert k == "py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04"
    assert e5.image_key({}) == "py?|torch?|cuda?|cudnn?|driver?"


def test_e5_job_refusals_columns_and_a_summary_without_verdict(tmp_path):
    """The E5 job refuses a scene outside the seven and a missing --session; its CSV adds session and image to E5p's
    columns; its session summary has per-scene parts and no verdict (Note 2 C5)."""
    _kaggle_path()
    repo = os.path.dirname(os.path.dirname(HERE))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import e5
    import gn_e5_scene as job
    import gn_e5p_scene as e5pjob

    base = ["--c3dgs_dir", str(tmp_path / "c"), "--out_dir", str(tmp_path / "o")]
    with pytest.raises(ValueError, match="not an E5 gate scene"):
        job.main(base + ["--scene", "train", "--session", "S1"])
    with pytest.raises(ValueError, match="--session is required"):
        job.main(base + ["--scene", "bonsai"])
    assert [c for c in job.COLUMNS if c not in e5pjob.COLUMNS] == ["session", "image", "npz2ply_log"]
    out = tmp_path / "gn5"
    out.mkdir()
    csvp = str(out / "gn5_results_bonsai.csv")
    for p in e5.E5_PROCESSES:
        for row in e5.process_rows(p, "ogc"):
            j = p["j"]
            off = {"c3dgs": 0.0, "ogc_plain": 0.05, "ogc_scalar": 0.06, "ogc_gram": 0.15}.get(row, 0.1)
            job.append_row(csvp, {"scene": "bonsai", "config": e5.config_name(j, p["seed"], row), "status": "ok",
                                  "PSNR_ii": 21.0 + 0.15 * (-j) + off + (0.003 if p["seed"] else 0.0),
                                  "npz_bytes": int({-1: 2.0e7, 0: 1.4e7, 1: 1.1e7}[j] * (1.03 if "ogc" in row else 1.0)),
                                  "session": "S1", "image": "img-A"})
    json.dump({"scene": "bonsai", "start_device": "cuda", "scene_device": "cuda", "processes": {}, "sessions": []},
              open(str(out / "gn5_meta_bonsai.json"), "w"))
    s = job.summarize(str(out), ["bonsai"])
    assert set(s) == {"note", "scenes"} and '"outcome"' not in json.dumps(s) and '"verdict"' not in json.dumps(s)
    parts = s["scenes"]["bonsai"]["per_scene_parts"]
    assert set(parts) == {"P1", "P2", "ogc_scalar_vs_ogc_plain", "ogc_plain_vs_c3dgs"}
    assert parts["P1"]["P"] > 0 and parts["P1"]["P_missing_reason"] is None and len(parts["P1"]["D_sp"]) == 2


def _e5_bundle(root, name, session, attempt, scenes, seed1=0.004, skip=(), image="img-A", metas=None, tweak=None):
    """A synthetic session bundle (``<root>/<name>/gn5/``) with E5's CSV columns: every row of ``scenes`` (minus the
    configs in ``skip``), the attempt file and a meta per scene."""
    import gn_e5_scene as job

    import e5

    d = os.path.join(root, name, "gn5")
    os.makedirs(d, exist_ok=True)
    json.dump({"attempt": attempt, "session": session, "e5": True}, open(os.path.join(d, "gn5_attempt.json"), "w"))
    for k, scene in enumerate(scenes):
        path = os.path.join(d, f"gn5_results_{scene}.csv")
        for p in e5.E5_PROCESSES:
            for row in e5.process_rows(p, "ogc"):
                cfg = e5.config_name(p["j"], p["seed"], row)
                if (scene, cfg) in skip:
                    continue
                j = p["j"]
                off = {"c3dgs": 0.0, "ogc_plain": 0.05, "ogc_scalar": 0.06, "ogc_gram": 0.15 + 0.01 * k,
                       e5.OURS_ROW: 0.15 + 0.01 * k}.get(row, 0.12)
                psnr = 21.0 + 0.15 * (-j) + off + (seed1 * (1 + k % 3) if p["seed"] else 0.0)
                nb = int({-1: 2.0e7, 0: 1.4e7, 1: 1.1e7}[j] * (1.03 if "ogc" in row else 1.0))
                rec = {"scene": scene, "config": cfg, "status": "ok", "PSNR_ii": f"{psnr:.6f}", "npz_bytes": nb,
                       "session": session, "image": image, "distinct_indices": 4096 if "ogc" in row else 2400,
                       "arrays": json.dumps({"features_rest": {"compressed_bytes": nb // 4}})}
                if tweak:
                    rec = tweak(scene, cfg, rec)
                job.append_row(path, rec)
        json.dump((metas or {}).get(scene, {"scene": scene}), open(os.path.join(d, f"gn5_meta_{scene}.json"), "w"))
    return d


def test_e5_verdict_combines_session_bundles(tmp_path):
    """bench/gn/e5_verdict.py over synthetic bundles: two sessions (one holding the other's restored rows unchanged)
    give E5's verdict over the seven scenes; a conflicting row in the same attempt is refused; a 17 i rerun bundle
    (attempt 2) replaces the scene's rows; a drop recorded before results removes the scene from n; a scene with no
    rows makes E5 incomplete; the output names every bundle and where each scene ran."""
    _kaggle_path()
    repo = os.path.dirname(os.path.dirname(HERE))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import e5_verdict as ev

    S = ["bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom"]
    root = str(tmp_path / "gn_e5")
    _e5_bundle(root, "S1", "S1", 1, S[:4])
    _e5_bundle(root, "S2", "S2", 1, S[4:], image="img-B")
    _e5_bundle(root, "S2_restored_S1", "S1", 1, S[:1])  # S1's bonsai restored into S2: identical rows, kept once
    v = ev.verdict(root)
    assert v["outcome"] == "pass" and v["n"] == 7 and not v["dropped"], v["incomplete_reasons"]
    assert v["where"]["truck"] == {"sessions": ["S2"], "images": ["img-B"]}
    assert {b["name"] for b in v["bundles"]} == {"S1", "S2", "S2_restored_S1"}
    assert v["per_row_measures"]["bonsai"]["p0_ogc_gram"]["distinct_indices"] == 4096
    assert v["ogc_gram_ours_per_process"]["bonsai:j0_p0"]["available"]
    assert set(v["fidelity_per_angle_j0"]) == set(__import__("e5").DIFFERENCES)
    out = str(tmp_path / "v.json")
    assert ev.main([root, "--out", out]) == 0 and json.load(open(out))["outcome"] == "pass"

    conflict = str(tmp_path / "conflict")
    _e5_bundle(conflict, "S1", "S1", 1, S)
    _e5_bundle(conflict, "S2", "S2", 1, ["room"], tweak=lambda s, c, r: {**r, "PSNR_ii": "30.0"} if c == "p0_c3dgs" else r)
    with pytest.raises(ev.BundleConflict, match="p0_c3dgs"):
        ev.verdict(conflict)

    rerun = str(tmp_path / "rerun")
    _e5_bundle(rerun, "S1", "S1", 1, S, skip={("room", "j-1_p0_ogc_scalar")})
    assert ev.verdict(rerun)["outcome"] == "incomplete"
    _e5_bundle(rerun, "S1_a2", "S1", 2, ["room"])
    vr = ev.verdict(rerun)
    assert vr["outcome"] == "pass" and vr["where"]["room"]["sessions"] == ["S1"]

    drops = str(tmp_path / "drops")
    meta = {"drjohnson": {"scene": "drjohnson", "dropped": {"reason": "loaded size not covered", "before_results": True}}}
    _e5_bundle(drops, "S1", "S1", 1, S[:6], metas=meta)
    vd = ev.verdict(drops)
    assert vd["dropped"] == {"drjohnson": "loaded size not covered"} and vd["n"] == 6
    assert vd["outcome"] == "incomplete" and "playroom" in vd["missing_primary_rows"]  # never run: rows missing
    full = str(tmp_path / "full6")
    _e5_bundle(full, "S1", "S1", 1, S[:5] + ["playroom"], metas=meta)
    _e5_bundle(full, "S2", "S2", 1, ["drjohnson"], metas=meta)
    vf = ev.verdict(full)
    assert vf["outcome"] == "pass" and vf["n"] == 6 and "drjohnson" not in vf["primaries"]["P1"]["P"]


def test_e5_notebooks_are_the_builders_output(tmp_path):
    """kaggle/gn_e5_bench_S1.ipynb, _S2.ipynb and _S3.ipynb (Note 4's three sessions) equal
    kaggle/build_gn_e5_bench.py's output; each names its session, its title and bundle (Note 2 C8), reads its lanes from
    kaggle/e5_sessions.json, carries over unsettled scenes (Note 4), and computes no verdict (C5)."""
    k = _kaggle_path()
    import build_gn_e5_bench as b5

    assert b5.SESSIONS == ("S1", "S2", "S3")
    assert sorted(json.load(open(os.path.join(k, "e5_sessions.json")))["sessions"]) == list(b5.SESSIONS)
    for s in b5.SESSIONS:
        out = str(tmp_path / f"{s}.ipynb")
        b5.build(out, s)
        assert open(out, "rb").read() == open(os.path.join(k, f"gn_e5_bench_{s}.ipynb"), "rb").read(), s
        nb = json.load(open(out))
        assert nb["cells"][0]["source"].startswith(f"# E5 OGC replication gate {s}")
        code = "".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
        assert f'SESSION = "{s}"' in code and "E5_bundle_{SESSION}" in code and "e5_sessions.json" in code
        assert "CARRIED = carried_scenes(GN5_OUT, LANES)" in code
        assert f"Kaggle notebook title: **E5 OGC replication gate {s}**" in nb["cells"][0]["source"]
        assert "e5_verdict" not in code and "verdict(" not in code


def test_e5_npz2ply_is_logged_without_changing_the_call(tmp_path, monkeypatch):
    """Report only: E5's job decodes each row's .npz with the same npz2ply command through the same run_command and
    gets the same record back as e3q_c3dgs.npz_to_ply; it keeps the return code and the last 2,000 characters of the
    output, and the row record adds the step's wall time and peak host RSS. A failed call (nonzero, no .ply) is logged
    with its output."""
    _kaggle_path()
    repo = os.path.dirname(os.path.dirname(HERE))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import shlex

    import e3q_c3dgs as c3
    import gn_e5_scene as job

    calls = []

    def fake(cmd, cwd=None, env=None, timeout=None):
        calls.append((cmd, cwd, timeout))
        ply = shlex.split(cmd)[-1]
        ok = "bad" not in cmd
        if ok:
            open(ply, "wb").write(b"ply")
        text = ("x" * 3000 + "decoded") if ok else ("Traceback ...\nMemoryError: unable to allocate" + " " * 10)
        return {"cmd": cmd, "cwd": cwd, "returncode": 0 if ok else 1, "time_s": 1.5, "tail": text.splitlines()[-60:],
                "output_lines": len(text.splitlines()), "_text": text}

    monkeypatch.setattr(c3, "run_command", fake)
    npz, ply = str(tmp_path / "a" / "point_cloud.npz"), str(tmp_path / "a" / "decoded.ply")
    os.makedirs(os.path.dirname(npz))
    want = c3.npz_to_ply("PY", "/c3", npz, ply)
    os.remove(ply)
    got = job.npz_to_ply_logged("PY", "/c3", npz, ply)
    assert calls[0] == calls[1] and got == want and got["ok"]
    log = job.NPZ2PLY_LOG[npz]
    assert log["returncode"] == 0 and len(log["output_tail"]) == 2000 and log["output_tail"].endswith("decoded")
    meta = {"steps": [{"name": "npz2ply_j0_p0_a0_ogc_gram", "status": "ok", "time_s": 11.2,
                       "host_rss": {"rss_start_bytes": 3_000_000_000, "rss_peak_bytes": 7_100_000_000}}]}
    rec = job.npz2ply_record(meta, "j0_p0_a0_ogc_gram", npz)
    assert rec["rss_peak_bytes"] == 7_100_000_000 and rec["step_time_s"] == 11.2 and rec["returncode"] == 0
    bad = str(tmp_path / "bad" / "point_cloud.npz")
    os.makedirs(os.path.dirname(bad))
    r = job.npz_to_ply_logged("PY", "/c3", bad, str(tmp_path / "bad" / "decoded.ply"))
    assert not r["ok"] and job.NPZ2PLY_LOG[bad]["returncode"] == 1 and "MemoryError" in job.NPZ2PLY_LOG[bad]["output_tail"]
    assert not job.NPZ2PLY_LOG[bad]["ply_written"] and job.npz2ply_record({}, "x", None) is None
    assert "npz2ply_log" in job.COLUMNS and job.COLUMNS.index("npz2ply_log") == job.COLUMNS.index("npz2ply_time_s") + 1


def test_e5_feasibility_reproduces_amendment_17_note_3():
    """Amendment 17 Note 3: the five left-out job steps' constants equal E5p's and E4q's committed steps; the module
    reproduces Note 3's per-scene table in kaggle/PREREG_GN.md (Note 1's figures, the five steps, the corrected host
    peaks) to the digit printed, and its pairing: 12 of 21 pairs at the start devices, the same 4 retry-safe pairs."""
    import re

    import e5_feasibility as ef

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    for scene, path in (("train", os.path.join(kg, "gn_e5p", "attempt2", "gn5p", "gn5p_meta_train.json")),
                        ("treehill", os.path.join(kg, "gn_e4q", "gn4q", "gn4q_meta_treehill.json"))):
        steps = json.load(open(path))["steps"]
        for g, by in ef.JOB_HOST_STEPS.items():
            v = [(s["host_rss"]["rss_start_bytes"], s["host_rss"]["rss_peak_bytes"]) for s in steps if s["name"].startswith(g)]
            assert by[scene] == (max(a for a, _ in v), max(b for _, b in v), max(b - a for a, b in v)), (scene, g)
    text = open(os.path.join(kg, "PREREG_GN.md"), encoding="utf-8").read()
    note = text[text.index("### Amendment 17 Note 3"):]
    table = {}
    for line in note.splitlines():
        cells = [c.strip().replace("*", "") for c in line.strip().strip("|").split("|")]
        if len(cells) == 9 and cells[0] in ef.SCENES:
            table[cells[0]] = cells
    assert set(table) == set(ef.SCENES)
    f = ef.feasibility()
    g = lambda x: f"{x / 1e9:.2f}"  # noqa: E731
    for r in f["rows"]:
        c = table[r["scene"]]
        hs = max((k["host_steps_note3"] for k in r["cases"]), key=lambda d: d["npz2ply_"])
        assert c[1] == f"{r['n']:,}"
        assert c[2] == f"{g(r['note1_host_at_start'])} / {g(r['note1_host_cpu'])}", r["scene"]
        assert c[3:8] == [g(hs[s]) for s in ("npz2ply_", "load_ply_", "build_runner", "eval_ii_", "fidelity_")], r["scene"]
        assert c[8] == f"{g(r['host_at_start'])} / {g(r['host_cpu'])}", r["scene"]
    assert sum(p["host_at_start_fits"] for p in f["pairs"]) == 12
    safe = {p["pair"]: round(p["retry_safe"] / 1e9, 2) for p in f["pairs"] if p["retry_safe_fits"]}
    assert safe == {("bonsai", "counter"): 25.16, ("bonsai", "room"): 26.83, ("counter", "kitchen"): 26.87,
                    ("counter", "room"): 26.74}
    for name in ("kitchen-truck", "kitchen-playroom"):
        a, b = name.split("-")
        p = next(p for p in f["pairs"] if p["pair"] == (a, b))
        assert not p["host_at_start_fits"] and p["host_at_start"] > ef.PAIR_LIMIT
    no_margin = ef.host_steps(ef.E4Q_TREEHILL["n"])["npz2ply_"]
    assert round(no_margin / 1e9, 2) == 18.99 and round(ef.host_steps(ef.E5P["n"])["npz2ply_"] / 1e9, 2) == 7.31
    assert re.search(r"18\.99 GB on treehill \(16\.39 measured\)", note.replace("\n", " "))


def test_e5_sessions_reproduce_amendment_17_note_4():
    """Amendment 17 Note 4: kaggle/e5_sessions.json is plan A (each gate scene once; S2 and S3 one lane); every pair of
    scenes that can overlap is retry-safe (Note 1's rule as Note 3 restates it); the per-process split sums to
    Amendment 17 g's scene figures and brackets E5p's measured train processes; Note 4's lane table, per-process high
    ends and overlap peaks in kaggle/PREREG_GN.md are reproduced to the digit printed; every scene starts by 33,780 s and
    every lane ends by 39,180 s at the high end."""
    import itertools
    import re

    import e5_estimate as est
    import e5_feasibility as ef
    import e5_scenes as es

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    A = json.load(open(os.path.join(kg, "e5_sessions.json")))["sessions"]
    assert list(A) == ["S1", "S2", "S3"]
    assert sorted(s for d in A.values() for lane in d["lanes"] for s in lane) == sorted(es.SCENES)
    assert [len(d["lanes"]) for d in A.values()] == [2, 1, 1]
    U = est.units()
    # the split: parts sum to scene_s; E5p's train processes (C3DGS run + its decoding steps) inside low-high
    for s in list(es.SCENES) + ["train"]:
        for e in (0, 1):
            pre, procs = est.scene_parts(s, e, U, 1)
            assert abs(pre + sum(procs) - est.scene_s(s, e, U, 1)) < 1e-6, (s, e)
    meta = json.load(open(est.E5P_TRAIN))
    dec = ("npz2ply_", "load_ply_", "eval_ii_", "fidelity_", "build_runner")
    lo, hi = est.scene_parts("train", 0, U, 1)[1], est.scene_parts("train", 1, U, 1)[1]
    for i, k in enumerate(("j0_p0", "j0_p1", "j-1_p0", "j+1_p0")):
        m = meta["runs"][k + "_a0"]["time_s"] + sum(x.get("time_s", 0) for x in meta["steps"]
                                                    if x["name"].startswith(dec) and k + "_a0" in x["name"])
        assert lo[i] < m < hi[i], (k, lo[i], m, hi[i])
    r = est.cpu_ratios()
    assert max(r, key=r.get) == "eval" and round(est.cpu_ratio(), 5) == 1.01255
    # Note 4's text
    text = open(os.path.join(kg, "PREREG_GN.md"), encoding="utf-8").read()
    note = text[text.index("### Amendment 17 Note 4"):]
    flat = " ".join(note.split())
    DEADLINE, CUTOFF = 39_180, 33_780
    assert DEADLINE == 11.5 * 3600 - 1800 - 420 and CUTOFF == 9.5 * 3600 - 420
    f0 = lambda x: f"{x:,.0f}"  # noqa: E731
    rng = lambda a, b: f"{f0(a)}-{f0(b)}"  # noqa: E731
    table = [[c.strip() for c in line.strip().strip("|").split("|")] for line in note.splitlines()
             if re.match(r"\| S\d \|", line)]
    got = []
    for sid, d in A.items():
        for i, lane in enumerate(d["lanes"]):
            L = [est.lane_times(lane, e, es.START_DEVICE, U) for e in (0, 1)]
            assert all(x["start"] < CUTOFF for x in L[1]["scenes"]) and L[1]["end"] < DEADLINE
            second = rng(L[0]["scenes"][1]["start"], L[1]["scenes"][1]["start"]) if len(lane) > 1 else "-"
            got.append([sid, str(i), ", ".join(lane), second, rng(L[0]["end"], L[1]["end"]), f0(DEADLINE - L[1]["end"])])
    assert table == got, (table, got)
    for s in es.SCENES:
        hs = ", ".join(f0(est.process_high_s(s, i, es.START_DEVICE[s], U)) for i in range(4))
        assert f"{s} {hs}" in flat, s
    # every pair that can overlap in a two-lane session is retry-safe; Note 4's overlap peaks
    f = ef.feasibility()
    pairs = {p["pair"]: p for p in f["pairs"]}
    host = {x["scene"]: (x["host_at_start"], x["host_cpu"]) for x in f["rows"]}
    g = lambda x: f"{x / 1e9:.2f}"  # noqa: E731
    for d in A.values():
        if len(d["lanes"]) < 2:
            continue
        for a, b in itertools.product(*d["lanes"]):
            p = pairs.get((a, b)) or pairs[(b, a)]
            assert p["retry_safe_fits"], (a, b)
            row = (f"| {a} with {b} |", f"| {g(host[a][0] + host[b][0])} | {g(host[a][1] + host[b][0])} | "
                                         f"{g(host[a][0] + host[b][1])} |")
            line = next(x for x in note.splitlines() if x.startswith(row[0]))
            assert line.endswith(row[1]), (line, row)
    # session-hours with setup (17 g's setup_s), checked against the code (Note 4 prints S2's high end as 7.71; 7.70)
    setup = est.estimate(1)["setup_s"]
    hours = {sid: [(max(est.lane_times(l, e, es.START_DEVICE, U)["end"] for l in d["lanes"]) + setup) / 3600
                   for e in (0, 1)] for sid, d in A.items()}
    assert {k: [round(x, 2) for x in v] for k, v in hours.items()} == {"S1": [6.34, 9.37], "S2": [4.32, 7.70],
                                                                         "S3": [5.35, 7.85]}
    assert [round(sum(v[e] for v in hours.values()), 1) for e in (0, 1)] == [16.0, 24.9]
    assert "16.0-24.9 h in all" in flat


def test_e5_deadline_rules_note_4():
    """Amendment 17 Note 4: the guard (a) defers only when the high estimate exceeds the time left; a run is deadline-cut
    (b) only when the deadline, not the 4 h run timeout, set its timeout; cut attempts are invisible to 17 i's attempt
    rules: a cut alone leaves the process deferred (never a stop or a drop, even the first process before any result),
    and a cut rerun does not use up 17 i's one rerun."""
    import e5

    assert e5.deadline_guard(6061.0, 6061.0) is None and e5.deadline_guard(10.0, 5000.0) is None
    assert "deadline guard (Note 4 a)" in e5.deadline_guard(6061.2, 5000.0)
    assert e5.is_deadline_cut({"returncode": "timeout", "deadline_bound": True})
    assert not e5.is_deadline_cut({"returncode": "timeout", "deadline_bound": False})  # the run timeout: 17 i
    assert not e5.is_deadline_cut({"returncode": 0, "deadline_bound": True}) and not e5.is_deadline_cut(None)
    A = lambda device="cuda", oom=False, res=False, miss=False, after=False, cut=False: dict(  # noqa: E731
        device=device, oom=oom, results_exist=res, primary_missing=miss, after_results=after, deadline_cut=cut)
    act = e5.process_action
    cut = A(miss=True, cut=True)
    assert act([cut], True, False)["action"] == "deferred"  # the first process, no result: not stopped
    assert act([cut, cut], True, True)["action"] == "deferred"
    assert act([cut, A(miss=True)], True, False)["action"] == "stop_scene"  # a real failure still follows 17 i
    assert act([A(miss=True, res=True), A(miss=True, after=True, cut=True)], True, False)["action"] == "rerun"
    assert act([A(miss=True, res=True), A(miss=True, after=True, cut=True), A(miss=True, after=True)],
               True, False)["action"] == "done"  # the one rerun, used once
    # a cut CPU retry: the rules ask for the CPU retry again (its kind carries over)
    assert act([A(oom=True), A("cpu", cut=True, miss=True)], True, False)["action"] == "retry_cpu"
    assert act([A(oom=True), A("cpu", cut=True), A("cpu", oom=True)], True, False)["action"] == "drop_scene"
    assert e5.scene_data([{"config": "p0_c3dgs", "status": "ok", "PSNR_ii": "1", "npz_bytes": "2",
                           "deadline_cut": True}])["psnr"] == {}


def _e5_process_ctx(tmp_path, monkeypatch, scene="kitchen", left_s=1e6, session="S1"):
    """A fake ctx for gn_e5_scene.process: no runner; measure_npz and the row record faked; every attempt's C3DGS run
    is ``ctx.fake_runs.pop(0)``, a function of (name, out, report_path) returning the run dict."""
    import time
    import types

    _kaggle_path()
    import gn_e5_scene as job

    monkeypatch.setattr(job.e4pjob, "drop_runner", lambda ctx: None)
    monkeypatch.setattr(job.e4pjob, "measure_npz", lambda ctx, label, npz, with_fidelity=True: (
        {"npz": {"bytes": os.path.getsize(npz)}} if "nopii" in open(npz).read()
        else {"eval_ii": {"psnr": float(open(npz).read())}, "npz": {"bytes": os.path.getsize(npz)}}))

    def row_record(ctx, j, seed, row, k, rep, run, m):
        return {**ctx.common, "config": job.e5.config_name(j, seed, row), "j": j, "process_seed": seed, "row": row,
                "attempt": k, "PSNR_ii": ((m or {}).get("eval_ii") or {}).get("psnr", ""),
                "npz_bytes": ((m or {}).get("npz") or {}).get("bytes", "")}

    monkeypatch.setattr(job.e5pjob, "_row_record", row_record)
    os.makedirs(tmp_path, exist_ok=True)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    cache = tmp_path / "full16.pt"
    cache.write_text("m")
    skips = []
    args = types.SimpleNamespace(session=session, image=f"img-{session}", work_dir=str(work), ogc_impl="ogc",
                                 ogc_clone=None, ogc_device="cpu", deadline=time.time() + 1800.0 + left_s,
                                 reserve_s=1800.0)
    ctx = types.SimpleNamespace(args=args, scene=scene, meta={"processes": {}, "scene_device": "cuda", "deviations": [],
                                                              "steps": []},
                                save=lambda: None, steps=types.SimpleNamespace(skip=lambda n, w: skips.append((n, w))),
                                common={"scene": scene, "session": session, "image": args.image}, runner_state={},
                                deferred_earlier=None, fake_runs=[], skips=skips)
    calls = []

    def c3dgs(name, wa, device, thr):
        calls.append((name, device))
        out = os.path.join(args.work_dir, name)
        return ctx.fake_runs.pop(0)(name, out, os.path.join(args.work_dir, f"{name}_fork_report.json"))

    ctx.calls = calls
    kw = dict(csv_path=str(tmp_path / f"gn5_results_{scene}.csv"), c3dgs=c3dgs, run_oom=lambda run: False,
              start_blocker=lambda: (None, False), full_cache=str(cache))
    return job, ctx, kw


def _fake_ok_run(psnr, missing=()):
    """A finished C3DGS run: every row's .npz written (its content its protocol ii PSNR, or no protocol ii)."""
    def run(name, out, report_path):
        import e5

        rows = {}
        os.makedirs(os.path.join(out, "rows"), exist_ok=True)
        for r in ["c3dgs"] + list(e5.fork_rows("ogc")) + [e5.ft_name(x) for x in e5.FT_ROWS]:
            p = os.path.join(out, "rows", f"{r}.npz")
            open(p, "w").write("nopii" if r in missing else str(psnr))
            rows[r] = {"npz": p, "status": "ok"}
        return {"returncode": 0, "npz": rows["c3dgs"]["npz"], "deadline_bound": False, "timeout_s": 14400.0,
                "wrapper": {"status": "ok", "e4p": {"fork": {"rows": rows, "checks_failed": []}}}}
    return run


def _fake_cut_run(evals):
    """A run the deadline's timeout ended: two rows saved, ``evals`` rows already evaluated by C3DGS, a decoded .ply."""
    def run(name, out, report_path):
        rows = {}
        os.makedirs(os.path.join(out, "rows"), exist_ok=True)
        for r in ("c3dgs", "ogc_plain"):
            p = os.path.join(out, "rows", f"{r}.npz")
            open(p, "w").write("partial")
            rows[r] = {"npz": p, "status": "saved"}
        for r, v in evals.items():
            rows.setdefault(r, {})["c3dgs_eval"] = {"PSNR": v}
        json.dump({"fork": {"rows": rows, "phase": "eval"}}, open(report_path, "w"))
        open(os.path.join(os.path.dirname(out), f"{name}_c3dgs.ply"), "w").write("ply")
        return {"returncode": "timeout", "deadline_bound": True, "timeout_s": 5000.0, "time_s": 5000.0}
    return run


def test_e5_guard_defers_a_process_and_the_scenes_later_ones(tmp_path, monkeypatch):
    """Note 4 a: kitchen's j = 0 seed 0 process (high estimate 6,061 s) with 5,000 s left is deferred, not started, with
    its estimate and the time left; the scene's later processes are deferred with it (17 d's order) though they would
    fit; on the CPU the estimate is x the CPU ratio; with time enough the process starts."""
    import e5
    import e5_estimate as est

    job, ctx, kw = _e5_process_ctx(tmp_path, monkeypatch, left_s=5000.0)
    for i, proc in enumerate(e5.E5_PROCESSES):
        job.process(ctx, proc, first=(i == 0), index=i, **kw)
    assert ctx.calls == []
    P = ctx.meta["processes"]
    d0 = P["j0_p0"]["deferred"]
    assert "deadline guard (Note 4 a)" in d0["reason"] and round(d0["high_s"]) == 6061 and d0["left_s"] < 5000.0
    assert d0["device"] == "cuda" and not P["j0_p0"]["settled"] and P["j0_p0"]["attempts"] == []
    for k in ("j0_p1", "j-1_p0", "j+1_p0"):
        assert "an earlier process of the scene (j0_p0) is deferred" in P[k]["deferred"]["reason"], k
    assert est.process_high_s("kitchen", 2, "cuda") < 5000.0  # j = -1 alone would have fitted
    assert est.process_high_s("kitchen", 0, "cpu") == pytest.approx(est.process_high_s("kitchen", 0, "cuda")
                                                                     * est.cpu_ratio())
    job, ctx, kw = _e5_process_ctx(tmp_path / "b", monkeypatch, left_s=7000.0)
    ctx.fake_runs = [_fake_ok_run(25.0)]
    job.process(ctx, e5.E5_PROCESSES[0], first=True, index=0, **kw)
    assert ctx.calls == [("j0_p0_a0", "cuda")] and ctx.meta["processes"]["j0_p0"]["outcome"] == "done"


def test_e5_deadline_cut_keeps_measured_values_and_its_rerun(tmp_path, monkeypatch):
    """Note 4 b: the scene's first process is cut after two rows were evaluated by C3DGS: the attempt is deadline_cut,
    the two values are kept in its record (report only), its .npz and .ply files listed and deleted, no result exists,
    the scene is neither stopped nor dropped and the process is deferred. A cut attempt's results rows are moved out of
    the CSV into its record, so the verdict's scene_data never sees them. In the next session the process reruns whole
    on the same device; a primary row then missing after results takes 17 i's one rerun, which the cut did not use up;
    the rerun's rows are the scene's."""
    import e5

    job, ctx, kw = _e5_process_ctx(tmp_path, monkeypatch)
    ctx.fake_runs = [_fake_cut_run({"c3dgs": 21.5, "ogc_plain": 21.7})]
    job.process(ctx, e5.E5_PROCESSES[0], first=True, index=0, **kw)
    pr = ctx.meta["processes"]["j0_p0"]
    (att,) = pr["attempts"]
    assert att["deadline_cut"] and att["kind"] == "first" and att["session"] == "S1" and att["n_measured"] == 2
    assert att["kept"]["c3dgs_eval"] == {"c3dgs": {"PSNR": 21.5}, "ogc_plain": {"PSNR": 21.7}}
    assert {f["path"] for f in att["files"]} >= {os.path.join("j0_p0_a0", "rows", "c3dgs.npz"), "j0_p0_a0_c3dgs.ply"}
    assert sorted(att["deleted"]) == sorted([os.path.join("j0_p0_a0", "rows", "c3dgs.npz"),
                                             os.path.join("j0_p0_a0", "rows", "ogc_plain.npz"), "j0_p0_a0_c3dgs.ply"])
    assert not any(os.path.exists(os.path.join(ctx.args.work_dir, p)) for p in att["deleted"])
    assert "deadline-cut (Note 4 b)" in pr["deferred"]["reason"] and not pr["settled"]
    assert not ctx.meta.get("stopped_17i") and not ctx.meta.get("dropped") and not ctx.meta.get("results_exist")
    assert not os.path.exists(kw["csv_path"]) and ctx.meta["deadline_cuts"][0]["n_measured"] == 2
    # a later process of the scene, in the same session, is deferred with it (17 d's order)
    job.process(ctx, e5.E5_PROCESSES[1], first=False, index=1, **kw)
    assert "(j0_p0) is deferred" in ctx.meta["processes"]["j0_p1"]["deferred"]["reason"]
    # a cut attempt's results rows (if any had reached the CSV) are moved into its record
    job.append_row(kw["csv_path"], {"scene": "kitchen", "config": "j-1_p0_c3dgs", "attempt": 0, "session": "S1",
                                    "status": "ok", "PSNR_ii": "30.0", "npz_bytes": "9"})
    job.append_row(kw["csv_path"], {"scene": "kitchen", "config": "j-1_p0_c3dgs", "attempt": 0, "session": "S0",
                                    "status": "ok", "PSNR_ii": "29.0", "npz_bytes": "9"})  # another session's: kept
    ctx.deferred_earlier = None
    ctx.fake_runs = [_fake_cut_run({})]
    job.process(ctx, e5.E5_PROCESSES[2], first=False, index=2, **kw)
    a2 = ctx.meta["processes"]["j-1_p0"]["attempts"][0]
    assert a2["n_measured"] == 1 and a2["kept"]["rows"][0]["PSNR_ii"] == "30.0" and a2["kept"]["rows"][0]["deadline_cut"]
    assert [r["session"] for r in job.read_rows(kw["csv_path"], "kitchen")] == ["S0"]
    # the next session: the first process reruns whole on the same device; 17 i's one rerun is still there
    ctx.args.session, ctx.args.image, ctx.deferred_earlier = "S2", "img-S2", None
    ctx.common.update(session="S2", image="img-S2")
    ctx.fake_runs = [_fake_ok_run(25.0, missing=("ogc_gram",)), _fake_ok_run(26.0)]
    job.process(ctx, e5.E5_PROCESSES[0], first=True, index=0, **kw)
    assert ctx.calls[-2:] == [("j0_p0_a1", "cuda"), ("j0_p0_a2", "cuda")]
    kinds = [(a["attempt"], a["kind"], bool(a.get("deadline_cut")), a["session"]) for a in pr["attempts"]]
    assert kinds == [(0, "first", True, "S1"), (1, "first", False, "S2"), (2, "rerun", False, "S2")]
    assert pr["settled"] and pr["outcome"] == "done" and pr["final_attempt"] == 2 and "deferred" not in pr
    rows = job.read_rows(kw["csv_path"], "kitchen")
    sd = e5.scene_data(rows)
    assert sd["psnr"][(0, 0, "c3dgs")] == 26.0 and sd["psnr"][(0, 0, "ogc_plain")] == 26.0
    assert {r["attempt"] for r in rows if r["config"].startswith("p0_")} == {"2"}
    assert pr["attempts"][0]["kept"]["c3dgs_eval"]["c3dgs"] == {"PSNR": 21.5}  # still in the record, report only
    json.dump(ctx.meta, open(tmp_path / "gn5_meta_kitchen.json", "w"))
    S = job.summarize(str(tmp_path), scenes=["kitchen"])["scenes"]["kitchen"]
    a = S["processes"]["j0_p0"]["attempts"]
    assert [(x["deadline_cut"], x["n_measured"]) for x in a] == [(True, 2), (None, None), (None, None)]
    assert [(c["process"], c["n_measured"]) for c in S["deadline_cuts"]] == [("j0_p0", 2), ("j-1_p0", 1)]


# ------------------------------------------------------------------------------ E6 (PREREG_GN.md Amendment 19)
E6_E5_FILES_SHA256 = {  # sha256 of each file's content at f7716485 (Amendment 19), LF line endings
    "kaggle/e5_scenes.py": "91358c31ca4aec1e1c2b14434f9cb0a58a3b3d2147cc60e9d908a26e723190db",
    "bench/gn/e5.py": "4e444ae6205e283c6257f99d0159d883762daa9294d250951f7db48e3e1e4b5e",
    "bench/gn/e5_verdict.py": "7a939fa713a6b5f4b09f26f6809f73d838e0c97115d16165b6bad70e81ffe6ae",
    "kaggle/gn_e5_scene.py": "2c83bf106645791e242b048b7948de2ab758ee563b0b4aeb98caf529297283bb",
    "bench/gn/e5_estimate.py": "9735a29e0ff6832ce91b1d6a941c730f2b06b23da2243aa19f0a7b8c8689426e",
    "bench/gn/e5_feasibility.py": "e63b9090bf30e933584d03925e9648df5974f44cbfd61b42bd27b14d6d9e6234",
    "kaggle/build_gn_e5_bench.py": "0da014d4ad17b7051c19dc20bf73aa5b29e186efbf6fc6811598266a18950757",
    "kaggle/gn_e5_bench_S1.ipynb": "32f7adbc88868cf4eca3801f6672c6aa124aa8b978c2252bbd5f884420d3eacf",
    "kaggle/gn_e5_bench_S2.ipynb": "ed9927ac8de23d03a247dcfd69137638023b874a36ad5f9ee816629f6de25c03",
    "kaggle/gn_e5_bench_S3.ipynb": "3d72bceebb7c492cf294bfa7030c73f974ec4ed1fa66c82943a7ec0b93aaccf1",
    "kaggle/e5_hooks.py": "3d85ceebc0c4cb8cf7d06e9820105d8497754d9568ea77e684ed09df25066548",
    "kaggle/e5_data.py": "2bb5c397fdfe9d9bbd99d6c421623eff100368a2ec2f2f7299dfdccd88b84dd8",
}


def test_e6_leaves_e5_files_byte_identical():
    """Amendment 19 g: E5's files stay byte-identical to f7716485 (CRLF normalised to LF, as the repository stores
    them)."""
    import hashlib

    repo = os.path.dirname(os.path.dirname(HERE))
    for rel, want in E6_E5_FILES_SHA256.items():
        data = open(os.path.join(repo, *rel.split("/")), "rb").read().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == want, rel


# the only lines in which kaggle/gn_e6_scene.py differs from kaggle/gn_e5_scene.py (Amendment 19 g): the docstring's
# first sentence, the scene module and the estimate (the imports), and the process, row and fine-tuning selection
E6_JOB_DIFF = [
    (1, ('"""E5 (kaggle/PREREG_GN.md Amendment 17 d-j, Amendment 18, Amendment 17 Notes 1 and 2): the gate\'s job, one scene per',
         "process, E5p's job (``gn_e5p_scene.py``) on the seven gate scenes with E5's rules."),
     ('"""E6 (kaggle/PREREG_GN.md Amendment 19 g): E5\'s job copied; only its scene module, its estimate and its process, row',
      "and fine-tuning selection differ (pinned by a test). Below, E5's docstring as it was (files keep E5's gn5_ names).")),
    (56, ("import e5_estimate as est  # noqa: E402  (Note 4 a's guard)", "import e5_scenes as es  # noqa: E402"),
     ("import e6_estimate as est  # noqa: E402  (Note 4 a's guard)", "import e6_scenes as es  # noqa: E402")),
    (212, ('    meta.update(dataset=args.dataset, scene_set="gate", data_factor=args.data_factor, k=K_DEFAULT,',
           "                threshold=e5.THRESHOLD_DEFAULT, processes_planned=[dict(p) for p in e5.E5_PROCESSES],",
           "                rows=list(e5.ROWS), secondary_rows=[e5.OURS_ROW], ogc_metric=dict(e5.ROW_METRIC), lam=e5.LAM,"),
     ('    meta.update(dataset=args.dataset, scene_set=f"E6 part ({es.part_of(scene)})", data_factor=args.data_factor,',
      "                k=K_DEFAULT, threshold=e5.THRESHOLD_DEFAULT, processes_planned=[dict(p) for p in es.processes(scene)],",
      "                rows=es.process_rows(scene, es.processes(scene)[0]), secondary_rows=[], ogc_metric=dict(e5.ROW_METRIC),",
      "                lam=e5.LAM,")),
    (371, ("    for i, proc in enumerate(e5.E5_PROCESSES):",), ("    for i, proc in enumerate(es.processes(scene)):",)),
    (376, ("    wanted = [UNCOMPRESSED] + e5.wanted_configs(e5.E5_PROCESSES, impl=args.ogc_impl)",),
     ("    wanted = [UNCOMPRESSED] + es.wanted_configs(scene, impl=args.ogc_impl)",)),
    (489, ("    rows = e5.process_rows(proc, args.ogc_impl)",), ("    rows = es.process_rows(scene, proc, args.ogc_impl)",)),
    (527, ('        e0.write_json(cfg_path, {"e5": True, "rows": ["c3dgs"] + list(e5.fork_rows(args.ogc_impl)), "j": j,',),
     ('        e0.write_json(cfg_path, {"e5": True, "rows": ["c3dgs"] + list(es.fork_rows(scene, args.ogc_impl)), "j": j,',)),
    (554, ('        primary_missing = any(not (measured.get(r) or {}).get("eval_ii") for r in e5.PRIMARY_ROWS)',),
     ('        primary_missing = any(not (measured.get(r) or {}).get("eval_ii") for r in es.primary_rows(scene))',)),
    (621, ("        sd = e5.scene_data(rows)",), ("        sd = es.scene_data(rows, scene)",)),
    (623, ("        for name, (a, b) in {**e5.PRIMARY_PAIRS, **e5.SECONDARY_BD_PAIRS}.items():",),
     ("        for name, (a, b) in es.summary_pairs(scene).items():",)),
]


def test_gn_e6_scene_diff_is_pinned():
    """Amendment 19 g: kaggle/gn_e6_scene.py is kaggle/gn_e5_scene.py with exactly the lines of ``E6_JOB_DIFF`` changed
    (no line added or removed elsewhere), and the job uses E6's scene module and estimate."""
    import difflib

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    a = open(os.path.join(kg, "gn_e5_scene.py"), encoding="utf-8").read().splitlines()
    b = open(os.path.join(kg, "gn_e6_scene.py"), encoding="utf-8").read().splitlines()
    got = [(i1 + 1, tuple(a[i1:i2]), tuple(b[j1:j2]))
           for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t != "equal"]
    assert got == E6_JOB_DIFF
    import e6_estimate
    import e6_scenes
    import gn_e6_scene as job6

    assert job6.es is e6_scenes and job6.est is e6_estimate and job6.SCENES == e6_scenes.SCENES


def test_e6_scenes_constants_and_selection():
    """kaggle/e6_scenes.py against its sources: flowers' pins and counts from kaggle/gn_e6_flowers/header_read.json
    (its cfg_args: images_4, -r 1, sh_degree 3; 173 cameras of 5025 x 3312, so images_4 at most 1257 x 828, note 1's
    covered size), treehill's from E4q's job, train's from E3p's, part (b)'s from E5's; the start devices and covered
    sizes of note 1 and Note 1; every process fine-tunes; the rows and primary rows per part (Amendment 19 b, c)."""
    import e3p_inria as ei
    import e5
    import e5_scenes as e5s
    import e6_scenes as es
    import gn_e4q_scene as e4qjob

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    hr = json.load(open(os.path.join(kg, "gn_e6_flowers", "header_read.json")))
    assert hr["directory_matches_e3p_pins"] and hr["directory_matches_note_i_and_16i_pins"]
    for kind, p in hr["pins"].items():
        assert es.INRIA_PINS["flowers"][kind] == {**p, "crc32": int(p["crc32"], 16)}, kind
    h = hr["header"]
    assert h["ply_header"]["n_vertex"] == es.N_SPLATS["flowers"] == 3_636_448 and h["ply_header"]["file_size_check"]
    assert {k: h["cfg_args"]["keys"][k] for k in ("images", "resolution", "sh_degree", "eval", "white_background")} == {
        "images": "images_4", "resolution": 1, "sh_degree": 3, "eval": True, "white_background": False}
    assert h["n_cameras"] == 173 and h["distinct_sizes"] == ["5025x3312"]
    assert es.COVERED["flowers"] == (math.ceil(5025 / 4) * math.ceil(3312 / 4), 173) == (1257 * 828, 173)
    assert es.cfg_check(h["cfg_args"]["keys"])["drop_reason"] is None
    assert es.INRIA_PINS["treehill"] == e4qjob.INRIA_PINS["treehill"] and es.INRIA_PINS["train"] == ei.MEMBERS["train"]
    assert all(es.INRIA_PINS[s] == e5s.INRIA_PINS[s] for s in e5s.SCENES)
    assert es.PART_B == tuple(e5s.SCENES) and es.PART_A == ("flowers", "treehill", "train")
    assert {s: es.START_DEVICE[s] for s in es.PART_A} == {"flowers": "cuda", "treehill": "cuda", "train": "cuda"}
    assert all(es.START_DEVICE[s] == e5s.START_DEVICE[s] and es.COVERED[s] == e5s.COVERED[s] for s in e5s.SCENES)
    assert es.COVERED["treehill"] == (1267 * 832, 141) and es.COVERED["train"] == (980 * 545, 301)
    assert {s: (es.DATASET[s], es.DATA_FACTOR[s]) for s in es.PART_A} == {
        "flowers": ("mipnerf360", 4), "treehill": ("mipnerf360", 4), "train": ("tandt", 1)}
    assert [(p["j"], p["seed"], p["device"], p["finetune"]) for p in es.PROCESSES] == [
        (0, 0, None, True), (0, 1, None, True), (-1, 0, None, True), (1, 0, None, True)]
    for s in es.PART_A:
        assert es.fork_rows(s) == e5.fork_rows("ogc") and es.fork_rows(s, "derived") == e5.fork_rows("derived")
        assert es.primary_rows(s) == e5.PRIMARY_ROWS
        assert len(es.wanted_configs(s)) == 4 * 7 and len(es.wanted_configs(s, "derived")) == 4 * 6
    for s in es.PART_B:
        assert es.fork_rows(s) == es.fork_rows(s, "derived") == ("ogc_gram",)
        assert es.process_rows(s, es.PROCESSES[2]) == ["c3dgs", "ogc_gram", "c3dgs_ft", "ogc_gram_ft"]
        assert es.primary_rows(s) == ("c3dgs_ft", "ogc_gram_ft") and len(es.wanted_configs(s)) == 16
    with pytest.raises(ValueError):
        es.part_of("bicycle")


def _note(name):
    text = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "PREREG_GN.md"), encoding="utf-8").read()
    start = text.index(f"### {name}")
    end = text.find("\n### ", start + 4)
    return text[start:end if end > 0 else len(text)]


def test_e6_estimate_reproduces_amendment_19_note_1():
    """Note 1's time table and session plan to the digit printed (bench/gn/e6_estimate.py; kaggle/e6_sessions.json),
    every lane inside both limits; E5's estimate table unchanged afterwards."""
    import e5_estimate as est
    import e6_estimate as e6e

    note = _note("Amendment 19 note 1 (")
    U = e6e.units()
    f0 = lambda x: f"{x:,.0f}"  # noqa: E731
    want = []
    for part, scenes in (("a", ("flowers", "treehill", "train")),
                         ("b", ("bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom"))):
        for s in scenes:
            x = est.cpu_ratio() if s == "drjohnson" else 1.0
            pre, procs = e6e.scene_parts(s, 1, U)
            want.append(f"| ({part}) | {s} | {f0(e6e.scene_s(s, 0, U))} - {f0(e6e.scene_s(s, 1, U))} | {f0(pre * x)} | "
                        + ", ".join(f0(p * x) for p in procs) + " |")
            assert f0(e6e.process_high_s(s, 0, "cpu" if x > 1 else "cuda", U)) == f0(procs[0] * x)
    for line in want:
        assert line in note, line
    flat = " ".join(note.split())
    tot = {p: [sum(e6e.scene_s(s, e, U) for s in sc) for e in (0, 1)] for p, sc in e6e.es.PARTS.items()}
    assert f"part (a) {f0(tot['a'][0])}-{f0(tot['a'][1])} s, part (b) {f0(tot['b'][0])}-{f0(tot['b'][1])} s" in flat
    P = e6e.plan(U)
    assert [(k, v["part"], v["scenes"]) for k, v in P.items()] == [
        ("S1", "b", ["playroom", "counter", "truck"]), ("S2", "b", ["drjohnson", "room"]), ("S3", "b", ["kitchen", "bonsai"]),
        ("S4", "a", ["flowers", "train"]), ("S5", "a", ["treehill"])]
    titles = {"a": "descriptive", "b": "FT-curves"}
    for k, v in P.items():
        assert v["fits"], k
        later = "; ".join(f"{s} {f0(lo)} - {f0(hi)}" for s, (lo, hi) in list(v["starts"].items())[1:]) or "-"
        row = (f"| {k}, ({v['part']}) | E6 OGC {titles[v['part']]} {k} | {', '.join(v['scenes'])} | {later} | "
               f"{f0(v['end'][0])} - {f0(v['end'][1])} | {f0(v['spare'])} | {v['hours'][0]:.2f} - {v['hours'][1]:.2f} |")
        assert row in note, row
    total = [sum(v["hours"][i] for v in P.values()) for i in (0, 1)]
    assert f"{total[0]:.2f}-{total[1]:.2f} session-hours" in flat
    assert "flowers" not in est.SCENES and "treehill" not in est.SCENES  # E5's table is restored


def test_e6_feasibility_reproduces_amendment_19_note_1_and_erratum():
    """Note 1's memory table and its erratum's pair sums (bench/gn/e6_feasibility.py), the miss read from E5's bundle,
    and E5's feasibility inputs restored afterwards."""
    import e5_feasibility as ef
    import e6_feasibility as e6f

    note, err = _note("Amendment 19 note 1 ("), _note("Amendment 19 note 1, erratum")
    flat, eflat = " ".join(note.split()), " ".join(err.split())
    b = e6f.MISSES["bonsai"]
    assert max(e6f.MISSES, key=lambda s: e6f.MISSES[s]["ratio"]) == "bonsai" and round(e6f.MISS, 3) == 1.094
    assert f"{b['measured']:,} bytes against Note 3's {b['note3']:,.0f}" in flat
    g = lambda x: f"{x / 1e9:.2f}"  # noqa: E731
    rows = e6f.feasibility_e6()
    for s in ("flowers", "treehill", "train"):
        r = rows[s]
        k, G = r["cases"][0], r["cases"][0]["gpu"]
        line = (f"| {s}, {k['W']} x {k['H']} | {g(G['cuda_lo'])}-{g(G['cuda_hi'])} / {g(G['cpu_lo'])}-{g(G['cpu_hi'])} | "
                f"{g(G['cuda_colour_reserved'])} / {g(G['cpu_colour_reserved'])} | GPU | "
                f"{g(G['with_e5p_gap']['cuda_colour_reserved'])} | {g(r['host_at_start'])} / "
                f"{g(r['host_at_start'] * e6f.MISS)} | {g(r['host_cpu'])} / {g(r['host_cpu'] * e6f.MISS)} | ")
        assert line in note, line
        assert G["start_device"] == "cuda" and not any(v["flag"] for v in k["job_gpu"].values())
    for s in ("bicycle", "garden", "stump"):
        r = rows[s]
        k, G = r["cases"][0], r["cases"][0]["gpu"]
        line = (f"| {s} | {r['n']:,} | {k['W']} x {k['H']}, {k['views']} | {g(G['cuda_colour_reserved'])} / "
                f"{g(G['cpu_colour_reserved'])} | {g(r['host_at_start'])} / {g(r['host_at_start'] * e6f.MISS)} |")
        assert line in note, line
        assert not G["cpu_fits"]
    P = e6f.pairs_e6()
    for pair, v in P.items():
        assert not v["fits"], pair
    ft, fr, tr_ = P[("flowers", "treehill")], P[("flowers", "train")], P[("treehill", "train")]
    assert f"flowers with treehill {g(ft['start'])} GB ({g(ft['start_miss'])} times 1.094" in eflat
    assert f"flowers with train {g(fr['start'])} GB ({g(fr['start_miss'])};" in eflat
    assert f"treehill with train, {g(tr_['start'])} GB ({g(tr_['start_miss'])})" in eflat
    rs = "bonsai-counter {}, bonsai-room {}, counter-kitchen {}, counter-room {} GB".format(
        *(g(P[p]["retry_safe_miss"]) for p in e6f.RETRY_SAFE))
    assert rs in flat, rs
    assert ef.scene_inputs.__name__ == "scene_inputs"  # E5's inputs restored


def _e6_rows(scene, delta, ft_delta, noise=0.0, drop=(), bytes_scale=1.02):
    """Synthetic results rows for one E6 scene: per point the bytes and PSNR of a curve, the OGC rows ``delta`` above
    (``ft_delta`` above after fine-tuning) at ``bytes_scale`` x the bytes; the seed-1 process shifted by ``noise``."""
    import e5
    import e6_scenes as es

    base = {-1: (2.0e7, 20.40), 0: (1.4e7, 20.20), 1: (1.0e7, 20.00)}
    out = []
    for p in es.processes(scene):
        for r in es.process_rows(scene, p):
            b, q = base[p["j"]]
            ogc = r.startswith("ogc_")
            if r.endswith("_ft"):
                q, b = q + 0.1 + (ft_delta if ogc else 0.0), b * (bytes_scale if ogc else 1.0)
            elif ogc:
                q, b = q + delta, b * bytes_scale
            q += noise * (1 + len(r) % 3) if p["seed"] == 1 else 0.0
            cfg = e5.config_name(p["j"], p["seed"], r)
            if cfg in drop:
                continue
            out.append({"scene": scene, "config": cfg, "status": "ok", "PSNR_ii": str(q), "npz_bytes": str(int(b))})
    return out


def test_e6_verdict_b_paths():
    """Part (b)'s verdict (bench/gn/e6.py, 19 c): P_FT per scene exactly e5.pair_parts' BD-PSNR of ogc_gram_ft against
    c3dgs_ft, E5's criteria (e5.criteria), pass / fail / incomplete (n < 5; a fine-tuned row missing) and a missing P_FT
    entering P_bar as 0; P1 replicated reported, not judged."""
    import e5
    import e6
    import e6_scenes as es

    sc = {s: e6.scene_data(_e6_rows(s, 0.3, 0.06, noise=0.002), s) for s in es.PART_B}
    v = e6.verdict_b(sc)
    ref = e5.pair_parts(sc, "ogc_gram_ft", "c3dgs_ft")
    assert v["primary"]["P"] == ref["P"] and v["primary"]["criteria"] == {
        **e5.criteria(ref["P"], ref["noise"]["SE_noise"]), "P_missing_reason": {}}
    assert v["outcome"] == "pass" and all(x > 0 for x in v["primary"]["P"].values())
    assert v["secondaries"]["P1_replicated"]["criteria_as_description"]["pass"]
    bp = v["secondaries"]["bytes_per_point"]["bonsai"]["j+1_p0"]
    assert bp["after"]["ratio"] == pytest.approx(1.02, abs=1e-6) and bp["after"]["psnr_difference"] == pytest.approx(0.06)
    neg = {s: e6.scene_data(_e6_rows(s, 0.3, -0.06, noise=0.002), s) for s in es.PART_B}
    assert e6.verdict_b(neg)["outcome"] == "fail"
    four = {s: sc[s] for s in es.PART_B[:4]}
    v4 = e6.verdict_b(four)
    assert v4["outcome"] == "incomplete" and "n = 4" in v4["incomplete_reasons"][0]
    miss = dict(sc)
    miss["room"] = e6.scene_data(_e6_rows("room", 0.3, 0.06, noise=0.002, drop=("j+1_p0_ogc_gram_ft",)), "room")
    vm = e6.verdict_b(miss)
    assert vm["outcome"] == "incomplete" and vm["missing_primary_rows"] == {"room": ["j+1_p0_ogc_gram_ft"]}
    far = dict(sc)  # no shared byte range: P_FT missing, entering P_bar as 0
    far["truck"] = e6.scene_data(_e6_rows("truck", 0.3, 0.06, noise=0.002, bytes_scale=3.0), "truck")
    c = e6.verdict_b(far)["primary"]["criteria"]
    assert c["P"]["truck"] is None and c["P_missing"] == ["truck"] and c["n_positive"] == 6
    assert c["P_bar"] == pytest.approx(sum(x for x in c["P"].values() if x is not None) / 7)


def test_e6_reader_a_predictions():
    """Part (a)'s reader (19 b): per scene P1, P2 and the fine-tuned pair's BD-PSNR, the three predictions checked
    (not judged), "not checkable" where a value is missing; no verdict key."""
    import e6

    rows = _e6_rows("flowers", 0.3, 0.06, noise=0.002)
    r = e6.reader_scene(e6.scene_data(rows, "flowers"), "flowers", rows)
    assert r["predictions"] == {"P1_positive": True, "P2_positive": False, "ft_below_P1": True}  # ogc_scalar = ogc_gram
    assert r["values"]["P_FT"] < r["values"]["P1"] and not r["missing_rows"] and "outcome" not in r
    gone = [x for x in rows if not x["config"].endswith("ogc_gram_ft")]
    r2 = e6.reader_scene(e6.scene_data(gone, "flowers"), "flowers", gone)
    assert r2["values"]["P_FT"] is None and r2["predictions"]["ft_below_P1"] == e6.NOT_CHECKABLE


def test_e6_notebooks_rebuild_and_name_their_session():
    """kaggle/build_gn_e6_bench.py: the five committed notebooks equal the builder's output; titles "E6 OGC FT-curves
    S1-S3" and "E6 OGC descriptive S4-S5", PART per e6_sessions.json, E6_bundle_S#.zip under gn6/, E6's job and scene
    module; "E3p INRIA pilot" attached only where train runs; every code cell compiles."""
    import build_gn_e6_bench as b6

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    plan = json.load(open(os.path.join(kg, "e6_sessions.json")))["sessions"]
    assert b6.SESSIONS == ("S1", "S2", "S3", "S4", "S5")
    for s in b6.SESSIONS:
        nb = {"cells": b6.cells_for(s),
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        assert open(os.path.join(kg, f"gn_e6_bench_{s}.ipynb"), encoding="utf-8").read() == json.dumps(
            nb, indent=1, ensure_ascii=False) + "\n", s
        part = plan[s]["part"]
        t = f"E6 OGC {'FT-curves' if part == 'b' else 'descriptive'} {s}"
        md = nb["cells"][0]["source"]
        assert md.startswith(f"# {t}") and f"Kaggle notebook title: **{t}**" in md
        assert ('"E3p INRIA pilot"' in md) == ("train" in plan[s]["lanes"][0])
        code = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile(c["source"], s, "exec")
        assert f'SESSION = "{s}"' in code and f'PART = "{part}"' in code
        assert 'BUNDLE = f"{WORK}/E6_bundle_{SESSION}"' in code and 'arc="gn6"' in code
        assert "kaggle/gn_e6_scene.py" in code and "import e6_scenes as es" in code and "gn_e5_scene" not in code
        assert '"e6": True, "part": PART' in code and "e5_sessions" not in code


# ------------------------------------------------------------------------------ E7 (PREREG_GN.md Amendment 20)
E7_HOOKS_BASE = "2d8056ec"  # Amendment 20 note 1: the last commit before E7's code; e4p_hooks.py as E4p-E6 ran it
# Amendment 20 k: the only lines in which kaggle/e4p_hooks.py differs from E7_HOOKS_BASE's (stripped): the docstring's
# step (c), the two hook calls in the fine-tuning branch, the two hook methods, which do nothing, and install's branch
# for a config that says "e7" (E7's class; E4q's and E5's branches unchanged)
E7_E4P_HOOKS_DIFF = [
    (26, ("row installed, C3DGS's ``finetune`` with 5,000 iterations, saved, evaluated; (d) row 1's saved state put back,",
          "and row 1's metrics returned, so ``compress.py`` writes ``results.json`` as usual."),
     ("row installed, C3DGS's ``finetune`` with 5,000 iterations, saved, evaluated (Amendment 20 k: the opt-in per-row",
      "hooks ``ft_before_finetune`` and ``ft_before_save`` around it, which do nothing here); (d) row 1's saved state",
      "put back, and row 1's metrics returned, so ``compress.py`` writes ``results.json`` as usual.")),
    (462, (), ("self.ft_before_finetune(g, row, rec)",)),
    (478, (), ("self.ft_before_save(g, row, rec)",)),
    (506, (), ("", "# ------------------------------------------------------------------ Amendment 20 k: the per-row fine-tuning hook",
               "def ft_before_finetune(self, g, row: str, rec: Dict) -> None:",
               '"""Called for each fine-tuned row after its restore and install and before C3DGS\'s ``finetune``. It does',
               "nothing here (E4p, E4q, E5 and E6 are unchanged); E7's hooks (``kaggle/e7_hooks.py``) set the row's arm.\"\"\"",
               "", "def ft_before_save(self, g, row: str, rec: Dict) -> None:",
               '"""Called for each fine-tuned row just before its save, after Amendment 18 note 2\'s record; an exception fails',
               "the row. It does nothing here; E7's hooks run their guard and logs.\"\"\"")),
    (537, (), ("elif cfg.get(\"e7\"):  # E7's fork (Amendment 20 d), E5's with its arms: kaggle/e7_hooks.py", "import e7_hooks",
               "", "cls = e7_hooks.E7Hooks")),
]


def _git_show(commit, rel):
    import subprocess

    repo = os.path.dirname(os.path.dirname(HERE))
    return subprocess.run(["git", "-C", repo, "show", f"{commit}:{rel}"], capture_output=True, text=True,
                          check=True).stdout


def _hooks_at_base(tmp_path):
    """``ForkHooks`` and ``E5Hooks`` with ``kaggle/e4p_hooks.py`` as it was at ``E7_HOOKS_BASE`` (``e5_hooks.py`` loaded
    afresh on top of it), as fresh modules; the current modules are left in ``sys.modules``."""
    import importlib.util

    d = tmp_path / "base_kaggle"
    d.mkdir()
    (d / "e4p_hooks.py").write_text(_git_show(E7_HOOKS_BASE, "kaggle/e4p_hooks.py"), encoding="utf-8")

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    saved = sys.modules.get("e4p_hooks")
    try:
        old = load("e4p_hooks", str(d / "e4p_hooks.py"))
        sys.modules["e4p_hooks"] = old  # e5_hooks' "import e4p_hooks" binds to it
        old5 = load("e5_hooks_at_base", os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "e5_hooks.py"))
    finally:
        if saved is not None:
            sys.modules["e4p_hooks"] = saved
        else:
            sys.modules.pop("e4p_hooks", None)
    return old.ForkHooks, old5.E5Hooks


_E7_VOLATILE = ("cost", "time_s", "host", "traceback", "wall_s")


def _fork_outputs(tmp_path, rep):
    """A fork's report without times, host RSS and its own directory, and every saved ``.npz``'s arrays (row 1's is
    ``compress.py``'s own)."""
    root = str(tmp_path)
    text = json.dumps(rep, default=str)
    for r in (root, root.replace("\\", "\\\\"), root.replace("\\", "/")):
        text = text.replace(r, "<root>")

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in _E7_VOLATILE}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    arrays = {}
    for row, r in rep["fork"]["rows"].items():
        p = r.get("npz")
        p = os.path.join(root, "out", "point_cloud", "iteration_30000", "point_cloud.npz") if row == "c3dgs" else p
        if p and os.path.exists(p):
            with np.load(p) as z:
                arrays[row] = {k: z[k].tobytes() for k in sorted(z.files)}
    return strip(json.loads(text)), arrays


def test_e7_e4p_hooks_hook_changes_nothing_for_e4p_e5_e6(tmp_path, monkeypatch):
    """Amendment 20 k: kaggle/e4p_hooks.py gains only the opt-in per-row hook and install's "e7" branch (its diff
    against E7_HOOKS_BASE pinned).
    E4p's fork (rows 1-5 and their fine-tuning), E5's (c3dgs, OGC's three rows and ogc_gram_ours, j = 0 fine-tuning)
    and E6's part (b) fork (c3dgs, ogc_gram, both fine-tuned) on the CPU stand-in give bit-identical saved arrays and
    reports (without times, host RSS and paths) with E7_HOOKS_BASE's e4p_hooks.py and with the current one. Their dry
    runs' paths are unchanged: the hook's two methods do nothing, and no class E4p-E6 use overrides them."""
    import difflib
    import types

    import e4p_hooks
    import e4q_hooks
    import e5_hooks

    a = _git_show(E7_HOOKS_BASE, "kaggle/e4p_hooks.py").splitlines()
    b = open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle", "e4p_hooks.py"), encoding="utf-8").read().splitlines()
    got = [(i1 + 1, tuple(x.strip() for x in a[i1:i2]), tuple(x.strip() for x in b[j1:j2]))
           for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t != "equal"]
    assert got == E7_E4P_HOOKS_DIFF
    for cls in (e4p_hooks.ForkHooks, e4q_hooks.E4qHooks, e5_hooks.E5Hooks):
        for name in ("ft_before_finetune", "ft_before_save"):
            assert getattr(cls, name) is getattr(e4p_hooks.ForkHooks, name), (cls, name)
    rec, t = {"x": 1}, torch.ones(2)
    g = types.SimpleNamespace(_features_dc=t)
    assert e4p_hooks.ForkHooks.ft_before_finetune(None, g, "c3dgs", rec) is None
    assert e4p_hooks.ForkHooks.ft_before_save(None, g, "c3dgs", rec) is None
    assert rec == {"x": 1} and vars(g) == {"_features_dc": t} and torch.equal(t, torch.ones(2))
    OldFork, OldE5 = _hooks_at_base(tmp_path)
    assert OldFork is not e4p_hooks.ForkHooks and not hasattr(OldFork, "ft_before_save")
    e5cfg = lambda d, rows: {"e5": True, "rows": rows, "j": 0, "threshold": 6e-7, "seed": 0,  # noqa: E731
                             "ogc": {"clone": str(d / "ogc"), "device": "cpu", "chunk": 25000, "lam": 1e-3, "impl": "ogc"}}
    cases = {"E4p": (OldFork, e4p_hooks.ForkHooks, ("c3dgs", "ogc", "gnvq_cv"), lambda d: {}),
             "E5": (OldE5, e5_hooks.E5Hooks, ("c3dgs", "ogc_gram"),
                    lambda d: e5cfg(d, ["c3dgs", "ogc_plain", "ogc_scalar", "ogc_gram", "ogc_gram_ours"])),
             "E6": (OldE5, e5_hooks.E5Hooks, ("c3dgs", "ogc_gram"), lambda d: e5cfg(d, ["c3dgs", "ogc_gram"]))}
    for case, (old_cls, new_cls, ft_rows, extra) in cases.items():
        out = {}
        for which, cls in (("base", old_cls), ("now", new_cls)):
            d = tmp_path / case / which
            d.mkdir(parents=True)
            _, rep = _fork_in_process(d, monkeypatch, hooks_cls=cls, ft_rows=ft_rows, cfg_extra=extra(d))
            assert rep["fork"]["phase"] == "done" and rep["fork"]["checks_failed"] == [], case
            assert [r for r, v in rep["fork"]["rows"].items() if r.endswith("_ft") and v.get("status") != "ok"] == [], case
            out[which] = _fork_outputs(d, rep)
        assert out["base"][1] == out["now"][1] and len(out["now"][1]) >= 4, case
        assert out["base"][0] == out["now"][0], case


def test_e7_scenes_processes_rows_and_arms():
    """kaggle/e7_scenes.py against Amendment 20 c, d, f and note 1: E5's seven scenes and constants; the six processes
    in c's order with their halves; the rows per process (66 configs per scene); the arm table of d; the primary rows of
    f's completeness (none in j-1_p1 and j+1_p1); the fork config's flags."""
    import e5
    import e5_scenes as e5s
    import e7_scenes as es

    assert es.SCENES == tuple(e5s.SCENES) and es.START_DEVICE == e5s.START_DEVICE and es.COVERED == e5s.COVERED
    assert es.INRIA_PINS == e5s.INRIA_PINS and es.DATA_FACTOR == e5s.DATA_FACTOR and es.TITLE == "E7 OGC FT-dissection"
    keys = [es.process_key(p) for p in es.PROCESSES]
    assert keys == ["j-1_p0", "j0_p0", "j+1_p0", "j0_p1", "j-1_p1", "j+1_p1"]
    assert [(p["full"], p["replicate"], p["half"]) for p in es.PROCESSES] == [
        (True, False, 0), (True, True, 0), (True, False, 0), (True, False, 1), (False, False, 1), (False, False, 1)]
    assert [i for i, _ in es.half_processes("room", (0,))] == [0, 1, 2]
    assert [i for i, _ in es.half_processes("room", (1,))] == [3, 4, 5]
    assert es.parse_halves("0,1") == (0, 1) and es.parse_halves("1") == (1,)
    with pytest.raises(ValueError):
        es.parse_halves("2")
    with pytest.raises(ValueError):
        es.half_processes("flowers")
    full, rep, part = es.PROCESSES[0], es.PROCESSES[1], es.PROCESSES[4]
    arms = ["c3dgs_ft", "ogc_gram_ft", "c3dgs_ft_g", "ogc_gram_ft_g", "c3dgs_ft_cg", "ogc_gram_ft_cg", "c3dgs_ft_k",
            "ogc_gram_ft_k", "c3dgs_ft_o", "ogc_gram_ft_o"]
    assert es.process_rows("room", full) == ["c3dgs", "ogc_gram", "c3dgs_own", "ogc_gram_own"] + arms
    assert es.process_rows("room", rep) == es.process_rows("room", full) + ["c3dgs_ft_r2", "ogc_gram_ft_r2"]
    assert es.process_rows("room", part) == ["c3dgs", "ogc_gram", "c3dgs_ft", "ogc_gram_ft"]
    cfgs = es.wanted_configs("room")
    assert len(cfgs) == len(set(cfgs)) == 3 * 14 + 16 + 2 * 4 == 66
    assert "p0_ogc_gram_ft_r2" in cfgs and "j-1_p1_c3dgs_ft" in cfgs and "j-1_p1_c3dgs_ft_g" not in cfgs
    assert es.primary_rows("room", full) == ("c3dgs", "ogc_gram", "c3dgs_ft", "ogc_gram_ft", "c3dgs_ft_g",
                                             "ogc_gram_ft_g", "c3dgs_ft_cg", "ogc_gram_ft_cg")
    assert es.primary_rows("room", part) == ()
    assert {a: (v["grid"], v["zero_rows"], v["no_grad"]) for a, v in es.ARMS.items()} == {
        "R": (None, None, ()), "G": ("pre", None, ()), "CG": ("pre", "codewords", ()),
        "K": ("pre", "kept", ("_opacity", "_scaling", "_rotation", "_scaling_factor", "_xyz")),
        "O": ("own", None, ()), "R2": (None, None, ())}
    assert es.arm_of("ogc_gram_ft_cg") == ("ogc_gram", "CG") and es.method_of("c3dgs_own") == "c3dgs"
    assert es.fork_flags(full) == {"e7": True, "own_rows": ["c3dgs_own", "ogc_gram_own"]}
    assert es.fork_flags(part) == {"e7": True, "own_rows": []} and es.fork_rows("room") == ("ogc_gram",)
    pairs = es.summary_pairs("room")
    assert pairs["BD_CG"] == ("ogc_gram_ft_cg", "c3dgs_ft_cg") and pairs["P1"] == e5.PRIMARY_PAIRS["P1"]


def test_e7_own_grid_is_torchs_qparams_and_clamps_nothing():
    """20 d: the own grid is torch's min/max qparams for qint8, per-tensor affine, computed without a quantizer module
    (equal to MinMaxObserver's in every case); under it no table value is clamped (each lies at most half a step past
    the representable range, so its fake-quantization error is at most half a step); set into a FakeQuantize, an
    observer that sees the same table keeps it (so C3DGS's evaluation of an *_own row keeps its grid)."""
    import e7_hooks

    gen = torch.Generator().manual_seed(3)
    cases = [torch.randn(300, 15, 3, generator=gen) * 0.2, torch.rand(50, 1, 3, generator=gen) + 0.3,
             -torch.rand(50, 1, 3, generator=gen) - 0.1, torch.zeros(4, 1, 3)]
    big = torch.randn(400, 15, 3, generator=gen) * 0.05
    big[0, 0, 0], big[1, 3, 2] = 2.7, -1.9  # far outliers
    cases.append(big)
    for x in cases:
        scale, zp, mn, mx = e7_hooks.own_qparams(x)
        obs = torch.ao.quantization.MinMaxObserver(dtype=torch.qint8)
        obs(x)
        s_ref, z_ref = obs.calculate_qparams()
        assert torch.equal(scale, s_ref) and torch.equal(zp, z_ref.to(zp.dtype)), (scale, s_ref, zp, z_ref)
        s, z = float(scale), int(zp)
        log = e7_hooks.grid_log(x, s, z)
        assert log["max_steps_beyond"] <= 0.5 + 1e-6, log
        fq = torch.fake_quantize_per_tensor_affine(x, s, z, -128, 127)
        assert float((fq - x).abs().max()) <= s / 2 * (1 + 1e-5)
        qa = torch.ao.quantization.FakeQuantize(dtype=torch.qint8)
        e7_hooks.set_grid(qa, scale, zp, mn, mx)
        before = (qa.scale.clone(), qa.zero_point.clone())
        qa(x)  # the observer on: it sees the same table
        assert torch.equal(qa.scale, before[0]) and torch.equal(qa.zero_point, before[1])


def test_e7_adam_leaves_zero_gradient_rows_bit_identical():
    """20 d: C3DGS's Adam (a new one per fine-tuning, eps 1e-15) with a gradient hook zeroing rows [:K] leaves those
    rows bit-identical over many steps while the others train; a tensor with requires_grad_(False) in its group is not
    touched."""
    import e7_hooks

    gen = torch.Generator().manual_seed(5)
    K = 7
    table = torch.nn.Parameter(torch.randn(20, 15, 3, generator=gen))
    other = torch.nn.Parameter(torch.randn(20, 1, generator=gen))
    t0, o0 = table.detach().clone(), other.detach().clone()
    h = table.register_hook(e7_hooks._zero_rows(slice(0, K)))
    other.requires_grad_(False)
    opt = torch.optim.Adam([{"params": [table], "lr": 0.0025 / 20}, {"params": [other], "lr": 0.05}], lr=0.0,
                           eps=1e-15)
    for i in range(30):
        loss = ((table * (1 + i % 3)) ** 2).sum() + (table.sum(1) * other.unsqueeze(-1)).sum()
        loss.backward()
        opt.step()
        opt.zero_grad()
    h.remove()
    assert torch.equal(table.detach()[:K], t0[:K]) and not torch.equal(table.detach()[K:], t0[K:])
    assert torch.equal(other.detach(), o0) and other.grad is None


def _e7_fork(tmp_path, monkeypatch, proc_index=1, hooks_cls=None):
    """E7's fork in this process on the stand-in with its gradient fine-tuning (E7_FAKE_FINETUNE=1): process
    ``e7_scenes.PROCESSES[proc_index]`` (default j0_p0: every arm and the replicate)."""
    import e7_hooks
    import e7_scenes as es

    monkeypatch.setenv("E7_FAKE_FINETUNE", "1")
    proc = es.PROCESSES[proc_index]
    extra = {"e5": True, **es.fork_flags(proc), "rows": ["c3dgs"] + list(es.FORK_ROWS), "j": proc["j"],
             "threshold": 6e-7, "seed": proc["seed"],
             "ogc": {"clone": str(tmp_path / "ogc"), "device": "cpu", "chunk": 25000, "lam": 1e-3, "impl": "ogc"}}
    return _fork_in_process(tmp_path, monkeypatch, hooks_cls=hooks_cls or e7_hooks.E7Hooks, ft_rows=es.ft_rows(proc),
                            cfg_extra=extra)


def test_e7_fork_arms_on_the_stand_in(tmp_path, monkeypatch):
    """E7's arms on the CPU stand-in (its fine-tuning by gradients through the fake quantizers): every row of j0_p0
    saved and ok, every guard passing honestly; a frozen grid (G, CG, K) is bit-identical at the save to the restored
    pre-fine-tuning grid, while R's moved; O saves with its own grid, equal to the *_own row's; the saved .npz show CG's
    codewords and K's kept rows and opacity exactly as before fine-tuning (against the unfine-tuned row's file); the own
    grid clamps nothing; K's requires_grad is back for the next row; the logs of e are present. j-1_p1's process has
    arm R only and no *_own row."""
    import e7_scenes as es

    hooks, rep = _e7_fork(tmp_path, monkeypatch)
    fr = rep["fork"]
    rows = fr["rows"]
    assert fr["phase"] == "done" and fr["checks_failed"] == [] and fr["e7"]["own_rows"] == ["c3dgs_own", "ogc_gram_own"]
    want = [r for r in es.process_rows("room", es.PROCESSES[1]) if r != "c3dgs"]
    assert all(rows[r].get("status", "ok") == "ok" and os.path.exists(rows[r]["npz"]) for r in want), \
        {r: rows[r].get("status") for r in want}
    npz = {r: dict(np.load(rows[r]["npz"])) for r in want}
    npz["c3dgs"] = dict(np.load(str(tmp_path / "out" / "point_cloud" / "iteration_30000" / "point_cloud.npz")))
    for r in es.ft_rows(es.PROCESSES[1]):
        m, arm = es.arm_of(r)
        e = rows[r]["e7"]
        K = e["K"]
        assert rows[r]["frozen_changed"] == {} and e["arm"] == arm and e["method"] == m, r
        assert rows[r]["labels_survived"], r
        assert set(e["table_vs_grid"]) == {"pre", "saved"} and set(e["table_vs_grid"]["pre"]) == {"codewords", "kept"}
        assert set(e["geometry_qa_at_save"]) == {"opacity_qa", "scaling_qa", "scaling_factor_qa", "rotation_qa"}
        assert set(e["scale_after_over_before"]) == {"dc", "rest"}
        assert all(e["requires_grad_at_start"].values()), (r, e["requires_grad_at_start"])  # K's flags restored
        qa = rows[r]["qa_at_save"]
        if arm in ("G", "CG", "K"):
            assert qa == e["qa_pre"] and e["observer_enabled"] == {"features_dc_qa": 0, "features_rest_qa": 0}, r
            assert "colour grids" in e["frozen"], r
        elif arm == "O":
            own = rows[f"{m}_own"]["own_grid"]
            assert (qa["dc_scale"], qa["dc_zero_point"], qa["rest_scale"], qa["rest_zero_point"]) == (
                own["dc"]["scale"], own["dc"]["zero_point"], own["rest"]["scale"], own["rest"]["zero_point"]), r
            assert e["own_grid"]["dc"]["scale"] == own["dc"]["scale"] and e["frozen"] == ["colour grids"], r
        else:
            assert qa != e["qa_pre"] and e["frozen"] == [] and e["observer_enabled"]["features_dc_qa"] == 1, r
        base = npz[m]
        for part in ("features_dc", "features_rest"):
            if arm == "CG":
                assert np.array_equal(npz[r][part][:K], base[part][:K]), (r, part)
            if arm == "K":
                assert np.array_equal(npz[r][part][K:], base[part][K:]), (r, part)
        if arm in ("R", "R2", "G"):  # the DC rows move by about a grid step here (the AC rows' learning rate is 1/20)
            assert not np.array_equal(npz[r]["features_dc"], base["features_dc"]), r
        if arm == "K":
            assert np.array_equal(npz[r]["opacity"], base["opacity"]), r
            assert e["no_grad"] == ["_opacity", "_scaling", "_rotation", "_scaling_factor", "_xyz"]
            assert sorted(e["frozen"]) == sorted(["colour grids", f"_features_dc[{K}:]", f"_features_rest[{K}:]"]
                                                 + e["no_grad"])
        if arm == "CG":
            assert sorted(e["frozen"]) == sorted(["colour grids", f"_features_dc[:{K}]", f"_features_rest[:{K}]"])
    assert not np.array_equal(npz["c3dgs_ft"]["opacity"], npz["c3dgs"]["opacity"])  # R trains the opacity
    order = es.ft_rows(es.PROCESSES[1])  # K's requires_grad_(False) is gone in the row after each K row
    for k in ("c3dgs_ft_k", "ogc_gram_ft_k"):
        nxt = order[order.index(k) + 1]
        assert rows[k]["e7"]["no_grad"] and all(rows[nxt]["e7"]["requires_grad_at_start"].values()), (k, nxt)
    for own in ("c3dgs_own", "ogc_gram_own"):
        g = rows[own]["own_grid"]
        for block in ("codewords", "kept"):
            for part in ("dc", "rest"):
                assert g["table_vs_grid"][block][part]["max_steps_beyond"] <= 0.5 + 1e-6, (own, block, part)
        assert rows[own]["qa_at_save"]["rest_scale"] == g["rest"]["scale"]
        assert g["rest"]["step_ratio"] == pytest.approx(g["rest"]["scale"] / g["rest"]["shared_scale"])
        assert rows[own]["table_range"]["dc"]["scale"] == g["dc"]["scale"]
        assert float(npz[own]["features_rest_scale"].reshape(-1)[0]) == pytest.approx(g["rest"]["scale"])
    assert hooks.fork_rows == ("ogc_gram", "c3dgs_own", "ogc_gram_own")
    (tmp_path / "p").mkdir()
    _, rep2 = _e7_fork(tmp_path / "p", monkeypatch, proc_index=4)
    assert sorted(rep2["fork"]["rows"]) == ["c3dgs", "c3dgs_ft", "ogc_gram", "ogc_gram_ft"]
    assert all(rep2["fork"]["rows"][r]["status"] == "ok" for r in ("c3dgs_ft", "ogc_gram_ft"))


def test_e7_guard_fails_when_a_frozen_value_is_moved_by_hand(tmp_path, monkeypatch):
    """20 e's inverted guard: with one frozen value moved by hand after the fine-tuning (G and O: a colour grid's
    buffer; CG: a codeword; K: a kept row and the opacity), every such row fails, with frozen_changed naming what moved
    and no .npz; R's and the replicate's rows (j0_p0), whose frozen set is empty, pass although their opacity was moved
    too."""
    import e7_hooks

    class Mover(e7_hooks.E7Hooks):
        def ft_before_save(self, g, row, rec):
            arm, K = self._arm["info"]["arm"], self._arm["info"]["K"]
            with torch.no_grad():
                if arm == "G":
                    g.features_rest_qa.scale.mul_(1.5)
                elif arm == "O":
                    g.features_dc_qa.zero_point.add_(1)
                elif arm == "CG":
                    g._features_dc[0] += 1e-3
                elif arm == "K":
                    g._features_rest[K] += 1e-3
                    g._opacity[0] += 1e-3
                else:
                    g._opacity[0] += 1e-3
            return super().ft_before_save(g, row, rec)

    _, rep = _e7_fork(tmp_path, monkeypatch, proc_index=1, hooks_cls=Mover)
    rows = rep["fork"]["rows"]
    want = {"G": ["colour grids"], "O": ["colour grids"], "CG": ["_features_dc[:16]"],
            "K": ["_features_rest[16:]", "_opacity"]}
    for m in ("c3dgs", "ogc_gram"):
        for arm, moved in want.items():
            r = rows[f"{m}_ft_{arm.lower()}"]
            assert r["status"] == "failed" and "inverted guard" in r["error"] and "npz" not in r, (m, arm, r.get("error"))
            assert sorted(r["frozen_changed"]) == moved, (m, arm, r["frozen_changed"])
        for ok in (f"{m}_ft", f"{m}_ft_r2"):
            assert rows[ok]["status"] == "ok" and rows[ok]["frozen_changed"] == {} and os.path.exists(rows[ok]["npz"]), ok
    assert list(rows["c3dgs_ft_g"]["frozen_changed"]["colour grids"]) == ["features_rest_qa.scale"]


def test_e7_install_picks_e7s_hooks(tmp_path, monkeypatch):
    """kaggle/e4p_hooks.install: a fork config with "e7" (and E5's "e5") gets E7's class; "e5" alone E5's."""
    import e4p_hooks
    import e5_hooks
    import e7_hooks

    made = []

    def fake(name):
        class F:
            def __init__(self, **k):
                made.append(name)

            def install(self):
                return self

        return F

    monkeypatch.setattr(e7_hooks, "E7Hooks", fake("e7"))
    monkeypatch.setattr(e5_hooks, "E5Hooks", fake("e5"))
    for flags, want in (({"e5": True, "e7": True}, "e7"), ({"e5": True}, "e5")):
        p = tmp_path / f"{want}.json"
        p.write_text(json.dumps(flags))
        e4p_hooks.install(fork=str(p))
        assert made[-1] == want


def test_e7_estimate_reproduces_amendment_20_note_1():
    """Amendment 20 note 1's time table, split and session plan to the digit printed (bench/gn/e7_estimate.py,
    kaggle/e7_sessions.json): every scene split; each half alone fits, no seed-0 half fits beside any other half, the
    seed-1 halves need four sessions; the plan is note 1's rule (seed-0 halves longest first; the seed-1 packing with the
    most spare in its tightest session, tightest first, the longer half first); both of Note 4's limits met; the totals,
    the per-row figures and E6's context line; E5's estimate table unchanged afterwards."""
    import itertools

    import e5_estimate as est
    import e6_estimate as e6e
    import e7_estimate as e7e

    note = _note("Amendment 20 note 1 (")
    flat = " ".join(note.split())
    U = e7e.units()
    f0 = lambda x: f"{x:,.0f}"  # noqa: E731
    for s in e7e.GATE:
        pre, procs = e7e.scene_parts(s, 1, U)
        x = e7e.cpu_x(s)
        line = (f"| {s} | {f0(e7e.scene_s(s, 0, U))} - {f0(e7e.scene_s(s, 1, U))} | {f0(pre * x)} | "
                + ", ".join(f0(p * x) for p in procs)
                + f" | {f0(e7e.half_s(s, 0, 0, U))} - {f0(e7e.half_s(s, 0, 1, U))} | "
                f"{f0(e7e.half_s(s, 1, 0, U))} - {f0(e7e.half_s(s, 1, 1, U))} |")
        assert line in note, line
        dev = "cpu" if x > 1 else "cuda"
        assert [f0(e7e.process_high_s(s, i, dev, U)) for i in range(6)] == [f0(p * x) for p in procs]
        assert abs(e7e.half_s(s, 0, 1, U) + e7e.half_s(s, 1, 1, U) - e7e.scene_s(s, 1, U) - pre * x) < 1e-6
    assert all(e7e.split(U).values())
    h0 = {s: e7e.half_s(s, 0, 1, U) for s in e7e.GATE}
    h1 = {s: e7e.half_s(s, 1, 1, U) for s in e7e.GATE}
    assert max(list(h0.values()) + list(h1.values())) < e7e.DEADLINE_S
    assert min(h0.values()) + min(h1.values()) > e7e.DEADLINE_S
    assert sum(h1.values()) > 3 * e7e.DEADLINE_S == 117_540
    assert f"shortest seed-0 half ({f0(min(h0.values()))} s) and the shortest seed-1 half ({f0(min(h1.values()))} s)" in flat
    assert f"The seed-1 halves**, {f0(sum(h1.values()))} s in all at the high end" in flat
    ft = [e6e.extra_ft_row_s(s, e, U) for s in e7e.GATE for e in (0, 1)]
    own = [e7e.own_row_s(s, e, U) for s in e7e.GATE for e in (0, 1)]
    assert f"That is {f0(min(ft))}-{f0(max(ft))} s per row by scene" in flat
    assert f"decoded-row steps, {f0(min(own))}-{f0(max(own))} s per row by scene" in flat
    J = e7e.e6_jobs()
    lo, hi = [J[s]["of_low"] for s in J], [J[s]["of_high"] for s in J]
    assert f"came in at {min(lo):.2f}-{max(lo):.2f} of E6's model's low end and {min(hi):.2f}-{max(hi):.2f} of its high" in flat
    # the plan: note 1's rule
    P = e7e.plan(U)
    assert list(P) == [f"S{i}" for i in range(1, 12)] and all(v["fits"] for v in P.values())
    seed0 = [v["entries"] for k, v in P.items() if all(h == 0 for _, h in v["entries"])]
    seed1 = [v["entries"] for k, v in P.items() if all(h == 1 for _, h in v["entries"])]
    assert [e for (e,) in seed0] == sorted(((s, 0) for s in e7e.GATE), key=lambda e: -h0[e[0]])
    assert len(seed0) == 7 and len(seed1) == 4 and list(P)[:7] == [k for k, v in P.items() if v["entries"] in seed0]
    for lane in seed1:
        assert [h1[s] for s, _ in lane] == sorted((h1[s] for s, _ in lane), reverse=True)
    spares = [P[k]["spare"] for k in list(P)[7:]]
    assert spares == sorted(spares)  # tightest first

    def packings(items, k):
        if not items:
            yield [[] for _ in range(k)]
            return
        for p in packings(items[1:], k):
            for i in range(k):
                q = [list(b) for b in p]
                q[i].append(items[0])
                yield q

    # every assignment that meets both limits, with its spares from the tightest session up. Note 1's rule (the most
    # spare in the tightest session) ties between two packings (both 2,355 s); its table has the one with more spare in
    # the next-tightest session (5,213 s against 5,122)
    found = {}
    for p in packings(list(e7e.GATE), 4):
        if any(not b for b in p):
            continue
        lanes = [sorted(b, key=lambda s: -h1[s]) for b in p]
        if any(sum(h1[s] for s in b) >= e7e.DEADLINE_S or sum(h1[s] for s in b[:-1]) >= e7e.CUTOFF_S for b in lanes):
            continue
        found[tuple(sorted(tuple(b) for b in lanes))] = sorted(e7e.DEADLINE_S - sum(h1[s] for s in b) for b in lanes)
    top = max(v[0] for v in found.values())
    tied = {k: v for k, v in found.items() if v[0] == top}
    assert len(tied) == 2 and f0(top) == "2,355" and sorted(f0(v[1:][1]) for v in tied.values()) == ["5,122", "5,213"]
    assert max(tied, key=lambda k: tied[k]) == tuple(sorted(tuple(s for s, _ in lane) for lane in seed1))
    assert f0(top) == f0(min(spares))
    for k, v in P.items():
        half = v["entries"][0][1]
        ents = ", ".join(f"{s} seed {h}" for s, h in v["entries"])
        later = "; ".join(f"{s} {f0(a)} - {f0(b)}" for (s, _), (a, b) in list(zip(v["entries"], v["starts"]))[1:]) or "-"
        row = (f"| {k}, seed {half} | E7 OGC FT-dissection {k} | {ents} | {later} | {f0(v['end'][0])} - "
               f"{f0(v['end'][1])} | {f0(v['spare'])} | {v['hours'][0]:.2f} - {v['hours'][1]:.2f} |")
        assert row in note, row
    jobs = [sum(e7e.half_s(s, h, e, U) for s in e7e.GATE for h in (0, 1)) for e in (0, 1)]
    assert (f"The jobs come to {f0(jobs[0])}-{f0(jobs[1])} s ({jobs[0] / 3600:.2f}-{jobs[1] / 3600:.2f} GPU-hours), the "
            "seven repeated harnesses included.**") in flat
    hours = [sum(v["hours"][i] for v in P.values()) for i in (0, 1)]
    assert f"**{hours[0]:.2f}-{hours[1]:.2f} session-hours**" in flat
    tight = sorted((k for k in list(P)[1:] if P[k]["spare"] < 3000), key=lambda k: int(k[1:]))
    sp = [P[k]["spare"] for k in tight]
    assert f"S1's spare is {f0(P['S1']['spare'])} s at the high end" in flat
    assert f"{', '.join(tight[:-1])} and {tight[-1]} have {f0(min(sp))}-{f0(max(sp))} s spare" in flat
    assert "flowers" not in est.SCENES and "treehill" not in est.SCENES
    assert "should read \"after FINDINGS sections 21-25\"" in flat


# the only lines in which kaggle/gn_e7_scene.py differs from kaggle/gn_e6_scene.py (Amendment 20 k): the docstring's
# first sentence, the scene module and the estimate (the imports), the two CSV columns, --halves and the halves run, the
# sessions' halves, the meta's scene set, the fork config's E7 flags and fine-tuned rows, the primary rows per process,
# the row record, the summary's note
E7_JOB_DIFF = [
    (1, ('"""E6 (kaggle/PREREG_GN.md Amendment 19 g): E5\'s job copied; only its scene module, its estimate and its process, row',
         "and fine-tuning selection differ (pinned by a test). Below, E5's docstring as it was (files keep E5's gn5_ names)."),
     ('"""E7 (kaggle/PREREG_GN.md Amendment 20 k, note 1): E6\'s job copied; only its scene module, its estimate, the halves it',
      "runs (``--halves``: 20 j's seed-0 and seed-1 halves), its process, row, arm and fine-tuning selection, its row record",
      "and two CSV columns (``arm``, ``e7_record``) differ (pinned by a test). Below, E5's docstring as it was (files keep E5's",
      'gn5_ names).')),
    (56, ("import e6_estimate as est  # noqa: E402  (Note 4 a's guard)",
          'import e6_scenes as es  # noqa: E402'),
     ("import e7_estimate as est  # noqa: E402  (Note 4 a's guard)",
      'import e7_scenes as es  # noqa: E402')),
    (76, (),
     ('COLUMNS = COLUMNS[:-1] + ["arm", "e7_record"] + COLUMNS[-1:]  # Amendment 20 e: the arm and E7\'s record per row',)),
    (151, (),
     ('    p.add_argument("--halves", default="0,1", help="Amendment 20 j: the halves this session runs (0, 1 or 0,1)")',)),
    (182, (),
     ('    args.halves = es.parse_halves(args.halves)',)),
    (212, ('    meta.update(dataset=args.dataset, scene_set=f"E6 part ({es.part_of(scene)})", data_factor=args.data_factor,',),
     ('    meta["sessions"][-1]["halves"] = list(args.halves)  # Amendment 20 j: the halves this session runs',
      '    meta.update(dataset=args.dataset, scene_set=es.part_of(scene), data_factor=args.data_factor,')),
    (372, ('    for i, proc in enumerate(es.processes(scene)):',),
     ('    for i, proc in es.half_processes(scene, args.halves):',)),
    (528, ('        e0.write_json(cfg_path, {"e5": True, "rows": ["c3dgs"] + list(es.fork_rows(scene, args.ogc_impl)), "j": j,',),
     ('        e0.write_json(cfg_path, {"e5": True, **es.fork_flags(proc),',
      '                                 "rows": ["c3dgs"] + list(es.fork_rows(scene, args.ogc_impl)), "j": j,')),
    (533, ('                                 "finetune": {"rows": list(e5.FT_ROWS) if proc.get("finetune") else [],',),
     ('                                 "finetune": {"rows": es.ft_rows(proc),',)),
    (555, ('        primary_missing = any(not (measured.get(r) or {}).get("eval_ii") for r in es.primary_rows(scene))',),
     ('        primary_missing = any(not (measured.get(r) or {}).get("eval_ii") for r in es.primary_rows(scene, proc))',)),
    (591, ('            rec = e5pjob._row_record(ctx, j, seed, row, k, rep, {**run, "data_device": device}, measured.get(row))',),
     ('            rec = es.row_record(e5pjob._row_record, ctx, j, seed, row, k, rep, {**run, "data_device": device},',
      '                                measured.get(row))')),
    (614, ('    out = {"note": "per-scene parts only; E5\'s verdict is computed locally over every session\'s bundle "',
           '                   "(bench/gn/e5_verdict.py; Amendment 17 Note 2 C5)", "scenes": {}}'),
     ('    out = {"note": "per-scene parts only; E7\'s verdict is computed locally over every session\'s bundle "',
      '                   "(bench/gn/e7.py; Amendment 17 Note 2 C5)", "scenes": {}}')),
]


def test_gn_e7_scene_diff_is_pinned():
    """Amendment 20 k: kaggle/gn_e7_scene.py is kaggle/gn_e6_scene.py with exactly the lines of ``E7_JOB_DIFF``
    changed (no line added or removed elsewhere), and the job uses E7's scene module and estimate."""
    import difflib

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    a = open(os.path.join(kg, "gn_e6_scene.py"), encoding="utf-8").read().splitlines()
    b = open(os.path.join(kg, "gn_e7_scene.py"), encoding="utf-8").read().splitlines()
    got = [(i1 + 1, tuple(a[i1:i2]), tuple(b[j1:j2]))
           for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t != "equal"]
    assert got == E7_JOB_DIFF
    import e7_estimate
    import e7_scenes
    import gn_e7_scene as job7

    assert job7.es is e7_scenes and job7.est is e7_estimate and job7.SCENES == e7_scenes.SCENES
    assert job7.COLUMNS[-3:] == ["arm", "e7_record", "timestamp"]


def _e7_rows(scene, deltas, j0_noise=None, s1_offset=0.0, drop=()):
    """Synthetic results rows for one E7 scene: per point the bytes and PSNR of a curve; every fine-tuned row 0.1 dB
    above it; ``ogc_gram``'s fine-tuned row of arm X ``deltas[X]`` above ``c3dgs``'s (so BD_X = deltas[X]), its
    unfine-tuned and own rows 0.3 above; in the j = 0 seed-1 process ``j0_noise[X]`` more on ``ogc_gram_ft_X`` (the
    primaries' noise); in ``j-1_p1`` and ``j+1_p1`` ``s1_offset`` more on ``ogc_gram_ft`` (the seed-1 BD_R)."""
    import e5
    import e7_scenes as es

    j0_noise = j0_noise or {}
    base = {-1: (2.0e7, 20.40), 0: (1.4e7, 20.20), 1: (1.0e7, 20.00)}
    out = []
    for p in es.processes(scene):
        for r in es.process_rows(scene, p):
            b, q = base[p["j"]]
            if r in es.FT_ROW_OF:
                m, arm = es.arm_of(r)
                q += 0.1
                if m == "ogc_gram":
                    q += deltas.get(arm, deltas.get("R", 0.0) if arm == "R2" else 0.0)
                    if p["j"] == 0 and p["seed"] == 1:
                        q += j0_noise.get(arm, 0.0)
                    if p["j"] != 0 and p["seed"] == 1 and arm == "R":
                        q += s1_offset
            elif es.method_of(r) == "ogc_gram":
                q += 0.3
            cfg = e5.config_name(p["j"], p["seed"], r)
            if cfg in drop:
                continue
            out.append({"scene": scene, "config": cfg, "status": "ok", "PSNR_ii": repr(q), "npz_bytes": str(int(b))})
    return out


def _e7_scenes(deltas_by_scene, noise=0.002, s1=0.0, drop=None, scenes=None):
    import e7
    import e7_scenes as es

    out = {}
    for i, s in enumerate(scenes or es.SCENES):
        d = deltas_by_scene(i)
        f, g = (1 + i % 3) * (-1) ** i, (1 + (i + 1) % 3) * (-1) ** (i + 1)  # refit's and cb's seed-pair noise
        nz = {"R": noise * 0.5 * (-1) ** i}
        nz["G"] = nz["R"] + noise * f
        nz["CG"] = nz["G"] + noise * g
        out[s] = e7.scene_data(_e7_rows(s, d, nz, s1 * (1 + i % 2), (drop or {}).get(s, ())), s)
    return out


def test_e7_verdict_reaches_every_outcome_both_holm_orders_and_the_fragile_flag():
    """bench/gn/e7.py on constructed data: BD_X per scene is e5's fit of the arm's pair (a constant shift gives it
    exactly); Delta_refit = BD_G - BD_R and Delta_cb = BD_CG - BD_G; SE = SD_pool / sqrt(n) from the j = 0 seed pair;
    every outcome of 20 h; Holm's order by each test's own statistic, both ways; the second primary untested when the
    first fails, and at the second position's (smaller) critical value when it is tested; a single complete primary at
    the first position's value; the fragile flag from SE_BD; incomplete on n < 5 and on a missing row; a missing BD
    entering as 0; a seed pair spanning two Kaggle images reported (Note 2 C6)."""
    import e7

    t1, t2 = e7.t_quantile(1 - 0.0125, 7), e7.t_quantile(1 - 0.025, 7)
    assert round(t1, 3) == 2.841 and round(t2, 3) == 2.365 and round(e7.t_quantile(0.95, 7), 3) == 1.895

    seen = set()

    def run(refit, cb, **k):  # per-scene Delta_refit and Delta_cb, R fixed at 0.05
        out = e7.verdict_e7(_e7_scenes(lambda i: {"R": 0.05, "G": 0.05 + refit(i), "CG": 0.05 + refit(i) + cb(i)},
                                       **k))
        seen.update(out["outcomes"].values())
        return out

    v = run(lambda i: 0.20, lambda i: -0.20 + 0.0005 * i)
    assert v["outcomes"] == {"refit": "superior, positive; not equivalent", "cb": "superior, negative; not equivalent"}
    p = v["primaries"]["refit"]
    assert p["delta_bar"] == pytest.approx(0.20, abs=1e-9)
    assert p["per_scene"]["room"]["BD_G"] == pytest.approx(0.25, abs=1e-9)
    nz = p["noise"]
    assert nz["SE"] == pytest.approx(nz["SD_pool"] / math.sqrt(7)) and nz["n"] == 7
    assert not any(v["fragile"].values())
    # superior and equivalent; equivalent and not superior
    v = run(lambda i: 0.03, lambda i: 0.01 * (-1) ** i, noise=0.0003)
    assert v["outcomes"] == {"refit": "superior and equivalent", "cb": "equivalent; not superior"}
    # the equivalence family's order both ways: the larger margin m first
    assert run(lambda i: 0.0, lambda i: 0.03, noise=0.0003)["tests"]["equivalence"]["order"] == ["refit", "cb"]
    assert run(lambda i: 0.03, lambda i: 0.0, noise=0.0003)["tests"]["equivalence"]["order"] == ["cb", "refit"]
    # neither (large noise)
    v = run(lambda i: 0.05, lambda i: 0.0, noise=0.05)
    assert v["outcomes"]["refit"] == "neither"
    # Holm's order both ways: the larger |Delta_bar| / SE first
    v1 = run(lambda i: 0.30, lambda i: 0.06)
    v2 = run(lambda i: 0.06, lambda i: 0.30)
    assert v1["tests"]["superiority"]["order"] == ["refit", "cb"] and v2["tests"]["superiority"]["order"] == ["cb", "refit"]
    # the first fails its count (4 of 7) despite a large statistic: the second is not tested, though alone it passes
    v = run(lambda i: 0.5 if i < 4 else -0.05, lambda i: 0.02, noise=0.001)
    sup = v["tests"]["superiority"]
    assert sup["order"][0] == "refit" and not sup["results"]["refit"]["c2_count"]
    assert not sup["results"]["cb"]["tested"] and not sup["results"]["cb"]["superior"]
    assert sup["results"]["cb"]["c1_nonzero"] and sup["results"]["cb"]["c2_count"] and sup["results"]["cb"]["c3_above"]
    # the second position's critical value: cb's statistic between t2 and t1 passes second, fails alone (refit
    # incomplete: a missing row) at the first position's value
    import e5

    base = _e7_scenes(lambda i: {"R": 0.05, "G": 0.35, "CG": 0.35}, noise=0.001)
    se = e7.verdict_e7(base)["primaries"]["cb"]["noise"]["SE"]
    target = 2.6 * e5.r9(se)
    v = run(lambda i: 0.30, lambda i: target, noise=0.001)
    stat = v["tests"]["superiority"]["results"]["cb"]["statistic"]
    assert t2 < stat < t1 and v["tests"]["superiority"]["results"]["cb"]["superior"]
    assert v["tests"]["superiority"]["results"]["cb"]["position"] == 2
    vm = e7.verdict_e7(_e7_scenes(lambda i: {"R": 0.05, "G": 0.35, "CG": 0.35 + target}, noise=0.001,
                                  drop={"room": ("p0_c3dgs_ft",)}))
    assert vm["outcomes"]["refit"] == "incomplete" and "rows missing" in vm["incomplete_reasons"]["refit"][0]
    assert vm["missing_primary_rows"]["cb"] == {}
    r = vm["tests"]["superiority"]["results"]["cb"]
    assert r["position"] == 1 and r["critical_t"] == pytest.approx(t1) and not r["superior"]
    # fragile: superior under SE, not under SE_BD (a large seed-1 BD_R spread)
    vf = run(lambda i: 0.03, lambda i: -0.20, noise=0.0003, s1=0.4)
    assert vf["outcomes"]["refit"] == "superior and equivalent" and vf["robustness"]["outcomes"]["refit"] != \
        vf["outcomes"]["refit"] and vf["fragile"]["refit"]
    sdb = vf["robustness"]["SD_BD"]
    assert sdb["n_used"] == 7 and vf["robustness"]["SE_BD"] == pytest.approx(math.sqrt(2) * sdb["SD_BD"] / math.sqrt(7))
    # incomplete: n < 5
    v4 = run(lambda i: 0.2, lambda i: 0.2, scenes=("bonsai", "counter", "kitchen", "room"))
    assert v4["outcomes"] == {"refit": "incomplete", "cb": "incomplete"} and "n = 4" in v4["incomplete_reasons"]["cb"][0]
    # a missing BD (no shared byte range) enters as 0 and is not positive
    import e7_scenes as es

    sc = _e7_scenes(lambda i: {"R": 0.05, "G": 0.25, "CG": 0.25})
    rows = _e7_rows("truck", {"R": 0.05, "G": 0.25, "CG": 0.25})
    for row in rows:
        if row["config"].endswith("ogc_gram_ft_g"):
            row["npz_bytes"] = str(int(float(row["npz_bytes"]) * 3))
    sc["truck"] = e7.scene_data(rows, "truck")
    v = e7.verdict_e7(sc)
    pt = v["primaries"]["refit"]["per_scene"]["truck"]
    assert pt["BD_G"] is None and pt["missing_BD"] == ["G"] and pt["delta"] == pytest.approx(-0.05, abs=1e-9)
    assert v["primaries"]["cb"]["per_scene"]["truck"]["delta"] == pytest.approx(0.25, abs=1e-9)
    # Note 2 C6: a split scene's seed-1 processes on another Kaggle image: its j = 0 pair spans images, its curve not
    rows = _e7_rows("room", {"R": 0.05, "G": 0.25, "CG": 0.25})
    for row in rows:
        row["image"] = "B" if row["config"].startswith(("p1_", "j-1_p1_", "j+1_p1_")) else "A"
    sc["room"] = e7.scene_data(rows, "room")
    assert e7.verdict_e7(sc)["primaries"]["refit"]["per_scene"]["room"]["spans_images"] == {"curves": False,
                                                                                            "j0_pair": True}
    assert seen == set(e7.OUTCOMES) and es.ARM_ORDER == ("R", "G", "CG", "K", "O")


def test_e7_single_primary_equivalence_at_the_first_positions_critical_value():
    """Amendment 20 note 2 a, the equivalence half: with Delta_refit incomplete (a missing row), Delta_cb's TOST is
    tested alone at the first Holm position's c_eq,1 = t(1 - 0.025, n). Its margin m lies between c_eq,2 =
    t(1 - 0.05, n) and c_eq,1, so it is equivalent in second position when both are complete and not equivalent
    alone."""
    import e5
    import e7

    c1, c2 = e7.t_quantile(1 - 0.025, 7), e7.t_quantile(1 - 0.05, 7)
    se = e5.r9(e7.verdict_e7(_e7_scenes(lambda i: {"R": 0.05, "G": 0.05, "CG": 0.05}))["primaries"]["cb"]["noise"]["SE"])
    cb = e7.DELTA - 2.1 * se  # m = 2.1, between c2 (1.895) and c1 (2.365)
    vals = lambda i: {"R": 0.05, "G": 0.05, "CG": 0.05 + cb}  # Delta_refit = 0: the larger m, first
    v = e7.verdict_e7(_e7_scenes(vals))
    eq = v["tests"]["equivalence"]
    r = eq["results"]["cb"]
    assert eq["order"] == ["refit", "cb"] and eq["results"]["refit"]["equivalent"]
    assert r["position"] == 2 and r["critical_t"] == pytest.approx(c2) and c2 < r["m"] < c1 and r["equivalent"]
    vm = e7.verdict_e7(_e7_scenes(vals, drop={"room": ("p0_c3dgs_ft",)}))
    assert vm["outcomes"]["refit"] == "incomplete" and vm["missing_primary_rows"]["cb"] == {}
    eq = vm["tests"]["equivalence"]
    r = eq["results"]["cb"]
    assert eq["order"] == ["cb"] and r["position"] == 1 and r["tested"]
    assert r["critical_t"] == pytest.approx(c1) and c2 < r["m"] < c1 and not r["equivalent"]
    assert r["interval"] == pytest.approx([e5.r9(cb) - c1 * se, e5.r9(cb) + c1 * se], abs=1e-9)
    assert vm["outcomes"]["cb"] in ("neither", "superior, positive; not equivalent")


def _e7_bundles(root, scenes_rows, session="S1"):
    """A directory of E7 bundles as the notebooks write them (``<root>/<session>/gn7/``: the attempt file and one
    results CSV per scene)."""
    import csv as _csv

    d = os.path.join(root, session, "gn7")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "gn5_attempt.json"), "w") as f:
        json.dump({"e7": True, "session": session, "attempt": 1}, f)
    for s, rows in scenes_rows.items():
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(d, f"gn5_results_{s}.csv"), "w", newline="") as f:
            w = _csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    return root


def test_paper_e7_figures_on_stand_in_bundles(tmp_path, monkeypatch):
    """paper/figs/e7_*.py (T4, T5, F6, F7) on stand-in E7 bundles in tmp_path, never kaggle/gn_e7/: every output is
    written, T4's and T5's values are bench/gn/e7.py's verdict to the digit, F6 plots each scene's Delta, F7 every
    seed-0 point of every arm; the scripts refuse to write stand-in outputs into paper/figs/out/. With the E7 dry run's
    kept bundles in GN_E7_DRYRUN_BUNDLES (bench/gn/dryrun/dryrun_gn_e7.py with GN_DRYRUN_KEEP=1), they run on those too."""
    import csv as _csv
    import importlib

    import e7
    import e7_scenes as es

    figs = os.path.join(os.path.dirname(os.path.dirname(HERE)), "paper", "figs")
    monkeypatch.syspath_prepend(figs)
    ed = importlib.import_module("e7_figdata")
    make = importlib.import_module("e7_make_all")
    monkeypatch.setattr(ed, "E7_ROOT", str(tmp_path / "no_real_e7_data"))
    ed._CACHE.clear()

    rows = {}
    for i, s in enumerate(es.SCENES):
        deltas = {"R": 0.05, "G": 0.05 + 0.01 * (i - 3), "CG": 0.06 + 0.01 * (i - 3), "K": 0.08, "O": 0.07}
        f, g = (1 + i % 3) * (-1) ** i, (1 + (i + 1) % 3) * (-1) ** (i + 1)
        nz = {"R": 0.001 * (-1) ** i}
        nz["G"] = nz["R"] + 0.002 * f
        nz["CG"] = nz["G"] + 0.002 * g
        rows[s] = _e7_rows(s, deltas, nz, 0.005 * (1 + i % 2))
    root = _e7_bundles(str(tmp_path / "bundles"), rows)
    out = str(tmp_path / "out")
    make.run(root, out, "room")
    want = {f"e7_t4_primaries.{x}" for x in ("tex", "csv")} | {"e7_t4_tests.tex", "e7_t5_secondaries.tex",
                                                                "e7_t5_secondaries.csv"}
    want |= {f"{stem}.{x}" for stem in ("e7_f6_deltas", "e7_f7_arm_curves_room") for x in ("pdf", "png", "csv")}
    assert set(os.listdir(out)) == want
    assert all(os.path.getsize(os.path.join(out, n)) > 100 for n in want)

    v = e7.verdict(root)
    t4 = list(_csv.reader(open(os.path.join(out, "e7_t4_primaries.csv"), newline="")))
    per = {r[1]: r for r in t4 if r[0] == "scene"}
    for s in es.SCENES:
        assert float(per[s][5]) == v["primaries"]["refit"]["per_scene"][s]["delta"]
        assert float(per[s][6]) == v["primaries"]["cb"]["per_scene"][s]["delta"]
        assert float(per[s][3]) == v["primaries"]["refit"]["per_scene"][s]["BD_G"]
    outc = {r[1]: r[2:5] for r in t4 if r[0] == "outcome"}
    assert outc == {k: [v["outcomes"][k], v["robustness"]["outcomes"][k], str(v["fragile"][k])] for k in ("refit", "cb")}
    assert outc["cb"][0] == "superior and equivalent" and outc["refit"][0] == "equivalent; not superior"
    order = {r[1]: r[2] for r in t4 if r[0] == "order"}
    assert order["superiority"] == " > ".join(v["tests"]["superiority"]["order"])
    tex = open(os.path.join(out, "e7_t4_tests.tex"), encoding="utf-8").read()
    assert "superior and equivalent" in tex and "equivalent; not superior" in tex

    t5 = {r[0]: r for r in _csv.reader(open(os.path.join(out, "e7_t5_secondaries.csv"), newline=""))}
    g = v["secondaries"]
    assert float(t5["room"][1]) == g["g1_codebook_alone"]["K_minus_CG"]["per_scene"]["room"]["delta"]
    assert float(t5["room"][3]) == g["g2_own_grid_arm"]["O_minus_G"]["per_scene"]["room"]["delta"]
    assert float(t5["stat:SD_BD"][5]) == g["g5_bd_noise"]["P_FT"]["SD_BD"]

    f6 = list(_csv.DictReader(open(os.path.join(out, "e7_f6_deltas.csv"), newline="")))
    assert len(f6) == 2 * (len(es.SCENES) + 1)
    f7 = list(_csv.DictReader(open(os.path.join(out, "e7_f7_arm_curves_room.csv"), newline="")))
    assert len(f7) == 2 * 6 * 3  # two methods, the unfine-tuned row and five arms, three points

    with pytest.raises(SystemExit):
        ed.check_out(root, ed.PAPER_OUT)

    dry = os.environ.get("GN_E7_DRYRUN_BUNDLES")
    if dry:
        ed._CACHE.clear()
        out2 = str(tmp_path / "out_dryrun")
        make.run(dry, out2, "room")
        assert set(os.listdir(out2)) == want


def test_e7_secondaries_on_constructed_data():
    """20 g on constructed data: BD_K - BD_CG and BD_O - BD_G; P1 with the own grid against P1; P1 and P_FT replicated
    with E5's criteria under both SEs; the seed-1 BDs and SD_BD; the replicate pair; bytes and BD-rate per arm with the
    shared PSNR range."""
    import e7

    sc = _e7_scenes(lambda i: {"R": 0.05, "G": 0.10, "CG": 0.12, "K": 0.20, "O": 0.15}, s1=0.01)
    g = e7.verdict_e7(sc)["secondaries"]
    assert g["g1_codebook_alone"]["K_minus_CG"]["delta_bar"] == pytest.approx(0.08, abs=1e-9)
    assert g["g2_own_grid_arm"]["O_minus_G"]["delta_bar"] == pytest.approx(0.05, abs=1e-9)
    assert g["g3_P1_own_grid"]["P1_own_minus_P1"]["room"] == pytest.approx(0.0, abs=1e-9)
    d = g["g4_replicated"]["P_FT"]
    assert d["criteria_e5_se"]["SE_noise"] == pytest.approx(d["SE_n"] / math.sqrt(2))
    assert g["g5_bd_noise"]["P_FT"]["n_used"] == 7 and g["g5_bd_noise"]["P_FT"]["SD_BD"] > 0
    assert g["g5_bd_noise"]["P1"]["SD_BD"] == pytest.approx(0.0, abs=1e-9)
    assert g["g6_replicate"]["per_scene"]["room"]["pair_replicate_minus_R"] == pytest.approx(0.0, abs=1e-12)
    b = g["g8_bytes_and_bd_rate"]["room"]["K"]
    assert b["bytes"]["j0_p0"]["ratio"] == 1.0 and b["shared_psnr_range"] == pytest.approx(0.2, abs=1e-9)
    assert b["bd_rate_interpretable"] and b["bd_rate_percent"] < 0


def _e7_room_extension(old, old_csv, session="S10"):
    """room's seed-1 half run in ``session`` on top of the reference copy (``old`` meta, ``old_csv`` bytes), every
    change one Amendment 20 note 5 allows: the meta and the CSV with the 22 seed-1 rows appended."""
    import copy
    import csv as _csv
    import io

    import e5
    import e7_scenes as es

    m = copy.deepcopy(old)
    m["sessions"].append({**m["sessions"][0], "session": session, "halves": [1]})
    m["ogc_sources"].append({"session": session, "ogc_source": "url"})
    m["steps"].append({"name": "fetch_inria", "status": "ok"})
    m["gn_history"] = [{**m["gn"]["full"], "replaced_in_session": session, "reason": "no cache in this session"}]
    m["gn"]["full"] = {**m["gn"]["full"], "source": "computed", "time_s": 1.0}
    m["deadline"] = m["deadline"] + 1.0
    m["timings_s"]["job"] += 1.0
    rows = []
    for p in es.PROCESSES:
        if p["half"] != 1:
            continue
        key = e5.process_key(p["j"], p["seed"])
        names = es.process_rows("room", p)
        m["processes"][key] = {"attempts": [{"attempt": 0, "session": session}], "settled": True, "j": p["j"],
                               "seed": p["seed"], "rows": names}
        m["runs"][f"{key}_a0"] = {"ok": True}
        rows += [e5.config_name(p["j"], p["seed"], r) for r in names]
    m["rows_ok"] = sorted(set(m["rows_ok"]) | set(rows))
    m["missing_or_failed"] = []
    m["done"] = True
    header = next(_csv.reader(io.StringIO(old_csv.decode("utf-8"))))
    buf = io.StringIO()
    w = _csv.DictWriter(buf, fieldnames=header)
    for c in rows:
        w.writerow({"scene": "room", "config": c, "status": "ok", "session": session})
    return m, old_csv + buf.getvalue().encode("utf-8")


def _load_check_e7_ingest():
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.dirname(HERE)), "bench", "check_e7_ingest.py")
    spec = importlib.util.spec_from_file_location("check_e7_ingest", path)
    ck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ck)
    return ck


def test_e7_out_is_required_and_every_open_names_its_encoding():
    """bench/gn/e7.py never writes into the bundles by default: --out is required. Each open() is in a with statement
    and names its encoding."""
    import ast

    import e7 as ev

    with pytest.raises(SystemExit) as e:
        ev.main([os.path.join(HERE, "no_such_root")])
    assert e.value.code == 2
    with open(os.path.join(HERE, "e7.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open"]
    managed = [i.context_expr for n in ast.walk(tree) if isinstance(n, ast.With) for i in n.items]
    assert len(calls) == 3 and all(c in managed for c in calls)
    assert all(any(k.arg == "encoding" and k.value.value == "utf-8" for k in c.keywords) for c in calls)


def test_e7_ingest_check_note6_reference_copy_is_the_latest_bundle(tmp_path):
    """bench/check_e7_ingest.py with Amendment 20 note 6: each scene's reference copy is its copy in the latest
    committed bundle holding it. On the real committed bundles S1-S8 (read only for their bytes, no value): S8's bundle
    relabeled as S9 passes, kitchen and playroom carried against S8's extended copies; an S9 stand-in whose kitchen CSV
    differs from S8's copy fails (one byte changed, or S2's stale seed-0 copy carried). An extension is checked against
    the reference copy: with room's real S1 copy and a planted later copy ("S5", synthetic: one CSV byte and one c.1
    key differ; no real scene has two different committed copies before an extension, room being byte-identical in
    S1-S8), an S10 extension built on the planted copy passes and the same extension built on S1's copy fails b.1 and
    c.1."""
    import shutil

    ck = _load_check_e7_ingest()
    repo = os.path.dirname(os.path.dirname(HERE))
    real = os.path.join(repo, "kaggle", "gn_e7")
    plan = os.path.join(repo, "kaggle", "e7_sessions.json")
    committed = tmp_path / "committed"
    for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
        shutil.copytree(os.path.join(real, s, "gn7"), committed / s / "gn7")

    def as_s9(name, edit=None):
        d = tmp_path / name / "gn7"
        shutil.copytree(committed / "S8" / "gn7", d)
        (d / "gn5_attempt.json").write_text(json.dumps({"e7": True, "session": "S9", "attempt": 1}))
        if edit:
            edit(d)
        rep = ck.check(str(d), str(committed), plan)
        return rep, [ln for ln in rep.lines if "FAIL" in ln]

    rep, bad = as_s9("s9_clean")
    assert not rep.failed, bad
    for scene in ("kitchen", "playroom"):
        assert f"  {scene}: carried (notes 3-4; reference copy S8, note 6)" in rep.lines
    assert "  room: carried (notes 3-4; reference copy S8, note 6)" in rep.lines

    def one_byte(d):
        p = d / "gn5_results_kitchen.csv"
        b = p.read_bytes()
        i = b.rindex(b"2026-")
        p.write_bytes(b[:i] + b"2027-" + b[i + 5:])

    def stale(d):
        shutil.copy(committed / "S2" / "gn7" / "gn5_results_kitchen.csv", d / "gn5_results_kitchen.csv")

    for name, edit in (("s9_byte", one_byte), ("s9_stale", stale)):
        rep, bad = as_s9(name, edit)
        assert rep.failed and bad == ["  kitchen: byte-identical results CSV: FAIL"], bad

    # an extension against the reference copy, with a planted later copy: no real scene has two different committed
    # copies before an extension (room is byte-identical in S1-S8), so the test commits room's S1 copy and a synthetic
    # "S5" copy that differs in one CSV byte (a timestamp) and in reserve_s
    for name in ("gn5_results_room.csv", "gn5_meta_room.json"):
        first, latest = (os.path.join(real, s, "gn7", name) for s in ("S1", "S8"))
        with open(first, "rb") as f1, open(latest, "rb") as f8:
            assert f1.read() == f8.read(), (
                f"room's {name} differs between the committed S1 and S8 bundles: the real chain now has two different "
                "copies, so the planted copy below is no longer the only way to tell the first copy from the latest")
    s1 = os.path.join(real, "S1", "gn7")
    old_csv = open(os.path.join(s1, "gn5_results_room.csv"), "rb").read()
    old = json.load(open(os.path.join(s1, "gn5_meta_room.json"), encoding="utf-8"))
    chain = tmp_path / "chain"
    shutil.copytree(s1, chain / "S1" / "gn7")
    (chain / "S5" / "gn7").mkdir(parents=True)
    (chain / "S5" / "gn7" / "gn5_attempt.json").write_text(json.dumps({"e7": True, "session": "S5", "attempt": 1}))
    i = old_csv.index(b"2026-")
    s5_csv = old_csv[:i] + b"2027-" + old_csv[i + 5:]
    s5 = {**old, "reserve_s": old["reserve_s"] + 1}
    (chain / "S5" / "gn7" / "gn5_results_room.csv").write_bytes(s5_csv)
    (chain / "S5" / "gn7" / "gn5_meta_room.json").write_text(json.dumps(s5, indent=2), encoding="utf-8")

    def extend(name, meta, csv_bytes):
        d = tmp_path / name / "gn7"
        d.mkdir(parents=True)
        (d / "gn5_attempt.json").write_text(json.dumps({"e7": True, "session": "S10", "attempt": 1}))
        m, c = _e7_room_extension(meta, csv_bytes)
        (d / "gn5_meta_room.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        (d / "gn5_results_room.csv").write_bytes(c)
        rep = ck.check(str(d), str(chain), plan)
        return rep, [ln for ln in rep.lines if "FAIL" in ln]

    rep, bad = extend("ext_on_latest", s5, s5_csv)
    assert not rep.failed, bad
    assert "  room: extended (note 5; reference copy S5, note 6)" in rep.lines
    assert "  room: b.1 CSV: the reference copy is a byte prefix: pass" in rep.lines
    assert "  room: b.2 CSV: appended configs are this session's processes': pass" in rep.lines
    rep, bad = extend("ext_on_first", old, old_csv)
    assert rep.failed
    assert "  room: b.1 CSV: the reference copy is a byte prefix: FAIL" in bad
    assert "  room: c.1 equal: reserve_s: FAIL" in bad


def test_e7_ingest_check_note5_extension_and_carried_scenes(tmp_path):
    """bench/check_e7_ingest.py (Amendment 20 notes 3-5) on S1's committed room files: a planted clean extension in
    S10 (room's seed-1 half: CSV rows appended, the meta changed only as note 5 c allows) passes; a byte change in the
    CSV prefix, an appended row with a foreign config, a changed j0_p0 record and a shrunk sessions list each fail;
    a carried scene must be byte-identical. The checker imports nothing from the repository."""
    import ast
    import copy
    import importlib.util
    import shutil

    repo = os.path.dirname(os.path.dirname(HERE))
    path = os.path.join(repo, "bench", "check_e7_ingest.py")
    src = open(path, encoding="utf-8").read()
    imported = {n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else n.module.split(".")[0]
                for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom))}
    assert imported <= {"argparse", "csv", "io", "json", "os", "re", "sys"}
    spec = importlib.util.spec_from_file_location("check_e7_ingest", path)
    ck = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ck)
    import e5
    import e7_scenes as es

    for p in es.PROCESSES:  # the checker's config names are e5's
        key = e5.process_key(p["j"], p["seed"])
        assert all(f"{ck.config_prefix(key)}_{r}" == e5.config_name(p["j"], p["seed"], r)
                   for r in es.process_rows("room", p))
    s1 = os.path.join(repo, "kaggle", "gn_e7", "S1", "gn7")
    plan = os.path.join(repo, "kaggle", "e7_sessions.json")
    committed = tmp_path / "committed"
    shutil.copytree(s1, committed / "S1" / "gn7")
    old_csv = open(os.path.join(s1, "gn5_results_room.csv"), "rb").read()
    old = json.load(open(os.path.join(s1, "gn5_meta_room.json"), encoding="utf-8"))

    def run(meta, csv_bytes, name):
        d = tmp_path / name / "gn7"
        d.mkdir(parents=True)
        (d / "gn5_attempt.json").write_text(json.dumps({"e7": True, "session": "S10", "attempt": 1}))
        (d / "gn5_meta_room.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (d / "gn5_results_room.csv").write_bytes(csv_bytes)
        rep = ck.check(str(d), str(committed), plan)
        return rep.failed, [ln for ln in rep.lines if ln.endswith("FAIL") or "FAIL (" in ln]

    m, c = _e7_room_extension(old, old_csv)
    failed, bad = run(m, c, "clean")
    assert not failed, bad
    # a byte change in the CSV prefix
    i = c.index(b"room", 200)
    failed, bad = run(m, c[:i] + b"ROOM" + c[i + 4:], "prefix")
    assert failed and any("b.1" in x for x in bad)
    # an appended row with a foreign config
    failed, bad = run(m, c + c[c.rindex(b"\r\n", 0, len(c) - 2) + 2:].replace(b"j+1_p1_", b"j+2_p1_"), "foreign")
    assert failed and any("b.2 CSV: appended configs" in x for x in bad)
    # a changed seed-0 record
    m2 = copy.deepcopy(m)
    m2["processes"]["j0_p0"]["attempts"][0]["device"] = "cpu"
    failed, bad = run(m2, c, "j0_p0")
    assert failed and any("every process settled before this session" in x for x in bad)
    # a shrunk sessions list
    m3 = copy.deepcopy(m)
    m3["sessions"] = m3["sessions"][1:]
    failed, bad = run(m3, c, "sessions")
    assert failed and any("c.2 grow only: sessions" in x for x in bad)
    # carried (the session did not run the scene): byte identity; S1's files unchanged pass, one byte changed fails
    d = tmp_path / "carried" / "gn7"
    d.mkdir(parents=True)
    (d / "gn5_attempt.json").write_text(json.dumps({"e7": True, "session": "S2", "attempt": 1}))
    shutil.copy(os.path.join(s1, "gn5_meta_room.json"), d)
    (d / "gn5_results_room.csv").write_bytes(old_csv)
    assert not ck.check(str(d), str(committed), plan).failed
    assert old_csv.endswith(b"\r\n")
    (d / "gn5_results_room.csv").write_bytes(old_csv[:-3] + (b"0" if old_csv[-3:-2] != b"0" else b"1") + b"\r\n")
    assert ck.check(str(d), str(committed), plan).failed


def test_check_s26_fills_and_checks_on_stand_in_bundles_and_refuses_the_real_root(tmp_path, monkeypatch):
    """bench/gn/check_s26.py (FINDINGS section 26, E7) on stand-in bundles only, never on kaggle/gn_e7's contents: the
    skeleton kaggle/drafts/FINDINGS_s26_E7_DRAFT.md filled from synthetic bundles of all seven scenes passes, the tool and
    the independent recompute reaching the same outcomes; a planted wrong digit, a planted wrong PREREG quote and the
    unfilled skeleton each fail; the real root refuses (exit 2) before any bundle is read while fewer than eleven
    sessions are committed, and so does a root with ten S#/gn7 folders. With the E7 dry run's kept bundles in
    GN_E7_DRYRUN_BUNDLES (bench/gn/dryrun/dryrun_gn_e7.py with GN_DRYRUN_KEEP=1), the fill and the planted digit on those."""
    import re

    import check_s26 as c
    import e7_scenes as es

    skel = os.path.join(os.path.dirname(HERE), "..", "kaggle", "drafts", "FINDINGS_s26_E7_DRAFT.md")
    skel_text = open(skel, encoding="utf-8").read().replace("\r\n", "\n")

    def fill_and_check(root, name):
        out, F = c.facts(root)
        path = tmp_path / f"{name}_filled.md"
        path.write_text(c.fill(skel_text, out), encoding="utf-8", newline="\n")
        res = c.run(root, str(path))
        assert res["fails"] == [] and res["n_numbers"] > 100
        return path, F

    def planted_digit(path):
        txt = path.read_text(encoding="utf-8")
        m = re.search(r"\| `Δ_bar` \(n = \d+\) \| -?\d+\.(\d{9})", txt)
        i = m.end() - 1
        bad = tmp_path / f"{path.stem}_digit.md"
        bad.write_text(txt[:i] + str((int(txt[i]) + 1) % 10) + txt[i + 1:], encoding="utf-8", newline="\n")
        return bad

    rows = {}
    for i, s in enumerate(es.SCENES):
        deltas = {"R": 0.05, "G": 0.05 + 0.01 * (i - 3), "CG": 0.06 + 0.01 * (i - 3), "K": 0.08, "O": 0.07}
        f, g = (1 + i % 3) * (-1) ** i, (1 + (i + 1) % 3) * (-1) ** (i + 1)
        nz = {"R": 0.001 * (-1) ** i}
        nz["G"] = nz["R"] + 0.002 * f
        nz["CG"] = nz["G"] + 0.002 * g
        rows[s] = _e7_rows(s, deltas, nz, 0.005 * (1 + i % 2))
    root = _e7_bundles(str(tmp_path / "bundles"), rows)
    path, F = fill_and_check(root, "synthetic")
    assert F["V"]["outcomes"] == {"refit": "equivalent; not superior", "cb": "superior and equivalent"}
    assert F["agree"]["outcomes"] and F["agree"]["robust"] and all(F["agree"]["bd"]) and all(F["p_consistent"])

    fails = c.run(root, str(planted_digit(path)))["fails"]
    assert any(x.startswith("number not in the text") for x in fails)
    assert any(x.startswith("numeric token not recomputed") for x in fails)
    bad = tmp_path / "quote.md"
    bad.write_text(path.read_text(encoding="utf-8").replace("«**Δ_cb,s = BD_CG,s - BD_G,s:**»",
                                                            "«**Δ_cb,s = BD_G,s - BD_CG,s:**»"), encoding="utf-8")
    assert any("PREREG_GN.md:4042 does not hold the quote" in x for x in c.run(root, str(bad))["fails"])
    assert any("no placeholder left" in x for x in c.run(root, skel)["fails"])

    def no_read(*a, **k):
        raise AssertionError("a bundle was read")

    monkeypatch.setattr(c, "load", no_read)
    monkeypatch.setattr(c, "tool", no_read)
    if sum(os.path.isdir(os.path.join(c.REAL_ROOT, s, "gn7")) for s in c.SESSIONS) < len(c.SESSIONS):
        assert c.main([]) == 2 and c.main(["--root", c.REAL_ROOT, "--print"]) == 2
    fake = tmp_path / "fake_gn_e7"
    for s in c.SESSIONS[:10]:
        (fake / s / "gn7").mkdir(parents=True)
    monkeypatch.setattr(c, "REAL_ROOT", str(fake))
    assert "10 of 11" in c.refusal(str(fake)) and c.main(["--root", str(fake)]) == 2
    monkeypatch.undo()

    dry = os.environ.get("GN_E7_DRYRUN_BUNDLES")
    if dry:
        path, F = fill_and_check(dry, "dryrun")
        assert c.run(dry, str(planted_digit(path)))["fails"]


S26_IMAGE_A = "py3.13.15|torch2.11.0+cu128|cuda12.8|cudnn91900|driver580.178.04"
S26_IMAGE_B = "py3.13.16|torch2.11.0+cu130|cuda13.0|cudnn92700|driver580.178.04"
S26_TIMINGS_S10 = {"ogc_preflight_s": 31.79293417930603, "restore_s": 8.115931749343872, "install_s": 125.90117955207825,
                   "c3dgs_build_s": 218.1305854320526, "gn_e7_room_h1_s": 13020.249284744263,
                   "gn_e7_truck_h1_s": 8430.161714553833}
S26_TIMINGS_S11 = {"ogc_preflight_s": 48.48928737640381, "restore_s": 22.22728157043457,
                   "gsplat_wheel_build_s": 4034.7761240005493, "install_s": 4166.903070449829,
                   "c3dgs_build_s": 226.65504908561707, "gn_e7_drjohnson_h1_s": 13440.281975984573}


def _s26_env(image, session):
    py, torch_, cuda, cudnn, driver = image.split("|")
    return {"python": py[2:], "torch": torch_[5:], "torch_cuda": cuda[4:], "cudnn": int(cudnn[5:]), "session": session,
            "nvidia_smi": f"Tesla T4, {driver[6:]}, 15360 MiB\nTesla T4, {driver[6:]}, 15360 MiB"}


def _s26_two_image_root(root, noise=None, deltas=None):
    """Stand-in bundles shaped like E7's end: session S10 ran every half on one image but drjohnson's seed-1 half, and S11
    (cumulative) ran that half on another image and built the wheel. ``noise(i, scene)`` gives a scene's seed-pair noise."""
    import e5
    import e7_scenes as es

    def row_session(scene, row, p):
        late = scene == "drjohnson" and p["seed"] == 1
        return {**row, "session": "S11" if late else "S10", "image": S26_IMAGE_B if late else S26_IMAGE_A,
                "j": str(p["j"]), "process_seed": str(p["seed"])}

    early, full = {}, {}
    for i, s in enumerate(es.SCENES):
        d = deltas(i) if deltas else {"R": 0.05, "G": 0.05 + 0.01 * (i - 3), "CG": 0.06 + 0.01 * (i - 3), "K": 0.08, "O": 0.07}
        if noise:
            nz = noise(i, s)
        else:
            f, g = (1 + i % 3) * (-1) ** i, (1 + (i + 1) % 3) * (-1) ** (i + 1)
            nz = {"R": 0.001 * (-1) ** i}
            nz["G"] = nz["R"] + 0.002 * f
            nz["CG"] = nz["G"] + 0.002 * g
        where = {e5.config_name(p["j"], p["seed"], r): p for p in es.processes(s) for r in es.process_rows(s, p)}
        rows = [row_session(s, r, where[r["config"]]) for r in _e7_rows(s, d, nz, 0.005 * (1 + i % 2))]
        full[s] = rows
        early[s] = [r for r in rows if r["session"] == "S10"]
    _e7_bundles(root, early, "S10")
    _e7_bundles(root, full, "S11")
    for sess, image, tim in (("S10", S26_IMAGE_A, S26_TIMINGS_S10), ("S11", S26_IMAGE_B, S26_TIMINGS_S11)):
        d = os.path.join(root, sess, "gn7")
        with open(os.path.join(d, f"gn5_env_{sess}.json"), "w") as f:
            json.dump(_s26_env(image, sess), f)
        with open(os.path.join(d, f"timings_{sess}.json"), "w") as f:
            json.dump(tim, f)
    return root


def _s26_skeleton():
    return open(os.path.join(os.path.dirname(HERE), "..", "kaggle", "drafts", "FINDINGS_s26_E7_DRAFT.md"),
                encoding="utf-8").read().replace("\r\n", "\n")


def test_check_s26_counts_a_built_wheel_once_in_setup(tmp_path):
    """install_s already holds gsplat_wheel_build_s (kaggle/build_gn_e5_bench.py:385, :409, :422): a session that built the
    wheel (S11's timings) and one that restored it (S10's) each count preflight, restore, install and the C3DGS build, and
    the session rows check_s26 fills say so."""
    import check_s26 as c

    assert c.session_seconds(S26_TIMINGS_S10) == (pytest.approx(383.9406, abs=1e-3), pytest.approx(21450.4110, abs=1e-3))
    s11 = S26_TIMINGS_S11
    setup, jobs = c.session_seconds(s11)
    assert setup == pytest.approx(s11["ogc_preflight_s"] + s11["restore_s"] + s11["install_s"] + s11["c3dgs_build_s"])
    assert setup == pytest.approx(4464.2747, abs=1e-3) and jobs == s11["gn_e7_drjohnson_h1_s"]
    assert "gsplat_wheel_build_s" not in S26_TIMINGS_S10

    out, _ = c.facts(_s26_two_image_root(str(tmp_path / "bundles")))
    rows = {r.split(" | ")[0][2:]: r for r in out["block:session_rows"]}
    assert rows["S11"].endswith("| 4,464.3 | 17,904.6 |") and "8,499.1" not in rows["S11"]
    assert rows["S10"].endswith("| 383.9 | 21,834.4 |")


def test_check_s26_names_both_images_and_the_two_sentences(tmp_path):
    """18 b and Note 2 C6 in FINDINGS section 26: both image strings are filled from the rows, match each session's env
    file and pass the numeric-token check; the spans come from the rows and match the tool (drjohnson's j = 0 pair only);
    a wrong image, a session with two images, an env file disagreeing or a missing sentence each fail; on the real root the
    expected shape is required, tested here on hand-made facts without reading a bundle."""
    import csv as _csv

    import check_s26 as c

    root = _s26_two_image_root(str(tmp_path / "bundles"))
    out, F = c.facts(root)
    assert out["image_S1_S10"] == S26_IMAGE_A and out["image_S11"] == S26_IMAGE_B
    assert out["image_change"] == "Kaggle's image changed between S10 and S11"
    assert out["image_span"] == ("Spanning images (Note 2 C6): the j = 0 seed pair of drjohnson; the seed-0 curve of no "
                                 "scene; the seed-1 curve of no scene")
    assert F["image_problems"] == []
    V = F["V"]
    assert [s for s in V["scenes"] if V["primaries"]["refit"]["per_scene"][s]["spans_images"]["j0_pair"]] == ["drjohnson"]

    path = tmp_path / "filled.md"
    filled = c.fill(_s26_skeleton(), out)
    path.write_text(filled, encoding="utf-8", newline="\n")
    assert c.run(root, str(path))["fails"] == []
    assert f"S1-S10 ran on `{S26_IMAGE_A}`, S11 on `{S26_IMAGE_B}`" in filled

    def fails_with(text, name):
        p = tmp_path / name
        p.write_text(text, encoding="utf-8", newline="\n")
        return c.run(root, str(p))["fails"]

    bad = fails_with(filled.replace(S26_IMAGE_B, S26_IMAGE_B.replace("92700", "92701"), 1), "image.md")
    assert any("number not in the text" in x and "92700" in x for x in bad)
    assert fails_with(filled, "same.md") == []
    for s in c.SENTENCES:
        assert any("is in the section" in x for x in fails_with(filled.replace(s, "**Removed:**"), "sentence.md")), s

    env = tmp_path / "bundles" / "S11" / "gn7" / "gn5_env_S11.json"
    keep = env.read_text()
    env.write_text(json.dumps(_s26_env(S26_IMAGE_A, "S11")))
    assert any("env file" in x for x in c.facts(root)[1]["image_problems"])
    env.write_text(keep)

    csv_path = tmp_path / "bundles" / "S11" / "gn7" / "gn5_results_room.csv"
    keep = csv_path.read_bytes()
    with open(csv_path, newline="") as f:
        rows = list(_csv.DictReader(f))
    rows[-1]["image"] = S26_IMAGE_B
    with open(csv_path, "w", newline="") as f:
        w = _csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        problems = c.facts(root)[1]["image_problems"]
    except Exception as e:  # the carried row differs from S10's: the tool's combiner refuses, which also stops the check
        assert "hold different rows" in str(e)
    else:
        assert any("2 image strings" in x for x in problems)
    csv_path.write_bytes(keep)

    V = c.facts(root)[1]["V"]
    rows_, _, B = c.load(root)
    assert c.image_facts(rows_, B, V)[1] == []
    assert any("not all eleven" in x for x in c.image_facts(rows_, B, V, strict=True)[1])


def test_check_s26_exploratory_sensitivity_on_synthetic_seven_scenes(tmp_path):
    """The exploratory sensitivity declared before E7's unblinding (kaggle/HANDOFF.md), on synthetic bundles of all seven
    scenes: drjohnson's v_s leaves SD_pool, whose degrees of freedom drop by one; SE = SD_pool / sqrt(7), Delta_bar still
    over seven scenes; the t's at six degrees of freedom; every per-scene Delta and the tool's verdict unchanged; the label
    in the text; a planted digit caught; with the full noise the function reproduces the tool's tests; a drjohnson noise that
    dominates can flip the reading, and the outcome of record stays the pre-registered one. bench/gn/e7.py has none of it."""
    from scipy.stats import t

    import check_s26 as c
    import e7_scenes as es

    root = _s26_two_image_root(str(tmp_path / "bundles"))
    out, F = c.facts(root)
    V, ex = F["V"], F["exploratory"]
    assert ex["reproduces_tool"] and all(ex["agree"])
    for k in c.ORDER:
        per = V["primaries"][k]["noise"]["per_scene"]
        vs = [per[s]["v_s"] for s in es.SCENES if s != "drjohnson"]
        sd = (sum(vs) / 6) ** 0.5
        assert len(vs) == 6 and ex["noise"][k]["n_noise"] == 6
        assert ex["noise"][k]["SD_pool"] == pytest.approx(sd) and ex["noise"][k]["SE"] == pytest.approx(sd / 7 ** 0.5)
        assert ex["prim"][k]["bar"] == V["tests"]["inputs"][k]["bar"]
        assert ex["prim"][k]["deltas"] == V["tests"]["inputs"][k]["deltas"]
        assert ex["prim"][k]["df"] == 6
        sup, eqv = ex["tests"]["superiority"], ex["tests"]["equivalence"]
        qs, qe = (0.9875, 0.975)[sup["results"][k]["position"] - 1], (0.975, 0.95)[eqv["results"][k]["position"] - 1]
        assert sup["results"][k]["critical_t"] == pytest.approx(t.ppf(qs, 6))
        assert eqv["results"][k]["critical_t"] == pytest.approx(t.ppf(qe, 6))
        assert sup["results"][k]["needed"] == 5
    assert V["primaries"]["refit"]["noise"]["n"] == 7 and V["n"] == 7

    label = out["exp_label"]
    assert label.startswith("exploratory, declared at `") and label.endswith(
        "before unblinding; the verdict is the pre-registered computation")
    filled = c.fill(_s26_skeleton(), out)
    assert f"**{label}.**" in filled and "6 degrees of freedom" in filled
    path = tmp_path / "filled.md"
    path.write_text(filled, encoding="utf-8", newline="\n")
    assert c.run(root, str(path))["fails"] == []
    summary = filled[filled.index("## Summary paragraph"):filled.index("## Sources entry")]
    assert "exploratory" not in summary.lower()
    row = next(ln for ln in filled.splitlines() if ln.startswith("| `SD_pool` | ") and ln.count("|") == 6)
    i = row.rindex(".") + 3
    bad = tmp_path / "digit.md"
    bad.write_text(filled.replace(row, row[:i] + str((int(row[i]) + 1) % 10) + row[i + 1:]), encoding="utf-8", newline="\n")
    assert any("number not in the text" in x for x in c.run(root, str(bad))["fails"])

    # Only drjohnson's pair is noisy: the pre-registered tests see it, this reading does not, and the record does not move
    def noisy(i, s):
        v = 1.0 if s == "drjohnson" else 0.001 * (-1) ** i
        return {"R": 0.0, "G": v, "CG": v + 0.001 * (-1) ** i}

    root2 = _s26_two_image_root(str(tmp_path / "noisy"), noise=noisy,
                                deltas=lambda i: {"R": 0.05, "G": 0.25, "CG": 0.26, "K": 0.08, "O": 0.07})
    out2, F2 = c.facts(root2)
    assert F2["exploratory"]["reproduces_tool"]
    assert F2["V"]["outcomes"]["refit"] == "neither"
    assert F2["exploratory"]["outcomes"]["refit"] == "superior, positive; not equivalent"
    assert any(r.startswith("| Δ_refit | neither | superior, positive; not equivalent | yes |")
               for r in out2["block:exp_outcome_rows"])
    assert out2["outcome_refit"] == "neither"

    src = open(os.path.join(HERE, "e7.py"), encoding="utf-8").read()
    assert "EXPLORATORY" not in src and "exploratory" not in src
    assert "exp_" not in out["block:primary_stats"][0]


def test_check_s26_post_hoc_block_on_synthetic_seven_scenes(tmp_path):
    """The post-hoc block on synthetic bundles of all seven scenes, by hand: the shrink and its ratios, kitchen's share, the
    other six's mean, the scene-spread SE with its own Holm order at n - 1 degrees of freedom, the replicate-based SE, g.5's
    sign count and mean, g.6's ratio, K and CG against P1. It changes no pre-registered value; its strings are labelled,
    checked and counted apart; a planted digit is caught; each bundle's source commit is its ingest, on git's record only."""
    import copy

    from scipy.stats import t

    import check_s26 as c
    import e7
    import e7_scenes as es

    def delta(i):
        return {"R": 0.05, "G": 0.05 + 0.01 * (i - 3), "CG": 0.06 + 0.01 * (i - 3), "K": 0.08 + 0.01 * i, "O": 0.07}

    root = _s26_two_image_root(str(tmp_path / "bundles"), deltas=delta)
    out, F = c.facts(root)
    V, ph = F["V"], F["post_hoc"]
    assert all(ph["agree"])
    P = V["primaries"]
    p1 = sum(V["secondaries"]["g3_P1_own_grid"]["P1"]["P"][s] for s in es.SCENES) / 7
    assert ph["p1"] == pytest.approx(p1) and ph["pft"] == pytest.approx(0.05) and ph["shrink"] == pytest.approx(p1 - 0.05)
    assert ph["delta_over_shrink"] == pytest.approx(0.07 / (p1 - 0.05))
    for k in c.ORDER:
        assert ph["bar_over_shrink"][k] == pytest.approx(abs(P[k]["delta_bar"]) / (p1 - 0.05))

    d = {s: P["refit"]["per_scene"][s]["delta"] for s in es.SCENES}
    total = sum(d.values())
    assert ph["scene"]["value"] == d["kitchen"] and ph["scene"]["share"] == pytest.approx(d["kitchen"] / total)
    assert ph["scene"]["others_mean"] == pytest.approx((total - d["kitchen"]) / 6)
    assert ph["scene"]["beyond"]["refit"] == [s for s in V["scenes"] if abs(d[s]) > 0.07]

    for k in c.ORDER:
        vals = [P[k]["per_scene"][s]["delta"] for s in es.SCENES]
        m = sum(vals) / 7
        se = (sum((x - m) ** 2 for x in vals) / 6) ** 0.5 / 7 ** 0.5
        a = ph["scene_spread"]
        assert a["se"][k] == pytest.approx(se)
        pos = a["tests"]["equivalence"]["results"][k]["position"]
        assert a["tests"]["equivalence"]["results"][k]["critical_t"] == pytest.approx(t.ppf((0.975, 0.95)[pos - 1], 6))
    order = ph["scene_spread"]["tests"]["equivalence"]["order"]
    mm = {k: ph["scene_spread"]["tests"]["equivalence"]["results"][k]["m"] for k in c.ORDER}
    assert order == sorted(c.ORDER, key=lambda k: -mm[k])

    g5 = V["secondaries"]["g5_bd_noise"]["P1"]["per_scene"]
    assert ph["g5"]["P1"]["n_negative"] == sum(1 for v in g5.values() if v["difference"] < 0) and ph["g5"]["P1"]["n"] == 7

    # A replicate SD set by hand: SE = SD / sqrt(7) for both primaries, the ratio to each SD_pool, the outcomes re-derived
    rows, _, _ = c.load(root)
    V2 = copy.deepcopy(V)
    V2["secondaries"]["g6_replicate"]["sd_across_scenes"]["pair_replicate_minus_R"] = 0.034
    ph2 = c.post_hoc(V2, F["ind"], rows, e7.outcome)
    assert ph2["replicate"]["se"] == {k: pytest.approx(0.034 / 7 ** 0.5) for k in c.ORDER}
    for k in c.ORDER:
        assert ph2["g6_ratio"][k] == pytest.approx(0.034 / P[k]["noise"]["SD_pool"])
    assert V2["outcomes"] == V["outcomes"]
    # K and CG against P1, from the means of their own BDs
    bd_k = sum(V["secondaries"]["g1_codebook_alone"]["K_minus_R"]["per_scene"][s]["BD_K"] for s in es.SCENES) / 7
    assert ph["arms"]["K"] == pytest.approx(bd_k) and ph["arms"]["K_lost"] == pytest.approx((p1 - bd_k) / (p1 - 0.05))

    # Filled, checked and counted apart; the pre-registered text does not move; a planted digit is caught
    filled = c.fill(_s26_skeleton(), out)
    path = tmp_path / "filled.md"
    path.write_text(filled, encoding="utf-8", newline="\n")
    res = c.run(root, str(path))
    assert res["fails"] == [] and 0 < res["n_post_hoc"] < res["n_numbers"]
    assert c.POST_HOC_LABEL == "post-hoc, computed after unblinding, undeclared" and f"**{c.POST_HOC_LABEL}.**" in filled
    summary = filled[filled.index("## Summary paragraph"):filled.index("## Sources entry")]
    assert "post-hoc" not in summary.lower() and out["ph_scene"] not in summary
    verdict = filled[filled.index("### The verdict"):filled.index("### The primaries per scene")]
    assert "post-hoc" not in verdict.lower()
    s = out["ph_shrink"]
    bad = tmp_path / "digit.md"
    bad.write_text(filled.replace(s, s.replace("minus P_FT 0.", "minus P_FT 1.")), encoding="utf-8", newline="\n")
    assert any("ph_shrink" in x for x in c.run(root, str(bad))["fails"])

    # Source commits: git's record only, no bundle is opened
    assert c.bundle_commits("S1")[0] == "b592a57e" and c.bundle_commits("S7")[0] == "a35487ab"
    assert c.bundle_commits("S11") == ["32758a0e"] and c.bundle_commits("S1")[1:] == ["c8ba01f3"]


def test_e7_notebooks_rebuild_and_name_their_session():
    """kaggle/build_gn_e7_bench.py: the eleven committed notebooks equal the builder's output; titles "E7 OGC
    FT-dissection S1"-"S11" from kaggle/e7_sessions.json (Amendment 20 note 1); E7_bundle_S#.zip under gn7/; E7's job
    with --halves per lane entry; the carry-over of halves planned for earlier sessions; the restore without work
    directories; every earlier session's output attached; every code cell compiles."""
    import build_gn_e7_bench as b7

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    plan = json.load(open(os.path.join(kg, "e7_sessions.json")))["sessions"]
    assert b7.SESSIONS == tuple(f"S{i}" for i in range(1, 12)) == tuple(plan)
    for i, s in enumerate(b7.SESSIONS):
        nb = {"cells": b7.cells_for(s),
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        assert open(os.path.join(kg, f"gn_e7_bench_{s}.ipynb"), encoding="utf-8").read() == json.dumps(
            nb, indent=1, ensure_ascii=False) + "\n", s
        t = f"E7 OGC FT-dissection {s}"
        md = nb["cells"][0]["source"]
        assert md.startswith(f"# {t}") and f"Kaggle notebook title: **{t}**" in md
        for scene, half in b7.entries(s):
            assert f"**{scene}** (seed {half}" in md, (s, scene)
        earlier = b7.SESSIONS[:i]
        assert all(f'"E7 OGC FT-dissection {e}"' in md for e in earlier) and ("every earlier E7 session" in md) == bool(i)
        code = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile(c["source"], s, "exec")
        assert f'SESSION = "{s}"' in code and 'BUNDLE = f"{WORK}/E7_bundle_{SESSION}"' in code and 'arc="gn7"' in code
        assert "kaggle/gn_e7_scene.py" in code and "import e7_scenes as es" in code and "gn_e5_scene" not in code
        assert '"--halves", str(half)' in code and 'name = f"gn_e7_{scene}_h{half}"' in code
        assert 'json.dump({"e7": True, "session": SESSION' in code and "e5_sessions" not in code
        assert 'for sub, dst in (("e7_inria", INRIA_DIR),):' in code and '"gn5_work"' not in code
        assert "def carried_scenes(out_dir, lanes):" in code and "es.half_processes(scene, (half,))" in code


def _carried(session, metas, lanes=None):
    """build_gn_e7_bench's carry-over function, run on hand-made metas."""
    import build_gn_e7_bench as b7

    kg = os.path.join(os.path.dirname(os.path.dirname(HERE)), "kaggle")
    ns = {"json": json, "os": os, "SESSION": session, "ASSIGNMENT": os.path.join(kg, "e7_sessions.json")}
    import e7_scenes

    ns["es"] = e7_scenes
    exec(b7.CARRIED_E7, ns)
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        for scene, m in metas.items():
            json.dump({"scene": scene, **m}, open(os.path.join(d, f"gn5_meta_{scene}.json"), "w"))
        return ns["carried_scenes"](d, lanes if lanes is not None else b7.PLAN[session]["lanes"])


def test_e7_carry_over_of_halves():
    """Note 4 with Amendment 20 note 1: a half planned for an earlier session is carried when a process of it is not
    settled (or never started), never when it is settled, dropped or stopped, never one planned for this or a later
    session, never one in this session's own lane."""
    settled0 = {k: {"settled": True} for k in ("j-1_p0", "j0_p0", "j+1_p0")}
    assert _carried("S2", {"room": {"processes": settled0}}) == []
    assert _carried("S2", {"room": {"processes": {**settled0, "j+1_p0": {"settled": False}}}}) == [
        {"scene": "room", "half": 0}]
    assert _carried("S2", {"room": {"processes": {"j-1_p0": {"settled": True}}}}) == [{"scene": "room", "half": 0}]
    assert _carried("S2", {"room": {"processes": {}, "dropped": {"reason": "x"}}}) == []
    assert _carried("S2", {"room": {"processes": {}, "stopped_17i": {"reason": "x"}}}) == []
    assert _carried("S1", {"kitchen": {"processes": {}}}) == []  # kitchen's seed-0 half is S2's
    assert _carried("S9", {"kitchen": {"processes": settled0}}) == [{"scene": "kitchen", "half": 1}]  # S8's, unsettled
    assert _carried("S8", {"kitchen": {"processes": settled0}}) == []  # S8's own lane


E7_E5_E6_FILES_SHA256 = {  # sha256 of each file's content at 53dde708 (Amendment 20), LF line endings
    "kaggle/e5_scenes.py": "91358c31ca4aec1e1c2b14434f9cb0a58a3b3d2147cc60e9d908a26e723190db",
    "bench/gn/e5.py": "4e444ae6205e283c6257f99d0159d883762daa9294d250951f7db48e3e1e4b5e",
    "bench/gn/e5_verdict.py": "7a939fa713a6b5f4b09f26f6809f73d838e0c97115d16165b6bad70e81ffe6ae",
    "kaggle/gn_e5_scene.py": "2c83bf106645791e242b048b7948de2ab758ee563b0b4aeb98caf529297283bb",
    "bench/gn/e5_estimate.py": "9735a29e0ff6832ce91b1d6a941c730f2b06b23da2243aa19f0a7b8c8689426e",
    "bench/gn/e5_feasibility.py": "e63b9090bf30e933584d03925e9648df5974f44cbfd61b42bd27b14d6d9e6234",
    "kaggle/build_gn_e5_bench.py": "0da014d4ad17b7051c19dc20bf73aa5b29e186efbf6fc6811598266a18950757",
    "kaggle/gn_e5_bench_S1.ipynb": "32f7adbc88868cf4eca3801f6672c6aa124aa8b978c2252bbd5f884420d3eacf",
    "kaggle/gn_e5_bench_S2.ipynb": "ed9927ac8de23d03a247dcfd69137638023b874a36ad5f9ee816629f6de25c03",
    "kaggle/gn_e5_bench_S3.ipynb": "3d72bceebb7c492cf294bfa7030c73f974ec4ed1fa66c82943a7ec0b93aaccf1",
    "kaggle/e5_hooks.py": "3d85ceebc0c4cb8cf7d06e9820105d8497754d9568ea77e684ed09df25066548",
    "kaggle/e5_data.py": "2bb5c397fdfe9d9bbd99d6c421623eff100368a2ec2f2f7299dfdccd88b84dd8",
    "kaggle/e6_scenes.py": "eb0fcac52ca2c10bbaed167eabc0e518a014267770620474948efc5b898f9ff7",
    "kaggle/gn_e6_scene.py": "ed84b70badb53c9915d888a8cd5f921e5c43fbe3bdd9073f8f9d1205fedad5f1",
    "bench/gn/e6.py": "3b8b459913f540351013f59e05a91aca1fe5dd41079d76794e36565fa53841f6",
    "bench/gn/e6_estimate.py": "c1db3b1151391f34e701b298306f34eaf22959d0a063df8626ea9995f16dc801",
    "bench/gn/e6_feasibility.py": "3f91310a16e363662d106a1a4fedc7dcebfdc62208b013d5cb21660888a2de88",
    "kaggle/build_gn_e6_bench.py": "5257e49f2461ddcfbdb7c87d6b31d9f01a107077dadcb2094f382263cc12b4d3",
    "kaggle/e6_sessions.json": "7a8361ea00d1baaf13366a0c1482805f216b723e6c8a911a5babe9cd7ee6f1b9",
    "kaggle/gn_e6_bench_S1.ipynb": "2a5efada252c685229872b8c7216a854a0b88d9e93c2033c4af0ad6c9de39fee",
    "kaggle/gn_e6_bench_S2.ipynb": "da03a12bef4c92818c893b3f4dfee830a8beddb69dc8713ef90b2910d1437f11",
    "kaggle/gn_e6_bench_S3.ipynb": "a8bdaa6f85d7f8d4ebf5ef911a9480727dc7c65b8feb726a62e69b3f7297e43e",
    "kaggle/gn_e6_bench_S4.ipynb": "7e8667adb1986621c7a8bf20a2fea05ba8a8e2543a7a36157b2ab411e6bf6f57",
    "kaggle/gn_e6_bench_S5.ipynb": "cbf16e3a457ea1389895afb44ed46607475e08644f3db3ae24a8addbb457434f",
}


def test_e7_leaves_e5_and_e6_files_byte_identical():
    """Amendment 20 k: E5's files (Amendment 19 g's list, with e5_hooks.py and e5_data.py as E6's test pins them) and
    E6's (e6_scenes.py, gn_e6_scene.py, e6.py, e6_estimate.py, e6_feasibility.py, build_gn_e6_bench.py, e6_sessions.json
    and the five notebooks) are byte-identical to 53dde708 (CRLF normalised to LF, as the repository stores them). The
    FINDINGS checkers of sections 19-25 run in this suite unchanged (test_findings_section_19 ... _25)."""
    import hashlib

    repo = os.path.dirname(os.path.dirname(HERE))
    for rel, want in E7_E5_E6_FILES_SHA256.items():
        data = open(os.path.join(repo, *rel.split("/")), "rb").read().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == want, rel
    assert set(E6_E5_FILES_SHA256.items()) <= set(E7_E5_E6_FILES_SHA256.items())  # E6's pins, unchanged since f7716485
    for n in range(19, 26):
        assert callable(globals()[f"test_findings_section_{n}_numbers_recheck_from_the_repo"]), n


# ---------------------------------------------------------------------------------------------------- E10 (Amendment 22)
def _e10():
    import e10_cells as c
    import e10_schur as s

    return c, s


def test_e10_c3dgs_rule_is_its_updates_fixed_point():
    """Amendment 22 d: C3DGS's rule is the importance-weighted mean of each codeword's members with eps 1e-5 in the
    denominator (vq.py:46-58), the importance over its maximum (vq.py:87): the explicit sums agree, C3DGS's EMA step with
    every point in the batch and the labels fixed leaves it unchanged, scaling the importance changes nothing, and a
    codeword without members is 0."""
    c, _ = _e10()
    g = torch.Generator().manual_seed(4)
    x = torch.randn(200, 48, generator=g)
    L = torch.randint(0, 9, (200,), generator=g)
    L[L == 8] = 7  # codeword 8 has no member
    w = torch.rand(200, generator=g) + 0.1
    C = c.c3dgs_rule(x, L, w, 10)
    wn = (w / w.max()).double()
    for k in range(10):
        m = L == k
        ref = (x.double()[m] * wn[m, None]).sum(0) / (wn[m].sum() + 1e-5) if m.any() else torch.zeros(48, dtype=torch.float64)
        assert torch.allclose(C[k].double(), ref, atol=1e-6), k
    assert torch.equal(C[8], torch.zeros(48)) and torch.equal(C[9], torch.zeros(48))
    assert torch.allclose(c.c3dgs_rule(x, L, 7.0 * w, 10), C)
    num = torch.zeros(10, 48, dtype=torch.float64).index_add_(0, L, x.double() * wn[:, None])
    den = torch.zeros(10, dtype=torch.float64).index_add_(0, L, wn)
    ema = 0.8 * C.double() + 0.2 * (num / (den[:, None] + 1e-5))  # vq.py:54-58 with decay 0.8 (arguments:78)
    assert torch.allclose(ema, C.double(), atol=1e-6)


def test_e10_ogc_rule_reproduces_ogcs_codeword_step(tmp_path):
    """Amendment 22 d (R43 a): on a seeded synthetic case without empty clusters, OGC's released gram_kmeans with
    iters = 1 returns one codeword update on the labels its first assignment gives from its seeded draw; ogc_rule (the
    wrapper of ogc_derived.ogc_arith()'s update) on those labels, rebuilt with ogc_init and ogc_arith()'s assign, equals
    it. Needs OGC's clone (GN_OGC_SRC), as the existing OGC tests."""
    import e4p_ogc as og
    import e4q

    c, _ = _e10()
    clone = _ogc_clone(tmp_path)
    if clone is None:
        pytest.skip("GN_OGC_SRC is not set (a local clone of moholo-founder/ogc-3dgs or its URL)")
    vqmod = og.load_vq(clone)
    assign, _, _ = _ogc_arith()
    K = 24
    for seed in range(20):
        x, M, _, _, _ = _e4q_case(n=400, K=K, seed=seed)
        Cs, _ = e4q.ogc_init(x, M, K, seed=0)
        Ls = e4q.start_labels(x, M, Cs, assign_fn=assign)
        if bool((torch.bincount(Ls.long(), minlength=K) > 0).all()):
            break
    else:
        raise AssertionError("no seed gave a case without empty clusters")
    C_ogc, _ = vqmod.gram_kmeans(_ogc_layout(x), gm.unpack(M.float()), K, metric="gram", iters=1, device="cpu",
                                 chunk=x.shape[0], seed=0, lam=1e-3)
    C48 = C_ogc.permute(0, 2, 1).reshape(K, 48).float()
    C = c.ogc_rule(x, Ls, M, K, 1e-3)
    assert torch.allclose(C, C48, rtol=1e-6, atol=1e-6), float((C - C48).abs().max())


def test_e10_sanity_bound_and_cells():
    """Amendment 22 d (R43 b): d_rel is 0 for a codebook against itself, about sqrt(2) for two independent codebooks of
    the same spread (mismatched indices), the verdict follows the declared bound 0.5; ``cells`` gives the four cells,
    the c cells with C3DGS's labels and the o cells with OGC's."""
    c, _ = _e10()
    g = torch.Generator().manual_seed(5)
    A, B = torch.randn(4096, 48, generator=g), torch.randn(4096, 48, generator=g)
    used = torch.ones(4096, dtype=torch.bool)
    assert c.d_rel(A, A, used)["d_rel"] == 0.0
    assert 1.3 < c.d_rel(A, B, used)["d_rel"] < 1.55
    L = torch.arange(4096)
    ok = c.sanity({"e10_oo": (A, L), "ogc_gram": (A + 0.01, L), "e10_cc": (B, L), "c3dgs": (B, L)}, 4096)
    assert ok["ok"] and ok["verdict"] == "ok" and c.SANITY_BOUND == 0.5
    bad = c.sanity({"e10_oo": (A, L), "ogc_gram": (B, L), "e10_cc": (B, L), "c3dgs": (B, L)}, 4096)
    assert not bad["ok"] and bad["verdict"] == "check the wiring" and "check the wiring" in c.sanity_line(bad)
    x, M, _, _, _ = _e4q_case(n=200, K=8, seed=1)
    Lc, Lo = torch.randint(0, 8, (200,), generator=g), torch.randint(0, 8, (200,), generator=g)
    cells = c.cells(x, torch.rand(200, generator=g) + 0.1, M, Lc, Lo, 8)
    assert list(cells) == list(c.CELLS)
    assert torch.equal(cells["e10_cc"][1], Lc) and torch.equal(cells["e10_co"][1], Lc)
    assert torch.equal(cells["e10_oc"][1], Lo) and torch.equal(cells["e10_oo"][1], Lo)
    assert all(C.shape == (8, 48) for C, _ in cells.values())


def test_e10_schur_pieces():
    """Amendment 22 f: the packed 16 x 16 unpacks as gn_metric's; e^T (I_3 (x) M) e and 3 tr M; the ridge (noise-scaled
    with the floor, and fixed); quad, delta and the trace correction against the explicit 48 x 48 Schur complement;
    rho_e, rho_tr, f and g on hand values; the half-step shares."""
    _, s = _e10()
    g = torch.Generator().manual_seed(6)
    n, d = 7, 2
    a = torch.randn(n, 16, 5, generator=g, dtype=torch.float64)
    Mfull = a @ a.transpose(1, 2)
    P = gm.pack(Mfull)
    assert torch.allclose(s.unpack16(P), Mfull) and torch.allclose(s.unpack16(P), gm.unpack(P))
    e = torch.randn(n, 48, generator=g, dtype=torch.float64)
    Hcc = torch.stack([torch.kron(Mfull[i], torch.eye(3, dtype=torch.float64)) for i in range(n)])  # (k, c) order
    assert torch.allclose(s.colour_quadratic(P, e), torch.einsum("ni,nij,nj->n", e, Hcc, e))
    assert torch.allclose(s.colour_trace(P), torch.diagonal(Hcc, dim1=1, dim2=2).sum(1))
    Hcg = torch.randn(n, 48, d, generator=g, dtype=torch.float64)
    b = torch.randn(n, d, d, generator=g, dtype=torch.float64)
    Hgg = b @ b.transpose(1, 2) + 0.1 * torch.eye(d, dtype=torch.float64)
    nv = torch.tensor([0, 1, 4, 16, 100, 4096, 10 ** 6])
    lam = s.ridge(Hgg, nv)
    tr = torch.diagonal(Hgg, dim1=1, dim2=2).sum(1) / d
    fac = torch.maximum(torch.where(nv > 0, 1.0 / torch.sqrt(64.0 * nv.clamp(min=1).double()), torch.full((n,), 1e-3,
                                    dtype=torch.float64)), torch.full((n,), 1e-3, dtype=torch.float64))
    assert torch.allclose(lam, tr * fac + 1e-20) and torch.allclose(s.ridge(Hgg, nv, fixed=1e-2), tr * 1e-2 + 1e-20)
    t = s.schur_terms(Hcg, Hgg, e, lam)
    A = Hgg + lam[:, None, None] * torch.eye(d, dtype=torch.float64)
    S = Hcc - Hcg @ torch.linalg.solve(A, Hcg.transpose(1, 2))
    assert torch.allclose(torch.einsum("ni,nij,nj->n", e, S, e), torch.einsum("ni,nij,nj->n", e, Hcc, e) - t["quad"])
    assert torch.allclose(torch.diagonal(S, dim1=1, dim2=2).sum(1), torch.diagonal(Hcc, dim1=1, dim2=2).sum(1) - t["trcorr"])
    assert torch.allclose(t["delta"], -torch.linalg.solve(A, torch.einsum("nkd,nk->nd", Hcg, e)))
    sm = s.summarize(torch.tensor([4.0, 6.0]), torch.tensor([1.0, 1.5]), torch.tensor([10.0]), torch.tensor([2.5]))
    assert abs(sm["rho_e"] - 0.75) < 1e-12 and abs(sm["f"] - 0.25) < 1e-12 and abs(sm["rho_tr"] - 0.75) < 1e-12
    assert abs(s.gain_db(100.0, 10.0) - 10 * math.log10(100 / 90)) < 1e-12 and s.gain_db(1.0, 2.0) is None
    hs = s.half_step_share(torch.tensor([[0.1, 0.0], [0.0, 0.3], [0.01, 0.01], [0.0, 0.0]]),
                           {"opacity": 0.1, "scaling_factor": 0.4})
    assert hs["opacity"] == 0.25 and hs["scaling_factor"] == 0.25 and hs["either"] == 0.5
    assert s.half_step_share(torch.zeros(3, 2), {"opacity": None, "scaling_factor": None})["either"] is None


def _soft_render(act, colors, camtoworld, K, width, height, settings, sh_degree=None):
    """A differentiable stand-in for gsplat's renderer (tests only): every splat a soft isotropic Gaussian footprint
    alpha_i exp(-d^2 / (2 sigma_i^2)) with sigma_i its mean scale projected, no occlusion, SH colours + 0.5 (camera at
    ``camtoworld``'s origin looking down +z). Unlike the toy renderer, whose blending weights are detached, it has
    gradients in opacity, scale and position."""
    import sh_basis as sb

    w2c = torch.linalg.inv(camtoworld)
    xc = act["means"] @ w2c[:3, :3].T + w2c[:3, 3]
    z = xc[:, 2].clamp(min=1e-3)
    u = K[0, 0] * xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * xc[:, 1] / z + K[1, 2]
    sig = act["scales"].mean(1) * K[0, 0] / z
    py, px = torch.meshgrid(torch.arange(height, dtype=torch.float32) + 0.5,
                            torch.arange(width, dtype=torch.float32) + 0.5, indexing="ij")
    d2 = (px[..., None] - u) ** 2 + (py[..., None] - v) ** 2
    w = act["opacities"] * torch.exp(-d2 / (2 * sig ** 2))  # [H, W, n]
    col = (sb.sh_basis(act["means"] - camtoworld[:3, 3], 3)[:, :, None] * colors).sum(1) + 0.5  # [n, 3]
    return w @ col, {}


def test_e10_probe_pass_estimates_the_gauss_newton_blocks():
    """Amendment 22 f with note 1: on a tiny scene (a differentiable stand-in renderer), the probe pass's H_cg and H_gg
    converge to the exact blocks from autograd Jacobians of the image, separately for the primary attributes (alpha, u)
    and for the secondary set's position, and the probe-consistent e^T H_cc e and tr H_cc too (many probes, a seeded run;
    relative Frobenius error under 10%); the primary blocks are not zero; the two halves are separate means; with the
    consistent estimates every splat's e^T S e is non-negative."""
    import types

    tr = types.SimpleNamespace(render_bruteforce=_soft_render)

    _, s = _e10()
    g = torch.Generator().manual_seed(7)
    n, W, H = 6, 6, 5
    splats = {"means": torch.stack([torch.rand(n, generator=g) * 0.6 - 0.3, torch.rand(n, generator=g) * 0.5 - 0.25,
                                    3.0 + torch.rand(n, generator=g)], 1),
              "quats": torch.randn(n, 4, generator=g), "scales": torch.full((n, 3), -1.6) + 0.2 * torch.randn(n, 3, generator=g),
              "opacities": torch.randn(n, generator=g) * 0.5, "sh0": torch.randn(n, 1, 3, generator=g) * 0.5 + 0.3,
              "shN": torch.randn(n, 15, 3, generator=g) * 0.1}
    K = torch.tensor([[6.0, 0.0, W / 2], [0.0, 6.0, H / 2], [0.0, 0.0, 1.0]])
    view = {"camtoworld": torch.eye(4), "K": K, "width": W, "height": H}
    st = gm.RenderSettings(packed=False, rasterize_mode="classic", camera_model="pinhole", with_ut=False,
                           with_eval3d=False, near_plane=0.01, far_plane=1e10, sh_degree=3)
    ids = torch.tensor([0, 2, 3, 5])
    e = torch.randn(4, 48, generator=g) * 0.1
    pp = s.probe_pass(splats, [view], st, ids, e48=e, render=tr.render_bruteforce, probes=6000, seed=1, with_xyz=True)

    def img(sh, alpha, logs, means):
        act = {"means": means, "quats": splats["quats"], "scales": torch.exp(logs), "opacities": alpha}
        return tr.render_bruteforce(act, sh, view["camtoworld"], K, W, H, st, sh_degree=3)[0].reshape(-1)

    x0 = (torch.cat([splats["sh0"], splats["shN"]], 1), torch.sigmoid(splats["opacities"]), splats["scales"],
          splats["means"])
    Jc, Ja, Jl, Jm = torch.autograd.functional.jacobian(img, x0)
    Jc = Jc.reshape(-1, n, 48)
    Jg = torch.cat([Ja[:, :, None], Jl.sum(-1, keepdim=True), Jm], -1)  # [pix, n, 5]
    Hcg = torch.einsum("pnk,pnd->nkd", Jc, Jg)[ids]
    Hgg = torch.einsum("pnd,pne->nde", Jg, Jg)[ids]
    eHe = torch.einsum("pnk,nk->pn", Jc[:, ids], e).pow(2).sum(0)
    trH = Jc[:, ids].pow(2).sum((0, 2))
    full_cg = (pp["Hcg_A"] + pp["Hcg_B"]) / 2
    full_gg = (pp["Hgg_A"] + pp["Hgg_B"]) / 2

    def rel(a, b):
        return float((a - b).norm() / b.norm())

    assert pp["d"] == 5 and pp["probes"] == 6000 and pp["consistent"]
    two, xyz = slice(0, 2), slice(2, 5)
    assert float(Hcg[:, :, two].norm()) > 0 and float(Hgg[:, two, two].norm()) > 0  # the primary blocks are not empty
    for sl in (two, xyz):
        assert rel(full_cg[:, :, sl], Hcg[:, :, sl]) < 0.1, (sl, rel(full_cg[:, :, sl], Hcg[:, :, sl]))
        assert rel(full_gg[:, sl, sl], Hgg[:, sl, sl]) < 0.1, (sl, rel(full_gg[:, sl, sl], Hgg[:, sl, sl]))
    assert rel((pp["eHe_A"] + pp["eHe_B"]) / 2, eHe) < 0.1 and rel((pp["trH_A"] + pp["trH_B"]) / 2, trH) < 0.1
    assert not torch.equal(pp["Hcg_A"], pp["Hcg_B"])
    # the report-only gradient norms (the smoke check): mean squared norm over probes -> ||J||_F^2 (all splats); on the
    # rows, exactly the H_gg diagonal the same probes give; nothing absent; the blocks check finite and nonzero
    gs = pp["grad_stats"]
    assert set(gs) == {"colour", "opacity", "log_scaling_factor_u", "xyz"} and all(v["n_none"] == 0 for v in gs.values())
    for nm, J in (("opacity", Ja), ("log_scaling_factor_u", Jl.sum(-1)), ("xyz", Jm), ("colour", Jc)):
        want = float(J.double().pow(2).sum())
        assert abs(gs[nm]["sumsq_all"] / 6000 - want) / want < 0.1, (nm, gs[nm]["sumsq_all"] / 6000, want)
        assert gs[nm]["rms_all"] > 0 and gs[nm]["n_probe_views"] == 6000
    for col, nm in ((0, "opacity"), (1, "log_scaling_factor_u")):
        diag = float(full_gg[:, col, col].double().sum())
        assert abs(gs[nm]["sumsq_rows"] / 6000 - diag) / diag < 1e-3, (nm, gs[nm]["sumsq_rows"] / 6000, diag)
    bc = s.blocks_check(pp)
    assert bc["finite"] and bc["nonzero"] and bc["A"]["n"] == 4 and bc["A"]["n_zero_trace"] == 0
    zero = {**pp, "Hgg_A": torch.zeros_like(pp["Hgg_A"])}
    assert not s.blocks_check(zero)["nonzero"] and s.blocks_check(zero)["A"]["n_zero_trace"] == 4
    nan = {**pp, "Hcg_B": pp["Hcg_B"].clone().fill_(float("nan"))}
    assert not s.blocks_check(nan)["finite"]
    for h in ("A", "B"):
        lam = s.ridge(pp[f"Hgg_{h}"][:, :2, :2], torch.ones(4) * 5)
        t = s.schur_terms(pp[f"Hcg_{h}"][:, :, :2], pp[f"Hgg_{h}"][:, :2, :2], e, lam)
        assert bool((pp[f"eHe_{h}"].double() - t["quad"] >= -1e-9).all())


def test_e10_training_only_context_raises_and_restores():
    """Amendment 22 g: inside TrainingOnly every listed test-view accessor (an attribute, a dict item, a module
    function) raises Forbidden on any use; on exit, also after an exception, the originals are back."""
    import types

    _, s = _e10()
    runner = types.SimpleNamespace(valset=[1, 2], trainset=[3])
    state = {"views_ii": ["v"], "gt": {}}
    mod = types.SimpleNamespace(eval_views=lambda *a: "evaluated")
    targets = [(runner, "valset", "runner.valset"), (state, "views_ii", "protocol ii views"),
               (mod, "eval_views", "eval_views")]
    with s.TrainingOnly(targets):
        assert runner.trainset == [3]
        for call in (lambda: runner.valset[0], lambda: len(runner.valset), lambda: list(runner.valset),
                     lambda: runner.valset.indices, lambda: state["views_ii"][0], lambda: mod.eval_views()):
            with pytest.raises(s.Forbidden):
                call()
    assert runner.valset == [1, 2] and state["views_ii"] == ["v"] and mod.eval_views() == "evaluated"
    with pytest.raises(ValueError):
        with s.TrainingOnly(targets):
            raise ValueError("inside")
    assert runner.valset == [1, 2] and state["views_ii"] == ["v"]


def test_e10_job_is_e5s_with_the_declared_differences():
    """Amendment 22 c, g: kaggle/gn_e10_scene.py runs E5's four processes without fine-tuning through kaggle/e10_run.py;
    every process writes c3dgs, ogc_gram and the four cells, which are also the rows whose loss counts as a primary
    row missing; the j = 0, seed 0 process writes R40's record and r40_step runs after the processes; the wrapper routes
    a config with "e10" to E10's hooks and every other config to e4p_hooks.install."""
    import e10_cells as c
    import e10_run
    import e5
    import gn_e10_scene as job

    assert job.WRAPPER.endswith("e10_run.py") and os.path.exists(job.WRAPPER)
    assert job.E10_ROWS == ("c3dgs", "ogc_gram") + c.CELLS
    assert [(p["j"], p["seed"]) for p in job.E10_PROCESSES] == [(p["j"], p["seed"]) for p in e5.E5_PROCESSES]
    assert not any(p["finetune"] for p in job.E10_PROCESSES) and job.R40_PROCESS == (0, 0)
    assert len(job.wanted_configs()) == 4 * 6
    src = open(job.__file__, encoding="utf-8").read()
    for tok in ('"e10": {"r40_record": r40_rec}', "for r in E10_ROWS)", "r40_step(ctx, full_cache",
                "e10s.TrainingOnly(targets)", '"finetune": {"rows": [],'):
        assert tok in src, tok
    calls = []
    real = e10_run._E4P_INSTALL
    try:
        e10_run._E4P_INSTALL = lambda **k: calls.append(("e4p", k)) or "e4p"
        c_install = c.install
        c.install = lambda **k: calls.append(("e10", k)) or "e10"
        import tempfile

        d = tempfile.mkdtemp()
        for flag, want in ((True, "e10"), (False, "e4p")):
            p = os.path.join(d, f"{flag}.json")
            json.dump({"e5": True, **({"e10": {"r40_record": None}} if flag else {})}, open(p, "w"))
            assert e10_run.install(fork=p) == want
        assert [k for k, _ in calls] == ["e10", "e4p"]
    finally:
        e10_run._E4P_INSTALL = real
        c.install = c_install


def test_e10_notebooks_sessions_and_pin(tmp_path, monkeypatch):
    """Amendment 22 c, g: two session notebooks, S1 drjohnson, playroom, truck and S2 kitchen, room, bonsai, counter
    (together the seven gate scenes), each with the pin, its checkout and the assertion, E10's job, bundle and attempt
    flag; every committed E10 notebook equals the builder's output at the pin it carries."""
    import importlib.util
    import re

    import e5_scenes

    repo = os.path.dirname(os.path.dirname(HERE))
    p = os.path.join(repo, "kaggle", "build_gn_e10_bench.py")
    spec = importlib.util.spec_from_file_location("build_gn_e10_bench", p)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    lanes = {k: v["lanes"] for k, v in b.PLAN.items()}
    assert lanes == {"S1": [["drjohnson", "playroom", "truck"]], "S2": [["kitchen", "room", "bonsai", "counter"]]}
    assert sorted(lanes["S1"][0] + lanes["S2"][0]) == sorted(e5_scenes.SCENES)
    for sess in b.SESSIONS:
        out = tmp_path / f"{sess}.ipynb"
        b.build(str(out), sess, "0123abcd")
        nb = json.load(open(out, encoding="utf-8"))
        code = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile(c["source"], "<cell>", "exec")
        for tok in ('PIN = "0123abcd"', "checkout -q {PIN}", "assert COMMIT.startswith(PIN)", "gn_e10_scene.py",
                    'BUNDLE = f"{WORK}/E10_bundle_{SESSION}"', '"e10": True', 'arc="gn10"', 'name.startswith("gn10_")'):
            assert tok in code, (sess, tok)
        assert "gn_e5_scene" not in code and nb["cells"][0]["source"].startswith(f"# E10 {sess}")
        committed = os.path.join(repo, "kaggle", f"gn_e10_bench_{sess}.ipynb")
        if os.path.exists(committed):
            text = open(committed, encoding="utf-8").read()
            (pin,) = re.findall(r'PIN = "([0-9a-f]+)"', "\n".join(c["source"] for c in json.loads(text)["cells"]
                                                                if c["cell_type"] == "code"))
            b.build(str(out), sess, pin)
            assert open(out, encoding="utf-8").read() == text, sess


def test_e10_analysis_contrasts_table_and_rules():
    """bench/gn/e10.py (Amendment 22 e, f, note 1) on synthetic inputs only (never the E10 bundles): the registered
    average over a pair's own overlap equals g2.bd_psnr_scaled; R44's identity and its two forms of I; the table's rows
    (interaction first); the drop rules with the ridge and probe-consistent disagreements."""
    import random

    import e10 as a
    import g2

    b1, p1 = [1.0e6, 2.0e6, 4.0e6], [28.0, 29.1, 30.0]
    b2, p2 = [1.1e6, 2.1e6, 4.4e6], [28.3, 29.2, 30.2]
    lo = max(math.log10(min(b1)), math.log10(min(b2)))
    hi = min(math.log10(max(b1)), math.log10(max(b2)))
    got = a.avg_registered(b2, p2, lo, hi) - a.avg_registered(b1, p1, lo, hi)
    assert abs(got - g2.bd_psnr_scaled(b1, p1, b2, p2)) < 1e-10
    assert abs(a.avg_pchip(b1, [29.0] * 3, lo, hi) - 29.0) < 1e-12

    rng = random.Random(0)
    for _ in range(20):
        A = {r: 29.0 + rng.uniform(-0.5, 0.5) for r in a.ROWS}
        C = a.contrasts(A)
        assert abs(C["P1*"] - (C["BD_assign"] + C["BD_codeword"])) < 1e-12
        assert abs(C["I"] - (C["BD_assign|o"] - C["BD_assign|c"])) < 1e-12
        assert abs(C["I"] - (C["BD_codeword|o"] - C["BD_codeword|c"])) < 1e-12
        assert abs(C["residual"] - ((A["ogc_gram"] - A["e10_oo"]) - (A["c3dgs"] - A["e10_cc"]))) < 1e-12

    def S(mean, half):
        return {"mean": mean, "ci90": [mean - half, mean + half]}

    def table(assign, codeword, inter, res=S(0.0, 0.01)):
        return a.r39_claim({"BD_assign": assign, "BD_codeword": codeword, "I": inter, "P1*": S(0.4, 0.01),
                            "residual": res})

    big, small = S(0.3, 0.05), S(0.0, 0.03)
    assert table(big, small, small)["row"] == 1
    assert table(small, big, small)["row"] == 2
    assert table(big, big, small)["row"] == 3
    assert table(big, big, S(-0.2, 0.05))["row"] == 4 and table(small, small, S(0.2, 0.05))["row"] == 4
    assert table(S(0.1, 0.05), small, small)["row"] == 5  # BD_assign neither carries nor negligible
    assert table(big, small, small, S(-0.2, 0.05))["residual_carries"]
    assert not table(big, small, small, S(-0.2, 0.05))["residual_carries_one_sided"]
    s7 = a.t_summary([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert s7["df"] == 6 and abs(s7["t"] - 1.9431802803927816) < 1e-9 and s7["n_positive"] == 7

    def r40_rec(g, g_fixed=None, g_cons=None):
        def reading(gg, gc):
            return {"rho_e": 0.8, "rho_tr": 0.9, "f": 0.2, "g_db": gg, "n_negative_eSe": 0, "share_negative_eSe": 0.0,
                    "half_step": {"either": 0.5}, "consistent": {"rho_e": 0.7, "rho_tr": 0.9, "f": 0.3, "g_db": gc}}
        rd = {"primary": reading(g, g if g_cons is None else g_cons),
              "fixed_0.001": reading(g if g_fixed is None else g_fixed, g), "fixed_0.01": reading(g, g)}
        return {"primary": rd, "half_A": rd, "half_B": rd, "xyz": {"computed": False}, "n_colour_quantized": 1,
                "pass_time_s": 1.0, "cuda_peak_reserved": 1}

    def rules(**kw):
        q = a.r40({s: {"r40": r40_rec(**kw)} for s in a.SCENES})
        return q["rule_B"]["outcome"], q["rule_C"]["outcome"]

    assert rules(g=0.1) == ("dropped", "dropped")
    assert rules(g=0.22) == ("dropped", "not ruled out (held)")
    assert rules(g=0.3) == ("not ruled out (held)", "not ruled out (held)")
    assert rules(g=0.22, g_fixed=0.27) == ("undecided (held)", "not ruled out (held)")
    assert rules(g=0.1, g_cons=0.21) == ("dropped", "undecided (held)")


def test_e10_mechanics_on_the_committed_bundles():
    """bench/gn/e10_mechanics.py on the committed E10 bundles (kaggle/gn_e10/S1, S2; mechanics only, no analysis value):
    every smoke-checklist check holds; OGC's side is equal between the j = 0 processes seeded 0 and 1 on every scene and
    C3DGS's side is not; only drjohnson's R40 pass is above the checklist's 14 GB bound (a flag, not a failure)."""
    import e10_mechanics as mm

    r = mm.run()
    assert r["fails"] == []
    assert sorted(r["scenes"]) == sorted(sc for v in mm.SESSION_SCENES.values() for sc in v) and len(r["scenes"]) == 7
    assert r["ogc_seed_identity"] == {"ogc_side_equal_on_every_scene": True, "c3dgs_side_differs_on_every_scene": True}
    assert r["summary"]["r40_over_checklist_bound"] == ["drjohnson"]
    assert all(s["labels_survived_codebook_int8_values"] == [""] for s in r["scenes"].values())


def test_e29_breakeven_algebra_bisection_proxy_and_counts_on_synthetic_inputs(tmp_path):
    """bench/gn/e29_breakeven.py (FINDINGS section 35) on synthetic inputs only: criterion 3's closed-form break-even
    equals the bisection on E5's registered, rounded rule in both standard-error forms and for k = 1 and 2, and a
    criterion that fails already has none; a two-primary E7 record's first outcome change is the analytic TOST crossing
    of the first primary in Holm's order; the proxy is the C3DGS row's pair variance minus the OGC row's, flagged when not
    positive, a scene with a missing row left out, pooled as a difference of means; the distances; the explicit bundle
    folders, and each loader's own ``bundle_dirs`` restored after."""
    import e29_breakeven as eb
    import e7

    # criterion 3: closed form against the bisection on e5.criteria (rounded, strict)
    P = {"a": 0.05, "b": 0.03, "c": 0.045, "d": -0.01, "e": 0.06, "f": 0.04, "g": 0.02}
    n, p_bar = len(P), sum(P.values()) / len(P)
    for sd in (0.01, 0.03):
        for a in (2, 1):
            for k in (1, 2):
                decide = eb.crit3_decider(P, sd, k, math.sqrt(a * n))
                closed, bis = eb.crit3_closed(p_bar, sd, n, a, k), eb.first_change(decide)
                assert closed is not None and bis is not None and abs(closed - bis) < 1e-7, (sd, a, k, closed, bis)
                assert decide(closed * (1 - 1e-6)) and not decide(closed * (1 + 1e-6))
    assert eb.crit3_closed(0.001, 0.05, 7, 2, 1) is None
    assert eb.first_change(eb.crit3_decider({"a": 0.001, "b": 0.0}, 0.05, 1, 2.0)) is None

    # E7: equal SDs keep Holm's equivalence order (cb first, its m larger); the first change is cb's crossing at c_eq,1
    refit = [-0.15, 0.01, 0.01, 0.005, 0.005, -0.01, -0.01]  # mean -0.02, 3 of 7 negative: not superior
    cb = [0.05, 0.06, -0.03, 0.11, -0.05, 0.01, -0.094]  # mean 0.008
    sd = 0.015

    def part(vals):
        return {"delta_bar": sum(vals) / len(vals), "per_scene": {f"s{i}": {"delta": v} for i, v in enumerate(vals)},
                "noise": {"SD_pool": sd}}

    V7 = {"primaries": {"refit": part(refit), "cb": part(cb)}, "n": 7, "incomplete_reasons": {"refit": [], "cb": []}}
    dec = eb.e7_decider(V7, lambda kk, s: eb.inflate(sd, 2, s) / math.sqrt(7))
    assert dec(0.0) == ("equivalent; not superior", "equivalent; not superior")
    c1, c2 = e7.t_quantile(1 - e7.FAMILY_ALPHA / 2, 7), e7.t_quantile(1 - e7.FAMILY_ALPHA, 7)

    def cross(bar, c):
        return math.sqrt((((e7.DELTA - abs(bar)) * math.sqrt(7) / c) ** 2 - sd ** 2) / 2)

    want = min(cross(sum(cb) / 7, c1), cross(sum(refit) / 7, c2))
    got = eb.first_change(dec)
    assert got is not None and abs(got - want) < 1e-7, (got, want)
    assert dec(got * 1.000001) != dec(0.0)

    # the proxy: per scene and pooled, a non-positive scene flagged, a scene with a missing row left out
    ps = {"x": {(0, 0, "c3dgs"): 30.0, (0, 1, "c3dgs"): 30.2, (0, 0, "ogc_gram"): 31.0, (0, 1, "ogc_gram"): 31.1},
          "y": {(0, 0, "c3dgs"): 28.0, (0, 1, "c3dgs"): 28.02, (0, 0, "ogc_gram"): 29.0, (0, 1, "ogc_gram"): 29.1},
          "z": {(0, 0, "c3dgs"): 27.0, (0, 0, "ogc_gram"): 27.5}}
    t = eb.proxy_table(ps, "c3dgs", "ogc_gram")
    assert t["z"] is None
    assert abs(t["x"]["c_pair_var"] - 0.02) < 1e-12 and abs(t["x"]["o_pair_var"] - 0.005) < 1e-12
    assert abs(t["x"]["proxy"] - math.sqrt(0.015)) < 1e-9 and not t["x"]["nonpositive"]
    assert abs(t["y"]["proxy2"] - (0.0002 - 0.005)) < 1e-12 and t["y"]["proxy"] == 0.0 and t["y"]["nonpositive"]
    pl = eb.pooled(t)
    assert pl["n_pairs"] == 2 and abs(pl["proxy2"] - (0.0101 - 0.005)) < 1e-12
    assert abs(eb.pooled(t, {"w": t["x"]})["proxy2"] - ((0.02 + 0.0002 + 0.02) / 3 - 0.005)) < 1e-12

    # the distances
    d = eb.distances({"a": 0.03, "b": -0.01}, 0.01, 2, 0.005)
    assert abs(d["a"]["in_SD_pool"] - 3.0) < 1e-12 and abs(d["b"]["in_SD_pool"] + 1.0) < 1e-12
    assert abs(d["a"]["in_SD_pool_with_proxy"] - 0.03 / math.sqrt(0.0001 + 2 * 0.000025)) < 1e-12

    # the explicit folders, and each loader's own bundle_dirs restored
    rel = [[os.path.relpath(x, eb.REPO).replace(os.sep, "/") for x in dirs]
           for dirs in (eb.E5_DIRS, eb.E6_DIRS, eb.E7_DIRS)]
    assert rel == [[f"kaggle/gn_e5/S{i}/gn5" for i in (1, 2, 3)], [f"kaggle/gn_e6/S{i}/gn6" for i in (1, 2, 3)],
                   [f"kaggle/gn_e7/S{i}/gn7" for i in range(1, 12)]]
    old = e7.bundle_dirs
    with eb.explicit_dirs(e7, [str(tmp_path)]):
        assert e7.bundle_dirs("anything") == [str(tmp_path)]
    assert e7.bundle_dirs is old
    with pytest.raises(FileNotFoundError):
        with eb.explicit_dirs(e7, [str(tmp_path / "missing")]):
            pass
    assert e7.bundle_dirs is old


def test_section_35_results_block_from_the_committed_output(tmp_path):
    """check_s35 (FINDINGS section 35, E29's break-even, post hoc, report only): the output files are the ones committed
    at 774b9f19; the results block in FINDINGS equals render() from e29_breakeven.json, and every number in it is in
    e29_breakeven.md or derived (a 4-decimal rounding, the reproduction count) or a section label; the rule reads "rule
    not applicable" on every fine-tuned decision and follows the output's comparison on the unfine-tuned ones (the dated
    note, d876010f); a changed digit in the block, or a block that is missing, fails."""
    import check_s35 as c

    res = c.run()
    assert res["fails"] == [] and res["n_numbers"] == 452
    O = c.load()
    reads = {(d["decision"], d["se_form"]): c.reading(d) for d in O["decisions"]}
    assert {v for (dec, _), v in reads.items() if dec.startswith("E5")} == {"not below"}
    assert {v for (dec, _), v in reads.items() if not dec.startswith("E5")} == {"rule not applicable"}
    assert c.reading({"pipeline": "unfine-tuned", "below_rule": True}) == "below"
    assert f"{O['component']['sigma_star']:.4f}" == "0.0082"
    # code spans and dates are not numbers; signed and exponent forms are
    assert c.tokens("`774b9f19` on 2026-12-05: +0.273, -6.927e-04 and 5 of 7") == ["+0.273", "-6.927e-04", "5", "7"]
    # a changed digit, or a missing block, fails
    txt = open(c.FINDINGS, encoding="utf-8").read().replace("\r\n", "\n")
    bad = tmp_path / "FINDINGS.md"
    bad.write_text(txt.replace("| truck | +0.004010650 | +0.273 | +0.273 |", "| truck | +0.004010650 | +0.274 | +0.273 |"),
                   encoding="utf-8")
    old = c.FINDINGS
    try:
        c.FINDINGS = str(bad)
        assert "the block in FINDINGS differs from render()" in c.run()["fails"]
        bad.write_text(txt.replace(c.HEAD, "### Results"), encoding="utf-8")
        assert c.run()["fails"] == ["the results block is not in section 35"]
    finally:
        c.FINDINGS = old


def test_section_36_against_the_committed_outputs(tmp_path):
    """check_s36 (FINDINGS section 36, E11's write-up, Amendment 23 e): (a) every number of the write-up is its declared
    path's value at the printed precision, with CLAIMS's sign rules; (b) a number from e11_posthoc.json sits under the
    post hoc heading or in a sentence that says "post hoc"; (c) the counts, marks and worded facts are recomputed; (d)
    the two outputs have the sha256 they were committed with; (e) the cited commits exist and come in the order said; (f)
    the disclosure for readings 7, 9 and 19 says "not a changed outcome"; (g) the dated notes are those of b70c94d8.
    It passes on the committed text; each planted failure below fails, in exactly the items named beside it."""
    import re

    import check_s36 as c

    res = c.run()
    assert res["fails"] == [] and res["n_numbers"] == 388
    txt = c._read(c.FINDINGS)

    def items(new, **k):
        return "".join(sorted({x[1] for x in c.run(new, **k)["fails"]}))

    def plant(old, new):
        assert txt.count(old) == 1, (txt.count(old), old)
        return items(txt.replace(old, new))

    bound = txt[txt.index("- **The readings at the df_eff bound.**"):txt.index("**The leave-one-out cases with")]
    bound = bound.rstrip("\n") + "\n"
    six = "- **Not below at the upper bound only** (six readings)"
    assert txt.count(bound) == txt.count(six) == 1 and "post hoc" not in bound
    moved = txt.replace(bound, "").replace(six, bound + six)
    planted = {
        # (a) a changed digit (in a table, in prose, with an exponent, from a record), a sign, an extra number
        "a digit in a table": ("a", plant("(R, arm R) | 0.037064 |", "(R, arm R) | 0.037065 |")),
        "a digit in prose": ("a", plant("sigma_D = 0.035776 dB", "sigma_D = 0.035767 dB")),
        "a digit of a variance": ("a", plant("| truck | 2.352e-07 |", "| truck | 2.353e-07 |")),
        "a digit from a record": ("a", plant("S1 277 checks", "S1 276 checks")),
        "a dropped minus": ("a", plant("90% interval [-0.1486,", "90% interval [0.1486,")),
        "a flipped sign": ("a", plant("rho = +0.3141", "rho = -0.3141")),
        "an undeclared number": ("a", plant("  The interval holds 0.", "  The interval holds 0. Its width is 0.8126.")),
        # (b) a post hoc number above the post hoc heading, without "post hoc" in its sentence
        "the df_eff bullet moved above the heading": ("b", items(moved)),
        "a new sentence with a post hoc number": ("ab", plant(six, "- The upper bound is 0.098861 dB.\n" + six)),
        # (c) a wrong count; a wrong mark; a wrong reading in a list
        "a wrong count in the heading": ("ac", plant("90% upper bound 15 of the 24", "90% upper bound 16 of the 24")),
        "a wrong post hoc count": ("ac", plant("unequal scene variances 4;", "unequal scene variances 5;")),
        "a wrong count in words": ("c", plant("(six readings)", "(five readings)")),
        "a wrong leave-one-out count": ("ac", plant("3 of 7 with six-scene sigma_R", "4 of 7 with six-scene sigma_R")),
        "a wrong secondary count": ("ac", plant("below on E6's 15 of 16", "below on E6's 16 of 16")),
        "a wrong mark": ("c", plant("| 0.048005 | below | not below |", "| 0.048005 | below | below |")),
        # (e) a hash that is no commit; (f) the disclosure's words
        "a wrong hash": ("e", plant("S2 (`0a255293`); section 35", "S2 (`0a255294`); section 35")),
        "the disclosure reversed": ("f", plant("this is not a changed outcome", "this is a changed outcome")),
        # (g) a changed dated note, and text added to the last one
        "a changed dated note": ("g", plant("S2 ran the six processes S1 left", "S2 ran the five processes S1 left")),
        "text added to the notes": ("g", items(txt + "One more line.\n")),
    }
    for src, name in (("A", "e11_analysis.json"), ("P", "e11_posthoc.json")):  # (d) one changed byte, no value changed
        raw = open(os.path.join(c.REPO, *c.OUTPUTS[src][0].split("/")), "rb").read()
        assert raw.count(b"\n") > 700
        (tmp_path / name).write_bytes(raw.replace(b"\n", b"\n ", 1))
        planted[f"a changed byte in {name}"] = ("d", items(txt, paths={src: str(tmp_path / name)}))
    assert {k: got for k, (want, got) in planted.items() if got != want} == {}
    # the moved bullet passes (b) once each of its sentences says so; a later dated note is no change to the three
    said = re.sub(r"\.(?=\s)", " (post hoc).", bound.replace("bound.**", "bound (post hoc).**"))
    assert not any(x.startswith("(b)") for x in c.run(moved.replace(bound, said))["fails"])
    assert items(txt.rstrip("\n") + "\n\n### Dated note (2027-01-01): a later one\n\nText.\n") == ""
    # the tokens and the sign rules are CLAIMS's; labels are only the phrases as written
    assert c.tokens("sigma' 0.004879; 90% interval, 23 e 5, `0a255293`, -0.1") == [("", "0.004879"), ("-", "0.1")]
    assert c.tokens("a 95% interval, section 53") == [("", "95"), ("", "53")]


def test_gitattributes_byte_exact_and_lf_files():
    """.gitattributes (FINDINGS' process note of 2026-12-18, item (b)), as `git check-attr text eol` reads it: the files a
    checker or test compares byte for byte keep their bytes whatever a clone's core.autocrlf. E29's two outputs
    (bench/gn/check_s35.py hashes them; kaggle/e29_breakeven/** -text) and a sample E6 and E7 bundle file (kaggle/gn_*/**
    -text) are -text; the notebooks test_gn compares byte for byte are text eol=lf. Each of these paths is asserted to
    exist, so a renamed file cannot make a check vacuous. E11's analysis output (bench/gn/e11.py --out;
    kaggle/e11_analysis/** -text, FINDINGS' process note of 2026-12-19, item (c)) is -text too: its two files are checked
    by path, existing or not, as the line was committed before the run that writes them."""
    import subprocess

    repo = os.path.dirname(os.path.dirname(HERE))
    byte_exact = ["kaggle/e29_breakeven/e29_breakeven.json", "kaggle/e29_breakeven/e29_breakeven.md",
                  "kaggle/gn_e6/S1/gn6/gn5_env_S1.json", "kaggle/gn_e7/S1/gn7/gn5_env_S1.json"]
    lf = ["kaggle/gn_e5s_preflight.ipynb", "kaggle/gn_e5_bench_S1.ipynb", "kaggle/gn_e5_bench_S2.ipynb",
          "kaggle/gn_e5_bench_S3.ipynb"]
    e11 = ["kaggle/e11_analysis/e11_analysis.json", "kaggle/e11_analysis/e11_run.log"]
    for p in byte_exact + lf:
        assert os.path.isfile(os.path.join(repo, p)), p
    out = subprocess.run(["git", "-C", repo, "check-attr", "text", "eol", "--", *byte_exact, *lf, *e11],
                         capture_output=True, text=True, check=True).stdout
    got = {}
    for line in out.splitlines():
        path, attr, value = line.rsplit(": ", 2)
        got.setdefault(path, {})[attr] = value
    assert set(got) == set(byte_exact + lf + e11), sorted(got)
    for p in byte_exact + e11:
        assert got[p] == {"text": "unset", "eol": "unspecified"}, (p, got[p])
    for p in lf:
        assert got[p] == {"text": "set", "eol": "lf"}, (p, got[p])


def test_e11_scenes_processes_rows_and_names():
    """kaggle/e11_scenes.py (Amendment 23 b, f): three processes per scene (j = 0, process seed 0, OGC seeds 0, 1, 2),
    the rows c3dgs, ogc_gram, c3dgs_ft, ogc_gram_ft, ogc_gram_ft_g (E7's names and arms), keys j0_p0_o<v> and config
    names p0_o<v>_<row>, one half, the primary rows, the fork flags, and the guard's high estimate 1.5 x (E6's j0_p0
    block + E7's arm G row)."""
    import e7_scenes as e7s
    import e11_scenes as es

    assert es.SCENES == e7s.SCENES and len(es.SCENES) == 7 and es.OGC_SEEDS == (0, 1, 2)
    assert [es.process_key(p) for p in es.PROCESSES] == ["j0_p0_o0", "j0_p0_o1", "j0_p0_o2"]
    assert all(p["j"] == 0 and p["seed"] == 0 for p in es.PROCESSES)
    p = es.PROCESSES[1]
    assert es.process_rows("room", p) == ["c3dgs", "ogc_gram", "c3dgs_ft", "ogc_gram_ft", "ogc_gram_ft_g"]
    assert [e7s.arm_of(r) for r in es.ft_rows(p)] == [("c3dgs", "R"), ("ogc_gram", "R"), ("ogc_gram", "G")]
    assert es.primary_rows("room", p) == ("ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g") and es.own_rows(p) == []
    w = es.wanted_configs("kitchen")
    assert len(w) == 15 and len(set(w)) == 15 and w[0] == "p0_o0_c3dgs" and w[-1] == "p0_o2_ogc_gram_ft_g"
    assert es.half_processes("room", (0,)) == list(enumerate(es.PROCESSES)) and es.parse_halves("0") == (0,)
    for bad in ("1", "0,1", ""):
        with pytest.raises(ValueError):
            es.parse_halves(bad)
    assert es.fork_flags(p) == {"e7": True, "own_rows": [], "e11": True, "ogc_seed": 1}
    assert es.seed_log_path("/w/j0_p0_o1_a0_fork.json") == "/w/j0_p0_o1_a0_fork_ogc_seed.json"
    assert es.call_log_name("room", "j0_p0_o1", 2) == "gn_e11_room_j0_p0_o1_a2_ogc_seed.json"  # note 1 d: bundled
    assert es.HIGH_S["kitchen"] == 1.5 * (2382 + 890) and es.HIGH_S["truck"] == 1.5 * (1401 + 434)
    with pytest.raises(RuntimeError):
        es.CURRENT[0] = None
        es.current()


def test_e11_run_binds_the_seed_into_ogcs_function(tmp_path):
    """kaggle/e11_run.py (Amendment 23 c): ``install`` reads the fork config's ogc_seed and replaces ``e4p_ogc.load_vq``
    so the loaded module's gram_kmeans runs with that seed, every other argument as given, each call logged; a config
    without ogc_seed is refused; it binds once. With OGC's clone (GN_OGC_SRC): through the wrapper, seed v gives exactly
    OGC's own result at seed=v, and seeds 0 and 1 differ."""
    import types

    import e4p_ogc as og
    import e11_run

    cfg = tmp_path / "j0_p0_o2_a0_fork.json"
    cfg.write_text(json.dumps({"e7": True, "e11": True, "ogc_seed": 2}))
    seen = []
    fake = types.ModuleType("fake_vq")
    fake.gram_kmeans = lambda X, G, K, **k: seen.append((K, k)) or ("C", "L")
    real = og.load_vq
    try:
        stand_in = og.load_vq = lambda clone: fake  # the original's place, here a stand-in module
        log = e11_run.install(str(cfg))
        assert og.load_vq is not stand_in and og.load_vq.__wrapped__ is stand_in
        with pytest.raises(RuntimeError):  # replaced once per process
            e11_run.install(str(cfg))
        mod = og.load_vq("clone")
        assert mod.gram_kmeans(torch.zeros(5, 3, 16), None, 4, device="cpu", iters=15) == ("C", "L")
        assert seen == [(4, {"device": "cpu", "iters": 15, "seed": 2})]
        saved = json.load(open(tmp_path / "j0_p0_o2_a0_fork_ogc_seed.json"))
        assert saved["ogc_seed"] == 2 and [c["seed"] for c in saved["calls"]] == [2] and saved["calls"][0]["K"] == 4
        assert saved["calls"][0]["seed_given"] == "absent" and log["calls"] == saved["calls"]
        e11_run.bind_seed(mod, 2, log, str(tmp_path / "x.json"))  # bound once
        with pytest.raises(RuntimeError):
            e11_run.bind_seed(mod, 3, log, str(tmp_path / "x.json"))
    finally:
        og.load_vq = real
    bad = tmp_path / "bad_fork.json"
    bad.write_text(json.dumps({"e7": True}))
    with pytest.raises(ValueError):
        e11_run.install(str(bad))
    assert og.load_vq is real

    clone = _ogc_clone(tmp_path)
    if clone is None:
        pytest.skip("GN_OGC_SRC is not set: the stand-in part passed")
    g = torch.Generator().manual_seed(5)
    X = torch.randn(300, 3, 16, generator=g)
    A = torch.randn(300, 16, 16, generator=g)
    G = A @ A.transpose(1, 2) / 16 + torch.eye(16)
    vq = og.load_vq(clone)
    direct = {s: vq.gram_kmeans(X, G, 8, metric="gram", iters=5, device="cpu", chunk=1000, seed=s) for s in (0, 1)}
    assert not torch.equal(direct[0][0], direct[1][0])
    for s in (0, 1):
        cfg.write_text(json.dumps({"e7": True, "e11": True, "ogc_seed": s}))
        try:
            e11_run.install(str(cfg))
            vq_s = og.load_vq(clone)
            C, L = vq_s.gram_kmeans(X, G, 8, metric="gram", iters=5, device="cpu", chunk=1000)
            assert torch.equal(C, direct[s][0]) and torch.equal(L, direct[s][1]), s
        finally:
            og.load_vq = real
            vq_s.gram_kmeans = vq_s.gram_kmeans.__wrapped__  # the clone's module is cached by name: unwrap it


def test_gn_e11_scene_puts_e11_in_e7s_job_and_checks_the_seed(tmp_path):
    """kaggle/gn_e11_scene.py (Amendment 23 f, note 1): E7's job module runs with E11's scene module, wrapper, process
    keys and config names (the running OGC seed), high estimate, append_row and process; the seed check reads the bundled
    copy of the attempt's call log (note 1 d) and passes only when it holds at least one call and every call's seed and
    the log's ogc_seed are v. kaggle/gn_e7_scene.py's file is not changed."""
    import types

    import e5
    import e11_scenes as es
    import gn_e11_scene as g

    import gn_e7_scene

    b = g.base
    assert b is not gn_e7_scene and gn_e7_scene.es.__name__ == "e7_scenes" and gn_e7_scene.process is not g.process
    assert b.es is es and b.WRAPPER.endswith(os.path.join("kaggle", "e11_run.py")) and b.process is g.process
    assert b.estimate_high is g.estimate_high and b.SCENES == es.SCENES and b.e5 is not e5
    assert b.append_row is g.append_row and gn_e7_scene.append_row is not g.append_row
    es.CURRENT[0] = 1
    try:
        assert b.e5.process_key(0, 0) == "j0_p0_o1" and b.e5.config_name(0, 0, "ogc_gram") == "p0_o1_ogc_gram"
        assert b.e5.threshold(0) == e5.threshold(0) and e5.process_key(0, 0) == "j0_p0"
    finally:
        es.CURRENT[0] = None
    ctx = types.SimpleNamespace(scene="room", args=types.SimpleNamespace(work_dir=str(tmp_path / "work"),
                                                                         out_dir=str(tmp_path)))
    assert g.estimate_high(ctx, 2, "cuda") == es.HIGH_S["room"]
    log = tmp_path / es.call_log_name("room", "j0_p0_o1", 0)
    assert g.seed_check(ctx, "j0_p0_o1", 1, 0)["why"] == "no call log"
    for log_seed, calls, ok in ((1, [], False), (1, [{"seed": 1}, {"seed": 1}], True), (1, [{"seed": 1}, {"seed": 8}], False),
                                (2, [{"seed": 1}], False)):
        log.write_text(json.dumps({"ogc_seed": log_seed, "calls": calls}))
        chk = g.seed_check(ctx, "j0_p0_o1", 1, 0)
        assert chk["ok"] is ok and chk["log"] == log.name, (log_seed, calls)
    repo = os.path.dirname(os.path.dirname(HERE))
    import subprocess

    diff = subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", "kaggle/gn_e7_scene.py",
                           "kaggle/e7_scenes.py", "kaggle/e7_hooks.py", "kaggle/e4p_ogc.py", "kaggle/e5_hooks.py",
                           "kaggle/e4p_hooks.py", "kaggle/e3q_c3dgs_run.py"], capture_output=True)
    assert diff.returncode in (0, 128)  # unchanged in the working tree (128: not a git checkout)


def test_build_gn_e11_bench_notebooks(tmp_path):
    """kaggle/build_gn_e11_bench.py (Amendment 23, note 1): E7's cells with E11's substitutions (each counted); the pin in
    E10's form (PIN, its checkout and the assertion before the install; a pin is 8-40 hex digits or UNPINNED); the restore
    with the call logs; the memory sampler around the lanes, stopped before the bundle; S2 attaching "E11 S1 bundle"; no
    E7 directory, job or "e7" flag left; the deadline 11 h; S1's plan the draft's two lanes; and every committed E11
    notebook equals the builder's output at the pin it carries, both notebooks carrying one pin (a commit of this
    branch's history when it is not UNPINNED)."""
    import re
    import subprocess

    import build_gn_e11_bench as b11

    repo = os.path.dirname(os.path.dirname(HERE))
    plan = json.load(open(os.path.join(repo, "kaggle", "e11_sessions.json")))["sessions"]
    assert [[e["scene"] for e in lane] for lane in plan["S1"]["lanes"]] == [
        ["bonsai", "counter", "truck", "playroom"], ["kitchen", "room", "drjohnson"]] and plan["S2"]["lanes"] == [[]]
    for bad in ("", "abc", "0123ABCD", "main", "0123abc", "UNPINNED "):
        with pytest.raises(ValueError):
            b11.cells_for("S1", bad)
    for s in b11.SESSIONS:
        out = tmp_path / f"{s}.ipynb"
        b11.build(str(out), s, "0123abcd")
        cells = json.load(open(out, encoding="utf-8"))["cells"]
        code = "\n".join(c["source"] for c in cells if c["cell_type"] == "code")
        for c in cells:
            if c["cell_type"] == "code":
                compile(c["source"], "<cell>", "exec")
        for gone in ("gn7", "e7_inria", "gn_e7_scene", "e7_sessions", "E7_bundle", '"e7" true', "FETCH_HEAD"):
            assert gone not in code, (s, gone)
        for tok in ('PIN = "0123abcd"', "checkout -q {PIN} ", "assert COMMIT.startswith(PIN)", "DEADLINE_S = 11.0 * 3600",
                    "kaggle/gn_e11_scene.py", "import e11_scenes as es", "MONITOR_S = 30.0", "def start_monitor(",
                    'MONITOR_FILE = f"{GN5_OUT}/gn_e11_monitor_{SESSION}.csv"', "    MONITOR_STOP()",
                    "MONITOR_STOP = start_monitor(MONITOR_FILE, MONITOR_S)", 'f"gn_e11_{scene}_*_ogc_seed.json"',
                    '# "e11" true and the same attempt'):
            assert tok in code, (s, tok)
        assert code.index("assert COMMIT.startswith(PIN)") < code.index("wheel_key =")  # before the install
        assert code.index("MONITOR_STOP = start_monitor") < code.index("run_lanes(lane_jobs")
        assert code.index("    MONITOR_STOP()") < code.index("write_bundle(GN5_OUT, BUNDLE)")  # before the bundle
        md = cells[0]["source"]
        assert md.startswith(f"# E11 OGC seed check {s}") and "Pinned commit: `0123abcd`" in md
        attach = md.split("| Step |")[0]  # the attach table: S2 reads the dataset "E11 S1 bundle" (note 1 c)
        assert ('"E11 S1 bundle"' in attach) == (s != "S1") and ("not the notebook's output" in attach) == (s != "S1")
    pins = set()
    for s in b11.SESSIONS:
        text = open(os.path.join(repo, "kaggle", f"gn_e11_bench_{s}.ipynb"), encoding="utf-8").read()
        code = "\n".join(c["source"] for c in json.loads(text)["cells"] if c["cell_type"] == "code")
        (pin,) = re.findall(r'^PIN = "([^"]*)"', code, re.M)
        pins.add(pin)
        out = tmp_path / f"committed_{s}.ipynb"
        b11.build(str(out), s, pin)
        assert open(out, encoding="utf-8").read() == text, s
    assert len(pins) == 1, pins  # note 1 a: S1 and S2 run one pin
    (pin,) = pins
    if pin != b11.UNPINNED:
        anc = subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", pin, "HEAD"], capture_output=True)
        assert anc.returncode in (0, 128), f"the pin {pin} is not in this branch's history"  # 128: not a git checkout


def _e11_s2_carry(tmp_path, code, with_s1=True, dropped=()):
    """S2's notebook (code cells ``code``): its restore cell (step 2) and the carry-over part of its lanes cell (step 5,
    up to the RAM line), run on a stub of S1's bundle mounted as the dataset "E11 S1 bundle": bonsai, counter, truck and
    playroom settled; kitchen's j0_p0_o0 settled and o1, o2 deferred; room and drjohnson never started (no file);
    ``dropped`` scenes' metas record a drop. Returns the cells' namespace."""
    repo = os.path.dirname(os.path.dirname(HERE))
    inp = tmp_path / "input"
    g1 = inp / "e11-s1-bundle" / "gn11"
    g1.mkdir(parents=True)
    if with_s1:
        json.dump({"e11": True, "session": "S1", "attempt": 1}, open(g1 / "gn5_attempt.json", "w"))
        for scene in ("bonsai", "counter", "truck", "playroom", "kitchen"):
            procs = {}
            for v in range(3):
                k = f"j0_p0_o{v}"
                if scene == "kitchen" and v > 0:
                    procs[k] = {"attempts": [], "settled": False, "deferred": {"reason": "stub", "session": "S1"}}
                    continue
                procs[k] = {"attempts": [{"attempt": 0, "session": "S1"}], "settled": True, "final_attempt": 0}
                json.dump({"ogc_seed": v, "calls": [{"seed": v}]},
                          open(g1 / f"gn_e11_{scene}_{k}_a0_ogc_seed.json", "w"))
            meta = {"scene": scene, "processes": procs, **({"dropped": {"reason": "stub"}} if scene in dropped else {})}
            json.dump(meta, open(g1 / f"gn5_meta_{scene}.json", "w"))
            (g1 / f"gn5_results_{scene}.csv").write_text("scene,config,status\n")
    work = tmp_path / "working"
    ns = {"__name__": "e11_s2_carry"}
    exec("import glob, hashlib, json, os, re, shutil, subprocess, sys, time", ns)
    ns.update(SESSION="S2", ATTEMPT=1, INPUT_ROOT=str(inp), GN5_OUT=str(work / "gn11"), INRIA_DIR=str(work / "e11_inria"),
              WHEEL_ROOT=str(work / "wheels"), SRC_DIR=repo.replace(os.sep, "/"), record_timing=lambda *a: None,
              NOTE1_SESSION_RAM=33_658_318_848, NOTEBOOK_T0=0.0, DEADLINE_S=11.0 * 3600)  # cell 1's, as the cells read them
    ns["ATTEMPT_FILE"] = os.path.join(ns["GN5_OUT"], "gn5_attempt.json")
    ns["ASSIGNMENT"] = f"{ns['SRC_DIR']}/kaggle/e11_sessions.json"
    os.makedirs(ns["GN5_OUT"])
    os.makedirs(ns["INRIA_DIR"])
    exec(next(c for c in code if c.startswith("# Step 2: restore")), ns)
    lanes = next(c for c in code if c.startswith("# Step 5: the lanes"))
    exec(lanes[:lanes.index("\ndef e5_job(")], ns)
    return ns


def test_e11_s2_carries_scenes_s1_never_started(tmp_path):
    """Amendment 23 note 5 (ii): S2's notebook carries every (scene, half) planned for S1 and not settled, in the plan's
    order: kitchen (part-done), then room and drjohnson (never started: no restored meta), into its one lane; S1's
    settled scenes are not carried, nor a dropped one; with no S1 output restored, S2 stops before any job. The pinned
    carry-over (the old function) carried kitchen alone. S1's notebook stays the builder's output byte for byte (the
    blob note 2 records), with the old function; only sessions after S1 get the new one. (That S2 neither checks again
    nor reruns a process S1 settled is the job's: test_e11_s2_resume_neither_rechecks_nor_reruns_settled_processes.)"""
    import hashlib

    import build_gn_e11_bench as b11

    pin = "498c2fe2e7e2c984eecbc5f61a57c4f7f2265ed8"
    out = tmp_path / "S1.ipynb"
    b11.build(str(out), "S1", pin)
    data = out.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == "f67a2f0045bd3d7c613f90f22efccba363a302ec"
    code = {s: [c["source"] for c in b11.cells_for(s, pin) if c["cell_type"] == "code"] for s in b11.SESSIONS}
    s1, s2 = "\n".join(code["S1"]), "\n".join(code["S2"])
    assert b11.CARRY_OLD in s1 and b11.CARRY_NEW not in s1 and b11.CARRY_NEW in s2 and b11.CARRY_OLD not in s2
    want = [{"scene": s, "half": 0} for s in ("kitchen", "room", "drjohnson")]
    ns = _e11_s2_carry(tmp_path / "a", code["S2"])
    assert [o["session"] for o in ns["FOUND"]["outputs"]] == ["S1"]
    assert ns["RESTORED"] == ["bonsai", "counter", "kitchen", "playroom", "truck"]
    assert ns["CARRIED"] == want and ns["LANES"] == [want]
    assert _e11_s2_carry(tmp_path / "b", code["S2"], dropped=("kitchen",))["CARRIED"] == want[1:]
    with pytest.raises(RuntimeError, match="no earlier session's output was restored"):
        _e11_s2_carry(tmp_path / "c", code["S2"], with_s1=False)
    old = [c.replace(b11.CARRY_NEW, b11.CARRY_OLD) for c in code["S2"]]  # the pinned S2's carry-over
    assert _e11_s2_carry(tmp_path / "d", old)["CARRIED"] == want[:1]


def _e11_ctx(root, session, scene="kitchen", meta=None):
    """A context for kaggle/gn_e11_scene.process on a stand-in: the session's output directory and its own work
    directory under ``root``."""
    import types

    out, work = os.path.join(root, "gn11"), os.path.join(root, f"work_{session}")
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    return types.SimpleNamespace(args=types.SimpleNamespace(work_dir=work, out_dir=out, session=session), scene=scene,
                                 meta=meta if meta is not None else {"processes": {}, "deviations": []},
                                 save=lambda: None)


def _e11_stub(g, es, runs, seed_of=lambda key, k, v: v):
    """A stand-in for E7's ``process`` (the one gn_e11_scene wraps): a settled process returns at once; otherwise one
    attempt k: the process wrapper's call log in the work directory (each call's seed ``seed_of(key, k, v)``, the log's
    ogc_seed v), the process's five rows through the job's append_row, then settled."""

    def stub(ctx, proc, csv_path=None, **kw):
        key, v = es.process_key(proc), proc["ogc_seed"]
        pr = ctx.meta["processes"].setdefault(key, {"attempts": [], "settled": False, "j": proc["j"],
                                                    "seed": proc["seed"]})
        if pr["settled"]:
            return
        k = len(pr["attempts"])
        runs.append((key, k, ctx.args.session))
        pr["rows"] = rows = es.process_rows(ctx.scene, proc)
        cfg = os.path.join(ctx.args.work_dir, f"{key}_a{k}_fork.json")
        with open(es.seed_log_path(cfg), "w") as f:
            json.dump({"ogc_seed": v, "fork_config": os.path.basename(cfg),
                       "calls": [{"seed": seed_of(key, k, v), "K": 16}]}, f)
        pr["attempts"].append({"attempt": k, "session": ctx.args.session, "kind": pr.get("next_kind", "first")})
        for r in rows:
            g.base.append_row(csv_path, {"scene": ctx.scene, "config": es.config_name_v(0, 0, r, v), "j": 0,
                                         "process_seed": 0, "row": r, "attempt": k, "status": "ok",
                                         "session": ctx.args.session, "PSNR_ii": 30.0 + v})
        pr.update(settled=True, outcome="keep", final_attempt=k, session=ctx.args.session)

    return stub


def test_e11_s2_resume_neither_rechecks_nor_reruns_settled_processes(tmp_path, monkeypatch):
    """Amendment 23 note 1 c, d: S1 leaves a scene part-done (o0 and o1 settled, o2 deferred by the guard); S2 restores
    the meta, the CSV and the bundled call logs from S1's bundle into a fresh output directory, with a new work
    directory. Only o2 runs; o0 and o1 are neither checked again nor rerun; no config gets a second row (S1's rows stay
    byte for byte); every call log in S2's output, the restored ones included, passes the seed check; and a settled
    process whose call log is missing is still neither checked nor rerun."""
    import csv
    import shutil

    import e11_scenes as es
    import gn_e11_scene as g

    runs = []
    monkeypatch.setattr(g, "_process", _e11_stub(g, es, runs))
    P = es.PROCESSES
    s1 = _e11_ctx(str(tmp_path / "S1"), "S1")
    csv1 = os.path.join(s1.args.out_dir, "gn5_results_kitchen.csv")
    for p in P[:2]:
        g.process(s1, p, csv_path=csv1)
    s1.meta["processes"]["j0_p0_o2"] = {"attempts": [], "settled": False, "j": 0, "seed": 0,
                                         "deferred": {"reason": "the guard (Note 4 a)", "session": "S1"}}
    assert runs == [("j0_p0_o0", 0, "S1"), ("j0_p0_o1", 0, "S1")]
    assert sorted(os.listdir(s1.args.out_dir)) == sorted(
        ["gn5_results_kitchen.csv"] + [es.call_log_name("kitchen", k, 0) for k in ("j0_p0_o0", "j0_p0_o1")])
    s2 = _e11_ctx(str(tmp_path / "S2"), "S2", meta=json.loads(json.dumps(s1.meta)))
    for f in os.listdir(s1.args.out_dir):  # S1's bundle, restored
        shutil.copy2(os.path.join(s1.args.out_dir, f), s2.args.out_dir)
    assert os.listdir(s2.args.work_dir) == []  # S1's work directory (its call logs) is not there
    csv2 = os.path.join(s2.args.out_dir, "gn5_results_kitchen.csv")
    before, checks = open(csv2, "rb").read(), json.loads(json.dumps(s2.meta["ogc_seed_checks"]))
    for p in P:
        g.process(s2, p, csv_path=csv2)
    m = s2.meta
    assert runs[2:] == [("j0_p0_o2", 0, "S2")]  # only the unsettled process ran
    assert {k: m["ogc_seed_checks"][k] for k in checks} == checks  # o0 and o1: their S1 checks only
    assert [c["ok"] for c in m["ogc_seed_checks"]["j0_p0_o2"]] == [True] and not m["deviations"]
    assert [len(m["processes"][es.process_key(p)]["attempts"]) for p in P] == [1, 1, 1]
    assert open(csv2, "rb").read().startswith(before)  # S1's rows untouched
    with open(csv2, newline="") as f:
        rows = list(csv.DictReader(f))
    configs = [r["config"] for r in rows]
    assert len(configs) == len(set(configs)) == 15 and sorted(configs) == sorted(es.wanted_configs("kitchen"))
    assert {r["session"] for r in rows if r["config"].startswith("p0_o2_")} == {"S2"}
    assert {r["session"] for r in rows if not r["config"].startswith("p0_o2_")} == {"S1"}
    for p in P:  # the restored call logs, and S2's own, pass the check
        chk = g.seed_check(s2, es.process_key(p), p["ogc_seed"], 0)
        assert chk["ok"] and chk["log"] == es.call_log_name("kitchen", es.process_key(p), 0), chk
    os.remove(os.path.join(s2.args.out_dir, es.call_log_name("kitchen", "j0_p0_o0", 0)))
    g.process(s2, P[0], csv_path=csv2)
    assert len(runs) == 3 and m["ogc_seed_checks"]["j0_p0_o0"] == checks["j0_p0_o0"] and not m["deviations"]


def test_e11_failed_seed_check_reruns_once_in_the_same_session(tmp_path, monkeypatch):
    """Amendment 23 c, note 1 c, d: attempt 0's call log holds a wrong seed, so its check fails; its rows are moved out
    and the process reruns once, whole, in the same session: no row is refused as a second one, the kept rows are
    attempt 1's, the check that passes reads attempt 1's bundled call log, and both attempts' call logs are bundled."""
    import csv

    import e11_scenes as es
    import gn_e11_scene as g

    runs, key, p = [], "j0_p0_o1", es.PROCESSES[1]
    monkeypatch.setattr(g, "_process", _e11_stub(g, es, runs, seed_of=lambda k_, k, v: v + 8 if k == 0 else v))
    ctx = _e11_ctx(str(tmp_path), "S1", scene="room")
    path = os.path.join(ctx.args.out_dir, "gn5_results_room.csv")
    g.process(ctx, p, csv_path=path)
    assert runs == [(key, 0, "S1"), (key, 1, "S1")]
    chk = ctx.meta["ogc_seed_checks"][key]
    assert [c["ok"] for c in chk] == [False, True] and chk[0]["seeds"] == [9] and chk[0]["attempt"] == 0
    assert chk[1]["attempt"] == 1 and chk[1]["log"] == es.call_log_name("room", key, 1)
    pr = ctx.meta["processes"][key]
    assert pr["settled"] and pr["final_attempt"] == 1 and pr["e11_seed_rerun"] and "outcome_e11" not in pr
    assert len(pr["seed_check_removed_rows"]["0"]) == 5 and len(ctx.meta["deviations"]) == 1
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 and {r["attempt"] for r in rows} == {"1"} and {r["status"] for r in rows} == {"ok"}
    assert sorted(r["config"] for r in rows) == sorted(es.config_name_v(0, 0, r, 1) for r in es.process_rows("room", p))
    for k, seed in ((0, 9), (1, 1)):
        with open(os.path.join(ctx.args.out_dir, es.call_log_name("room", key, k))) as f:
            assert [c["seed"] for c in json.load(f)["calls"]] == [seed], k


def test_e11_wrong_seed_binding_fails_after_its_rerun(tmp_path, monkeypatch):
    """Amendment 23 c: a binding that passes v + 7 on every attempt fails the check, reruns once, fails again, and the
    rerun's five rows are written failed, "seed not bound (Amendment 23 c)", each config once."""
    import csv

    import e11_scenes as es
    import gn_e11_scene as g

    runs, key, p = [], "j0_p0_o2", es.PROCESSES[2]
    monkeypatch.setattr(g, "_process", _e11_stub(g, es, runs, seed_of=lambda k_, k, v: v + 7))
    ctx = _e11_ctx(str(tmp_path), "S1", scene="counter")
    path = os.path.join(ctx.args.out_dir, "gn5_results_counter.csv")
    g.process(ctx, p, csv_path=path)
    assert runs == [(key, 0, "S1"), (key, 1, "S1")]
    chk = ctx.meta["ogc_seed_checks"][key]
    assert [c["ok"] for c in chk] == [False, False] and [c["seeds"] for c in chk] == [[9], [9]]
    pr = ctx.meta["processes"][key]
    assert pr["settled"] and pr["outcome_e11"] == g.SEED_FAIL and len(ctx.meta["deviations"]) == 2
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["config"] for r in rows}) == 5 and {r["attempt"] for r in rows} == {"1"}
    assert {(r["status"], r["reason"]) for r in rows} == {("failed", g.SEED_FAIL)}


def test_e11_refuses_a_second_row_of_a_process_config(tmp_path):
    """Amendment 23 note 1 c: the job's append_row refuses a second row of a process row's config in the scene's CSV
    (any attempt, session or status); another config passes; the uncompressed row keeps E7's rule."""
    import csv

    import gn_e11_scene as g

    path = str(tmp_path / "gn5_results_room.csv")
    row = {"scene": "room", "config": "p0_o1_ogc_gram", "row": "ogc_gram", "attempt": 0, "status": "ok", "session": "S1"}
    g.base.append_row(path, row)
    for again in ({**row, "attempt": 1}, {**row, "session": "S2", "status": "failed"}):
        with pytest.raises(g.DuplicateRow):
            g.base.append_row(path, again)
    g.base.append_row(path, {**row, "config": "p0_o2_ogc_gram"})
    unc = {"scene": "room", "config": "uncompressed", "status": "failed"}
    g.base.append_row(path, unc)
    g.base.append_row(path, {**unc, "status": "ok"})
    with open(path, newline="") as f:
        assert [r["config"] for r in csv.DictReader(f)] == ["p0_o1_ogc_gram", "p0_o2_ogc_gram", "uncompressed",
                                                             "uncompressed"]


def test_e11_guard_is_23fs_formula_on_every_device():
    """Amendment 23 f, note 1 e: the guard's high estimate is 1.5 x (E6's j0_p0 block + E7's arm G row), per scene, on
    every device, with no CPU ratio: drjohnson, whose images start on the CPU, included."""
    import types

    import e11_scenes as es
    import gn_e11_scene as g

    want = {"bonsai": 1885 + 621, "counter": 1902 + 716, "kitchen": 2382 + 890, "room": 2028 + 697, "truck": 1401 + 434,
            "drjohnson": 2055 + 711, "playroom": 1651 + 630}
    assert set(want) == set(es.SCENES) and es.START_DEVICE["drjohnson"] == "cpu"
    for s in es.SCENES:
        for dev in ("cuda", "cpu"):
            for i in range(len(es.PROCESSES)):
                assert g.estimate_high(types.SimpleNamespace(scene=s), i, dev) == 1.5 * want[s] == es.HIGH_S[s], (s, dev)


E11_IDENTITY_AT_3AB24D0D = (  # the pre-flight's hand-fixed list (2026-12-07), its stray stdout line removed: 58 files
    "bench/gn/batched.py", "bench/gn/diagnostics.py", "bench/gn/e2b.py", "bench/gn/e2c.py", "bench/gn/e3r.py",
    "bench/gn/e4p.py", "bench/gn/e4q.py", "bench/gn/e5.py", "bench/gn/e5_estimate.py", "bench/gn/e5_verdict.py",
    "bench/gn/e6_estimate.py", "bench/gn/e7.py", "bench/gn/e7_estimate.py", "bench/gn/g1.py", "bench/gn/g2.py",
    "bench/gn/gn_metric.py", "bench/gn/gn_vq.py", "bench/gn/metric_store.py", "bench/gn/ogc_derived.py",
    "bench/gn/sh_basis.py", "kaggle/build_gn_e11_bench.py", "kaggle/build_gn_e5_bench.py", "kaggle/build_gn_e7_bench.py",
    "kaggle/e11_run.py", "kaggle/e11_scenes.py", "kaggle/e3p_inria.py", "kaggle/e3q_c3dgs.py", "kaggle/e3q_c3dgs_run.py",
    "kaggle/e3r_hooks.py", "kaggle/e4p_hooks.py", "kaggle/e4p_ogc.py", "kaggle/e5_data.py", "kaggle/e5_hooks.py",
    "kaggle/e5_scenes.py", "kaggle/e6_scenes.py", "kaggle/e7_hooks.py", "kaggle/e7_scenes.py", "kaggle/gn_e0_scene.py",
    "kaggle/gn_e11_scene.py", "kaggle/gn_e1_scene.py", "kaggle/gn_e2_scene.py", "kaggle/gn_e2b_scene.py",
    "kaggle/gn_e2c_scene.py", "kaggle/gn_e3p_scene.py", "kaggle/gn_e3q_scene.py", "kaggle/gn_e3r_scene.py",
    "kaggle/gn_e4p_scene.py", "kaggle/gn_e5p_scene.py", "kaggle/gn_e7_scene.py", "kaggle/tilequant_analysis.py",
    "kaggle/tilequant_run3.py", "kaggle/tilequant_run3_analysis.py", "kaggle/tilequant_run4.py",
    "kaggle/tilequant_run4_analysis.py", "kaggle/tilequant_run5_analysis.py", "kaggle/tilequant_shn.py",
    "kaggle/tilequant_shn_analysis.py", "kaggle/tilequant_sweep.py",
)


def test_e11_identity_tool_rule(tmp_path):
    """kaggle/e11_identity.py (Amendment 23 note 1 b): a module loaded under a private name and reachable only as an
    attribute of a repository module counts (as gn_e11_scene's private copy of gn_e7_scene.py); torch's bare-name
    pseudo paths (_classes.py, _ops.py), gsplat/ (counted by its tree), installed packages, files outside the root and
    the tool itself do not."""
    import importlib.util
    import types

    import e11_identity as ei

    root = tmp_path / "repo"
    for d in ("kaggle", "gsplat", ".venv/Lib/site-packages"):
        (root / d).mkdir(parents=True)
    for f in ("kaggle/a.py", "kaggle/b.py", "gsplat/x.py", ".venv/Lib/site-packages/pkg.py"):
        (root / f).write_text("X = 1\n")
    (tmp_path / "outside.py").write_text("X = 1\n")
    spec = importlib.util.spec_from_file_location("b_private_name", str(root / "kaggle" / "b.py"))
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)

    def mod(name, file):
        m = types.ModuleType(name)
        m.__file__ = file
        return m

    a = mod("a", str(root / "kaggle" / "a.py"))
    a.base = bm  # only reachable as an attribute
    others = [mod("torch._classes", "_classes.py"), mod("torch._ops", "_ops.py"), mod("gx", str(root / "gsplat" / "x.py")),
              mod("pkg", str(root / ".venv" / "Lib" / "site-packages" / "pkg.py")), mod("o", str(tmp_path / "outside.py")),
              mod("me", ei.__file__)]
    assert ei.files_of([a] + others, str(root)) == ["kaggle/a.py", "kaggle/b.py"]
    assert ei.files_of(others, str(root)) == [] and ei.counts("_ops.py", str(root)) is None


def test_e11_identity_at_3ab24d0d():
    """kaggle/e11_identity.py (note 1 b, Q4): its closure at 3ab24d0d (the commit the pre-flight read), computed in a
    fresh interpreter from that commit's files, equals the pre-flight's hand-fixed list: 58 files, kaggle/gn_e7_scene.py
    (the private-name load) among them, no pseudo path."""
    import subprocess

    import e11_identity as ei

    repo = os.path.dirname(os.path.dirname(HERE))
    if subprocess.run(["git", "-C", repo, "cat-file", "-e", "3ab24d0d^{commit}"], capture_output=True).returncode != 0:
        pytest.skip("commit 3ab24d0d is not in this clone")
    got = ei.closure_at("3ab24d0d", repo=repo)
    assert got == sorted(E11_IDENTITY_AT_3AB24D0D) and len(got) == 58
    assert "kaggle/gn_e7_scene.py" in got and not any(f.startswith("_") or "/" not in f for f in got)


# ---------------------------------------------------------------- E11's analysis (bench/gn/e11.py), synthetic inputs only
_E11_DELTA = {"ogc_gram": (0.00, 0.03, -0.02), "ogc_gram_ft": (0.01, -0.04, 0.02), "ogc_gram_ft_g": (0.015, -0.03, 0.008),
              "c3dgs": (0.001, -0.002, 0.0015), "c3dgs_ft": (0.002, 0.0, -0.003)}


def _e11_values(i, scale=1.0):
    """Synthetic x[row][v] for the scene with index i (distinct spreads per scene)."""
    return {row: {v: 25.0 + i + 0.5 * j + d[v] * scale * (1 + 0.1 * i) for v in range(3)}
            for j, (row, d) in enumerate(_E11_DELTA.items())}


def _e11_copy(root, session, scene, vals, procs=(0, 1, 2), seed_fail=(), row_fail=(), meta_extra=None, attempt=0,
              row_session=None, wrong_log=(), frozen=()):
    """One synthetic E11 bundle copy of ``scene`` in ``root/<session>/gn11``: for each settled process v in ``procs``
    its five rows (ok with PSNR_ii vals[row][v]; failed "seed not bound" for v in ``seed_fail``; failed "oom" for (row,
    v) in ``row_fail``), its meta record and check, and its bundled call log (seed v + 7 for v in ``seed_fail`` or
    ``wrong_log``)."""
    import csv

    import e11

    d = os.path.join(root, session, "gn11")
    os.makedirs(d, exist_ok=True)
    rs = row_session or {}
    rows, processes, checks = [], {}, {}
    for v in procs:
        key = e11.process_key(v)
        bad = v in seed_fail or v in wrong_log
        processes[key] = {"settled": True, "final_attempt": attempt, "outcome": "keep", "ogc_seed": v}
        if v in seed_fail:
            processes[key]["outcome_e11"] = e11.SEED_FAIL
        name = e11.call_log_name(scene, key, attempt)
        checks[key] = [{"attempt": attempt, "ok": v not in seed_fail, "log": name}]
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            json.dump({"ogc_seed": v, "calls": [{"seed": v + 7 if bad else v}]}, f)
        for row in e11.ROWS.values():
            r = {"scene": scene, "config": e11.config(row, v), "row": row, "attempt": attempt,
                 "session": rs.get(v, session), "status": "ok", "reason": "", "PSNR_ii": repr(vals[row][v]),
                 "e7_record": json.dumps({"frozen_changed": {"x": 1}} if (row, v) in frozen else {"frozen_changed": {}})}
            if v in seed_fail:
                r.update(status="failed", reason=e11.SEED_FAIL)
            elif (row, v) in row_fail:
                r.update(status="failed", reason="oom")
            rows.append(r)
    with open(os.path.join(d, f"gn5_results_{scene}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["scene", "config"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(d, f"gn5_meta_{scene}.json"), "w", encoding="utf-8") as f:
        json.dump({"scene": scene, "processes": processes, "ogc_seed_checks": checks, **(meta_extra or {})}, f)


def _e11_breakeven(tmp_path):
    p = tmp_path / "breakeven.json"
    p.write_text(json.dumps({"decisions": [
        {"decision": "E5 P1, criterion 3", "se_form": "registered", "k": 1, "sigma_star": 1.0},
        {"decision": "E5 P2, criterion 3", "se_form": "SD_pool / sqrt(n)", "k": 2, "sigma_star": 1e-4},
        {"decision": "E6 P_FT, criterion 3", "se_form": "registered", "k": 1, "sigma_star": 0.03},
        {"decision": "E6 leave-one-out, bonsai out, criterion 3", "se_form": "registered", "k": 1, "sigma_star": None},
        {"decision": "E7 tests of record (outcomes)", "se_form": "registered", "k": 2, "sigma_star": 0.5}]}))
    return str(p)


def _e11_refs(tmp_path, vals0):
    """Synthetic E6 (S1, and a conflicting S4 outside part (b)) and E7 (two identical copies) j0_p0 rows for bonsai."""
    import csv

    e6, e7 = tmp_path / "e6", tmp_path / "e7"
    for root, sub, sess, rows, off in ((e6, "gn6", "S1", ("c3dgs", "ogc_gram", "c3dgs_ft", "ogc_gram_ft"), 0.1),
                                       (e6, "gn6", "S4", ("ogc_gram",), 9.0),
                                       (e7, "gn7", "S1", tuple(_E11_DELTA), 0.2), (e7, "gn7", "S2", tuple(_E11_DELTA), 0.2)):
        d = root / sess / sub
        d.mkdir(parents=True)
        with open(d / "gn5_results_bonsai.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["scene", "config", "status", "PSNR_ii"])
            w.writeheader()
            for row in rows:
                w.writerow({"scene": "bonsai", "config": f"p0_{row}", "status": "ok", "PSNR_ii": vals0[row][0] - off})
            w.writerow({"scene": "bonsai", "config": "m1_p0_ogc_gram", "status": "ok", "PSNR_ii": 1.0})
    return str(e6), str(e7)


def test_e11_analysis_quantities_readings_and_descriptive(tmp_path):
    """bench/gn/e11.py (Amendment 23 e, note 1 f) on seven synthetic scenes: sigma_r and its chi-square interval, rho
    and its Fisher interval, sigma_D and sigma_eq, C3DGS's spread (note 1 f.1, labelled same-session same-lane noise),
    sigma'_r (note 1 f.2) with its floor at 0, 23 e 5's readings at the estimate and the upper bound (with the marks,
    the disclosure flag, a decision with no break-even, and the secondary readings for U and R only), the descriptive
    differences against E6 (part (b)'s sessions only) and E7, the mechanics clean, and the CLI's --out outside the
    bundles. Every expected value is recomputed here with numpy and scipy."""
    from scipy import stats

    import e11

    root = str(tmp_path / "gn_e11")
    vals = {s: _e11_values(i) for i, s in enumerate(e11.SCENES)}
    for s in e11.SCENES:
        _e11_copy(root, "S1", s, vals[s])
    e6, e7 = _e11_refs(tmp_path, vals["bonsai"])
    res = e11.analyse(root, breakeven=_e11_breakeven(tmp_path), e6_root=e6, e7_root=e7)
    assert res["mechanics_ok"] and res["excluded"] == {} and res["missing"] == {}

    def arr(row):
        return {s: np.array([vals[s][row][v] for v in range(3)]) for s in e11.SCENES}

    def ci(s2, df):
        return [df * s2 / stats.chi2.ppf(0.95, df), df * s2 / stats.chi2.ppf(0.05, df)]

    want = {}
    for row in _E11_DELTA:
        s2 = np.mean([np.var(a, ddof=1) for a in arr(row).values()])
        want[row] = s2
        got = (res["sigma"].get(row) or res["c3dgs_spread"].get(row))
        assert got["n_s"] == 7 and got["df"] == 14
        assert math.isclose(got["pooled"]["sigma2"], s2, rel_tol=1e-12)
        assert np.allclose(got["pooled"]["sigma2_ci90"], ci(s2, 14), rtol=1e-12)
        assert np.allclose(got["pooled"]["sigma_ci90"], np.sqrt(ci(s2, 14)), rtol=1e-12)
    assert "same-session, same-lane rerun noise only" in res["c3dgs_spread"]["c3dgs"]["what"]
    R, G = arr("ogc_gram_ft"), arr("ogc_gram_ft_g")
    covs = [np.cov(R[s], G[s], ddof=1)[0, 1] for s in e11.SCENES]
    rho = np.mean(covs) / math.sqrt(want["ogc_gram_ft"] * want["ogc_gram_ft_g"])
    cr = res["correlation_RG"]
    assert math.isclose(cr["rho"], rho, rel_tol=1e-12) and math.isclose(cr["se_z"], 1 / math.sqrt(12))
    z, q = math.atanh(rho), stats.norm.ppf(0.95)
    assert np.allclose(cr["rho_ci90"], [math.tanh(z - q / math.sqrt(12)), math.tanh(z + q / math.sqrt(12))])
    sd2 = np.mean([np.var(G[s] - R[s], ddof=1) for s in e11.SCENES])
    t = res["refit_term"]
    assert math.isclose(t["pooled"]["sigma2"], sd2, rel_tol=1e-12)
    assert math.isclose(t["sigma_eq"], math.sqrt(sd2 / 2), rel_tol=1e-12)
    assert np.allclose(t["sigma_eq_ci90"], np.sqrt(np.array(ci(sd2, 14)) / 2), rtol=1e-12)
    sec = res["secondary_sigma_O"]
    for r, c in (("ogc_gram", "c3dgs"), ("ogc_gram_ft", "c3dgs_ft"), ("ogc_gram_ft_g", "c3dgs_ft")):
        assert math.isclose(sec[r]["sigma_prime"], math.sqrt(max(0.0, want[r] - want[c])), rel_tol=1e-12), r
        assert sec[r]["c3dgs_row"] == c and not sec[r]["floored"]
    reg = {d["decision"]: d for d in res["readings"]["registered"]}
    sU, sR = math.sqrt(want["ogc_gram"]), math.sqrt(want["ogc_gram_ft"])
    p1 = reg["E5 P1, criterion 3"]
    assert p1["measured"] == "sigma_U" and math.isclose(p1["estimate"], sU) and p1["at_estimate"] == "below sigma_O*"
    assert not p1["disclose_underestimated_se"] and p1["mark"] == ""
    p2 = reg["E5 P2, criterion 3"]
    assert p2["at_estimate"] == p2["at_upper90"] == "not below" and p2["disclose_underestimated_se"]
    assert p2["mark"].startswith("partly")
    ft = reg["E6 P_FT, criterion 3"]
    assert ft["measured"] == "sigma_R" and math.isclose(ft["estimate"], sR)
    assert ft["at_estimate"] == ("below sigma_O*" if sR < 0.03 else "not below")
    assert ft["at_upper90"] == ("below sigma_O*" if ft["upper90"] < 0.03 else "not below")
    assert reg["E6 leave-one-out, bonsai out, criterion 3"]["reading"] == "no break-even"
    e7r = reg["E7 tests of record (outcomes)"]
    assert e7r["measured"] == "sigma_eq" and math.isclose(e7r["estimate"], t["sigma_eq"]) and "Delta_cb" in e7r["mark"]
    secr = res["readings"]["secondary"]
    assert {d["measured"] for d in secr} == {"sigma'_U", "sigma'_R"} and len(secr) == 4  # none for E7 (sigma_eq)
    assert all("decides nothing" in d["label"] for d in secr)
    desc = res["descriptive_vs_e6_e7"]["bonsai"]
    assert math.isclose(desc["ogc_gram"]["minus_e6"], 0.1) and math.isclose(desc["ogc_gram_ft_g"]["minus_e7"], 0.2)
    assert desc["ogc_gram_ft_g"]["minus_e6"] is None and res["descriptive_vs_e6_e7"]["room"]["c3dgs"]["minus_e7"] is None
    # the floor: C3DGS's spread above OGC's
    root2 = str(tmp_path / "floor")
    for i, s in enumerate(e11.SCENES):
        v = _e11_values(i)
        v["c3dgs"] = {k: v["c3dgs"][k] + 10 * _E11_DELTA["ogc_gram"][k] for k in range(3)}
        _e11_copy(root2, "S1", s, v)
    f2 = e11.analyse(root2, breakeven=_e11_breakeven(tmp_path), e6_root=e6, e7_root=e7)["secondary_sigma_O"]
    assert f2["ogc_gram"]["floored"] and f2["ogc_gram"]["sigma_prime"] == 0.0
    # the CLI: --out never inside the bundles
    with pytest.raises(SystemExit):
        e11.main([root, "--out", os.path.join(root, "x.json")])
    out = tmp_path / "out" / "e11.json"
    out.parent.mkdir()
    old = (e11.BREAKEVEN, e11.E6_ROOT, e11.E7_ROOT)
    try:
        e11.analyse.__defaults__ = (_e11_breakeven(tmp_path), e6, e7)
        assert e11.main([root, "--out", str(out)]) == 0
    finally:
        e11.analyse.__defaults__ = old
    assert json.loads(out.read_text())["mechanics_ok"] is True


def test_e11_analysis_n_s_rule_failed_processes_and_exclusions(tmp_path):
    """Amendment 23 f, note 3 a: a process that failed its seed check twice (all five rows failed) takes its scene out
    of every quantity, C3DGS's spread included, with no mechanics problem; a row failed alone takes its scene out of the
    quantities that need that row only; each quantity counts its own scenes, and below n_s = 5 it reports per-scene values
    only and no reading; a dropped or stopped scene leaves the analysis with its reason."""
    import e11

    root = str(tmp_path / "gn_e11")
    S = e11.SCENES
    for i, s in enumerate(S):
        kw = {}
        if s in ("bonsai", "counter"):
            kw["seed_fail"] = (1,)
        if s == "kitchen":
            kw["row_fail"] = {("ogc_gram_ft", 2)}
        _e11_copy(root, "S1", s, _e11_values(i), **kw)
    res = e11.analyse(root, breakeven=_e11_breakeven(tmp_path), e6_root=str(tmp_path), e7_root=str(tmp_path))
    assert res["mechanics_ok"], res["mechanics"]
    n = {r: res["sigma"][r]["n_s"] for r in ("ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g")}
    assert n == {"ogc_gram": 5, "ogc_gram_ft": 4, "ogc_gram_ft_g": 5}
    assert res["sigma"]["ogc_gram_ft"]["pooled"] is None and len(res["sigma"]["ogc_gram_ft"]["per_scene"]) == 4
    assert "n_s = 4 < 5" in res["sigma"]["ogc_gram_ft"]["why"] and res["sigma"]["ogc_gram"]["pooled"] is not None
    assert {k: v["n_s"] for k, v in res["c3dgs_spread"].items()} == {"c3dgs": 5, "c3dgs_ft": 5}  # note 3 a
    assert "bonsai" not in res["c3dgs_spread"]["c3dgs"]["scenes"] and "kitchen" in res["c3dgs_spread"]["c3dgs"]["scenes"]
    assert res["correlation_RG"]["rho"] is None and res["refit_term"]["pooled"] is None and "sigma_eq" not in res["refit_term"]
    reg = {d["decision"]: d for d in res["readings"]["registered"]}
    assert reg["E6 P_FT, criterion 3"]["reading"].startswith("not read") and "estimate" in reg["E5 P1, criterion 3"]
    assert reg["E7 tests of record (outcomes)"]["reading"].startswith("not read")
    sec = res["secondary_sigma_O"]
    assert sec["ogc_gram"]["n_s"] == 5 and sec["ogc_gram_ft"]["sigma_prime"] is None and sec["ogc_gram_ft_g"]["n_s"] == 5
    assert res["missing"]["bonsai ogc_gram o1"] == f"failed: {e11.SEED_FAIL}"
    assert res["missing"]["kitchen ogc_gram_ft o2"] == "failed: oom"
    # a dropped and a stopped scene, and a scene no bundle holds
    root2 = str(tmp_path / "gn_e11_b")
    for i, s in enumerate(S[:6]):
        extra = {"dropped": {"reason": "cfg_args"}} if s == "truck" else (
            {"stopped_17i": {"reason": "17 i"}} if s == "room" else None)
        _e11_copy(root2, "S1", s, _e11_values(i), meta_extra=extra)
    res2 = e11.analyse(root2, breakeven=_e11_breakeven(tmp_path), e6_root=str(tmp_path), e7_root=str(tmp_path))
    assert res2["excluded"] == {"truck": "dropped: cfg_args", "room": "stopped (17 i): 17 i",
                                "playroom": "no bundle holds the scene"}
    assert res2["sigma"]["ogc_gram"]["n_s"] == 4 and res2["sigma"]["ogc_gram"]["pooled"] is None


def test_e11_analysis_s2_carried_scene_and_bundle_rules(tmp_path):
    """Note 1 c: a scene S1 left part-done (o2 deferred) and S2 carried over is read from S2's copy, which holds S1's rows
    unchanged; read from S1 alone, its unsettled process is a mechanics problem and the scene is incomplete; a carried
    copy that changed an S1 row, or a config twice in a copy, is a BundleError."""
    import csv
    import shutil

    import e11

    root = str(tmp_path / "gn_e11")
    S = e11.SCENES
    for i, s in enumerate(S):
        _e11_copy(root, "S1", s, _e11_values(i), procs=(0, 1) if s == "kitchen" else (0, 1, 2))
    s1 = e11.analyse(root, breakeven=_e11_breakeven(tmp_path), e6_root=str(tmp_path), e7_root=str(tmp_path))
    assert s1["mechanics"] == ["kitchen j0_p0_o2: not settled (session S1)"]
    assert s1["sigma"]["ogc_gram"]["n_s"] == 6 and "kitchen" not in s1["sigma"]["ogc_gram"]["scenes"]
    ki = S.index("kitchen")
    _e11_copy(root, "S2", "kitchen", _e11_values(ki), row_session={0: "S1", 1: "S1"})
    s2 = e11.analyse(root, breakeven=_e11_breakeven(tmp_path), e6_root=str(tmp_path), e7_root=str(tmp_path))
    assert s2["mechanics_ok"] and s2["scenes"]["kitchen"] == {"session": "S2", "copies": ["S1", "S2"]}
    assert s2["scenes"]["room"] == {"session": "S1", "copies": ["S1"]}
    assert all(s2["sigma"][r]["n_s"] == 7 for r in s2["sigma"])
    p = os.path.join(root, "S2", "gn11", "gn5_results_kitchen.csv")
    keep = open(p, newline="").read()
    rows = list(csv.DictReader(open(p, newline="")))
    for bad in ("changed", "duplicated"):
        rr = [dict(r) for r in rows]
        if bad == "changed":
            rr[0]["PSNR_ii"] = "1.0"
        else:
            rr.append(dict(rr[0]))
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        with pytest.raises(e11.BundleError):
            e11.load(root)
    open(p, "w", newline="").write(keep)
    shutil.rmtree(os.path.join(root, "S2"))
    assert e11.load(root)["kitchen"]["copies"] == ["S1"]


def test_e11_analysis_mechanics_problems(tmp_path):
    """Note 1 d, 23 g: a missing bundled call log, a log with a wrong seed that the meta called ok, an ok row of another
    attempt, and arm G's frozen values moved are each reported, and mechanics_ok is false; the quantities are still
    computed."""
    import csv

    import e11

    root = str(tmp_path / "gn_e11")
    for i, s in enumerate(e11.SCENES):
        kw = {}
        if s == "counter":
            kw["wrong_log"] = (2,)
        if s == "truck":
            kw["frozen"] = {("ogc_gram_ft_g", 0)}
        _e11_copy(root, "S1", s, _e11_values(i), **kw)
    d = os.path.join(root, "S1", "gn11")
    os.remove(os.path.join(d, e11.call_log_name("bonsai", "j0_p0_o1", 0)))
    p = os.path.join(d, "gn5_results_room.csv")
    rows = list(csv.DictReader(open(p, newline="")))
    rows[0]["attempt"] = "3"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = e11.analyse(root, breakeven=_e11_breakeven(tmp_path), e6_root=str(tmp_path), e7_root=str(tmp_path))
    m = "\n".join(res["mechanics"])
    assert not res["mechanics_ok"] and len(res["mechanics"]) == 6, res["mechanics"]
    assert "bonsai j0_p0_o1 attempt 0: the seed record fails (no bundled call log)" in m
    assert "counter j0_p0_o2 attempt 0: the seed record fails" in m and "counter j0_p0_o2: the meta's last seed check" in m
    assert "bonsai j0_p0_o1: the meta's last seed check" in m
    assert "room p0_o0_ogc_gram: ok row of attempt 3, not the kept 0" in m
    assert "truck p0_o0_ogc_gram_ft_g: arm G's frozen values moved" in m
    assert res["sigma"]["ogc_gram"]["pooled"] is not None


def test_e11_analysis_names_and_registered_decisions():
    """bench/gn/e11.py's names equal kaggle/e11_scenes.py's (scenes, seeds, process keys, config names, bundled call
    logs), and every decision in kaggle/e29_breakeven/e29_breakeven.json maps to the quantity 23 e 5 names; an unknown
    decision is refused. The file says it is frozen."""
    import e11
    import e11_scenes as es

    assert e11.SCENES == es.SCENES and e11.SEEDS == es.OGC_SEEDS
    for v in e11.SEEDS:
        assert e11.process_key(v) == es.process_key_v(0, 0, v)
        for row in e11.ROWS.values():
            assert e11.config(row, v) == es.config_name_v(0, 0, row, v)
        assert e11.call_log_name("room", e11.process_key(v), 2) == es.call_log_name("room", e11.process_key(v), 2)
    assert set(e11.ROWS.values()) == set(es.process_rows("room", es.PROCESSES[0]))
    be = json.load(open(e11.BREAKEVEN, encoding="utf-8"))
    got = [e11._target(d["decision"])[0] for d in be["decisions"]]
    assert len(got) == 24 and got.count("U") == 4 and got.count("R") == 16 and got.count("eq") == 4
    with pytest.raises(ValueError):
        e11._target("E9 something")
    assert "**FROZEN.**" in e11.__doc__ and "dated note" in e11.__doc__


# ------------------------------------------------------ E11's post hoc quantities (bench/gn/e11_posthoc.py)
def _e11_posthoc_record(path):
    """The review's record (audits/e11_review_20261220/review_out.txt), parsed to e11_posthoc.json's paths: (full, cut).
    ``full[path]`` is the text the record prints at full precision (a float's repr, a name or a mark). ``cut[path]`` is
    (text, digits) for the 66 values it rounded when it printed them: 42 shares (4 digits) and the six-scene sigma_R and
    df-12 bound of the 12 leave-one-out cases other than kitchen's (6 digits)."""
    import ast
    import re

    lines = open(path, encoding="utf-8").read().splitlines()
    num = r"(?:np\.float64\()?([-+0-9.e]+)\)?"
    mark = {"below": "below sigma_O*", "NOT": "not below"}
    full, cut = {("inputs", "e11_analysis_sha256"): lines[0].split()[1]}, {}

    def rows(pattern, n):
        got = [m.groups() for m in (re.fullmatch(pattern, x) for x in lines) if m]
        assert len(got) == n, (pattern, len(got))
        return got

    # item 1, per row
    for row, tot, scene, shares in rows(r"R4/R5 (\S+) sum (\S+) largest (\S+) (\{.*\})", 6):
        full[("per_row", row, "per_scene_sum")], full[("per_row", row, "cochran", "scene")] = tot, scene
        for s, x in ast.literal_eval(shares).items():
            cut[("per_row", row, "shares", s)] = (repr(x), 4)
    names = []
    for row, src, s2, s in rows(r"(\S+): path (\S+) \| sigma2 (\S+) sigma (\S+)", 6):
        names.append(row)
        full.update({("per_row", row, "source"): src, ("per_row", row, "sigma2"): s2, ("per_row", row, "sigma"): s})
    keys = (("bartlett", "chi2"), ("bartlett", "p"), ("cochran", "C"), ("cochran", "scene"), ("df_eff",),
            ("upper90_df_eff",), ("upper90_registered",))
    for row, g in zip(names, rows(rf"   Bartlett chi2 {num} p {num} \| Cochran C {num} \((\w+)\) \| df_eff {num}"
                                  rf" \| up90 df_eff {num} \| registered up90 \(df 14\) {num}", 6)):
        assert full[("per_row", row, "cochran", "scene")] == g[3]
        full.update({("per_row", row) + k: x for k, x in zip(keys, g)})
    keys = ("sigma2", "sigma", "df_eff", "upper90_df_eff", "upper90_df12")
    for row, g in zip(names, rows(rf"   no kitchen: sigma2 {num} sigma {num} df_eff {num} up90 df_eff {num}"
                                  rf" up90 df 12 {num}", 6)):
        full.update({("per_row", row, "without_kitchen", k): x for k, x in zip(keys, g)})
    (c5, c1), = rows(rf"Cochran crit \(formula, k 7, n 3\): 5% {num} 1% {num}", 1)
    full[("cochran_critical", "0.05")], full[("cochran_critical", "0.01")] = c5, c1
    keys = (("estimate",), ("upper90_registered",), ("upper90_df_eff",), ("without_kitchen", "estimate"),
            ("without_kitchen", "upper90_df_eff"))
    (*g,), = rows(rf"sigma_eq est {num} reg up90 {num} df_eff up90 {num} no-kitchen est {num}"
                  rf" no-kitchen df_eff up90 {num}", 1)
    full.update({("sigma_eq",) + k: x for k, x in zip(keys, g)})

    # items 2 and 3: the re-marks (the record prints block A in full, the re-mark lines' numbers to 6 digits)
    reg = rows(r"(\d+) (.+?) \| (.+?) \| est (\S+) up (\S+) star (\S+) \| (.+?) \| (.+?) \| (?:True|False)", 24)
    six = r"(\d+\.\d{6})"
    again = rows(rf"\[(\d+)\] star {six} est {six} (\w+) +regup {six} (\w+) +dfeffup {six} (\w+) +\| json agrees True",
                 24)
    for (i, dec, form, est, up, star, me, mu), r in zip(reg, again):
        eff = full[{"E5": ("per_row", "ogc_gram", "upper90_df_eff"), "E6": ("per_row", "ogc_gram_ft", "upper90_df_eff"),
                    "E7": ("sigma_eq", "upper90_df_eff")}[dec[:2]]]
        assert r[0] == i and (mark[r[3]], mark[r[5]]) == (me, mu)
        assert [f"{float(x):.6f}" for x in (star, est, up, eff)] == [r[1], r[2], r[4], r[6]]
        full.update({("remarked", int(i), k): x for k, x in (
            ("index", i), ("decision", dec), ("se_form", form), ("sigma_star", star), ("estimate", est),
            ("upper90_registered", up), ("upper90_df_eff", eff), ("at_estimate", me), ("at_upper90_registered", mu),
            ("at_upper90_df_eff", mark[r[7]]))})
    loo = rows(rf"\[(\d+)\] (\w+)-out (.+?): star {six} sigma_R\(6\) {six} (\w+) up90 df12 {six} (\w+)", 14)
    for j, (i, left, form, star, s6, me, u6, mu) in enumerate(loo):
        a, p = reg[int(i)], ("leave_one_out_six_scene", j)
        assert a[2] == form and f", {left} out" in a[1] and f"{float(a[5]):.6f}" == star
        full.update({p + (k,): x for k, x in (
            ("index", i), ("decision", a[1]), ("se_form", form), ("left_out", left), ("sigma_star", a[5]),
            ("at_estimate", mark[me]), ("at_upper90_df12", mark[mu]))})
        if left == "kitchen":  # the record's "no kitchen" line has both in full
            full[p + ("sigma_R_six",)] = full[("per_row", "ogc_gram_ft", "without_kitchen", "sigma")]
            full[p + ("upper90_df12",)] = full[("per_row", "ogc_gram_ft", "without_kitchen", "upper90_df12")]
        else:
            cut[p + ("sigma_R_six",)], cut[p + ("upper90_df12",)] = (s6, 6), (u6, 6)

    # item 4: the session check
    for scene, latest, info in rows(r"(\w+) latest (S\d) (\[.*\])", 7):
        if scene in ("kitchen", "bonsai"):
            full[("session_check", scene, "latest_copy")] = latest
            full.update({("session_check", scene, "sessions", f"o{x[0]}"): x[2] for x in ast.literal_eval(info)})
    vals = rows(rf"  (\w+): o0 {num} o1 {num} o2 {num} \| o0 - mean\(o1,o2\) {num} \| \|o1-o2\| {num}"
                r" \| farthest from 3-mean: (o\d) \| status \['ok', 'ok', 'ok'\] attempt .*", 10)
    assert [x for x in lines if x in ("kitchen", "bonsai")] == ["kitchen", "bonsai"]
    keys = ("o0", "o1", "o2", "o0_minus_mean_o1_o2", "abs_o1_minus_o2", "farthest_from_mean")
    for j, (row, *g) in enumerate(vals):
        p = ("session_check", "kitchen" if j < 5 else "bonsai", "rows", row)
        full.update({p + (k,): x for k, x in zip(keys, g)})
    return full, cut


def test_e11_posthoc_equals_the_reviews_record(tmp_path):
    """bench/gn/e11_posthoc.py's output, value by value against audits/e11_review_20261220/review_out.txt (Dace's step 3
    of 2026-12-21): the label is there; every value of the output has its value in the record and the reverse, and they
    are equal as text, a float by its repr, with no tolerance. The record itself rounded 66 values when it printed them
    (_e11_posthoc_record): those are compared as text at the printed digits, and each is also checked at full precision
    against the same arithmetic on kaggle/e11_analysis/e11_analysis.json's per-scene variances. The committed output,
    once it exists, passes the same checks and equals a fresh one."""
    import e11_posthoc as ep
    from scipy import stats

    def flat(x, p=()):
        items = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else None
        return {p: x} if items is None else {q: v for k, y in items for q, v in flat(y, p + (k,)).items()}

    def check(res):
        assert res["label"] == "post hoc, computed before declaration (FINDINGS process note 2026-12-21)"
        got = flat(res)
        got.pop(("label",))
        full, cut = _e11_posthoc_record(os.path.join(root, "audits", "e11_review_20261220", "review_out.txt"))
        assert len(cut) == 66 and not set(full) & set(cut) and set(got) == set(full) | set(cut)
        for p, text in full.items():
            assert (got[p] if isinstance(got[p], str) else repr(got[p])) == text, p
        V = {row: flat(ep._node(ana, row)["per_scene"]) for row in ep.ROWS}
        for p, (text, digits) in cut.items():
            x = got[p]
            assert (repr(round(x, 4)) if digits == 4 else f"{x:.6f}") == text, p
            if digits == 4:
                v = V[p[1]]
                assert x == v[(p[3],)] / sum(v.values()), p
            else:
                left = res[p[0]][p[1]]["left_out"]
                m = sum(V["ogc_gram_ft"][(s,)] for s in ep.SCENES if s != left) / 6
                assert x == math.sqrt(m if p[2] == "sigma_R_six" else m * 12 / stats.chi2.ppf(0.05, 12)), p

    root = os.path.dirname(os.path.dirname(HERE))
    ana, _ = ep.load_analysis()
    out = str(tmp_path / "e11_posthoc.json")
    assert ep.main(["--out", out]) == 0
    raw = open(out, "rb").read()
    res = json.loads(raw.decode("utf-8"))
    assert raw.decode("utf-8") == json.dumps(res, indent=1, sort_keys=True) + "\n" and b"\r" not in raw
    check(res)
    committed = os.path.join(root, "kaggle", "e11_analysis", "e11_posthoc.json")
    if os.path.exists(committed):  # committed after this test, from one run of the script
        kept = json.load(open(committed, encoding="utf-8"))
        check(kept)
        assert kept == res


# ------------------------------------------------------ E11's mechanics (bench/gn/e11_mechanics.py), synthetic inputs only
_E11M_T0 = 1797000000.0  # a synthetic notebook start (epoch seconds, UTC)
_E11M_S1 = [[("bonsai", 7000.0, ("done",) * 3), ("counter", 7200.0, ("done",) * 3), ("truck", 5600.0, ("done",) * 3),
             ("playroom", 6500.0, ("done",) * 3), ("kitchen", 8498.0, ("done", "guard", "behind"))]]


def _e11m_utc(t):
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))


def _e11m_write_csv(path, rows):
    import csv

    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _e11m_psnr(scene, row, v):
    """A synthetic PSNR_ii, distinct per scene, row and seed (the tests check that none is ever printed)."""
    import e11_mechanics as mm

    return 25.0 + 0.123456789 * (mm.ROWS.index(row) + 1) + 0.0101 * v + 0.00037 * (mm.SCENES.index(scene) + 1)


def _e11m_bundle(root, S="S1", queues=_E11M_S1, skipped=((0, "room"), (0, "drjohnson")), ram=None, prev=None,
                 T0=_E11M_T0, setup=(50.0, 20.0, 300.0, 230.0), lag=None):
    """One synthetic E11 session bundle in root/S/gn11, in the job's and the notebook's formats. ``queues``: one list per
    GPU of (scene, run_s, kinds), kinds per process v: 'done', 'guard' (deferred by the guard once the processes before
    it are done), 'behind' (deferred behind it) or 'prev' (settled in the earlier session ``prev``, whose bundle's
    scenes are all restored into this one, note 1 c). ``skipped``: (queue, scene) never started (the start cutoff).
    Each queue's jobs run one after another from the sampler's start, queue i on GPU i; a job records its start
    ``lag(scene)`` seconds after its launch (20 s if no ``lag``). Returns the bundle's dir."""
    import shutil

    import e11
    import e11_mechanics as mm

    g = os.path.join(root, S, "gn11")
    os.makedirs(g, exist_ok=True)
    pin12, D, R = mm.PIN[:12], T0 + mm.DEADLINE_S, mm.RESERVE_S
    ram = mm.note1_threshold(S) - 163840 if ram is None else ram
    if prev:
        pdir = os.path.join(root, prev, "gn11")
        for n in os.listdir(pdir):
            if n.startswith(("gn5_meta_", "gn5_results_")) or n.endswith("_ogc_seed.json"):
                shutil.copyfile(os.path.join(pdir, n), os.path.join(g, n))
    timings = dict(zip(mm.SETUP_KEYS, setup))
    mon_t0 = T0 + sum(setup) + 10.0
    busy, tails = [], {}
    for qi, q in enumerate(queues):
        t = mon_t0
        for scene, run_s, kinds in q:
            start, harness_end = t + (lag(scene) if lag else 20.0), t + 620.0
            busy.append((qi, t, t + run_s))
            timings[f"gn_e11_{scene}_h0_s"] = run_s
            mp, cp = os.path.join(g, f"gn5_meta_{scene}.json"), os.path.join(g, f"gn5_results_{scene}.csv")
            m = json.load(open(mp)) if os.path.exists(mp) else {
                "scene": scene, "sessions": [], "processes": {}, "runs": {}, "steps": [], "ogc_seed_checks": {},
                "ogc_clone": {"ok": True, "verified": True, "head": mm.OGC_HEAD, "tree": mm.OGC_TREE, "ogc_source": "url"},
                "ogc_source": "url", "ogc_commit": mm.OGC_HEAD, "ogc_sources": [], "deviations": [], "deadline_cuts": [],
                "failed_steps": []}
            rows = e11._read_csv(cp) if os.path.exists(cp) else [
                {"scene": scene, "config": "uncompressed", "row": "", "attempt": "", "session": S, "status": "ok",
                 "reason": "", "PSNR_ii": "31.5", "checks_ok": "", "arm": "", "e7_record": "", "gsplat_commit": pin12,
                 "ogc_source": "url", "ogc_commit": mm.OGC_HEAD}]
            m["sessions"].append({"session": S, "started": _e11m_utc(start), "commit": pin12,
                                  "session_ram": {"total_bytes": ram}})
            m["ogc_sources"].append({"session": S, "ogc_source": "url"})
            m.update(deadline=D, reserve_s=R)
            m["steps"].append({"name": "fetch_inria", "status": "ok", "timestamp": _e11m_utc(start), "time_s": 30.0,
                               "cuda_peak": {"reserved": 0}, "host_rss": {"rss_peak_bytes": 2.0e9}})
            P = (run_s - 650.0) / max(1, kinds.count("done"))
            tp, first_def = harness_end, None
            for v, kind in enumerate(kinds):
                key = e11.process_key(v)
                if kind == "prev":
                    continue
                pr = m["processes"].setdefault(key, {"attempts": [], "settled": False, "j": 0, "seed": 0})
                pr["ogc_seed"] = v
                if kind in ("guard", "behind"):
                    if kind == "guard":
                        left = D - R - tp
                        pr["deferred"] = {"reason": f"deadline guard (Note 4 a): high estimate {mm.high_s()[scene]:,.0f}"
                                                    f" s > {left:,.0f} s left", "session": S,
                                          "high_s": mm.high_s()[scene], "left_s": left, "device": "cuda"}
                        first_def = key
                    else:
                        pr["deferred"] = {"reason": f"an earlier process of the scene ({first_def}) is deferred "
                                                    f"(Note 4 a; 17 d's order)", "session": S}
                    m["steps"].append({"name": f"process_{key}", "status": "skipped", "reason": pr["deferred"]["reason"],
                                       "timestamp": _e11m_utc(tp)})
                    continue
                k = len(pr["attempts"])
                name = f"{key}_a{k}"
                pr["attempts"].append({"attempt": k, "name": name, "session": S, "device": "cuda", "kind": "first",
                                       "oom": False, "results_exist": True, "primary_missing": False, "status": "ok"})
                pr.pop("deferred", None)
                pr.update(settled=True, outcome="done", final_attempt=k, session=S, rows=list(mm.ROWS))
                m["runs"][name] = {"wrapper": {"max_memory_reserved": 10.0e9 + 1e7 * v,
                                               "host_rss": {"rss_peak_bytes": 6.0e9}}, "session": S}
                for st, dt in ((f"c3dgs_{name}", 0.0), (f"eval_ii_{name}_ogc_gram", 0.6 * P)):
                    m["steps"].append({"name": st, "status": "ok", "timestamp": _e11m_utc(tp + dt), "time_s": 0.3 * P,
                                       "cuda_peak": {"reserved": 9.0e9}, "host_rss": {"rss_peak_bytes": 5.5e9}})
                log = e11.call_log_name(scene, key, k)
                with open(os.path.join(g, log), "w", encoding="utf-8") as f:
                    json.dump({"ogc_seed": v, "fork_config": f"{name}_fork.json",
                               "calls": [{"seed": v, "seed_given": "absent", "K": 4096}]}, f)
                m["ogc_seed_checks"].setdefault(key, []).append({"attempt": k, "log": log, "ogc_seed": v, "n_calls": 1,
                                                                 "seeds": [v], "log_seed": v, "ok": True})
                for row in mm.ROWS:
                    rows.append({"scene": scene, "config": e11.config(row, v), "row": row, "attempt": k, "session": S,
                                 "status": "ok", "reason": "", "PSNR_ii": repr(_e11m_psnr(scene, row, v)),
                                 "checks_ok": "" if row in mm.ARM else "True", "arm": mm.ARM.get(row, ""),
                                 "e7_record": json.dumps({"e7": {"arm": mm.ARM[row]}, "frozen_changed": {}})
                                 if row in mm.ARM else "", "gsplat_commit": pin12, "ogc_source": "url",
                                 "ogc_commit": mm.OGC_HEAD})
                tp += P
            unsettled = sorted(k_ for k_, p in m["processes"].items() if not p.get("settled"))
            m.update(unsettled_processes=unsettled, done=not unsettled,
                     missing_or_failed=[e11.config(r, int(k_[-1])) for k_ in unsettled for r in mm.ROWS],
                     skipped_steps=[s_["name"] for s_ in m["steps"] if s_["status"] == "skipped"])
            json.dump(m, open(mp, "w"))
            _e11m_write_csv(cp, rows)
            last = (f"[{scene}] E5 job DONE" if not unsettled else
                    f"[{scene}] E5 job FINISHED: missing or failed {m['missing_or_failed']}; unsettled {unsettled}")
            tails[scene] = {"name": f"gn_e11_{scene}_h0", "exit_code": 0, "session": S, "skipped_by_cutoff": False,
                            "lines_total": 900, "lines_kept": 2, "tail": ["...", last]}
            t += run_s
    for qi, scene in skipped:
        tails[scene] = {"name": f"gn_e11_{scene}_h0", "exit_code": None, "session": S, "skipped_by_cutoff": True,
                        "lines_total": 0, "lines_kept": 0, "tail": []}
    for scene, tl in tails.items():
        json.dump(tl, open(os.path.join(g, f"gn_e11_{scene}_h0_log_tail.json"), "w"))
    H, T = mm.OGC_HEAD, mm.OGC_TREE
    session_files = {
        "gn5_attempt.json": {"e11": True, "session": S, "attempt": 1, "amendment": "PREREG_GN.md Amendment 23"},
        "gn5_c3dgs_build.json": {"ok": True, "commit": "2a234af55fbe8b90c8829c1436ce80088c4b622b", "failed_step": None,
                                 "steps": [{"name": "clone", "returncode": 0},
                                           {"name": "diff_gaussian_rasterization", "returncode": 1},
                                           {"name": "diff_gaussian_rasterization_cstdint", "returncode": 0}],
                                 "deviations": ["retried with #include <cstdint>"]},
        f"gn5_env_{S}.json": {"gsplat_commit": mm.PIN, "session": S, "wheel_key": mm.WHEEL_KEY, "wheel_restored": True,
                              "torch": "2.11.0+cu130", "gpu": {"name": "Tesla T4", "capability": "7.5",
                                                               "total_memory": 15636037632, "count": 2}},
        "gn5_ogc_preflight.json": {
            "lines": [f"OGC PREFLIGHT url     ok   HEAD {H} tree {T} url https://example.invalid/ogc.git",
                      f"OGC PREFLIGHT dataset ok   HEAD {H} tree {T} dir /kaggle/input/ogc",
                      f"OGC PREFLIGHT the chain will use: url (pinned HEAD {H}, tree {T})"],
            "first_ok": "url", "commit_pinned": H, "tree_pinned": T,
            "sources": [{"source": "url", "ok": True, "head": H, "tree": T},
                        {"source": "dataset", "ok": True, "head": H, "tree": T}]},
        f"timings_{S}.json": timings}
    metas = sorted(n[len("gn5_meta_"):-5] for n in os.listdir(g) if n.startswith("gn5_meta_"))
    session_files[f"gn5_summary_{S}.json"] = {"session": S, "note": "per-scene parts only",
                                              "scenes": {s: {"per_scene_parts": {}} for s in metas}}
    for n, d in session_files.items():
        json.dump(d, open(os.path.join(g, n), "w"))
    span = max((b[2] for b in busy), default=mon_t0) - mon_t0 + 15.0
    mon, ts = [], 0.0
    while True:
        at = mon_t0 + ts
        used = [9000 if any(b[0] == i and b[1] <= at < b[2] for b in busy) else 0 for i in range(2)]
        mon.append({"time": _e11m_utc(at), "t_s": round(ts, 1), "vm_available_bytes": int(21e9 - ts),
                    "vm_total_bytes": ram, "gpu_used_mib": json.dumps(used), "gpu_total_mib": "[15360, 15360]",
                    "error": ""})
        if ts >= span:
            break
        ts = min(ts + 30.4, span)
    _e11m_write_csv(os.path.join(g, f"gn_e11_monitor_{S}.csv"), mon)
    return g


def _e11m_e7(tmp_path):
    """A one-file stand-in for E7's committed rows with E7's checks_ok convention."""
    d = tmp_path / "e7" / "S1" / "gn7"
    d.mkdir(parents=True)
    _e11m_write_csv(str(d / "gn5_results_room.csv"), [
        {"config": "uncompressed", "status": "ok", "checks_ok": "", "arm": ""},
        {"config": "p0_c3dgs", "status": "ok", "checks_ok": "True", "arm": ""},
        {"config": "p0_ogc_gram_ft_g", "status": "ok", "checks_ok": "", "arm": "G"}])
    return str(tmp_path / "e7")


def test_e11_mechanics_clean_s1_c11_fallback_deferrals_and_cutoff(tmp_path):
    """bench/gn/e11_mechanics.py on a synthetic S1 as the job and the notebook write it: one queue on GPU 0 because the
    VM's RAM is 160 KiB below NOTE1_SESSION_RAM (C11's fallback, item h), four scenes done, kitchen's j0_p0_o1 deferred
    by the guard (23 f's HIGH_S exactly, more than the time left) and o2 behind it, room and drjohnson skipped by the
    9.5 h cutoff after kitchen's job freed the queue: no check fails; 37 files, 13 call logs; the E7 convention read
    from the committed E7 rows; no PSNR value anywhere in the output (no analysis value); the CLI writes outside the
    bundle only; the file says it is frozen and how it was written."""
    import e11_mechanics as mm

    root = str(tmp_path / "b")
    g = _e11m_bundle(root)
    before = sorted(os.listdir(g))
    r = mm.run(root, "S1")
    assert r["fails"] == [] and r["ok"], r["fails"]
    it = r["items"]
    assert it["d"]["facts"]["files"] == 37 and len(it["d"]["facts"]["call_logs"]) == 13
    h = it["h"]["facts"]
    assert h["c11_sequential"] and h["ram_below_threshold_by"] == 163840 and "C11's fallback" in h["verdict"]
    assert h["gpu_carried_work"] == [True, False] and h["overlapping_scenes"] == []
    assert h["start_order"] == ["bonsai", "counter", "truck", "playroom", "kitchen"]
    c = it["c"]["facts"]
    assert [(d["scene"], d["process"]) for d in c["deferred_for_a_later_session"]] == [
        ("kitchen", "j0_p0_o1"), ("kitchen", "j0_p0_o2")]
    assert c["e11_mechanics_accepted_as_deferred"] == ["kitchen j0_p0_o1: not settled (session S1)",
                                                       "kitchen j0_p0_o2: not settled (session S1)"]
    cut = {(s, w): v for s, w, v, _ in c["cutoff_9_5h"]}
    assert cut[("room", "skipped")] == cut[("drjohnson", "skipped")] == cut[("kitchen", "started")] == "honoured"
    ko1 = c["processes"]["kitchen"]["processes"]["j0_p0_o1"]
    assert ko1["deferred"]["high_s"] == 4908.0 and round(ko1["deferred"]["left_s"]) == 2422
    assert round(ko1["deferred_at_h"], 3) == round((mm.DEADLINE_S - mm.RESERVE_S - ko1["deferred"]["left_s"]) / 3600, 3)
    assert all(not e["alarm"] for e in it["e"]["facts"]["per_scene"].values())
    assert it["i"]["facts"]["e7_files"] >= 56 and set(it["i"]["facts"]["e7"]) == {"uncompressed", "fine-tuned",
                                                                                   "unfine-tuned"}
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        mm.main([root, "--session", "S1", "--out", os.path.join(root, "S1", "x")])
    assert mm.main([root, "--session", "S1", "--out", str(out)]) == 0
    text = (out / "e11_mechanics_S1.json").read_text(encoding="utf-8") + (out / "e11_mechanics_S1.txt").read_text(
        encoding="utf-8")
    for s in mm.SCENES:
        for row in mm.ROWS:
            for v in range(3):
                assert repr(_e11m_psnr(s, row, v)) not in text and f"{_e11m_psnr(s, row, v):.4f}" not in text
    assert "not mechanized" in text and "C11's fallback" in text
    assert "**FROZEN**" in mm.__doc__ and "had not opened it" in mm.__doc__ and "lane" in mm.__doc__
    assert sorted(os.listdir(g)) == before  # nothing written into the bundle


def test_e11_mechanics_flags_each_fault(tmp_path):
    """Each planted fault in the synthetic S1 fails its item's check (and nothing passes silently): the pin, the wheel
    key, the GPU; the chain at derived, a tree that does not verify; a guard deferral not at HIGH_S, an attempt started
    with its high estimate over the time left, a C3DGS run after 10.5 h, a job skipped before 9.5 h; a missing or
    wrong-seeded call log, an extra .py file, an OGC marker, an e-mail address; a config twice, an *_own row; every row
    identical across the processes (the alarm); a reserved peak over 15 GB; the VM below 2 GB; one GPU used with the
    RAM not below the threshold; checks_ok on a fine-tuned row; arm G's frozen values moved; a time base off by hours; a
    skipped job with an exit code. Failed samples and a gap are reported, not failed (note 1 g)."""
    import shutil

    import e11
    import e11_mechanics as mm

    base = str(tmp_path / "base")
    _e11m_bundle(base)
    e7 = _e11m_e7(tmp_path)
    D = _E11M_T0 + mm.DEADLINE_S
    R = mm.RESERVE_S

    def jedit(g, name, fn):
        p = os.path.join(g, name)
        d = json.load(open(p))
        fn(d)
        json.dump(d, open(p, "w"))

    def redit(g, name, fn):
        p = os.path.join(g, name)
        rows = e11._read_csv(p)
        out = fn(rows)  # edits rows in place, or returns the new list of rows
        _e11m_write_csv(p, out if isinstance(out, list) and out and isinstance(out[0], dict) else rows)

    def step_at(scene, step, t):
        return lambda g: jedit(g, f"gn5_meta_{scene}.json", lambda m: [
            s.update(timestamp=_e11m_utc(t)) for s in m["steps"] if s["name"] == step])

    def same_rows(rows):
        for r in rows:
            if r["config"] != "uncompressed":
                r["PSNR_ii"] = repr(_e11m_psnr("truck", r["row"], 0))

    def low_ram(rows):
        rows[5]["vm_available_bytes"] = "1500000000"

    def shift(rows):
        for r in rows:
            r["time"] = _e11m_utc(mm._utc(r["time"]) + 6 * 3600)

    faults = [
        ("a: gn5_env_S1.json: gsplat commit", lambda g: jedit(g, "gn5_env_S1.json",
                                                             lambda d: d.update(gsplat_commit="0" * 40))),
        ("a: wheel key", lambda g: jedit(g, "gn5_env_S1.json", lambda d: d.update(wheel_key="x"))),
        ("a: GPU", lambda g: jedit(g, "gn5_env_S1.json", lambda d: d["gpu"].update(count=1))),
        ("b: the chain uses derived", lambda g: jedit(g, "gn5_ogc_preflight.json", lambda d: d.update(first_ok="derived"))),
        ("b: the chain's source url verified", lambda g: jedit(g, "gn5_ogc_preflight.json", lambda d: d["lines"].__setitem__(
            0, d["lines"][0].replace(mm.OGC_TREE, "0" * 40)))),
        ("c: kitchen j0_p0_o1: the guard deferred it", lambda g: jedit(g, "gn5_meta_kitchen.json", lambda m: m[
            "processes"]["j0_p0_o1"]["deferred"].update(high_s=4000.0, reason="deadline guard (Note 4 a): high estimate "
                                                                              "4,000 s > 2,422 s left"))),
        ("the guard at its start", step_at("bonsai", "c3dgs_j0_p0_o2_a0", D - R - 1000.0)),
        ("C3DGS started at", step_at("bonsai", "c3dgs_j0_p0_o2_a0", D - R + 600.0)),
        ("9.5 h cutoff: room skipped", lambda g: jedit(g, "timings_S1.json", lambda d: d.update(gn_e11_kitchen_h0_s=3000.0))),
        ("d: no expected file missing", lambda g: os.remove(os.path.join(g, e11.call_log_name("bonsai", "j0_p0_o1", 0)))),
        ("bench/gn/e11.py mechanics: counter j0_p0_o2 attempt 0: the seed record fails",
         lambda g: jedit(g, e11.call_log_name("counter", "j0_p0_o2", 0), lambda d: d["calls"][0].update(seed=9))),
        ("CSV and JSON only", lambda g: open(os.path.join(g, "gn_e11_x.py"), "w").write("print(1)\n")),
        ("no OGC marker", lambda g: jedit(g, "gn5_summary_S1.json", lambda d: d.update(note="def gram_kmeans(X):"))),
        ("no e-mail address", lambda g: jedit(g, "gn5_summary_S1.json", lambda d: d.update(note="a@b.example.org"))),
        ("c: bonsai: no config twice", lambda g: redit(g, "gn5_results_bonsai.csv", lambda rr: rr + [dict(rr[1])])),
        ("c: bonsai: no *_own row", lambda g: redit(g, "gn5_results_bonsai.csv", lambda rr: rr + [
            {**rr[1], "config": "p0_o0_c3dgs_own"}])),
        ("e: truck: not every row identical", lambda g: redit(g, "gn5_results_truck.csv", same_rows)),
        ("f: bonsai j0_p0_o0_a0: the C3DGS process's reserved peak", lambda g: jedit(g, "gn5_meta_bonsai.json", lambda m: m[
            "runs"]["j0_p0_o0_a0"]["wrapper"].update(max_memory_reserved=15.2e9))),
        ("g: the VM's available RAM never below 2 GB", lambda g: redit(g, "gn_e11_monitor_S1.csv", low_ram)),
        ("h: the lanes: NOT AS PLANNED", lambda g: redit(g, "gn_e11_monitor_S1.csv", lambda rr: [
            r.update(vm_total_bytes=str(mm.note1_threshold("S1"))) for r in rr])),
        ("i: E11's ok rows follow it", lambda g: redit(g, "gn5_results_room.csv" if os.path.exists(
            os.path.join(g, "gn5_results_room.csv")) else "gn5_results_playroom.csv", lambda rr: [
            r.update(checks_ok="True") for r in rr if r["row"] == "c3dgs_ft"])),
        ("arm G's frozen values moved", lambda g: redit(g, "gn5_results_counter.csv", lambda rr: [
            r.update(e7_record=json.dumps({"e7": {"arm": "G"}, "frozen_changed": {"grid": 1}}))
            for r in rr if r["row"] == "ogc_gram_ft_g"])),
        ("c: the time base", lambda g: redit(g, "gn_e11_monitor_S1.csv", shift)),
        ("c: room: skipped by the start cutoff, never started", lambda g: jedit(
            g, "gn_e11_room_h0_log_tail.json", lambda d: d.update(exit_code=0))),
    ]
    for want, plant in faults:
        root = str(tmp_path / "f")
        shutil.rmtree(root, ignore_errors=True)
        shutil.copytree(base, root)
        plant(os.path.join(root, "S1", "gn11"))
        r = mm.run(root, "S1", e7_root=e7)
        assert any(want in f for f in r["fails"]), (want, r["fails"])
    # reported, not failed: failed samples and a gap (note 1 g)
    root = str(tmp_path / "n")
    shutil.copytree(base, root)
    redit(os.path.join(root, "S1", "gn11"), "gn_e11_monitor_S1.csv", lambda rr: [
        r.update(error="gpu: nvidia-smi exit 9", gpu_used_mib="", gpu_total_mib="") for r in rr[3:5]] and (
        rr[:7] + rr[9:]))
    r = mm.run(root, "S1", e7_root=e7)
    assert r["fails"] == [] and any("2 failed samples" in n for n in r["notes"]) and any("gaps" in n for n in r["notes"])


def test_e11_mechanics_lane_overlap_uses_each_jobs_recorded_end(tmp_path):
    """Amendment 23 note 4 (item h's fix): a job runs from its recorded start to its own last step's end, and two jobs
    overlap only above a 60 s floor. S1 as it ran: back-to-back jobs at S1's run times, each recording its start 2.00
    to 2.80 s after its launch (S1's lags); start plus the notebook's run time, the old end, makes at least one pair
    overlap by under a second (the defect, reproduced), while item h finds no overlap, C11 explains the series and no
    check fails. A job's recorded end 30 s into the next job's recorded start stays under the floor; 300 s is an
    overlap, and the series is no longer explained. Two lanes truly concurrent for hours overlap, as planned."""
    import e11_mechanics as mm

    e7 = _e11m_e7(tmp_path)
    lags = {"bonsai": 2.0, "counter": 2.8, "truck": 2.61, "playroom": 2.47, "kitchen": 2.31}
    runs = {"bonsai": 8475.195, "counter": 8955.196, "truck": 6240.139, "playroom": 7485.158, "kitchen": 3840.089}
    q = [[(s, runs[s], ("done", "guard", "behind") if s == "kitchen" else ("done",) * 3) for s in lags]]
    root = str(tmp_path / "b")
    g = _e11m_bundle(root, queues=q, lag=lags.get, setup=(26.4253, 3.0497, 130.5755, 226.8199))
    starts = {s: mm._utc(json.load(open(os.path.join(g, f"gn5_meta_{s}.json")))["sessions"][0]["started"]) for s in lags}
    order = list(lags)
    assert any(starts[a] + runs[a] > starts[b] for a, b in zip(order, order[1:]))  # the old end overlaps: the defect

    def key(a, b):
        return " ".join(sorted((a, b), key=mm.SCENES.index))

    r = mm.run(root, "S1", e7_root=e7)
    h = r["items"]["h"]["facts"]
    assert r["fails"] == [], r["fails"]
    assert h["overlapping_scenes"] == [] and "C11's fallback" in h["verdict"] and h["overlap_floor_s"] == 60.0
    # a gap between each pair (the facts list the intersections within the floor; a gap over 60 s is not listed)
    assert all(h["intersections_s"].get(key(a, b), -1.0) < 0 for a, b in zip(order, order[1:]))

    def stretch(extra):  # bonsai's last step ends ``extra`` seconds after counter's recorded start
        p = os.path.join(g, "gn5_meta_bonsai.json")
        m = json.load(open(p))
        last = max((s for s in m["steps"] if s.get("timestamp")),
                   key=lambda s: mm._utc(s["timestamp"]) + s.get("time_s", 0.0))
        last["time_s"] = starts["counter"] + extra - mm._utc(last["timestamp"])
        json.dump(m, open(p, "w"))
        return mm.run(root, "S1", e7_root=e7)

    r30 = stretch(30.0)
    h30 = r30["items"]["h"]["facts"]
    assert r30["fails"] == [] and h30["overlapping_scenes"] == []
    assert abs(h30["intersections_s"]["bonsai counter"] - 30.0) < 1e-6
    r300 = stretch(300.0)
    assert r300["items"]["h"]["facts"]["overlapping_scenes"] == [("bonsai", "counter")]
    assert any(f.startswith("h: the lanes: NOT AS PLANNED") for f in r300["fails"]), r300["fails"]
    root2 = str(tmp_path / "par")
    lanes = [[(s, 6000.0, ("done",) * 3) for s in ("bonsai", "counter", "truck", "playroom")],
             [(s, 6000.0, ("done",) * 3) for s in ("kitchen", "room", "drjohnson")]]
    _e11m_bundle(root2, queues=lanes, skipped=(), ram=mm.note1_threshold("S1"))
    rp = mm.run(root2, "S1", e7_root=e7)
    hp = rp["items"]["h"]["facts"]
    assert rp["fails"] == [] and hp["verdict"].startswith("as planned")
    assert ("bonsai", "kitchen") in hp["overlapping_scenes"] and hp["intersections_s"]["bonsai kitchen"] > 3600


def test_e11_mechanics_two_lanes_as_planned_and_s2_carry_over(tmp_path):
    """Two lanes in parallel, as kaggle/e11_sessions.json plans S1 (the VM's RAM at the threshold): both GPUs carry
    work and scenes overlap, no check fails. S2 (one lane): kitchen carried with its S1 process and call log unchanged and
    its two deferred processes run, room and drjohnson started for the first time (note 4), S1's other scenes restored
    unchanged: no check fails, and the S2 checks see S1's committed copy; a changed S1 row or call log in S2's copy
    fails them."""
    import shutil

    import e11
    import e11_mechanics as mm

    e7 = _e11m_e7(tmp_path)
    root = str(tmp_path / "par")
    lanes = [[(s, 6000.0, ("done",) * 3) for s in ("bonsai", "counter", "truck", "playroom")],
             [(s, 6000.0, ("done",) * 3) for s in ("kitchen", "room", "drjohnson")]]
    _e11m_bundle(root, queues=lanes, skipped=(), ram=mm.note1_threshold("S1"))
    r = mm.run(root, "S1", e7_root=e7)
    assert r["fails"] == [], r["fails"]
    h = r["items"]["h"]["facts"]
    assert h["verdict"].startswith("as planned") and h["gpu_carried_work"] == [True, True] and h["overlapping_scenes"]
    root = str(tmp_path / "s2")
    _e11m_bundle(root)
    _e11m_bundle(root, "S2", queues=[[("kitchen", 5000.0, ("prev", "done", "done")), ("room", 7000.0, ("done",) * 3),
                                      ("drjohnson", 7000.0, ("done",) * 3)]], skipped=(), prev="S1",
                 T0=_E11M_T0 + 86400)
    r = mm.run(root, "S2", e7_root=e7)
    assert r["fails"] == [], r["fails"]
    assert r["items"]["s2"]["facts"]["earlier_copies"] == ["S1"]
    assert r["items"]["h"]["facts"]["verdict"].startswith("as planned: one lane")
    assert r["items"]["d"]["facts"]["files"] == 45 and r["items"]["c"]["facts"]["deferred_for_a_later_session"] == []
    g2 = os.path.join(root, "S2", "gn11")
    keep = str(tmp_path / "keep")
    shutil.copytree(g2, keep)
    rows = e11._read_csv(os.path.join(g2, "gn5_results_kitchen.csv"))
    next(x for x in rows if x["config"] == "p0_o0_c3dgs")["PSNR_ii"] = "1.0"
    _e11m_write_csv(os.path.join(g2, "gn5_results_kitchen.csv"), rows)
    assert any(f.startswith("s2: bench/gn/e11.py load") for f in mm.run(root, "S2", e7_root=e7)["fails"])
    shutil.rmtree(g2)
    shutil.copytree(keep, g2)
    log = os.path.join(g2, e11.call_log_name("kitchen", "j0_p0_o0", 0))
    open(log, "a").write(" ")
    assert any("byte for byte" in f for f in mm.run(root, "S2", e7_root=e7)["fails"])


def test_paper_tex_signs_rule_6(tmp_path):
    """paper/tex/check_tex.py rule 6 (signs, as check_claims_numbers reads CLAIMS): $-x$, \\textminus, {-} and a Unicode
    minus are negative, +x is positive, and an en-dash range, a hyphen, a binary minus after a brace, +-, \\pm and \\mp
    are not signs. A number matches only a source number of a compatible sign: an unsigned one, like one written with
    +, only a non-negative one (from 2026-12-12; MAGNITUDE entries: their pins). The committed paper passes;
    planted flips fail as sign mismatches naming both values: Section 5.3's -0.0201 written +0.0201 or unsigned, and
    Section 5.4's +0.000612 written -0.000612; -0.0201 written with \\textminus or a Unicode minus passes."""
    import importlib.util
    import shutil

    repo = os.path.dirname(os.path.dirname(HERE))
    tex = os.path.join(repo, "paper", "tex")
    if not os.path.isfile(os.path.join(tex, "check_tex.py")):
        pytest.skip("paper/tex/ not present")
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(tex, "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    sn = ct.signed_numbers
    assert sn("$-0.0201$") == [("-", "0.0201")] and sn("$+0.000612$") == [("+", "0.000612")]
    assert sn("$[-0.0332, -0.00694]$") == [("-", "0.0332"), ("-", "0.00694")] and sn("(+0.01)") == [("+", "0.01")]
    assert sn("2.75--3.86") == [("", "2.75"), ("", "3.86")] and sn("2.75-3.86") == [("", "2.75"), ("", "3.86")]
    assert sn("$\\pm 0.07$") == sn("$\\pm0.07$") == sn("+-0.07") == sn("$\\mp 0.07$") == [("", "0.07")]
    assert sn("\\textminus 0.02") == sn("\\textminus{}0.02") == sn("${-}0.02$") == sn("−0.02") == [("-", "0.02")]
    assert sn("${+}0.3$") == [("+", "0.3")] and sn("Llama-2") == [("", "2")] and sn("$j = -1$") == [("-", "1")]
    assert sn("$x_{1}-1.5$") == [("", "1"), ("", "1.5")]
    assert ct.compatible("-", {"-"}) and not ct.compatible("-", {"", "+"}) and ct.compatible("+", {""})
    assert not ct.compatible("+", {"-"}) and not ct.compatible("", {"-"}) and not ct.compatible("", set())
    assert ct.compatible("", {"-"}, magnitude=True) and not ct.compatible("+", {"-"}, magnitude=True)
    assert ct.run()["fails"] == []
    for name in os.listdir(tex):
        if name.endswith(".tex"):
            shutil.copy(os.path.join(tex, name), tmp_path / name)
    for fn, old, new, want in (
            ("sec5_3_e7results.tex", "$\\bar\\Delta = -0.0201$", "$\\bar\\Delta = +0.0201$",
             "sec5_3_e7results.tex:8: sign mismatch: the paper writes +0.0201, its cited sources s26, H1 hold -0.020086807"),
            ("sec5_4_perceptual.tex", "$+0.000612$", "$-0.000612$",
             "sec5_4_perceptual.tex:22: sign mismatch: the paper writes -0.000612, its cited sources s27, H15 hold "
             "+0.000612"),
            ("sec5_3_e7results.tex", "$\\bar\\Delta = -0.0201$", "$\\bar\\Delta = \\textminus 0.0201$", None),
            ("sec5_3_e7results.tex", "$\\bar\\Delta = -0.0201$", "$\\bar\\Delta = −0.0201$", None),
            ("sec5_3_e7results.tex", "$\\bar\\Delta = -0.0201$", "$\\bar\\Delta = 0.0201$",
             "sec5_3_e7results.tex:8: sign mismatch: the paper writes 0.0201 unsigned, which matches only a non-negative "
             "source number (rule 6), and its cited sources s26, H1 hold -0.020086807")):
        src = (tmp_path / fn).read_text(encoding="utf-8")
        assert src.count(old) == 1, (fn, old)
        (tmp_path / fn).write_text(src.replace(old, new), encoding="utf-8")
        assert ct.run(str(tmp_path))["fails"] == ([want] if want else []), (fn, new)
        (tmp_path / fn).write_text(src, encoding="utf-8")


def test_paper_tex_rule_6_claims_sign_semantics(tmp_path, monkeypatch):
    """paper/tex/check_tex.py rule 6 as FINDINGS' process notes of 2026-12-12 and 2026-12-13 declare it: the CLAIMS
    number test's sign rule (bench/gn/check_claims_numbers.py's matches, imported unchanged) and per-occurrence
    MAGNITUDE entries pinned to a FINDINGS section, on hand-made FINDINGS, CLAIMS and tex files. Each case with its
    verdict:
    (a) an unsigned number against only a negative source: FAIL (a sign mismatch);
    (b) against a non-negative source: PASS; (c) against sources of both signs: PASS;
    (d) the one minus spelling the paper uses, an ASCII minus in math ($-x$, right after $ and after another math
        token; no \\(-x\\), U+2212, \\textminus or {-} occurs in it), as CLAIMS reads it: PASS against a negative
        source, FAIL against a non-negative one;
    (e) a range a--b and a<en dash>b: both ends parsed unsigned (PASS against non-negative sources);
    pinned entries (a valid entry decides its occurrence before the strict match; an invalid one fails as stale, and
    its occurrence also goes through the strict match):
    (pin a) a valid entry: PASS, one allowlist hit;
    (pin b) a coincidental +x added to the pinned section: still PASS on the entry, nothing "not needed";
    (pin c) the pinned anchor gone from the section: FAIL;
    (pin d) the pinned value made positive or changed in the section, or written positive in the entry: FAIL;
    (pin e) the sign word removed: FAIL; (pin f) an entry matching two occurrences: FAIL;
    (pin g) the number edited in the tex: FAIL; (pin h) the entry's anchor gone from the tex, so that it matches no
        occurrence: FAIL;
    (pin i) the anchor duplicated outside the pinned section: PASS (unique within it);
    (pin j) the anchor duplicated inside the pinned section: FAIL;
    (pin k) the pinned magnitude absent from the anchor's line: FAIL;
    (pin l) the pinned section not among the sections the tex line cites: FAIL;
    (i) the same number in another sentence, with no entry of its own: FAIL (per occurrence, not per value);
    (j) zero: the same verdicts as check_claims_numbers on the same numbers and sources.
    Also: compatible() gives CLAIMS's verdict for every paper sign and set of source signs, and the committed paper
    passes with each of its two MAGNITUDE entries, pinned to s22 e, hit once."""
    import importlib.util
    import itertools

    import check_claims_numbers as cn

    repo = os.path.dirname(os.path.dirname(HERE))
    spec = importlib.util.spec_from_file_location("check_tex", os.path.join(repo, "paper", "tex", "check_tex.py"))
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    res = ct.run()  # the committed paper
    assert res["fails"] == [] and res["n_magnitude"] == len(ct.MAGNITUDE) == 2, (res["fails"], res["n_magnitude"])
    assert all(k[0] == "sec4_dissection.tex" and k[1] == "shrank by" and e["sign_word"] == "shrank" and e["line"] == 66
               and e["pin"] == {"file": "kaggle/FINDINGS.md", "section": 22, "anchor": "**The `.npz`:** `ogc_gram`",
                                "value": "-" + k[2]}
               for k, e in ct.MAGNITUDE.items())
    sec_text = ct.sources()[1]  # each pin holds on the committed FINDINGS, for line 66's citation of s22
    assert all(ct.pin_problem(e["pin"], k[2], sec_text, [22]) is None for k, e in ct.MAGNITUDE.items())
    for sg, mag in itertools.product(("", "+", "-"), (False, True)):  # the sign rule is CLAIMS's own
        for n in range(4):
            for signs in itertools.combinations(("", "+", "-"), n):
                assert ct.compatible(sg, set(signs), mag) == cn.matches(sg, "2.5", [(s, "2.5") for s in signs], mag)
    claims, findings = tmp_path / "CLAIMS.md", tmp_path / "FINDINGS.md"
    claims.write_text("| H1 | -1.234 |\n| H2 | 2.345 |\n| H3 | -3.456 and 3.456 |\n| H4 | -4.5678 and -5.6789 |\n"
                      "| H5 | 2.75 and 3.86 |\n| H8 | 1.234 |\n| H9 | no number |\n", encoding="utf-8")
    findings.write_text("## 22. x\nnothing\n", encoding="utf-8")
    monkeypatch.setattr(ct, "CLAIMS", str(claims))
    monkeypatch.setattr(ct, "FINDINGS", str(findings))
    tex = tmp_path / "tex"
    tex.mkdir()

    def run(*lines, entries=None):
        monkeypatch.setattr(ct, "MAGNITUDE", entries or {})
        (tex / "a.tex").write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
        return ct.run(str(tex))

    mismatch = ("a.tex:{}: sign mismatch: the paper writes {} unsigned, which matches only a non-negative source number "
                "(rule 6), and its cited sources {} hold {}")
    # (a) FAIL; (b) PASS; (c) PASS
    assert run("It moved by 1.234 units. % H1")["fails"] == [mismatch.format(1, "1.234", "H1", "-1.234")]
    assert run("It moved by 2.345 units. % H2")["fails"] == []
    assert run("It moved by 3.456 units. % H3")["fails"] == []
    # (d) the paper's minus, $-x$, in its two places: PASS against a negative source, FAIL against a non-negative one,
    # as CLAIMS's matches decides the same numbers
    assert ct.signed_numbers("$-4.5678$") == [("-", "4.5678")]
    assert ct.signed_numbers("$\\bar\\Delta = -4.5678$ in $[-4.5678, -5.6789]$") == [
        ("-", "4.5678"), ("-", "4.5678"), ("-", "5.6789")]
    assert run("A change of $-4.5678$. % H4",
               "A change of $\\bar\\Delta = -4.5678$ in $[-4.5678, -5.6789]$. % H4")["fails"] == []
    assert run("A change of $-2.345$. % H2")["fails"] == [
        "a.tex:1: sign mismatch: the paper writes -2.345, its cited sources H2 hold 2.345"]
    assert cn.matches("-", "4.5678", [("-", "4.5678")]) and not cn.matches("-", "2.345", [("", "2.345")])
    # (e) both ends of a range unsigned, with -- and with an en dash: PASS
    assert ct.signed_numbers("2.75--3.86") == ct.signed_numbers("2.75–3.86") == [("", "2.75"), ("", "3.86")]
    assert run("From 2.75--3.86. % H5", "From 2.75–3.86. % H5")["fails"] == []
    # pinned entries, on a hand-made FINDINGS whose section 22 prints the pinned value on its anchor's line
    pin = {"file": "kaggle/FINDINGS.md", "section": 22, "anchor": "**Its size:**", "value": "-1.234"}
    key = ("a.tex", "its size", "1.234")
    entry = {key: {"sign_word": "shrank", "line": 1, "pin": pin, "why": "the fixture's"}}
    base = "## 21. w\nnothing\n## 22. x\n- **Its size:** `a` -1.234% to -0.5%.\nmore of section 22\n## 23. y\nnothing\n"
    ok = "Then its size shrank by 1.234 units. % s22; H1"
    stale = "MAGNITUDE entry (a.tex, 'its size', 1.234) (line 1): stale: "
    mis = mismatch.format(1, "1.234", "s22, H1", "-1.234")

    def pinned(findings_text, *lines, entries=entry):
        findings.write_text(findings_text, encoding="utf-8")
        return run(*lines, entries=entries)

    # (pin a) a valid entry: PASS, one allowlist hit
    r = pinned(base, ok)
    assert r["fails"] == [] and r["n_magnitude"] == 1, r["fails"]
    # (pin b) a coincidental +1.234 added to the pinned section (the strict match alone would pass): PASS on the entry
    r = pinned(base.replace("more of section 22\n", "more of section 22, and an unrelated +1.234\n"), ok)
    assert r["fails"] == [] and r["n_magnitude"] == 1, r["fails"]
    # (pin c) the pinned anchor gone from the section: FAIL, the entry and the occurrence
    r = pinned(base.replace("**Its size:**", "**Its weight:**"), ok)
    assert r["n_magnitude"] == 0 and r["fails"] == [
        mis, stale + "its pinned anchor '**Its size:**' occurs 0 times in section 22, not once"]
    # (pin d) the pinned value made positive, or changed, in the section; or written positive in the entry: FAIL
    r = pinned(base.replace("-1.234%", "+1.234%"), ok)
    assert r["fails"] == [stale + "its pinned magnitude 1.234 is not negative at every occurrence on its anchor's line "
                                  "in section 22"]
    r = pinned(base.replace("-1.234%", "-1.235%"), ok)
    assert r["fails"] == [mis, stale + "its pinned magnitude 1.234 is not on its anchor's line in section 22"]
    r = pinned(base, ok, entries={key: {**entry[key], "pin": {**pin, "value": "1.234"}}})
    assert r["fails"] == [mis, stale + "its pinned value '1.234' is not written negative"]
    # (pin e) the sign word removed: FAIL, the entry and the occurrence
    r = pinned(base, "Then its size moved by 1.234 units. % s22; H1")
    assert r["n_magnitude"] == 0 and r["fails"] == [mis, stale + "its sign word 'shrank' is absent from its sentence"]
    # (pin f) an entry matching two occurrences: FAIL, the entry and both occurrences
    r = pinned(base, "Then its size shrank by 1.234 units, then by 1.234 again. % s22; H1")
    assert r["fails"] == [mis, mis, stale + "it names 2 occurrences (lines 1, 1), not one"]
    # (pin g) the number edited in the tex: FAIL, the new number and the entry, which matches no occurrence
    r = pinned(base, "Then its size shrank by 1.235 units. % s22; H1")
    assert r["fails"] == ["a.tex:1: 1.235 is not in its cited sources s22, H1",
                          stale + "its number 1.234 is missing from its anchor's sentence (written unsigned)"]
    # (pin h) the entry's anchor gone from the tex, so that it matches no occurrence: FAIL
    r = pinned(base, "Then its weight shrank by 1.234 units. % s22; H1")
    assert r["fails"] == [mis, stale + "its anchor 'its size' is missing from a.tex"]
    # (pin i) the anchor duplicated outside the pinned section (sections 21 and 23): PASS, unique within section 22
    r = pinned(base.replace("## 21. w\nnothing\n", "## 21. w\n- **Its size:** -9.9%\n").replace(
        "## 23. y\nnothing\n", "## 23. y\n- **Its size:** -1.234%\n"), ok)
    assert r["fails"] == [] and r["n_magnitude"] == 1, r["fails"]
    # (pin j) the anchor duplicated inside the pinned section: FAIL
    r = pinned(base.replace("more of section 22\n", "- **Its size:** again\n"), ok)
    assert r["fails"] == [mis, stale + "its pinned anchor '**Its size:**' occurs 2 times in section 22, not once"]
    # (pin k) the pinned magnitude absent from the anchor's line (moved to the next line): FAIL
    r = pinned(base.replace("- **Its size:** `a` -1.234% to -0.5%.\n", "- **Its size:** `a` fell\n  by -1.234%.\n"), ok)
    assert r["fails"] == [mis, stale + "its pinned magnitude 1.234 is not on its anchor's line in section 22"]
    # (pin l) the pinned section not among the sections the tex line cites: FAIL
    r = pinned(base, "Then its size shrank by 1.234 units. % H1")
    assert r["fails"] == [mismatch.format(1, "1.234", "H1", "-1.234"),
                          stale + "its pinned section 22 is not among the sections its line cites"]
    # (i) the same number in another sentence, with no entry of its own: FAIL there; the entry's own occurrence a hit
    r = pinned(base, ok, "Another 1.234 shrank too. % s22; H1")
    assert r["n_magnitude"] == 1 and r["fails"] == [mismatch.format(2, "1.234", "s22, H1", "-1.234")]
    # (j) zero: check_tex's verdict is check_claims_numbers' on the same number and source
    for sg, src, want in (("", "0.000", True), ("", "-0.000", False), ("-", "-0.000", True), ("-", "0.000", False),
                          ("+", "0.000", True), ("+", "-0.000", False)):
        findings.write_text(f"## 22. x\nvalue {src} here\n", encoding="utf-8")
        tex_ok = run(f"A change of ${sg}0.000$. % s22; H9")["fails"] == []
        claims_ok = cn.run(claims_text=f"## (H) x\n| H9 | a change of {sg}0.000 (s22) |\n",
                           findings_text=f"## 22. x\nvalue {src} here\n", prereg_text="")["fails"] == []
        assert tex_ok == claims_ok == want, (sg, src, tex_ok, claims_ok)
