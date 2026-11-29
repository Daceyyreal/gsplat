"""E10's R40 (kaggle/PREREG_GN.md Amendment 22 c, f, g): the Schur-complement diagnostic of per-splat compensation, on
the harness's training views only.

Per colour-quantized splat i, over the training views:

- H_cc = I_3 (x) M_i, M this project's 16 x 16 metric (``bench/gn/gn_metric.py``'s full-train-view pass, its cache);
- H_cg (48 x d) and H_gg (d x d): Hutchinson estimates from ``PROBES`` = 64 Rademacher probes per view on a render with
  the model's real colours (``gn_metric.gsplat_render`` with ``sh_degree``), one backward per probe; the free attributes
  in C3DGS's stored space: d alpha (the activated opacity), d u (the log scaling factor: the sum of the three log-scale
  gradients, since log s_k = u + log of the normalized scale), and, for the secondary set, the three position
  coordinates (d = 2 or 5; the primary blocks are the first two rows and columns of the d = 5 blocks). Probes 1-32 and
  33-64 are kept apart (the split-half reading); each half is a mean over its probes, summed over views;
- e_i = x_i - Q(C)[L_i], C3DGS's own j = 0, seed 0 codebook through its int8 colour grid, in the x48 layout (coefficient
  major: k * 3 + c, as C3DGS flattens ``get_features`` and as gsplat's ``[n, 16, 3]`` colours flatten);
- the ridge lambda_i = (tr H_gg,i / d) x max(1e-3, 1 / sqrt(64 n_vis,i)) (primary), or (tr H_gg,i / d) x c for the
  fixed readings c = 1e-3 and 1e-2, plus 1e-20;
- S_i = H_cc - H_cg (H_gg + lambda I)^-1 H_gc; quad_i = e^T H_cg (H_gg + lambda I)^-1 H_gc e; delta_r = -(H_gg +
  lambda I)^-1 H_gc e;
- rho_e = sum e^T S e / sum e^T H_cc e; rho_tr = sum tr S / sum tr H_cc; f = 1 - rho_e; Delta = sum quad;
  g = 10 log10(SSE_c / (SSE_c - Delta)), SSE_c the C3DGS row's training-view squared error (the uncompressed model with
  the row's int8 colours substituted for the colour-quantized splats; Delta and SSE_c in the same pixel-channel units);
- the share of splats whose |delta alpha| or |delta u| exceeds half its int8 step (the recorded quantizer scales).

Report only, for the smoke check (no reading uses them): the probe pass's gradient norms per attribute (RMS over
probe-views of the gradient's norm over all splats and over the colour-quantized rows; counts of absent gradients) and
``blocks_check`` (the primary blocks finite, H_gg's opacity and u diagonal sums, splats with zero trace).

``TrainingOnly`` is the scoped guard: inside it, every listed test-view accessor raises ``Forbidden``. No parameter of
the model changes (its SHA-1 before and after the pass is recorded by the job).
"""

import hashlib
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

PROBES = 64
HALF = PROBES // 2
RIDGE_FLOOR = 1e-3
FIXED_RIDGES = (1e-3, 1e-2)
D_PRIMARY = 2  # (alpha, u)
D_XYZ = 5  # (alpha, u, x, y, z)
GRAD_NAMES = ("colour", "opacity", "log_scaling_factor_u")  # the probe pass's gradient-norm record (report only)


class Forbidden(RuntimeError):
    pass


class _Raiser:
    """Stands in for a test-view accessor: any use raises."""

    def __init__(self, what: str):
        object.__setattr__(self, "_what", what)

    def _no(self, *a, **k):
        raise Forbidden(f"{object.__getattribute__(self, '_what')} was accessed inside R40's training-view context")

    __call__ = __getitem__ = __iter__ = __len__ = __contains__ = _no

    def __getattr__(self, name):
        self._no()


class TrainingOnly:
    """``with TrainingOnly([(obj, "attr", "label"), ({...}, "key", "label"), ...]):`` replaces each attribute (or dict
    item) by a ``_Raiser`` and restores the originals on exit, also after an exception."""

    def __init__(self, targets: Sequence[Tuple[object, str, str]]):
        self.targets = list(targets)
        self.saved: List = []

    def __enter__(self):
        for obj, name, label in self.targets:
            if isinstance(obj, dict):
                self.saved.append((obj, name, obj.get(name), name in obj))
                obj[name] = _Raiser(label)
            else:
                self.saved.append((obj, name, getattr(obj, name), True))
                setattr(obj, name, _Raiser(label))
        return self

    def __exit__(self, *exc):
        for obj, name, value, present in reversed(self.saved):
            if isinstance(obj, dict):
                if present:
                    obj[name] = value
                else:
                    obj.pop(name, None)
            else:
                setattr(obj, name, value)
        self.saved = []
        return False


# ------------------------------------------------------------------ pure pieces
def unpack16(P: torch.Tensor) -> torch.Tensor:
    """Packed upper triangles ``[n, 136]`` (row-major, as ``gn_metric.pack_outer``) to symmetric ``[n, 16, 16]``."""
    w = P.shape[1]
    d = (math.isqrt(8 * w + 1) - 1) // 2
    assert d * (d + 1) // 2 == w, w
    i, j = torch.triu_indices(d, d)
    S = torch.zeros(P.shape[0], d, d, dtype=P.dtype, device=P.device)
    S[:, i, j] = P
    S[:, j, i] = P
    return S


def colour_quadratic(M_packed: torch.Tensor, e48: torch.Tensor) -> torch.Tensor:
    """Per splat e^T (I_3 (x) M) e = sum over the three channels of e_c^T M e_c, e in the x48 layout ``[n, 48]``."""
    M = unpack16(M_packed.double())
    E = e48.double().reshape(-1, 16, 3)
    return torch.einsum("nkc,nkl,nlc->n", E, M, E)


def colour_trace(M_packed: torch.Tensor) -> torch.Tensor:
    """Per splat tr(I_3 (x) M) = 3 tr M."""
    d = (math.isqrt(8 * M_packed.shape[1] + 1) - 1) // 2
    i, j = torch.triu_indices(d, d)
    return 3.0 * M_packed.double()[:, (i == j).nonzero(as_tuple=True)[0]].sum(1)


def ridge(Hgg: torch.Tensor, n_vis: Optional[torch.Tensor], fixed: Optional[float] = None, probes: int = PROBES,
          floor: float = RIDGE_FLOOR) -> torch.Tensor:
    """lambda_i: (tr H_gg,i / d) x max(floor, 1 / sqrt(probes n_vis,i)) (primary, ``fixed`` None) or x ``fixed``; plus
    1e-20. A splat with n_vis 0 takes the floor."""
    d = Hgg.shape[-1]
    tr = torch.diagonal(Hgg.double(), dim1=-2, dim2=-1).sum(-1).clamp(min=0) / d
    if fixed is not None:
        return tr * fixed + 1e-20
    nv = n_vis.to(Hgg.device).double().clamp(min=0)
    noise = torch.where(nv > 0, 1.0 / torch.sqrt(probes * nv.clamp(min=1)), torch.full_like(nv, floor))
    return tr * torch.maximum(noise, torch.full_like(nv, floor)) + 1e-20


def schur_terms(Hcg: torch.Tensor, Hgg: torch.Tensor, e48: torch.Tensor, lam: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Per splat: quad = v^T A^-1 v with v = H_cg^T e, A = H_gg + lambda I; delta_r = -A^-1 v; trcorr = tr(A^-1 H_cg^T
    H_cg) (the trace of the subtracted block)."""
    Hcg, Hgg, e = Hcg.double(), Hgg.double(), e48.double()
    d = Hgg.shape[-1]
    A = Hgg + lam.double()[:, None, None] * torch.eye(d, dtype=torch.float64, device=Hgg.device)[None]
    v = torch.einsum("nkd,nk->nd", Hcg, e)
    sol = torch.linalg.solve(A, v.unsqueeze(-1)).squeeze(-1)
    quad = (v * sol).sum(-1)
    G = torch.einsum("nkd,nke->nde", Hcg, Hcg)
    trcorr = torch.diagonal(torch.linalg.solve(A, G), dim1=-2, dim2=-1).sum(-1)
    return {"quad": quad, "delta": -sol, "trcorr": trcorr}


def summarize(eHe: torch.Tensor, quad: torch.Tensor, trH: torch.Tensor, trcorr: torch.Tensor) -> Dict:
    se, sq, st, sc = float(eHe.sum()), float(quad.sum()), float(trH.sum()), float(trcorr.sum())
    rho_e = (se - sq) / se if se > 0 else None
    rho_tr = (st - sc) / st if st > 0 else None
    return {"sum_eHe": se, "Delta": sq, "sum_trH": st, "sum_trcorr": sc, "rho_e": rho_e, "rho_tr": rho_tr,
            "f": (1.0 - rho_e) if rho_e is not None else None}


def gain_db(sse_c: float, delta: float) -> Optional[float]:
    """g = 10 log10(SSE_c / (SSE_c - Delta)); None when Delta >= SSE_c (the first-order prediction is not usable)."""
    if sse_c <= 0 or delta >= sse_c:
        return None
    return 10.0 * math.log10(sse_c / (sse_c - delta))


def half_step_share(delta: torch.Tensor, steps: Dict[str, Optional[float]]) -> Dict:
    """The share of splats whose |delta alpha| (column 0) or |delta u| (column 1) exceeds half its int8 step."""
    out = {"n": int(delta.shape[0])}
    masks = []
    for col, name in ((0, "opacity"), (1, "scaling_factor")):
        s = steps.get(name)
        if s is None or not s > 0:
            out[name] = None
            continue
        m = delta[:, col].abs() > s / 2.0
        out[name] = float(m.double().mean())
        masks.append(m)
    out["either"] = float(torch.stack(masks).any(0).double().mean()) if masks else None
    return out


def rademacher(shape, generator: torch.Generator, device) -> torch.Tensor:
    return torch.randint(0, 2, shape, generator=generator, device=device, dtype=torch.int8).float() * 2.0 - 1.0


# ------------------------------------------------------------------ the probe pass
def probe_pass(splats: Dict[str, torch.Tensor], views: Sequence[Dict], settings, ids: torch.Tensor,
               e48: Optional[torch.Tensor] = None, render: Optional[Callable] = None, probes: int = PROBES, seed: int = 0, with_xyz: bool = True,
               log: Optional[Callable[[str], None]] = None, chunk: int = 250_000) -> Dict:
    """H_cg ``[m, 48, d]`` and H_gg ``[m, d, d]`` for the rows ``ids`` (m of them), per probe half, summed over ``views``
    (dicts with ``camtoworld``, ``K``, ``width``, ``height``); each half the mean over its probes. ``render`` is
    ``gn_metric.gsplat_render``'s signature with ``sh_degree`` (looked up at call time if None)."""
    if render is None:
        import gn_metric as gm

        render = gm.gsplat_render
    dev = splats["means"].device
    ids = ids.to(dev).long()
    m, d = int(ids.numel()), (D_XYZ if with_xyz else D_PRIMARY)
    half = probes // 2
    acc = {h: (torch.zeros(m, 48, d, device=dev), torch.zeros(m, d, d, device=dev)) for h in ("A", "B")}
    # Amendment 22 note 1 b: the probe-consistent e^T H_cc e (mean (g_c^T e)^2) and tr H_cc (mean ||g_c||^2)
    cons = {h: (torch.zeros(m, device=dev), torch.zeros(m, device=dev)) for h in ("A", "B")}
    e_dev = e48.to(dev).float() if e48 is not None else None
    # report only (the smoke check): sums of squared gradient norms over probe-views, all splats and the rows ``ids``,
    # and how often autograd returned no gradient; on the GPU, no host sync per probe
    gnames = GRAD_NAMES + (("xyz",) if with_xyz else ())
    gsum = {nm: torch.zeros(2, dtype=torch.float64, device=dev) for nm in gnames}
    gnone = {nm: 0 for nm in gnames}
    gen = torch.Generator(device=dev).manual_seed(seed)
    sh0 = splats["sh0"].detach()
    shN = splats["shN"].detach()
    for k, view in enumerate(views):
        sh = torch.cat([sh0, shN], dim=1).clone().requires_grad_(True)  # [n, 16, 3]
        alpha = torch.sigmoid(splats["opacities"].detach()).clone().requires_grad_(True)
        logs = splats["scales"].detach().clone().requires_grad_(True)
        means = splats["means"].detach().clone().requires_grad_(with_xyz)
        act = {"means": means, "quats": splats["quats"].detach(), "scales": torch.exp(logs), "opacities": alpha}
        img, _ = render(act, sh, view["camtoworld"].to(dev), view["K"].to(dev), int(view["width"]),
                        int(view["height"]), settings, sh_degree=3)
        inputs = [sh, alpha, logs] + ([means] if with_xyz else [])
        for p in range(probes):
            r = rademacher(tuple(img.shape), gen, dev)
            grads = torch.autograd.grad((img * r).sum(), inputs, retain_graph=p < probes - 1, allow_unused=True)
            gc = _g(grads[0], sh).reshape(sh.shape[0], 48).index_select(0, ids)
            cols = [_g(grads[1], alpha).reshape(-1).index_select(0, ids),
                    _g(grads[2], logs).sum(1).index_select(0, ids)]
            if with_xyz:
                gx = _g(grads[3], means).index_select(0, ids)
                cols += [gx[:, 0], gx[:, 1], gx[:, 2]]
            gg = torch.stack(cols, dim=1)
            full = {"colour": grads[0], "opacity": grads[1], "log_scaling_factor_u": None if grads[2] is None else grads[2].sum(1)}
            rows_ = {"colour": gc, "opacity": cols[0], "log_scaling_factor_u": cols[1]}
            if with_xyz:
                full["xyz"], rows_["xyz"] = grads[3], gx
            for nm in gnames:
                if full[nm] is None:
                    gnone[nm] += 1
                    continue
                # a reduction with no temporary the size of the gradient (no fp64 copy of [n, 48]: drjohnson's is 1.3 GB)
                gsum[nm][0] += torch.linalg.vector_norm(full[nm]).double() ** 2
                gsum[nm][1] += torch.linalg.vector_norm(rows_[nm]).double() ** 2
            Hcg, Hgg = acc["A" if p < half else "B"]
            if e_dev is not None:
                a_, t_ = cons["A" if p < half else "B"]
                a_.add_((gc * e_dev).sum(1) ** 2)
                t_.add_((gc * gc).sum(1))
            for a in range(0, m, chunk):  # in row chunks: no [m, 48, d] temporary
                Hcg[a:a + chunk].add_(gc[a:a + chunk, :, None] * gg[a:a + chunk, None, :])
                Hgg[a:a + chunk].add_(gg[a:a + chunk, :, None] * gg[a:a + chunk, None, :])
        del img, sh, alpha, logs, means, act
        if log is not None and (k + 1) % 20 == 0:
            log(f"R40 probe pass: {k + 1} views")
    for h, n in (("A", half), ("B", probes - half)):
        acc[h][0].div_(n)
        acc[h][1].div_(n)
        cons[h][0].div_(n)
        cons[h][1].div_(n)
    npv = probes * len(views)
    grad_stats = {}
    for nm in gnames:
        s_all, s_rows = (float(x) for x in gsum[nm].cpu())
        grad_stats[nm] = {"rms_all": math.sqrt(s_all / npv) if npv else None,
                          "rms_rows": math.sqrt(s_rows / npv) if npv else None,
                          "sumsq_all": s_all, "sumsq_rows": s_rows, "n_none": gnone[nm], "n_probe_views": npv}
    return {"Hcg_A": acc["A"][0], "Hgg_A": acc["A"][1], "Hcg_B": acc["B"][0], "Hgg_B": acc["B"][1], "d": d,
            "eHe_A": cons["A"][0], "eHe_B": cons["B"][0], "trH_A": cons["A"][1], "trH_B": cons["B"][1],
            "consistent": e_dev is not None, "probes": probes, "seed": seed, "n_views": len(views),
            "grad_stats": grad_stats}


def blocks_check(pp: Dict) -> Dict:
    """Report only (the smoke check): per probe half, whether the primary H_cg and H_gg are finite, the sums of H_gg's
    opacity and u diagonals, and the count of splats whose primary H_gg has zero trace; ``nonzero`` when both diagonal
    sums are positive in both halves."""
    out = {}
    for h in ("A", "B"):
        gg, cg = pp[f"Hgg_{h}"][:, :D_PRIMARY, :D_PRIMARY], pp[f"Hcg_{h}"][:, :, :D_PRIMARY]
        tr = torch.diagonal(gg, dim1=-2, dim2=-1).sum(-1)
        out[h] = {"finite": bool(torch.isfinite(gg).all()) and bool(torch.isfinite(cg).all()), "n": int(gg.shape[0]),
                  "n_zero_trace": int((tr <= 0).sum()), "sum_diag_opacity": float(gg[:, 0, 0].double().sum()),
                  "sum_diag_u": float(gg[:, 1, 1].double().sum()),
                  "max_abs_Hcg": float(cg.abs().max()) if cg.numel() else 0.0}
    out["finite"] = out["A"]["finite"] and out["B"]["finite"]
    out["nonzero"] = all(out[h]["sum_diag_opacity"] > 0 and out[h]["sum_diag_u"] > 0 for h in ("A", "B"))
    return out


def _g(grad, like):
    return torch.zeros_like(like) if grad is None else grad


def readings(M_rows: torch.Tensor, e48: torch.Tensor, n_vis: torch.Tensor, Hcg: torch.Tensor, Hgg: torch.Tensor,
             sse_c: float, steps: Dict, eHe_probe: Optional[torch.Tensor] = None,
             trH_probe: Optional[torch.Tensor] = None, chunk: int = 200_000) -> Dict:
    """Every declared reading for one (H_cg, H_gg): the primary ridge and the fixed ridges, each with the declared
    rho_e, rho_tr, f, Delta, g, the half-step shares (first two attributes) and the count of splats with e^T S e < 0
    (Amendment 22 note 1 a); and, given the probe-based e^T H_cc e and tr H_cc, the probe-consistent reading beside
    (note 1 b)."""
    out = {}
    eHe = torch.cat([colour_quadratic(M_rows[a:a + chunk], e48[a:a + chunk]) for a in range(0, M_rows.shape[0], chunk)])
    trH = torch.cat([colour_trace(M_rows[a:a + chunk]) for a in range(0, M_rows.shape[0], chunk)])
    for name, fixed in (("primary", None),) + tuple((f"fixed_{c:g}", c) for c in FIXED_RIDGES):
        q, tc, dl = [], [], []
        for a in range(0, M_rows.shape[0], chunk):
            lam = ridge(Hgg[a:a + chunk], n_vis[a:a + chunk], fixed=fixed)
            t = schur_terms(Hcg[a:a + chunk], Hgg[a:a + chunk], e48[a:a + chunk].to(Hcg.device), lam)
            q.append(t["quad"].cpu())
            tc.append(t["trcorr"].cpu())
            dl.append(t["delta"][:, :2].cpu())
        quad, trc = torch.cat(q), torch.cat(tc)
        s = summarize(eHe, quad, trH, trc)
        s["g_db"] = gain_db(sse_c, s["Delta"])
        s["half_step"] = half_step_share(torch.cat(dl), steps)
        neg = (eHe - quad) < 0
        s["n_negative_eSe"], s["share_negative_eSe"] = int(neg.sum()), float(neg.double().mean())
        if eHe_probe is not None and trH_probe is not None:
            c = summarize(eHe_probe.double().cpu(), quad, trH_probe.double().cpu(), trc)
            c["g_db"] = gain_db(sse_c, c["Delta"])
            s["consistent"] = c
        out[name] = s
    return out


def tensor_sha1(splats: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha1()
    for k in sorted(splats):
        h.update(k.encode())
        h.update(splats[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
