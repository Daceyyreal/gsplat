"""E10's rule cells (kaggle/PREREG_GN.md Amendment 22 d-e), installed in C3DGS's process by ``kaggle/e10_run.py``.

The four cells (labels L in {c = C3DGS's, o = OGC's} x codeword rule R in {c, o}), computed at the colour call from the
same quantizer input ``x``, colour-quantized set and kept rows as the ``c3dgs`` and ``ogc_gram`` rows, then installed,
checked, saved and evaluated by E4p's fork exactly as E5's rows (``kaggle/e4p_hooks.py``):

- ``e10_cc``, ``e10_oc``: **C3DGS's rule**, the fixed point of its codeword update given the labels
  (``compression/vq.py:37-58`` at C3DGS ``2a234af``): ``C_k = sum w_i x_i / (sum w_i + 1e-5)`` over the members of k, with
  ``w`` C3DGS's colour importance of the quantized splats over its maximum (``vq.py:87``). The formula is C3DGS's, cited,
  not copied. A codeword without members is 0 (the fixed point; never rendered).
- ``e10_co``, ``e10_oo``: **OGC's rule**, ``ogc_rule``: ``bench/gn/ogc_derived.ogc_arith()``'s ``update`` called
  unchanged (derived code, PolyForm Noncommercial 1.0.0, research use; the module is not edited: it is in R33's
  code-identity list, Amendment 21 k).

``E10Hooks`` (E5's fork hooks, ``kaggle/e5_hooks.E5Hooks``) computes the configured E5 rows (``ogc_gram``) as E5 does,
then the cells; logs Amendment 22 d (R43 b)'s sanity line (``e10_sanity``: oo against ``ogc_gram``, cc against
``c3dgs``, ``d_rel`` < 0.5 declared as a wiring bound); and, when the config names ``e10.r40_record``, writes the record
R40 reads after the process (``x``, the colour-quantized ids, C3DGS's codebook and labels, the colour int8 grid, and the
opacity and scaling-factor quantizers' scales and zero points at the ``c3dgs`` row's save). C3DGS's source is not edited.
"""

import os
import sys
from typing import Dict, Optional, Sequence, Tuple

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

CELLS = ("e10_cc", "e10_co", "e10_oc", "e10_oo")  # labels first, then the rule (Amendment 22 d)
CELL_PARTS = {"e10_cc": ("c", "c"), "e10_co": ("c", "o"), "e10_oc": ("o", "c"), "e10_oo": ("o", "o")}
C3DGS_EPS = 1e-5  # compression/vq.py:31, :56
SANITY_BOUND = 0.5  # Amendment 22 d (R43 b): d_rel < 0.5, a wiring bound, not an outcome
LITERAL_FOR = {"e10_oo": "ogc_gram", "e10_cc": "c3dgs"}  # the sanity line's pairs


def _ogc_derived():
    saved = list(sys.path)
    sys.path.insert(0, os.path.join(REPO, "bench", "gn"))
    try:
        import ogc_derived
    finally:
        sys.path[:] = saved
    return ogc_derived


# ------------------------------------------------------------------ the two codeword rules (pure)
def c3dgs_rule(x: torch.Tensor, labels: torch.Tensor, importance: torch.Tensor, K: int,
               eps: float = C3DGS_EPS) -> torch.Tensor:
    """C3DGS's codeword update at its fixed point for fixed labels: the importance-weighted mean of each codeword's
    members with ``eps`` in the denominator (``vq.py:46-58``), the importance normalized by its maximum (``vq.py:87``).
    float64 sums; returned as float32 ``[K, D]``; a codeword without members is 0."""
    x = x.detach().double().cpu()
    L = labels.detach().long().cpu()
    w = importance.detach().double().cpu().reshape(-1)
    w = w / w.max()
    num = torch.zeros(K, x.shape[1], dtype=torch.float64).index_add_(0, L, x * w[:, None])
    den = torch.zeros(K, dtype=torch.float64).index_add_(0, L, w)
    return (num / (den[:, None] + eps)).float()


def ogc_rule(x48: torch.Tensor, labels: torch.Tensor, M_rows: torch.Tensor, K: int, lam: float = 1e-3) -> torch.Tensor:
    """OGC's codeword step for fixed labels: ``ogc_derived.ogc_arith()``'s ``update`` (the float64 ridge-to-the-mean
    solve with OGC's ridge, ``eps = lam``), unchanged; ``x48`` in ``gram_kmeans_ours``' layout, ``M_rows`` the packed
    16 x 16 metric of the same rows. The arithmetic does not read ``C_prev``; a zero table of the right shape is passed."""
    od = _ogc_derived()
    _, update, _ = od.ogc_arith()
    x = x48.detach().float().cpu()
    C, _ = update(x, labels.detach().long().cpu(), M_rows.detach().float().cpu(), torch.zeros(K, x.shape[1]), None, lam)
    return C.float()


def cells(x: torch.Tensor, importance: torch.Tensor, M_rows: torch.Tensor, L_c: torch.Tensor, L_o: torch.Tensor,
          K: int, lam: float = 1e-3) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """The four cells as ``{name: (codebook [K, 48], labels)}`` (Amendment 22 d)."""
    labels = {"c": L_c.detach().long().cpu(), "o": L_o.detach().long().cpu()}
    out = {}
    for name, (l, r) in CELL_PARTS.items():
        L = labels[l]
        C = c3dgs_rule(x, L, importance, K) if r == "c" else ogc_rule(x, L, M_rows, K, lam)
        out[name] = (C, L)
    return out


def used_codewords(L: torch.Tensor, K: int) -> torch.Tensor:
    return torch.bincount(L.detach().long().cpu(), minlength=K) > 0


def d_rel(C_cell: torch.Tensor, C_row: torch.Tensor, used: torch.Tensor) -> Dict:
    """Amendment 22 d (R43 b): over the codewords used by both, the mean and max of ||C_cell,k - C_row,k||_2 and
    ``d_rel`` = their mean over the median of ||C_row,k - mean(C_row)||_2 (the row's own spread)."""
    a, b = C_cell.detach().double().cpu()[used], C_row.detach().double().cpu()[used]
    if a.shape[0] == 0:
        return {"n_used": 0, "mean": None, "max": None, "spread": None, "d_rel": None}
    dist = (a - b).norm(dim=1)
    spread = float((b - b.mean(0)).norm(dim=1).median())
    return {"n_used": int(a.shape[0]), "mean": float(dist.mean()), "max": float(dist.max()), "spread": spread,
            "d_rel": float(dist.mean()) / spread if spread > 0 else None}


def sanity(tables: Dict[str, Tuple[torch.Tensor, torch.Tensor]], K: int, bound: float = SANITY_BOUND) -> Dict:
    """The sanity line's two comparisons and the bound's verdict ("ok" or "check the wiring")."""
    out = {"bound": bound, "pairs": {}}
    for cell, row in LITERAL_FOR.items():
        if cell not in tables or row not in tables:
            out["pairs"][f"{cell}_vs_{row}"] = {"missing": True}
            continue
        (Cc, Lc), (Cr, Lr) = tables[cell], tables[row]
        used = used_codewords(Lc, K) & used_codewords(Lr, K)
        out["pairs"][f"{cell}_vs_{row}"] = d_rel(Cc, Cr, used)
    vals = [p.get("d_rel") for p in out["pairs"].values()]
    out["ok"] = all(v is not None and v < bound for v in vals)
    out["verdict"] = "ok" if out["ok"] else "check the wiring"
    return out


def sanity_line(s: Dict) -> str:
    parts = []
    for name, p in s["pairs"].items():
        if p.get("missing"):
            parts.append(f"{name}: missing")
        else:
            dr = "None" if p["d_rel"] is None else f"{p['d_rel']:.4f}"
            parts.append(f"{name}: d_rel {dr} (mean {p['mean']:.4g}, max {p['max']:.4g}, {p['n_used']} codewords)")
    return f"E10 sanity (bound d_rel < {s['bound']}): " + "; ".join(parts) + f" -> {s['verdict']}"


def quantizer_state(qa) -> Optional[Dict]:
    """A fake quantizer's scale and zero point (buffers; reading them has no side effect); None if absent."""
    if qa is None:
        return None
    return {"scale": float(qa.scale.reshape(-1)[0]), "zero_point": int(qa.zero_point.reshape(-1)[0])}


# ------------------------------------------------------------------ the hooks (C3DGS's process)
def _hooks_base():
    sys.path.insert(0, HERE)
    import e5_hooks

    return e5_hooks


def make_hooks_class():
    """``E10Hooks`` (built lazily: ``e5_hooks`` imports C3DGS's modules only inside C3DGS's process)."""
    e5_hooks = _hooks_base()
    _, e5, _ = e5_hooks._import_e5()
    for c in CELLS:  # E5's row check accepts the cells; their metric is none (they run no k-means)
        e5.ROW_METRIC.setdefault(c, None)

    class E10Hooks(e5_hooks.E5Hooks):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if self.cfg is not None:
                self.rep["fork"]["e10"] = {"cells": [r for r in self.fork_rows if r in CELLS],
                                           "r40_record": (self.cfg.get("e10") or {}).get("r40_record")}

        def vq_features(self, *args, **kwargs):
            a = self._bind("vq_features", args, kwargs)
            if self.state.get("in_colour") and not a["scale_normalize"]:
                self.state["importance"] = a["importance"].detach().float().cpu()
            return super().vq_features(*args, **kwargs)

        def _compute_rows(self) -> None:
            cells_cfg = tuple(r for r in self.fork_rows if r in CELLS)
            rest = tuple(r for r in self.fork_rows if r not in CELLS)
            self.fork_rows = rest
            try:
                super()._compute_rows()
            finally:
                self.fork_rows = rest + cells_cfg
            self._compute_cells(cells_cfg)

        def _compute_cells(self, names: Sequence[str]) -> None:
            s, fr, cfg = self.state, self.rep["fork"], self.cfg
            x, C0, L0, ids = s["x"], s["C0"], s["L0"], s["vq_ids"]
            K = int(C0.shape[0])
            e10 = fr.setdefault("e10", {})
            if names:
                if "ogc_gram" not in self.tables:
                    for n in names:
                        self._row_error(n, RuntimeError("no ogc_gram row: OGC's labels are missing"))
                    self.flush()
                else:
                    payload = torch.load(cfg["m_path"], map_location="cpu", weights_only=False)
                    M_rows = payload.pop("M_packed").index_select(0, ids.cpu())
                    del payload
                    lam = float((cfg.get("ogc") or {}).get("lam", 1e-3))
                    imp = s.get("importance")
                    q = self.e3r.C3DGSQuantizer.from_state(self.rep["qa_at_colour_vq"])
                    L_o = self.tables["ogc_gram"][1]
                    for name in names:
                        rec = fr["rows"].setdefault(name, {"row": name})
                        try:
                            if imp is None:
                                raise RuntimeError("C3DGS's colour importance was not captured at the colour call")
                            l, r = CELL_PARTS[name]
                            L = (L0 if l == "c" else L_o).detach().long().cpu()
                            with self.cost(name):
                                C = (c3dgs_rule(x, L, imp, K) if r == "c"
                                     else ogc_rule(x, L, M_rows, K, lam))
                            self.tables[name] = (C.to(device=C0.device, dtype=C0.dtype),
                                                 L.to(device=L0.device, dtype=L0.dtype))
                            rec.update(status="ok", K=K, n=int(L.shape[0]), labels=l, rule=r, metric=None,
                                       impl="e10_cells", table_range=self.e4q.table_range(C, q),
                                       codewords_used=int(used_codewords(L, K).sum()))
                        except Exception as e:  # noqa: BLE001 (recorded; the job's status rule applies)
                            self._row_error(name, e)
                        self.flush()
                    del M_rows
                    e10["sanity"] = sanity(self.tables, K)
                    print(sanity_line(e10["sanity"]), flush=True)
            rec_path = (cfg.get("e10") or {}).get("r40_record")
            if rec_path:
                g = s.get("gaussians")
                self._r40 = {"x": x.detach().float().cpu(), "vq_ids": ids.detach().long().cpu(),
                             "C0": C0.detach().float().cpu(), "L0": L0.detach().long().cpu(),
                             "qa": dict(self.rep["qa_at_colour_vq"]), "kept_ids": s.get("kept_ids"),
                             "geometry_qa": {"opacity": quantizer_state(getattr(g, "opacity_qa", None)),
                                             "scaling_factor": quantizer_state(getattr(g, "scaling_factor_qa", None)),
                                             "read_at": "colour_vq"}}
                torch.save(self._r40, rec_path)
                e10["r40_record_written"] = rec_path
            fr["phase"] = "rows_computed"
            self.flush()

        def _check(self, row: str, g) -> bool:
            ok = super()._check(row, g)
            if row == "c3dgs" and getattr(self, "_r40", None) is not None:  # the quantizers at the c3dgs row's save
                self._r40["geometry_qa"] = {"opacity": quantizer_state(getattr(g, "opacity_qa", None)),
                                            "scaling_factor": quantizer_state(getattr(g, "scaling_factor_qa", None)),
                                            "read_at": "c3dgs_save"}
                torch.save(self._r40, (self.cfg.get("e10") or {})["r40_record"])
            return ok

    return E10Hooks


def install(record=None, fork=None, defer_eval=False, eval_npz=None, eval_device_fix=False):
    """E10's fork hooks, as ``e4p_hooks.install`` builds E5's."""
    cls = make_hooks_class()
    return cls(record=record, fork=fork, defer_eval=defer_eval, eval_npz=eval_npz,
               eval_device_fix=eval_device_fix).install()
