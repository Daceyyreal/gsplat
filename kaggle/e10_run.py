"""E10's entry point for C3DGS's process (kaggle/PREREG_GN.md Amendment 22): ``kaggle/e3q_c3dgs_run.py`` unchanged, with
``e4p_hooks.install`` wrapped so that a fork config with ``"e10"`` gets E10's hooks (``kaggle/e10_cells.py``).

    python kaggle/e10_run.py --c3dgs_dir /tmp/c3dgs --out_json run.json --seed 0 --observe --fork CFG \\
        --eval_device_fix -- <compress.py arguments>

Every other config gets exactly what ``e4p_hooks.install`` gives. Neither ``e3q_c3dgs_run.py`` nor ``e4p_hooks.py`` is
edited (``e3q_c3dgs_run.py`` is in R33's code-identity list, Amendment 21 k): the wrapper imports ``e4p_hooks`` and
calls ``install`` through the module at run time (``e3q_c3dgs_run.py:271-274``), so replacing the module's attribute
before ``main`` runs is enough.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import e3q_c3dgs_run  # noqa: E402
import e4p_hooks  # noqa: E402

_E4P_INSTALL = e4p_hooks.install


def install(record=None, fork=None, defer_eval=False, eval_npz=None, eval_device_fix=False):
    cfg = json.load(open(fork)) if fork else {}
    if cfg.get("e10"):
        import e10_cells

        return e10_cells.install(record=record, fork=fork, defer_eval=defer_eval, eval_npz=eval_npz,
                                 eval_device_fix=eval_device_fix)
    return _E4P_INSTALL(record=record, fork=fork, defer_eval=defer_eval, eval_npz=eval_npz,
                        eval_device_fix=eval_device_fix)


def patch() -> None:
    e4p_hooks.install = install


if __name__ == "__main__":
    patch()
    sys.exit(e3q_c3dgs_run.main())
