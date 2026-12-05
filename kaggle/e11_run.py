"""E11's process wrapper (kaggle/PREREG_GN.md Amendment 23 c): runs in C3DGS's process as the command's script, in
place of ``kaggle/e3q_c3dgs_run.py``, takes the same arguments and passes them to it unchanged.

Before handing over, it binds the OGC colour-VQ seed into OGC's ``gram_kmeans`` without editing any file:

- the fork config (``--fork``) holds ``ogc_seed`` (v);
- the fork loads OGC's module through the ``e4p_ogc`` module object (``kaggle/e5_hooks.py:99``, ``self.ogc.load_vq``,
  with ``self.ogc`` the imported ``e4p_ogc``: ``kaggle/e4p_hooks.py:147``); this wrapper replaces the attribute
  ``e4p_ogc.load_vq`` in its process with a function that calls the original and returns OGC's module with
  ``gram_kmeans`` wrapped: the wrapper calls OGC's function with ``seed=v`` (every other argument as given) and appends
  each call's seed, K and argument names to the call log;
- the call log is ``e11_scenes.seed_log_path(<fork config>)``, rewritten after every call (a process that dies keeps the
  calls so far); ``kaggle/gn_e11_scene.py`` checks it after the process.

``kaggle/e4p_ogc.py``, ``e5_hooks.py``, ``e4p_hooks.py`` and ``e3q_c3dgs_run.py`` are imported only. ``e4p_ogc``'s own call
record keeps ``"seed": 0`` (``e4p_ogc.py:432``); E11's record is this log.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(REPO, "bench", "gn"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e11_scenes  # noqa: E402


def write_log(path: str, log: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(log, f, indent=1)
    os.replace(tmp, path)


def bind_seed(ogc_module, seed: int, log: dict, log_path: str) -> None:
    """Wrap ``ogc_module.gram_kmeans`` so every call runs with ``seed`` and is logged (once per module)."""
    fn = ogc_module.gram_kmeans
    if getattr(fn, "_e11_seed", None) is not None:
        if fn._e11_seed != seed:
            raise RuntimeError(f"E11: OGC's gram_kmeans is already bound to seed {fn._e11_seed}, not {seed}")
        return

    def gram_kmeans(*a, **k):
        given = k.get("seed", "absent")
        k["seed"] = seed
        # the seed actually passed to OGC's function, as passed
        log["calls"].append({"seed": k["seed"], "seed_given": given, "K": int(a[2]) if len(a) > 2 else k.get("K"),
                             "n": int(a[0].shape[0]) if a and hasattr(a[0], "shape") else None,
                             "args": len(a), "kwargs": sorted(k)})
        write_log(log_path, log)
        return fn(*a, **k)

    gram_kmeans._e11_seed = seed
    gram_kmeans.__wrapped__ = fn
    ogc_module.gram_kmeans = gram_kmeans


def install(cfg_path: str) -> dict:
    """Read the fork config's ``ogc_seed`` and replace ``e4p_ogc.load_vq`` in this process; returns the log."""
    cfg = json.load(open(cfg_path))
    if not cfg.get("e11") or "ogc_seed" not in cfg:
        raise ValueError(f"{cfg_path}: not an E11 fork config (no 'e11' / 'ogc_seed'; Amendment 23 c)")
    seed = int(cfg["ogc_seed"])
    log_path = e11_scenes.seed_log_path(cfg_path)
    log = {"ogc_seed": seed, "fork_config": os.path.basename(cfg_path), "calls": []}
    write_log(log_path, log)
    import e4p_ogc

    orig = e4p_ogc.load_vq
    if getattr(orig, "_e11", False):
        raise RuntimeError("E11: e4p_ogc.load_vq is already replaced in this process")

    def load_vq(clone):
        mod = orig(clone)
        bind_seed(mod, seed, log, log_path)
        return mod

    load_vq._e11 = True
    load_vq.__wrapped__ = orig
    e4p_ogc.load_vq = load_vq
    return log


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--fork", default=None)
    known, _ = p.parse_known_args(argv)
    if not known.fork:
        raise SystemExit("e11_run.py: --fork CONFIG is required (Amendment 23 c)")
    install(known.fork)
    import e3q_c3dgs_run

    sys.argv = [e3q_c3dgs_run.__file__] + argv
    return e3q_c3dgs_run.main()


if __name__ == "__main__":
    sys.exit(main())
