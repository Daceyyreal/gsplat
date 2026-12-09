"""E11's scenes, processes and rows (kaggle/PREREG_GN.md Amendment 23 b, f): the constants and the selection
``kaggle/gn_e11_scene.py`` puts in place of ``e7_scenes`` when it runs E7's scene job.

- **Scenes** (23 b): E5's seven, with E5's pins and settings, through ``e7_scenes`` (by import, unchanged).
- **The processes** (23 b): j = 0, process seed 0, one per OGC colour-VQ seed v = 0, 1, 2, in that order. Their keys
  are ``j0_p0_o<v>`` and their rows' config names ``p0_o<v>_<row>`` (``process_key`` / ``config_name``), so E7's job,
  which names by (j, process seed) only, keeps the three apart: ``gn_e11_scene.py`` sets ``CURRENT`` to the running
  process's v and routes E7's job's ``e5.process_key`` and ``e5.config_name`` through these.
- **The rows** (23 b): ``c3dgs`` and ``ogc_gram`` at the colour call, then ``c3dgs_ft``, ``ogc_gram_ft`` (arm R) and
  ``ogc_gram_ft_g`` (arm G), by E7's fork (``e7_hooks.E7Hooks``) and its arm definitions (``e7_scenes.ARMS``). No
  ``*_own`` row, no arm CG, K or O, no replicate, no C3DGS arm G row.
- **The primary rows** (23 f): ``ogc_gram``, ``ogc_gram_ft``, ``ogc_gram_ft_g`` (E5's 17 i rerun rule reads them).
- **One "half"** (``HALVES = (0,)``): E7's notebook cells and job take lanes of ``{"scene", "half"}`` entries; E11 has
  no split, so every entry is half 0 and runs the three processes.
- **The guard's high estimate** (23 f): ``HIGH_S[scene]`` = 1.5 x (E6's recorded ``j0_p0`` block + E7's recorded
  ``ogc_gram_ft_g`` row cost at ``j0_p0``), from ``kaggle/gn_e6/S*/gn6/gn5_meta_<scene>.json`` and
  ``kaggle/gn_e7/S*/gn7/`` (the draft's cost basis, ``kaggle/drafts/OGC_SEED_FT_DRAFT.md`` section 4), on every device
  (note 1 e: no CPU ratio).
- **The bundled call logs** (note 1 d): ``call_log_name(scene, key, attempt)``, in the output directory.
"""

import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "bench", "gn")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import e5  # noqa: E402
import e7_scenes as e7s  # noqa: E402

SCENES = tuple(e7s.SCENES)
DATASET = dict(e7s.DATASET)
DATA_FACTOR = dict(e7s.DATA_FACTOR)
BENCHMARK_SH = dict(e7s.BENCHMARK_SH)
DB_META = dict(e7s.DB_META)
INRIA_PINS = e7s.INRIA_PINS  # the same dict: a dry run's stand-in pins reach both
N_SPLATS = e7s.N_SPLATS
START_DEVICE = dict(e7s.START_DEVICE)
COVERED = dict(e7s.COVERED)
SH_DEGREE = e7s.SH_DEGREE
RERUN_NOTES: Dict[str, str] = {}
TITLE = "E11 OGC seed check"  # 23: Kaggle titles "E11 OGC seed check S#"

METHODS = e7s.METHODS
FORK_ROWS = e7s.FORK_ROWS  # ("ogc_gram",)
OWN_OF = e7s.OWN_OF
ARMS = e7s.ARMS
FT_ROW_OF = e7s.FT_ROW_OF
OGC_SEEDS = (0, 1, 2)  # 23 b: k = 3
FT_ROWS = (e7s.ft_row("c3dgs", "R"), e7s.ft_row("ogc_gram", "R"), e7s.ft_row("ogc_gram", "G"))
PRIMARY = ("ogc_gram",) + FT_ROWS[1:]  # 23 f
HALVES = (0,)
PROCESSES = tuple({"j": 0, "seed": 0, "ogc_seed": v, "device": None, "finetune": True, "full": False,
                   "replicate": False, "half": 0} for v in OGC_SEEDS)
# 23 f: 1.5 x (E6's j0_p0 block + E7's ogc_gram_ft_g row at j0_p0), seconds, from the recorded timings
E6_BLOCK_S = {"bonsai": 1885, "counter": 1902, "kitchen": 2382, "room": 2028, "truck": 1401, "drjohnson": 2055,
              "playroom": 1651}
G_ROW_S = {"bonsai": 621, "counter": 716, "kitchen": 890, "room": 697, "truck": 434, "drjohnson": 711, "playroom": 630}
HIGH_FACTOR = 1.5
HIGH_S = {s: HIGH_FACTOR * (E6_BLOCK_S[s] + G_ROW_S[s]) for s in SCENES}
CURRENT: List[Optional[int]] = [None]  # the running process's OGC seed (set by gn_e11_scene.py)


def part_of(scene: str) -> str:
    if scene not in SCENES:
        raise ValueError(f"{scene} is not an E11 scene (Amendment 23 b): {list(SCENES)}")
    return "E11"


def process_key_v(j: int, seed: int, v: int) -> str:
    return f"{e5.process_key(j, seed)}_o{int(v)}"


def config_name_v(j: int, seed: int, row: str, v: int) -> str:
    return f"{e5.point_name(j)}_p{seed}_o{int(v)}_{row}" if j else f"p{seed}_o{int(v)}_{row}"


def current() -> int:
    if CURRENT[0] is None:
        raise RuntimeError("E11: no OGC seed is set for the running process (gn_e11_scene.py sets e11_scenes.CURRENT)")
    return CURRENT[0]


def process_key(proc: Dict) -> str:
    return process_key_v(proc["j"], proc["seed"], proc["ogc_seed"])


def processes(scene: str) -> tuple:
    part_of(scene)
    return PROCESSES


def half_processes(scene: str, halves: Sequence[int] = HALVES) -> List[Tuple[int, Dict]]:
    part_of(scene)
    bad = [h for h in halves if h not in HALVES]
    if bad:
        raise ValueError(f"halves {bad}: E11 has one, {HALVES} (Amendment 23 b)")
    return [(i, p) for i, p in enumerate(PROCESSES)]


def parse_halves(text: str) -> Tuple[int, ...]:
    out = tuple(int(x) for x in str(text).split(",") if x.strip() != "")
    if out != HALVES:
        raise ValueError(f"--halves {text!r}: E11 has one half, 0 (Amendment 23 b)")
    return out


def fork_rows(scene: str, impl: str = "ogc") -> tuple:
    return e7s.fork_rows(scene, impl)


def ft_rows(proc: Dict) -> List[str]:
    return list(FT_ROWS)


def own_rows(proc: Dict) -> List[str]:
    return []


def process_rows(scene: str, proc: Dict, impl: str = "ogc") -> List[str]:
    return ["c3dgs"] + list(fork_rows(scene, impl)) + ft_rows(proc)


def wanted_configs(scene: str, impl: str = "ogc") -> List[str]:
    return [config_name_v(p["j"], p["seed"], r, p["ogc_seed"]) for p in processes(scene)
            for r in process_rows(scene, p, impl)]


def primary_rows(scene: str, proc: Dict) -> tuple:
    part_of(scene)
    return PRIMARY


def seed_log_path(cfg_path: str) -> str:
    """The process wrapper's call log, beside its fork config (``<name>_fork.json`` -> ``<name>_fork_ogc_seed.json``)."""
    return (cfg_path[:-5] if cfg_path.endswith(".json") else cfg_path) + "_ogc_seed.json"


def call_log_name(scene: str, key: str, attempt: int) -> str:
    """Amendment 23 note 1 d: the bundled copy of process ``key``'s attempt ``attempt`` call log, in the output directory
    (``gn11/``): a top-level JSON file with E11's prefix, so the bundle takes it."""
    return f"gn_e11_{scene}_{key}_a{int(attempt)}_ogc_seed.json"


def fork_flags(proc: Dict) -> Dict:
    """The fork config's keys: E7's fork (``"e7"``) with no ``*_own`` rows, and the OGC seed (23 c)."""
    return {"e7": True, "own_rows": [], "e11": True, "ogc_seed": int(proc["ogc_seed"])}


def summary_pairs(scene: str) -> Dict[str, tuple]:
    return {}  # no pair: E11's quantities are within a row across seeds, computed locally (23 e)


def scene_data(rows: Sequence[Dict], scene: str) -> Dict:
    return {}


def row_record(base: Callable, ctx, j: int, seed: int, row: str, attempt: int, rep: Dict, run: Dict,
               m: Optional[Dict]) -> Dict:
    """E7's row record with E11's config name (the OGC seed in it) and the seed's own record."""
    rec = e7s.row_record(base, ctx, j, seed, row, attempt, rep, run, m)
    rec["config"] = config_name_v(j, seed, row, current())
    return rec


cfg_check = e7s.cfg_check
loaded_size_check = e7s.loaded_size_check
