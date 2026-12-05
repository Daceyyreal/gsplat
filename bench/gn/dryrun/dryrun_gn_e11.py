"""CPU dry run of E11 (kaggle/PREREG_GN.md Amendment 23): the two session notebooks' cells, kaggle/gn_e11_scene.py on
stand-in scenes through the real process wrapper kaggle/e11_run.py, and the seed check firing in a throwaway copy. No
E11 scene's data is read: each scene is E7's dry run's toy model under the scene's name (E6's and E7's stand-ins:
C3DGS's ``compress.py`` / ``npz2ply.py`` are ``fake_c3dgs/`` through the **real** wrappers and hooks, with **OGC's
real ``vq.gram_kmeans``** on the CPU, ``GN_DRYRUN_OGC_SRC``; devices emulated; K is 16; the stand-in fine-tunes by
gradients through its fake quantizers, ``E7_FAKE_FINETUNE=1``, so arm G's frozen grid and guard act on it).

Stages:
(0) the notebooks ("E11 OGC seed check S1", "S2"): titles, cells in order and compiling, the deadline (11 h), S1's two
    lanes as kaggle/e11_sessions.json plans them (lane i on GPU i), each job ``kaggle/gn_e11_scene.py --halves 0``;
(1) S1 with two stand-in scenes, one per lane (room on lane 0, kitchen on lane 1): per scene the three processes
    ``j0_p0_o0``-``o2``, each with the rows ``c3dgs``, ``ogc_gram``, ``c3dgs_ft``, ``ogc_gram_ft``, ``ogc_gram_ft_g``
    ok (15 rows, config names ``p0_o<v>_<row>``), arm G's guard empty, each fork config holding its ``ogc_seed``, each
    call log holding only seed v (the seed check passing), ``ogc_gram``'s protocol ii PSNR different across the seeds
    while ``c3dgs``'s is the same, the guard's high estimates 23 f's; the bundle layout (``E11_bundle_S1.zip``, every
    file under ``gn11/``, no ``.npz`` / ``.ply`` / ``.pt`` / ``.py``, log tails ``gn_e11_<scene>_h0``);
(2) the seed check firing: "counter" in a session run with a **throwaway copy** of the code whose wrapper binds the
    wrong seed (v + 7): each process's check fails, its rows are moved out and it is rerun once, whole; the rerun fails
    the check too, and its rows are written failed, "seed not bound (Amendment 23 c)"; this output is not E11's.

    GN_DRYRUN_OGC_SRC=<a local clone of OGC at 49ccae72> python bench/gn/dryrun/dryrun_gn_e11.py

Rebuild the notebooks (kaggle/build_gn_e11_bench.py) first after builder changes. Scratch files go to a fresh temp
directory, deleted on exit; GN_DRYRUN_KEEP=1 keeps it. Never run it alongside the pytest gate.
"""

import atexit
import copy
import csv
import glob
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import types
import zipfile

os.environ["E3R_FAKE_DEVICES"] = "1"
os.environ["E7_FAKE_FINETUNE"] = "1"  # the stand-in fine-tunes by gradients through its fake quantizers
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in (REPO, os.path.join(REPO, "kaggle"), os.path.join(REPO, "bench", "gn")):
    sys.path.insert(0, p)
import fake_db  # noqa: E402
import fake_env as fe  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import e3p_inria as ei  # noqa: E402
import e3q_c3dgs as c3  # noqa: E402
import e4p_ogc as og  # noqa: E402
import e5  # noqa: E402
import e11_scenes as es  # noqa: E402
import gn_e3p_scene as e3pjob  # noqa: E402
import gn_e4p_scene as e4pjob  # noqa: E402
import gn_e11_scene as job  # noqa: E402
import tilequant_run4 as r4  # noqa: E402
import tilequant_run5 as r5  # noqa: E402

ROOT = tempfile.mkdtemp(prefix="gn11_dry_")
if os.environ.get("GN_DRYRUN_KEEP") != "1":
    atexit.register(og._rmtree, ROOT)
fe.patch_all()
W, H = fe.W, fe.H
N_MODEL = 3001
NAMES = [f"{i:05d}.jpg" for i in range(1, 10)]
TEST_IDX, TRAIN_IDX = [0, 8], [1, 2, 3, 4, 5, 6, 7]
TARGET = np.array([0.0, 0.0, 3.0])
OGC_SRC = os.environ.get("GN_DRYRUN_OGC_SRC", og.OGC_URL)
FAKE_C3DGS = os.path.join(HERE, "fake_c3dgs")
DATASET_ROOT = os.path.join(ROOT, "ogc_input_empty")
os.makedirs(DATASET_ROOT)
SCENES = ["room", "kitchen", "counter"]  # (1) S1's two lanes, (2) the seed check firing
CFG_SET = {s: "images_2" for s in SCENES}  # INRIA's MipNeRF360 indoor cfg_args (images_2, data factor 2)


def look_at(pos):
    z = TARGET - pos
    z = z / np.linalg.norm(z)
    x = np.cross(np.array([0.0, -1.0, 0.0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, y, z], 1)
    m[:3, 3] = pos
    return torch.tensor(m, dtype=torch.float32)


CAMS = [look_at(TARGET + 3.0 * np.array([math.sin(a), 0.05 * ((i % 3) - 1), -math.cos(a)]))
        for i, a in enumerate(np.linspace(-0.35, 0.35, 9))]


def no_download(*a, **k):
    raise AssertionError("the dry run tried a real download")


r4.download_scene = r5.download_tandt_scene = no_download


class IndexedDataset:
    def __init__(self, cams, gt, indices):
        self.cams, self.gt, self.indices = cams, gt, np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        return {"camtoworld": self.cams[j], "K": fe.KMAT, "image": self.gt[j] * 255.0, "camera_idx": 0, "image_id": i}


class FakeInriaRunner(fe.FakeRunner):
    def __init__(self, work_dir, splats, parser=None):
        self.cfg = fe.FakeCfg()
        self.device = torch.device("cpu")
        self.splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v.clone()) for k, v in splats.items()})
        self.stats_dir = os.path.join(work_dir, "runner", "stats")
        os.makedirs(self.stats_dir, exist_ok=True)
        self.psnr, self.ssim = fe._psnr, (lambda a, b: torch.tensor(0.5) + 0 * a.mean())
        self.lpips = lambda a, b: (a - b).abs().mean()
        with torch.no_grad():
            self.gt = [self.rasterize_splats(c[None], fe.KMAT[None], W, H, sh_degree=3)[0][0].clamp(0, 1) * 0.9 + 0.05
                       for c in CAMS]
        self.parser = parser or types.SimpleNamespace(image_names=list(NAMES),
                                                      camtoworlds=np.stack([c.numpy() for c in CAMS]))
        self.trainset = IndexedDataset(CAMS, self.gt, TRAIN_IDX)
        self.valset = IndexedDataset(CAMS, self.gt, TEST_IDX)
        self.n_eval = 0


def fake_build_runner(args, splats):
    return FakeInriaRunner(args.work_dir, splats), 30000


e3pjob.build_runner = fake_build_runner


def model_splats(seed):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(N_MODEL, 2, generator=g) * 2 - 1
    return {"means": torch.stack([xy[:, 0] * 1.5, xy[:, 1] * 1.1, 3.0 + torch.randn(N_MODEL, generator=g) * 0.3], -1),
            "quats": torch.randn(N_MODEL, 4, generator=g), "scales": torch.randn(N_MODEL, 3, generator=g) * 0.2 - 3.2,
            "opacities": torch.randn(N_MODEL, generator=g), "sh0": torch.randn(N_MODEL, 1, 3, generator=g) * 0.5,
            "shN": torch.randn(N_MODEL, 15, 3, generator=g) * 0.2}


MODEL = model_splats(1)
CAMERAS_JSON = [{"id": k, "img_name": NAMES[i][:-4], "width": W, "height": H,
                 "position": CAMS[i].numpy().astype(np.float64)[:3, 3].tolist(),
                 "rotation": CAMS[i].numpy().astype(np.float64)[:3, :3].tolist(), "fx": 30.0, "fy": 30.0}
                for k, i in enumerate(TEST_IDX + TRAIN_IDX)]


def cfg_text(scene, sh=3):
    return (f"Namespace(eval=True, images='{CFG_SET[scene]}', model_path='./eval/{scene}', resolution=1, "
            f"sh_degree={sh}, source_path='f:/x/{scene}', white_background=False)")


# INRIA's archive, as a local stand-in; its pins replace note i's
ARCHIVE = os.path.join(ROOT, "models.zip")
src_ply = os.path.join(ROOT, "src.ply")
ei.write_inria_ply(src_ply, MODEL)
with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("treehill/cfg_args", "Namespace(eval=True)")  # not a dry-run scene: must never be fetched
    for s in SCENES:
        z.writestr(f"{s}/cameras.json", json.dumps(CAMERAS_JSON))
        z.writestr(f"{s}/cfg_args", cfg_text(s))
        with z.open(f"{s}/point_cloud/iteration_30000/point_cloud.ply", "w", force_zip64=True) as f:
            f.write(open(src_ply, "rb").read())
REAL = (copy.deepcopy(es.INRIA_PINS), dict(es.N_SPLATS), ei.ARCHIVE_BYTES, dict(ei.DIRECTORY))
with zipfile.ZipFile(ARCHIVE) as z:
    for s in SCENES:
        pins = {}
        for kind, name in (("ply", f"{s}/point_cloud/iteration_30000/point_cloud.ply"), ("cameras", f"{s}/cameras.json"),
                           ("cfg_args", f"{s}/cfg_args")):
            i_ = z.getinfo(name)
            pins[kind] = dict(name=name, header_offset=i_.header_offset, compress_size=i_.compress_size,
                              file_size=i_.file_size, crc32=i_.CRC, method=i_.compress_type)
        es.INRIA_PINS[s] = pins
        es.N_SPLATS[s] = N_MODEL
d_ = ei.read_directory(ei.RangeReader(ARCHIVE))
ei.ARCHIVE_BYTES, ei.DIRECTORY = os.path.getsize(ARCHIVE), {k: d_[k] for k in ("n_entries", "cd_offset", "cd_size")}

# the datasets, laid out as run 4's downloader leaves them
DATA_ROOT = os.path.join(ROOT, "data")
GT_RUNNER = FakeInriaRunner(os.path.join(ROOT, "gt_runner"), MODEL)
GT_JPEGS = []
for img in GT_RUNNER.gt:
    import io

    b = io.BytesIO()
    Image.fromarray((img.numpy() * 255).round().astype(np.uint8)).save(b, format="JPEG", quality=92)
    GT_JPEGS.append(b.getvalue())


def place_data(scene):
    dd = os.path.join(DATA_ROOT, scene)
    if os.path.exists(os.path.join(dd, r4.DATA_MARKER)):
        return
    for sub in {"images", CFG_SET[scene]}:
        os.makedirs(os.path.join(dd, sub), exist_ok=True)
        for name, b in zip(NAMES, GT_JPEGS):
            open(os.path.join(dd, sub, name), "wb").write(b)
    fake_db.write_colmap_bin(os.path.join(dd, "sparse", "0"), W, H, NAMES, [c.numpy() for c in CAMS])
    r4.write_json(os.path.join(dd, r4.DATA_MARKER), {"url": "dryrun", "files": 0, "bytes": 0})


for s in SCENES:
    place_data(s)

# git, pip and C3DGS as E6's dry run answers them; OGC's clone is real; THROWAWAY swaps in a throwaway wrapper
CALLS = []
THROWAWAY = {"wrapper": None}


def fake_run_command(cmd, cwd=None, env=None, timeout=None):
    CALLS.append(cmd)
    text, code = "ok\n", 0
    argv_ = shlex.split(cmd)
    real = None
    if argv_[:1] == ["git"] and "ogc" in cmd:
        if argv_[:2] == ["git", "clone"] and og.OGC_URL in argv_:
            real = ["git", "clone", "--quiet", "-c", "core.autocrlf=false", OGC_SRC, argv_[-1]]
        else:
            real = argv_
    elif "rev-parse HEAD" in cmd:
        cloned = os.path.isdir(argv_[2]) if len(argv_) > 2 else False
        text, code = (c3.C3DGS_COMMIT + "\n", 0) if cloned else ("", 128)
    elif argv_[:2] == ["git", "clone"]:
        shutil.copytree(FAKE_C3DGS, argv_[-1], dirs_exist_ok=True)
    elif "submodule status" in cmd:
        text = " 673a963a0f1eb82f5fcef00b7b873371555e5814 submodules/diff-gaussian-rasterization/third_party/glm\n"
    elif "PLYFILE_OK" in cmd:
        text = "PLYFILE_OK 0.8.1\n"
    elif "torch-scatter" in cmd:
        text = "Saved ./torch_scatter-2.1.2+pt210cu128.whl\n"
    elif "C3DGS_IMPORTS" in cmd:
        text = "C3DGS_IMPORTS " + json.dumps({m: {"ok": True} for m in c3.IMPORTS}) + "\n"
    elif "e11_run.py" in cmd or "e3q_c3dgs_run.py" in cmd or "npz2ply.py" in cmd:
        real = [sys.executable] + argv_[1:]
        if THROWAWAY["wrapper"] and real[1].endswith("e11_run.py"):
            real[1] = THROWAWAY["wrapper"]
    if real is not None:
        e = {**os.environ, "E3R_FAKE_KAGGLE": os.path.join(REPO, "kaggle"), **(env or {})}
        p = subprocess.run(real, cwd=cwd, capture_output=True, text=True, env=e)
        text, code = p.stdout + p.stderr, p.returncode
    return {"cmd": cmd, "cwd": cwd, "returncode": code, "time_s": 0.01, "tail": text.splitlines()[-60:],
            "output_lines": len(text.splitlines()), "_text": text}


c3.run_command = fake_run_command
job.base.K_DEFAULT = e4pjob.K_DEFAULT = 16  # the job's private copy of E7's module (gn_e11_scene.base)

# the Kaggle image per session (S3, the throwaway session, on another image)
IMG_A = dict(python="3.13.15", torch="2.11.0+cu128", torch_cuda="12.8", cudnn=91900,
             nvidia_smi="Tesla T4, 580.178.04, 15360 MiB")
IMG_B = dict(IMG_A, nvidia_smi="Tesla T4, 580.182.01, 15360 MiB")
ENV = {"S1": IMG_A, "S3": IMG_B}


def argv(work, scene, session, half):
    a = {"--scene": scene, "--session": session, "--halves": str(half), "--data_root": DATA_ROOT,
         "--inria_dir": os.path.join(work, "e11_inria", scene), "--inria_url": f"file://{ARCHIVE}",
         "--c3dgs_dir": os.path.join(work, "c3dgs"), "--gn_cache_dir": os.path.join(work, "cache"),
         "--work_dir": os.path.join(work, "gn11_work", scene), "--out_dir": os.path.join(work, "gn11"),
         "--examples_dir": os.path.join(REPO, "examples"), "--python": "PY", "--commit": "dryrun", "--reserve_s": "0",
         "--keep_data": None, "--ogc_dir": os.path.join(os.path.dirname(work), "tmp", f"ogc_{scene}"),
         "--ogc_device": "cpu", "--ogc_dataset_root": DATASET_ROOT}
    out = []
    for k, v in a.items():
        out.append(k)
        if v is not None:
            out.append(v)
    return out


def rows_of(work, scene):
    p = os.path.join(work, "gn11", f"gn5_results_{scene}.csv")
    return {r["config"]: r for r in csv.DictReader(open(p, newline=""))} if os.path.exists(p) else {}


def meta_of(work, scene):
    return json.load(open(os.path.join(work, "gn11", f"gn5_meta_{scene}.json")))



t_start = time.time()
PLAN = json.load(open(os.path.join(REPO, "kaggle", "e11_sessions.json")))["sessions"]
assert [[[e["scene"] for e in lane] for lane in d["lanes"]] for d in PLAN.values()] == [
    [["bonsai", "counter", "truck", "playroom"], ["kitchen", "room", "drjohnson"]], [[]]], PLAN
assert all(e["half"] == 0 for d in PLAN.values() for lane in d["lanes"] for e in lane)

# (0) the notebooks
srcs = {}
for s, d in PLAN.items():
    nb = json.load(open(os.path.join(REPO, "kaggle", f"gn_e11_bench_{s}.ipynb")))
    t = f"E11 OGC seed check {s}"
    md0 = nb["cells"][0]["source"]
    assert md0.startswith(f"# {t}") and f"Kaggle notebook title: **{t}**" in md0, s
    assert '"E5p OGC dissection pilot"' in md0 and '"E5p OGC source 49ccae72"' in md0 and "Amendment 23" in md0
    assert ("every earlier E11 session" in md0) == (s != "S1")
    srcs[s] = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for c in srcs[s]:
        compile(c, "<cell>", "exec")
        assert "gn7" not in c and "e7_inria" not in c and "gn_e7_scene" not in c and "e7_sessions" not in c, s
    assert f'SESSION = "{s}"' in srcs[s][0] and 'BUNDLE = f"{WORK}/E11_bundle_{SESSION}"' in srcs[s][0]
    assert "DEADLINE_S = 11.0 * 3600" in srcs[s][0] and 'GN5_OUT = f"{WORK}/gn11"' in srcs[s][0]
idx = {k: next(i for i, c in enumerate(srcs["S1"]) if m in c) for k, m in (
    ("cfg", "def write_bundle"), ("preflight", "og.preflight("), ("restore", "def discover"), ("install", "wheel_key ="),
    ("build", "--build_only"), ("lanes", "def e5_job"), ("summary", "e5job.summarize"), ("bundle", "names = write_bundle"))}
assert list(idx.values()) == list(range(len(srcs["S1"]))), idx
print("(0) E11's two session notebooks: titles (E11 OGC seed check S1, S2), 8 code cells in order, every cell compiling, "
      "no E7 directory or job left, the deadline 11 h; e11_sessions.json: S1 two lanes, S2 an empty lane: ok", flush=True)

GN_E11 = os.path.join(ROOT, "gn_e11")
ASSIGN_PATH = os.path.join(ROOT, "e11_sessions_dryrun.json")
json.dump({"sessions": {"S1": {"lanes": [[{"scene": "room", "half": 0}], [{"scene": "kitchen", "half": 0}]]},
                        "S3": {"lanes": [[{"scene": "counter", "half": 0}]]}}}, open(ASSIGN_PATH, "w"))
HIGHS = []
_estimate_high = job.estimate_high


def recorded_estimate(ctx, index, device):
    h = _estimate_high(ctx, index, device)
    HIGHS.append((ctx.scene, index, device, h))
    return h


job.base.estimate_high = recorded_estimate


def session(name, nb_session, input_root, keep_bundle=True):
    base = os.path.join(ROOT, name)
    work = os.path.join(base, "working")
    e3pjob.environment = lambda: dict(ENV[name])
    ns = {}
    cfg = srcs[nb_session][idx["cfg"]].replace(f'SESSION = "{nb_session}"', f'SESSION = "{name}"')
    for a, b in (('WORK = "/kaggle/working"', f"WORK = {work!r}"), ('OGC_ROOT = "/tmp"', f"OGC_ROOT = {os.path.join(base, 'tmp')!r}"),
                 ('INPUT_ROOT = "/kaggle/input"', f"INPUT_ROOT = {input_root!r}"),
                 ('GN_CACHE = "/tmp/gn11_cache"', f"GN_CACHE = {os.path.join(work, 'cache')!r}"),
                 ('SRC_DIR = "/tmp/gsplat"', f"SRC_DIR = {REPO!r}"),
                 ('ASSIGNMENT = f"{SRC_DIR}/kaggle/e11_sessions.json"', f"ASSIGNMENT = {ASSIGN_PATH!r}")):
        assert cfg.count(a) == 1, a
        cfg = cfg.replace(a, b)
    exec(cfg, ns)
    ns["sh"] = lambda cmd, **k: None
    exec(srcs[nb_session][idx["preflight"]], ns)
    assert json.load(open(ns["PREFLIGHT_FILE"]))["first_ok"] == "url"
    exec(srcs[nb_session][idx["restore"]], ns)
    assert json.load(open(ns["ATTEMPT_FILE"]))["e11"] is True
    assert job.main(["--build_only", "--python", "PY", "--c3dgs_dir", os.path.join(work, "c3dgs"),
                     "--out_dir", ns["GN5_OUT"]]) == 0
    captured = {}
    real_wb, real_wl = ns["write_bundle"], ns["write_log_tails"]
    ns.update(COMMIT="0" * 40, N_GPUS=2, run_lanes=lambda lanes, **k: captured.update(lanes=lanes, **k),
              write_bundle=lambda *a, **k: [], write_log_tails=lambda jobs, out: [])
    exec(srcs[nb_session][idx["lanes"]], ns)
    lanes = [[e["scene"] for e in lane] for lane in ns["LANES"]]
    assert [[j[0] for j in ln] for ln in captured["lanes"]] == [[f"gn_e11_{s}_h0" for s in ln] for ln in lanes], captured
    for ln, jobs in zip(lanes, captured["lanes"]):  # the lanes run here one after the other (on Kaggle, at once)
        for s, j in zip(ln, jobs):
            assert "kaggle/gn_e11_scene.py" in j[1] and f"--session {name}" in j[1] and "--halves 0" in j[1], j[1]
            assert job.main(argv(work, s, name, 0)) == 0
    ns.update(JOB_FAILED=[], JOB_SKIPPED=[], JOB_EXITS={})
    exec(srcs[nb_session][idx["summary"]], ns)
    ns.update(write_bundle=real_wb, write_log_tails=real_wl)
    jobs = [j for ln in captured["lanes"] for j in ln]
    for j in jobs:
        ns["JOB_EXITS"][j[0]] = 0
        open(j[3], "a").close()
    assert len(real_wl(jobs, ns["GN5_OUT"])) == len(jobs)
    exec(srcs[nb_session][idx["bundle"]], ns)
    bundle = ns["BUNDLE"]
    assert os.path.basename(bundle) == f"E11_bundle_{name}.zip"
    names = zipfile.ZipFile(bundle).namelist()
    assert all(n.startswith("gn11/") for n in names) and not any(n.endswith((".npz", ".ply", ".pt", ".py")) for n in names)
    for ln in lanes:
        for sc in ln:
            d = os.path.join(base, "tmp", f"ogc_{sc}")
            ogc_files = set(os.listdir(d)) if os.path.isdir(d) else set()
            assert not any(os.path.basename(n) in ogc_files for n in names)
    if keep_bundle:
        with zipfile.ZipFile(bundle) as z:
            z.extractall(os.path.join(GN_E11, name))
    return work, ns, names, lanes


# (1) S1: two lanes, one stand-in scene each
W1, NS1, B1, L1 = session("S1", "S1", os.path.join(ROOT, "S1_input_empty"))
assert L1 == [["room"], ["kitchen"]], L1
OUT = {}
for scene in ("room", "kitchen"):
    m = meta_of(W1, scene)
    rr = rows_of(W1, scene)
    keys = [es.process_key(p) for p in es.PROCESSES]
    assert keys == ["j0_p0_o0", "j0_p0_o1", "j0_p0_o2"] and set(m["processes"]) == set(keys), m["processes"]
    assert all(m["processes"][k]["settled"] and m["processes"][k]["ogc_seed"] == v for k, v in zip(keys, es.OGC_SEEDS))
    assert m["done"] and m["scene_set"] == "E11" and not m.get("deviations"), (m.get("missing_or_failed"), m.get("deviations"))
    assert sorted(c for c in rr if c != "uncompressed") == sorted(es.wanted_configs(scene)), sorted(rr)
    psnr = {}
    for p in es.PROCESSES:
        v = p["ogc_seed"]
        chk = m["ogc_seed_checks"][es.process_key(p)]
        assert len(chk) == 1 and chk[0]["ok"] and chk[0]["seeds"] == [v] and chk[0]["n_calls"] >= 1, chk
        k = m["processes"][es.process_key(p)]["final_attempt"]
        cfg = json.load(open(os.path.join(W1, "gn11_work", scene, f"{es.process_key(p)}_a{k}_fork.json")))
        assert cfg["e11"] and cfg["e7"] and cfg["ogc_seed"] == v and cfg["own_rows"] == [], cfg
        assert cfg["finetune"]["rows"] == ["c3dgs_ft", "ogc_gram_ft", "ogc_gram_ft_g"], cfg["finetune"]
        for r in es.process_rows(scene, p):
            row = rr[es.config_name_v(0, 0, r, v)]
            assert row["status"] == "ok", (scene, v, r, row["reason"])
            psnr[(r, v)] = float(row["PSNR_ii"])
            if r in es.FT_ROW_OF:
                rec = json.loads(row["e7_record"])
                assert row["kind"] == "finetuned" and rec["frozen_changed"] == {}, (r, rec)
                assert row["arm"] == es.FT_ROW_OF[r][1] and rec["e7"]["arm"] == row["arm"], r
                if row["arm"] == "G":
                    assert rec["e7"]["grid"] == "pre" and "colour grids" in rec["e7"]["frozen"], rec["e7"]
    assert len({psnr[("ogc_gram", v)] for v in es.OGC_SEEDS}) == 3, psnr  # the seed reaches OGC's function
    assert len({psnr[("c3dgs", v)] for v in es.OGC_SEEDS}) == 1, psnr  # C3DGS's row does not depend on it
    OUT[scene] = {f"{r}@o{v}": psnr[(r, v)] for r, v in sorted(psnr)}
hi = {(s, i): (d, h) for s, i, d, h in HIGHS}
for (s, i), (d, h) in hi.items():
    assert abs(h - es.HIGH_S[s] * (job.base.est.est.cpu_ratio() if d == "cpu" else 1.0)) < 1e-9, (s, i, d, h)
assert sorted(B1) == sorted(f"gn11/{n}" for n in (
    "gn5_attempt.json", "gn5_c3dgs_build.json", "gn5_meta_room.json", "gn5_meta_kitchen.json", "gn5_ogc_preflight.json",
    "gn5_results_room.csv", "gn5_results_kitchen.csv", "gn5_summary_S1.json", "gn_e11_room_h0_log_tail.json",
    "gn_e11_kitchen_h0_log_tail.json", "timings_S1.json")), sorted(B1)
print(f"(1) S1, two lanes (room, kitchen): per scene j0_p0_o0-o2 settled, 15 rows ok (p0_o<v>_<row>), arm G's guard "
      f"empty, each fork config's ogc_seed and each call log's seeds v (the seed check passing), ogc_gram's PSNR_ii "
      f"different across the three seeds and c3dgs's the same, the guard's estimates 23 f's ({len(HIGHS)} calls); "
      f"E11_bundle_S1.zip ({len(B1)} files, all under gn11/, no .npz/.ply/.pt/.py): ok", flush=True)

# (2) the seed check firing, with a throwaway copy whose wrapper binds the wrong seed
TW = os.path.join(ROOT, "throwaway")
for sub in ("kaggle", os.path.join("bench", "gn")):
    os.makedirs(os.path.join(TW, sub))
    for f in glob.glob(os.path.join(REPO, sub, "*.py")):
        shutil.copy2(f, os.path.join(TW, sub))
wp = os.path.join(TW, "kaggle", "e11_run.py")
src = open(wp, encoding="utf-8").read()
anchor = '        k["seed"] = seed\n'
assert src.count(anchor) == 1
open(wp, "w", encoding="utf-8").write(src.replace(anchor, '        k["seed"] = seed + 7  # THE DRY RUN\'S THROWAWAY COPY\n'))
THROWAWAY["wrapper"] = wp
try:
    W3, NS3, B3, L3 = session("S3", "S1", os.path.join(ROOT, "S3_input_empty"), keep_bundle=False)
finally:
    THROWAWAY["wrapper"] = None
assert "THE DRY RUN" not in open(os.path.join(REPO, "kaggle", "e11_run.py"), encoding="utf-8").read()
assert L3 == [["counter"]], L3
m = meta_of(W3, "counter")
rr = rows_of(W3, "counter")
for p in es.PROCESSES:
    key, v = es.process_key(p), p["ogc_seed"]
    pr = m["processes"][key]
    chk = m["ogc_seed_checks"][key]
    assert [c["ok"] for c in chk] == [False, False] and chk[0]["seeds"] == [v + 7], chk
    assert pr["settled"] and pr["e11_seed_rerun"] and pr["outcome_e11"] == job.SEED_FAIL and len(pr["attempts"]) == 2, pr
    assert pr["attempts"][1]["kind"] == "rerun", pr["attempts"]
    assert len(pr["seed_check_removed_rows"]["0"]) == 5, pr["seed_check_removed_rows"]
    for r in es.process_rows("counter", p):
        rows = [x for x in csv.DictReader(open(os.path.join(W3, "gn11", "gn5_results_counter.csv"), newline=""))
                if x["config"] == es.config_name_v(0, 0, r, v)]
        assert len(rows) == 1 and rows[0]["status"] == "failed" and rows[0]["reason"] == job.SEED_FAIL, (r, rows)
assert not m["done"] and len(m["deviations"]) == 6, m["deviations"]
print("(2) the seed check firing, with a throwaway copy whose wrapper binds seed v + 7: counter's three processes each "
      "failed the check (logged seeds v + 7), had their rows moved out, reran once, failed again, and wrote their 5 rows "
      "failed, 'seed not bound (Amendment 23 c)': ok", flush=True)

es.INRIA_PINS.update(REAL[0])
es.N_SPLATS.update(REAL[1])
ei.ARCHIVE_BYTES, ei.DIRECTORY = REAL[2], REAL[3]
json.dump(OUT, open(os.path.join(ROOT, "dryrun_summary.json"), "w"), indent=1, default=str)
print(f"GN E11 DRY RUN OK ({time.time() - t_start:.0f} s)" + (f" (kept: {ROOT})" if os.environ.get("GN_DRYRUN_KEEP") == "1" else ""))
print(json.dumps(OUT, indent=1, default=str))
