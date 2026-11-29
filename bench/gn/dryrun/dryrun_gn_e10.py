"""CPU dry run of E10 (kaggle/PREREG_GN.md Amendment 22): the two session notebooks' cells, and kaggle/gn_e10_scene.py
on one stand-in gate scene ("counter"). No E10 scene's data is read: E6's dry run's stand-ins (its setup, copied):
C3DGS's ``compress.py`` / ``npz2ply.py`` are ``fake_c3dgs/`` through the **real** wrapper (``kaggle/e10_run.py``, which
runs ``kaggle/e3q_c3dgs_run.py`` unchanged) and hooks (``kaggle/e10_cells.py`` on E5's), with **OGC's real
``vq.gram_kmeans``** on the CPU (``GN_DRYRUN_OGC_SRC``); devices emulated; K is 16; ``gn_metric.gsplat_render`` is the
toy brute-force renderer, so R40's probe pass runs on the CPU. **Its blending weights are detached** (``toy_render.py``:
"linear in colors"), so the image has no gradient in opacity or scale: here R40's primary blocks (alpha, u) are zero and
its g is 0 by construction; only the position set carries a correction. The dry run checks R40's mechanics; the
estimator itself is checked by ``test_e10_probe_pass_estimates_the_gauss_newton_blocks`` on a differentiable stand-in.

Stages:
(0) the two notebooks ("E10 S1", "E10 S2"), built at a stand-in pin: titles, the lanes of ``kaggle/e10_sessions.json``,
    the pinned checkout and its assertion, every code cell compiling;
(1) the job on "counter" (session S2): four processes, each writing ``c3dgs``, ``ogc_gram`` and the four cells (24
    rows), every row ok with bytes and protocol ii; the cells' labels are their source rows'; the sanity line in every
    process's fork report; R40 after the processes: ``gn10_r40_counter.json`` with the model unchanged, no test view,
    the primary, fixed-ridge and split-half readings and the xyz set, and the record deleted.

    python bench/gn/dryrun/dryrun_gn_e10.py

Scratch files go to a fresh temp directory, deleted on exit; GN_DRYRUN_KEEP=1 keeps it. Never run it alongside the
pytest gate.
"""

import atexit
import contextlib
import copy
import csv
import io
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
import e5_data as ed  # noqa: E402
import e5_scenes as es  # noqa: E402
import gn_e3p_scene as e3pjob  # noqa: E402
import gn_e4p_scene as e4pjob  # noqa: E402
import gn_e10_scene as job  # noqa: E402
import tilequant_run4 as r4  # noqa: E402
import tilequant_run5 as r5  # noqa: E402

ROOT = tempfile.mkdtemp(prefix="gn10_dry_")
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
SCENES = ["counter"]  # one stand-in gate scene
CFG_SET = {"counter": "images_2"}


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


DB_PARSED = []


def fake_build_runner(args, splats):
    parser = None
    if es.DATASET.get(getattr(args, "scene", "")) == "db":  # 17 j: the runner's parser on the db/<scene> layout
        (w, h), poses = fake_db.read_colmap_bin(os.path.join(args.data_dir, "sparse", "0"))
        names = sorted(poses)
        assert names == NAMES and (w, h) == (W, H), (names, w, h)
        parser = types.SimpleNamespace(image_names=names, camtoworlds=np.stack([poses[n] for n in names]))
        DB_PARSED.append(args.scene)
    return FakeInriaRunner(args.work_dir, splats, parser), 30000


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


# INRIA's archive, as a local stand-in for the seven scenes; its pins replace note i's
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

# the datasets: MipNeRF360 and truck laid out as their downloaders leave them; Deep Blending only in a local zip
DATA_ROOT = os.path.join(ROOT, "data")
GT_RUNNER = FakeInriaRunner(os.path.join(ROOT, "gt_runner"), MODEL)
GT_JPEGS = []
for img in GT_RUNNER.gt:
    import io

    b = io.BytesIO()
    Image.fromarray((img.numpy() * 255).round().astype(np.uint8)).save(b, format="JPEG", quality=92)
    GT_JPEGS.append(b.getvalue())
DB_ZIP = os.path.join(ROOT, "tandt_db.zip")
fake_db.make_db_zip(DB_ZIP, {s: (W, H, len(NAMES)) for s in es.DB_META},
                    views={s: (NAMES, [c.numpy().astype(np.float64) for c in CAMS]) for s in es.DB_META},
                    images={s: GT_JPEGS for s in es.DB_META})
DB_OPENED = []


def local_db(url):
    assert url == ed.TANDT_ZIP, url
    DB_OPENED.append(url)
    return zipfile.ZipFile(DB_ZIP)


ed._remote = local_db


def place_data(scene):
    dd = os.path.join(DATA_ROOT, scene)
    if es.DATASET[scene] == "db" or os.path.exists(os.path.join(dd, r4.DATA_MARKER)):
        return
    for sub in {"images", CFG_SET[scene]}:
        os.makedirs(os.path.join(dd, sub), exist_ok=True)
        for name, b in zip(NAMES, GT_JPEGS):
            open(os.path.join(dd, sub, name), "wb").write(b)
    fake_db.write_colmap_bin(os.path.join(dd, "sparse", "0"), W, H, NAMES, [c.numpy() for c in CAMS])
    r4.write_json(os.path.join(dd, r4.DATA_MARKER), {"url": "dryrun", "files": 0, "bytes": 0})


for s in SCENES:
    place_data(s)

# git, pip and C3DGS as E5p's dry run answers them; OGC's clone is real; failures by FAIL
FAIL = {"oom": [], "marker": [], "timeout": []}  # oom: (scene, attempt, device); marker, timeout: (scene, attempt)
CALLS = []


def in_scene(scene, cmd):
    """The scene as a whole path component of the command (``room`` is not ``playroom``)."""
    return re.search(r"[\\/]" + re.escape(scene) + r"[\\/]", cmd) is not None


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
    elif "e3q_c3dgs_run.py" in cmd or "e10_run.py" in cmd or "npz2ply.py" in cmd:
        real = [sys.executable] + argv_[1:]
    for scene, key in FAIL["marker"]:
        if "e3q_c3dgs_run.py" in cmd and key in cmd and in_scene(scene, cmd):
            return {"cmd": cmd, "cwd": cwd, "returncode": 1, "time_s": 0.01, "tail": ["ERROR: failed (dry run)"],
                    "output_lines": 1, "_text": "ERROR: failed (dry run)\n"}
    if real is not None:
        e = {**os.environ, "E3R_FAKE_KAGGLE": os.path.join(REPO, "kaggle"), **(env or {})}
        for scene, key, dev in FAIL["oom"]:
            if key in cmd and in_scene(scene, cmd) and "e3q_c3dgs_run.py" in cmd and f"--data_device {dev}" in cmd:
                e["E3R_FAKE_OOM"] = dev
        p = subprocess.run(real, cwd=cwd, capture_output=True, text=True, env=e)
        text, code = p.stdout + p.stderr, p.returncode
        for scene, key in FAIL["timeout"]:  # Note 4 b: the run went on until the deadline's timeout ended it
            if "e3q_c3dgs_run.py" in cmd and key in cmd and in_scene(scene, cmd):
                assert timeout is not None and timeout < 4 * 3600, timeout
                code, text = "timeout", text + "TimeoutExpired (dry run)\n"
    return {"cmd": cmd, "cwd": cwd, "returncode": code, "time_s": 0.01, "tail": text.splitlines()[-60:],
            "output_lines": len(text.splitlines()), "_text": text}


c3.run_command = fake_run_command
job.K_DEFAULT = e4pjob.K_DEFAULT = 16

# stand-in noise: every row of the seed-1 process gets a small deterministic protocol ii offset
_measure = e4pjob.measure_npz


def noisy_measure(ctx, label, npz, with_fidelity=True):
    m = _measure(ctx, label, npz, with_fidelity=with_fidelity)
    if "j0_p1_" in label and m.get("eval_ii"):
        row = label.split("_a", 1)[1].split("_", 1)[1]
        m["eval_ii"] = {**m["eval_ii"], "psnr": m["eval_ii"]["psnr"] + 0.002 * (1 + sum(map(ord, row)) % 5)}
    return m


e4pjob.measure_npz = noisy_measure

# the Kaggle image per session (Note 2 C6)
ENV = {"S1": dict(python="3.13.15", torch="2.11.0+cu128", torch_cuda="12.8", cudnn=91900,
                  nvidia_smi="Tesla T4, 580.178.04, 15360 MiB"),
       "S2": dict(python="3.13.16", torch="2.11.1+cu128", torch_cuda="12.8", cudnn=91900,
                  nvidia_smi="Tesla T4, 580.178.04, 15360 MiB"),
       "S3": dict(python="3.13.16", torch="2.11.1+cu128", torch_cuda="12.8", cudnn=91900,
                  nvidia_smi="Tesla T4, 580.182.01, 15360 MiB")}


def argv(work, scene, session, **over):
    a = {"--scene": scene, "--session": session, "--data_root": DATA_ROOT,
         "--inria_dir": os.path.join(work, "e10_inria", scene), "--inria_url": f"file://{ARCHIVE}",
         "--c3dgs_dir": os.path.join(work, "c3dgs"), "--gn_cache_dir": os.path.join(work, "cache"),
         "--work_dir": os.path.join(work, "gn10_work", scene), "--out_dir": os.path.join(work, "gn10"),
         "--examples_dir": os.path.join(REPO, "examples"), "--python": "PY", "--commit": "dryrun", "--reserve_s": "0",
         "--keep_data": None, "--ogc_dir": os.path.join(os.path.dirname(work), "tmp", f"ogc_{scene}"),
         "--ogc_device": "cpu", "--ogc_dataset_root": DATASET_ROOT}
    a.update(over)
    out = []
    for k, v in a.items():
        out.append(k)
        if v is not None:
            out.append(v)
    return out


def rows_of(work, scene):
    p = os.path.join(work, "gn10", f"gn5_results_{scene}.csv")
    return {r["config"]: r for r in csv.DictReader(open(p, newline=""))} if os.path.exists(p) else {}


def meta_of(work, scene):
    return json.load(open(os.path.join(work, "gn10", f"gn5_meta_{scene}.json")))


def n_wrapper_calls():
    return sum("e10_run.py" in c for c in CALLS)


t_start = time.time()
import build_gn_e10_bench as b10  # noqa: E402

PLAN = json.load(open(os.path.join(REPO, "kaggle", "e10_sessions.json")))["sessions"]
assert {k: v["lanes"] for k, v in PLAN.items()} == {"S1": [["drjohnson", "playroom", "truck"]],
                                                    "S2": [["kitchen", "room", "bonsai", "counter"]]}, PLAN

# (0) the notebooks, at a stand-in pin
PIN = "d0d0d0d0"
for s_ in PLAN:
    p_ = os.path.join(ROOT, f"gn_e10_bench_{s_}.ipynb")
    b10.build(p_, s_, PIN)
    nb = json.load(open(p_))
    md0 = nb["cells"][0]["source"]
    assert md0.startswith(f"# E10 {s_}") and f"Kaggle notebook title: **E10 {s_}**" in md0 and PIN in md0, s_
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        compile(c, "<cell>", "exec")
    allc = "\n".join(code)
    for tok in (f'PIN = "{PIN}"', "checkout -q {PIN}", "assert COMMIT.startswith(PIN)", "gn_e10_scene.py",
                'BUNDLE = f"{WORK}/E10_bundle_{SESSION}"', '"e10": True'):
        assert tok in allc, (s_, tok)
    assert "gn_e5_scene" not in allc, s_
print("(0) E10's two session notebooks: titles, lanes (S1 drjohnson, playroom, truck; S2 kitchen, room, bonsai, "
      "counter), the pin, its checkout and assertion, E10's job and bundle, every code cell compiling: ok")

# (1) the job on the stand-in counter (session S2)
work = os.path.join(ROOT, "S2", "working")
e3pjob.environment = lambda: dict(ENV["S2"])
assert job.main(["--build_only", "--python", "PY", "--c3dgs_dir", os.path.join(work, "c3dgs"),
                 "--out_dir", os.path.join(work, "gn10")]) == 0
class _Tee(io.StringIO):  # the job's log lines (the notebook's progress filter prints the "[scene] ..." lines)
    def write(self, t):
        sys.__stdout__.write(t)
        return super().write(t)


_tee = _Tee()
with contextlib.redirect_stdout(_tee):
    rc = job.main(argv(work, "counter", "S2"))
log_txt = _tee.getvalue()
assert rc == 0, rc
rows = rows_of(work, "counter")
want = ["uncompressed"] + job.wanted_configs()
missing = {c: (rows.get(c) or {}).get("reason") for c in want if (rows.get(c) or {}).get("status") != "ok"}
assert not missing, missing
for c in want[1:]:
    assert float(rows[c]["npz_bytes"]) > 0 and float(rows[c]["PSNR_ii"]) > 0, c
m = meta_of(work, "counter")
assert m["done"], (m.get("missing_or_failed"), m.get("r40"))
assert n_wrapper_calls() == 4, n_wrapper_calls()
for key, pr in m["processes"].items():
    k = str(pr["final_attempt"])
    fk = pr["fork"][k]
    s_ = (fk.get("e10") or {}).get("sanity")
    assert s_ and set(s_["pairs"]) == {"e10_oo_vs_ogc_gram", "e10_cc_vs_c3dgs"}, (key, fk.get("e10"))
    for name, p_ in s_["pairs"].items():
        assert p_["d_rel"] is not None and math.isfinite(p_["d_rel"]) and p_["d_rel"] >= 0, (key, name, p_)
    assert not pr["attempts"][-1]["checks_failed"], (key, pr["attempts"][-1]["checks_failed"])
    assert pr["attempts"][-1]["primary_missing"] is False, key
r40 = json.load(open(os.path.join(work, "gn10", "gn10_r40_counter.json")))
assert r40["model_unchanged"] and r40["train_test_overlap"] == 0 and r40["n_train_views"] == len(TRAIN_IDX), r40
assert r40["probes"] == 64 and r40["geometry_qa_read_at"] == "c3dgs_save", r40["geometry_qa_read_at"]
for part in ("primary", "half_A", "half_B"):
    for rd in ("primary", "fixed_0.001", "fixed_0.01"):
        x_ = r40[part][rd]
        assert x_["rho_e"] is not None and math.isfinite(x_["rho_e"]) and "n_negative_eSe" in x_, (part, rd, x_)
        cx = x_["consistent"]
        assert 0.0 <= cx["rho_e"] <= 1.0 + 1e-9 and 0.0 <= cx["f"] <= 1.0 + 1e-9, (part, rd, cx)
assert r40["xyz"]["computed"] and set(r40["xyz"]["readings"]) == {"primary", "fixed_0.001", "fixed_0.01"}
assert r40["primary"]["primary"]["Delta"] == 0.0  # the toy renderer: no opacity or scale gradient (see the docstring)
gn_, bc_ = r40["grad_norms"], r40["blocks_check"]  # report only: the smoke check's record is written
assert set(gn_) == {"colour", "opacity", "log_scaling_factor_u", "xyz"}, gn_
assert gn_["colour"]["rms_all"] > 0 and gn_["xyz"]["rms_all"] > 0, gn_  # the toy renderer's live gradients
for nm in ("opacity", "log_scaling_factor_u"):  # detached blending: zero or absent here, by construction
    assert gn_[nm]["n_none"] == gn_[nm]["n_probe_views"] or gn_[nm]["rms_all"] == 0.0, (nm, gn_[nm])
assert bc_["finite"] and not bc_["nonzero"], bc_  # on the GPU (gsplat's rasterizer) the smoke check wants nonzero
for tok in ("R40: training-view guard installed (runner.valset, protocol ii views, the harness's evaluation (eval_views))",
            "R40 gradient norms", "R40 blocks: finite True, nonzero False", "negative e^T S e on", "probe-consistent g"):
    assert tok in log_txt, (tok, log_txt[-2000:])
assert "Forbidden" not in log_txt
assert r40["xyz"]["readings"]["primary"]["Delta"] > 0  # the position set's correction runs through the same path
assert not os.path.exists(os.path.join(work, "gn10_work", "counter", "r40_record.pt"))
assert m["r40"]["ok"]
p = r40["primary"]["primary"]
print(f"(1) the job on the stand-in counter: 4 processes x 6 rows (c3dgs, ogc_gram, e10_cc, e10_co, e10_oc, e10_oo) "
      f"all ok with bytes and protocol ii, the fork's checks held, the sanity line in every process; R40 after the "
      f"processes: model unchanged, no test view, {r40['n_colour_quantized']} colour-quantized splats, declared rho_e "
      f"{p['rho_e']:.4f} (negative e^T S e on {p['n_negative_eSe']}), probe-consistent rho_e "
      f"{p['consistent']['rho_e']:.4f}, g {p['g_db']}, the xyz set, the record deleted: ok")
print(f"E10 dry run: ok in {time.time() - t_start:.0f} s")
