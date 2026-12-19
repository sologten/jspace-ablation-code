"""lw600 Run 59 (43-Task Comparison on J++, Batch B): 16 tasks across 6 base harnesses on Qwen3.6-27B with the J++ lens.
App lw600-r59-tasks-b:
  1. run50b  (1 task: Matrix puzzle MC; 28-59)
  2. run55   (3 tasks: Statement true/false, First letter Y/N, Write first letter; 28-59)
  3. run49   (4 tasks: Sentence aphasia Y/N, Repeat, Word def 6-choice, Connected text 3-5 sentences; 28-59)
  4. run52c  (1 task: Name middle entity hop1 SAID8; 28-59)
  5. run51   (3 tasks: Picture yes/no, Picture 4-choice, Name drawing; 28-59)
  6. run6c   (4 tasks: Experiential Q, Stream of consciousness, Other's experience, Short story; 29-59)

All base modules are imported unchanged in memory with Modal hidden; only qwen27's lens spec is swapped to JPP with a load recorder,
arms are restricted to the heavy-band arms needed for Appendix B, and tags are set to _r59jpp so no earlier volume directory is touched.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
CODE = "/root/lw600_code"
MODEL_KEY = "qwen27"
JPP = ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"])
STARTUP_TIMEOUT_S = 90


def _imp(modname: str, path: str):
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


def _lesion_formats(code_dir: str = CODE):
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_formats as R2
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2


def jpp_patch_r2(R2, loads: list) -> None:
    R2.MODELS[MODEL_KEY]["jlens"] = (JPP[0], JPP[1], list(JPP[2]))
    orig = R2._load_lens

    def _rec(repo, filename, revisions):
        out = orig(repo, filename, revisions)
        loads.append({"repo": str(repo), "file": str(filename), "rev": str(out[1])})
        return out

    R2._load_lens = _rec


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP59_TB", "lw600-r59-tasks-b"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    data51_vol = modal.Volume.from_name("lw600-r51-data", create_if_missing=True)
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    def _base_img(extra_pip=(), extra_apt=()):
        img = (
            modal.Image.debian_slim(python_version="3.11")
            .apt_install("git", *extra_apt)
            .pip_install(
                "torch==2.15.0",
                "transformers==5.23.0",
                "huggingface_hub",
                "accelerate",
                "safetensors",
                "numpy",
                "scipy",
                "scikit-learn",
                "pyyaml",
            )
            .pip_install("git+https://github.com/anthropics/jacobian-lens.git")
            .pip_install("wordfreq==3.1.1")
        )
        if extra_pip:
            img = img.pip_install(*extra_pip)
        return img.env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"}).add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")

    # Image 1: run50b, run55, run49, run6c (superset of lw600 code + data)
    img_lw = (
        _base_img()
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(WS / "experiments/lw600/data/experience_prompts_v1.json"), "/root/lw600_data/experience_prompts_v1.json")
        .add_local_file(str(WS / "experiments/lw600/data/run50_rapm_items_v1.json"), "/root/lw600_items/run50_rapm_items_v1.json")
        .add_local_dir(str(WS / "references/cognitiveeval_deb6ff9/repo"), "/root/cogeval/repo")
    )
    for _f in (
        "lesion_formats.py", "lesion_answers.py", "lesion_anomia.py", "lesion_experience.py",
        "run9c_lesion.py", "run9d_lesion.py", "run16_mhanomia.py", "run19_ll_operator.py", "run20_chatmu.py", "run20c_chatmu.py",
        "run24_probe.py", "run25_probe.py", "run26_probe.py", "run27_probe.py", "run30_probe.py",
        "run35_probe.py", "run43_probe.py", "run44_probe.py", "run45_probe.py", "run49_probe.py",
        "run50_probe.py", "run50b_probe.py", "run55_probe.py", "run6c_lesion_experience.py",
    ):
        img_lw = img_lw.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    for _f in (
        "anomia_items_v1.json", "run9a_fictional_v1.json", "run16_items_v1.json", "run20c_th_keep.json",
        "run24_items_v1.json", "run49_items_v1.json", "run55_units_v1.json",
    ):
        img_lw = img_lw.add_local_file(str(_HERE.parent / "data" / _f), f"/root/lw600_items/{_f}")

    # Image 2: run52c (run34 chain)
    img_52c = (
        _base_img()
        .add_local_file(str(V1 / "src/jsp/data/lens-eval-multihop.json"), "/root/data/lens-eval-multihop.json")
        .add_local_file(str(V1 / "src/jsp/data/probe-swap.json"), "/root/data/probe-swap.json")
        .add_local_file(str(WS / "paper_A/jabl/run_fig22_replication.py"), f"{CODE}/run_fig22_replication.py")
        .add_local_file(str(WS / "paper_A/jabl/results/fig22_rep_qwen27_jlens.json"), "/root/old/fig22_rep_qwen27_jlens.json")
        .add_local_file(str(WS / "experiments/lw600/data/run22_items_v1.json"), "/root/lw600_items/run22_items_v1.json")
    )
    for _f in ("lesion_formats.py", "run34_probe.py", "run34b_probe.py", "run46_probe.py", "run48_probe.py", "run52_probe.py", "run52c_probe.py"):
        img_52c = img_52c.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")

    # Image 3: run51 (vision/drawings)
    img_51 = (
        _base_img(extra_pip=("pillow", "xlrd==2.0.1", "openpyxl", "pypdf"), extra_apt=("poppler-utils",))
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(WS / "experiments/lw600/data/run51_items_v1.json"), "/root/lw600_items/run51_items_v1.json")
    )
    for _f in (
        "lesion_formats.py", "lesion_answers.py", "run16_mhanomia.py", "run19_ll_operator.py",
        "run20_chatmu.py", "lesion_anomia.py", "run9c_lesion.py", "run9d_lesion.py", "run44_probe.py", "run51_probe.py",
    ):
        img_51 = img_51.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    for _f in ("anomia_items_v1.json", "run9a_fictional_v1.json", "run16_items_v1.json", "run20c_th_keep.json"):
        img_51 = img_51.add_local_file(str(_HERE.parent / "data" / _f), f"/root/lw600_items/{_f}")

    def _kw(image, timeout: int, extra_vols: dict | None = None) -> dict:
        vols = {"/cache": hf_vol, "/results": res_vol}
        if extra_vols:
            vols.update(extra_vols)
        return dict(image=image, gpu="H100", volumes=vols, secrets=SECRETS,
                    timeout=timeout, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)

    @app.function(**_kw(img_lw, 1800))
    def run50b(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run50b_imp59", f"{CODE}/run50b_probe.py")
        out = P._run50b("run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run50b: J++ not loaded: {loads}")
        out["run59"] = {"test": "run50b", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1800))
    def run55(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run55_imp59", f"{CODE}/run55_probe.py")
        out = P._run55(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run55: J++ not loaded: {loads}")
        out["run59"] = {"test": "run55", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1800))
    def run49(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run49_imp59", f"{CODE}/run49_probe.py")
        P.NR_ORDER = ["INTACT", "HEAVY", "HEAVY-ZERO", "CONTROL"]
        P.BAT_ORDER = ["INTACT", "HEAVY", "HEAVY-ZERO", "CONTROL"]
        out = P._run49(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run49: J++ not loaded: {loads}")
        out["run59"] = {"test": "run49", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_52c, 1200))
    def run52c(cfg_json: str) -> dict:
        t0 = time.time()
        if CODE not in sys.path:
            sys.path.insert(0, CODE)
        P = _imp("run52c_imp59", f"{CODE}/run52c_probe.py")
        P34 = P.P34
        OLD = P34.import_old()
        loads = []
        OLD.MODELS[MODEL_KEY]["jlens"] = (JPP[0], JPP[1], list(JPP[2]))
        orig = OLD._load_lens

        def _rec(repo, filename, revisions):
            out = orig(repo, filename, revisions)
            loads.append({"repo": str(repo), "file": str(filename), "rev": str(out[1])})
            return out

        OLD._load_lens = _rec
        P.C_BANDS[MODEL_KEY] = ("HEAVY",)
        out = P._run52b(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run52c: J++ not loaded: {loads}")
        out["run59"] = {"test": "run52c", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1200))
    def run20_ver(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run20c_imp59", f"{CODE}/run20c_chatmu.py")
        P.READS = {"clean": ["th_ver"], "jin|29-59|k10|chat": ["th_ver"]}
        out = P._run20(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run20_ver: J++ not loaded: {loads}")
        out["run59"] = {"test": "run20_ver", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 2400))
    def run6_heavy(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run6_imp59", f"{CODE}/lesion_experience.py")
        out = P._run6(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run6_heavy: J++ not loaded: {loads}")
        out["run59"] = {"test": "run6_heavy", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_51, 2400, {"/r51data": data51_vol}))
    def run51(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run51_imp59", f"{CODE}/run51_probe.py")
        P.PROD_ORDER = ["INTACT", "HEAVY-A", "CONTROL", "HEAVY-ZERO"]
        out = P._run51("run", json.loads(cfg_json), hf_vol, res_vol, data51_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run51: J++ not loaded: {loads}")
        out["run59"] = {"test": "run51", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1200))
    def run6c(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run6c_imp59", f"{CODE}/run6c_lesion_experience.py")
        out = P._run6c(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run6c: J++ not loaded: {loads}")
        out["run59"] = {"test": "run6c", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out
