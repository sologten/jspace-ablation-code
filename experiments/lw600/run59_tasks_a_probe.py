"""lw600 Run 59 (43-Task Comparison on J++, Batch A): 14 tasks across 6 base harnesses on Qwen3.6-27B with the J++ lens.
App lw600-r59-tasks-a:
  1. jabl_ablation  (6 tasks: odd_one_out, mc_mmlu, cola, sentiment, extractive, analogy; 29-59)
  2. jabl_e2l       (1 task: Number fact; 29-59)
  3. run20_bc       (4 tasks: True property A/B, Two-step chat A/B, Two-step chat verify, Two-step chat w/ hint; 29-59)
  4. run14b         (1 task: Compare two named things A/B; 29-59)
  5. run21          (1 task: 3-step story chain; 29-59)
  6. run16          (1 task: Arithmetic; 29-59)

All base modules are imported unchanged in memory with Modal hidden; only the qwen27 lens spec is swapped to JPP with a load recorder,
and tags are set to _r59jpp so no earlier volume directory is touched.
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
REF = "/root/lw600_ref"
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
    app = modal.App(os.environ.get("LW600_APP59_TA", "lw600-r59-tasks-a"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    def _base_img():
        return (
            modal.Image.debian_slim(python_version="3.11")
            .apt_install("git")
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
            .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
            .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        )

    # Image 1: paper_A/jabl scripts
    img_jabl = (
        _base_img()
        .add_local_file(str(WS / "paper_A" / "jabl" / "run_ablation_methods_all.py"), "/root/run_ablation_methods_all.py")
        .add_local_file(str(WS / "paper_A" / "jabl" / "run_lowcos_benchmark.py"), "/root/run_lowcos_benchmark.py")
        .add_local_file(str(WS / "paper_A" / "jabl" / "run_e2l_chat_and_int_check.py"), "/root/run_e2l_chat_and_int_check.py")
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "lens-eval-multihop.json"), "/root/data/lens-eval-multihop.json")
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "probe-swap.json"), "/root/data/probe-swap.json")
    )

    # Image 2: lw600 runs 20, 14b, 21, 16 (shared superset of code + data files)
    img_lw = (
        _base_img()
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(V1 / "data" / "induced_v1.json"), "/root/data/induced_v1.json")
        .add_local_file(str(WS / "experiments/lw600/data/anomia_items_v1.json"), "/root/lw600_items/anomia_items_v1.json")
        .add_local_file(str(WS / "experiments/lw600/data/run9a_fictional_v1.json"), "/root/lw600_items/run9a_fictional_v1.json")
        .add_local_file(str(WS / "experiments/lw600/data/run16_items_v1.json"), "/root/lw600_items/run16_items_v1.json")
        .add_local_file(str(WS / "experiments/lw600/data/run20_th_keep.json"), "/root/lw600_items/run20_th_keep.json")
        .add_local_file(str(WS / "experiments/lw600/data/run14_items_v1.json"), "/root/lw600_items/run14_items_v1.json")
        .add_local_file(str(WS / "experiments/lw600/data/run21_items_v1.json"), "/root/lw600_items/run21_items_v1.json")
        .add_local_file(str(WS / "paper_A/results/qwen27_necessity_disc.json"), f"{REF}/qwen27_necessity_disc.json")
        .add_local_file(str(WS / "paper_A/data/mu_qwen27.npy"), f"{REF}/mu_qwen27.npy")
    )
    for _s in range(4):
        img_lw = img_lw.add_local_file(
            str(V1 / "results/raw/qwen27/jablate/default" / f"raw_s{_s}of4.npz"),
            f"{REF}/studyc/qwen27/raw_s{_s}of4.npz",
        )
    for _f in (
        "lesion_formats.py", "lesion_answers.py", "lesion_anomia.py", "run9c_lesion.py", "run9d_lesion.py",
        "run19_ll_operator.py", "run20_chatmu.py", "run14b_meta.py", "run21_chain.py", "run16_mhanomia.py",
    ):
        img_lw = img_lw.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")

    def _kw(image, timeout: int) -> dict:
        return dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                    timeout=timeout, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)

    @app.function(**_kw(img_jabl, 1200))
    def jabl_ablation() -> dict:
        t0 = time.time()
        M = _imp("jabl_ablation_imp59", "/root/run_ablation_methods_all.py")
        loads = []
        M.MODELS[MODEL_KEY]["jpp"] = (JPP[0], JPP[1], list(JPP[2]))
        orig = M._load_lens

        def _rec(repo, filename, revisions):
            out = orig(repo, filename, revisions)
            loads.append({"repo": str(repo), "file": str(filename), "rev": str(out[1])})
            return out

        M._load_lens = _rec
        out = M._run_model(MODEL_KEY, "jpp", hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"jabl_ablation: J++ not loaded: {loads}")
        out["run59"] = {"test": "jabl_ablation", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_jabl, 1200))
    def jabl_e2l() -> dict:
        t0 = time.time()
        if "/root" not in sys.path:
            sys.path.insert(0, "/root")
        M = _imp("jabl_e2l_imp59", "/root/run_e2l_chat_and_int_check.py")
        loads = []
        M.MODELS[MODEL_KEY]["jlens"] = (JPP[0], JPP[1], list(JPP[2]))
        # Patch base._load_lens used inside run_e2l_chat_and_int_check
        import run_ablation_methods_all as base
        orig = base._load_lens

        def _rec(repo, filename, revisions):
            out = orig(repo, filename, revisions)
            loads.append({"repo": str(repo), "file": str(filename), "rev": str(out[1])})
            return out

        base._load_lens = _rec
        out = M._run_model(MODEL_KEY, hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"jabl_e2l: J++ not loaded: {loads}")
        out["run59"] = {"test": "jabl_e2l", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1800))
    def run20_bc(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run20_imp59", f"{CODE}/run20_chatmu.py")
        out = P._run20(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run20: J++ not loaded: {loads}")
        out["run59"] = {"test": "run20_bc", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1200))
    def run14b(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run14b_imp59", f"{CODE}/run14b_meta.py")
        out = P._run14b(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run14b: J++ not loaded: {loads}")
        out["run59"] = {"test": "run14b", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1200))
    def run21(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run21_imp59", f"{CODE}/run21_chain.py")
        out = P._run21(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run21: J++ not loaded: {loads}")
        out["run59"] = {"test": "run21", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out

    @app.function(**_kw(img_lw, 1200))
    def run16(cfg_json: str) -> dict:
        t0 = time.time()
        R2 = _lesion_formats()
        loads = []
        jpp_patch_r2(R2, loads)
        P = _imp("run16_imp59", f"{CODE}/run16_mhanomia.py")
        out = P._run16(MODEL_KEY, "run", json.loads(cfg_json), hf_vol, res_vol)
        if not loads or loads[-1]["file"] != JPP[1]:
            raise RuntimeError(f"run16: J++ not loaded: {loads}")
        out["run59"] = {"test": "run16", "lens_loads": loads, "wall_s_59": time.time() - t0}
        return out
