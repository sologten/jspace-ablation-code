"""lw600 Run 59 (Harder Pairs on J++): Run 57b on Qwen3.6-27B with the J++ lens of Ayonrinde and Lindsey (2026).
One app lw600-r59-pairs with two functions:
  pairs_smoke / pairs   Run 57b (run57b_probe._run57b) with the J++ lens swapped in memory.

Unchanged: run57b_probe.py, run57_probe.py, run53*/52*/48/46/34*, items, pairs, foils, arms, bands, seeds.
In-memory changes only:
 (1) OLD.MODELS["qwen27"]["jlens"] -> JPP (neuronpedia/jacobian-lens, Qwen3.6-27B_jpp_lens.pt, rev main), with load recorder.
 (2) Result tags inside _run57b: "_r57bp" -> "_r59jppp" and "_r57b" -> "_r59jpp", so Run 57b's volume dirs are untouched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"
MODEL_KEY = "qwen27"
JPP = ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"])
TIMEOUT = {"smoke": 900, "run": 3600}
STARTUP_TIMEOUT_S = 90


def _load_p57b_patched():
    p = f"{CODE}/run57b_probe.py" if os.path.exists(f"{CODE}/run57b_probe.py") else str(_HERE.parent / "run57b_probe.py")
    src = open(p, encoding="utf-8").read()
    assert src.count('tag="_r57bp"') == 1, "expected tag=_r57bp once in run57b_probe.py"
    assert src.count('tag="_r57b"') == 1, "expected tag=_r57b once in run57b_probe.py"
    src2 = src.replace('tag="_r57bp"', 'tag="_r59jppp"').replace('tag="_r57b"', 'tag="_r59jpp"')
    mod = types.ModuleType("run57b_probe_imp59")
    mod.__file__ = p
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        exec(compile(src2, p, "exec"), mod.__dict__)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    mod.SRC57B_SHA = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return mod


P57B = _load_p57b_patched()
P57 = P57B.P57
P53 = P57B.P53
P34 = P57B.P34
ITEMS = P57B.ITEMS
DATA57 = P57B.DATA57


def jpp_patch(OLD, loads: list) -> dict:
    spec = OLD.MODELS[MODEL_KEY]
    before = {"jlens": [spec["jlens"][0], spec["jlens"][1], list(spec["jlens"][2])], "model_id": spec.get("model_id")}
    spec["jlens"] = (JPP[0], JPP[1], list(JPP[2]))
    orig = OLD._load_lens

    def _load_lens_recorded(repo, filename, revisions):
        out = orig(repo, filename, revisions)
        loads.append({"repo": str(repo), "file": str(filename), "rev": str(out[1])})
        return out

    OLD._load_lens = _load_lens_recorded
    return before


def _run59_pairs(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    if model_key != MODEL_KEY:
        raise RuntimeError(f"Run 59 pairs is for {MODEL_KEY} only, got {model_key!r}")
    t0 = time.time()
    OLD = P34.import_old()
    loads: list = []
    before = jpp_patch(OLD, loads)
    out = P57B._run57b(model_key, stage, cfg, hf_vol, res_vol)
    if not loads or any(x["file"] != JPP[1] for x in loads):
        raise RuntimeError(f"Run 59 pairs: lens loaded was not J++: {loads}")
    out["run59_pairs"] = {
        "test": "harder_pairs",
        "base_file": "run57b_probe.py",
        "src57b_sha256": P57B.SRC57B_SHA,
        "lens_spec": [JPP[0], JPP[1], list(JPP[2])],
        "lens_before": before,
        "lens_loads": loads,
        "wall_s_59": time.time() - t0,
    }
    return out


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP59_PAIRS", "lw600-r59-pairs"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    PATHS34 = P34.PATHS34
    image = (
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
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "lens-eval-multihop.json"), PATHS34["mh"])
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "probe-swap.json"), PATHS34["ps"])
        .add_local_file(str(WS / P34.OLD_REL), PATHS34["old"])
        .add_local_file(str(WS / P34.OLD_RES_REL), PATHS34["old_res"])
        .add_local_file(str(WS / P34.ITEMS22_REL), PATHS34["items22"])
        .add_local_file(str(WS / P53.FOILS_REL), P53.PATHS53["foils"])
        .add_local_file(str(WS / P53.CHECKED_REL), P53.PATHS53["checked"])
    )
    for _k, _v in DATA57.items():
        image = image.add_local_file(str(_HERE.parent / "data" / _v), f"{ITEMS}/{_v}")
    for _f in ("run34_probe.py", "run34b_probe.py", "run46_probe.py", "run48_probe.py", "run52_probe.py", "run52b_probe.py", "lesion_formats.py",
               "run53_probe.py", "run53b_probe.py", "run53c_probe.py", "run53e_probe.py", "run57_probe.py", "run57b_probe.py"):
        image = image.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=TIMEOUT["smoke"], **_KW)
    def pairs_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run59_pairs(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=TIMEOUT["run"], **_KW)
    def pairs(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run59_pairs(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
