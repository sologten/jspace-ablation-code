"""lw600 Run 58b: the two-step test of Run 53c on the J++ lens of Ayonrinde and Lindsey (2026), Qwen3.6-27B.
One app lw600-r58b (env LW600_APP58B) with a smoke and a production function:
  twostep_smoke / twostep   the two-step test of Run 53c (run53c_probe._run53c)

The base probe run53c_probe.py is imported unchanged, with Modal hidden, from a copy in the image (the files Run 53c's image holds, plus
run53c_probe.py itself). The base function runs as it ran. Unchanged: Run 53c's harness (Run 53b's insertions and Run 53c's fix and end-of-call
shuffle, as patched by run53c_probe), its items, foils, class means, batches, edits, bands, seeds and the time limits inside the container.
Run 58b changes these things and no others, in memory, in the container, for the one call:
 (1) The lens, the ONE change to what is computed. The harness loads its lens with OLD = import_old(cfg.get("old_path")),
     spec = OLD.MODELS[model_key] and OLD._load_lens(*spec["jlens"]), where import_old is run34_probe's and caches the old script by path in
     run34_probe._OLD. The wrapper calls P34.import_old() first (the same path, so the same cached module the harness then gets), sets
     OLD.MODELS["qwen27"]["jlens"] to the J++ spec JPP in place and wraps OLD._load_lens by a recorder that passes every call through unchanged
     and notes (repository, file, revision). Model id and every other field of the spec are untouched. The call fails after the base function
     returns if no lens load was recorded or the last lens loaded is not the J++ file.
 (2) The conditions. cfg "conds53" must be exactly CONDS: clean, HEAVY|L0mean, HEAVY|rand_raw, HEAVY|L0zero (the harness's own cfg key; it
     replaces the default order).
 (3) The results directory. The cfg tag must contain "_r58" (the launcher sends "_r58jpp"), so the harness writes
     /lw600/run34/qwen27/<stage>_r58jpp/results.json on the volume paperA-results. No earlier directory has that name. cfg "old_path" and "paths"
     are refused, so the old script and every path are the image's.
 (4) Smoke only: the launcher passes full_clean False. The clean check on all items does not use the lens and was done in Run 53b.
The result gains "run58b": the lens spec, the recorded lens loads, the sha256 of every code file used, the base file and function, and the
in-memory changes made. Launcher: run58b_launch.py. CPU test: run58b_cputest.py.
Pre-registration: LW600_prereg_run58_addendum2.md (written before any call of Run 58b). Analysis: run58b_analyze.py.
"""
from __future__ import annotations

import hashlib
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
CODE = "/root/lw600_code"
MODEL_KEY = "qwen27"
TAG_MARK = "_r58"
JPP = ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"])
STAGES = ("smoke", "run")
CONDS = ["clean", "HEAVY|L0mean", "HEAVY|rand_raw", "HEAVY|L0zero"]
BASE = {"file": "run53c_probe.py", "fn": "_run53c"}
# code files of the chain: Run 53c's image under CODE, then run53c_probe.py, then this file
CHAIN_FILES = ["run34_probe.py", "run34b_probe.py", "run46_probe.py", "run48_probe.py", "run52_probe.py", "run52b_probe.py", "run53_probe.py",
               "run53b_probe.py", "run53c_probe.py", "lesion_formats.py", "run58b_probe.py"]
# Modal timeouts in seconds
TIMEOUT = {"smoke": 420, "run": 900}
STARTUP_TIMEOUT_S = 90


def _imp(modname: str, fname: str):
    """a base probe as a module, from CODE in the container or beside this file, Modal hidden while it is executed (its Modal block is skipped)"""
    p = f"{CODE}/{fname}" if os.path.exists(f"{CODE}/{fname}") else str(_HERE.parent / fname)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location(modname, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P53C = _imp("run53c_probe_imp58b", BASE["file"])
P53 = P53C.P53
P34 = P53C.P34  # owns import_old and its cache _OLD; the patched harness is executed in P34.__dict__


def jpp_patch(OLD, loads: list) -> dict:
    """set the lens spec of MODEL_KEY to JPP in place and wrap OLD._load_lens by a recorder; returns the spec as it was"""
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


def _code_path(f: str) -> str:
    if f == _HERE.name:
        return str(_HERE)
    return f"{CODE}/{f}" if os.path.exists(f"{CODE}/{f}") else str(_HERE.parent / f)


def _sha(names) -> dict:
    out = {}
    for f in names:
        p = _code_path(f)
        if os.path.exists(p):
            out[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def check_call(model_key: str, stage: str, cfg: dict) -> None:
    if model_key != MODEL_KEY:
        raise RuntimeError(f"Run 58b is for {MODEL_KEY} only, got {model_key!r}")
    if stage not in STAGES:
        raise RuntimeError(f"stage must be one of {STAGES}, got {stage!r}")
    if TAG_MARK not in str(cfg.get("tag", "")):
        raise RuntimeError(f"cfg tag must contain {TAG_MARK!r} so that no earlier results directory is written (got {cfg.get('tag')!r})")
    if cfg.get("conds53") != CONDS:
        raise RuntimeError(f"cfg conds53 must be exactly {CONDS}, got {cfg.get('conds53')!r}")
    for k in ("old_path", "paths"):
        if k in cfg:
            raise RuntimeError(f"cfg {k!r} is refused (the old script and every path are the image's)")


def _run58b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    check_call(model_key, stage, cfg)
    t0 = time.time()
    OLD = P34.import_old()  # the module the harness's import_old(cfg.get("old_path")) returns, from the cache P34._OLD
    loads: list = []
    before = jpp_patch(OLD, loads)
    out = getattr(P53C, BASE["fn"])(model_key, stage, cfg, hf_vol, res_vol)
    if not loads or loads[-1]["file"] != JPP[1]:
        raise RuntimeError(f"Run 58b: the lens loaded was not the J++ file: {loads}")
    out["run58b"] = {"test": "twostep", "base_file": BASE["file"], "base_fn": BASE["fn"], "lens_spec": [JPP[0], JPP[1], list(JPP[2])],
                     "lens_loads": loads, "changes": {"lens": {"before": before, "after": [JPP[0], JPP[1], list(JPP[2])]}, "conds53": list(CONDS)},
                     "code_sha256": _sha(CHAIN_FILES), "wall_s_58b": time.time() - t0}
    return out


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP58B", "lw600-r58b"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    # Run 53c's image, layer for layer, plus run53c_probe.py under CODE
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
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "lens-eval-multihop.json"), P34.PATHS34["mh"])
        .add_local_file(str(V1 / "src" / "jsp" / "data" / "probe-swap.json"), P34.PATHS34["ps"])
        .add_local_file(str(WS / P34.OLD_REL), P34.PATHS34["old"])
        .add_local_file(str(WS / P34.OLD_RES_REL), P34.PATHS34["old_res"])
        .add_local_file(str(WS / P34.ITEMS22_REL), P34.PATHS34["items22"])
        .add_local_file(str(WS / P53.FOILS_REL), P53.PATHS53["foils"])
        .add_local_file(str(WS / P53.CHECKED_REL), P53.PATHS53["checked"])
        .add_local_file(str(_HERE.parent / "run34_probe.py"), f"{CODE}/run34_probe.py")
        .add_local_file(str(_HERE.parent / "run34b_probe.py"), f"{CODE}/run34b_probe.py")
        .add_local_file(str(_HERE.parent / "run46_probe.py"), f"{CODE}/run46_probe.py")
        .add_local_file(str(_HERE.parent / "run48_probe.py"), f"{CODE}/run48_probe.py")
        .add_local_file(str(_HERE.parent / "run52_probe.py"), f"{CODE}/run52_probe.py")
        .add_local_file(str(_HERE.parent / "run52b_probe.py"), f"{CODE}/run52b_probe.py")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "run53_probe.py"), f"{CODE}/run53_probe.py")
        .add_local_file(str(_HERE.parent / "run53b_probe.py"), f"{CODE}/run53b_probe.py")
        .add_local_file(str(_HERE.parent / "run53c_probe.py"), f"{CODE}/run53c_probe.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    def _kw(stage: str) -> dict:
        return dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=TIMEOUT[stage],
                    startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)

    def _call(want_stage: str, model_key: str, stage: str, cfg_json: str) -> dict:
        if stage != want_stage:
            raise RuntimeError(f"this function runs stage {want_stage!r} only, got {stage!r}")
        out = _run58b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = TIMEOUT[want_stage]
        return out

    @app.function(**_kw("smoke"))
    def twostep_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58b twostep, smoke: Run 53c's two-step test on the J++ lens, the base run's smoke subset, no full clean check"""
        return _call("smoke", model_key, stage, cfg_json)

    @app.function(**_kw("run"))
    def twostep(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58b twostep, production: Run 53c's two-step test on the J++ lens (clean, HEAVY L0 mean, its random control, L0 zero)"""
        return _call("run", model_key, stage, cfg_json)
