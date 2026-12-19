"""lw600 Run 58: three earlier tests on the J++ lens of Ayonrinde and Lindsey (2026), Qwen3.6-27B. Pre-registration: LW600_prereg_run58.md
(binding; written before any call). One app lw600-r58 (env LW600_APP58) with a smoke and a production function per test:
  names_smoke / names   the naming battery of Run 44 (run44_probe._run20, part B)
  avoid_smoke / avoid   naming against avoiding of Run 12a (run12a_avoid._run12a)
  swap_smoke  / swap    the exchange and its yes-or-no readers of Run 45 (run45_probe._run45)

The base probes are imported unchanged, with Modal hidden, from copies in the image (the files the base images hold, plus the base probe
itself). Each base function runs as it ran. Run 58 changes these things and no others, in memory, in the container, for the one call:
 (1) The lens. lesion_formats.MODELS["qwen27"]["jlens"] is set to the J++ spec JPP (repository, file, revisions) before the base function is
     called. The base code then loads it through its own lesion_formats._load_lens, which already reads that file's format (the runs of
     2026-11-29 in paper_A/jabl used the same loader lines). Model id and band of the spec are untouched. _load_lens is wrapped by a recorder
     that passes every call through unchanged and notes (repository, file, revision). The call fails after the base function returns if the
     last lens loaded is not the J++ file.
 (2) names only: the text-damage pass (chat-wrapped texts; flip, KL, removed norm) that Run 44 ran for the zero reset only is also run for
     the mean reset and its random control (SPEC[J]["text"] and SPEC[rs]["text"] go from "none" to "chat"). Run 44 took those two from Run 20,
     which used the J-lens, so they do not exist for J++.
 (3) The results directory. The cfg tag must contain "_r58" (the launcher sends "_r58jpp"), so the base functions write
     /lw600/run44|run12a|run45/qwen27/<stage>_r58jpp/results.json on the volume paperA-results. No earlier directory has that name.
 (4) names only: the launcher restricts the arms to clean, the mean reset (jin|29-59|k10|chat), its random control (rs|29-59|k10|chat) and
     the zero reset (jz|28-59|k10|zero) through the base function's own cfg "arms". The logit-lens arm does not depend on the lens.
Everything else (items, prompts, readers, scoring, means, bands, seeds, K, the skip rule, the time limits inside the container) is the base
run's. Each result gains "run58": the lens spec, the recorded lens loads, the sha256 of every code file used, the base file and function, and
the in-memory changes made. Launcher: run58_launch.py. CPU test: run58_cputest.py.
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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
CODE = "/root/lw600_code"
MODEL_KEY = "qwen27"
TAG_MARK = "_r58"
JPP = ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"])
STAGES = ("smoke", "run")

# base probe and function of each test
BASE = {
    "names": {"file": "run44_probe.py", "fn": "_run20"},
    "avoid": {"file": "run12a_avoid.py", "fn": "_run12a"},
    "swap": {"file": "run45_probe.py", "fn": "_run45"},
}
# code files of each base image under CODE, in the base image's order, then the base probe itself
CODE_FILES = {
    "names": ["lesion_formats.py", "lesion_answers.py", "run16_mhanomia.py", "run19_ll_operator.py", "run20_chatmu.py", "lesion_anomia.py",
              "run9c_lesion.py", "run9d_lesion.py", "run44_probe.py"],
    "avoid": ["lesion_formats.py", "lesion_answers.py", "run12a_avoid.py"],
    "swap": ["lesion_formats.py", "lesion_answers.py", "lesion_anomia.py", "run9c_lesion.py", "run9d_lesion.py", "run16_mhanomia.py",
             "run19_ll_operator.py", "run20_chatmu.py", "run24_probe.py", "run25_probe.py", "run26_probe.py", "run27_probe.py", "run30_probe.py",
             "run35_probe.py", "run43_probe.py", "run45_probe.py"],
}
# data files of each base image: (path under the workspace, path in the image)
DATA_FILES = {
    "names": [(POOL_REL, "/root/data/taskpool.json"),
              ("experiments/lw600/data/anomia_items_v1.json", "/root/lw600_items/anomia_items_v1.json"),
              ("experiments/lw600/data/run9a_fictional_v1.json", "/root/lw600_items/run9a_fictional_v1.json"),
              ("experiments/lw600/data/run16_items_v1.json", "/root/lw600_items/run16_items_v1.json"),
              ("experiments/lw600/data/run20c_th_keep.json", "/root/lw600_items/run20c_th_keep.json")],
    "avoid": [(POOL_REL, "/root/data/taskpool.json"),
              ("experiments/lw600/data/run12a_items_v1.json", "/root/lw600_items/run12a_items_v1.json")],
    "swap": [(POOL_REL, "/root/data/taskpool.json"),
             ("experiments/lw600/data/run24_items_v1.json", "/root/lw600_items/run24_items_v1.json")],
}
WORDFREQ = {"names": True, "avoid": False, "swap": True}  # the base images of Runs 44 and 45 install wordfreq, Run 12a's does not
# Modal timeouts in seconds. names and swap: the base launchers' values. avoid: the base function had 2400 s for every call.
TIMEOUT = {"names": {"smoke": 360, "run": 1230}, "avoid": {"smoke": 1200, "run": 2400}, "swap": {"smoke": 420, "run": 1260}}
STARTUP_TIMEOUT_S = 90
NAMES_TEXT_ARMS = ("J_CHAT", "RS44")  # attribute names in run44_probe of the two arms that get the text-damage pass


def _hidden_modal():
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    return real


def _restore_modal(real) -> None:
    if real is not None:
        sys.modules["modal"] = real
    else:
        sys.modules.pop("modal", None)


def _imp(modname: str, path: str):
    """a base probe as a module, Modal hidden while it is executed (its Modal block is skipped)"""
    real = _hidden_modal()
    try:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        _restore_modal(real)
    return mod


def _lesion_formats(code_dir: str):
    """lesion_formats as the base probes import it (plain import from code_dir, so sys.modules holds the one object they all use)"""
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    real = _hidden_modal()
    try:
        import lesion_formats as R2
    finally:
        _restore_modal(real)
    return R2


def jpp_patch(R2, loads: list) -> dict:
    """set the lens spec of MODEL_KEY to JPP in place and wrap R2._load_lens by a recorder; returns the spec as it was"""
    spec = R2.MODELS[MODEL_KEY]
    before = {"jlens": [spec["jlens"][0], spec["jlens"][1], list(spec["jlens"][2])], "model_id": spec["model_id"],
              "band": [int(spec["band"][0]), int(spec["band"][-1]), len(spec["band"])]}
    spec["jlens"] = (JPP[0], JPP[1], list(JPP[2]))
    orig = R2._load_lens

    def _load_lens_recorded(repo, filename, revisions):
        out = orig(repo, filename, revisions)
        loads.append({"repo": str(repo), "file": str(filename), "rev": str(out[1])})
        return out

    R2._load_lens = _load_lens_recorded
    return before


def _sha(paths) -> dict:
    return {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in paths if os.path.exists(p)}


def check_call(test: str, model_key: str, stage: str, cfg: dict) -> None:
    if test not in BASE:
        raise RuntimeError(f"unknown test {test!r}")
    if model_key != MODEL_KEY:
        raise RuntimeError(f"Run 58 is for {MODEL_KEY} only, got {model_key!r}")
    if stage not in STAGES:
        raise RuntimeError(f"stage must be one of {STAGES}, got {stage!r}")
    if TAG_MARK not in str(cfg.get("tag", "")):
        raise RuntimeError(f"cfg tag must contain {TAG_MARK!r} so that no earlier results directory is written (got {cfg.get('tag')!r})")


def _run58(test: str, model_key: str, stage: str, cfg: dict, hf_vol, res_vol, code_dir: str = CODE) -> dict:
    check_call(test, model_key, stage, cfg)
    t0 = time.time()
    R2 = _lesion_formats(code_dir)
    loads: list = []
    before = jpp_patch(R2, loads)
    base = BASE[test]
    P = _imp(base["file"][:-3] + "_imp58", f"{code_dir}/{base['file']}")
    changes = {"lens": {"before": before, "after": [JPP[0], JPP[1], list(JPP[2])]}}
    if test == "names":
        changes["text_pass"] = {}
        for attr in NAMES_TEXT_ARMS:
            arm = getattr(P, attr)
            changes["text_pass"][arm] = [P.SPEC[arm].get("text"), "chat"]
            P.SPEC[arm]["text"] = "chat"
    out = getattr(P, base["fn"])(model_key, stage, cfg, hf_vol, res_vol)
    if not loads or loads[-1]["file"] != JPP[1]:
        raise RuntimeError(f"Run 58: the lens loaded was not the J++ file: {loads}")
    out["run58"] = {"test": test, "base_file": base["file"], "base_fn": base["fn"], "lens_spec": [JPP[0], JPP[1], list(JPP[2])],
                    "lens_loads": loads, "changes": changes,
                    "code_sha256": _sha([f"{code_dir}/{f}" for f in CODE_FILES[test]] + [str(_HERE)]), "wall_s_58": time.time() - t0}
    return out


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP58", "lw600-r58"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)

    def _image(test: str):
        """the base probe's image, layer for layer, plus the base probe's own file under CODE"""
        img = (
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
        )
        if WORDFREQ[test]:
            img = img.pip_install("wordfreq==3.1.1")
        img = img.env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        img = img.add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        for rel, dst in DATA_FILES[test]:
            img = img.add_local_file(str(WS / rel), dst)
        for f in CODE_FILES[test]:
            img = img.add_local_file(str(_HERE.parent / f), f"{CODE}/{f}")
        return img

    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    IMAGES = {t: _image(t) for t in BASE}  # one image per test, shared by its smoke and production functions

    def _kw(test: str, stage: str) -> dict:
        return dict(image=IMAGES[test], gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                    timeout=TIMEOUT[test][stage], startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)

    def _call(test: str, want_stage: str, model_key: str, stage: str, cfg_json: str) -> dict:
        if stage != want_stage:
            raise RuntimeError(f"this function runs stage {want_stage!r} only, got {stage!r}")
        out = _run58(test, model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
        out["modal_timeout_s"] = TIMEOUT[test][want_stage]
        return out

    @app.function(**_kw("names", "smoke"))
    def names_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58 names, smoke: Run 44's naming battery on the J++ lens, the base run's smoke subset"""
        return _call("names", "smoke", model_key, stage, cfg_json)

    @app.function(**_kw("names", "run"))
    def names(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58 names, production: Run 44's naming battery on the J++ lens (clean, mean reset, random control, zero reset)"""
        return _call("names", "run", model_key, stage, cfg_json)

    @app.function(**_kw("avoid", "smoke"))
    def avoid_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58 avoid, smoke: Run 12a's naming against avoiding on the J++ lens, six passages per category"""
        return _call("avoid", "smoke", model_key, stage, cfg_json)

    @app.function(**_kw("avoid", "run"))
    def avoid(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58 avoid, production: Run 12a's naming against avoiding on the J++ lens, every arm"""
        return _call("avoid", "run", model_key, stage, cfg_json)

    @app.function(**_kw("swap", "smoke"))
    def swap_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58 swap, smoke: Run 45's exchange and readers on the J++ lens"""
        return _call("swap", "smoke", model_key, stage, cfg_json)

    @app.function(**_kw("swap", "run"))
    def swap(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 58 swap, production: Run 45's exchange and readers on the J++ lens, every step"""
        return _call("swap", "run", model_key, stage, cfg_json)
