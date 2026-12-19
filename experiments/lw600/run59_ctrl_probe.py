"""lw600 Run 59 (Naming Control on J++): Size-matched random control (mms) for Run 58's J++ names mean reset (29-59, k=10, chat means).
Calibrates mms|29-59|k10|chat on csub (Run 20's 100 chat-wrapped neutral texts) to match the realized removed norm of J++ jin|29-59|k10|chat
(following run49_probe.py's log-log secant calibration, CAL_TOL=0.10), then evaluates clean and the calibrated mms control on all 7 Run 44
naming readers (a_name, a_recog, w2, w2h, w4, l4, ver) plus the 300-text chat damage pass (csub, crest).
Results written to /lw600/run44/qwen27/run_r59ctrljpp/results.json on paperA-results.
"""
from __future__ import annotations

import hashlib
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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
CODE = "/root/lw600_code"
MODEL_KEY = "qwen27"
JPP = ("neuronpedia/jacobian-lens", "qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt", ["main"])
HOOK_ANCHOR = "    # ---------------------------------------------------------------- arms outer, readouts inner\n    for a in arms:\n"
HOOK_LINE = "    _R59_HOOK(locals())\n"
CAL_TOL = 0.10
CAL_START = (0.35, 0.60)
CTRL_NAME = "mms|29-59|k10|chat"
TIMEOUT_S = 1200
STARTUP_TIMEOUT_S = 90

CODE_FILES = [
    "lesion_formats.py", "lesion_answers.py", "run16_mhanomia.py", "run19_ll_operator.py",
    "run20_chatmu.py", "lesion_anomia.py", "run9c_lesion.py", "run9d_lesion.py", "run44_probe.py",
]
DATA_FILES = [
    (POOL_REL, "/root/data/taskpool.json"),
    ("experiments/lw600/data/anomia_items_v1.json", "/root/lw600_items/anomia_items_v1.json"),
    ("experiments/lw600/data/run9a_fictional_v1.json", "/root/lw600_items/run9a_fictional_v1.json"),
    ("experiments/lw600/data/run16_items_v1.json", "/root/lw600_items/run16_items_v1.json"),
    ("experiments/lw600/data/run20c_th_keep.json", "/root/lw600_items/run20c_th_keep.json"),
]


def _lesion_formats(code_dir: str):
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


def _import_p44(code_dir: str):
    p = f"{code_dir}/run44_probe.py" if os.path.exists(f"{code_dir}/run44_probe.py") else str(_HERE.parent / "run44_probe.py")
    src = open(p, encoding="utf-8").read()
    if src.count(HOOK_ANCHOR) != 1:
        raise RuntimeError(f"run44_probe.py: hook anchor found {src.count(HOOK_ANCHOR)} times")
    mod = types.ModuleType("run44_probe_imp59ctrl")
    mod.__file__ = p
    mod._R59_HOOK = lambda loc: None
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        exec(compile(src.replace(HOOK_ANCHOR, HOOK_LINE + HOOK_ANCHOR), p, "exec"), mod.__dict__)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    mod.SRC44_SHA = hashlib.sha256(src.encode("utf-8")).hexdigest()
    return mod


def jpp_patch(R2, loads: list) -> dict:
    spec = R2.MODELS[MODEL_KEY]
    before = {"jlens": [spec["jlens"][0], spec["jlens"][1], list(spec["jlens"][2])], "model_id": spec["model_id"]}
    spec["jlens"] = (JPP[0], JPP[1], list(JPP[2]))
    orig = R2._load_lens

    def _load_lens_recorded(repo, filename, revisions):
        out = orig(repo, filename, revisions)
        loads.append({"repo": str(repo), "file": str(filename), "rev": str(out[1])})
        return out

    R2._load_lens = _load_lens_recorded
    return before


def _run59_ctrl(model_key: str, stage: str, cfg: dict, hf_vol, res_vol, code_dir: str = CODE) -> dict:
    if model_key != MODEL_KEY:
        raise RuntimeError(f"Run 59 ctrl is for {MODEL_KEY} only")
    t0 = time.time()
    R2 = _lesion_formats(code_dir)
    loads: list = []
    before = jpp_patch(R2, loads)
    P44 = _import_p44(code_dir)

    # Register size-matched random control arm on 29-59 (same band as Run 58's J++ mean reset)
    ctrl_spec = dict(P44.A20("mms", "29-59", 10, "chat", "B", alpha=0.5), name=CTRL_NAME, text="chat")
    P44.SPEC[CTRL_NAME] = ctrl_spec
    P44.ORDER_B = ["clean", CTRL_NAME]
    P44.ORDER_C = ["clean", CTRL_NAME]
    P44.ORDER_BC = ["clean", CTRL_NAME]

    def hook(loc: dict) -> None:
        import numpy as np

        text_eval, log, save, result, arms = loc["text_eval"], loc["log"], loc["save"], loc["result"], loc["arms"]
        t_cal = time.time()
        j_arm = dict(P44.SPEC[P44.J_CHAT])
        rh = text_eval(j_arm, "csub")
        rJ = float(rh["removed"])
        cal = {"target_arm": P44.J_CHAT, "tol": CAL_TOL, "texts": "csub", "jpp_mean": {"removed": rJ, "flip": rh["flip"], "kl": rh["kl"]}, "trials": []}
        log(f"r59_ctrl calibration: J++ {P44.J_CHAT} realised removed {rJ:.5f} (flip {rh['flip']:.4f}, kl {rh['kl']:.4f})")

        def realized(alpha: float) -> float:
            sp = dict(ctrl_spec, alpha=float(alpha))
            r_ = text_eval(sp, "csub")
            cal["trials"].append({"alpha": float(alpha), "removed": float(r_["removed"]), "flip": r_["flip"], "kl": r_["kl"]})
            log(f"  mms 29-59 alpha {alpha:.4f}: removed {r_['removed']:.5f} (ratio {r_['removed'] / rJ:.4f}), flip {r_['flip']:.4f}, kl {r_['kl']:.4f}")
            return float(r_["removed"])

        trials = [(a, realized(a)) for a in CAL_START]
        for _ in range(4):
            (a1, r1), (a2, r2) = sorted(trials, key=lambda t: abs(np.log(t[1] / rJ)))[:2]
            slope = (np.log(r2) - np.log(r1)) / (np.log(a2) - np.log(a1)) if a1 != a2 and r1 != r2 else 1.0
            alpha = float(np.clip(np.exp(np.log(a1) + (np.log(rJ) - np.log(r1)) / max(slope, 0.2)), 0.02, 3.0))
            r_new = realized(alpha)
            trials.append((alpha, r_new))
            if abs(r_new / rJ - 1) <= CAL_TOL:
                break
        best = min(trials, key=lambda t: abs(np.log(t[1] / rJ)))
        cal.update({
            "alpha": float(best[0]),
            "ratio_jpp": rJ,
            "ratio_control": float(best[1]),
            "rel": float(best[1] / rJ),
            "within_tol": bool(abs(best[1] / rJ - 1) <= CAL_TOL),
            "seconds": time.time() - t_cal,
        })
        for a in arms:
            if a["name"] == CTRL_NAME:
                a["alpha"] = float(best[0])
        result["r59_ctrl_calibration"] = cal
        log(f"r59_ctrl calibrated alpha={best[0]:.5f} (removed {best[1]:.5f} vs J++ {rJ:.5f}, rel={best[1]/rJ:.4f})")
        save()

    P44._R59_HOOK = hook
    cfg = dict(cfg)
    cfg["arms"] = ["clean", CTRL_NAME]
    cfg.setdefault("tag", "_r59ctrljpp")
    out = P44._run20(model_key, stage, cfg, hf_vol, res_vol)
    if not loads or loads[-1]["file"] != JPP[1]:
        raise RuntimeError(f"Run 59 ctrl: lens loaded was not J++: {loads}")
    out["run59_ctrl"] = {
        "test": "naming_control",
        "base_file": "run44_probe.py",
        "src44_sha256": P44.SRC44_SHA,
        "lens_spec": [JPP[0], JPP[1], list(JPP[2])],
        "lens_before": before,
        "lens_loads": loads,
        "wall_s_59": time.time() - t0,
    }
    return out


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP59_CTRL", "lw600-r59-ctrl"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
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
        .pip_install("wordfreq==3.1.1")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
    )
    for rel, dst in DATA_FILES:
        img = img.add_local_file(str(WS / rel), dst)
    for f in CODE_FILES:
        img = img.add_local_file(str(_HERE.parent / f), f"{CODE}/{f}")
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=img, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def naming_ctrl(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run59_ctrl(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
