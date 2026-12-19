"""lw600 Run 48: Run 46's design on a second model, Gemma-3-27B-it with its released J-lens (model key gemma27). Pre-registration:
LW600_prereg_run48.md (binding). One container per call: app lw600-r48, functions run48 (production) and run48_smoke (smoke).

Reused by import, unchanged (Modal hidden while importing): run46_probe.py, which imports run34b_probe.py, which imports run34_probe.py.
  Run 34's _run34 (the old script's loader for the paper's two-step prompts, _cloze_fixed and the clean-correct filter run on THIS model, the
  matched one-step prompts, cross-fitted position-class means computed on this model's own residuals by Run 34's rule, batching, seeds,
  scoring by greedy next token, removed-norm logs, partial saves after every condition, t_max / t_hard time guards, load watchdog);
  Run 34b's make_edit34b and op mapping (L0 zero = raw_zero, L0 mean = raw_mean, SHIFT = shift, rand_raw); Run 46's clean-pass coverage
  observer (rank_observer46) and its exclusion-list hook. The model and lens come from the old script's MODELS["gemma27"]
  (google/gemma-3-27b-it; neuronpedia/jacobian-lens gemma-3-27b-it/jlens/Salesforce-wikitext/gemma-3-27b-it_jacobian_lens.pt, revision main),
  identical to experiments/lw600/lesion_formats.py's gemma27 entry (run48_cputest.py checks it).
Written new here, because Run 46 hard-codes Qwen:
  bands       EARLY 24-38, EM 24-46, LATE-W 39-57, LATE-P 47-57, FULL 24-57 replace Run 34's / Run 46's band table (rand_raw seed codes 11-15);
              Run 34's ALL_L (the layers whose class means are accumulated and whose lens Jacobians must exist) becomes 24-57; RANK_L gets
              the new bands (first / middle / last layer) and CLEANHIT 24-57 (clean-pass observers); the coverage layers become 24-57.
  norm check  on the clean pass, at layers 24, 39 and 47 of every batch: make_edit34b's raw_zero and rand_raw deltas on the same clean
              residual (float32); the per-position removed norms must be equal (rand_raw's removed norm equals L0 zero's by construction;
              max relative difference logged in normchk)
  model guard model_key must be gemma27.
Arms per band and stream: L0 zero, SHIFT, rand_raw, L0 mean (Run 34b's order). Bands in the order EM, LATE-W, EARLY, LATE-P, FULL; two-hop then
one-step. Smoke: EARLY and LATE-W on the first smoke_n candidates. No anchor to an earlier run in this harness on Gemma.
Results: /lw600/run34/gemma27/<stage>_r48/results.json on the volume paperA-results (Run 34's path rule). Analysis: run48_analyze.py.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"
MODEL_KEY = "gemma27"


def _import_p46():
    p = f"{CODE}/run46_probe.py" if os.path.exists(f"{CODE}/run46_probe.py") else str(_HERE.parent / "run46_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run46_probe_imp48", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P46 = _import_p46()
P34B = P46.P34B
P34 = P46.P34
BANDS48 = {"EARLY": list(range(24, 39)), "EM": list(range(24, 47)), "LATE-W": list(range(39, 58)), "LATE-P": list(range(47, 58)),
           "FULL": list(range(24, 58))}
CODES48 = {"EARLY": 11, "EM": 12, "LATE-W": 13, "LATE-P": 14, "FULL": 15}
ORDER48 = ("EM", "LATE-W", "EARLY", "LATE-P", "FULL")
SMOKE_BANDS = ("EARLY", "LATE-W")
ALL_L48 = list(range(24, 58))
NORM_L = (24, 39, 47)
ARMS48 = list(P34B.ARMS34B)  # L0 zero, SHIFT, rand_raw, L0 mean
CUR48: dict = {"normchk": []}


def run_order48(bands=ORDER48) -> list:
    out = []
    for band in bands:
        for stream in ("two", "one"):
            out += [P34.cond_name(stream, band, a, t) for a, t in ARMS48]
    return out


def norm_check(ops, layer: int, resid, last, ex) -> dict:
    """make_edit34b's raw_zero and rand_raw on the same residual (float32): per-position removed norms and their max relative difference"""
    import torch

    B, T, D = resid.shape
    r32 = resid.float()
    mask = torch.arange(T, device=resid.device)[None, :] <= last.to(resid.device)[:, None]
    mu = torch.zeros(2, 3, D, device=resid.device)
    cls = torch.zeros(B, T, dtype=torch.long, device=resid.device)
    fo = torch.zeros(B, dtype=torch.long, device=resid.device)
    n = {}
    for op in ("raw_zero", "rand_raw"):
        fn = P34.make_edit34(ops, layer, 10, mask, ex, op, mu, cls, fo, seed=123)
        d = (r32 - fn(r32.clone()))[mask]
        n[op] = d.norm(dim=-1)
    rel = ((n["raw_zero"] - n["rand_raw"]).abs() / n["raw_zero"].clamp_min(1e-12))
    return {"layer": layer, "n_pos": int(rel.numel()), "max_rel": float(rel.max()), "mean_ratio_removed": float((n["raw_zero"] / r32[mask].norm(dim=-1)).mean())}


def rank_observer48(ops, layer: int, rank: dict):
    base = P46.rank_observer46(ops, layer, rank)

    def fn(resid):
        out = base(resid)
        if layer in NORM_L:
            CUR48["normchk"].append(norm_check(ops, layer, resid, rank["last"], P46.CUR["ex"]))
        return out

    return fn


def install() -> None:
    """Run 46's install (Run 34b's edit, the coverage observer, the exclusion hook), then the Gemma bands, layers and the norm check"""
    P46.install()
    P34.BANDS.clear()
    P34.BANDS.update(BANDS48)
    P34.BAND_CODE.update(CODES48)
    P34.RANK_L.clear()
    for b, ls in BANDS48.items():
        P34.RANK_L[b] = [ls[0], ls[len(ls) // 2], ls[-1]]
    P34.RANK_L["CLEANHIT"] = list(ALL_L48)
    P34.ALL_L = list(ALL_L48)
    P46.COV_L = list(ALL_L48)
    P34.rank_observer = rank_observer48


def _run48(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    if model_key != MODEL_KEY:
        raise ValueError(f"Run 48 is for {MODEL_KEY} only")
    install()
    P46.CUR["ex"] = None
    CUR48["normchk"] = []
    cfg = dict(cfg)
    cfg.setdefault("conds", run_order48(SMOKE_BANDS if stage == "smoke" else ORDER48))
    r = P34._run34(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run48"
    nc = CUR48["normchk"]
    r["normchk"] = {"entries": nc, "max_rel": max((x["max_rel"] for x in nc), default=None), "n": len(nc)}
    r["cov"] = {"layers": ALL_L48, "scale": P46.COV_SCALE, "rule": "Run 46's: value = round(1000 x) + 1 (nhit: n + 1); None = no forms"}
    try:
        import torch

        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        r["peak_gpu_gb"] = None
    paths = dict(P34.PATHS34, **(cfg.get("paths") or {}))
    fp = Path(paths["results"]) / "lw600" / "run34" / model_key / f"{stage}{cfg.get('tag', '')}" / "facts48.json"
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps({"normchk": r["normchk"], "peak_gpu_gb": r["peak_gpu_gb"]}))
    try:
        res_vol.commit()
    except Exception as e:  # noqa: BLE001
        print(f"res_vol.commit failed: {e!r}", flush=True)
    return r


MODAL_TIMEOUT_S = 780
SMOKE_TIMEOUT_S = 300
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP48", "lw600-r48"))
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
        .add_local_file(str(_HERE.parent / "run34_probe.py"), f"{CODE}/run34_probe.py")
        .add_local_file(str(_HERE.parent / "run34b_probe.py"), f"{CODE}/run34b_probe.py")
        .add_local_file(str(_HERE.parent / "run46_probe.py"), f"{CODE}/run46_probe.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run48(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 48 production: L0 zero / mean, SHIFT, rand_raw on five Gemma bands, both streams, coverage and norm check on the clean pass"""
        return _run48(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run48_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 48 smoke: the same code on the first smoke_n candidates and two bands (EARLY, LATE-W)"""
        return _run48(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
