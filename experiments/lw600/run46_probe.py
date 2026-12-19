"""lw600 Run 46: the paper's top-10 J-lens ablation on wider and later bands (is the early J content needed once later layers are ablated too?).
Qwen3.6-27B, Gurnee et al.'s J-lens. One container: app lw600-r46, functions run46 (production) and run46_smoke (smoke).
Pre-registration: LW600_prereg_run46.md (binding).

Run 34b's harness, unchanged and imported: experiments/lw600/run34b_probe.py (which imports run34_probe.py) is copied into the image and
imported with Modal hidden; its install() puts make_edit34b, op_of34b and OP_CODE["shift"] = 8 into Run 34's module, and Run 34's _run34 runs
(items, clean filter, two-hop and matched one-step streams, cross-fitted class means, batching, seeds, scoring). Run 46 only adds, before the call:
  BANDS gains FULL 24-59, LATE-W 40-59, EM 24-47, MID 40-47 (BAND_CODE 6, 7, 8, 9: the rand_raw seed codes, unused by the anchors' codes 2, 4, 5;
      RANK_L first / middle / last layer). The anchors EARLY-O 24-39, HEAVY 28-59, LATE-P 48-59 keep Run 34's band codes, so all four arms
      must equal Run 34b item by item.
  RANK_L["CLEANHIT"] = 24..59: only widens the clean pass's observers (no condition uses it; Run 34d's device).
  rank_observer -> rank_observer46: Run 34's observer, plus the coverage diagnostic on the clean pass at every layer 24-59 (layers summed into
      bands in the analysis): at every real position, z = the J-lens readout (ops.readout, valid vocabulary); the 10 vectors the ablation selects
      there = top 10 of z with the clean top-10 next tokens of that position excluded (the L0 rule, applied to the clean stream); for the form
      set F (B = the intermediate's forms, A = the answer's forms plus the target, Run 34's sets): c = max over F of z (before the exclusion),
      clipped at 0 (the positive lens coordinate), hit = some form of F among the 10 selected. Per row and layer: tot = sum of c over real
      positions, cov = sum of c * hit, nhit = number of positions with a hit. Saved through Run 34's rank_clean plumbing as integers
      (round(1000 x) + 1, so 0 stays visible; rows without forms -> None): keys covB_tot, covB_cov, covB_nhit, covA_tot, covA_cov, covA_nhit.
      The exclusion list is the one Run 34's prep_stream computes for the same batch (jsp.exps.common.clean_top_tokens wrapped to keep its
      last output; prep_stream calls it right before the observer pass of that batch).
Arms per band and stream (Run 34b's): L0 zero, SHIFT, rand_raw, L0 mean. Order: EARLY-O, LATE-P, HEAVY (anchors), FULL, LATE-W, EM, MID; two-hop
then one-step. Removed ||d|| / ||h|| per layer and the old scalar are Run 34's logs.
Results: /lw600/run34/qwen27/<stage>_r46/results.json on the volume paperA-results (Run 34's path rule; no other run uses the tag _r46).
Analysis: run46_analyze.py.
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


def _import_p34b():
    p = f"{CODE}/run34b_probe.py" if os.path.exists(f"{CODE}/run34b_probe.py") else str(_HERE.parent / "run34b_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run34b_probe_imp46", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P34B = _import_p34b()
P34 = P34B.P34
_ORIG_RANK_OBS = P34.rank_observer
ANCHOR_BANDS = ("EARLY-O", "HEAVY", "LATE-P")
NEW_BANDS = {"FULL": list(range(24, 60)), "LATE-W": list(range(40, 60)), "EM": list(range(24, 48)), "MID": list(range(40, 48))}
NEW_CODES = {"FULL": 6, "LATE-W": 7, "EM": 8, "MID": 9}
ORDER46 = ("EARLY-O", "LATE-P", "HEAVY", "FULL", "LATE-W", "EM", "MID")
ARMS46 = list(P34B.ARMS34B)  # L0 zero, SHIFT, rand_raw, L0 mean
COV_L = list(range(24, 60))
COV_SCALE = 1000.0
SMOKE_BANDS = ("EARLY-O", "MID")
CUR: dict = {"ex": None}


def run_order46(bands=ORDER46) -> list:
    out = []
    for band in bands:
        for stream in ("two", "one"):
            out += [P34.cond_name(stream, band, a, t) for a, t in ARMS46]
    return out


def _enc(x, has):
    import torch

    v = (x * COV_SCALE).round().long() + 1
    return torch.where(has, v, torch.zeros_like(v)).cpu()


def coverage(ops, layer: int, resid, last, ex, forms: dict, k: int = 10, chunk: int = 512) -> dict:
    """the coverage diagnostic at one layer on an (unedited) stream resid [B, T, D] (right padding: real positions 0..last). Returns
    {key: (tot [B] float64, cov [B] float64, nhit [B] long, has [B] bool)}"""
    import torch

    B, T = resid.shape[0], resid.shape[1]
    last = last.to(resid.device)
    pos = torch.arange(T, device=resid.device)[None, :].expand(B, T)
    sel = (pos <= last[:, None]).nonzero(as_tuple=False)
    acc = {}
    for key, F in forms.items():
        F = F.to(resid.device)
        acc[key] = [torch.zeros(B, dtype=torch.float64, device=resid.device), torch.zeros(B, dtype=torch.float64, device=resid.device),
                    torch.zeros(B, dtype=torch.long, device=resid.device), (F >= 0).any(1)]
    for s in range(0, sel.shape[0], chunk):
        ss = sel[s : s + chunk]
        rows = ss[:, 0]
        z = ops.readout(resid[ss[:, 0], ss[:, 1]].float(), layer)
        z[:, ~ops.valid] = float("-inf")
        cs = {}
        for key, F in forms.items():
            Fr = F.to(z.device)[rows]
            zf = z.gather(1, Fr.clamp_min(0))
            zf = torch.where(Fr >= 0, zf, torch.full_like(zf, float("-inf")))
            cs[key] = (zf.max(1).values.clamp_min(0.0), Fr)
        z.scatter_(1, ex.to(z.device)[ss[:, 0], ss[:, 1]], float("-inf"))
        ids = z.topk(k, dim=-1).indices
        del z
        for key, (c, Fr) in cs.items():
            hit = (ids[:, :, None] == Fr[:, None, :]).any(-1).any(-1)
            acc[key][0].index_add_(0, rows, c.double())
            acc[key][1].index_add_(0, rows, (c * hit).double())
            acc[key][2].index_add_(0, rows, hit.long())
    return {key: tuple(v) for key, v in acc.items()}


def rank_observer46(ops, layer: int, rank: dict):
    base = _ORIG_RANK_OBS(ops, layer, rank)

    def fn(resid):
        out = base(resid)
        ex = CUR["ex"]
        if layer in COV_L:
            if ex is None or tuple(ex.shape[:2]) != tuple(resid.shape[:2]):
                raise RuntimeError(f"coverage: no exclusion list of this batch's shape at layer {layer}")
            res = coverage(ops, layer, resid, rank["last"], ex, rank["forms"], k=10)
            for key, (tot, cov, nh, has) in res.items():
                rank["out"][(f"cov{key}_tot", layer)] = _enc(tot, has)
                rank["out"][(f"cov{key}_cov", layer)] = _enc(cov, has)
                rank["out"][(f"cov{key}_nhit", layer)] = torch_where_long(nh, has)
        return out

    return fn


def torch_where_long(nh, has):
    import torch

    return torch.where(has, nh + 1, torch.zeros_like(nh)).cpu()


def install() -> None:
    """Run 34b's install, then the Run 46 bands, seed codes, rank layers and the clean-pass coverage observer (idempotent)"""
    P34B.install()
    P34.BANDS.update(NEW_BANDS)
    P34.BAND_CODE.update(NEW_CODES)
    for b, ls in NEW_BANDS.items():
        P34.RANK_L[b] = [ls[0], ls[len(ls) // 2], ls[-1]]
    P34.RANK_L["CLEANHIT"] = list(COV_L)
    P34.rank_observer = rank_observer46
    from jsp.exps import common as C

    if not getattr(C.clean_top_tokens, "_r46", False):
        orig = C.clean_top_tokens

        def clean_top_tokens46(*a, **k):
            out = orig(*a, **k)
            CUR["ex"] = out
            return out

        clean_top_tokens46._r46 = True
        clean_top_tokens46._orig = orig
        C.clean_top_tokens = clean_top_tokens46


def _run46(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    install()
    CUR["ex"] = None
    cfg = dict(cfg)
    cfg.setdefault("conds", run_order46(SMOKE_BANDS if stage == "smoke" else ORDER46))
    r = P34._run34(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run46"
    r["cov"] = {"layers": COV_L, "scale": COV_SCALE, "keys": ["covB_tot", "covB_cov", "covB_nhit", "covA_tot", "covA_cov", "covA_nhit"],
                "rule": "value = round(1000 x) + 1 (nhit: n + 1); None = no forms; c = max over forms of the lens readout, clipped at 0"}
    return r


MODAL_TIMEOUT_S = 520
SMOKE_TIMEOUT_S = 200
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP46", "lw600-r46"))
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
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run46(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 46 production: L0 zero / mean, SHIFT, rand_raw on seven bands, both streams, plus the clean-pass coverage diagnostic"""
        return _run46(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run46_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 46 smoke: the same code on the first smoke_n candidates and two bands (EARLY-O, MID)"""
        return _run46(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
