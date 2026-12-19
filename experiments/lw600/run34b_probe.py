"""lw600 Run 34b: the average-activation term of the paper's zero-target ablation by itself (SHIFT). Qwen3.6-27B, Gurnee et al.'s J-lens.
One container: app lw600-r34b, function run34b. Pre-registration: LW600_prereg_run34b.md (binding).

Run 34's harness, run unchanged: experiments/lw600/run34_probe.py is copied into the image and imported (Modal hidden), and its _run34 runs
with three module attributes replaced before the call: make_edit34 -> make_edit34b (below: Run 34's make_edit34 copied line for line, plus one
branch), op_of -> op_of34b (arm SHIFT -> op "shift") and OP_CODE gains "shift": 8 (the seed code; SHIFT draws no random numbers). Items, clean
filter, bands (HEAVY 28-59, EARLY-P 24-35, EARLY-O 24-39, LATE-P 48-59), the two-hop stream, the matched one-step stream, class means, batching,
seeds and logging are Run 34's. The condition list goes in cfg "conds" (Run 34's override).
SHIFT: the same 10 vectors chosen exactly as L0 chooses them at every position and band layer (top 10 by the lens readout of the current
stream, the clean top-10 next tokens skipped), and delta = _remove_span(mu_class, A), h <- h - delta, mu_class the cross-fitted position-class
mean raw_mean uses for that row and position. The item's deviation h - mu is untouched. Identity: _remove_span(h, A) =
_remove_span(h - mu, A) + _remove_span(mu, A) for the same A (run34b_cputest.py checks it on toy tensors).
Arms per band and stream: L0 zero, L0 mean (anchors: must equal Run 34 item by item), rand_raw (Run 34's seeds: also checked), SHIFT.
Order: EARLY-P, EARLY-O (two-hop then one-step, all four arms), HEAVY, LATE-P.
Results: /lw600/run34/qwen27/run_34b/results.json on the volume paperA-results (Run 34's path rule, stage run, tag _34b; Run 34's own file is
run/results.json and is not touched). Analysis: run34b_analyze.py.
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


def _import_p34():
    p = f"{CODE}/run34_probe.py" if os.path.exists(f"{CODE}/run34_probe.py") else str(_HERE.parent / "run34_probe.py")
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        spec = importlib.util.spec_from_file_location("run34_probe_imp", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return mod


P34 = _import_p34()
_ORIG_OP_OF = P34.op_of
BANDS = P34.BANDS
ARMS34B = [("L0", "zero"), ("SHIFT", "shift"), ("rand_raw", "zero"), ("L0", "mean")]


def op_of34b(arm: str, target: str) -> str:
    if arm == "SHIFT":
        return "shift"
    return _ORIG_OP_OF(arm, target)


def run_order34b() -> list:
    out = []
    for band in ("EARLY-P", "EARLY-O", "HEAVY", "LATE-P"):
        for stream in ("two", "one"):
            out += [P34.cond_name(stream, band, a, t) for a, t in ARMS34B]
    return out


def make_edit34b(ops, layer: int, k: int, mask, exclude, op: str, mu_l, cls, fo, *, seed: int = 0, stats: dict | None = None, spare=None,
                forms: dict | None = None, rank: dict | None = None, orth_against=None, pos_chunk: int = 512):
    """the old _make_edit for raw_zero / raw_mean / rand_raw (same arithmetic and random draws), plus rand_mean, sparing and logging.
    spare: (E_rows [B, m, D], has_rows [B]) or None. forms: {"A": [B, f] long, "B": [B, f] long} padded with -1 (selection log).
    rank: {"layers": set, "last": [B] long, "forms": {...}, "out": dict} (best lens rank of the forms at the final position after the edit)."""
    import torch
    from jsp import interv

    gen = torch.Generator().manual_seed(seed + 7919 * layer)

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        m = mask.to(resid.device)
        sel = m.nonzero(as_tuple=False)
        if sel.numel() == 0:
            return resid
        h = resid[sel[:, 0], sel[:, 1]].float()
        mu = mu_l.to(resid.device).float()[fo.to(resid.device)[sel[:, 0]], cls.to(resid.device)[sel[:, 0], sel[:, 1]]]
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            mc = mu[s : s + pos_chunk]
            rows = sel[s : s + pos_chunk, 0]
            ex = exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            z = ops.readout(hc, layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            ids = z.topk(k, dim=-1).indices
            del z
            A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
            if spare is not None:
                A = P34.spare_A(A, spare[0][rows], spare[1][rows], orth_against)
            if op == "raw_zero":
                d = interv._remove_span(hc, A)
            elif op == "raw_mean":
                d = interv._remove_span(hc - mc, A)
            elif op == "shift":  # Run 34b: only the class mean's projection onto the span of the same 10 vectors
                d = interv._remove_span(mc, A)
            elif op in ("rand_raw", "rand_mean"):
                d0 = interv._remove_span(hc if op == "rand_raw" else (hc - mc), A)
                u = torch.randn(d0.shape, generator=gen).to(resid.device)
                u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                d = u * d0.norm(dim=-1, keepdim=True)
            else:
                raise KeyError(op)
            delta[s : s + pos_chunk] = d
            if forms is not None and stats is not None:
                for key, F in forms.items():
                    hit = (ids[:, :, None] == F[rows][:, None, :]).any(-1).any(-1)
                    stats["sel"][key][layer].index_add_(0, rows, hit.long())
                    if "selfin" in stats:  # the same at the final position only
                        islast = sel[s : s + pos_chunk, 1] == stats["last"].to(resid.device)[rows]
                        stats["selfin"][key][layer].index_add_(0, rows, (hit & islast).long())
        if stats is not None:
            ratio = delta.norm(dim=-1) / h.norm(dim=-1)
            stats["old"].setdefault(layer, []).append(float(ratio.mean()))
            stats["sum"][layer] = stats["sum"].get(layer, 0.0) + float(ratio.sum())
            stats["cnt"][layer] = stats["cnt"].get(layer, 0) + int(ratio.shape[0])
        resid = resid.clone()
        resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
        if rank is not None and layer in rank["layers"]:
            P34.rank_forms(ops, layer, resid, rank)
        return resid

    return fn


def install() -> None:
    """replace Run 34's edit, op mapping and seed table in the imported module (idempotent)"""
    P34.make_edit34 = make_edit34b
    P34.op_of = op_of34b
    P34.OP_CODE["shift"] = 8


def _run34b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    install()
    cfg = dict(cfg)
    cfg.setdefault("conds", run_order34b())
    r = P34._run34(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run34b"
    return r


MODAL_TIMEOUT_S = 420
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP34B", "lw600-r34b"))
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
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=MODAL_TIMEOUT_S, startup_timeout=STARTUP_TIMEOUT_S, memory=98304, cpu=8, scaledown_window=2)
    def run34b(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 34b: L0 zero / mean, rand_raw and SHIFT on four bands, two-hop and one-step streams (one container)"""
        return _run34b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
