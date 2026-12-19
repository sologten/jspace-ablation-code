"""lw600 Run 53c: Run 53b (run53b_probe.py, imported unchanged; it imports run53_probe.py unchanged) with the one fix of
LW600_prereg_run53_addendum3.md and its one reported addition. Pre-registration: LW600_prereg_run53.md and addenda 1, 2 and 3 (binding).
One app lw600-r53c (env LW600_APP53C): function run53c (production only; addendum 3 authorises no new smoke call).

Run 53b's insertions into run53_probe._r53_main are applied as they are, then two more (each must match exactly once):
  (fix)  the loop that builds each kept item's information reads the choice options only when the item's entry in the checked foil file has
         foils: `if e is not None:` -> `if e is not None and e.get("has_foils"):` (the 39 prompts without foils, addendum 1 rule 3, have entries
         without option fields; Run 53b's production call failed there with KeyError 'answer_opt').
  (end)  after every pre-registered condition (so it can never cost one), and only if the container time is below t_hard: W2 under the mean
         target (L0 mean) on one band (Gemma EARLY 24-38, Qwen HEAVY 28-59) a second time, its rows in the shuffled batch layout of addendum 2
         (numpy default_rng(53).permutation, batches of half the largest original batch size), with the same edit (P34.make_edit34 raw_mean,
         the row's own fold, the two-step stream's class means, the clean top-10 of the new batch) and Run 52b's eight-token loop; per row the
         greedy first token, first-token correctness and the eight tokens' text. Reported only (addendum 3); the first layout is the one of record.
Results: /lw600/run34/<model>/run_r53c/results.json on the volume paperA-results. Analysis: run53c_analyze.py.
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
CODE = "/root/lw600_code"


def _imp(modname: str, fname: str):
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


P53B = _imp("run53b_probe_imp53c", "run53b_probe.py")
P53 = P53B.P53
P34 = P53B.P34
END_BAND = {"qwen27": "HEAVY", "gemma27": "EARLY"}

EDITS_C = [
    ('        if e is not None:\n            for s in ("W2R", "W2RSB"):\n',
     '        if e is not None and e.get("has_foils"):  # R53c fix (addendum 3): entries without foils have no option fields\n'
     '            for s in ("W2R", "W2RSB"):\n'),
    ('    QCACHE.clear()\n',
     '    if (not smoke or cfg.get("test_end_shuffle")) and time.time() - t_start < t_hard:  # R53c (addendum 3): reported only, after every condition\n'
     '        try:\n'
     '            _R53C_END(ST, R, log)\n'
     '        except Exception as _e:  # noqa: BLE001\n'
     '            import traceback as _tb\n'
     '            R["errors"]["end_shuffle"] = _tb.format_exc()[-3000:]\n'
     '            log(f"end shuffle: ERROR {type(_e).__name__}: {str(_e)[:300]}")\n'
     '        save()\n'
     '    elif not smoke or cfg.get("test_end_shuffle"):\n'
     '        R["skipped"].append(["end_shuffle", "t_hard"])\n'
     '    QCACHE.clear()\n'),
]


def patched_sources():
    ms, fs = P53B.patched_sources()
    return P53B._patch(ms, EDITS_C, "main53c"), fs


def _end_shuffle(ST: dict, R: dict, log) -> None:
    """W2 under the mean target on END_BAND, rows in the shuffled layout (seed 53), first token and eight tokens per row"""
    import numpy as np
    import torch
    from jsp.exps import stage2 as S2

    C_ = P53B.CTX
    lm, ops, OLD, C, K, EK, dev = C_["lm"], C_["ops"], C_["OLD"], C_["C"], C_["K"], C_["EK"], C_["dev"]
    band = END_BAND[R["model_key"]]
    layers = P34.BANDS[band]
    S = ST["two"]
    n = S["n"]
    perm = [int(x) for x in np.random.default_rng(P53B.SHUF_SEED).permutation(n)]
    size = max(1, max(len(B_["bidx"]) for B_ in S["batches"]) // 2)
    out = {"band": band, "arm": "L0mean", "batch_size": size, "perm": perm, "vals": [None] * n, "pred": [None] * n, "gen": [None] * n, "gen_text": [None] * n}
    t0 = time.time()

    def mk(ops_, l, K_, attn, ex, op, mu_l, cls, fo, seed=0, orth_against=None):
        return P34.make_edit34(ops_, l, K_, attn, ex, op, mu_l, cls, fo, seed=seed, orth_against=OLD._orth_against)

    for s in range(0, n, size):
        rows = perm[s : s + size]
        b = lm.encode([S["prompts"][i] for i in rows])
        attn = b.attn.bool()
        cls = OLD._position_classes(attn)
        fo = torch.as_tensor([1 - (i % 2) for i in rows], device=dev)
        ex = C.clean_top_tokens(lm, b, EK)
        eds = [(l, mk(ops, l, K, attn, ex, "raw_mean", S["MU"][l], cls, fo)) for l in layers]
        lg = lm.next_logits(b, edits=eds)[0].float()
        pred = [int(x) for x in lg.argmax(-1).tolist()]
        B_ = {"b": b, "fo": fo, "bi": 10_000 + s}
        gens = P53.P52B._gen_edited(lm, ops, OLD, S2, C, B_, S, layers, "raw_mean", K, EK, pred, P53.NGEN, mk, lambda _s: 0)
        for r_, i in enumerate(rows):
            out["pred"][i] = pred[r_]
            out["vals"][i] = int(pred[r_] == int(S["tgt"][i]))
            out["gen"][i] = gens[r_]
            out["gen_text"][i] = P53.P52B._gen_text(lm, gens[r_])
        del b, eds, lg
    out["acc"] = float(np.mean(out["vals"]))
    out["secs"] = time.time() - t0
    R["end_shuffle"] = out
    log(f"R53c end shuffle: W2 L0 mean on {band}, shuffled layout (batches of {size}): first-token acc {out['acc']:.3f} ({out['secs']:.0f}s)")


def build_run53c():
    main_src, full_src = patched_sources()
    d53 = P53.__dict__
    d53["_R53B_WRAP"] = P53B._wrap53b
    d53["_R53B_SHUF"] = P53B._w2_shuffle
    d53["_R53C_END"] = _end_shuffle
    d53["_PS"] = {}
    exec(compile(main_src, f"<run53c patched {P53.__file__} _r53_main>", "exec"), d53)
    exec(compile(full_src, f"<run53c patched {P53.__file__} _full_clean>", "exec"), d53)
    d53["_full_clean"] = d53["_full_clean_b"]
    d53["_prefix_compare"] = P53B._prefix_compare53b
    src = P53.patched_source()
    d = P34.__dict__
    d["_R52_DET_CTX"] = P53.P52._det_ctx
    d["_R53_MAIN"] = P53B._r53b_main  # sets CTX, then calls P53's _r53_main_b (now the 53c-patched source)
    exec(compile(src, f"<run53c patched {P34.__file__}>", "exec"), d)
    return d["_run34_r53"], src, main_src, full_src


def _run53c(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    P53.install(model_key)
    P53.P46.CUR["ex"] = None
    P53.P48.CUR48["normchk"] = []
    fn, src, msrc, fsrc = build_run53c()
    cfg = dict(cfg)
    cfg["det_probe"] = False
    cfg["conds"] = []
    cfg.setdefault("smoke_n", P53.SMOKE_N)
    r = fn(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run53c"
    r["r53c_meta"] = {"edits_53b": len(P53B.EDITS_MAIN), "edits_53c": len(EDITS_C), "patched_sha": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                      (("run34", src), ("r53_main", msrc), ("full_clean", fsrc))}, "end_band": END_BAND[model_key]}
    if model_key == "gemma27":
        nc = P53.P48.CUR48["normchk"]
        r["normchk"] = {"max_rel": max((x["max_rel"] for x in nc), default=None), "n": len(nc)}
    try:
        import torch

        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        r["peak_gpu_gb"] = None
    return r


MODAL_TIMEOUT_S = int(os.environ.get("LW600_R53C_TIMEOUT", "2400"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP53C", "lw600-r53c"))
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
        .add_local_file(str(_HERE.parent / "run34_probe.py"), f"{CODE}/run34_probe.py")
        .add_local_file(str(_HERE.parent / "run34b_probe.py"), f"{CODE}/run34b_probe.py")
        .add_local_file(str(_HERE.parent / "run46_probe.py"), f"{CODE}/run46_probe.py")
        .add_local_file(str(_HERE.parent / "run48_probe.py"), f"{CODE}/run48_probe.py")
        .add_local_file(str(_HERE.parent / "run52_probe.py"), f"{CODE}/run52_probe.py")
        .add_local_file(str(_HERE.parent / "run52b_probe.py"), f"{CODE}/run52b_probe.py")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "run53_probe.py"), f"{CODE}/run53_probe.py")
        .add_local_file(str(_HERE.parent / "run53b_probe.py"), f"{CODE}/run53b_probe.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
                  memory=98304, cpu=8, scaledown_window=2, timeout=MODAL_TIMEOUT_S)
    def run53c(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 53c production: Run 53b with addendum 3's fix and its end-of-call shuffled W2 (mean target, one band)"""
        return _run53c(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
