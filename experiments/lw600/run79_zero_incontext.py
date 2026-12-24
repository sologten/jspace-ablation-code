"""lw600 Run 79. The paper's zero reset on the two question sets whose facts are in the prompt. Qwen3.6-27B, layers 29-59.
Pre-registration: LW600_prereg_run79.md (written before this file).

Runs 21 (stories) and 16 (sums) only have the mean reset, h <- h - P (h - mu), P the projection on the ten most active J-vectors at the
position, the intact model's ten likeliest next tokens skipped. The paper's ablation sets the same coordinates to zero, h <- h - P h.

Sets
  stories  Run 21's 60 two-chain stories at 1, 2 and 3 steps, both of its readouts (free: the written answer; ab: the pick, both orders)
  sums     Run 16's 40 "(a + b) x c + d" items (task arith), its written answer (prod)
Arms, the same four on both sets, in one container
  clean                     intact
  jin|29-59|k10|chat  (stories), jin|29-59 (sums)   the base runs' own mean reset, unchanged: the check that the setup matches
  zero|29-59|k10            run53_probe.make_edit53 op raw_zero (Runs 53 and 61's L0zero)
  rand|29-59|k10            run53_probe.make_edit53 op rand_raw: at each position and layer a random direction with the length the zero edit
                            would have there; seed stage2._jab_seed(0, stream, batch and step, 5)

The base functions run21_chain._run21 and run16_mhanomia._run16 run as they are, except for the exact text replacements in EDITS21 and EDITS16
(each must be found once or the run stops): the output folder, the two new arms, and for Run 16 the task filter (Run 16b's). Run 16's other
readouts are switched off through its module lists ONE_SETS and GEN_SETS; its own-error pick (rec_own) stays. The model, the lens and the lens
operations are built once and handed to both functions.
Before any arm, edit_check compares the zero edit with the mean-reset code at a zero mean and with interv.jspace_topk_ablate, and the random
edit's length with the zero edit's, on real activations; the run stops if they differ.
Results: volume paperA-results, /lw600/run79/{stories,sums}/qwen27/<stage><tag>/results.json (saved after every readout), and returned.
Launcher run79_launch.py, local test run79_cputest.py, analysis run79_analyze.py.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import sys
import textwrap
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
BAND, K = "29-59", 10
OP_OF = {"zero": "raw_zero", "rand": "rand_raw"}  # arm mode -> make_edit53 op
OP_CODE = {"raw_zero": 2, "rand_raw": 5}          # Run 61's codes for the seeds
CHECK_LAYERS = (29, 44, 59)
CHECK_TOL = 0.01
CODE_FILES = ("lesion_formats.py", "lesion_answers.py", "lesion_anomia.py", "run9c_lesion.py", "run19_ll_operator.py", "run21_chain.py",
              "run16_mhanomia.py", "run34_probe.py", "run34b_probe.py", "run46_probe.py", "run48_probe.py", "run52_probe.py",
              "run52b_probe.py", "run53_probe.py")

# ------------------------------------------------------------------------------------------------ the changes to the base functions
EDITS21 = [
    ('"lw600" / "run21" / model_key', '"lw600" / "run79" / "stories" / model_key'),
    ('        if a["mode"] == "ll":\n            return LLOP.ll_edits(',
     '        if a["mode"] in R79_OP_OF:  # Run 79: the zero reset and its random control\n'
     '            return R79_EDITS(a, ops, layers, k, attn, exclude, mu_, cls, fo, stream, bi, stats)\n'
     '        if a["mode"] == "ll":\n            return LLOP.ll_edits('),
]
EDITS16 = [
    ('"lw600" / "run16" / model_key', '"lw600" / "run79" / "sums" / model_key'),
    ('    cand = list(DATA["items"])\n    fic_all = list(DATA["fictional"])\n',
     '    cand = [it for it in DATA["items"] if it["task"] in cfg["tasks"]]  # Run 79: the task filter of Run 16b\n'
     '    fic_all = [f for f in DATA["fictional"] if f["task"] in cfg["tasks"]]\n'),
    ('        if a["mode"] == "rs":\n            return [(l, rs_edit(',
     '        if a["mode"] in R79_OP_OF:  # Run 79: the zero reset and its random control\n'
     '            return R79_EDITS(a, ops, layers, K, mask, exclude, MU_N, cls, fo, key[0], key[1] * 1000 + key[2], stats)\n'
     '        if a["mode"] == "rs":\n            return [(l, rs_edit('),
]


def _imp(modname: str, fname: str):
    """a project file as a module, with Modal hidden so that its app is not built"""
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


def patched(mod, fn_name: str, edits: list):
    """the function fn_name of mod with the replacements of `edits` made in its source, compiled in mod's namespace"""
    src = textwrap.dedent(inspect.getsource(getattr(mod, fn_name)))
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"Run 79: {fn_name}: text to replace found {src.count(old)} times, must be 1: {old[:80]!r}")
        src = src.replace(old, new)
    exec(compile("from __future__ import annotations\n" + src, f"<run79 {mod.__name__}.{fn_name}>", "exec"), mod.__dict__)
    return mod.__dict__[fn_name]


def make_zero_rand(P53):
    def edits(a, ops, layers, k, mask, exclude, mu_, cls, fo, stream, bi, stats):
        """one (layer, edit) per band layer; mu_ is only gathered, neither op uses it. stats {layer: [mean removed / norm]} as in the base runs"""
        from jsp.exps import stage2 as S2

        op = OP_OF[a["mode"]]
        seed = S2._jab_seed(0, int(stream), int(bi), OP_CODE[op])
        st = None if stats is None else {"old": stats, "sum": {}, "cnt": {}}
        return [(l, P53.make_edit53(ops, l, int(k), mask, exclude, op, mu_[l], cls, fo, seed=seed, stats=st)) for l in layers]

    return edits


def prepare(P21, P16, P53):
    """the two base modules with Run 79's arms and changes; returns their patched functions"""
    ed = make_zero_rand(P53)
    for P in (P21, P16):
        P.R79_OP_OF, P.R79_EDITS = OP_OF, ed
        P.EX_MODES = tuple(P.EX_MODES) + tuple(OP_OF)  # both need the intact top-10 to skip
    j21 = next(a for a in P21.ARMS if a["name"] == P21.J_CHAT)
    P21.ARMS = [P21.A21("clean"), j21] + [dict(j21, mode=m, name=f"{m}|{BAND}|k{K}") for m in OP_OF]
    P16.ARMS = [P16.A16("clean"), P16.A16("jin", BAND)] + [{"mode": m, "band": BAND, "name": f"{m}|{BAND}|k{K}"} for m in OP_OF]
    P16.ONE_SETS, P16.GEN_SETS = [], []
    return patched(P21, "_run21", EDITS21), patched(P16, "_run16", EDITS16)


def share_model(R2) -> dict:
    """both base functions build LM, the lens and LensOps themselves; keep the first of each and hand it to the second function"""
    import jsp.lens as L
    import jsp.lm as M

    box: dict = {}
    real = {"lm": M.LM, "ops": L.LensOps, "lens": R2._load_lens}

    def once(key):
        def make(*a, **kw):
            sig = [x for x in a if isinstance(x, (str, list, tuple))]
            if key not in box:
                box[key] = (sig, real[key](*a, **kw))
            if box[key][0] != sig:
                raise RuntimeError(f"Run 79: a second {key} with other arguments: {sig} after {box[key][0]}")
            return box[key][1]

        return make

    M.LM, L.LensOps, R2._load_lens = once("lm"), once("ops"), once("lens")
    return box


def edit_check(lm, ops, prompts: list, P53, R2, R9C, layers=CHECK_LAYERS) -> dict:
    """on the intact residuals of a few prompts: the zero edit against the mean-reset code with mean zero and against the library's version of
    the paper's ablation; what is left of the ten coordinates after it; the random edit's length against the zero edit's"""
    import torch
    from jsp import interv
    from jsp.exps import common as C

    b = lm.encode(prompts)
    attn = b.attn.bool()
    cls = R2._position_classes(attn)
    fo = torch.zeros(attn.shape[0], dtype=torch.long, device=lm.device)
    zero_mu = torch.zeros(2, 3, lm.d_model, device=lm.device)
    ex = C.clean_top_tokens(lm, b, K)
    acts = lm.run(b, capture=list(layers)).acts
    out = {"n_positions": int(attn.sum()), "layers": {}}
    for l in layers:
        h = acts[l].float()

        def cut(fn):
            return (h - fn(h).float())[attn]

        d = cut(P53.make_edit53(ops, l, K, attn, ex, "raw_zero", zero_mu, cls, fo))
        same = {"mean_code_at_zero": cut(R9C._jin_edit_u(ops, R2, l, K, attn, ex, zero_mu, cls, fo)),
                "library_ablation": cut(interv.jspace_topk_ablate(ops, l, K, attn, exclude=ex, mode="topk"))}
        r = cut(P53.make_edit53(ops, l, K, attn, ex, "rand_raw", zero_mu, cls, fo, seed=1))
        n = d.norm(dim=-1).clamp_min(1e-8)
        z = ops.readout(h[attn], l)
        z[:, ~ops.valid] = float("-inf")
        z.scatter_(1, ex[attn], float("-inf"))
        A = ops.atoms(l, z.topk(K, dim=-1).indices.reshape(-1)).reshape(-1, K, lm.d_model)
        before, after = (A @ h[attn][..., None])[..., 0].norm(dim=-1), (A @ (h[attn] - d)[..., None])[..., 0].norm(dim=-1)
        rel = {k_: ((v - d).norm(dim=-1) / n) for k_, v in same.items()}
        rel["random_length"] = (r.norm(dim=-1) / n - 1).abs()
        rel["coordinates_left"] = after / before.clamp_min(1e-8)
        out["layers"][str(l)] = {k_: {"median": float(v.median()), "max": float(v.max())} for k_, v in rel.items()}
        out["layers"][str(l)]["cos_random_zero_median"] = float(((r * d).sum(-1) / (r.norm(dim=-1) * n)).abs().median())
        out["layers"][str(l)]["size"] = float((n / h[attn].norm(dim=-1)).mean())
        del h, d, same, r, z, A
    out["ok"] = all(v[k_]["median"] < CHECK_TOL for v in out["layers"].values()
                    for k_ in ("mean_code_at_zero", "library_ablation", "random_length", "coordinates_left"))
    return out


def _sha() -> dict:
    fs = [f"{CODE}/{f}" if os.path.exists(f"{CODE}/{f}") else str(_HERE.parent / f) for f in CODE_FILES] + [str(_HERE)]
    return {os.path.basename(f): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in fs}


def _run79(stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import threading

    import torch

    t0 = time.time()
    torch.set_grad_enabled(False)
    P21, P16, P53 = _imp("run21_chain_imp79", "run21_chain.py"), _imp("run16_mhanomia_imp79", "run16_mhanomia.py"), _imp("run53_probe_imp79", "run53_probe.py")
    run21, run16 = prepare(P21, P16, P53)
    R2, _, _, R9C, _ = P21._mods()
    box = share_model(R2)
    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)
    wd = threading.Timer(float(cfg.get("load_kill", 200)), lambda: (print("load watchdog: model load too slow, exiting", flush=True), os._exit(3)))
    wd.daemon = True
    wd.start()
    import jsp.lens as L
    import jsp.lm as M

    spec = R2.MODELS[MODEL_KEY]
    lm = M.LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    ops = L.LensOps(lm, lens, cache_layers=len(P21.LAYERS) + 2)
    wd.cancel()
    out = {"lw600": "run79_zero_incontext", "stage": stage, "cfg": cfg, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": BAND, "k": K,
           "load_s": time.time() - t0, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "sha256": _sha(),
           "replacements": {"run21_chain": EDITS21, "run16_mhanomia": EDITS16}, "errors": {}}
    items = json.load(open(P21.PATHS["items"]))["items"]
    out["edit_check"] = edit_check(lm, ops, [lm.chat(P21.FREE_Q.format(story=it["story"], question=it["question"])) for it in items[:180:23]], P53, R2, R9C)
    print(f"[{time.time() - t0:.0f}s] edit check: {json.dumps(out['edit_check'])}", flush=True)
    if not out["edit_check"]["ok"] and not cfg.get("ignore_check"):
        raise RuntimeError(f"Run 79: the zero edit or its control is not what it should be: {out['edit_check']}")
    for name, fn, c in (("stories", run21, cfg["stories"]), ("sums", run16, cfg["sums"])):
        t1 = time.time()
        try:
            out[name] = fn(MODEL_KEY, stage, c, hf_vol, res_vol)
        except Exception as e:  # noqa: BLE001  (the other set still runs)
            import traceback

            out["errors"][name] = traceback.format_exc()[-4000:]
            print(f"{name}: ERROR {type(e).__name__}: {e}", flush=True)
        out.setdefault("seconds", {})[name] = time.time() - t1
        torch.cuda.empty_cache()
    out["wall_s"] = time.time() - t0
    print(f"Run 79 {stage}: {out['wall_s'] / 60:.1f} min, errors {list(out['errors'])}", flush=True)
    return out


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP79", "lw600-r79"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    image = (  # Run 21's image, plus the files Run 16 and the Run 53 edit need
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
        .add_local_file(str(V1 / "data" / "taskpool.json"), "/root/data/taskpool.json")
        .add_local_file(str(WS / "experiments/lw600/data/run21_items_v1.json"), "/root/lw600_items/run21_items_v1.json")
        .add_local_file(str(WS / "experiments/lw600/data/run16_items_v1.json"), "/root/lw600_items/run16_items_v1.json")
    )
    for _f in CODE_FILES:
        image = image.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    TIMEOUT_S, STARTUP_S = 12 * 60, 90  # the limits of the pre-registration's budget

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=[modal.Secret.from_name("huggingface-secret")],
                  timeout=TIMEOUT_S, startup_timeout=STARTUP_S, memory=98304, cpu=8, scaledown_window=2)
    def run79(stage: str, cfg_json: str) -> dict:
        return _run79(stage, json.loads(cfg_json), hf_vol, res_vol)
