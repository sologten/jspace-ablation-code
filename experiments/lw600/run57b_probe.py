"""lw600 Run 57b: the same pairs as Run 57, every pair run, the effect of the changed word as the main score. Pre-registration:
LW600_prereg_run57b.md (binding; committed 2026-12-05 07:06:52 UTC), and LW600_prereg_run57.md with its addendum 1 for everything it does not
change. One app lw600-r57b (env LW600_APP57B): functions run57b_smoke (timeout 900 s) and run57b (production, timeout 3,600 s).

run57_probe.py is imported unchanged (and through it run53e/53c/53b/53_probe.py, run52b/52_probe.py, run48/46/34b/34_probe.py, lesion_formats.py).
Its harness, streams, arms, BOTH-SPARED on the choice streams, MEAN-P, doses, recorder and CUE / MASK are used as they are. Run 57b changes, one by one:
 (1) Every pair is run: the rows are all of run57_rows_v1.json's rows_all (192 questions, blocks of two pairs), passed as cfg r57_rows by the
     launcher in both calls. No production list. The data files of Run 57 are used unchanged (their sha256 are recorded in the result).
 (2) W2-BS (new conditions <REC>|W2BSmean and <REC>|W2BSzero; dispatched by _run_cond57b, which wraps the harness's run_cond and passes every
     other condition to it unchanged): the first-token pass of the written two-step prompt (W2's own batches, make_edit34 raw_mean / raw_zero,
     the two-step stream's class means and folds, Run 53's seed formula), with the exclusion list of each batch widened by two columns: at the
     last real position of each row the row's target token and its W2R token (the first tokens of both answers of the pair), at every other
     position the position's own first excluded id again (the set unchanged). _w2_last records per row the logits and the full-vocabulary ranks
     of the two tokens and, at the last position at every band layer, whether each token's vector was among the ten most active (lens readout top
     10, valid vocabulary, before the exclusion) and whether it was removed (the edit's own selection repeated on the same input over all real
     positions in chunks of 512). The same pass and record without the widened list (the plain edit), and the ranks under the control
     (rand_raw) and the clean model, are made in the W2BSmean condition (plain zero in W2BSzero), so they can be compared.
 (3) The GPU name, CUDA / cuDNN versions and the arithmetic flags (TF32 for matmul and cuDNN, cudnn.benchmark, cudnn.deterministic,
     deterministic algorithms) go into the result of every call (_env_info).
 (4) Production order (order57b): clean, CUE / MASK, then on the band of record L0 mean, rand_raw, L0 zero, BOTH-SPARED mean, BOTH-SPARED zero,
     W2-BS mean, W2-BS zero, MEAN-P, noise 2, basis 32, noise 1.5, basis 24, noise 3, basis 48; the second band L0 mean, rand_raw, L0 zero, then
     <SEC>|W2ranks (the plain edit's last-position record and the two ranks under both targets, and the control's ranks, on the second band, so
     that the median rank can be printed there too; first-token passes only); the shuffled second layout of W2-8. Smoke: the anchor (as Run 57), the clean model on all pairs with CUE / MASK, and the first 12 pairs under
     every kind of arm at one dose on both bands including W2-BS.
 (5) Results go to /lw600/run34/<model>/<stage>_r57bp/ and <stage>_r57b/ on the volume (new tags; Run 57's files are not touched).
Run 57's module functions are bound in memory for this process only (run57_probe.order57 -> order57b, build_run57 -> a version that installs
_r57b_main as the harness's _R57_MAIN); no file is changed.
Analysis: run57b_analyze.py.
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


P57 = _imp("run57_probe_imp57b", "run57_probe.py")
P53 = P57.P53
P53B = P57.P53B
P34 = P57.P34
ITEMS = P57.ITEMS
DATA57 = P57.DATA57
W2BS = {"W2BSmean": "L0mean", "W2BSzero": "L0zero", "W2ranks": None}
_BUILD57 = P57.build_run57


def order57b(model_key: str, smoke: bool = False) -> list:
    rec, sec = P57.BANDS57[model_key]["REC"], P57.BANDS57[model_key]["SEC"]
    doses = ["noise2", "basis32"] if smoke else ["noise2", "basis32", "noise1.5", "basis24", "noise3", "basis48"]
    out = ["clean"] + ([] if smoke else ["cuemask"])
    out += [f"{rec}|{a}" for a in ["L0mean", "rand_raw", "L0zero", "L0meanBS", "L0zeroBS", "W2BSmean", "W2BSzero", "MEANP"] + doses]
    out += [f"{sec}|{a}" for a in ("L0mean", "rand_raw", "L0zero", "W2ranks")]
    out += ["end_shuffle"]
    return out


def ex_last_two(ex, last, t1, t2):
    """exclusion list [B, T, k] with two more columns: (t1, t2) of the row at its last real position, the position's own first id elsewhere"""
    import torch

    B, T, _ = ex.shape
    first = ex[..., :1].expand(B, T, 2)
    at_last = torch.zeros(B, T, dtype=torch.bool, device=ex.device)
    at_last[torch.arange(B, device=ex.device), last.to(ex.device)] = True
    sp = torch.stack([t1.to(ex.device), t2.to(ex.device)], -1)[:, None, :].expand(B, T, 2)
    extra = torch.where(at_last[..., None], sp, first)
    return torch.cat([ex, extra], -1).contiguous(), at_last


def _w2_last(LL: dict, band, arm, spare_both: bool, record: bool) -> dict:
    """the first-token pass of W2 under arm (None = clean) on band; returns per row lt, ln, ranks; with record, per band layer at the last
    position [t among the ten most active, t removed, n among the ten most active, n removed] (t = target, n = the other answer's first token)"""
    import torch

    lm, ops, OLD, S2, K = LL["lm"], LL["ops"], LL["OLD"], LL["S2"], int(LL["K"])
    ST, rows_meta, dev = LL["ST"], LL["rows_meta"], LL["dev"]
    S = ST["two"]
    n = S["n"]
    out = {"band": band, "arm": arm, "spare_both": spare_both, "lt": [None] * n, "ln": [None] * n, "rank_t": [None] * n, "rank_n": [None] * n,
           "pred": [None] * n, "rec": [None] * n, "ex_check": True, "complete": True}
    t0 = time.time()
    for B_ in S["batches"]:
        if time.time() - LL["t_start"] > LL["t_hard"]:
            out["complete"] = False
            break
        nb = len(B_["bidx"])
        tg = torch.as_tensor([int(S["tgt"][i]) for i in B_["bidx"]], device=dev)
        fl = torch.as_tensor([int(rows_meta[S["row_item"][i]]["W2R_tok"]) for i in B_["bidx"]], device=dev)
        last = B_["b"].last.to(dev)
        ex = B_["ex"]
        if spare_both:
            ex2, at_last = ex_last_two(ex, last, tg, fl)
            k = ex.shape[-1]
            real = B_["attn"].to(ex.device)
            other = real & ~at_last
            out["ex_check"] = out["ex_check"] and bool((ex2[..., :k] == ex).all()) and bool((ex2[..., k:][other] == ex[..., :1][other].expand(-1, 2)).all()) \
                and bool((ex2[..., k:][at_last] == torch.stack([tg, fl], -1).to(ex.device)).all())
        else:
            ex2 = ex
        eds = []
        recs = {}
        if arm is not None:
            op = P53.L0_ARMS[arm]
            sd = S2._jab_seed(0, P34.STREAM_ID["two"] * 10 + P34.BAND_CODE[band], B_["bi"], P34.OP_CODE[op])
            for l in P34.BANDS[band]:
                fn = P34.make_edit34(ops, l, K, B_["attn"], ex2, op, S["MU"][l], B_["cls"], B_["fo"], seed=sd, orth_against=OLD._orth_against)
                if record and op != "rand_raw":
                    fn = _rec_last(fn, l, B_["attn"], ex2, last, tg, fl, ops, K, recs)
                eds.append((l, fn))
        lg = lm.next_logits(B_["b"], edits=eds)[0].float()
        rt = (lg > lg.gather(1, tg[:, None])).sum(-1) + 1
        rn = (lg > lg.gather(1, fl[:, None])).sum(-1) + 1
        pred = lg.argmax(-1)
        for pb, i in enumerate(B_["bidx"]):
            out["lt"][i] = float(lg[pb, tg[pb]])
            out["ln"][i] = float(lg[pb, fl[pb]])
            out["rank_t"][i] = int(rt[pb])
            out["rank_n"][i] = int(rn[pb])
            out["pred"][i] = int(pred[pb])
            if recs:
                out["rec"][i] = {str(l): v[pb] for l, v in recs.items()}
        del eds, lg
    out["secs"] = time.time() - t0
    vals = [x for r in out["rec"] if r for x in r.values()]
    out["n_removed_t"] = sum(v[1] for v in vals)
    out["n_removed_n"] = sum(v[3] for v in vals)
    out["n_cells"] = len(vals)
    return out


def _rec_last(fn, layer, attn, ex, last, tg, fl, ops, K, recs, pos_chunk: int = 512):
    """repeats make_edit34b's selection on the same input (all real positions, chunks of 512) and records the two tokens at the last position"""
    import torch

    def f(resid):
        if resid.shape[1] == attn.shape[1]:
            m = attn.to(resid.device)
            sel = m.nonzero(as_tuple=False)
            h = resid[sel[:, 0], sel[:, 1]].float()
            isl = sel[:, 1] == last.to(resid.device)[sel[:, 0]]
            res = [None] * int(attn.shape[0])
            for s in range(0, h.shape[0], pos_chunk):
                hc = h[s : s + pos_chunk]
                z = ops.readout(hc, layer)
                z[:, ~ops.valid] = float("-inf")
                raw = z.topk(10, dim=-1).indices
                exs = ex.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
                z.scatter_(1, exs, float("-inf"))
                ids = z.topk(K, dim=-1).indices
                del z
                for q in isl[s : s + pos_chunk].nonzero(as_tuple=False).flatten().tolist():
                    r = int(sel[s + q, 0])
                    t, u = int(tg[r]), int(fl[r])
                    res[r] = [int((raw[q] == t).any()), int((ids[q] == t).any()), int((raw[q] == u).any()), int((ids[q] == u).any())]
            recs[layer] = res
        return fn(resid)

    return f


def _run_cond57b(LL: dict, orig):
    def run_cond(cname: str) -> None:
        if cname == "clean" or "|" not in cname or cname.split("|")[1] not in W2BS:
            return orig(cname)
        band, a = cname.split("|")
        arm = W2BS[a]
        t_c = time.time()
        if a == "W2ranks":  # the second band: the plain edit's last-position record and ranks under both targets, the control's ranks
            rec = {"band": band, "w2ranks": True, "W2plain_mean": _w2_last(LL, band, "L0mean", False, True),
                   "W2plain_zero": _w2_last(LL, band, "L0zero", False, True), "W2ctrl": _w2_last(LL, band, "rand_raw", False, False)}
            rec["secs"] = time.time() - t_c
            LL["R"]["conds"][cname] = rec
            LL["save"]()
            return None
        rec = {"band": band, "arm": arm, "w2bs": True}
        rec["W2BS"] = _w2_last(LL, band, arm, True, True)
        rec["W2plain"] = _w2_last(LL, band, arm, False, True)
        if a == "W2BSmean":
            rec["W2clean"] = _w2_last(LL, band, None, False, False)
            rec["W2ctrl"] = _w2_last(LL, band, "rand_raw", False, False)
        rec["secs"] = time.time() - t_c
        LL["R"]["conds"][cname] = rec
        LL["log"](f"{cname}: W2-BS removals t {rec['W2BS']['n_removed_t']} n {rec['W2BS']['n_removed_n']} of {rec['W2BS']['n_cells']} cells; "
                  f"list check {rec['W2BS']['ex_check']} ({rec['secs']:.1f}s)")
        LL["save"]()

    return run_cond


def _r57b_main(LL: dict):
    LL2 = dict(LL)
    LL2["run_cond"] = _run_cond57b(LL2, LL["run_cond"])
    return P57._r57_main(LL2)


def _build57b():
    r = _BUILD57()
    P53.__dict__["_R57_MAIN"] = _r57b_main
    return r


def _env_info() -> dict:
    out = {}
    try:
        import torch

        out["torch"] = torch.__version__
        out["cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        out["gpu_capability"] = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
        out["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
        out["tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
        out["bf16_reduced_precision_reduction"] = bool(getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", False))
        out["fp16_reduced_precision_reduction"] = bool(getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False))
        out["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        out["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        out["deterministic_algorithms"] = bool(torch.are_deterministic_algorithms_enabled())
        out["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        import transformers

        out["transformers"] = transformers.__version__
        try:
            import importlib.metadata as im

            out["jacobian_lens"] = im.version("jacobian-lens") if any(d.metadata["Name"] == "jacobian-lens" for d in im.distributions()) else None
        except Exception:  # noqa: BLE001
            out["jacobian_lens"] = None
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:300]
    return out


def _run57b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    """Run 57's _run57 path with Run 57b's tags, rows, order and the W2-BS conditions"""
    import hashlib

    P57.order57 = order57b
    P57.build_run57 = _build57b
    P57.STATE57["t0"] = None
    P57._t0()
    P57.install57(model_key)
    P53.P46.CUR["ex"] = None
    P53.P48.CUR48["normchk"] = []
    fn, src, msrc, fsrc = P57.build_run57()
    smoke = stage == "smoke"
    items_dir = cfg.get("items_dir", ITEMS)
    files = {k: f"{items_dir}/{v}" for k, v in DATA57.items()}
    rows_doc = json.load(open(files["rows"]))
    P57.STATE57["rows_doc"] = rows_doc
    base = {k: cfg[k] for k in ("t_max", "t_hard", "load_kill", "old_path") if k in cfg}
    base.update({"det_probe": False, "conds": [], "full_clean": False})
    out = {"lw600_run": "run57b", "model_key": model_key, "stage": stage, "cfg": {k: v for k, v in cfg.items() if k != "r57_rows"},
           "files_sha256": {k: hashlib.sha256(open(v, "rb").read()).hexdigest() for k, v in files.items() if os.path.exists(v)}, "env": _env_info()}
    P57.STATE57["part"] = "paper"
    P57.STATE57["mode"] = "anchor"
    P57.STATE57["order"] = [f"{P57.ANCHOR_BAND[model_key]}|L0mean", f"{P57.ANCHOR_BAND[model_key]}|L0zero"]
    cfg_p = dict(base, tag="_r57bp", smoke_n=P53.SMOKE_N)
    for k in ("paths_paper", "paths53_paper", "test_keep_all"):
        if k in cfg:
            cfg_p[{"paths_paper": "paths", "paths53_paper": "paths53"}.get(k, k)] = cfg[k]
    if "open" in P34.import_old(cfg.get("old_path")).__dict__.get("_load_anthropic_items").__globals__ and not cfg.get("paths_paper"):
        raise RuntimeError("R57b: the old loader's open() is already redirected before the paper's part")
    out["paper"] = fn(model_key, stage, cfg_p, hf_vol, res_vol)
    P57.STATE57["part"] = "r57"
    rows = list(cfg.get("r57_rows") or rows_doc["rows_all"])
    if rows != list(rows_doc["rows_all"]):
        raise RuntimeError("R57b: the rows must be all rows of run57_rows_v1.json in its order")
    P57.STATE57["mode"] = "clean_all" if smoke else "production"
    if smoke:
        P57.STATE57["order"] = ["clean", "cuemask"]
        P57.STATE57["smoke_sub"] = order57b(model_key, smoke=True)
    else:
        P57.STATE57["order"] = order57b(model_key)
        P57.STATE57["smoke_sub"] = None
    paths = {"mh": files["mh"], "ps": files["ps"], "items22": files["items22"]}
    paths.update(cfg.get("paths_r57_extra") or {})
    cfg_r = dict(base, tag="_r57b", smoke_n=len(rows), r57_rows=rows, r57_keep_all=True, paths=paths,
                 paths53={"foils": files["foils"], "checked": files["checked"]})
    out["r57"] = fn(model_key, stage, cfg_r, hf_vol, res_vol)
    out["env_end"] = _env_info()
    out["r57_meta"] = {"edits_run34": len(P57.EDITS_RUN34), "edits_main": len(P57.EDITS_MAIN57), "patched_sha": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                       (("run34", src), ("r53_main", msrc), ("full_clean", fsrc))}, "bands": P57.BANDS57[model_key], "anchor_band": P57.ANCHOR_BAND[model_key],
                       "rows": rows, "rows_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(), "paper_info": P57.STATE57["paper_info"]}
    try:
        import torch

        out["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["peak_gpu_gb"] = None
    out["wall_s"] = time.time() - P57.STATE57["t0"]
    out["usd_est"] = out["wall_s"] / 60 * 0.095
    return json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


MODAL_TIMEOUT_S = 3600
SMOKE_TIMEOUT_S = 900
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP57B", "lw600-r57b"))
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
               "run53_probe.py", "run53b_probe.py", "run53c_probe.py", "run53e_probe.py", "run57_probe.py"):
        image = image.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run57b(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 57b production: the paper's two-step stream (MEAN-P's means), then all 96 pairs under every condition"""
        return _run57b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run57b_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 57b smoke: the anchor, the clean model on all pairs, the first 12 pairs under every kind of arm including W2-BS"""
        return _run57b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
