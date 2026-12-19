"""lw600 Run 53b: Run 53 (run53_probe.py, imported unchanged) with the two mechanical checks of LW600_prereg_run53_addendum2.md. Pre-registration:
LW600_prereg_run53.md, addendum 1 and addendum 2 (binding). One app lw600-r53b (env LW600_APP53B): functions run53b (production) and
run53b_smoke (smoke); one container per call, one model per container.

run53_probe.py is imported with Modal hidden (it imports run52b_probe -> run52_probe -> run48 -> run46 -> run34b -> run34 and lesion_formats).
Its harness, streams, arms, seeds, foils and logs are used as they are. Run 53b adds only what addendum 2 needs:
  (a) the source of run53_probe._r53_main gets four exact insertions (each must match exactly once, else the container refuses to run), compiled
      into run53_probe's own namespace:
        - before the captured W2 pass and before each captured CH2 pass (clean model and L0 arms only, as in Run 53): the edit at the band's FIRST
          layer is wrapped by a recorder that, on the same input, repeats the edit's own selection (lens readout in chunks of 512 positions,
          valid vocabulary, the batch's clean top-10 excluded, top 10) and stores the selected ids per position; the edit itself runs unchanged;
        - smoke only, after the W2 pass of an L0 arm: W2 again, its rows put in a fixed shuffled order (numpy default_rng(53).permutation)
          and cut into batches of half the largest original batch size; the same edit (P34.make_edit34, the row's own fold, the class means of
          the two-step stream, the clean top-10 of the new batch); the residual captured at the same layers and compared with the first W2 pass
          (relative difference per position);
        - clean model, every choice stream: the mean next-token distribution over rows and orders, its five most likely tokens (string, mean
          probability) kept as "top5".
  (b) _full_clean (smoke, all items) gets two insertions: the greedy token per row and order ("top") and the top five as above.
  (c) run53_probe._prefix_compare is replaced (module attribute) by _prefix_compare53b: as before the largest absolute differences, plus per
      position the relative difference ||CH2 - W2|| / ||W2|| at every captured layer (the last prefix position under the mean target kept
      apart), at the band's first layer the number of elements that differ and by how many rounding steps of the activation's format, and the
      share of prefix positions whose ten selected vectors are the same set in CH2 and W2.
Results: /lw600/run34/<model>/<stage>_r53b/results.json on the volume paperA-results. Analysis: run53b_analyze.py.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
import textwrap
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


P53 = _imp("run53_probe_imp53b", "run53_probe.py")
P34 = P53.P34
CTX: dict = {}
SEL: dict = {}
SHUF_SEED = 53

EDITS_MAIN = [
    ("def _r53_main(L: dict) -> dict:", "def _r53_main_b(L: dict) -> dict:"),
    ('                lg, ro = lm.next_logits(B_["b"], edits=eds, capture=cap_layers(band), capture_pos=cp)\n',
     '                eds = _R53B_WRAP(eds, band, arm, B_["attn"], B_["ex"], ("W2", B_["bi"]))  # R53b: selection recorder at the first band layer\n'
     '                lg, ro = lm.next_logits(B_["b"], edits=eds, capture=cap_layers(band), capture_pos=cp)\n'),
    ('                    lg, ro = lm.next_logits(bb["b"], edits=eds, capture=cap_layers(band), capture_pos=cp)\n',
     '                    eds = _R53B_WRAP(eds, band, arm, bb["attn"], bb["ex"], ("CH2", bb["bi"], o))  # R53b\n'
     '                    lg, ro = lm.next_logits(bb["b"], edits=eds, capture=cap_layers(band), capture_pos=cp)\n'),
    ('        run_written("W2", band, arm, rec, True, cap)\n',
     '        run_written("W2", band, arm, rec, True, cap)\n'
     '        if cap and arm is not None and smoke:  # R53b: W2 again in a shuffled batch layout (smoke only)\n'
     '            _R53B_SHUF(ST, PREFIX, band, arm, R, cap_layers(band))\n'),
    ('                pr = lg.softmax(-1)\n',
     '                pr = lg.softmax(-1)\n'
     '                if arm is None:  # R53b: mean next-token distribution of the clean model\n'
     '                    out["_psum"] = pr.sum(0) if out.get("_psum") is None else out["_psum"] + pr.sum(0)\n'
     '                    out["_pn"] = out.get("_pn", 0) + int(pr.shape[0])\n'),
    ('        out["secs"] = time.time() - t_s\n        rec[sname] = out\n',
     '        if out.get("_psum") is not None:  # R53b\n'
     '            _v = out.pop("_psum") / out.pop("_pn")\n'
     '            _t = _v.topk(5)\n'
     '            out["top5"] = [[tok.decode([int(i_)]), float(p_)] for p_, i_ in zip(_t.values.tolist(), _t.indices.tolist())]\n'
     '        out["secs"] = time.time() - t_s\n        rec[sname] = out\n'),
]
EDITS_FULL = [
    ("def _full_clean(L: dict, R: dict, foils: list, ent_by_p: dict, idA: int, idB: int) -> None:",
     "def _full_clean_b(L: dict, R: dict, foils: list, ent_by_p: dict, idA: int, idB: int) -> None:"),
    ('            pr = lg.softmax(-1)\n',
     '            pr = lg.softmax(-1)\n'
     '            _PS["s"] = pr.sum(0) if _PS.get("s") is None else _PS["s"] + pr.sum(0)  # R53b\n'
     '            _PS["n"] = _PS.get("n", 0) + int(pr.shape[0])\n'),
    ('                d["pA"][o], d["pB"][o] = float(pr[r_, idA]), float(pr[r_, idB])\n',
     '                d["pA"][o], d["pB"][o] = float(pr[r_, idA]), float(pr[r_, idB])\n'
     '                d.setdefault("top", [None, None])[o] = int(lg[r_].argmax())  # R53b\n'),
    ('    R["full_clean"] = res\n',
     '    if _PS.get("s") is not None:  # R53b\n'
     '        _t = (_PS["s"] / _PS["n"]).topk(5)\n'
     '        res["top5"] = [[tok.decode([int(i_)]), float(p_)] for p_, i_ in zip(_t.values.tolist(), _t.indices.tolist())]\n'
     '    R["full_clean"] = res\n'),
]


def _patch(src: str, edits: list, tag: str) -> str:
    src = textwrap.dedent(src)
    for old, new in edits:
        c = src.count(old)
        if c != 1:
            raise RuntimeError(f"R53b {tag} edit: anchor found {c} times (must be 1): {old[:90]!r}")
        src = src.replace(old, new)
    return src


def patched_sources():
    return _patch(inspect.getsource(P53._r53_main), EDITS_MAIN, "main"), _patch(inspect.getsource(P53._full_clean), EDITS_FULL, "full_clean")


# ================================================================================================ the added pieces
def _sel_recorder(fn, layer: int, attn, ex, key, pos_chunk: int = 512):
    """repeats the L0 edit's own selection on the same input (make_edit34b's lines) and stores the ids per real position; then runs the edit"""
    import torch

    ops, K = CTX["ops"], CTX["K"]

    def f(resid):
        if resid.shape[1] == attn.shape[1]:
            m = attn.to(resid.device)
            sel = m.nonzero(as_tuple=False)
            h = resid[sel[:, 0], sel[:, 1]].float()
            out = []
            for s in range(0, h.shape[0], pos_chunk):
                hc = h[s : s + pos_chunk]
                exs = ex.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
                z = ops.readout(hc, layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, exs, float("-inf"))
                out.append(z.topk(K, dim=-1).indices)
                del z
            SEL[key] = (sel.cpu(), torch.cat(out).cpu())
        return fn(resid)

    return f


def _wrap53b(eds, band, arm, attn, ex, key):
    if band is None or arm not in ("L0mean", "L0zero"):
        return eds
    l0 = P34.BANDS[band][0]
    return [(l, _sel_recorder(fn, l, attn, ex, key) if l == l0 else fn) for l, fn in eds]


def _mant_bits(dtype) -> int:
    s = str(dtype)
    return 7 if "bfloat16" in s else (10 if "float16" in s else 23)


def _ulp_stats(A, B, dtype) -> dict:
    """elements of two activations (float copies of the same format) that differ, and by how many rounding steps of that format"""
    import torch

    d = (A - B).abs()
    nz = d > 0
    mag = torch.maximum(A.abs(), B.abs()).clamp_min(1e-30)
    ulp = torch.pow(2.0, torch.floor(torch.log2(mag)) - _mant_bits(dtype))
    st = torch.round(d / ulp)
    out = {"n_el": int(d.numel()), "n_diff": int(nz.sum()), "max_steps": float(st[nz].max()) if bool(nz.any()) else 0.0}
    for lo, hi, name in ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 1e30, ">4")):
        out["steps_" + name] = int(((st >= lo) & (st <= hi) & nz).sum())
    out["steps_0_but_diff"] = int(((st < 1) & nz).sum())
    return out


def _addulp(e: dict, u: dict) -> None:
    for k, v in u.items():
        if k == "max_steps":
            e[k] = max(e.get(k, 0.0), v)
        else:
            e[k] = e.get(k, 0) + v


def _sel_lookup(key):
    v = SEL.get(key)
    if v is None:
        return None
    sel, ids = v
    return {(int(r), int(p)): set(ids[k].tolist()) for k, (r, p) in enumerate(sel.tolist())}


def _prefix_compare53b(acts_w2: dict, acts_ch: dict, bb: dict, arm, order: int, R: dict, band) -> None:
    """Run 53's comparison (largest absolute differences) plus addendum 2's: per position relative difference at every captured layer; at the
    band's first layer the differing elements in rounding steps and the share of positions with the same ten selected vectors"""
    key = f"{band}|{arm}" if arm is not None else "clean"
    rec = R.setdefault("prefix_check", {}).setdefault(key, {})
    first = P34.BANDS[band][0] if band is not None else None
    is_mean = arm == "L0mean"
    sw = _sel_lookup(("W2", bb["src_bi"])) if (first is not None and arm in ("L0mean", "L0zero")) else None
    sc = _sel_lookup(("CH2", bb["bi"], order)) if sw is not None else None
    for l, a_ch in acts_ch.items():
        a_w = acts_w2[l]
        e = rec.setdefault(str(l), {"max_but_last": 0.0, "max_last": 0.0, "n_rows": 0, "rel": [], "rel_last": []})
        for r_, pb in enumerate(bb["src_pb"]):
            n0 = len(bb["rows"][r_]["pre"])
            A, B = a_w[pb, :n0].float(), a_ch[r_, :n0].float()
            dif = (A - B).abs()
            if n0 > 1:
                e["max_but_last"] = max(e["max_but_last"], float(dif[: n0 - 1].max()))
            e["max_last"] = max(e["max_last"], float(dif[n0 - 1].max()))
            rel = ((A - B).norm(dim=-1) / A.norm(dim=-1).clamp_min(1e-12)).tolist()
            m = n0 - 1 if is_mean else n0
            e["rel"] += [float(f"{x:.4g}") for x in rel[:m]]
            if is_mean:
                e["rel_last"].append(float(f"{rel[n0 - 1]:.4g}"))
            if l == first and arm is not None:
                _addulp(e.setdefault("ulp", {}), _ulp_stats(A[:m], B[:m], a_ch.dtype))
                if sw is not None and sc is not None:
                    ss = e.setdefault("sel_same", [0, 0])
                    for p in range(m):
                        a_, b_ = sw.get((pb, p)), sc.get((r_, p))
                        if a_ is not None and b_ is not None:
                            ss[0] += int(a_ == b_)
                            ss[1] += 1
        e["n_rows"] += len(bb["src_pb"])
        e["dtype"] = str(a_ch.dtype)
        if l == first and arm is not None and (sw is None or sc is None):
            e["sel_missing"] = True


def _w2_shuffle(ST: dict, PREFIX: dict, band, arm, R: dict, layers) -> None:
    """smoke only: W2 again under the same L0 edit with its rows in a shuffled order (default_rng(53)) cut into batches of half the largest
    original batch size; captured at the same layers; per position relative difference against the first W2 pass"""
    import numpy as np
    import torch

    lm, ops, OLD, C, K, EK, dev = CTX["lm"], CTX["ops"], CTX["OLD"], CTX["C"], CTX["K"], CTX["EK"], CTX["dev"]
    S = ST["two"]
    n = S["n"]
    where = {}
    for B_ in S["batches"]:
        for pb, i in enumerate(B_["bidx"]):
            where[i] = (B_["bi"], pb)
    perm = [int(x) for x in np.random.default_rng(SHUF_SEED).permutation(n)]
    size = max(1, max(len(B_["bidx"]) for B_ in S["batches"]) // 2)
    op = P53.L0_ARMS[arm]
    key = f"{band}|{arm}"
    rec = R.setdefault("w2_shuffle", {}).setdefault(key, {"batch_size": size, "layers": {}})
    for s in range(0, n, size):
        rows = perm[s : s + size]
        b = lm.encode([S["prompts"][i] for i in rows])
        attn = b.attn.bool()
        cls = OLD._position_classes(attn)
        fo = torch.as_tensor([1 - (i % 2) for i in rows], device=dev)
        ex = C.clean_top_tokens(lm, b, EK)
        eds = [(l, P34.make_edit34(ops, l, K, attn, ex, op, S["MU"][l], cls, fo, seed=0, orth_against=OLD._orth_against)) for l in P34.BANDS[band]]
        T_ = b.ids.shape[1]
        cp = torch.arange(T_, device=dev)[None, :].expand(len(rows), T_)
        _, ro = lm.next_logits(b, edits=eds, capture=layers, capture_pos=cp)
        for l in layers:
            e = rec["layers"].setdefault(str(l), {"rel": [], "max_abs": 0.0})
            for r_, i in enumerate(rows):
                bi, pb = where[i]
                n0 = int(b.lengths[r_])
                A = PREFIX["W2"][bi][l][pb, :n0].float()
                Bx = ro.acts[l][r_, :n0].float()
                e["max_abs"] = max(e["max_abs"], float((A - Bx).abs().max()))
                e["rel"] += [float(f"{x:.4g}") for x in ((A - Bx).norm(dim=-1) / A.norm(dim=-1).clamp_min(1e-12)).tolist()]
        del b, ro, eds


def _r53b_main(L: dict) -> dict:
    CTX.clear()
    CTX.update({k: L[k] for k in ("lm", "ops", "OLD", "C", "K", "EK", "dev", "tok")})
    SEL.clear()
    return P53.__dict__["_r53_main_b"](L)


def build_run53b():
    main_src, full_src = patched_sources()
    d53 = P53.__dict__
    d53["_R53B_WRAP"] = _wrap53b
    d53["_R53B_SHUF"] = _w2_shuffle
    d53["_PS"] = {}
    exec(compile(main_src, f"<run53b patched {P53.__file__} _r53_main>", "exec"), d53)
    exec(compile(full_src, f"<run53b patched {P53.__file__} _full_clean>", "exec"), d53)
    d53["_full_clean"] = d53["_full_clean_b"]  # the patched main calls _full_clean by its module name
    d53["_prefix_compare"] = _prefix_compare53b
    src = P53.patched_source()
    d = P34.__dict__
    d["_R52_DET_CTX"] = P53.P52._det_ctx
    d["_R53_MAIN"] = _r53b_main
    exec(compile(src, f"<run53b patched {P34.__file__}>", "exec"), d)
    return d["_run34_r53"], src, main_src, full_src


def _run53b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    P53.install(model_key)
    P53.P46.CUR["ex"] = None
    P53.P48.CUR48["normchk"] = []
    P53.__dict__["_PS"].clear() if "_PS" in P53.__dict__ else None
    fn, src, msrc, fsrc = build_run53b()
    cfg = dict(cfg)
    cfg["det_probe"] = False
    cfg["conds"] = []
    cfg.setdefault("smoke_n", P53.SMOKE_N)
    r = fn(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run53b"
    r["r53b_meta"] = {"edits_main": len(EDITS_MAIN), "edits_full": len(EDITS_FULL), "patched_sha": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                      (("run34", src), ("r53_main", msrc), ("full_clean", fsrc))}, "bands": P53.BANDS53[model_key], "shuffle_seed": SHUF_SEED}
    if model_key == "gemma27":
        nc = P53.P48.CUR48["normchk"]
        r["normchk"] = {"max_rel": max((x["max_rel"] for x in nc), default=None), "n": len(nc)}
    try:
        import torch

        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        r["peak_gpu_gb"] = None
    return r


MODAL_TIMEOUT_S = int(os.environ.get("LW600_R53B_TIMEOUT", "2400"))
SMOKE_TIMEOUT_S = int(os.environ.get("LW600_R53B_SMOKE_TIMEOUT", "540"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP53B", "lw600-r53b"))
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
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run53b(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 53b production: Run 53's conditions with addendum 2's prefix and letter records"""
        return _run53b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run53b_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 53b smoke: Run 53's smoke plus the W2 shuffled-layout comparison and the clean top-five tokens"""
        return _run53b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
