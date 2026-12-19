"""lw600 Run 53e: two controls asked for by the blind audit of Run 53 (LW600_prereg_run53_addendum5.md; pre-registration LW600_prereg_run53.md and
addenda 1 to 5, binding). One app lw600-r53e (env LW600_APP53E): function run53e (production only; addendum 5 authorises no smoke call).

run53c_probe.py is imported unchanged (it imports run53b_probe.py and, through it, run53_probe.py unchanged). Its harness runs as it ran in Run 53c:
Run 52's patched _run34 (items, clean-correct filter, streams, cross-fitted position-class means, batches, clean passes, clean top-10 exclusion
lists), then run53_probe._r53_main with Run 53b's and Run 53c's insertions, which builds the foil information and every choice batch (CH2, CH2SB, CH1,
CHB, two orders) exactly as before. Run 53e adds two more exact insertions to that patched source (each must match exactly once):
  (e1) in run_choice, just before an edit is put into the list of edits of a choice batch: `fn = _R53E_WRAP(fn, l, bb, o, sname, band, arm)`.
       The wrapper is inactive (returns fn itself) unless a Run 53e condition is running. When active it repeats the edit's own selection on the same
       input (make_edit34b's lines: lens readout in chunks of 512 real positions, valid vocabulary, the batch's exclusion list, top 10) and records,
       then runs the edit unchanged:
         - at every appended position (option lines and final line) of every choice stream: whether the vector of " A" or " B" was selected
           (removed); counts per stream;
         - for CH2, at the final position of every row and every band layer: for each letter whether its vector is among the ten most active
           (readout top 10 over the valid vocabulary, before the exclusion), whether it is in the exclusion list (spared), and whether it was
           selected (removed).
  (e2) just before Run 53's condition loop: `return _R53E_MAIN(dict(locals()))`. Run 53's and Run 53c's conditions and the end-of-call shuffle are
       not run; _r53e_main runs Run 53e's conditions on the choice batches built above, through run53_probe's own run_choice (flags as in Run 53:
       measure and letter_diag on CH2):
         <rep band>|L0mean   the Run 53 edit (mean target) again, choice streams only, same batches (reproduction check; Gemma EARLY 24-38, Qwen
                             HEAVY 28-59). The record of (e1) is kept.
         opts_alone          the clean model, no edit, prompt = only the appended tokens of every choice row (the token ids of the choice prompt
                             from the end of the item's prompt on: they start with the newline token), both orders, every choice stream. Reported
                             beside (Gemma): the same with the BOS token in front (the token the harness puts before every prompt).
         <band>|L0meanBS     BOTH-SPARED: the Run 53 edit (make_edit34b raw_mean, the stream's class means and folds, Run 53c's batches) with the
         <band>|L0zeroBS     exclusion list of each choice batch replaced by one with two more columns: at every appended position the ids of " A"
                             and " B", at every other position (prefix and padding) the position's own first excluded id again (a duplicate:
                             the excluded set there is unchanged). Bands: Gemma EARLY, LATE-W, LATE-P, FULL; Qwen LATE-P, HEAVY, FULL.
       The swapped lists are checked in the container (columns 0-9 equal the old list everywhere; the two new columns equal the letters at appended
       positions and the old first column elsewhere) and restored after each condition.
Results: /lw600/run34/<model>/run_r53e/results.json on the volume paperA-results. Analysis: run53e_analyze.py.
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


P53C = _imp("run53c_probe_imp53e", "run53c_probe.py")
P53B = P53C.P53B
P53 = P53C.P53
P34 = P53C.P34
REP_BAND = {"gemma27": "EARLY", "qwen27": "HEAVY"}
BS_BANDS = {"gemma27": ("EARLY", "LATE-W", "LATE-P", "FULL"), "qwen27": ("LATE-P", "HEAVY", "FULL")}
ECTX: dict = {"on": None}

EDITS_E = [
    ('                        eds.append((l, fn))\n',
     '                        fn = _R53E_WRAP(fn, l, bb, o, sname, band, arm)  # R53e: letter record (inactive outside Run 53e conditions)\n'
     '                        eds.append((l, fn))\n'),
    ('    order = cfg.get("conds53") or run_order53(model_key, smoke)\n',
     '    return _R53E_MAIN(dict(locals()))  # R53e: Run 53e\'s conditions on the choice batches built above\n'
     '    order = cfg.get("conds53") or run_order53(model_key, smoke)\n'),
]


def run_order53e(model_key: str) -> list:
    out = [f"{REP_BAND[model_key]}|L0mean", "opts_alone"]
    out += [f"{b}|L0meanBS" for b in BS_BANDS[model_key]]
    out += [f"{b}|L0zeroBS" for b in BS_BANDS[model_key]]
    return out


def patched_sources():
    ms, fs = P53C.patched_sources()
    return P53B._patch(ms, EDITS_E, "main53e"), fs


# ================================================================================================ the added pieces
def ex_both_spared(ex, app_mask, idA: int, idB: int):
    """the exclusion list [B, T, k] with two more columns: (idA, idB) at appended positions, the position's own first id twice elsewhere"""
    import torch

    app = app_mask.to(ex.device)
    first = ex[..., :1]
    extra = torch.cat([first, first], -1).clone()
    extra[..., 0] = torch.where(app, torch.full_like(extra[..., 0], int(idA)), extra[..., 0])
    extra[..., 1] = torch.where(app, torch.full_like(extra[..., 1], int(idB)), extra[..., 1])
    return torch.cat([ex, extra], -1).contiguous()


def ex_check(ex, exbs, app_mask, attn, idA: int, idB: int) -> dict:
    """the BOTH-SPARED list differs from the old one only at appended positions and only by the two letters (vectorised)"""
    import torch

    k = ex.shape[-1]
    app = app_mask.to(ex.device)
    real = attn.to(ex.device).bool()
    same_old = bool((exbs[..., :k] == ex).all())
    other = real & ~app
    dup_ok = bool((exbs[..., k:][other] == ex[..., :1][other].expand(-1, 2)).all()) if bool(other.any()) else True
    let = torch.tensor([int(idA), int(idB)], device=ex.device)
    app_ok = bool((exbs[..., k:][app] == let[None, :]).all()) if bool(app.any()) else True
    return {"old_columns_equal": same_old, "non_appended_extra_is_duplicate": dup_ok, "appended_extra_is_letters": app_ok, "n_app": int(app.sum()),
            "n_other_real": int(other.sum()), "width": [int(k), int(exbs.shape[-1])]}


def _record(resid, layer: int, bb: dict, o: int, sname: str, on: dict, pos_chunk: int = 512) -> None:
    """repeats make_edit34b's selection on the same input (the batch's current exclusion list) and records the letters (see the docstring)"""
    import torch

    ops, K, idA, idB = ECTX["ops"], ECTX["K"], ECTX["idA"], ECTX["idB"]
    m = bb["attn"].to(resid.device)
    sel = m.nonzero(as_tuple=False)
    if sel.numel() == 0:
        return
    h = resid[sel[:, 0], sel[:, 1]].float()
    ex = bb["ex"].to(resid.device)
    app = bb["app_mask"].to(resid.device)[sel[:, 0], sel[:, 1]]
    last = (bb["b"].lengths.to(resid.device) - 1)
    isl = sel[:, 1] == last[sel[:, 0]]
    a = on["app"].setdefault(sname, {"cells": 0, "letter_removed": 0, "A_removed": 0, "B_removed": 0, "final_cells": 0, "final_letter_removed": 0})
    off = ECTX["off"][(sname, o, id(bb))]
    for s in range(0, h.shape[0], pos_chunk):
        hc = h[s : s + pos_chunk]
        z = ops.readout(hc, layer)
        z[:, ~ops.valid] = float("-inf")
        raw = z.topk(10, dim=-1).indices
        exs = ex[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
        z.scatter_(1, exs, float("-inf"))
        ids = z.topk(K, dim=-1).indices
        del z
        rA, rB = (ids == idA).any(-1), (ids == idB).any(-1)
        ac = app[s : s + pos_chunk]
        fc = isl[s : s + pos_chunk]
        a["cells"] += int(ac.sum())
        a["letter_removed"] += int(((rA | rB) & ac).sum())
        a["A_removed"] += int((rA & ac).sum())
        a["B_removed"] += int((rB & ac).sum())
        a["final_cells"] += int(fc.sum())
        a["final_letter_removed"] += int(((rA | rB) & fc).sum())
        if sname == "CH2":
            tA, tB = (raw == idA).any(-1), (raw == idB).any(-1)
            xA, xB = (exs == idA).any(-1), (exs == idB).any(-1)
            for q in fc.nonzero(as_tuple=False).flatten().tolist():
                g = off + int(sel[s + q, 0])
                on["final"][o].setdefault(str(g), {})[str(layer)] = [int(tA[q]), int(xA[q]), int(rA[q]), int(tB[q]), int(xB[q]), int(rB[q])]


def _wrap53e(fn, layer: int, bb: dict, o: int, sname: str, band, arm):
    on = ECTX.get("on")
    if on is None or band is None or arm is None:
        return fn

    def f(resid):
        if resid.shape[1] == bb["attn"].shape[1]:
            _record(resid, layer, bb, o, sname, on)
        return fn(resid)

    return f


def _opts_alone(L: dict, E: dict) -> None:
    """clean model, no edit: only the appended tokens of every choice row (both orders, every stream); Gemma also with BOS in front (reported)"""
    import torch
    from jsp.lm import Batch

    lm, tok, dev, CH = L["lm"], L["tok"], L["dev"], L["CH"]
    idA, idB = L["idA"], L["idB"]
    pad_id = int(tok.pad_token_id)
    bos = tok.bos_token_id
    t0 = time.time()
    out = {}
    for s in P53.CH_STREAMS:
        rec = {"check": {}, "variants": {}}
        rows_o = [[r for bb in CH[s][o] for r in bb["rows"]] for o in (0, 1)]
        has_bos = bos is not None and all(r["pre"][0] == int(bos) for o in (0, 1) for r in rows_o[o])
        variants = ["plain"] + (["bos"] if has_bos else [])
        for var in variants:
            nrow = len(rows_o[0])
            v = {"lA": [[None, None] for _ in range(nrow)], "lB": [[None, None] for _ in range(nrow)], "pA": [[None, None] for _ in range(nrow)],
                 "pB": [[None, None] for _ in range(nrow)], "top": [[None, None] for _ in range(nrow)], "ids": [[None, None] for _ in range(nrow)]}
            n_bad = n_shared = n_tok = n_contains = 0
            for o in (0, 1):
                rows = rows_o[o]
                seqs = []
                for r in rows:
                    app = [int(t) for t in r["ids"][len(r["pre"]):]]
                    seq = ([int(bos)] if var == "bos" else []) + app
                    seqs.append(seq)
                    body = seq[1:] if var == "bos" else seq
                    if body != r["ids"][len(r["pre"]):] or len(body) != len(r["ids"]) - len(r["pre"]):
                        n_bad += 1
                    pre_set = set(int(t) for t in r["pre"]) - ({int(bos)} if bos is not None else set())
                    n_shared += sum(1 for t in body if t in pre_set)
                    n_tok += len(body)
                    pre_wo = [int(t) for t in r["pre"] if bos is None or int(t) != int(bos)]
                    if any(seq[i : i + len(pre_wo)] == pre_wo for i in range(0, max(0, len(seq) - len(pre_wo)) + 1)) and pre_wo:
                        n_contains += 1
                for s0 in range(0, len(seqs), 64):
                    chunk = seqs[s0 : s0 + 64]
                    Lm = max(len(x) for x in chunk)
                    ids = torch.full((len(chunk), Lm), pad_id, dtype=torch.long, device=dev)
                    att = torch.zeros((len(chunk), Lm), dtype=torch.long, device=dev)
                    for r_, x in enumerate(chunk):
                        ids[r_, : len(x)] = torch.as_tensor(x, device=dev)
                        att[r_, : len(x)] = 1
                    lg = lm.next_logits(Batch(["" for _ in chunk], ids, att, att.sum(1)))[0].float()
                    pr = lg.softmax(-1)
                    top = lg.argmax(-1).tolist()
                    for r_ in range(len(chunk)):
                        k_ = s0 + r_
                        v["lA"][k_][o], v["lB"][k_][o] = float(lg[r_, idA]), float(lg[r_, idB])
                        v["pA"][k_][o], v["pB"][k_][o] = float(pr[r_, idA]), float(pr[r_, idB])
                        v["top"][k_][o] = int(top[r_])
                        v["ids"][k_][o] = chunk[r_]
                    del lg, pr
            rec["variants"][var] = v
            rec["check"][var] = {"rows_not_equal_to_appended_tokens": n_bad, "prompt_sequence_contained": n_contains, "tokens": n_tok,
                                 "tokens_whose_id_also_occurs_in_the_prompt": n_shared}
        ex_row = rows_o[0][0] if rows_o[0] else None
        rec["starts_with"] = ([tok.decode([t]) for t in ex_row["ids"][len(ex_row["pre"]):][:4]] if ex_row else None)
        rec["example"] = tok.decode(ex_row["ids"][len(ex_row["pre"]):]) if ex_row else None
        rec["bos_id"] = bos
        out[s] = rec
    E["opts_alone"] = out
    E["opts_alone_secs"] = time.time() - t0


def _r53e_main(L: dict) -> dict:
    import torch

    R, CH, run_choice, save, log, result = L["R"], L["CH"], L["run_choice"], L["save"], L["log"], L["result"]
    t_start, t_max, t_hard, cfg, model_key = L["t_start"], L["t_max"], L["t_hard"], L["cfg"], L["model_key"]
    idA, idB = int(L["idA"]), int(L["idB"])
    E = {"rep_band": REP_BAND[model_key], "bs_bands": list(BS_BANDS[model_key]), "final": {}, "app_letters": {}, "ex_check": {}, "letters": [idA, idB]}
    R["r53e"] = E
    ECTX.clear()
    ECTX.update({"on": None, "ops": L["ops"], "K": int(L["K"]), "idA": idA, "idB": idB, "off": {}})
    for s in CH:
        for o in (0, 1):
            r0 = 0
            for bb in CH[s][o]:
                ECTX["off"][(s, o, id(bb))] = r0
                r0 += len(bb["rows"])
    # BOTH-SPARED exclusion lists, built once and checked
    EXBS = {}
    agg = {}
    for s in CH:
        for o in (0, 1):
            for bb in CH[s][o]:
                exbs = ex_both_spared(bb["ex"], bb["app_mask"], idA, idB)
                EXBS[id(bb)] = exbs
                c = ex_check(bb["ex"], exbs, bb["app_mask"], bb["attn"], idA, idB)
                e = agg.setdefault(s, {"batches": 0, "ok": True, "n_app": 0, "n_other_real": 0, "width": c["width"]})
                e["batches"] += 1
                e["ok"] = e["ok"] and c["old_columns_equal"] and c["non_appended_extra_is_duplicate"] and c["appended_extra_is_letters"]
                e["n_app"] += c["n_app"]
                e["n_other_real"] += c["n_other_real"]
    E["ex_check"] = agg
    log(f"R53e exclusion lists (BOTH-SPARED) built and checked: {agg}")

    def run_cond_e(cname: str) -> None:
        t_c = time.time()
        band, arm_e = cname.split("|")
        bs = arm_e.endswith("BS")
        arm = arm_e[:-2] if bs else arm_e
        rec = {"band": band, "arm": arm, "both_spared": bs}
        swapped = []
        on = {"cname": cname, "final": {0: {}, 1: {}}, "app": {}}
        try:
            if bs:
                for s in CH:
                    for o in (0, 1):
                        for bb in CH[s][o]:
                            swapped.append((bb, bb["ex"]))
                            bb["ex"] = EXBS[id(bb)]
            ECTX["on"] = on
            for s in P53.CH_STREAMS:
                if time.time() - t_start > t_hard:
                    rec.setdefault("incomplete", []).append(s)
                    continue
                run_choice(s, band, arm, rec, False, False, s == "CH2", s == "CH2")
        finally:
            ECTX["on"] = None
            for bb, ex in swapped:
                bb["ex"] = ex
        rec["secs"] = time.time() - t_c
        R["conds"][cname] = rec
        E["final"][cname] = {str(o): v for o, v in on["final"].items()}
        E["app_letters"][cname] = on["app"]
        log(f"{cname}: " + ", ".join(f"{s} {P53._ch_acc(rec[s]):.3f}" for s in P53.CH_STREAMS if s in rec) + f"; appended letter cells removed "
            f"{ {s: v['letter_removed'] for s, v in on['app'].items()} } ({rec['secs']:.1f}s)")
        save()

    if cfg.get("test_std_conds"):  # CPU test only: Run 53's own condition runner first (the reproduction test compares with it)
        for cn in cfg["test_std_conds"]:
            L["run_cond"](cn)
            R.setdefault("test_std", {})[cn] = R["conds"].pop(cn)
    order = cfg.get("conds53e") or run_order53e(model_key)
    R["order"] = order
    for cname in order:
        if time.time() - t_start > t_max:
            R["skipped"].append([cname, "t_max"])
            continue
        try:
            if cname == "opts_alone":
                _opts_alone(L, E)
                log(f"R53e options alone done ({E['opts_alone_secs']:.1f}s): " + ", ".join(
                    f"{s} {P53._ch_acc(v['variants']['plain']):.3f}" for s, v in E["opts_alone"].items()))
                save()
            else:
                run_cond_e(cname)
        except Exception as e:  # noqa: BLE001
            import traceback

            R["errors"][cname] = traceback.format_exc()[-3000:]
            log(f"{cname}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if R["skipped"]:
        log(f"R53e skipped {len(R['skipped'])}: first {R['skipped'][:3]}")
    result["done"] = True
    save(final=True)
    log(f"saved, wall {result['wall_s'] / 60:.1f} min")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


def build_run53e():
    main_src, full_src = patched_sources()
    d53 = P53.__dict__
    d53["_R53B_WRAP"] = P53B._wrap53b
    d53["_R53B_SHUF"] = P53B._w2_shuffle
    d53["_R53C_END"] = P53C._end_shuffle
    d53["_R53E_WRAP"] = _wrap53e
    d53["_R53E_MAIN"] = _r53e_main
    d53["_PS"] = {}
    exec(compile(main_src, f"<run53e patched {P53.__file__} _r53_main>", "exec"), d53)
    exec(compile(full_src, f"<run53e patched {P53.__file__} _full_clean>", "exec"), d53)
    d53["_full_clean"] = d53["_full_clean_b"]
    d53["_prefix_compare"] = P53B._prefix_compare53b
    src = P53.patched_source()
    d = P34.__dict__
    d["_R52_DET_CTX"] = P53.P52._det_ctx
    d["_R53_MAIN"] = P53B._r53b_main  # sets CTX, then calls P53's _r53_main_b (now the 53e-patched source)
    exec(compile(src, f"<run53e patched {P34.__file__}>", "exec"), d)
    return d["_run34_r53"], src, main_src, full_src


def _run53e(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    P53.install(model_key)
    P53.P46.CUR["ex"] = None
    P53.P48.CUR48["normchk"] = []
    fn, src, msrc, fsrc = build_run53e()
    cfg = dict(cfg)
    cfg["det_probe"] = False
    cfg["conds"] = []
    cfg.setdefault("smoke_n", P53.SMOKE_N)
    r = fn(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run53e"
    r["r53e_meta"] = {"edits_53e": len(EDITS_E), "patched_sha": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                      (("run34", src), ("r53_main", msrc), ("full_clean", fsrc))}, "rep_band": REP_BAND[model_key], "bs_bands": BS_BANDS[model_key]}
    try:
        import torch

        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        r["peak_gpu_gb"] = None
    return r


MODAL_TIMEOUT_S = int(os.environ.get("LW600_R53E_TIMEOUT", "540"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP53E", "lw600-r53e"))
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
        .add_local_file(str(_HERE.parent / "run53c_probe.py"), f"{CODE}/run53c_probe.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
                  memory=98304, cpu=8, scaledown_window=2, timeout=MODAL_TIMEOUT_S)
    def run53e(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 53e production: reproduction of the Run 53 edit on one band, options alone, BOTH-SPARED under both targets (choice streams)"""
        return _run53e(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
