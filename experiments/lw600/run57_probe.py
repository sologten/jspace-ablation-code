"""lw600 Run 57: paired two-step questions whose wrong option needs both steps, both models (Qwen3.6-27B, Gemma-3-27B-it). Pre-registration:
LW600_prereg_run57.md (binding; committed 2026-12-05 05:33 UTC). One app lw600-r57 (env LW600_APP57): functions run57_smoke (timeout 900 s) and
run57 (production, timeout 3,600 s); one container per call, one model per container.

Reused by import, unchanged (Modal hidden while importing): run53e_probe.py, and through it run53c_probe.py, run53b_probe.py, run53_probe.py,
run52b_probe.py (the eight-token loop), run52_probe.py (the first-hop stream), run48/46/34b/34_probe.py (items, edit, class means, batches),
lesion_formats.py (the random-basis reset). No earlier file is modified. The harness is Run 53's: Run 52's patched _run34 (items, streams, clean
passes, cross-fitted class means, batches, clean top-10 exclusion lists) ending in `return _R53_MAIN(dict(locals()))`, then run53_probe._r53_main
with Run 53b's and Run 53c's insertions and Run 53e's letter-record hook (its edit e1). The changes the plan lists, one by one, and where:

 (1) Items [plan change 1]. The pairs are in the harness's own formats, made by run57_make_data.py before any model call (run57_items_mh_v1.json
     and run57_items_ps_v1.json in the paper's two item formats, run57_items22_v1.json in Run 22's, run57_foils_v1.json in Run 53's foil format,
     run57_foils_checked_v1.json by run53_probe.foil_table). In the foil file near = the pair's other answer, bridge_near = the pair's other
     country, same_bridge = the EASY foil, so the harness's CH2 / CH1 / CHB use the pair's other answer / other answer / other country and its
     CH2SB stream is the plan's CH2-E. The SWITCH between the paper's item files and Run 57's is the call's cfg: `paths` (the loader's open() is
     pointed at Run 57's two files by _run34's own cfg["paths"] branch, items22 likewise) and `paths53` (Run 57's foil files for _r53_main).
     The paper's own files are used for the anchor (smoke) and for MEAN-P's class means (production), in the same container, before Run 57's.
 (2) Row order and halves [plan change 2]. Insertion into the patched _run34 (function body, just before the smoke truncation of the
     candidates): `cands = _R57_ORDER(cands, cfg["r57_rows"])`: the rows in the order given by the call (blocks of two pairs: side a of both,
     then side b of both; run57_make_data.block_rows), so that row index parity (the harness's fold rule in prep_stream, unchanged) puts both
     questions of a pair in the same half. _r57_main asserts it from the batches' folds.
 (3) No filtering [plan change 3]. Insertion into the patched _run34 just before `kept = [...]`: with cfg r57_keep_all the clean-correct
     filter is switched off (every row of the list is run; the clean first-token results are kept in result["r57_clean_ok_first"]), followed
     by an assertion that no row was dropped. _r57_main asserts that the second-step and first-step streams have every row in the same order.
 (4) Conditions [plan change 4], in _r57_main (new function; called from the line `return _R57_MAIN(dict(locals()))` inserted into the
     53c-patched _r53_main just before its smoke-only full_clean block, so Run 53's own condition list and full_clean are never run):
       <band>|L0mean, L0zero, rand_raw         Run 53's run_cond, unchanged (W2 with W2R and W2-8, W1, CH2, CH2SB, CH1, CHB).
       <REC>|L0meanBS, L0zeroBS                BOTH-SPARED (choice streams only, Run 53e's way): each choice batch's exclusion list gets four more
                                               columns, at every appended position the ids of " A", " B" and of the first tokens of the two
                                               options as tokenised in that prompt (found from the tokenizer's character offsets of the
                                               appended text), elsewhere the position's own first excluded id again (the set is unchanged).
                                               Checked in the container (ex_check57) and restored after the condition.
       <REC>|MEANP                             the mean target (make_edit34 raw_mean, seeds of L0mean) with every Run 57 stream's class means
                                               replaced for the condition by the class means of the paper's own two-step stream built in the same
                                               call; each row keeps its own fold (the half it takes in its own stream); choice streams take
                                               their source stream's (now swapped) means as always. Implemented by adding "MEANP": "raw_mean" to
                                               run53_probe.L0_ARMS in memory (arm_kind, op_of and opcode_of then treat it as the mean target) and
                                               swapping ST[s]["MU"]; restored after.
       <REC>|noise1.5, noise2, noise3          rand_raw at 1.5, 2, 3 times its norm (run53_probe.make_edit53, rand_raw's own draws). arm_kind is
                                               replaced in run53_probe's namespace by arm_kind57, equal to Run 53's for every Run 53 arm and
                                               reading a decimal noise dose.
       <REC>|basis24, basis32, basis48         the random-basis reset (lesion_formats._basis_edit), Run 53's code.
     Bands: Qwen REC = HEAVY 28-59, SEC = LATE-P 48-59; Gemma REC = FULL 24-57, SEC = EARLY 24-38. The band of record's conditions run first.
     Run 53e's letter-record hook (_R53E_WRAP, inside run_choice) is bound to _wrap57: active on REC under L0mean, L0zero and both BOTH-SPARED
     arms. At every appended position of every choice row it repeats the edit's selection and counts, for " A", " B" and the two options'
     first tokens, whether each was among the ten most active (lens readout top 10, valid vocabulary, before the exclusion) and whether it was
     removed; on CH2 it keeps per row, order, band layer and appended position a code (bits 0-3 among the ten most active, bits 4-7 removed;
     bit order " A", " B", option in line A, option in line B).
 (5) Three clean-model streams [plan change 5]: CUE ("Fact: A city associated with {cue} is"), MASK-a and MASK-b (the two-step prompts with
     "this person" in place of the name), each with the pair's two answers, Run 53's choice template, both orders, read from the two letters
     (_cue_mask; prompts fed by the old _cloze_fixed rule, then the appended lines' tokens, as _full_clean builds choice rows).
 Recorded beside (plan, Streams and Reported without a rule): W2-8 a second time on REC under the mean target in the shuffled batch layout of
 Run 53's addendum 2 (run53c_probe._end_shuffle, with its band table set to REC for this run in memory).
 Plumbing that changes no computation: the patched _run34 reads the container's first start time (_R57_T0, so one time guard covers the
 container) and loads the model, lens and lens operator once per container (_R57_CACHE), because _run34 runs twice in a call (paper files,
 then Run 57's files).

Calls.
  smoke (one per model): (A) the anchor: Run 57's code on the paper's files, Run 53b's smoke items (first 16 candidates, clean-correct filter as
        in Run 53b), band Qwen HEAVY / Gemma EARLY, L0mean and L0zero (compared with Run 53b's smoke by run57_analyze.py); (B) Run 57's files,
        every pair: the clean model on every stream plus CUE and MASK; (C) the first 12 pairs (24 rows, their own streams and class means built
        with the harness's own prep_stream): the clean model with the prefix capture, then every kind of arm at one dose (noise2, basis32) on
        REC, L0mean / rand_raw / L0zero on SEC, all streams, the end-of-call shuffle; timings per stream and arm. In the smoke, MEAN-P's paper
        class means are those of the smoke's paper stream (Run 53b's 12 smoke items).
  run (one per model): the paper's full two-step stream (MEAN-P's means; Run 53c's stream), then Run 57's production list (cfg r57_rows),
        conditions in the order of order57().
Results: /lw600/run34/<model>/<stage>_r57p/results.json (paper part) and <stage>_r57/results.json (Run 57 part) on the volume paperA-results;
the function returns both. Analysis: run57_analyze.py.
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
ITEMS = "/root/lw600_items"
DATA57 = {"mh": "run57_items_mh_v1.json", "ps": "run57_items_ps_v1.json", "items22": "run57_items22_v1.json", "foils": "run57_foils_v1.json",
          "checked": "run57_foils_checked_v1.json", "forms": "run57_forms_v1.json", "rows": "run57_rows_v1.json", "pairs": "run57_pairs_v1.json"}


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


P53E = _imp("run53e_probe_imp57", "run53e_probe.py")
P53C = P53E.P53C
P53B = P53E.P53B
P53 = P53E.P53
P34 = P53E.P34
BANDS57 = {"qwen27": {"REC": "HEAVY", "SEC": "LATE-P"}, "gemma27": {"REC": "FULL", "SEC": "EARLY"}}
RANGES57 = {"HEAVY": (28, 59), "LATE-P": (48, 59), "FULL": (24, 57), "EARLY": (24, 38)}
ANCHOR_BAND = {"qwen27": "HEAVY", "gemma27": "EARLY"}  # one of Run 53b's smoke bands, and a Run 57 band
NOISE57 = ("1.5", "2", "3")
BASIS57 = (24, 32, 48)
SMOKE_PAIRS = 12
STATE57: dict = {"t0": None, "cache": {}, "part": None, "paper_mu": None, "paper_info": None, "remapped": False}
ECTX57: dict = {"on": None, "off": {}}


def order57(model_key: str, smoke: bool = False) -> list:
    rec, sec = BANDS57[model_key]["REC"], BANDS57[model_key]["SEC"]
    noise = ["noise2"] if smoke else [f"noise{x}" for x in NOISE57]
    basis = ["basis32"] if smoke else [f"basis{k}" for k in BASIS57]
    out = ["clean"] + ([] if smoke else ["cuemask"])
    out += [f"{rec}|{a}" for a in ["L0mean", "rand_raw", "L0zero", "L0meanBS", "L0zeroBS", "MEANP"] + noise + basis]
    out += [f"{sec}|{a}" for a in ("L0mean", "rand_raw", "L0zero")]
    out += ["end_shuffle"]
    return out


def arm_kind57(arm: str):
    """run53_probe.arm_kind for every Run 53 arm; noise doses may be decimal (noise1.5)"""
    if arm in P53.L0_ARMS:
        return "l0", P53.L0_ARMS[arm]
    if arm.startswith("noise"):
        x = float(arm[5:])
        return "noise", (int(x) if x == int(x) else x)
    if arm.startswith("basis"):
        return "basis", int(arm[5:])
    if arm == "BOUT":
        return "bout", None
    raise KeyError(arm)


# ================================================================================================ patches
EDITS_RUN34 = [
    ("def _run34_r53(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:",
     "def _run34_r57(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:"),
    ("    t_start = time.time()\n",
     "    t_start = _R57_T0()  # R57: the container's first start (one time guard for the whole call)\n"),
    ('    lm = LM(spec["model_id"])\n    lens, lens_rev = OLD._load_lens(*spec["jlens"])\n',
     '    lm = _R57_CACHE("lm", lambda: LM(spec["model_id"]))  # R57: loaded once per container\n'
     '    lens, lens_rev = _R57_CACHE("lens", lambda: OLD._load_lens(*spec["jlens"]))\n'),
    ("    ops = LensOps(lm, lens, cache_layers=len(ALL_L) + 2)\n",
     '    ops = _R57_CACHE("ops", lambda: LensOps(lm, lens, cache_layers=len(ALL_L) + 2))  # R57\n'),
    ('    if smoke:\n        cands = cands[: int(cfg.get("smoke_n", SMOKE_N))]\n',
     '    if cfg.get("r57_rows") is not None:  # R57 (plan change 2): the rows in the given block order\n'
     '        cands = _R57_ORDER(cands, cfg["r57_rows"])\n'
     '    if smoke:\n        cands = cands[: int(cfg.get("smoke_n", SMOKE_N))]\n'),
    ("    kept = [c for c, ok in zip(cands, ok_clean) if ok]\n",
     '    if cfg.get("r57_keep_all"):  # R57 (plan change 3): the clean-correct filter is switched off for Run 57\'s rows\n'
     '        result["r57_clean_ok_first"] = [int(x) for x in ok_clean]\n'
     '        ok_clean = [True] * len(cands)\n'
     "    kept = [c for c, ok in zip(cands, ok_clean) if ok]\n"
     '    if cfg.get("r57_keep_all") and len(kept) != len(cfg.get("r57_rows") or cands):  # R57: no row dropped\n'
     '        raise RuntimeError(f"R57: {len(kept)} rows kept of {len(cfg.get(\'r57_rows\') or cands)}")\n'),
]
EDITS_MAIN57 = [
    P53E.EDITS_E[0],  # Run 53e's letter-record hook inside run_choice (bound to _wrap57 here)
    ('    if smoke and cfg.get("full_clean", True):\n',
     "    return _R57_MAIN(dict(locals()))  # R57: Run 57's conditions on the streams and choice batches built above\n"
     '    if smoke and cfg.get("full_clean", True):\n'),
]


def patched_sources():
    ms, fs = P53C.patched_sources()
    return P53B._patch(ms, EDITS_MAIN57, "main57"), fs


def patched_run34() -> str:
    return P53B._patch(P53.patched_source(), EDITS_RUN34, "run34_57")


def _t0():
    if STATE57["t0"] is None:
        STATE57["t0"] = time.time()
    return STATE57["t0"]


def _cache(key, make):
    c = STATE57["cache"]
    if key not in c:
        c[key] = make()
    return c[key]


def _order(cands: list, rows: list) -> list:
    by = {}
    for c in cands:
        if c["id"] in by:
            raise RuntimeError(f"R57: row id {c['id']} twice in the item file")
        by[c["id"]] = c
    miss = [r for r in rows if r not in by]
    if miss or len(set(rows)) != len(rows):
        raise RuntimeError(f"R57: rows missing from the item file or repeated: {miss[:5]}")
    return [by[r] for r in rows]


def same_half(ids: list, folds: list) -> dict:
    """both questions of every pair in the same half: ids like P001a / P001b, folds the row's fold"""
    by = {}
    for i, f in zip(ids, folds):
        by.setdefault(i[:-1], set()).add(int(f))
    bad = sorted(k for k, v in by.items() if len(v) != 1)
    return {"ok": not bad, "bad": bad, "n_pairs": len(by)}


# ================================================================================================ BOTH-SPARED (four tokens) and the record
def option_first_tokens(tok, a: str, b: str, app_ids: list) -> tuple:
    """the first token of each option as tokenised in the appended lines (character offsets of APP_TEXT); returns (id_a, id_b, pos_a, pos_b)"""
    text = P53.APP_TEXT.format(a=a, b=b)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(t) for t in enc["input_ids"]]
    if ids != [int(t) for t in app_ids]:
        raise RuntimeError("R57: appended ids differ from the tokenisation of the appended text")
    offs = enc["offset_mapping"]
    sa = len("\nA. ")
    sb = len("\nA. " + a + "\nB. ")
    out = []
    for st in (sa, sb):
        k = next(k for k, (s0, e0) in enumerate(offs) if e0 > st)
        out.append(k)
    return ids[out[0]], ids[out[1]], out[0], out[1]


def ex_both_spared57(ex, app_mask, sp4):
    """exclusion list [B, T, k] with four more columns: the row's four spared ids at appended positions, the position's own first id elsewhere"""
    import torch

    app = app_mask.to(ex.device)
    B, T, _ = ex.shape
    first = ex[..., :1].expand(B, T, 4)
    sp = sp4.to(ex.device)[:, None, :].expand(B, T, 4)
    extra = torch.where(app[..., None], sp, first)
    return torch.cat([ex, extra], -1).contiguous()


def ex_check57(ex, exbs, app_mask, attn, sp4) -> dict:
    k = ex.shape[-1]
    app = app_mask.to(ex.device)
    real = attn.to(ex.device).bool()
    same_old = bool((exbs[..., :k] == ex).all())
    other = real & ~app
    dup_ok = bool((exbs[..., k:][other] == ex[..., :1][other].expand(-1, 4)).all()) if bool(other.any()) else True
    spx = sp4.to(ex.device)[:, None, :].expand(ex.shape[0], ex.shape[1], 4)
    app_ok = bool((exbs[..., k:][app] == spx[app]).all()) if bool(app.any()) else True
    return {"ok": same_old and dup_ok and app_ok, "old_columns_equal": same_old, "non_appended_extra_is_duplicate": dup_ok,
            "appended_extra_is_spared": app_ok, "n_app": int(app.sum()), "width": [int(k), int(exbs.shape[-1])]}


def _record57(resid, layer: int, bb: dict, o: int, sname: str, on: dict, pos_chunk: int = 512) -> None:
    """repeats make_edit34b's selection on the same input (the batch's current exclusion list); at appended positions records, for the four
    tokens (" A", " B", option in line A, option in line B), whether each is among the ten most active and whether it is removed"""
    import torch

    ops, K = ECTX57["ops"], ECTX57["K"]
    m = bb["attn"].to(resid.device)
    sel = m.nonzero(as_tuple=False)
    if sel.numel() == 0:
        return
    h = resid[sel[:, 0], sel[:, 1]].float()
    ex = bb["ex"].to(resid.device)
    app = bb["app_mask"].to(resid.device)[sel[:, 0], sel[:, 1]]
    sp = bb["sp4"].to(resid.device)[sel[:, 0]]  # [N, 4]
    tops, rems = [], []
    for s in range(0, h.shape[0], pos_chunk):
        hc = h[s : s + pos_chunk]
        z = ops.readout(hc, layer)
        z[:, ~ops.valid] = float("-inf")
        raw = z.topk(10, dim=-1).indices
        exs = ex[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
        z.scatter_(1, exs, float("-inf"))
        ids = z.topk(K, dim=-1).indices
        del z
        spc = sp[s : s + pos_chunk]
        tops.append((raw[:, None, :] == spc[:, :, None]).any(-1))  # [n, 4]
        rems.append((ids[:, None, :] == spc[:, :, None]).any(-1))
    top = torch.cat(tops)[app]
    rem = torch.cat(rems)[app]
    a = on["app"].setdefault(sname, {"cells": 0, "top": [0, 0, 0, 0], "removed": [0, 0, 0, 0], "any_removed": 0})
    a["cells"] += int(app.sum())
    a["top"] = [x + int(v) for x, v in zip(a["top"], top.sum(0).tolist())]
    a["removed"] = [x + int(v) for x, v in zip(a["removed"], rem.sum(0).tolist())]
    a["any_removed"] += int(rem.any(-1).sum())
    if sname == "CH2":
        w = torch.tensor([1, 2, 4, 8], device=top.device)
        code = ((top.long() * w).sum(-1) + 16 * (rem.long() * w).sum(-1)).tolist()
        rows = sel[app][:, 0].tolist()
        off = ECTX57["off"][(sname, o, id(bb))]
        d = on["ch2"][o]
        for r, c in zip(rows, code):
            d.setdefault(str(off + int(r)), {}).setdefault(str(layer), []).append(int(c))


def _wrap57(fn, layer: int, bb: dict, o: int, sname: str, band, arm):
    on = ECTX57.get("on")
    if on is None or band is None or arm is None:
        return fn

    def f(resid):
        if resid.shape[1] == bb["attn"].shape[1]:
            _record57(resid, layer, bb, o, sname, on)
        return fn(resid)

    return f


# ================================================================================================ clean CUE / MASK
def _cue_mask(LL: dict, rows_doc: dict) -> dict:
    """the clean model, Run 53's choice template, both orders: CUE (order 0: A = side a's answer), MASKa (A = side a's answer), MASKb (A = side
    b's answer); per stream and pair lA, lB, pA, pB, top"""
    import torch
    from jsp.lm import Batch

    lm, OLD, tok, dev = LL["lm"], LL["OLD"], LL["tok"], LL["dev"]
    idA, idB = int(LL["idA"]), int(LL["idB"])
    pad_id = int(tok.pad_token_id)
    pids = []
    for it in LL["kept"]:
        if it["id"][:-1] not in pids:
            pids.append(it["id"][:-1])
    P = {p["pair_id"]: p for p in rows_doc["pairs"]}
    t0 = time.time()
    out = {"pairs": pids}
    for sname in ("CUE", "MASKa", "MASKb"):
        rows = []
        for pid in pids:
            p = P[pid]
            a_, b_ = p["a"]["answer"], p["b"]["answer"]
            prompt, corr, foil = {"CUE": (p["cue_prompt"], a_, b_), "MASKa": (p["mask_a"], a_, b_), "MASKb": (p["mask_b"], b_, a_)}[sname]
            fed, _ = OLD._cloze_fixed(lm, prompt, corr)
            pre = [int(t) for t in lm.encode([fed]).ids[0].tolist()]
            rows.append({"pid": pid, "prompt": prompt, "pre": pre, "opts": (corr, foil)})
        rec = {"lA": [[None, None] for _ in rows], "lB": [[None, None] for _ in rows], "pA": [[None, None] for _ in rows],
               "pB": [[None, None] for _ in rows], "top": [[None, None] for _ in rows], "prompts": [r["prompt"] for r in rows]}
        for o in (0, 1):
            for s in range(0, len(rows), 32):
                chunk = rows[s : s + 32]
                seqs = []
                for r in chunk:
                    a, b = (r["opts"][0], r["opts"][1]) if o == 0 else (r["opts"][1], r["opts"][0])
                    seqs.append(r["pre"] + tok(P53.APP_TEXT.format(a=a, b=b), add_special_tokens=False).input_ids)
                Lm = max(len(x) for x in seqs)
                ids = torch.full((len(seqs), Lm), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(seqs), Lm), dtype=torch.long, device=dev)
                for r_, x in enumerate(seqs):
                    ids[r_, : len(x)] = torch.as_tensor(x, device=dev)
                    att[r_, : len(x)] = 1
                lg = lm.next_logits(Batch(["" for _ in seqs], ids, att, att.sum(1)))[0].float()
                pr = lg.softmax(-1)
                for r_ in range(len(chunk)):
                    k = s + r_
                    rec["lA"][k][o], rec["lB"][k][o] = float(lg[r_, idA]), float(lg[r_, idB])
                    rec["pA"][k][o], rec["pB"][k][o] = float(pr[r_, idA]), float(pr[r_, idB])
                    rec["top"][k][o] = int(lg[r_].argmax())
                del lg, pr
        rec["example"] = tok.decode(rows[0]["pre"] + tok(P53.APP_TEXT.format(a=rows[0]["opts"][0], b=rows[0]["opts"][1]), add_special_tokens=False).input_ids) if rows else None
        out[sname] = rec
    out["secs"] = time.time() - t0
    return out


# ================================================================================================ Run 57's conditions
def _r57_main(LL: dict) -> dict:
    """called from the patched _r53_main after it has built the foil information and every choice batch (LL = its locals)"""
    import torch

    mode = STATE57["mode"]
    R, CH, ST, kept, result, save, log = LL["R"], LL["CH"], LL["ST"], LL["kept"], LL["result"], LL["save"], LL["log"]
    t_start, t_max, cfg, model_key, tok = LL["t_start"], LL["t_max"], LL["cfg"], LL["model_key"], LL["tok"]
    rows_meta, run_cond, run_choice = LL["rows_meta"], LL["run_cond"], LL["run_choice"]
    idA, idB = int(LL["idA"]), int(LL["idB"])
    R["r57"] = E = {"mode": mode, "bands": BANDS57[model_key], "app_rec": {}, "ch2_rec": {}, "ex_check": {}, "checks": {}, "timing": {}}
    n = ST["two"]["n"]
    ids = [kept[i]["id"] for i in range(n)]
    folds = [None] * n
    for B_ in ST["two"]["batches"]:
        for pb, i in enumerate(B_["bidx"]):
            folds[i] = int(B_["fo"][pb])
    E["row_ids"] = ids
    E["row_folds"] = folds
    if mode != "anchor":
        E["checks"]["same_half"] = same_half(ids, folds)
        E["checks"]["streams_all_rows"] = {s: ST[s]["row_item"] == list(range(n)) for s in ("one", "hop1")}
        E["checks"]["ch_rows"] = {s: [len([r for bb in CH[s][o] for r in bb["rows"]]) for o in (0, 1)] for s in CH}
        if not all(E["checks"]["streams_all_rows"].values()) or (mode != "clean_all" and not E["checks"]["same_half"]["ok"]):  # clean_all: an odd
            # last pair is a block of its own (no class mean is used on the clean model); reported only
            raise RuntimeError(f"R57: halves or streams not as required: {E['checks']}")
    # spared tokens of every choice row; offsets for the record
    ECTX57.update({"on": None, "ops": LL["ops"], "K": int(LL["K"]), "off": {}})
    opt_bad = 0
    for s in CH:
        for o in (0, 1):
            r0 = 0
            for bb in CH[s][o]:
                ECTX57["off"][(s, o, id(bb))] = r0
                r0 += len(bb["rows"])
                sp = []
                for r in bb["rows"]:
                    corr, foil = rows_meta[r["j"]]["opts"][s]
                    a, b = (corr, foil) if o == 0 else (foil, corr)
                    ta, tb, _, _ = option_first_tokens(tok, a, b, r["ids"][len(r["pre"]):])
                    if not (a.strip().startswith(tok.decode([ta]).strip()) and b.strip().startswith(tok.decode([tb]).strip())):
                        opt_bad += 1
                    sp.append([idA, idB, ta, tb])
                bb["sp4"] = torch.as_tensor(sp, dtype=torch.long, device=bb["ex"].device) if sp else None
    E["checks"]["option_token_not_prefix"] = opt_bad
    EXBS = {}
    for s in CH:
        agg = {"batches": 0, "ok": True, "n_app": 0}
        for o in (0, 1):
            for bb in CH[s][o]:
                exbs = ex_both_spared57(bb["ex"], bb["app_mask"], bb["sp4"])
                EXBS[id(bb)] = exbs
                c = ex_check57(bb["ex"], exbs, bb["app_mask"], bb["attn"], bb["sp4"])
                agg["batches"] += 1
                agg["ok"] = agg["ok"] and c["ok"]
                agg["n_app"] += c["n_app"]
                agg["width"] = c["width"]
        E["ex_check"][s] = agg
    E["ch_sp4"] = {s: [[[int(x) for x in bb["sp4"][k].tolist()] for bb in CH[s][o] for k in range(len(bb["rows"]))] for o in (0, 1)] for s in CH}
    rec_band = BANDS57[model_key]["REC"]
    rows_doc = STATE57.get("rows_doc")

    def run_one(cname: str) -> None:
        t_c = time.time()
        if cname == "cuemask":
            E["cuemask"] = _cue_mask(LL, rows_doc)
            log(f"R57 CUE / MASK done ({E['cuemask']['secs']:.1f}s)")
            return
        if cname == "end_shuffle":
            P53C._end_shuffle(ST, R, log)
            return
        if cname == "clean":
            run_cond(cname)
            return
        band, arm = cname.split("|")
        recd = band == rec_band and arm in ("L0mean", "L0zero", "L0meanBS", "L0zeroBS")
        on = {"cname": cname, "ch2": {0: {}, 1: {}}, "app": {}} if recd else None
        if arm.endswith("BS"):
            base = arm[:-2]
            rec = {"band": band, "arm": base, "both_spared": True}
            swapped = []
            try:
                for s in CH:
                    for o in (0, 1):
                        for bb in CH[s][o]:
                            swapped.append((bb, bb["ex"]))
                            bb["ex"] = EXBS[id(bb)]
                ECTX57["on"] = on
                for s in P53.CH_STREAMS:
                    if time.time() - t_start > LL["t_hard"]:
                        rec.setdefault("incomplete", []).append(s)
                        continue
                    run_choice(s, band, base, rec, False, False, s == "CH2", s == "CH2")
            finally:
                ECTX57["on"] = None
                for bb, ex in swapped:
                    bb["ex"] = ex
            rec["secs"] = time.time() - t_c
            R["conds"][cname] = rec
            save()
        elif arm == "MEANP":
            pmu = STATE57["paper_mu"]
            saved = {s: ST[s]["MU"] for s in ("two", "one", "hop1")}
            try:
                for s in saved:
                    ST[s]["MU"] = pmu
                run_cond(cname)
            finally:
                for s, mu in saved.items():
                    ST[s]["MU"] = mu
        else:
            ECTX57["on"] = on
            try:
                run_cond(cname)
            finally:
                ECTX57["on"] = None
        if on is not None:
            E["app_rec"][cname] = on["app"]
            E["ch2_rec"][cname] = {str(o): v for o, v in on["ch2"].items()}
            save()

    order = STATE57["order"]
    R["order"] = order
    for cname in order:
        if time.time() - t_start > t_max:
            R["skipped"].append([cname, "t_max"])
            continue
        t_c = time.time()
        try:
            run_one(cname)
        except Exception as e:  # noqa: BLE001
            import traceback

            R["errors"][cname] = traceback.format_exc()[-3000:]
            log(f"{cname}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
        E["timing"][cname] = time.time() - t_c
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if mode == "clean_all" and STATE57.get("smoke_sub"):
        # (C) the first 12 pairs: their own streams with the harness's prep_stream, then Run 57's main again on them
        L = LL["L"]
        prep = L["prep_stream"]
        n12 = min(2 * SMOKE_PAIRS, n)
        idx = list(range(n12))
        ST2 = {"two": prep("two", [kept[i]["fed"] for i in idx], idx, [kept[i]["target"] for i in idx])}
        for s in ("one", "hop1"):
            rows = [j for j in ST[s]["row_item"] if j < n12]
            ST2[s] = prep(s, [kept[j][s]["fed"] for j in rows], rows, [kept[j][s]["target"] for j in rows])
        result["r57_clean_all"] = R
        save()
        L2 = dict(L)
        L2["ST"] = ST2
        L2["kept"] = kept[:n12]
        STATE57["mode"] = "arms12"
        STATE57["order"] = STATE57["smoke_sub"]
        STATE57["smoke_sub"] = None
        return P53.__dict__["_r53_main_b"](L2)
    result[{"anchor": "r57_anchor", "production": "r57_production", "arms12": "r57_arms12", "clean_all": "r57_clean_all"}[mode]] = R
    result.pop("r53", None)
    if R["skipped"]:
        log(f"R57 skipped {len(R['skipped'])}: first {R['skipped'][:3]}")
    result["done"] = True
    save(final=True)
    log(f"R57 {mode} saved, wall {result['wall_s'] / 60:.1f} min")
    return result


def _hook57(L: dict):
    """the patched _run34 returns here (in place of Run 53b's _r53b_main) with its locals"""
    P53B.CTX.clear()
    P53B.CTX.update({k: L[k] for k in ("lm", "ops", "OLD", "C", "K", "EK", "dev", "tok")})
    P53B.SEL.clear()
    part = STATE57["part"]
    result = L["result"]
    result["r57_part"] = part
    if part == "paper" and not L["smoke"]:
        S = L["ST"]["two"]
        STATE57["paper_mu"] = S["MU"]
        STATE57["paper_info"] = {"n": S["n"], "batch_sizes": S["sizes"], "ids": [L["kept"][i]["id"] for i in range(S["n"])]}
        result["paper_two"] = STATE57["paper_info"]
        result["done"] = True
        L["save"](final=True)
        return result
    if part == "paper":
        STATE57["paper_mu"] = L["ST"]["two"]["MU"]  # smoke: the smoke paper stream's means (timing of MEAN-P only)
        STATE57["paper_info"] = {"n": L["ST"]["two"]["n"], "smoke": True}
    return P53.__dict__["_r53_main_b"](L)


def build_run57():
    main_src, full_src = patched_sources()
    d53 = P53.__dict__
    d53["_R53B_WRAP"] = P53B._wrap53b
    d53["_R53B_SHUF"] = P53B._w2_shuffle
    d53["_R53C_END"] = P53C._end_shuffle
    d53["_R53E_WRAP"] = _wrap57
    d53["_R57_MAIN"] = _r57_main
    d53["_PS"] = {}
    exec(compile(main_src, f"<run57 patched {P53.__file__} _r53_main>", "exec"), d53)
    exec(compile(full_src, f"<run57 patched {P53.__file__} _full_clean>", "exec"), d53)
    d53["_full_clean"] = d53["_full_clean_b"]
    d53["_prefix_compare"] = P53B._prefix_compare53b
    d53["arm_kind"] = arm_kind57
    P53.L0_ARMS["MEANP"] = "raw_mean"
    src = patched_run34()
    d = P34.__dict__
    d["_R52_DET_CTX"] = P53.P52._det_ctx
    d["_R53_MAIN"] = _hook57
    d["_R57_T0"] = _t0
    d["_R57_CACHE"] = _cache
    d["_R57_ORDER"] = _order
    exec(compile(src, f"<run57 patched {P34.__file__}>", "exec"), d)
    return d["_run34_r57"], src, main_src, full_src


def install57(model_key: str) -> None:
    P53.install(model_key)
    for k, b in BANDS57[model_key].items():
        lo, hi = RANGES57[b]
        if P34.BANDS.get(b) != list(range(lo, hi + 1)):
            raise RuntimeError(f"band {b} is {P34.BANDS.get(b)}, not {lo}-{hi}")
    P53C.END_BAND[model_key] = BANDS57[model_key]["REC"]  # the end-of-call shuffle on the band of record (in memory)


def _run57(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    """stage smoke or run. cfg: t_max, t_hard, load_kill, r57_rows (production: the rows of the production list in block order), items_dir,
    and the CPU test's paths"""
    import hashlib

    STATE57["t0"] = None
    _t0()
    install57(model_key)
    P53.P46.CUR["ex"] = None
    P53.P48.CUR48["normchk"] = []
    fn, src, msrc, fsrc = build_run57()
    smoke = stage == "smoke"
    items_dir = cfg.get("items_dir", ITEMS)
    files = {k: f"{items_dir}/{v}" for k, v in DATA57.items()}
    rows_doc = json.load(open(files["rows"]))
    STATE57["rows_doc"] = rows_doc
    base = {k: cfg[k] for k in ("t_max", "t_hard", "load_kill", "old_path") if k in cfg}
    base.update({"det_probe": False, "conds": [], "full_clean": False})
    out = {"lw600_run": "run57", "model_key": model_key, "stage": stage, "cfg": cfg,
           "files_sha256": {k: hashlib.sha256(open(v, "rb").read()).hexdigest() for k, v in files.items() if os.path.exists(v)}}
    # ---- part 1: the paper's own files (anchor in the smoke; MEAN-P's class means in production)
    STATE57["part"] = "paper"
    STATE57["mode"] = "anchor"
    STATE57["order"] = [f"{ANCHOR_BAND[model_key]}|L0mean", f"{ANCHOR_BAND[model_key]}|L0zero"]
    cfg_p = dict(base, tag="_r57p", smoke_n=P53.SMOKE_N)
    for k in ("paths_paper", "paths53_paper", "test_keep_all"):
        if k in cfg:
            cfg_p[{"paths_paper": "paths", "paths53_paper": "paths53"}.get(k, k)] = cfg[k]
    if "open" in P34.import_old(cfg.get("old_path")).__dict__.get("_load_anthropic_items").__globals__ and not cfg.get("paths_paper"):
        raise RuntimeError("R57: the old loader's open() is already redirected before the paper's part")
    out["paper"] = fn(model_key, stage, cfg_p, hf_vol, res_vol)
    # ---- part 2: Run 57's files
    STATE57["part"] = "r57"
    rows = list(cfg.get("r57_rows") or rows_doc["rows_all"])
    STATE57["mode"] = "clean_all" if smoke else "production"
    if smoke:
        STATE57["order"] = ["clean", "cuemask"]
        STATE57["smoke_sub"] = order57(model_key, smoke=True)
    else:
        STATE57["order"] = order57(model_key)
        STATE57["smoke_sub"] = None
    paths = {"mh": files["mh"], "ps": files["ps"], "items22": files["items22"]}
    paths.update(cfg.get("paths_r57_extra") or {})
    cfg_r = dict(base, tag="_r57", smoke_n=len(rows), r57_rows=rows, r57_keep_all=True, paths=paths,
                 paths53={"foils": files["foils"], "checked": files["checked"]})
    out["r57"] = fn(model_key, stage, cfg_r, hf_vol, res_vol)
    out["r57_meta"] = {"edits_run34": len(EDITS_RUN34), "edits_main": len(EDITS_MAIN57), "patched_sha": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in
                       (("run34", src), ("r53_main", msrc), ("full_clean", fsrc))}, "bands": BANDS57[model_key], "anchor_band": ANCHOR_BAND[model_key],
                       "rows": rows, "rows_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(), "paper_info": STATE57["paper_info"]}
    try:
        import torch

        out["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["peak_gpu_gb"] = None
    out["wall_s"] = time.time() - STATE57["t0"]
    out["usd_est"] = out["wall_s"] / 60 * 0.095
    return json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


MODAL_TIMEOUT_S = 3600
SMOKE_TIMEOUT_S = 900
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP57", "lw600-r57"))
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
               "run53_probe.py", "run53b_probe.py", "run53c_probe.py", "run53e_probe.py"):
        image = image.add_local_file(str(_HERE.parent / _f), f"{CODE}/{_f}")
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run57(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 57 production: the paper's two-step stream (MEAN-P's means), then Run 57's production list under every condition"""
        return _run57(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run57_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 57 smoke: the anchor on Run 53b's smoke items, the clean model on every pair, the first 12 pairs under every kind of arm"""
        return _run57(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
