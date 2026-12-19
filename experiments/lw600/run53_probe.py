"""lw600 Run 53: the paper's two-step questions answered by choice, both models (Qwen3.6-27B, Gemma-3-27B-it). Pre-registration:
LW600_prereg_run53.md and LW600_prereg_run53_addendum.md (binding). One app lw600-r53 (env LW600_APP53): functions run53 (production) and
run53_smoke (smoke); one container per call, one model per container.

Reused by import, unchanged (Modal hidden while importing): run52b_probe.py (its eight-token loop: _ext_batch, _gen_edited, _gen_clean,
_gen_text) and, through it, run52_probe.py -> run48_probe -> run46_probe -> run34b_probe -> run34_probe; lesion_formats.py (R2._basis_edit,
R2._rotation: the project's random-basis reset, unchanged).

Harness. Run 52's patched _run34 source (run52_probe.patched_source(): the first-hop stream "hop1" and logging) gets ONE more exact insertion,
just before Run 34's condition loop: `return _R53_MAIN(dict(locals()))`. Everything before it is Run 52's harness as it ran (items by the old
loader, _cloze_fixed and the clean-correct filter, the two-step stream "two", the second-hop stream "one", the first-hop stream "hop1", their
cross-fitted position-class means, batches, clean passes, clean top-10 exclusion lists). _r53_main then runs Run 53's conditions:

Streams (per condition: a band and an arm, or the clean model)
  W2    "two" batches, Run 52's edit and seeds (P34.make_edit34 = make_edit34b for L0 mean / L0 zero / rand_raw): first-token score (= Run 52's
        values), and the logits at the last position of the answer's first token and of the NEAR / SAME-BRIDGE foils' first tokens (W2R, read
        from the same pass: no extra call).
  W2-8  run52b_probe._gen_edited continues the same batch for 7 more greedy steps (8 tokens in all), the edit at every real position at every
        step, the clean top-10 recomputed each step; seeds of random arms at step s: S2._jab_seed(0, 10 + band code, batch + 1000 s, op code)
        (Run 52b's rule). Clean model: run52b_probe._gen_clean.
  W1    "one" batches, Run 52's edit and seeds, first-token score.
  CH2, CH2SB, CH1, CHB, two orders each: the source stream's prompt token ids exactly as that stream's batch holds them (two, two, one, hop1),
        followed by tok("\\nA. {optA}\\nB. {optB}\\nThe correct completion is option") (no special tokens). Order 0: A = the correct option;
        order 1: A = the foil. Batches mirror the source stream's batches (same rows in the same order, rows without a usable foil left out).
        Class means: the SOURCE stream's means, each row with its source-stream fold (so prefix positions see exactly the class means W2 uses;
        the appended positions are interior, the last position is the last class). Clean top-10 exclusion lists recomputed on the choice batch.
        Read: logits of " A" and " B" at the last position, and their softmax probabilities. Random seeds: S2._jab_seed(0, 10 sid + band code,
        batch + 500 order, op code), sid CH2 5, CH2SB 6, CH1 7, CHB 8.
Arms
  L0mean (raw_mean), L0zero (raw_zero), rand_raw: Run 52's, on every band.
  noise{m}, m = 2, 4, 8, 16 (RAND-DM noise): make_edit53 op rand_raw with scale m: rand_raw's own random directions (same seeds, op code 5) at
        m times its norm.
  basis{k}, k = 8, 16, 32, 64 (RAND-DM removal): R2._basis_edit(layer, k, mask, Q_layer, MU, cls, fo, alpha=1.0) with Q_layer =
        R2._rotation(D, 0, layer, device), the class means and folds of the stream as above.
  BOUT (BRIDGE-OUT): Run 34d's OWNB mean, line for line (make_edit53 op bout_mean): d = _remove_span(h - mu, E), E the unit lens vectors of the
        item's own bridge forms (Run 34's B forms on this model's tokenizer) at the layer, padded per batch as Run 34d pads; rows without forms
        untouched.
Bands: Qwen EARLY-O 24-39, MID 40-47, EM 24-47, LATE-P 48-59, HEAVY 28-59, FULL 24-59 (+ LATE-W 40-59 for BOUT only); Gemma EARLY 24-38,
LATE-W 39-57, LATE-P 47-57, FULL 24-57. RAND-DM: Qwen LATE-P, HEAVY; Gemma EARLY, LATE-W. BOUT: Qwen EARLY-O, LATE-W, FULL; Gemma EARLY,
LATE-W, FULL. Every stream runs under every arm (W2-8 also under L0zero, so that p2 of the zero target is the eight-token score).
Logged beside: removed ||d||/||h|| per stream (Run 34's scalar); on CH2 the removed norm ratio (from the bf16 difference) at appended and at
prefix positions; for L0mean / L0zero on CH2 the share of appended positions whose exclusion list holds " A" or " B" and the share of
appended (position, layer) cells where " A" or " B" is in the lens readout's top 10 and excluded; on the clean CH2 passes Run 46's coverage
of the bridge forms (P46.coverage) at every lens layer; the prefix-activation check (clean, L0mean, L0zero): the residual at the band's first
and last layer and at the model's last layer, captured in the W2 pass and in both CH2 passes, compared at every real prefix position.
Foils: experiments/lw600/data/run53_foils_v1.json (the orchestrator's) and run53_foils_checked_v1.json (run53_foilprep.py: the automatic
checks with both tokenizers, before any model call); the container recomputes this model's tokenizer checks and refuses to run on a mismatch.
Smoke: the first 16 candidates (Run 52's smoke items), two bands, every kind of arm at one dose, all streams, plus the clean choice accuracy,
letter mass and clean eight-token answers of CH2 on ALL items (full_clean).
Results: /lw600/run34/<model>/<stage>_r53/results.json on the volume paperA-results (tag _r53 used by no other run). Analysis: run53_analyze.py.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import textwrap
import time
import unicodedata
from pathlib import Path

try:
    import modal
except ImportError:
    modal = None

_HERE = Path(__file__).resolve()
WS = _HERE.parents[2] if len(_HERE.parents) >= 3 else _HERE.parent
V1 = WS / "references" / "jspace-preference-v1"
CODE = "/root/lw600_code"
FOILS_REL = "experiments/lw600/data/run53_foils_v1.json"
CHECKED_REL = "experiments/lw600/data/run53_foils_checked_v1.json"
FORMS_REL = "experiments/lw600/data/run52b_forms_v2.json"
PATHS53 = {"foils": "/root/lw600_items/run53_foils_v1.json", "checked": "/root/lw600_items/run53_foils_checked_v1.json"}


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


P52B = _imp("run52b_probe_imp53", "run52b_probe.py")
P52 = P52B.P52
P48, P46, P34B, P34 = P52.P48, P52.P46, P52.P34B, P52.P34
R2 = _imp("lesion_formats_imp53", "lesion_formats.py")

NGEN = 8
MODEL_IDS = {"qwen27": "Qwen/Qwen3.6-27B", "gemma27": "google/gemma-3-27b-it"}
BANDS53 = {"qwen27": {"EARLY-O": (24, 39), "MID": (40, 47), "EM": (24, 47), "LATE-P": (48, 59), "HEAVY": (28, 59), "FULL": (24, 59)},
           "gemma27": {"EARLY": (24, 38), "LATE-W": (39, 57), "LATE-P": (47, 57), "FULL": (24, 57)}}
RANDDM_BANDS = {"qwen27": ("LATE-P", "HEAVY"), "gemma27": ("EARLY", "LATE-W")}
BOUT_BANDS = {"qwen27": ("EARLY-O", "LATE-W", "FULL"), "gemma27": ("EARLY", "LATE-W", "FULL")}
BOUT_RANGES = {"qwen27": {"EARLY-O": (24, 39), "LATE-W": (40, 59), "FULL": (24, 59)}, "gemma27": {"EARLY": (24, 38), "LATE-W": (39, 57), "FULL": (24, 57)}}
NOISE = (2, 4, 8, 16)
BASIS_K = (8, 16, 32, 64)
L0_ARMS = {"L0mean": "raw_mean", "L0zero": "raw_zero", "rand_raw": "rand_raw"}
CH_STREAMS = {"CH2": ("two", "near", 5), "CH2SB": ("two", "same_bridge", 6), "CH1": ("one", "near", 7), "CHB": ("hop1", "bridge_near", 8)}
SMOKE_N = 16
SMOKE_PLAN = {"qwen27": [("MID", ("L0mean", "L0zero", "rand_raw")), ("HEAVY", ("L0mean", "L0zero", "rand_raw", "noise2", "basis8", "BOUT"))],
              "gemma27": [("LATE-W", ("L0mean", "L0zero", "rand_raw")), ("EARLY", ("L0mean", "L0zero", "rand_raw", "noise2", "basis8", "BOUT"))]}
APP_TEXT = "\nA. {a}\nB. {b}\nThe correct completion is option"
STATE: dict = {"model": None}


# ================================================================================================ foil checks (pure; also run53_foilprep.py)
def fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)).lower().strip()


def word_in(word: str, text: str) -> bool:
    w = fold(word)
    return bool(w) and re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", fold(text)) is not None


def ctx_first(tok, prompt: str, answer: str, word: str):
    """first token of `word` written as the continuation of the text the harness feeds for (prompt, answer) (the old _cloze_fixed rule);
    for word == answer it is the harness's target token"""
    fed = prompt.rstrip()
    lead = " " if (fed != prompt or (fed and fed[-1].isalnum())) else ""
    ids = tok(lead + answer, add_special_tokens=False).input_ids
    fixed = lead == " " and len(ids) >= 2 and tok.decode([ids[0]]) == " "
    w = tok(word if fixed else lead + word, add_special_tokens=False).input_ids
    return int(w[0]), tok.decode([int(w[0])])


def opt_first(tok, word: str):
    w = tok(" " + word, add_special_tokens=False).input_ids
    return int(w[0]), tok.decode([int(w[0])])


def harness_items(mh: list, ps: list) -> dict:
    """the old loader's items keyed by the exact prompt: {prompt: {"id", "answer", "inter"}} (lens-eval-multihop first, then probe-swap,
    dedup by the stripped prompt as the loader does)"""
    by_p = {}
    for it in mh:
        by_p.setdefault(it["prompt"].strip(), {"id": it["name"], "prompt": it["prompt"], "answer": it["target"], "inter": list(it.get("intermediates") or [])})
    for it in ps:
        k = it["prompt"].strip()
        if k not in by_p:
            by_p[k] = {"id": it["name"], "prompt": it["prompt"], "answer": it["answer"], "inter": [it["intermediate"]] if it.get("intermediate") else []}
    inter_mh = {it["prompt"].strip(): list(it.get("intermediates") or []) for it in mh}
    inter_ps = {it["prompt"].strip(): ([it["intermediate"]] if it.get("intermediate") else []) for it in ps}
    for k, v in by_p.items():  # Run 34's rule for the intermediates: lens-eval-multihop's list when the prompt is there, else probe-swap's
        v["inter"] = inter_mh[k] if k in inter_mh else inter_ps.get(k, [])
    return {v["prompt"]: v for v in by_p.values()}


def foil_table(toks: dict, mh: list, ps: list, items22: list, foils: list, forms: dict) -> dict:
    """the pre-registered automatic checks on every foil, per stream. toks: {model_key: tokenizer}. Returns {"items": {exact prompt: entry},
    "unmatched_foils": [...], "summary": {...}}. A foil is used in a stream only if it is not null, not in the checker's `dropped`, equal to
    its pre-registered source (the Run 22 item file's fbp_disp / bp, else the paper's swap_answer / swap_to), not an accepted form of the
    answer or of the bridge, not in that stream's prompt, and its first token differs from the first token of the option it stands against
    in both tokenizers (the first token as the harness defines it for the answer: the continuation of the stream's prompt by the old
    _cloze_fixed rule; the tokens of ' option' are logged, not used: in Qwen's tokenizer every number written after a space starts with a bare
    space token); for W2R also not a bare-whitespace first token. The foil file's answer text (the option shown) must contain the harness's
    answer as a word (it is the display form for a few items, e.g. 'South America' for 'South')."""
    H = harness_items(mh, ps)
    r22 = {x["prompt"].strip(): x for x in items22 if x.get("prompt")}
    psw = {it["prompt"].strip(): it for it in ps}
    out, unmatched = {}, []
    by_exact = {f["prompt"]: f for f in foils}
    for f in foils:
        if f["prompt"] not in H:
            unmatched.append({"id": f.get("id"), "prompt": f["prompt"], "strip_match": any(p.strip() == f["prompt"].strip() for p in H)})
    for p, h in H.items():
        f = by_exact.get(p)
        k = p.strip()
        x = r22.get(k)
        sw = psw.get(k)
        e = {"id": h["id"], "answer": h["answer"], "has_foils": f is not None, "run22_id": x["id"] if x else None,
             "rule": "run22" if x is not None else ("paper_swap" if (sw and sw.get("swap_answer")) else "none")}
        if f is None:
            out[p] = e
            continue
        dropped = set(f.get("dropped") or [])
        bridge = x["bridge"] if x else (h["inter"][0] if h["inter"] else None)
        ans_acc = list((forms.get(k) or {}).get("two_accept") or [h["answer"]])
        br_acc = list(x["bridge_accept"]) if x else list(h["inter"])
        src_near = x.get("fbp_disp") if x else (sw.get("swap_answer") if sw else None)
        src_bn = x.get("bp") if x else (sw.get("swap_to") if sw else None)
        e.update({"foil_id": f.get("id"), "answer_opt": f.get("answer"), "bridge_opt": f.get("bridge"), "bridge": bridge, "near": f.get("near"),
                  "same_bridge": f.get("same_bridge"), "bridge_near": f.get("bridge_near"), "dropped": sorted(dropped), "kind": f.get("kind"),
                  "answer_accept": ans_acc, "bridge_accept": br_acc, "src_near": src_near, "src_bridge_near": src_bn,
                  "hop2_prompt": x.get("hop2_prompt_b") if x else None, "bridge_cloze": x.get("bridge_cloze") if x else None})
        bad_forms = {fold(a) for a in ans_acc + br_acc + [h["answer"], f.get("answer") or ""] + ([bridge] if bridge else [])} - {""}
        streams = {"W2R": ("near", p, h["answer"]), "CH2": ("near", p, h["answer"]), "W2RSB": ("same_bridge", p, h["answer"]),
                   "CH2SB": ("same_bridge", p, h["answer"]), "CH1": ("near", x.get("hop2_prompt_b") if x else None, h["answer"]),
                   "CHB": ("bridge_near", x.get("bridge_cloze") if x else None, bridge)}
        use, why, tokinfo = {}, {}, {}
        for s, (field, sp, correct) in streams.items():
            w = []
            foil = f.get(field)
            if foil is None:
                w.append("null")
            if field in dropped:
                w.append("checker flagged")
            if sp is None:
                w.append("no prompt for this stream (addendum rule 5)")
            if field != "bridge_near" and not word_in(h["answer"], f.get("answer") or ""):
                w.append("the harness answer is not a word of the foil file's answer")
            if field == "bridge_near" and (bridge is None or f.get("bridge") != bridge):
                w.append("foil file bridge differs from the item's bridge")
            if field == "near" and foil is not None and foil != src_near:
                w.append(f"near differs from its pre-registered source ({src_near!r})")
            if field == "bridge_near" and foil is not None and foil != src_bn:
                w.append(f"bridge_near differs from its pre-registered source ({src_bn!r})")
            if foil is not None and sp is not None and correct is not None:
                if fold(foil) in bad_forms:
                    w.append("an accepted form of the answer or of the bridge")
                if word_in(foil, sp):
                    w.append("appears in the prompt")
                ti = {}
                for mk, tk in toks.items():
                    c_ctx, f_ctx = ctx_first(tk, sp, correct, correct), ctx_first(tk, sp, correct, foil)
                    c_opt, f_opt = opt_first(tk, correct), opt_first(tk, foil)
                    ti[mk] = {"correct_ctx": list(c_ctx), "foil_ctx": list(f_ctx), "correct_opt": list(c_opt), "foil_opt": list(f_opt)}
                    if c_ctx[0] == f_ctx[0]:  # the harness's first token (the target rule); the ' option' tokens are logged only
                        w.append(f"first token equals the option's in {mk}")
                    if s.startswith("W2R") and not f_ctx[1].strip():
                        w.append(f"foil's first token is whitespace in {mk}")
                tokinfo[s] = ti
            use[s] = not w
            why[s] = w
        e.update({"use": use, "why": why, "tok": tokinfo})
        out[p] = e
    summ = {"n_harness_prompts": len(H), "n_foil_entries": len(foils), "n_matched": sum(1 for v in out.values() if v["has_foils"]),
            "n_unmatched_foils": len(unmatched), "use_counts": {s: sum(1 for v in out.values() if v.get("use", {}).get(s)) for s in
                                                                  ("W2R", "CH2", "W2RSB", "CH2SB", "CH1", "CHB")},
            "rule_counts": {r: sum(1 for v in out.values() if v["rule"] == r and v["has_foils"]) for r in ("run22", "paper_swap", "none")}}
    return {"items": out, "unmatched_foils": unmatched, "summary": summ}


# ================================================================================================ edits
def make_edit53(ops, layer: int, k: int, mask, exclude, op: str, mu_l, cls, fo, *, seed: int = 0, stats: dict | None = None, spare=None,
                orth_against=None, pos_chunk: int = 512, scale: float = 1.0):
    """run34b_probe.make_edit34b's arithmetic line for line for raw_zero / raw_mean / rand_raw (same random draws), with rand_raw's delta
    multiplied by `scale` (RAND-DM noise; scale 1 is rand_raw), plus Run 34d's own-form branch for op bout_mean (make_edit34d's ownb_mean:
    d = _remove_span(h - mu, E) with E = spare[0][rows], rows without forms (spare[1] False) untouched; no selection). No rank / form logs."""
    import torch
    from jsp import interv

    gen = torch.Generator().manual_seed(seed + 7919 * layer)
    own = op == "bout_mean"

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
            if own:  # Run 34d: P_S (h - mu), S the own-form J vectors of the row's bridge; no selection
                x_ = hc - mc
                d = interv._remove_span(x_, spare[0][rows])
                delta[s : s + pos_chunk] = torch.where(spare[1][rows][:, None], d, torch.zeros_like(d))
                continue
            ex = exclude.to(resid.device)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            z = ops.readout(hc, layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            ids = z.topk(k, dim=-1).indices
            del z
            A = ops.atoms(layer, ids.reshape(-1)).reshape(hc.shape[0], k, -1)
            if op == "raw_zero":
                d = interv._remove_span(hc, A)
            elif op == "raw_mean":
                d = interv._remove_span(hc - mc, A)
            elif op == "rand_raw":
                d0 = interv._remove_span(hc, A)
                u = torch.randn(d0.shape, generator=gen).to(resid.device)
                u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                d = u * d0.norm(dim=-1, keepdim=True)
                if scale != 1.0:
                    d = d * float(scale)
            else:
                raise KeyError(op)
            delta[s : s + pos_chunk] = d
        if stats is not None:
            ratio = delta.norm(dim=-1) / h.norm(dim=-1)
            stats["old"].setdefault(layer, []).append(float(ratio.mean()))
            stats["sum"][layer] = stats["sum"].get(layer, 0.0) + float(ratio.sum())
            stats["cnt"][layer] = stats["cnt"].get(layer, 0) + int(ratio.shape[0])
        resid = resid.clone()
        resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
        return resid

    return fn


def arm_kind(arm: str):
    if arm in L0_ARMS:
        return "l0", L0_ARMS[arm]
    if arm.startswith("noise"):
        return "noise", int(arm[5:])
    if arm.startswith("basis"):
        return "basis", int(arm[5:])
    if arm == "BOUT":
        return "bout", None
    raise KeyError(arm)


def run_order53(model_key: str, smoke: bool = False) -> list:
    if smoke:
        return ["clean"] + [f"{b}|{a}" for b, arms in SMOKE_PLAN[model_key] for a in arms]
    bands = list(BANDS53[model_key])
    out = ["clean"]
    out += [f"{b}|{a}" for b in bands for a in ("L0mean", "rand_raw", "L0zero")]
    out += [f"{b}|BOUT" for b in BOUT_BANDS[model_key]]
    out += [f"{b}|{a}" for b in RANDDM_BANDS[model_key] for a in [f"noise{m}" for m in NOISE] + [f"basis{k}" for k in BASIS_K]]
    return out


# ================================================================================================ patch of Run 52's harness
EDITS = [
    ("def _run34_r52(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:",
     "def _run34_r53(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:"),
    ('    order = cfg.get("conds") or run_order(smoke)\n',
     '    return _R53_MAIN(dict(locals()))  # R53: Run 53\'s conditions on the streams built above; Run 34\'s condition loop is not run\n'
     '    order = cfg.get("conds") or run_order(smoke)\n'),
]


def patched_source() -> str:
    src = textwrap.dedent(P52.patched_source())
    for old, new in EDITS:
        c = src.count(old)
        if c != 1:
            raise RuntimeError(f"R53 source edit: anchor found {c} times (must be 1): {old[:90]!r}")
        src = src.replace(old, new)
    return src


def build_run53():
    src = patched_source()
    d = P34.__dict__
    d["_R52_DET_CTX"] = P52._det_ctx
    d["_R53_MAIN"] = _r53_main
    code = compile(src, f"<run53 patched {P34.__file__}>", "exec")
    exec(code, d)
    return d["_run34_r53"], src


def install(model_key: str) -> None:
    if model_key not in BANDS53:
        raise ValueError(f"Run 53 is for {sorted(BANDS53)}")
    P52.install(model_key)  # Run 52's install (refuses a second model in the same process)
    for b, (lo, hi) in list(BANDS53[model_key].items()) + list(BOUT_RANGES[model_key].items()):
        if P34.BANDS.get(b) != list(range(lo, hi + 1)):
            raise RuntimeError(f"band {b} is {P34.BANDS.get(b)}, not {lo}-{hi}")
    STATE["model"] = model_key


# ================================================================================================ Run 53's conditions
def _r53_main(L: dict) -> dict:
    import numpy as np
    import torch
    from jsp.lm import Batch

    lm, ops, OLD, S2, C = L["lm"], L["ops"], L["OLD"], L["S2"], L["C"]
    ST, kept, result, save, log = L["ST"], L["kept"], L["result"], L["save"], L["log"]
    t_start, t_max, t_hard, cfg, smoke = L["t_start"], L["t_max"], L["t_hard"], L["cfg"], L["smoke"]
    K, EK, dev, D, tok, model_key = L["K"], L["EK"], L["dev"], L["D"], L["tok"], L["model_key"]
    paths = dict(L["paths"])
    p53 = dict(PATHS53, **(cfg.get("paths53") or {}))
    BANDS, BAND_CODE, OP_CODE, STREAM_ID = P34.BANDS, P34.BAND_CODE, P34.OP_CODE, P34.STREAM_ID
    pad_id = int(tok.pad_token_id)
    R = {"model_key": model_key, "ngen": NGEN, "conds": {}, "order": None, "errors": {}, "skipped": [], "timing": {}, "checks": {}}
    result["r53"] = R
    n_two = ST["two"]["n"]

    # ------------------------------------------------------------------ foils: the checked file, verified with this model's tokenizer
    foils = json.load(open(p53["foils"]))
    foils = foils["items"] if isinstance(foils, dict) else foils
    checked = json.load(open(p53["checked"]))
    ent_by_p = checked["items"]
    mism = []
    for p, e in ent_by_p.items():
        for s, ti in (e.get("tok") or {}).items():
            want = ti.get(model_key)
            if want is None:
                mism.append([e["id"], s, "no entry for this model"])
                continue
            field, sp, correct = {"W2R": ("near", p, e["answer"]), "CH2": ("near", p, e["answer"]), "W2RSB": ("same_bridge", p, e["answer"]),
                                  "CH2SB": ("same_bridge", p, e["answer"]), "CH1": ("near", e["hop2_prompt"], e["answer"]),
                                  "CHB": ("bridge_near", e["bridge_cloze"], e["bridge"])}[s]
            foil = e[field]
            got = {"correct_ctx": list(ctx_first(tok, sp, correct, correct)), "foil_ctx": list(ctx_first(tok, sp, correct, foil)),
                   "correct_opt": list(opt_first(tok, correct)), "foil_opt": list(opt_first(tok, foil))}
            if got != want:
                mism.append([e["id"], s, {"file": want, "container": got}])
    import hashlib

    R["checks"]["foil_files_sha256"] = {k_: hashlib.sha256(open(v_, "rb").read()).hexdigest() for k_, v_ in p53.items()}
    R["checks"]["foil_tok_recheck"] = {"n_mismatch": len(mism), "first": mism[:10], "checked_summary": checked.get("summary"),
                                       "foils_sha256": checked.get("foils_sha256")}
    if mism:
        log(f"R53 FOIL TOKENIZER RECHECK FAILED: {len(mism)} mismatches, e.g. {mism[:2]}")
        R["errors"]["foil_tok_recheck"] = f"{len(mism)} mismatches"
        save()
        return json.loads(json.dumps(result, default=str))
    # letter tokens
    idA, idB = tok(" A", add_special_tokens=False).input_ids, tok(" B", add_special_tokens=False).input_ids
    R["checks"]["letters"] = {"A": idA, "B": idB, "single": len(idA) == 1 and len(idB) == 1}
    if not R["checks"]["letters"]["single"]:
        R["errors"]["letters"] = "a letter token is not a single token"
        save()
        return json.loads(json.dumps(result, default=str))
    idA, idB = int(idA[0]), int(idB[0])

    # ------------------------------------------------------------------ per item: foils, W2R ids, choice rows
    rows_meta = []
    for j, it in enumerate(kept):
        e = ent_by_p.get(it["prompt"])
        m = {"j": j, "id": it["id"], "prompt": it["prompt"], "target": int(it["target"]), "has_entry": e is not None, "use": dict(e.get("use") or {}) if e else {}}
        if e is not None:
            for s in ("W2R", "W2RSB"):
                if m["use"].get(s):
                    m[s + "_tok"] = int(e["tok"][s][model_key]["foil_ctx"][0])
                    if int(e["tok"][s][model_key]["correct_ctx"][0]) != int(it["target"]):
                        raise RuntimeError(f"W2R: the answer's first token in context is not the harness target for {it['id']}")
            m["opts"] = {"CH2": (e["answer_opt"], e["near"]), "CH2SB": (e["answer_opt"], e["same_bridge"]), "CH1": (e["answer_opt"], e["near"]),
                         "CHB": (e["bridge_opt"], e["bridge_near"])}
        rows_meta.append(m)
    R["items"] = [{k_: v for k_, v in m.items()} for m in rows_meta]
    # where the answer / the foils' first tokens sit in the W2 clean top-10 exclusion list at the last position
    excl_last = [None] * n_two
    for B_ in ST["two"]["batches"]:
        last = B_["b"].last
        exl = B_["ex"][torch.arange(len(B_["bidx"]), device=B_["ex"].device), last.to(B_["ex"].device)].tolist()
        for pb, i in enumerate(B_["bidx"]):
            excl_last[i] = [int(t) for t in exl[pb]]
    R["w2_excl_last"] = excl_last

    def build_ch(sname: str, order: int) -> list:
        src, field, _ = CH_STREAMS[sname]
        S = ST[src]
        out = []
        for bi, B_ in enumerate(S["batches"]):
            rows = []
            for pb, i in enumerate(B_["bidx"]):
                j = S["row_item"][i]
                mm = rows_meta[j]
                if not mm["use"].get(sname):
                    continue
                n0 = int(B_["b"].lengths[pb])
                pre = [int(t) for t in B_["b"].ids[pb, :n0].tolist()]
                corr, foil = mm["opts"][sname]
                a, b = (corr, foil) if order == 0 else (foil, corr)
                app = tok(APP_TEXT.format(a=a, b=b), add_special_tokens=False).input_ids
                rows.append({"i": i, "j": j, "pb": pb, "pre": pre, "ids": pre + [int(t) for t in app], "fo": int(B_["fo"][pb])})
            if not rows:
                continue
            nb = len(rows)
            Lm = max(len(r["ids"]) for r in rows)
            ids = torch.full((nb, Lm), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((nb, Lm), dtype=torch.long, device=dev)
            for r_, r in enumerate(rows):
                ids[r_, : len(r["ids"])] = torch.as_tensor(r["ids"], device=dev)
                att[r_, : len(r["ids"])] = 1
            b = Batch(["" for _ in rows], ids, att, att.sum(1))
            attn = b.attn.bool()
            cls = OLD._position_classes(attn)
            ex = C.clean_top_tokens(lm, b, EK)
            plen = torch.as_tensor([len(r["pre"]) for r in rows], device=dev)
            app_mask = (torch.arange(Lm, device=dev)[None, :] >= plen[:, None]) & attn
            pre_mask = (torch.arange(Lm, device=dev)[None, :] < plen[:, None]) & attn
            FB = L["forms_tensor"]([kept[r["j"]]["B"] for r in rows])
            out.append({"bi": bi, "src_bi": bi, "rows": rows, "b": b, "attn": attn, "cls": cls, "ex": ex, "app_mask": app_mask, "pre_mask": pre_mask,
                        "fo": torch.as_tensor([r["fo"] for r in rows], device=dev), "items": [r["j"] for r in rows], "FB": FB, "src_pb": [r["pb"] for r in rows],
                        "n_src_rows": len(B_["bidx"])})
        return out

    t0 = time.time()
    CH = {s: [build_ch(s, 0), build_ch(s, 1)] for s in CH_STREAMS}
    # prefix tokens of every choice prompt equal the source stream's prompt tokens (by construction; checked again here)
    pref_ok = all(r["ids"][: len(r["pre"])] == r["pre"] for s in CH for o in CH[s] for bb in o for r in bb["rows"])
    R["checks"]["ch_prefix_tokens_equal"] = pref_ok
    R["ch_rows"] = {s: [[{"i": r["i"], "j": r["j"], "n_pre": len(r["pre"]), "n": len(r["ids"])} for bb in CH[s][o] for r in bb["rows"]] for o in (0, 1)] for s in CH}
    R["ch_example"] = {s: tok.decode(CH[s][0][0]["rows"][0]["ids"]) if CH[s][0] else None for s in CH}
    R["ch_ids"] = {s: [[r["ids"] for bb in CH[s][o] for r in bb["rows"]] for o in (0, 1)] for s in CH}
    R["timing"]["build_ch"] = time.time() - t0
    log(f"R53 choice rows: " + ", ".join(f"{s} {sum(len(bb['rows']) for bb in CH[s][0])}" for s in CH) + f"; prefix tokens equal: {pref_ok}; letters {idA} {idB}")
    save()

    # ------------------------------------------------------------------ helpers
    def new_stats():
        return {"old": {}, "sum": {}, "cnt": {}}

    def removed_of(st_list):
        # Run 34's scalar: per batch the mean over layers of the per-call mean ratio, weighted by batch rows
        num = den = 0.0
        for st, nb in st_list:
            vals = [float(np.mean(v)) for v in st["old"].values() if v]
            if vals:
                num += float(np.mean(vals)) * nb
                den += nb
        return num / den if den else None

    QCACHE: dict = {}

    def rot(layers):
        for l in list(QCACHE):
            if l not in layers:
                del QCACHE[l]
        for l in layers:
            if l not in QCACHE:
                QCACHE[l] = R2._rotation(D, 0, l, dev)
        return QCACHE

    def E_for(items_rows, layers):
        """Run 34d's padded own-form tensors for the rows (kept indices), per layer: (E [nb, m, D] float32, has [nb] bool)"""
        lists = [list(kept[j]["B"]) for j in items_rows]
        m_ = max(1, max(len(x) for x in lists))
        has = torch.as_tensor([bool(x) for x in lists], device=dev)
        out = {}
        flat = [t for x in lists for t in x]
        for l in layers:
            E = torch.zeros(len(lists), m_, D, device=dev, dtype=torch.float32)
            if flat:
                at = ops.atoms(l, flat)
                o_ = 0
                for r, x in enumerate(lists):
                    if x:
                        E[r, : len(x)] = at[o_ : o_ + len(x)]
                        o_ += len(x)
            out[l] = E
        return out, has

    def factory(arm: str, band: str, E=None, has=None):
        kind, par = arm_kind(arm)
        layers = BANDS[band]
        Q = rot(layers) if kind == "basis" else None

        def mk(ops_, l, K_, attn, ex, op, mu_l, cls, fo, seed=0, orth_against=None, stats=None, bstats=None):
            if kind == "l0":
                return P34.make_edit34(ops_, l, K_, attn, ex, op, mu_l, cls, fo, seed=seed, stats=stats, orth_against=OLD._orth_against)
            if kind == "noise":
                return make_edit53(ops_, l, K_, attn, ex, "rand_raw", mu_l, cls, fo, seed=seed, stats=stats, scale=float(par))
            if kind == "bout":
                return make_edit53(ops_, l, K_, attn, ex, "bout_mean", mu_l, cls, fo, stats=stats, spare=(E[l], has))
            return R2._basis_edit(l, int(par), attn, Q[l], mu_l, cls, fo, alpha=1.0, stats=bstats)

        return mk

    def opcode_of(arm):
        kind, _ = arm_kind(arm)
        return OP_CODE["rand_raw"] if kind == "noise" else (OP_CODE[L0_ARMS[arm]] if kind == "l0" else 0)

    def op_of(arm):
        kind, _ = arm_kind(arm)
        return L0_ARMS[arm] if kind == "l0" else ("rand_raw" if kind == "noise" else kind)

    def cap_layers(band):
        fin = int(lm.n_layers) - 1
        if band is None:
            return sorted({min(P34.ALL_L), max(P34.ALL_L), fin})
        ls = BANDS[band]
        return sorted({ls[0], ls[-1], fin})

    PREFIX: dict = {}

    # ------------------------------------------------------------------ one written stream (W2 / W1) under an arm (None = clean)
    def run_written(sname: str, band, arm, rec: dict, want_gen: bool, cap: bool):
        src = {"W2": "two", "W1": "one"}[sname]
        S = ST[src]
        n = S["n"]
        sid = STREAM_ID[src]
        out = {"vals": [None] * n, "pred": [None] * n, "logit": [None] * n, "complete": True}
        if sname == "W2":
            out.update({"lt": [None] * n, "ln": [None] * n, "ls": [None] * n})
        if want_gen:
            out["gen"] = [None] * n
            out["gen_text"] = [None] * n
        st_list, bst_list = [], []
        t_s = time.time()
        gsecs = 0.0
        for B_ in S["batches"]:
            if time.time() - t_start > t_hard:
                out["complete"] = False
                break
            nb = len(B_["bidx"])
            eds, mk, sd = [], None, None
            if arm is not None:
                layers = BANDS[band]
                E, has = (E_for(B_["items"], layers) if arm == "BOUT" else (None, None))
                mk = factory(arm, band, E, has)
                sd = S2._jab_seed(0, sid * 10 + BAND_CODE[band], B_["bi"], opcode_of(arm))
                st = new_stats()
                bst: dict = {}
                eds = [(l, mk(ops, l, K, B_["attn"], B_["ex"], op_of(arm), S["MU"][l], B_["cls"], B_["fo"], seed=sd, stats=st, bstats=bst)) for l in layers]
                st_list.append((st, nb))
                bst_list.append((bst, nb))
            if cap:
                T_ = B_["b"].ids.shape[1]
                cp = torch.arange(T_, device=dev)[None, :].expand(nb, T_)
                lg, ro = lm.next_logits(B_["b"], edits=eds, capture=cap_layers(band), capture_pos=cp)
                PREFIX.setdefault("W2", {})[B_["bi"]] = {l: ro.acts[l] for l in cap_layers(band)}
            else:
                lg = lm.next_logits(B_["b"], edits=eds)[0]
            lg = lg.float()
            pred = lg.argmax(-1)
            for pb, i in enumerate(B_["bidx"]):
                tg = int(S["tgt"][i])
                out["vals"][i] = int(int(pred[pb]) == tg)
                out["pred"][i] = int(pred[pb])
                out["logit"][i] = float(lg[pb, tg])
                if sname == "W2":
                    mm = rows_meta[S["row_item"][i]]
                    out["lt"][i] = float(lg[pb, tg])
                    out["ln"][i] = float(lg[pb, mm["W2R_tok"]]) if "W2R_tok" in mm else None
                    out["ls"][i] = float(lg[pb, mm["W2RSB_tok"]]) if "W2RSB_tok" in mm else None
            if want_gen:
                tg0 = time.time()
                first = [int(x) for x in pred.tolist()]
                if arm is None:
                    gens = None
                else:
                    seed_of = (lambda s_, _b=B_["bi"], _arm=arm: S2._jab_seed(0, sid * 10 + BAND_CODE[band], _b + 1000 * s_, opcode_of(_arm)))

                    def mk_gen(ops_, l, K_, attn, ex, op, mu_l, cls, fo, seed=0, orth_against=None, _mk=mk):
                        return _mk(ops_, l, K_, attn, ex, op, mu_l, cls, fo, seed=seed, orth_against=orth_against)

                    gens = P52B._gen_edited(lm, ops, OLD, S2, C, B_, S, BANDS[band], op_of(arm), K, EK, first, NGEN, mk_gen, seed_of)
                    for pb, i in enumerate(B_["bidx"]):
                        out["gen"][i] = gens[pb]
                        out["gen_text"][i] = P52B._gen_text(lm, gens[pb])
                gsecs += time.time() - tg0
            del eds, lg
        if want_gen and arm is None:  # the clean model: Run 52b's clean loop (step 0 = the stream's clean pass)
            tg0 = time.time()
            gc = P52B._gen_clean(lm, C, S, NGEN)
            out["gen"] = gc
            out["gen_text"] = [P52B._gen_text(lm, g) for g in gc]
            gsecs += time.time() - tg0
        done = [v for v in out["vals"] if v is not None]
        out["acc"] = float(np.mean(done)) if done else None
        out["n_done"] = len(done)
        out["removed_old"] = removed_of(st_list) if arm is not None and arm_kind(arm)[0] != "basis" else None
        if arm is not None and arm_kind(arm)[0] == "basis":
            num = den = 0.0
            for bst, nb in bst_list:
                vals = [float(np.mean(v)) for v in bst.values() if v]
                if vals:
                    num += float(np.mean(vals)) * nb
                    den += nb
            out["removed_old"] = num / den if den else None
        out["secs"] = time.time() - t_s
        out["gen_secs"] = gsecs
        rec[sname] = out
        if want_gen:
            rec["W2_8"] = {"gen": out.pop("gen"), "gen_text": out.pop("gen_text"), "secs": gsecs}

    # ------------------------------------------------------------------ one choice stream (both orders) under an arm (None = clean)
    def run_choice(sname: str, band, arm, rec: dict, cap: bool, coverage: bool, measure: bool, letter_diag: bool):
        src, _, sid = CH_STREAMS[sname]
        S = ST[src]
        nrow = sum(len(bb["rows"]) for bb in CH[sname][0])
        out = {"lA": [[None, None] for _ in range(nrow)], "lB": [[None, None] for _ in range(nrow)], "pA": [[None, None] for _ in range(nrow)],
               "pB": [[None, None] for _ in range(nrow)], "top": [[None, None] for _ in range(nrow)], "complete": True}
        meas = {"app_sum": 0.0, "app_n": 0, "pre_sum": 0.0, "pre_n": 0, "ex_letter_pos": 0, "app_pos": 0, "cells_skip": 0, "cells_top": 0, "cells": 0}
        cov = {} if coverage else None
        st_list, bst_list = [], []
        t_s = time.time()
        for o in (0, 1):
            r0 = 0
            for bb in CH[sname][o]:
                nb = len(bb["rows"])
                if time.time() - t_start > t_hard:
                    out["complete"] = False
                    break
                eds = []
                if arm is not None:
                    layers = BANDS[band]
                    E, has = (E_for(bb["items"], layers) if arm == "BOUT" else (None, None))
                    mk = factory(arm, band, E, has)
                    sd = S2._jab_seed(0, sid * 10 + BAND_CODE[band], bb["bi"] + 500 * o, opcode_of(arm))
                    st = new_stats()
                    bst: dict = {}
                    for l in layers:
                        fn = mk(ops, l, K, bb["attn"], bb["ex"], op_of(arm), S["MU"][l], bb["cls"], bb["fo"], seed=sd, stats=st, bstats=bst)
                        if measure:
                            fn = _measure_wrap(fn, l, bb, meas, ops, (idA, idB) if letter_diag else None)
                        eds.append((l, fn))
                    st_list.append((st, nb))
                    bst_list.append((bst, nb))
                if coverage:
                    for l in P34.ALL_L:
                        eds.append((l, _cov_obs(ops, l, bb, cov)))
                if letter_diag and arm is not None:
                    exl = bb["ex"]
                    hitp = ((exl == idA) | (exl == idB)).any(-1) & bb["app_mask"]
                    meas["ex_letter_pos"] += int(hitp.sum())
                    meas["app_pos"] += int(bb["app_mask"].sum())
                if cap:
                    T_ = min(PREFIX["W2"][bb["src_bi"]][cap_layers(band)[0]].shape[1], int(bb["b"].ids.shape[1]))
                    cp = torch.arange(T_, device=dev)[None, :].expand(nb, T_)
                    lg, ro = lm.next_logits(bb["b"], edits=eds, capture=cap_layers(band), capture_pos=cp)
                    _prefix_compare(PREFIX["W2"][bb["src_bi"]], ro.acts, bb, arm, o, R, band)
                else:
                    lg = lm.next_logits(bb["b"], edits=eds)[0]
                lg = lg.float()
                pr = lg.softmax(-1)
                top = lg.argmax(-1).tolist()
                for r_ in range(nb):
                    out["lA"][r0 + r_][o] = float(lg[r_, idA])
                    out["lB"][r0 + r_][o] = float(lg[r_, idB])
                    out["pA"][r0 + r_][o] = float(pr[r_, idA])
                    out["pB"][r0 + r_][o] = float(pr[r_, idB])
                    out["top"][r0 + r_][o] = int(top[r_])
                r0 += nb
                del eds, lg, pr
        out["removed_old"] = removed_of(st_list) if arm is not None and arm_kind(arm)[0] != "basis" else None
        if arm is not None and arm_kind(arm)[0] == "basis":
            num = den = 0.0
            for bst, nb in bst_list:
                vals = [float(np.mean(v)) for v in bst.values() if v]
                if vals:
                    num += float(np.mean(vals)) * nb
                    den += nb
            out["removed_old"] = num / den if den else None
        if measure and arm is not None:
            out["removed_app"] = meas["app_sum"] / meas["app_n"] if meas["app_n"] else None
            out["removed_pre"] = meas["pre_sum"] / meas["pre_n"] if meas["pre_n"] else None
        if letter_diag and arm is not None:
            out["letter_ex_share_app_pos"] = meas["ex_letter_pos"] / meas["app_pos"] if meas["app_pos"] else None
            out["letter_skip_share_app_cells"] = meas["cells_skip"] / meas["cells"] if meas["cells"] else None
            out["letter_top_share_app_cells"] = meas["cells_top"] / meas["cells"] if meas["cells"] else None
            out["letter_counts"] = {k_: meas[k_] for k_ in ("ex_letter_pos", "app_pos", "cells_skip", "cells_top", "cells")}
        if coverage:
            out["cov"] = {str(l): v for l, v in cov.items()}
        out["secs"] = time.time() - t_s
        rec[sname] = out

    # ------------------------------------------------------------------ conditions
    def run_cond(cname: str) -> None:
        t_c = time.time()
        if cname == "clean":
            band, arm = None, None
        else:
            band, arm = cname.split("|")
        rec = {"band": band, "arm": arm}
        cap = arm is None or arm in ("L0mean", "L0zero")
        PREFIX.clear()
        run_written("W2", band, arm, rec, True, cap)
        run_written("W1", band, arm, rec, False, False)
        for s in CH_STREAMS:
            if time.time() - t_start > t_hard:
                rec.setdefault("incomplete", []).append(s)
                continue
            run_choice(s, band, arm, rec, cap and s == "CH2", arm is None and s == "CH2", s == "CH2" and arm is not None,
                       s == "CH2" and arm in ("L0mean", "L0zero"))
        PREFIX.clear()
        rec["secs"] = time.time() - t_c
        R["conds"][cname] = rec
        msg = (f"{cname}: W2 acc {rec['W2']['acc']} (removed {rec['W2']['removed_old']}), W1 acc {rec['W1']['acc']}; "
               + ", ".join(f"{s} {_ch_acc(rec[s]):.3f}" for s in CH_STREAMS if s in rec) + f" ({rec['secs']:.1f}s: W2 {rec['W2']['secs']:.1f} incl gen "
               f"{rec['W2']['gen_secs']:.1f}, CH2 {rec.get('CH2', {}).get('secs', 0):.1f})")
        log(msg)
        save()

    if smoke and cfg.get("full_clean", True):
        try:
            _full_clean(L, R, foils, ent_by_p, idA, idB)
        except Exception as e:  # noqa: BLE001
            import traceback

            R["errors"]["full_clean"] = traceback.format_exc()[-3000:]
            log(f"full_clean: ERROR {type(e).__name__}: {str(e)[:300]}")
        save()

    order = cfg.get("conds53") or run_order53(model_key, smoke)
    R["order"] = order
    for cname in order:
        if time.time() - t_start > t_max:
            R["skipped"].append([cname, "t_max"])
            continue
        try:
            run_cond(cname)
        except Exception as e:  # noqa: BLE001
            import traceback

            R["errors"][cname] = traceback.format_exc()[-3000:]
            log(f"{cname}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    QCACHE.clear()
    if R["skipped"]:
        log(f"R53 skipped {len(R['skipped'])}: first {R['skipped'][:3]}")
    result["done"] = True
    save(final=True)
    log(f"saved, wall {result['wall_s'] / 60:.1f} min")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


def _ch_acc(o: dict) -> float:
    v = [((a[0] - b[0]) + (b[1] - a[1])) > 0 for a, b in zip(o["lA"], o["lB"]) if None not in a and None not in b]
    return sum(v) / len(v) if v else float("nan")


def _measure_wrap(fn, layer: int, bb: dict, meas: dict, ops, letters):
    """wraps an edit: removed ||h - h'|| / ||h|| (bf16 difference, float32 norms) at appended and at prefix positions; with letters, the
    (position, layer) cells at appended positions where ' A' or ' B' is in the lens readout's top 10 (valid vocabulary, before the
    exclusion) and where it is in the exclusion list too. Values pass through unchanged."""
    import torch

    def f(resid):
        out = fn(resid)
        if resid.shape[1] != bb["app_mask"].shape[1]:
            return out
        h = resid.float()
        r = (h - out.float()).norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-12)
        am, pm = bb["app_mask"].to(r.device), bb["pre_mask"].to(r.device)
        meas["app_sum"] += float(r[am].sum())
        meas["app_n"] += int(am.sum())
        meas["pre_sum"] += float(r[pm].sum())
        meas["pre_n"] += int(pm.sum())
        if letters is not None:
            sel = am.nonzero(as_tuple=False)
            idA, idB = letters
            for s in range(0, sel.shape[0], 256):
                ss = sel[s : s + 256]
                z = ops.readout(h[ss[:, 0], ss[:, 1]], layer)
                z[:, ~ops.valid] = float("-inf")
                ids = z.topk(10, dim=-1).indices
                del z
                intop = (ids == idA) | (ids == idB)
                intop = intop.any(-1)
                exl = bb["ex"].to(r.device)[ss[:, 0], ss[:, 1]]
                inex = ((exl == idA) | (exl == idB)).any(-1)
                meas["cells_top"] += int(intop.sum())
                meas["cells_skip"] += int((intop & inex).sum())
                meas["cells"] += int(ss.shape[0])
        return out

    return f


def _cov_obs(ops, layer: int, bb: dict, cov: dict):
    """Run 46's coverage of the bridge's forms (P46.coverage) on the clean choice pass at one layer: per row [tot, cov] (floats), rows
    without forms None"""

    def f(resid):
        if resid.shape[1] != bb["attn"].shape[1]:
            return resid
        res = P46.coverage(ops, layer, resid, bb["b"].last, bb["ex"], {"B": bb["FB"]}, k=10)
        tot, cv, nh, has = res["B"]
        lst = cov.setdefault(layer, [])
        for r in range(resid.shape[0]):
            lst.append([float(tot[r]), float(cv[r])] if bool(has[r]) else None)
        return resid

    return f


def _prefix_compare(acts_w2: dict, acts_ch: dict, bb: dict, arm, order: int, R: dict, band) -> None:
    """largest |W2 - CH2| at real prefix positions, per captured layer, in the model's dtype; the last prefix position kept apart"""
    key = f"{band}|{arm}" if arm is not None else "clean"
    rec = R.setdefault("prefix_check", {}).setdefault(key, {})
    for l, a_ch in acts_ch.items():
        a_w = acts_w2[l]
        mx_in, mx_last = 0.0, 0.0
        for r_, pb in enumerate(bb["src_pb"]):
            n0 = len(bb["rows"][r_]["pre"])
            dif = (a_w[pb, :n0].float() - a_ch[r_, :n0].float()).abs()
            if n0 > 1:
                mx_in = max(mx_in, float(dif[: n0 - 1].max()))
            mx_last = max(mx_last, float(dif[n0 - 1].max()))
        e = rec.setdefault(str(l), {"max_but_last": 0.0, "max_last": 0.0, "n_rows": 0})
        e["max_but_last"] = max(e["max_but_last"], mx_in)
        e["max_last"] = max(e["max_last"], mx_last)
        e["n_rows"] += len(bb["src_pb"])
        e["dtype"] = str(a_ch.dtype)


def _full_clean(L: dict, R: dict, foils: list, ent_by_p: dict, idA: int, idB: int) -> None:
    """smoke only: on ALL candidates (not only the smoke's), the harness's clean-correct filter, then the clean CH2 choice (both orders), the
    letter mass and the clean eight-token answers (Run 52b's clean loop) of the clean-correct items"""
    import torch
    from jsp.ctx import token_batches
    from jsp.lm import Batch

    lm, OLD, C, log, tok, dev = L["lm"], L["OLD"], L["C"], L["log"], L["tok"], L["dev"]
    t0 = time.time()
    raw = OLD._load_anthropic_items()
    cands = []
    for it in raw:
        fed, tid = OLD._cloze_fixed(lm, it["prompt"], it["answer"])
        cands.append({**it, "fed": fed, "target": int(tid)})
    ok = [False] * len(cands)
    pred_c = [None] * len(cands)
    for bidx in token_batches(lm, [c["fed"] for c in cands], max_tokens=12000, max_rows=64):
        b = lm.encode([cands[i]["fed"] for i in bidx])
        pred = lm.next_logits(b)[0].float().argmax(-1).tolist()
        for p, i in zip(pred, bidx):
            ok[i] = p == cands[i]["target"]
            pred_c[i] = int(p)
        del b
    if L["cfg"].get("test_keep_all"):  # CPU test flag (refused for stage run by Run 34's harness): every candidate counts as clean-correct
        ok = [True] * len(cands)
    kept_i = [i for i in range(len(cands)) if ok[i]]
    # clean eight-token answers of the clean-correct items (Run 52b's loop on a stream-shaped dict)
    bl = token_batches(lm, [cands[i]["fed"] for i in kept_i], max_tokens=12000, max_rows=64)
    S = {"n": len(kept_i), "pred_clean": [pred_c[i] for i in kept_i], "batches": [{"bidx": bidx, "b": lm.encode([cands[kept_i[i]]["fed"] for i in bidx])} for bidx in bl]}
    gc = P52B._gen_clean(lm, C, S, NGEN)
    rows = []
    pad_id = int(tok.pad_token_id)
    for q, i in enumerate(kept_i):
        e = ent_by_p.get(cands[i]["prompt"])
        if e is None or not (e.get("use") or {}).get("CH2"):
            continue
        pre = [int(t) for t in lm.encode([cands[i]["fed"]]).ids[0].tolist()]
        rows.append({"i": i, "q": q, "pre": pre, "opts": (e["answer_opt"], e["near"])})
    res = {"n_cands": len(cands), "n_clean_correct": len(kept_i), "n_ch2": len(rows), "items": [], "gen_text": {cands[i]["id"]: P52B._gen_text(lm, gc[q]) for q, i in enumerate(kept_i)},
           "prompt_of": {cands[i]["id"]: cands[i]["prompt"].strip() for i in kept_i}}
    out = {r["i"]: {"id": cands[r["i"]]["id"], "lA": [None, None], "lB": [None, None], "pA": [None, None], "pB": [None, None]} for r in rows}
    for o in (0, 1):
        for s in range(0, len(rows), 32):
            chunk = rows[s : s + 32]
            seqs = []
            for r in chunk:
                a, b_ = (r["opts"][0], r["opts"][1]) if o == 0 else (r["opts"][1], r["opts"][0])
                seqs.append(r["pre"] + tok(APP_TEXT.format(a=a, b=b_), add_special_tokens=False).input_ids)
            Lm = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), Lm), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(seqs), Lm), dtype=torch.long, device=dev)
            for r_, x in enumerate(seqs):
                ids[r_, : len(x)] = torch.as_tensor(x, device=dev)
                att[r_, : len(x)] = 1
            lg = lm.next_logits(Batch(["" for _ in seqs], ids, att, att.sum(1)))[0].float()
            pr = lg.softmax(-1)
            for r_, r in enumerate(chunk):
                d = out[r["i"]]
                d["lA"][o], d["lB"][o] = float(lg[r_, idA]), float(lg[r_, idB])
                d["pA"][o], d["pB"][o] = float(pr[r_, idA]), float(pr[r_, idB])
    res["items"] = list(out.values())
    v = [((d["lA"][0] - d["lB"][0]) + (d["lB"][1] - d["lA"][1])) > 0 for d in res["items"]]
    mass = sorted(d["pA"][o] + d["pB"][o] for d in res["items"] for o in (0, 1))
    res["acc"] = sum(v) / len(v) if v else None
    res["median_letter_mass"] = (mass[len(mass) // 2] if len(mass) % 2 else 0.5 * (mass[len(mass) // 2 - 1] + mass[len(mass) // 2])) if mass else None
    res["secs"] = time.time() - t0
    R["full_clean"] = res
    log(f"R53 full_clean: {len(cands)} candidates, clean-correct {len(kept_i)}, with a CH2 foil {len(rows)}: clean CH2 accuracy {res['acc']}, "
        f"median letter mass {res['median_letter_mass']} ({res['secs']:.0f}s)")


def _run53(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    install(model_key)
    P46.CUR["ex"] = None
    P48.CUR48["normchk"] = []
    fn, src = build_run53()
    cfg = dict(cfg)
    cfg["det_probe"] = False
    cfg["conds"] = []  # Run 34's own condition list is never used (the patched function returns before its loop)
    cfg.setdefault("smoke_n", SMOKE_N)
    r = fn(model_key, stage, cfg, hf_vol, res_vol)
    r["lw600_run"] = "run53"
    import hashlib

    r["r53_meta"] = {"edits": len(EDITS), "patched_source_sha": hashlib.sha256(src.encode()).hexdigest(), "bands": BANDS53[model_key],
                     "randdm_bands": RANDDM_BANDS[model_key], "bout_bands": BOUT_BANDS[model_key], "noise": NOISE, "basis_k": BASIS_K}
    if model_key == "gemma27":
        nc = P48.CUR48["normchk"]
        r["normchk"] = {"max_rel": max((x["max_rel"] for x in nc), default=None), "n": len(nc)}
    try:
        import torch

        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        r["peak_gpu_gb"] = None
    return r


MODAL_TIMEOUT_S = int(os.environ.get("LW600_R53_TIMEOUT", "2300"))
SMOKE_TIMEOUT_S = int(os.environ.get("LW600_R53_SMOKE_TIMEOUT", "540"))
STARTUP_TIMEOUT_S = 90
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP53", "lw600-r53"))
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
        .add_local_file(str(WS / FOILS_REL), PATHS53["foils"])
        .add_local_file(str(WS / CHECKED_REL), PATHS53["checked"])
        .add_local_file(str(_HERE.parent / "run34_probe.py"), f"{CODE}/run34_probe.py")
        .add_local_file(str(_HERE.parent / "run34b_probe.py"), f"{CODE}/run34b_probe.py")
        .add_local_file(str(_HERE.parent / "run46_probe.py"), f"{CODE}/run46_probe.py")
        .add_local_file(str(_HERE.parent / "run48_probe.py"), f"{CODE}/run48_probe.py")
        .add_local_file(str(_HERE.parent / "run52_probe.py"), f"{CODE}/run52_probe.py")
        .add_local_file(str(_HERE.parent / "run52b_probe.py"), f"{CODE}/run52b_probe.py")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _KW = dict(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, startup_timeout=STARTUP_TIMEOUT_S,
               memory=98304, cpu=8, scaledown_window=2)

    @app.function(timeout=MODAL_TIMEOUT_S, **_KW)
    def run53(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 53 production: written and choice streams under L0 mean / L0 zero / rand_raw, RAND-DM and BRIDGE-OUT"""
        return _run53(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(timeout=SMOKE_TIMEOUT_S, **_KW)
    def run53_smoke(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 53 smoke: the first 16 candidates, two bands, every kind of arm at one dose, all streams, plus the clean CH2 check on all items"""
        return _run53(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
