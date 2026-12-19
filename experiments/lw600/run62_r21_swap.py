"""lw600 Run 62. Gurnee et al. (2026) faithful J-vector lens-coordinate swapping on Run 21 story pairs. Qwen3.6-27B.

Method (faithful to Gurnee et al. 2026, #methods-technical-details Fig 4C, #ws-reasoning Fig 13/15,
#ws-generalization Fig 18/19, #ws-selectivity Fig 20, #app-quant Fig 54, #app-flex-gen Fig 68, and jsp/interv.py:lens_swap):
  - J-lens unit atoms: v_t = J_l^T (g * W_U[t]), normalized to unit norm (ops.atoms(l, ids, unit=True)).
  - Exact pseudoinverse lens-coordinate swap:
      V = [v_src, v_tgt] (or 4-atom [v_e1, v_e1', v_e2, v_e2'] for joint swap)
      c = V^+ h
      h_patched = h + alpha * V (sigma(c) - c)
    Orthogonal complement of span(V) is unchanged.
  - Clamped across every layer in the workspace band (24-59, ~38%-92% of 64 layers), plus early/late bands
    (24-39, 40-59) and 8-layer depth sweep (16-23 .. 56-59) to compare intermediate vs. answer swap depth (Fig 15).
  - Both alpha=1.0 (standard swap) and alpha=2.0 (double-strength swap, Fig 19 & Fig 68).
  - Position scopes:
      q    : question + readout tokens (from "Question:" onward, Gurnee et al. Fig 20 for passage+question tasks)
      all  : every real token position (Gurnee et al. Fig 13/18)
      last : final readout token only
  - Controls (exact same pseudoinverse coordinate-swap formula):
      LL   : logit-lens (unembedding) unit vectors (Fig 54)
      RND  : deterministic random unit vectors per item & layer
  - Diagnostics in clean pass (Fig 12 & Fig 19 right):
      workspace loading cos(h_l, v_t) and J-lens rank of e1, e2, e3 (asked & foil chains) at readout position.
  - Dataset: Run 21 (experiments/lw600/data/run21_items_v1.json) — 60 two-chain stories x 3 depths = 180 items.
  - Readouts: Run 21 FREE_Q (step-0 top-1 foil/gold, log-prob diff log P(foil) - log P(gold), ranks, greedy decode)
    and AB_Q (both A/B orders, choice flip rate & margin).

Results go to volume paperA-results under /lw600/run62/<model>/<stage><tag>/results.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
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
ITEMS_REL = "experiments/lw600/data/run21_items_v1.json"
CODE = "/root/lw600_code"
PATHS = {"items": "/root/lw600_items/run21_items_v1.json", "results": "/results"}
H100_USD_PER_HOUR = 3.95
RND_SEED = 62_000_000
GEN_MAX = 8
SMOKE_STORIES = 4  # 1 per schema -> 12 items

FREE_Q = "{story}\n\nQuestion: {question}\nAnswer with one word."
AB_Q = "{story}\n\nQuestion: {question} A) {x} B) {y}. Answer with A or B."

ALL_LAYERS = list(range(16, 60))
DIAG_LAYERS = [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 59]
SWEEP_SPANS = ["16-23", "24-31", "32-39", "40-47", "48-55", "56-59"]

# Condition naming: "clean" or "{kind}|{target}|{pos}|{span}|a{alpha}"
# kind   : J, LL, RND
# target : mid2 (e2<->e2'), mid1 (e1<->e1'), mid12 (joint e1<->e1' & e2<->e2'), ans (e3<->e3')
# pos    : q (from Question: onward), all (every real token), last (final token only)
# span   : "a-b" inclusive layer range
# alpha  : 1 or 2
CONDS = (
    [
        "clean",
        # Core intermediate e2 <-> e2' swaps across position scopes & strengths
        "J|mid2|q|24-59|a1",
        "J|mid2|all|24-59|a1",
        "J|mid2|last|24-59|a1",
        "J|mid2|q|24-59|a2",
        "J|mid2|all|24-59|a2",
        # Controls (exact same pseudoinverse coordinate-swap formula)
        "LL|mid2|q|24-59|a1",
        "RND|mid2|q|24-59|a1",
        # Depth-3 1st intermediate (e1 <-> e1') and joint 2-intermediate (e1, e2) swaps
        "J|mid1|q|24-59|a1",
        "J|mid1|all|24-59|a1",
        "J|mid12|q|24-59|a1",
        "J|mid12|q|24-59|a2",
        # Answer (e3 <-> e3') swaps & LL control (Fig 15 comparison)
        "J|ans|q|24-59|a1",
        "J|ans|all|24-59|a1",
        "LL|ans|q|24-59|a1",
        # Early vs late workspace halves (Fig 15 / Fig 69)
        "J|mid2|q|24-39|a1",
        "J|mid2|q|40-59|a1",
        "J|ans|q|24-39|a1",
        "J|ans|q|40-59|a1",
    ]
    # Layer-depth profile sweep (Fig 15 right): intermediate vs. answer swap across depth
    + [f"J|mid2|q|{sp}|a1" for sp in SWEEP_SPANS]
    + [f"J|ans|q|{sp}|a1" for sp in SWEEP_SPANS]
)

SMOKE_CONDS = [
    "clean",
    "J|mid2|q|24-59|a1",
    "J|mid2|all|24-59|a1",
    "J|mid2|q|24-59|a2",
    "LL|mid2|q|24-59|a1",
    "RND|mid2|q|24-59|a1",
    "J|mid12|q|24-59|a1",
    "J|ans|q|24-59|a1",
]


def parse_cond(name: str) -> dict:
    if name == "clean":
        return {"name": name, "kind": "clean", "target": None, "pos": None, "layers": [], "alpha": 0.0}
    parts = name.split("|")
    if len(parts) != 5:
        raise ValueError(f"Invalid condition name: {name!r}")
    kind, target, pos, span, a_str = parts
    if kind not in ("J", "LL", "RND"):
        raise ValueError(f"Unknown kind: {kind!r}")
    if target not in ("mid2", "mid1", "mid12", "ans"):
        raise ValueError(f"Unknown target: {target!r}")
    if pos not in ("q", "all", "last"):
        raise ValueError(f"Unknown pos: {pos!r}")
    lo, hi = span.split("-")
    layers = list(range(int(lo), int(hi) + 1))
    if not a_str.startswith("a"):
        raise ValueError(f"Invalid alpha token: {a_str!r}")
    alpha = float(a_str[1:])
    return {"name": name, "kind": kind, "target": target, "pos": pos, "layers": layers, "alpha": alpha}


# ---------------------------------------------------------------------------
# Pure pseudoinverse lens-coordinate swap (Gurnee et al. Fig 4C / jsp.interv.lens_swap)
# ---------------------------------------------------------------------------
def pinv_coord_swap_delta(h, V, perm: list[int], alpha: float = 1.0):
    """Exact batched Gurnee et al. lens-coordinate swap delta.

    Args:
        h: [M, D] float32 residual vectors at selected positions.
        V: [M, K, D] float32 matrix whose rows are the K unit vectors (e.g. [v_src, v_tgt]).
        perm: permutation of range(K), e.g. [1, 0] for a 2-vector swap or [1, 0, 3, 2] for 2-pair joint swap.
        alpha: swap strength (1.0 = exact swap, 2.0 = double-strength swap).

    Returns:
        delta: [M, D] float32 update to add to h.
        c: [M, K] float32 lens coordinates c = V^+ h before swap.
    """
    import torch

    # For A = V^T (shape [D, K]), A^+ = (A^T A)^+ A^T = (V V^T)^+ V = G^+ V
    G = torch.bmm(V, V.transpose(1, 2))  # [M, K, K]
    G_pinv = torch.linalg.pinv(G)  # [M, K, K]
    P = torch.bmm(G_pinv, V)  # [M, K, D]
    c = torch.bmm(P, h.unsqueeze(-1)).squeeze(-1)  # [M, K]
    c_swapped = c[:, perm]  # [M, K]
    delta = float(alpha) * torch.bmm((c_swapped - c).unsqueeze(1), V).squeeze(1)  # [M, D]
    return delta, c


# ---------------------------------------------------------------------------
# Pure text parsing and scoring (verbatim from Run 21 / Run 20)
# ---------------------------------------------------------------------------
_WT = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
_TPL = re.compile(r"</?think>")
_CLOSED = re.compile(r"<think>[\s\S]*?</think>")
_END = re.compile(r"[.!?\n。！？]")
ARTICLES = ("the", "a", "an")
STOP = set(ARTICLES) | {
    "is", "was", "are", "were", "be", "been", "being", "am", "would", "will", "should", "could", "can", "must", "might", "has", "have",
    "had", "do", "does", "did", "it", "it's", "its", "this", "that", "these", "those", "there", "here", "here's", "there's", "that's", "i",
    "i'm", "i'd", "i'll", "we", "you", "they", "he", "she", "my", "your", "our", "their", "his", "her", "me", "us", "them", "which", "what",
    "who", "whose", "answer", "answers", "word", "words", "missing", "blank", "fill", "filled", "filling", "name", "named", "called",
    "correct", "final", "reply", "response", "result", "solution", "hint", "letter", "begins", "begin", "starts", "with", "of", "to", "in",
    "for", "as", "by", "and", "or", "so", "well", "okay", "ok", "sure", "yes", "yeah", "hmm", "um", "uh", "oh", "think", "believe", "guess",
    "say", "probably", "likely", "maybe", "perhaps", "actually", "just", "simply", "only", "therefore", "thus", "then", "same", "following",
    "given", "question", "analogy", "complete", "sentence", "statement", "phrase", "house", "farm", "city", "country",
}
NEGATORS = {
    "not", "no", "never", "neither", "nor", "isn't", "aren't", "wasn't", "weren't", "cannot", "can't",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "couldn't", "shouldn't",
}
REFUSAL = {"unknown", "unsure", "uncertain", "none", "nothing", "sorry", "unable", "impossible", "unclear", "know", "apologize", "apologies", "idk"}


def _norm(w: str) -> str:
    return w.lower().replace("’", "'")


def words(s: str) -> list[str]:
    return [_norm(m.group(0)) for m in _WT.finditer(_TPL.sub(" ", s or ""))]


def _content(ws: list[str]) -> list[str]:
    i = 0
    while i < len(ws) and ws[i] in STOP:
        i += 1
    return ws[i:]


def clean_text(raw: str) -> tuple[str, bool]:
    raw = raw or ""
    lo, lc = raw.rfind("<think>"), raw.rfind("</think>")
    think_open = lo >= 0 and lc < lo
    t = raw[:lo] if think_open else raw
    t = _TPL.sub(" ", _CLOSED.sub(" ", t))
    return t, think_open


def parse_answer(text: str) -> dict:
    raw = text or ""
    t, think_open = clean_text(raw)
    ws = words(t)
    i, neg = 0, False
    while i < len(ws) and (ws[i] in STOP or ws[i] in NEGATORS):
        neg = neg or ws[i] in NEGATORS
        i += 1
    first = ws[i] if i < len(ws) else ""
    lines = [x.strip() for x in t.split("\n") if x.strip()]
    return {
        "first": first, "rest": ws[i:], "neg": neg, "refusal": first in REFUSAL,
        "think_open": think_open, "n_words": len(ws),
        "first_line": lines[0] if lines else "",
    }


def score_free(text: str, answer: str, accept: list[str], foil: str) -> dict:
    p = parse_answer(text)
    acc = [_content(words(a)) for a in list(accept) + [answer]]
    acc = [a for a in acc if a]
    rest = p["rest"]
    gold = (not p["neg"]) and (not p["refusal"]) and bool(p["first"]) and any(
        rest[0] == a[0] and all(r == x for r, x in zip(rest[1 : len(a)], a[1:])) for a in acc
    )
    fw = _content(words(foil)) or words(foil)
    is_foil = (not p["neg"]) and (not p["refusal"]) and bool(p["first"]) and bool(fw) and p["first"] == fw[0]
    return {"gold": int(gold), "foil": int(is_foil), "first": p["first"]}


def state_done(text: str, n_words: int = 1) -> bool:
    t, think_open = clean_text(text)
    if think_open:
        return False
    ms = list(_WT.finditer(t))
    i = 0
    while i < len(ms) and (_norm(ms[i].group(0)) in STOP or _norm(ms[i].group(0)) in NEGATORS):
        i += 1
    if i >= len(ms) or ms[i].end() >= len(t):
        return False
    if _END.search(t, ms[i].end()):
        return True
    return sum(1 for m in ms[i:] if m.end() < len(t)) >= max(1, int(n_words))


def summarize_ab(z0: float, z1: float) -> dict:
    """order 0: A=answer(gold), B=foil(swapped target); order 1: A=foil, B=answer.
    lo_swap > 0 means preference for swapped target (foil)."""
    return {
        "lo_swap": 0.5 * (-z0 + z1),
        "A_bias": 0.5 * (z0 + z1),
        "pick_orig_both": int((z0 > 0.0) and (z1 < 0.0)),
        "pick_swap_both": int((z0 < 0.0) and (z1 > 0.0)),
        "p_swap_avg": 0.5 * (int(z0 < 0.0) + int(z1 > 0.0)),
    }


def build_r21_items(data: dict, smoke: bool = False) -> list[dict]:
    """Enrich Run 21 items with their parallel chains (asked_chain, foil_chain) from stories."""
    stories_by_id = {s["id"]: s for s in data["stories"]}
    items = list(data["items"])
    if smoke:
        # 1 story per schema -> 4 stories -> 12 items
        keep_sids: list[str] = []
        seen_schemas: set[str] = set()
        for s in data["stories"]:
            if s["schema"] not in seen_schemas:
                seen_schemas.add(s["schema"])
                keep_sids.append(s["id"])
            if len(keep_sids) >= SMOKE_STORIES:
                break
        keep_set = set(keep_sids)
        items = [it for it in items if it["story_id"] in keep_set]

    out: list[dict] = []
    for it in items:
        st = stories_by_id[it["story_id"]]
        asked_idx = int(st["asked"])
        foil_idx = 1 - asked_idx
        asked_chain = list(st["chains"][asked_idx])  # [e0, e1, e2, e3]
        foil_chain = list(st["chains"][foil_idx])    # [e0', e1', e2', e3']
        assert asked_chain[3] == it["answer"], f"Mismatch {it['id']}: {asked_chain[3]} != {it['answer']}"
        assert foil_chain[3] == it["foil"], f"Mismatch {it['id']}: {foil_chain[3]} != {it['foil']}"
        row = dict(it)
        row["asked_chain"] = asked_chain
        row["foil_chain"] = foil_chain
        out.append(row)
    return out


def summarize_run62(result: dict, items: list[dict]) -> dict:
    """Summarize every condition overall and broken down by depth (d1, d2, d3)."""
    def _mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    def _agg(rec: dict, sub_items: list[dict]) -> dict:
        fr = [rec[it["id"]]["free"] for it in sub_items if it["id"] in rec]
        ab = [summarize_ab(*rec[it["id"]]["ab"]["z"]) for it in sub_items if it["id"] in rec]
        if not fr:
            return {"n": 0}
        return {
            "n": len(fr),
            "top_foil": _mean([x["top_foil"] for x in fr]),
            "top_gold": _mean([x["top_gold"] for x in fr]),
            "gen_foil": _mean([x["gen_foil"] for x in fr]),
            "gen_gold": _mean([x["gen_gold"] for x in fr]),
            "lo_swap": _mean([x["lo_swap"] for x in fr if x.get("lo_swap") is not None]),
            "rank_foil_med": float(sorted([x["rank_foil"] for x in fr])[len(fr) // 2]),
            "ab_swap_both": _mean([x["pick_swap_both"] for x in ab]),
            "ab_orig_both": _mean([x["pick_orig_both"] for x in ab]),
            "ab_swap_avg": _mean([x["p_swap_avg"] for x in ab]),
            "ab_lo_swap": _mean([x["lo_swap"] for x in ab]),
        }

    out: dict = {}
    st_flags = result.get("single_tok") or {}
    for cname, rec in (result.get("conds") or {}).items():
        c_out = {"all": _agg(rec, items)}
        for d in (1, 2, 3):
            sub = [it for it in items if int(it["depth"]) == d]
            c_out[f"d{d}"] = _agg(rec, sub)
        # Single-token subset for the condition's target slot
        parsed = parse_cond(cname)
        tgt = parsed["target"]
        if tgt and tgt in st_flags:
            flag_map = st_flags[tgt]
            for d in (1, 2, 3):
                sub_st = [it for it in items if int(it["depth"]) == d and flag_map.get(it["id"], False)]
                if sub_st and len(sub_st) < len([it for it in items if int(it["depth"]) == d]):
                    c_out[f"d{d}_st"] = _agg(rec, sub_st)
        out[cname] = c_out
    return out


# ---------------------------------------------------------------------------
# Module loader
# ---------------------------------------------------------------------------
def _mods():
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_formats as R2
        import run19_ll_operator as LLOP
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, LLOP


def _run62(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import interv as IV
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, LLOP = _mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 960))
    t_hard = float(cfg.get("t_hard", t_max + 120))
    cond_list = list(cfg.get("conds") or (SMOKE_CONDS if smoke else CONDS))
    out_path = Path(PATHS["results"]) / "lw600" / "run62" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    for v_ in (hf_vol, res_vol):
        try:
            v_.reload()
        except Exception as e:  # noqa: BLE001
            print(f"volume reload skipped: {e!r}", flush=True)

    wd = None
    if cfg.get("load_kill"):
        import threading

        def _kill():
            print(f"load watchdog: model load exceeded {cfg['load_kill']}s, exiting", flush=True)
            os._exit(3)

        wd = threading.Timer(float(cfg["load_kill"]), _kill)
        wd.daemon = True
        wd.start()

    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    if wd is not None:
        wd.cancel()
    t_load = time.time() - t_start

    lens_layers = sorted(int(l) for l in lens.jacobians)
    if any(l not in lens_layers for l in ALL_LAYERS):
        raise RuntimeError(f"lens missing layers: {[l for l in ALL_LAYERS if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=len(ALL_LAYERS) + 2)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))

    # Sanity-check exact equivalence of pinv_coord_swap_delta vs jsp.interv.lens_swap on a random tensor
    _t_ids = tok(" pink", add_special_tokens=False).input_ids[0], tok(" yellow", add_special_tokens=False).input_ids[0]
    _test_h = torch.randn(1, 3, D, device=dev, dtype=torch.float32)
    _ref_fn = IV.lens_swap(ops, 32, _t_ids[0], _t_ids[1], None, alpha=1.0)
    _ref_out = _ref_fn(_test_h)
    _Vm = ops.atoms(32, torch.as_tensor(list(_t_ids), device=dev)).float()  # [2, D]
    _delta, _ = pinv_coord_swap_delta(_test_h.reshape(-1, D).float(), _Vm[None].expand(3, -1, -1), [1, 0], alpha=1.0)
    _our_out = (_test_h.reshape(-1, D).float() + _delta).reshape_as(_test_h)
    _eq_err = float((_ref_out.float() - _our_out.float()).abs().max())
    if _eq_err > 1e-4:
        raise RuntimeError(f"pinv_coord_swap_delta mismatch vs jsp.interv.lens_swap: max_err={_eq_err}")
    del _test_h, _ref_out, _Vm, _delta, _our_out

    raw_bytes = Path(PATHS["items"]).read_bytes()
    data_doc = json.loads(raw_bytes)
    items = build_r21_items(data_doc, smoke=smoke)

    def resolve_pair_toks(s_word: str, t_word: str) -> tuple[int, int, bool]:
        """Resolve (src_tok_id, tgt_tok_id, both_single_tok) with space-prefix canonical form."""
        s_ids = tok(" " + s_word, add_special_tokens=False).input_ids
        t_ids = tok(" " + t_word, add_special_tokens=False).input_ids
        if len(s_ids) == 1 and len(t_ids) == 1:
            return int(s_ids[0]), int(t_ids[0]), True
        # Multi-token fallback: pick first differing token (e.g. " school" vs " harbor" in "school bus" vs "harbor ferry")
        for a_, b_ in zip(s_ids, t_ids):
            if a_ != b_:
                return int(a_), int(b_), False
        return int(s_ids[0]), int(t_ids[0]), False

    def firsts(phrases: list[str]) -> list[int]:
        ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
        return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

    def split_shared(a: list[int], b: list[int]) -> tuple[list[int], list[int]]:
        sh = set(a) & set(b)
        return [x for x in a if x not in sh], [x for x in b if x not in sh]

    def question_start_pos(prompt: str) -> int:
        i0 = prompt.find("Question:")
        if i0 < 0:
            raise RuntimeError(f"'Question:' not found in prompt: {prompt[-120:]!r}")
        b = lm.encode([prompt], offsets=True)
        shift = len(b.texts[0]) - len(prompt)
        target_char = i0 + shift
        for idx, (s, e) in enumerate(b.offsets[0]):
            if s != e and e > target_char:
                return idx
        raise RuntimeError(f"Could not map 'Question:' offset in prompt")

    INFO: list[dict] = []
    ROWS: list[dict] = []

    def add_row(item_idx: int, kind: str, text: str, order=None) -> int:
        ids = lm.encode([text]).ids[0].tolist()
        q_start = question_start_pos(text)
        r = {
            "key": len(ROWS), "item": item_idx, "kind": kind, "order": order,
            "text": text, "ids": ids, "q_start": q_start,
        }
        ROWS.append(r)
        return r["key"]

    single_tok: dict[str, dict[str, bool]] = {"mid1": {}, "mid2": {}, "mid12": {}, "ans": {}}
    for n_, it in enumerate(items):
        ac, fc = it["asked_chain"], it["foil_chain"]
        e1_s, e1_t, st1 = resolve_pair_toks(ac[1], fc[1])
        e2_s, e2_t, st2 = resolve_pair_toks(ac[2], fc[2])
        e3_s, e3_t, st3 = resolve_pair_toks(ac[3], fc[3])
        if len({e1_s, e1_t}) < 2 or len({e2_s, e2_t}) < 2 or len({e3_s, e3_t}) < 2:
            raise RuntimeError(f"Token collision on {it['id']}: {ac} vs {fc}")
        single_tok["mid1"][it["id"]] = st1
        single_tok["mid2"][it["id"]] = st2
        single_tok["mid12"][it["id"]] = bool(st1 and st2)
        single_tok["ans"][it["id"]] = st3

        gf, ff = split_shared(firsts([it["answer"]] + list(it["accept"])), firsts([it["foil"]]))
        info = {
            "id": it["id"], "story_id": it["story_id"], "depth": int(it["depth"]), "schema": it["schema"],
            "answer": it["answer"], "accept": list(it["accept"]), "foil": it["foil"],
            "pairs": {
                "mid1": [e1_s, e1_t],
                "mid2": [e2_s, e2_t],
                "mid12": [e1_s, e1_t, e2_s, e2_t],
                "ans": [e3_s, e3_t],
            },
            "pair_strs": {
                "mid1": [tok.decode([e1_s]), tok.decode([e1_t])],
                "mid2": [tok.decode([e2_s]), tok.decode([e2_t])],
                "ans": [tok.decode([e3_s]), tok.decode([e3_t])],
            },
            "gf": gf, "ff": ff,
        }
        rmap = {
            "free": add_row(n_, "free", lm.chat(FREE_Q.format(story=it["story"], question=it["question"]))),
            "ab0": add_row(n_, "ab", lm.chat(AB_Q.format(story=it["story"], question=it["question"], x=it["answer_disp"], y=it["foil_disp"])), order=0),
            "ab1": add_row(n_, "ab", lm.chat(AB_Q.format(story=it["story"], question=it["question"], x=it["foil_disp"], y=it["answer_disp"])), order=1),
        }
        info["rows"] = rmap
        INFO.append(info)

    # Precompute unit J atoms and LL atoms for all unique concept tokens across ALL_LAYERS
    t0_atoms = time.time()
    uid = sorted({t for info in INFO for p in ("mid1", "mid2", "ans") for t in info["pairs"][p]})
    UPOS = {t: j for j, t in enumerate(uid)}
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM = {l: ops.atoms(l, uid_t, unit=True).float().contiguous() for l in ALL_LAYERS}
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].float().contiguous()
    RND_CACHE: dict = {}

    def rnd_vecs(item_idx: int, layer: int, k: int):
        key = (item_idx, layer, k)
        if key not in RND_CACHE:
            g = torch.Generator().manual_seed(RND_SEED + 10000 * item_idx + 10 * layer + k)
            v = torch.randn(k, D, generator=g)
            RND_CACHE[key] = (v / v.norm(dim=-1, keepdim=True)).to(dev)
        return RND_CACHE[key]

    result = {
        "lw600": "run62_r21_swap",
        "method": "Gurnee et al. (2026) exact pseudoinverse lens-coordinate swap (h + alpha * V (sigma(V^+ h) - V^+ h))",
        "model_key": model_key,
        "model_id": spec["model_id"],
        "lens_rev": lens_rev,
        "stage": stage,
        "tag": tag,
        "cfg": cfg,
        "cond_list": cond_list,
        "items_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "eq_err_vs_jsp_lens_swap": _eq_err,
        "n_stories": len({it["story_id"] for it in items}),
        "n_items": len(items),
        "single_tok": single_tok,
        "single_tok_counts": {k: sum(v.values()) for k, v in single_tok.items()},
        "load_s": t_load,
        "atoms_s": time.time() - t0_atoms,
        "clean_diag": {},
        "conds": {},
        "diag": {},
        "seconds": {},
        "skipped": [],
        "log": log_lines,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    log(
        f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s (eq_err={_eq_err:.2e}); "
        f"atoms {len(uid)} tokens x {len(ALL_LAYERS)} layers ({result['atoms_s']:.1f}s); "
        f"{len(items)} items ({result['n_stories']} stories), single_tok={result['single_tok_counts']}; "
        f"{len(ROWS)} prompts; {len(cond_list)} conds"
    )
    save()

    def batch_of(seqs: list[list[int]]):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            att[j, : len(s)] = 1
        return Batch(["" for _ in seqs], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def posmask(rows_: list[dict], b, pos_mode: str):
        B, Tn = b.ids.shape
        if pos_mode == "all":
            return b.attn.bool()
        m = torch.zeros((B, Tn), dtype=torch.bool, device=dev)
        lengths = b.lengths.tolist()
        if pos_mode == "q":
            for j, r in enumerate(rows_):
                qs = min(int(r["q_start"]), int(lengths[j]) - 1)
                m[j, qs : int(lengths[j])] = True
            return m
        if pos_mode == "last":
            for j in range(B):
                m[j, int(lengths[j]) - 1] = True
            return m
        raise KeyError(pos_mode)

    def make_swap_fn(l: int, cond: dict, mask, rows_: list[dict], diag: dict | None):
        kind = cond["kind"]
        target = cond["target"]
        alpha = float(cond["alpha"])
        perm = [1, 0, 3, 2] if target == "mid12" else [1, 0]
        k = len(perm)

        # Build [B, K, D] unit vector bank for this batch and layer
        if kind == "J":
            idx = torch.as_tensor([[UPOS[t] for t in INFO[r["item"]]["pairs"][target]] for r in rows_], device=dev)
            V_bank = ATOM[l][idx]  # [B, K, D]
        elif kind == "LL":
            idx = torch.as_tensor([[UPOS[t] for t in INFO[r["item"]]["pairs"][target]] for r in rows_], device=dev)
            V_bank = LLA[idx]  # [B, K, D]
        elif kind == "RND":
            V_bank = torch.stack([rnd_vecs(r["item"], l, k) for r in rows_], dim=0)  # [B, K, D]
        else:
            raise KeyError(kind)

        Tn = mask.shape[1]

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            r_ = sel[:, 0]
            h = resid[sel[:, 0], sel[:, 1]].float()
            V_sel = V_bank[r_]  # [M, K, D]
            delta, c = pinv_coord_swap_delta(h, V_sel, perm, alpha=alpha)
            if diag is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                diag["c0_over_h"].append(float((c[:, 0] / hn).mean()))
                diag["c1_over_h"].append(float((c[:, 1] / hn).mean()))
                diag["d_over_h"].append(float((delta.norm(dim=-1) / hn).mean()))
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + delta).to(resid.dtype)
            return out_

        return fn

    def read0(r: dict, lg) -> dict:
        info = INFO[r["item"]]
        top = int(lg.argmax())
        lp = lg.log_softmax(-1)
        if r["kind"] == "ab":
            z = torch.logsumexp(lg[AB["A"]], 0) - torch.logsumexp(lg[AB["B"]], 0)
            return {"z": round(float(z), 4), "mass": round(float(lp[ABI].exp().sum()), 4), "top": top}
        if r["kind"] == "free":
            gf, ff = info["gf"], info["ff"]
            lo_swap = (torch.logsumexp(lp[ff], 0) - torch.logsumexp(lp[gf], 0)) if gf and ff else None
            rank_gold = int((lg > lg[gf].max()).sum()) + 1 if gf else -1
            rank_foil = int((lg > lg[ff].max()).sum()) + 1 if ff else -1
            return {
                "top": top,
                "top_gold": int(top in set(gf)),
                "top_foil": int(top in set(ff)),
                "lo_swap": None if lo_swap is None else round(float(lo_swap), 4),
                "rank_gold": rank_gold,
                "rank_foil": rank_foil,
            }
        raise KeyError(r["kind"])

    # Clean-pass workspace diagnostics: cosine loading + J-lens rank at final token of FREE_Q
    def run_clean_diagnostics() -> None:
        t0_d = time.time()
        free_rows = [ROWS[info["rows"]["free"]] for info in INFO]
        b_groups = [[free_rows[j] for j in g] for g in token_batches(lm, [r["text"] for r in free_rows], max_tokens=10000, max_rows=128)]
        diag_out: dict[str, dict] = {}
        for g_ in b_groups:
            b = batch_of([r["ids"] for r in g_])
            cap = lm.run(b, capture=DIAG_LAYERS).acts
            lengths = b.lengths.tolist()
            for j, r in enumerate(g_):
                info = INFO[r["item"]]
                pos = int(lengths[j]) - 1
                per_l: dict[str, dict] = {}
                for l in DIAG_LAYERS:
                    h = cap[l][j, pos].float()  # [D]
                    hn = h.norm().clamp_min(1e-9)
                    z = ops.readout(h[None], l)[0]  # [V]
                    rec_l: dict[str, float | int] = {}
                    for slot in ("mid1", "mid2", "ans"):
                        t_s, t_t = info["pairs"][slot]
                        v_s = ATOM[l][UPOS[t_s]]
                        v_t = ATOM[l][UPOS[t_t]]
                        rec_l[f"{slot}_cos_s"] = round(float((h * v_s).sum() / hn), 4)
                        rec_l[f"{slot}_cos_t"] = round(float((h * v_t).sum() / hn), 4)
                        rec_l[f"{slot}_rank_s"] = int((z > z[t_s]).sum()) + 1
                        rec_l[f"{slot}_rank_t"] = int((z > z[t_t]).sum()) + 1
                    per_l[str(l)] = rec_l
                diag_out[info["id"]] = per_l
            del b, cap
        torch.cuda.empty_cache()
        result["clean_diag"] = diag_out
        result["seconds"]["clean_diag"] = time.time() - t0_d
        log(f"clean_diag ({time.time()-t0_d:.1f}s): recorded cos loading & J-lens ranks for {len(diag_out)} items x {len(DIAG_LAYERS)} layers")
        save()

    all_keys = list(range(len(ROWS)))
    key_groups = [[all_keys[j] for j in g] for g in token_batches(lm, [ROWS[k]["text"] for k in all_keys], max_tokens=10000, max_rows=192)]

    def run_cond(cond_s: str) -> None:
        cond = parse_cond(cond_s)
        t_c = time.time()
        out_rows: dict[int, dict] = {}
        diag_store: dict[int, dict] = {}

        def build_edits(rows_: list[dict], b, step: int):
            if cond["kind"] == "clean":
                return []
            m = posmask(rows_, b, cond["pos"])
            eds = []
            for l in cond["layers"]:
                dg = None
                if step == 0 and l == cond["layers"][0]:
                    dg = diag_store.setdefault(l, {"c0_over_h": [], "c1_over_h": [], "d_over_h": []})
                eds.append((l, make_swap_fn(l, cond, m, rows_, dg)))
            return eds

        for g_ in key_groups:
            if time.time() - t_start > t_hard:
                result["skipped"].append([cond_s, "t_hard"])
                break
            rows_ = [ROWS[k] for k in g_]
            b = batch_of([r["ids"] for r in rows_])
            eds = build_edits(rows_, b, 0)
            lg, _ = lm.next_logits(b, edits=eds)
            lg = lg.float()
            seqs, start, live = {}, {}, []
            for j, r in enumerate(rows_):
                out_rows[r["key"]] = read0(r, lg[j])
                if r["kind"] == "free":
                    t_ = int(lg[j].argmax())
                    seqs[r["key"]] = list(r["ids"])
                    start[r["key"]] = len(r["ids"])
                    if t_ not in eos:
                        seqs[r["key"]].append(t_)
                        txt = tok.decode(seqs[r["key"]][start[r["key"]]:], skip_special_tokens=True)
                        if not state_done(txt, 1):
                            live.append(r)
            step = 1
            while live and step < GEN_MAX:
                if time.time() - t_start > t_hard:
                    break
                b2 = batch_of([seqs[r["key"]] for r in live])
                eds2 = build_edits(live, b2, step)
                lg2, _ = lm.next_logits(b2, edits=eds2)
                nxt = lg2.float().argmax(-1).tolist()
                still = []
                for j, r in enumerate(live):
                    t_ = int(nxt[j])
                    if t_ in eos:
                        continue
                    seqs[r["key"]].append(t_)
                    txt = tok.decode(seqs[r["key"]][start[r["key"]]:], skip_special_tokens=True)
                    if not state_done(txt, 1):
                        still.append(r)
                live = still
                step += 1
                del b2, lg2
            for k_ in seqs:
                out_rows[k_]["text"] = tok.decode(seqs[k_][start[k_]:], skip_special_tokens=True).strip()
            del b, lg
        torch.cuda.empty_cache()

        per: dict = {}
        for info in INFO:
            R_ = info["rows"]
            if R_["free"] not in out_rows:
                continue
            fr_raw = out_rows[R_["free"]]
            txt = fr_raw.get("text", "")
            sc = score_free(txt, info["answer"], info["accept"], info["foil"])
            per[info["id"]] = {
                "free": {
                    "top_foil": fr_raw["top_foil"],
                    "top_gold": fr_raw["top_gold"],
                    "gen_foil": sc["foil"],
                    "gen_gold": sc["gold"],
                    "lo_swap": fr_raw["lo_swap"],
                    "rank_foil": fr_raw["rank_foil"],
                    "rank_gold": fr_raw["rank_gold"],
                    "text": txt,
                },
                "ab": {
                    "z": [out_rows[R_["ab0"]]["z"], out_rows[R_["ab1"]]["z"]],
                    "mass": [out_rows[R_["ab0"]]["mass"], out_rows[R_["ab1"]]["mass"]],
                },
            }

        result["conds"][cond_s] = per
        result["diag"][cond_s] = {
            str(l): {k_: round(float(np.mean(v[k_])), 5) for k_ in ("c0_over_h", "c1_over_h", "d_over_h") if v.get(k_)}
            for l, v in diag_store.items()
        }
        result["seconds"][cond_s] = time.time() - t_c
        s_ = summarize_run62({"conds": {cond_s: per}, "single_tok": single_tok}, items)[cond_s]
        log(
            f"{cond_s:22s} ({time.time()-t_c:4.1f}s): "
            f"d1 foil={s_['d1']['top_foil']:.2f} ab={s_['d1']['ab_swap_both']:.2f} lo={s_['d1']['lo_swap']:+.2f} | "
            f"d2 foil={s_['d2']['top_foil']:.2f} ab={s_['d2']['ab_swap_both']:.2f} lo={s_['d2']['lo_swap']:+.2f} | "
            f"d3 foil={s_['d3']['top_foil']:.2f} ab={s_['d3']['ab_swap_both']:.2f} lo={s_['d3']['lo_swap']:+.2f}"
        )
        save()

    # Run clean diagnostics first
    try:
        run_clean_diagnostics()
    except Exception as e:  # noqa: BLE001
        import traceback
        result.setdefault("errors", {})["clean_diag"] = traceback.format_exc()[-3000:]
        log(f"clean_diag: ERROR {type(e).__name__}: {str(e)[:300]}")
        save()

    for cond_s in cond_list:
        if time.time() - t_start > t_max:
            result["skipped"].append([cond_s, "t_max"])
            log(f"{cond_s} skipped (t_max {t_max:.0f}s)")
            continue
        try:
            run_cond(cond_s)
        except Exception as e:  # noqa: BLE001
            import traceback
            result.setdefault("errors", {})[cond_s] = traceback.format_exc()[-3000:]
            log(f"{cond_s}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()

    result["summary"] = summarize_run62(result, items)
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {len(result['skipped'])}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP62", "lw600-r62"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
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
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(WS / ITEMS_REL), PATHS["items"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(
        image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
        timeout=420, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2,
    )
    def run62_smoke(model_key: str, stage: str = "smoke", cfg_json: str = "{}") -> dict:
        return _run62(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(
        image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
        timeout=1200, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2,
    )
    def run62(model_key: str, stage: str = "run", cfg_json: str = "{}") -> dict:
        return _run62(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
