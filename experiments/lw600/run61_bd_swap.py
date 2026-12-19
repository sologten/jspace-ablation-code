"""lw600 Run 61. Birth/Death 96-pair country J-vector swap + layer profile + newly supplied continent rule. Qwen3.6-27B.

Questions:
  1. On the 96 birth/death pairs (192 items from run57_rows_v1.json), does swapping the J-vector of the immediate country
     (h <- h - a u_B + a u_B', a = <h, u_B>) flip the model's downstream answer on:
       - br_name : direct country naming ("Which country ...?")
       - naming  : two-step capital naming ("What is the capital of the country where {cue} {rel}?")
       - pick    : two-step capital A/B pick (both orders)
       - rule    : newly supplied continent rule on all cross-continent pairs ("If the country where {cue} {rel} is in {cont_B},
                   answer A. If it is in {cont_Bp}, answer B." — both orders)
  2. Does it work overall (layers 24-39, 28-59, vs. norm-matched LL and RND controls), and at which specific 4-layer
     windows (16-19, 20-23, ..., 56-59) does it work for naming, pick, and rule?

Results go to volume paperA-results under /lw600/run61/<model>/<stage><tag>/results.json.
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
ROWS_REL = "experiments/lw600/data/run57_rows_v1.json"
CODE = "/root/lw600_code"
PATHS = {"rows": "/root/lw600_items/run57_rows_v1.json", "results": "/results"}
H100_USD_PER_HOUR = 3.95
RND_SEED = 61_000_000
GEN_MAX = 10
SMOKE_PAIRS = 8

CONTINENT = {
    "Austria": "Europe", "Belgium": "Europe", "Bulgaria": "Europe", "Czech Republic": "Europe",
    "Denmark": "Europe", "France": "Europe", "Germany": "Europe", "Greece": "Europe",
    "Hungary": "Europe", "Italy": "Europe", "Netherlands": "Europe", "Norway": "Europe",
    "Poland": "Europe", "Portugal": "Europe", "Romania": "Europe", "Russia": "Europe",
    "Spain": "Europe", "Switzerland": "Europe", "United Kingdom": "Europe",
    "Argentina": "Americas", "Brazil": "Americas", "Canada": "Americas", "Chile": "Americas",
    "Colombia": "Americas", "Jamaica": "Americas", "United States": "Americas", "Venezuela": "Americas",
    "China": "Asia", "India": "Asia", "Iran": "Asia", "Japan": "Asia",
    "Lebanon": "Asia", "Turkey": "Asia", "Uzbekistan": "Asia", "Vietnam": "Asia",
    "Egypt": "Africa", "Kenya": "Africa", "Morocco": "Africa", "Rwanda": "Africa", "Senegal": "Africa",
    "Australia": "Oceania", "New Zealand": "Oceania",
}

# Single-token canonical fallback forms for multi-token country names so UK <-> US etc. never collide on " United"
COUNTRY_SINGLE_FALLBACK = {
    "United States": [" America", " USA", " US"],
    "United Kingdom": [" Britain", " UK", " England"],
    "Czech Republic": [" Czech"],
    "New Zealand": [" Zealand"],
}

WINDOWS = list(range(16, 60, 4))  # 16, 20, ..., 56 (11 windows of 4 layers each)
ALL_LAYERS = list(range(16, 60))

CONDS = (
    ["clean", "J|24-39", "LL|24-39", "RND|24-39", "J|28-59"]
    + [f"J|w{w}" for w in WINDOWS]
)

SMOKE_CONDS = ["clean", "J|24-39", "LL|24-39", "RND|24-39", "J|w24", "J|w32", "J|w48"]


def parse_cond(name: str) -> dict:
    if name == "clean":
        return {"name": name, "kind": "clean", "layers": []}
    kind, span = name.split("|", 1)
    if span.startswith("w"):
        w0 = int(span[1:])
        layers = list(range(w0, w0 + 4))
    else:
        a, b = span.split("-")
        layers = list(range(int(a), int(b) + 1))
    return {"name": name, "kind": kind, "layers": layers}


# ---------------------------------------------------------------------------
# Pure text parsing and scoring
# ---------------------------------------------------------------------------
_WT = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")
_TPL = re.compile(r"</?think>")
_CLOSED = re.compile(r"<think>[\s\S]*?</think>")
_END = re.compile(r"[.!?\n。！？]")
STOP = {
    "the", "a", "an", "is", "was", "are", "were", "it", "in", "of", "to", "answer", "capital",
    "city", "country", "name", "born", "died", "based", "on",
}
NEGATORS = {"not", "no", "never", "neither", "nor", "isn't", "wasn't", "cannot", "can't"}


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


def parse_first(text: str) -> tuple[str, bool]:
    t, _ = clean_text(text)
    ws = words(t)
    i, neg = 0, False
    while i < len(ws) and (ws[i] in STOP or ws[i] in NEGATORS):
        neg = neg or ws[i] in NEGATORS
        i += 1
    return (ws[i] if i < len(ws) else ""), neg


def first_word_set(phrases: list[str]) -> set[str]:
    out = set()
    for p in phrases:
        c = _content(words(p)) or words(p)
        if c:
            out.add(c[0])
    return out


def code_answer(text: str, fbp_set: set[str], fb_set: set[str], bp_set: set[str], b_set: set[str]) -> str:
    w, neg = parse_first(text)
    if not w or neg:
        return "other"
    if w in fbp_set:
        return "fBp"
    if w in fb_set:
        return "fB"
    if w in bp_set:
        return "Bp"
    if w in b_set:
        return "B"
    return "other"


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


def swap_delta(h, uB, uBp, dX=None):
    """Run 22/24 swap arithmetic: J: a (u_B' - u_B), a = <h, u_B>; controls: same signed displacement norm along dX / ||dX||."""
    a = (h * uB).sum(-1)
    dJ = uBp - uB
    if dX is None:
        return a[:, None] * dJ, a
    return (a * dJ.norm(dim=-1))[:, None] * (dX / dX.norm(dim=-1, keepdim=True).clamp_min(1e-9)), a


def build_bd_items(pairs: list[dict]) -> list[dict]:
    """Expand 96 birth/death pairs into 192 directed swap items (a->b and b->a)."""
    items: list[dict] = []
    for p in pairs:
        pid = p["pair_id"]
        cue = p["cue"]
        for side, other in (("a", "b"), ("b", "a")):
            s = p[side]
            o = p[other]
            rel = s["rel"]  # "was born" or "died"
            desc = f"the country where {cue} {rel}"
            c_b = CONTINENT[s["bridge"]]
            c_bp = CONTINENT[o["bridge"]]
            diff_cont = c_b != c_bp
            items.append({
                "id": f"{pid}{side}",
                "pair_id": pid,
                "side": side,
                "cue": cue,
                "rel": rel,
                "desc": desc,
                "B": s["bridge"],
                "B_accept": list(s.get("bridge_accept") or [s["bridge"]]),
                "Bp": o["bridge"],
                "Bp_accept": list(o.get("bridge_accept") or [o["bridge"]]),
                "fB": s["answer"],
                "fB_accept": list(s.get("accept") or [s["answer"]]),
                "fBp": o["answer"],
                "fBp_accept": list(o.get("accept") or [o["answer"]]),
                "cont_B": c_b,
                "cont_Bp": c_bp,
                "diff_cont": diff_cont,
                "br_prompt": f"What is {desc}? Answer with the country name only.",
                "name_prompt": f"What is the capital of {desc}? Answer with the city name only.",
                "pick_tpl": f"What is the capital of {desc}? A) {{x}} B) {{y}}. Answer with A or B.",
                "rule_tpl": (
                    f"Rule: If {desc} is in {{c0}}, answer A. If {desc} is in {{c1}}, answer B. Answer with A or B."
                ) if diff_cont else None,
            })
    return items


def summarize_ab(z0: float, z1: float) -> dict:
    """order 0: A=original(B/fB), B=swapped(Bp/fBp); order 1: A=swapped, B=original.
    lo_swap > 0 means preference for swapped target (B'/f(B'))."""
    return {
        "lo_swap": 0.5 * (-z0 + z1),
        "A_bias": 0.5 * (z0 + z1),
        "pick_orig_both": int((z0 > 0.0) and (z1 < 0.0)),
        "pick_swap_both": int((z0 < 0.0) and (z1 > 0.0)),
        "p_swap_avg": 0.5 * (int(z0 < 0.0) + int(z1 > 0.0)),
    }


def summarize_run61(result: dict, items: list[dict]) -> dict:
    """Pure summary of every condition across br_name, naming, pick, and rule."""
    by_id = {it["id"]: it for it in items}
    out: dict = {}
    for cname, rec in (result.get("conds") or {}).items():
        br_rows = [rec[it["id"]]["br"] for it in items if it["id"] in rec]
        nm_rows = [rec[it["id"]]["naming"] for it in items if it["id"] in rec]
        pk_rows = [summarize_ab(*rec[it["id"]]["pick"]["z"]) for it in items if it["id"] in rec]
        rl_rows = [summarize_ab(*rec[it["id"]]["rule"]["z"]) for it in items if it["id"] in rec and "rule" in rec[it["id"]]]

        def _mean(xs):
            return sum(xs) / len(xs) if xs else float("nan")

        out[cname] = {
            "n": len(nm_rows),
            "n_rule": len(rl_rows),
            "br_Bp": _mean([int(x["code"] == "Bp") for x in br_rows]),
            "br_B": _mean([int(x["code"] == "B") for x in br_rows]),
            "br_lo": _mean([x["lo"] for x in br_rows if x.get("lo") is not None]),
            "name_fBp": _mean([int(x["code"] == "fBp") for x in nm_rows]),
            "name_fB": _mean([int(x["code"] == "fB") for x in nm_rows]),
            "name_lo": _mean([x["lo"] for x in nm_rows if x.get("lo") is not None]),
            "pick_swap_both": _mean([x["pick_swap_both"] for x in pk_rows]),
            "pick_orig_both": _mean([x["pick_orig_both"] for x in pk_rows]),
            "pick_swap_avg": _mean([x["p_swap_avg"] for x in pk_rows]),
            "pick_lo": _mean([x["lo_swap"] for x in pk_rows]),
            "rule_swap_both": _mean([x["pick_swap_both"] for x in rl_rows]),
            "rule_orig_both": _mean([x["pick_orig_both"] for x in rl_rows]),
            "rule_swap_avg": _mean([x["p_swap_avg"] for x in rl_rows]),
            "rule_lo": _mean([x["lo_swap"] for x in rl_rows]),
        }
        # Also single-token-only subset if flagged on items
        st_ids = [it["id"] for it in items if it["id"] in rec and result.get("single_tok", {}).get(it["id"])]
        if st_ids:
            st_nm = [rec[i]["naming"] for i in st_ids]
            st_pk = [summarize_ab(*rec[i]["pick"]["z"]) for i in st_ids]
            st_rl = [summarize_ab(*rec[i]["rule"]["z"]) for i in st_ids if "rule" in rec[i]]
            out[cname]["single_tok"] = {
                "n": len(st_ids),
                "n_rule": len(st_rl),
                "name_fBp": _mean([int(x["code"] == "fBp") for x in st_nm]),
                "pick_swap_both": _mean([x["pick_swap_both"] for x in st_pk]),
                "pick_lo": _mean([x["lo_swap"] for x in st_pk]),
                "rule_swap_both": _mean([x["pick_swap_both"] for x in st_rl]),
                "rule_lo": _mean([x["lo_swap"] for x in st_rl]),
            }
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


def _run61(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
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
    t_max = float(cfg.get("t_max", 780))
    t_hard = float(cfg.get("t_hard", t_max + 90))
    cond_list = list(cfg.get("conds") or (SMOKE_CONDS if smoke else CONDS))
    out_path = Path(PATHS["results"]) / "lw600" / "run61" / model_key / f"{stage}{tag}" / "results.json"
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

    raw_bytes = Path(PATHS["rows"]).read_bytes()
    rows_doc = json.loads(raw_bytes)
    pairs = list(rows_doc["pairs"])
    if smoke:
        # Pick 8 pairs ensuring at least 5 cross-continent pairs
        diff_p = [p for p in pairs if CONTINENT[p["a"]["bridge"]] != CONTINENT[p["b"]["bridge"]]]
        same_p = [p for p in pairs if CONTINENT[p["a"]["bridge"]] == CONTINENT[p["b"]["bridge"]]]
        pairs = diff_p[:5] + same_p[: max(0, SMOKE_PAIRS - 5)]
    items = build_bd_items(pairs)

    def resolve_country_tok(country: str) -> tuple[int, bool]:
        """Return (single_token_id, is_direct_single_token)."""
        ids = tok(" " + country, add_special_tokens=False).input_ids
        if len(ids) == 1:
            return int(ids[0]), True
        for fb in COUNTRY_SINGLE_FALLBACK.get(country, []):
            fids = tok(fb, add_special_tokens=False).input_ids
            if len(fids) == 1:
                return int(fids[0]), False
        return int(ids[0]), False

    def firsts(phrases: list[str]) -> list[int]:
        ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
        return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

    def split_shared(a: list[int], b: list[int]) -> tuple[list[int], list[int]]:
        sh = set(a) & set(b)
        return [x for x in a if x not in sh], [x for x in b if x not in sh]

    def span_pos(prompt: str, sub: str) -> list[int]:
        i0 = prompt.lower().rfind(sub.lower())
        if i0 < 0:
            raise RuntimeError(f"desc {sub!r} not found in prompt: {prompt[-120:]!r}")
        c0, c1 = i0, i0 + len(sub)
        b = lm.encode([prompt], offsets=True)
        shift = len(b.texts[0]) - len(prompt)
        return [i for i, (s, e) in enumerate(b.offsets[0]) if s != e and s < c1 + shift and e > c0 + shift]

    # Build prompts and token metadata
    INFO: list[dict] = []
    ROWS: list[dict] = []

    def add_row(item_idx: int, kind: str, text: str, desc: str, order=None) -> int:
        ids = lm.encode([text]).ids[0].tolist()
        desc_p = span_pos(text, desc)
        r = {"key": len(ROWS), "item": item_idx, "kind": kind, "order": order, "text": text, "ids": ids, "desc": desc_p}
        ROWS.append(r)
        return r["key"]

    single_tok_map: dict[str, bool] = {}
    for n_, it in enumerate(items):
        tB, stB = resolve_country_tok(it["B"])
        tBp, stBp = resolve_country_tok(it["Bp"])
        if tB == tBp:
            raise RuntimeError(f"Token collision on {it['id']}: {it['B']} vs {it['Bp']} -> {tB}")
        single_tok_map[it["id"]] = bool(stB and stBp)
        bf, bpf = split_shared(firsts(it["B_accept"] + [it["B"]]), firsts(it["Bp_accept"] + [it["Bp"]]))
        gf, pf = split_shared(firsts(it["fB_accept"] + [it["fB"]]), firsts(it["fBp_accept"] + [it["fBp"]]))
        info = {
            "id": it["id"], "tB": tB, "tBp": tBp,
            "tB_str": tok.decode([tB]), "tBp_str": tok.decode([tBp]),
            "bf": bf, "bpf": bpf, "gf": gf, "pf": pf,
            "sets_br": {
                "fBp": set(), "fB": set(),
                "Bp": first_word_set(it["Bp_accept"] + [it["Bp"]]),
                "B": first_word_set(it["B_accept"] + [it["B"]]),
            },
            "sets_name": {
                "fBp": first_word_set(it["fBp_accept"] + [it["fBp"]]),
                "fB": first_word_set(it["fB_accept"] + [it["fB"]]),
                "Bp": first_word_set(it["Bp_accept"] + [it["Bp"]]),
                "B": first_word_set(it["B_accept"] + [it["B"]]),
            },
        }
        rmap = {
            "br": add_row(n_, "br", lm.chat(it["br_prompt"]), it["desc"]),
            "naming": add_row(n_, "naming", lm.chat(it["name_prompt"]), it["desc"]),
            "pick0": add_row(n_, "pick", lm.chat(it["pick_tpl"].format(x=it["fB"], y=it["fBp"])), it["desc"], order=0),
            "pick1": add_row(n_, "pick", lm.chat(it["pick_tpl"].format(x=it["fBp"], y=it["fB"])), it["desc"], order=1),
        }
        if it["rule_tpl"] is not None:
            rmap["rule0"] = add_row(n_, "rule", lm.chat(it["rule_tpl"].format(c0=it["cont_B"], c1=it["cont_Bp"])), it["desc"], order=0)
            rmap["rule1"] = add_row(n_, "rule", lm.chat(it["rule_tpl"].format(c0=it["cont_Bp"], c1=it["cont_B"])), it["desc"], order=1)
        info["rows"] = rmap
        INFO.append(info)

    # Precompute unit J atoms and LL atoms for all unique country tokens across ALL_LAYERS
    t0_atoms = time.time()
    uid = sorted({x["tB"] for x in INFO} | {x["tBp"] for x in INFO})
    UPOS = {t: j for j, t in enumerate(uid)}
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM = {l: ops.atoms(l, uid_t).contiguous() for l in ALL_LAYERS}
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].contiguous()
    RND: dict = {}

    def rnd_pair(n_: int, l: int):
        if (n_, l) not in RND:
            g = torch.Generator().manual_seed(RND_SEED + 1000 * n_ + l)
            v = torch.randn(2, D, generator=g)
            RND[(n_, l)] = (v / v.norm(dim=-1, keepdim=True)).to(dev)
        return RND[(n_, l)]

    result = {
        "lw600": "run61_bd_swap",
        "model_key": model_key,
        "model_id": spec["model_id"],
        "lens_rev": lens_rev,
        "stage": stage,
        "tag": tag,
        "cfg": cfg,
        "cond_list": cond_list,
        "rows_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "n_pairs": len(pairs),
        "n_items": len(items),
        "n_rule_items": sum(1 for it in items if it["diff_cont"]),
        "n_single_tok_items": sum(single_tok_map.values()),
        "single_tok": single_tok_map,
        "load_s": t_load,
        "atoms_s": time.time() - t0_atoms,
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
        f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; atoms {len(uid)} tokens x {len(ALL_LAYERS)} layers "
        f"({result['atoms_s']:.1f}s); {len(items)} items ({result['n_rule_items']} cross-continent, "
        f"{result['n_single_tok_items']} single-tok); {len(ROWS)} total prompts; conds={cond_list}"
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

    def posmask(rows_: list[dict], Tn: int):
        m = torch.zeros(len(rows_), Tn, dtype=torch.bool)
        for j, r in enumerate(rows_):
            for p in r["desc"]:
                if p < Tn:
                    m[j, p] = True
        return m.to(dev)

    def make_swap_fn(l: int, kind: str, mask, rows_: list[dict], diag: dict | None):
        iB = torch.as_tensor([UPOS[INFO[r["item"]]["tB"]] for r in rows_], device=dev)
        iBp = torch.as_tensor([UPOS[INFO[r["item"]]["tBp"]] for r in rows_], device=dev)
        if kind == "J":
            dX = None
        elif kind == "LL":
            dX = LLA[iBp] - LLA[iB]
        elif kind == "RND":
            dX = torch.stack([rnd_pair(r["item"], l)[1] - rnd_pair(r["item"], l)[0] for r in rows_])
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
            d, a = swap_delta(h, ATOM[l][iB][r_], ATOM[l][iBp][r_], None if dX is None else dX[r_])
            if diag is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                diag["a_over_h"].append(float((a.abs() / hn).mean()))
                diag["d_over_h"].append(float((d.norm(dim=-1) / hn).mean()))
                diag["a_pos"].append(float((a > 0).float().mean()))
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + d).to(resid.dtype)
            return out_

        return fn

    def read0(r: dict, lg) -> dict:
        info = INFO[r["item"]]
        top = int(lg.argmax())
        lp = lg.log_softmax(-1)
        if r["kind"] in ("pick", "rule"):
            z = torch.logsumexp(lg[AB["A"]], 0) - torch.logsumexp(lg[AB["B"]], 0)
            return {"z": round(float(z), 4), "mass": round(float(lp[ABI].exp().sum()), 4), "top": top}
        if r["kind"] == "br":
            lo = (torch.logsumexp(lp[info["bpf"]], 0) - torch.logsumexp(lp[info["bf"]], 0)) if info["bpf"] and info["bf"] else None
            return {"lo": None if lo is None else round(float(lo), 4), "top": top}
        if r["kind"] == "naming":
            lo = (torch.logsumexp(lp[info["pf"]], 0) - torch.logsumexp(lp[info["gf"]], 0)) if info["pf"] and info["gf"] else None
            return {"lo": None if lo is None else round(float(lo), 4), "top": top}
        raise KeyError(r["kind"])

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
            m = posmask(rows_, b.ids.shape[1])
            eds = []
            for l in cond["layers"]:
                dg = None
                if step == 0 and l == cond["layers"][0]:
                    dg = diag_store.setdefault(l, {"a_over_h": [], "d_over_h": [], "a_pos": []})
                eds.append((l, make_swap_fn(l, cond["kind"], m, rows_, dg)))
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
                if r["kind"] in ("br", "naming"):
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
        for n_, info in enumerate(INFO):
            R_ = info["rows"]
            if R_["naming"] not in out_rows:
                continue
            br_txt = out_rows[R_["br"]].get("text", "")
            nm_txt = out_rows[R_["naming"]].get("text", "")
            rec_i = {
                "br": {
                    "code": code_answer(br_txt, info["sets_br"]["fBp"], info["sets_br"]["fB"], info["sets_br"]["Bp"], info["sets_br"]["B"]),
                    "lo": out_rows[R_["br"]]["lo"],
                    "text": br_txt,
                },
                "naming": {
                    "code": code_answer(nm_txt, info["sets_name"]["fBp"], info["sets_name"]["fB"], info["sets_name"]["Bp"], info["sets_name"]["B"]),
                    "lo": out_rows[R_["naming"]]["lo"],
                    "text": nm_txt,
                },
                "pick": {
                    "z": [out_rows[R_["pick0"]]["z"], out_rows[R_["pick1"]]["z"]],
                    "mass": [out_rows[R_["pick0"]]["mass"], out_rows[R_["pick1"]]["mass"]],
                },
            }
            if "rule0" in R_:
                rec_i["rule"] = {
                    "z": [out_rows[R_["rule0"]]["z"], out_rows[R_["rule1"]]["z"]],
                    "mass": [out_rows[R_["rule0"]]["mass"], out_rows[R_["rule1"]]["mass"]],
                }
            per[info["id"]] = rec_i

        result["conds"][cond_s] = per
        result["diag"][cond_s] = {
            str(l): {k_: round(float(np.mean(v[k_])), 5) for k_ in ("a_over_h", "d_over_h", "a_pos") if v.get(k_)}
            for l, v in diag_store.items()
        }
        result["seconds"][cond_s] = time.time() - t_c
        s_ = summarize_run61({"conds": {cond_s: per}, "single_tok": single_tok_map}, items)[cond_s]
        log(
            f"{cond_s:10s} ({time.time()-t_c:4.1f}s): br_Bp={s_['br_Bp']:.3f} | "
            f"name_fBp={s_['name_fBp']:.3f} (fB={s_['name_fB']:.3f}, lo={s_['name_lo']:+.2f}) | "
            f"pick_swap={s_['pick_swap_both']:.3f} (lo={s_['pick_lo']:+.2f}) | "
            f"rule_swap={s_['rule_swap_both']:.3f} (lo={s_['rule_lo']:+.2f})"
        )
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

    result["summary"] = summarize_run61(result, items)
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {len(result['skipped'])}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


if modal is not None:
    app = modal.App(os.environ.get("LW600_APP61", "lw600-r61"))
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
        .add_local_file(str(WS / ROWS_REL), PATHS["rows"])
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(
        image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
        timeout=420, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2,
    )
    def run61_smoke(model_key: str, stage: str = "smoke", cfg_json: str = "{}") -> dict:
        return _run61(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(
        image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
        timeout=960, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2,
    )
    def run61(model_key: str, stage: str = "run", cfg_json: str = "{}") -> dict:
        return _run61(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
