"""lw600 Run 22. Readout-locked early bridge swap: does early J-space content (layers 16-49) carry the intermediate step of two-step
reasoning, or only echo or label the output? Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia qwen-n1000).

Items (experiments/lw600/data/run22_items_v1.json, run22_build_items.py): Run 16's two-step items (twohop, river) whose bridge B is one token
with a leading space, with a same-category B' (one token, f(B') differs from f(B), one B' per bridge for every relation it has), a
non-bridge same-category pair C, C' and a Part D control concept (C). Prompts (Run 16 formats):
  PROD  Run 16's production prompt (raw cloze, cloze_fixed; river: the few-shot chat prompt with the "Answer:" prefill, thinking disabled)
  FC    Run 16's REC_Q in chat, "{q} A) {x} B) {y}. Answer with A or B.", f(B) vs f(B'), both orders
  BR    Run 16's bridge cloze ("Fact: The country where ... is"), the bridge report
  KB    REC_Q on the question with B' named in place of the description, f(B) vs f(B'), both orders (the model knows f(B'))
  FCD   REC_Q, f(B) vs the item's Run 16 foil, both orders (Part D two-step margin)
  H2B   PROD with B named in place of the description ("Fact: The ocean on the coast of Brazil is the"), Part D hop-2 margin
  NAME  BR, greedy up to 6 tokens (Part D bridge naming, Run 16's scoring)
Positions: final = the last prompt token; desc = every token overlapping the last occurrence of the bridge description in the prompt.

Part A (gate, intact model). Keep an item when B (leading-space token) is in the J-lens top-50 (valid vocabulary) at PROD's final position at
  some layer 16-49 (layer and rank logged), the clean FC picks f(B) in both orders, the clean PROD answer's first content word is f(B), and
  the clean KB picks f(B') in both orders.
Part B (intact readouts). At PROD's final position and its desc positions, layers 16-59: J-lens and logit-lens rank and probability of B's
  leading-space token, of B's whole-word surface forms (best rank, summed probability), of f(B)'s first-token surface forms and of the
  relation word; the J and LL top-10 at the final position; B's J rank at FC's and BR's final positions. Variant sets (Run 16's rule:
  surface forms plus tokens whose J atom has cosine >= tau 0.4338 with the canonical atom at a majority of layers 50-59, at most 64) for B
  and f(B), used by the analysis to sort the early top-10 into answer forms, bridge forms, relation and question words, format, other.
Part C (swap depth profile). Windows of 4 layers starting at 16, 20, ..., 56. At every window layer, at the swapped positions of FC, BR and
  PROD (every decoding step re-runs the prompt with the same edit; generated positions are never edited):
    J    h <- h - a u_B + a u_B', u the unit J-lens atom of the layer, a = <h, u_B> (natural magnitude, recomputed at every layer)
    LL   the same swap along the unit logit-lens directions of B and B' (run19_ll_operator.ll_atoms, unmodified), at J's displacement norm
    NB   the same swap along the unit J atoms of C and C' (same category, not the bridge), at J's displacement norm
    RND  the same swap along a seeded random unit pair r, r' (per item and layer), at J's displacement norm
  Every control moves sign(a) * ||a (u_B' - u_B)|| along its own unit pair difference, so all four kinds displace h by the same norm at
  every position and layer. Clamp variant: at every layer after the window (to the last lens layer <= 62), at every prompt position from
  the first swapped position on, the least-squares coordinates of h on (u_B, u_B') of that layer are reset to the clean run's (the clean
  coordinates are recorded on the clean pass; interv.atom_clamp's arithmetic, per row). Readouts: FC (z = LSE(A) - LSE(B), both orders),
  PROD (greedy, up to 24 new tokens, stops once the first content word is complete; coded f(B'), f(B), B', B, other; step-0 log-odds of
  f(B')'s first tokens vs f(B)'s), BR (step-0 log-odds of B' vs B first tokens, the top token). Diagnostic at the first window layer, step 0:
  J-lens ranks of B and B' at the last swapped position before and after the edit, |a|, and the edit norm over ||h||.
Part D (bridge-cluster ablation, necessity). Bands 24-49, 24-39 and 40-49, every real position (and every decoding step for NAME):
  bclu  h <- h - P_S (h - mu), S the unit J atoms of the bridge's cluster at that layer: B's whole-word surface forms plus every valid token
        whose J atom has cosine >= tau with B's (at most 64, by cosine), minus f(B)'s surface forms and f(B)'s own tau-cluster
  ceq   the control concept C's cluster (same rule, minus the bridge cluster) with the removal rescaled at every position to bclu's norm
        (equal activation removed)
  cnat  the control cluster's natural removal (no rescaling)
  mu: the chat-formatted class means rebuilt from Run 4's 300 texts with Run 20's class_means (first, middle, last position classes, folds
  averaged), used for every Part D prompt. Bands 24-49 (first), 24-39, 40-49. Readouts FCD margin 0.5 (z0 - z1), NAME lenient, H2B step-0
  log-odds. (First launch, call fc-01M8RFC4X34NZB26E2Y6NV9NGY, crashed at item setup before any readout; this version adds the 24-49 band
  and chat means everywhere at the coordinator's request and treats a shared first token of two answers as an undefined step-0 log-odds.)
Order (cfg "blocks" overrides): C1 final no-clamp J; C2 final no-clamp LL, NB, RND; D; C3 final clamp J; C4 desc no-clamp J; C5 desc no-clamp
  controls; C6 final clamp controls; C7 desc clamp J; C8 desc clamp controls. A condition is not started after cfg t_max seconds (container
  time, model load included) and a started one skips its generation steps after t_hard; both are logged in "skipped".
Results go to the volume paperA-results under /lw600/run22/<model>/<stage><tag>/results.json (saved after every condition) and are returned.
Decision rules (fixed before the run; the analysis applies them): see run22_analyze.py.
"""
from __future__ import annotations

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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
ITEMS_REL = "experiments/lw600/data/run22_items_v1.json"
CODE = "/root/lw600_code"
PATHS = {"items": "/root/lw600_items/run22_items_v1.json", "pool": "/root/data/taskpool.json", "results": "/results"}
H100_USD_PER_HOUR = 3.95
TAU = 0.4337577149271965  # Run 9a's tau
VAR_CAP = 64
LATE = list(range(50, 60))
RO_LAYERS = list(range(16, 60))
GATE_LAYERS = list(range(16, 50))
GATE_RANK = 50
WINDOWS = list(range(16, 60, 4))  # 16, 20, ..., 56
WLEN = 4
CLAMP_MAX = 62
KINDS = ["J", "LL", "NB", "RND"]
BANDS_D = {"24-49": list(range(24, 50)), "24-39": list(range(24, 40)), "40-49": list(range(40, 50))}  # 24-49 added at the coordinator's request
DMODES = ["bclu", "ceq", "cnat"]
PROD_MAX, NAME_MAX = 24, 6
REC_Q = "{q} A) {x} B) {y}. Answer with A or B."  # Run 16's
SMOKE_N = 3
RND_SEED = 22_000_000


def cond_name(kind: str, w0: int, pos: str, clamp: bool) -> str:
    return f"{kind}|w{w0}|{pos}|{'clamp' if clamp else 'free'}"


def default_blocks() -> list:
    def blk(kinds, pos, clamp):
        return [cond_name(k, w, pos, clamp) for k in kinds for w in WINDOWS]

    return [("C1", blk(["J"], "final", False)), ("C2", blk(["LL", "NB", "RND"], "final", False)), ("D", ["partD"]),
            ("C3", blk(["J"], "final", True)), ("C4", blk(["J"], "desc", False)), ("C5", blk(["LL", "NB", "RND"], "desc", False)),
            ("C6", blk(["LL", "NB", "RND"], "final", True)), ("C7", blk(["J"], "desc", True)), ("C8", blk(["LL", "NB", "RND"], "desc", True))]


def parse_cond(name: str) -> dict:
    k, w, p, c = name.split("|")
    return {"kind": k, "w0": int(w[1:]), "pos": p, "clamp": c == "clamp", "name": name}


# ------------------------------------------------------------------------------------------------------------ pure helpers
def _mods():
    """Run 2, 4, 16, 20 modules and the shared LL operator, imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_answers as R4
        import lesion_formats as R2
        import run16_mhanomia as R16
        import run19_ll_operator as LLOP
        import run20_chatmu as R20
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4, R16, R20, LLOP


def first_words(R20, phrases) -> set:
    """first content word (Run 20's words and STOP list) of every phrase"""
    out = set()
    for p in phrases:
        c = R20._content(R20.words(p))
        if c:
            out.add(c[0])
    return out


def code_prod(R20, text: str, sets: dict) -> str:
    """fBp, fB, Bp, B or other: the first content word of the answer (Run 20's parse_answer: closed think blocks dropped, leading filler
    and negators skipped; a negated or refused answer is other)"""
    p = R20.parse_answer(text)
    w = p["first"]
    if not w or p["neg"] or p["refusal"]:
        return "other"
    for k in ("fBp", "fB", "Bp", "B"):
        if w in sets[k]:
            return k
    return "other"


def swap_delta(h, uB, uBp, dX=None):
    """the Part C edit at positions h [N, D] with per-position unit J atoms uB, uBp [N, D]: J (dX None) a (u_B' - u_B), a = <h, u_B>;
    a control moves the same signed amount, a ||u_B' - u_B||, along its own unit pair difference dX / ||dX|| [N, D]. Returns (delta, a)"""
    a = (h * uB).sum(-1)
    dJ = uBp - uB
    if dX is None:
        return a[:, None] * dJ, a
    return (a * dJ.norm(dim=-1))[:, None] * (dX / dX.norm(dim=-1, keepdim=True)), a


def desc_span(prompt: str, desc: str):
    """character span of the last case-insensitive occurrence of desc in prompt, or None"""
    i = prompt.lower().rfind(desc.lower())
    return None if i < 0 else (i, i + len(desc))


# ------------------------------------------------------------------------------------------------------------ the run
def _run22(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import interv
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4, R16, R20, LLOP = _mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 1140))
    t_hard = float(cfg.get("t_hard", t_max + 90))
    gate_on = bool(cfg.get("gate", True))
    blocks = cfg.get("blocks") or default_blocks()
    out_path = Path(PATHS["results"]) / "lw600" / "run22" / model_key / f"{stage}{tag}" / "results.json"
    log_lines: list = []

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
    if cfg.get("load_kill"):  # budget watchdog (Run 20's): end the container if loading the model and the lens takes longer than load_kill s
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
    need = sorted(set(RO_LAYERS) | set(range(16, 60)))
    if any(l not in lens_layers for l in need):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in need if l not in lens_layers]}")
    LMAX = max(l for l in lens_layers if l <= CLAMP_MAX)
    ALL_L = list(range(16, LMAX + 1))
    ops = LensOps(lm, lens, cache_layers=len(ALL_L) + 2)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    valid = ops.valid

    result = {"lw600": "run22_bridge_swap", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "clamp_max_layer": LMAX, "windows": WINDOWS, "wlen": WLEN,
              "tau": TAU, "var_cap": VAR_CAP, "templates": {"REC_Q": REC_Q}, "blocks": blocks, "items_sha256": None, "cand": [], "kept": [],
              "gate": {}, "partB": {}, "conds": {}, "diag": {}, "partD": {}, "checks": {}, "seconds": {}, "skipped": [], "log": log_lines,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- items, tokens, prompts
    import hashlib
    raw = Path(PATHS["items"]).read_bytes()
    result["items_sha256"] = hashlib.sha256(raw).hexdigest()
    DATA = json.loads(raw)
    cand = list(DATA["items"])
    if cfg.get("ids"):
        keep_ids = set(cfg["ids"])
        cand = [it for it in cand if it["id"] in keep_ids]
    if smoke:
        cand = cand[: int(cfg.get("smoke_n", SMOKE_N))]

    def one(w: str) -> int:
        ids = tok(" " + w, add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise RuntimeError(f"{w!r} is not one token with a leading space")
        return int(ids[0])

    def surface_whole(word: str) -> list:
        """Run 16's whole-word surface ids (w, ' w', W, ' W', lower, upper)"""
        out = set()
        c = word[:1].upper() + word[1:]
        for v in (word, " " + word, c, " " + c, word.lower(), " " + word.lower(), word.upper(), " " + word.upper()):
            ids = tok(v, add_special_tokens=False).input_ids
            if len(ids) == 1:
                out.add(int(ids[0]))
        return sorted(out)

    def firsts(phrases) -> list:
        """R2._first_ids of the phrases' first words, whitespace-only tokens dropped (Run 16 / 20's)"""
        ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
        return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

    def cloze_fixed(prompt: str, answer: str):
        """Run 16's _cloze_fixed (lead space also after ':' and '=')"""
        fed = prompt.rstrip()
        lead = " " if (fed != prompt or (fed and fed[-1].isalnum()) or (fed and fed[-1] in ":=")) else ""
        ids = tok(lead + answer, add_special_tokens=False).input_ids
        if lead == " " and len(ids) >= 2 and tok.decode([ids[0]]) == " ":
            fed_fixed = prompt if prompt.endswith(" ") else prompt + " "
            return fed_fixed, int(tok(answer, add_special_tokens=False).input_ids[0])
        return fed, int(ids[0])

    def enc_ids(p: str) -> list:
        return lm.encode([p]).ids[0].tolist()

    def span_pos(prompt: str, c0: int, c1: int) -> list:
        """token positions overlapping characters [c0, c1) of the prompt (BOS handled by lm.encode), Run 16's"""
        b = lm.encode([prompt], offsets=True)
        shift = len(b.texts[0]) - len(prompt)
        return [i for i, (s, e) in enumerate(b.offsets[0]) if s != e and s < c1 + shift and e > c0 + shift]

    def split_shared(a: list, b: list):
        sh = set(a) & set(b)
        return [x for x in a if x not in sh], [x for x in b if x not in sh]

    INFO = []
    ROWS: list = []  # every prompt of every candidate item: {"key", "item", "kind", "order", "text", "ids", "final", "desc", "fmt"}

    def add_row(item: int, kind: str, text: str, fmt: str, order=None, desc=None):
        ids = enc_ids(text)
        r = {"key": len(ROWS), "item": item, "kind": kind, "order": order, "text": text, "ids": ids, "final": len(ids) - 1, "fmt": fmt}
        sp = desc_span(text, desc) if desc else None
        r["desc"] = span_pos(text, *sp) if sp else []
        if desc and not r["desc"]:
            raise RuntimeError(f"bridge description {desc!r} not found in a {kind} prompt of item {item}")
        ROWS.append(r)
        return r["key"]

    for n_, it in enumerate(cand):
        prod_src = it["prompt"] if it.get("prompt") else lm.chat(it["chat"]["user"], prefill=it["chat"].get("prefill", ""))
        prod_fmt = "raw" if it.get("prompt") else "chat"
        fed, tid = cloze_fixed(prod_src, it["answer"])
        br_fed, btid = cloze_fixed(it["bridge_cloze"], it["bridge"])
        h2_src = it["hop2_prompt_b"] if it.get("hop2_prompt_b") else lm.chat(it["hop2_chat_b"]["user"], prefill=it["hop2_chat_b"].get("prefill", ""))
        h2_fed, h2tid = cloze_fixed(h2_src, it["answer"])
        gfirst = firsts([it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"]))
        pfirst = firsts([it["fbp_disp"]] + list(it["fbp_accept"]))
        gfirst, pfirst = split_shared(gfirst, pfirst)
        foil_first = firsts([it["foil"]])
        gfirst_d, foil_first = split_shared(firsts([it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"])), foil_first)
        bfirst = firsts([it["bridge"]] + list(it["bridge_accept"]))
        bpfirst = firsts([it["bp"]])
        bfirst, bpfirst = split_shared(bfirst, bpfirst)
        info = {"id": it["id"], "bridge": it["bridge"], "bp": it["bp"], "tB": one(it["bridge"]), "tBp": one(it["bp"]), "tC": one(it["nb_c"]),
                "tCp": one(it["nb_cp"]), "tCtrl": one(it["ctrl_concept"]), "tid": int(tid), "btid": int(btid), "h2tid": int(h2tid),
                "B_surf": surface_whole(it["bridge"]), "Bp_surf": surface_whole(it["bp"]), "C_surf": surface_whole(it["ctrl_concept"]),
                "g_surf": surface_whole(it["answer"].split()[0]), "gfirst": gfirst, "pfirst": pfirst, "gfirst_d": gfirst_d, "foil_first": foil_first,
                "bfirst": bfirst, "bpfirst": bpfirst, "rel_ids": firsts([it["relation"]]),
                "sets": {"fBp": first_words(R20, [it["fbp_disp"]] + list(it["fbp_accept"])),
                         "fB": first_words(R20, [it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"])),
                         "Bp": first_words(R20, [it["bp"]]), "B": first_words(R20, [it["bridge"], it.get("bridge_disp", it["bridge"])] + list(it["bridge_accept"]))},
                "nw": max(1, len(R20.words(it["answer"]))), "prompt_words": sorted(set(R20.words(fed)))}
        info["no_first"] = sorted(k for k in ("gfirst", "pfirst", "gfirst_d", "foil_first") if not info[k])  # shared first token (e.g. 20 vs 26)
        if not (bfirst and bpfirst):
            raise RuntimeError(f"{it['id']}: empty bridge first-token set {info}")
        rows = {"prod": add_row(n_, "prod", fed, prod_fmt, desc=it["bridge_desc"]),
                "fc0": add_row(n_, "fc", lm.chat(REC_Q.format(q=it["q"], x=it["answer_disp"], y=it["fbp_disp"])), "chat", 0, it["bridge_desc"]),
                "fc1": add_row(n_, "fc", lm.chat(REC_Q.format(q=it["q"], x=it["fbp_disp"], y=it["answer_disp"])), "chat", 1, it["bridge_desc"]),
                "br": add_row(n_, "br", br_fed, "raw", desc=it["bridge_desc"]),
                "kb0": add_row(n_, "kb", lm.chat(REC_Q.format(q=it["q_bp"], x=it["answer_disp"], y=it["fbp_disp"])), "chat", 0),
                "kb1": add_row(n_, "kb", lm.chat(REC_Q.format(q=it["q_bp"], x=it["fbp_disp"], y=it["answer_disp"])), "chat", 1),
                "fcd0": add_row(n_, "fcd", lm.chat(REC_Q.format(q=it["q"], x=it["answer_disp"], y=it["foil"])), "chat", 0),
                "fcd1": add_row(n_, "fcd", lm.chat(REC_Q.format(q=it["q"], x=it["foil"], y=it["answer_disp"])), "chat", 1),
                "h2b": add_row(n_, "h2b", h2_fed, "raw" if it.get("hop2_prompt_b") else "chat")}
        info["rows"] = rows
        INFO.append(info)
    result["cand"] = [{"id": it["id"], "bridge": it["bridge"], "bp": it["bp"], "relation": it["relation"], "category": it["category"],
                       "tid": tok.decode([INFO[n_]["tid"]]), "B": tok.decode([INFO[n_]["tB"]]), "Bp": tok.decode([INFO[n_]["tBp"]]),
                       "C": tok.decode([INFO[n_]["tC"]]), "Cp": tok.decode([INFO[n_]["tCp"]]), "n_desc_prod": len(ROWS[INFO[n_]["rows"]["prod"]]["desc"]),
                       "n_desc_fc": len(ROWS[INFO[n_]["rows"]["fc0"]]["desc"]), "n_desc_br": len(ROWS[INFO[n_]["rows"]["br"]]["desc"]),
                       "sets": {k: sorted(v) for k, v in INFO[n_]["sets"].items()}, "prod_tail": ROWS[INFO[n_]["rows"]["prod"]]["text"][-90:],
                       "no_first": INFO[n_]["no_first"]}
                      for n_, it in enumerate(cand)]
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s (lens layers {lens_layers[0]}-{lens_layers[-1]}, clamp to {LMAX}); "
        f"{len(cand)} candidate items, {len(ROWS)} prompts; blocks {[b for b, _ in blocks]}")
    save()

    # ---------------------------------------------------------------- per-layer atom tables (B, B', C, C', control concept), LL atoms, random pairs
    t0 = time.time()
    uid = sorted({INFO[n_][k] for n_ in range(len(cand)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS = {t: j for j, t in enumerate(uid)}
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM = {l: ops.atoms(l, uid_t).contiguous() for l in ALL_L}  # unit J atoms [n_uid, D] per layer
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].contiguous()  # unit logit-lens directions [n_uid, D]
    RND: dict = {}

    def rnd_pair(n_: int, l: int):
        if (n_, l) not in RND:
            g = torch.Generator().manual_seed(RND_SEED + 1000 * n_ + l)
            v = torch.randn(2, D, generator=g)
            RND[(n_, l)] = (v / v.norm(dim=-1, keepdim=True)).to(dev)
        return RND[(n_, l)]

    cosBB = {str(l): [float((ATOM[l][UPOS[INFO[n_]["tB"]]] * ATOM[l][UPOS[INFO[n_]["tBp"]]]).sum()) for n_ in range(len(cand))] for l in (16, 24, 32, 40, 48, 56)}
    result["checks"]["cos_uB_uBp"] = {l: [round(float(np.median(v)), 4), round(float(np.max(v)), 4)] for l, v in cosBB.items()}
    result["seconds"]["atoms"] = time.time() - t0

    # ---------------------------------------------------------------- generic batched runner
    def batch_of(seqs: list):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            att[j, : len(s)] = 1
        return Batch(["" for _ in seqs], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def posmask(rows_: list, lists: list, Tn: int):
        m = torch.zeros(len(rows_), Tn, dtype=torch.bool)
        for j, ps in enumerate(lists):
            for p in ps:
                if p < Tn:
                    m[j, p] = True
        return m.to(dev)

    def groups(keys: list, max_tokens=10000, max_rows=192) -> list:
        return [[keys[j] for j in g] for g in token_batches(lm, [ROWS[k]["text"] for k in keys], max_tokens=max_tokens, max_rows=max_rows)]

    # ---------------------------------------------------------------- readouts of one row's step-0 logits
    def read0(r: dict, lg) -> dict:
        info = INFO[r["item"]]
        top = int(lg.argmax())
        lp = lg.log_softmax(-1)
        if r["kind"] in ("fc", "kb", "fcd"):
            z = torch.logsumexp(lg[AB["A"]], 0) - torch.logsumexp(lg[AB["B"]], 0)
            return {"z": round(float(z), 4), "mass": round(float(lp[ABI].exp().sum()), 4), "top": top}
        if r["kind"] == "br":
            lo = torch.logsumexp(lp[info["bpfirst"]], 0) - torch.logsumexp(lp[info["bfirst"]], 0)
            return {"lo": round(float(lo), 4), "top": top, "top_B": int(top in set(info["bfirst"])), "top_Bp": int(top in set(info["bpfirst"]))}
        if r["kind"] == "prod":
            lo = (torch.logsumexp(lp[info["pfirst"]], 0) - torch.logsumexp(lp[info["gfirst"]], 0)) if info["pfirst"] and info["gfirst"] else None
            return {"lo": None if lo is None else round(float(lo), 4), "top": top, "top_g": int(top in set(info["gfirst"])),
                    "top_p": int(top in set(info["pfirst"]))}
        if r["kind"] == "h2b":
            lo = (torch.logsumexp(lp[info["gfirst_d"]], 0) - torch.logsumexp(lp[info["foil_first"]], 0)) if info["gfirst_d"] and info["foil_first"] else None
            return {"lo": None if lo is None else round(float(lo), 4), "top": top, "top_g": int(top in set(info["gfirst_d"]))}
        if r["kind"] == "name":
            lo = torch.logsumexp(lp[info["bfirst"]], 0) - torch.logsumexp(lp[info["bpfirst"]], 0)
            return {"lo": round(float(lo), 4), "top": top}
        raise KeyError(r["kind"])

    def run_rows(keys: list, edit_fn=None, *, gen=None, kind_of=None, step0_hook=None, deadline=None) -> dict:
        """step 0 for every row (one-step readouts), then greedy steps for rows of kind in gen {kind: (max_new, done_fn)}. edit_fn(rows,
        batch, step) -> [(layer, fn)] (rows are ROWS dicts, batch the right-padded Batch of that step). Every decoding step re-runs the whole sequence with the same prompt edits.
        Returns {key: readout}. step0_hook(rows, b) -> (capture layers, capture_pos) for a capture on step 0 (acts returned in out['_acts'])."""
        out = {}
        for g_ in groups(keys):
            rows_ = [dict(ROWS[k], kind=kind_of.get(k, ROWS[k]["kind"]) if kind_of else ROWS[k]["kind"]) for k in g_]
            b = batch_of([r["ids"] for r in rows_])
            eds = edit_fn(rows_, b, 0) if edit_fn else []
            cap, cpos = (step0_hook(rows_, b) if step0_hook else ((), None))
            if cap:
                lg, ro = lm.next_logits(b, edits=eds, capture=cap, capture_pos=cpos)
                acts = ro.acts
            else:
                lg, _ = lm.next_logits(b, edits=eds)
                acts = None
            lg = lg.float()
            for j, r in enumerate(rows_):
                out[r["key"]] = read0(r, lg[j])
                if acts is not None:
                    out[r["key"]]["_acts"] = {l: acts[l][j] for l in acts}
            if gen:
                seqs, start, live, why = {}, {}, [], {}
                for j, r in enumerate(rows_):
                    if r["kind"] not in gen:
                        continue
                    t_ = int(lg[j].argmax())
                    seqs[r["key"]] = list(r["ids"])
                    start[r["key"]] = len(r["ids"])
                    if t_ in eos:
                        why[r["key"]] = "eos"
                        continue
                    seqs[r["key"]].append(t_)
                    txt = tok.decode(seqs[r["key"]][start[r["key"]]:], skip_special_tokens=True)
                    if gen[r["kind"]][1](txt, r):
                        why[r["key"]] = "done"
                        continue
                    live.append(r)
                    why[r["key"]] = "max"
                step = 1
                while live and step < max(v[0] for v in gen.values()):
                    if deadline is not None and time.time() - t_start > deadline:
                        for r in live:
                            why[r["key"]] = "t_hard"
                        break
                    live = [r for r in live if len(seqs[r["key"]]) - start[r["key"]] < gen[r["kind"]][0]]
                    if not live:
                        break
                    b2 = batch_of([seqs[r["key"]] for r in live])
                    eds2 = edit_fn(live, b2, step) if edit_fn else []
                    lg2, _ = lm.next_logits(b2, edits=eds2)
                    nxt = lg2.float().argmax(-1).tolist()
                    still = []
                    for j, r in enumerate(live):
                        t_ = int(nxt[j])
                        if t_ in eos:
                            why[r["key"]] = "eos"
                            continue
                        seqs[r["key"]].append(t_)
                        txt = tok.decode(seqs[r["key"]][start[r["key"]]:], skip_special_tokens=True)
                        if gen[r["kind"]][1](txt, r):
                            why[r["key"]] = "done"
                            continue
                        still.append(r)
                    live = still
                    step += 1
                    del b2, lg2
                for k_ in seqs:
                    out[k_]["text"] = tok.decode(seqs[k_][start[k_]:], skip_special_tokens=True)
                    out[k_]["n_new"] = len(seqs[k_]) - start[k_]
                    out[k_]["stop"] = why.get(k_, "max")
            del b, lg
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out

    def prod_done(txt: str, r: dict) -> bool:
        return R20.state_done(txt, 1)

    def name_done(txt: str, r: dict) -> bool:
        return R16.gen_done(txt, max(1, len(R16.words(cand[r["item"]]["bridge"]))))

    # ---------------------------------------------------------------- clean coordinates of B, B' (for the clamp) on every Part C prompt
    CC: dict = {}  # key -> [n_layers(16..LMAX), T, 2] float32 on the device

    def coord_observers(rows_, Tn):
        """observer hooks at layers 16..LMAX recording the least-squares coordinates of h on (u_B, u_B') of each row"""
        iB = torch.as_tensor([UPOS[INFO[r["item"]]["tB"]] for r in rows_], device=dev)
        iP = torch.as_tensor([UPOS[INFO[r["item"]]["tBp"]] for r in rows_], device=dev)
        store = torch.zeros(len(ALL_L), len(rows_), Tn, 2, dtype=torch.float32, device=dev)

        def mk(li, l):
            def fn(resid):
                if resid.shape[1] != Tn:
                    return resid
                P = ls_rows(torch.stack([ATOM[l][iB], ATOM[l][iP]], 1))  # [R, 2, D]
                store[li] = torch.einsum("rkd,rtd->rtk", P, resid.float())
                return resid

            return fn

        return [(l, mk(li, l)) for li, l in enumerate(ALL_L)], store

    def ls_rows(A):
        """per-row least-squares projector P [R, k, D] with coords(x) = P x (interv._ls_projector per row: Cholesky of the Gram matrix in
        float64 with a ridge of 1e-6 * trace / k)"""
        A64 = A.double()
        G = A64 @ A64.transpose(1, 2)
        k = G.shape[-1]
        ridge = 1e-6 * torch.diagonal(G, dim1=1, dim2=2).sum(-1) / k
        Lc = torch.linalg.cholesky(G + ridge[:, None, None] * torch.eye(k, dtype=G.dtype, device=G.device)[None])
        return torch.cholesky_solve(A64, Lc).float()

    def clamp_core(h, A, P, tgt_c, m):
        """h [R, T, D] with its coordinates on the per-row atoms A [R, k, D] (projector P) set to tgt_c [R, T, k] where m [R, T] (float32,
        interv.atom_clamp's update h + (c_clean - c) @ A)"""
        hf = h.float()
        c = torch.einsum("rkd,rtd->rtk", P, hf)
        delta = torch.einsum("rtk,rkd->rtd", tgt_c - c, A)
        return torch.where(m[..., None], hf + delta, hf)

    # ---------------------------------------------------------------- Part A/B: clean pass on PROD with captures, gates
    t0 = time.time()
    prod_keys = [INFO[n_]["rows"]["prod"] for n_ in range(len(cand))]
    cpos_of = {}

    def capture_prod(rows_, b):
        P = max(1 + len(r["desc"]) for r in rows_)
        cp = torch.zeros(len(rows_), P, dtype=torch.long)
        for j, r in enumerate(rows_):
            ps = [r["final"]] + list(r["desc"])
            ps = ps + [r["final"]] * (P - len(ps))
            cp[j] = torch.as_tensor(ps)
            cpos_of[r["key"]] = 1 + len(r["desc"])
        return RO_LAYERS, cp.to(dev)

    obs_store: list = []

    def clean_edit_coords(rows_, b, step):
        if step != 0:
            return []
        eds, store = coord_observers(rows_, b.ids.shape[1])
        obs_store.append((rows_, store))
        return eds

    def keep_coords():
        while obs_store:
            rows_, store = obs_store.pop()
            for j, r in enumerate(rows_):
                CC[r["key"]] = store[:, j, : len(r["ids"])].clone()

    # PROD: one pass per group with captures and coordinate observers, then greedy generation
    prod_clean: dict = {}
    partB_acts: dict = {}
    for g_ in groups(prod_keys):
        o = run_rows(g_, clean_edit_coords, gen={"prod": (PROD_MAX, prod_done)}, step0_hook=capture_prod)
        keep_coords()
        for k_, v in o.items():
            partB_acts[k_] = v.pop("_acts")
            prod_clean[k_] = v

    def ranks_rows(z, idl: list):
        """z [n, V] readout logits (invalid tokens already -inf), idl one id list per row: best rank (1 = top) and summed probability"""
        m = max(1, max(len(x) for x in idl))
        ids = torch.full((len(idl), m), -1, dtype=torch.long, device=z.device)
        for j, x in enumerate(idl):
            if x:
                ids[j, : len(x)] = torch.as_tensor(x, device=z.device)
        ok = ids >= 0
        zt = z.gather(1, ids.clamp_min(0)).masked_fill(~ok, float("-inf"))
        best = zt.max(-1).values
        rk = (z > best[:, None]).sum(-1) + 1
        lse = torch.logsumexp(z, -1)
        pr = (zt - lse[:, None]).exp().masked_fill(~ok, 0.0).sum(-1)
        return rk.tolist(), pr.tolist()

    # rows of the Part B readout: (item, position slot) at every layer; fields B token, B surface, f(B) first tokens, relation, B' token
    slots = []
    for n_ in range(len(cand)):
        info = INFO[n_]
        for q in range(cpos_of[info["rows"]["prod"]]):
            slots.append((n_, q))
    fields = [lambda i_: [INFO[i_]["tB"]], lambda i_: INFO[i_]["B_surf"], lambda i_: INFO[i_]["gfirst"], lambda i_: INFO[i_]["rel_ids"],
              lambda i_: [INFO[i_]["tBp"]]]
    PB = {INFO[n_]["id"]: {"J": {}, "LL": {}, "topJ": {}, "topLL": {}, "n_desc": cpos_of[INFO[n_]["rows"]["prod"]] - 1} for n_ in range(len(cand))}
    for l in RO_LAYERS:
        H = torch.stack([partB_acts[INFO[n_]["rows"]["prod"]][l][q] for n_, q in slots]).float()
        for lens_name in ("J", "LL"):
            res_r = {f_: ([], []) for f_ in range(len(fields))}
            tops = []
            for s0 in range(0, H.shape[0], 256):
                hh = H[s0 : s0 + 256]
                z = (ops.readout(hh, l) if lens_name == "J" else lm.unembed(hh)).float()
                z[:, ~valid] = float("-inf")
                sl = slots[s0 : s0 + 256]
                for f_, fn_ in enumerate(fields):
                    rk, pr = ranks_rows(z, [fn_(n_) for n_, _ in sl])
                    res_r[f_][0].extend(rk)
                    res_r[f_][1].extend(pr)
                tops.extend(z.topk(10, dim=-1).indices.tolist())
                del z
            per_item: dict = {}
            for j, (n_, q) in enumerate(slots):
                per_item.setdefault(n_, []).extend([[int(res_r[f_][0][j]), round(float(res_r[f_][1][j]), 6)] for f_ in range(len(fields))])
                if q == 0:
                    PB[INFO[n_]["id"]]["topJ" if lens_name == "J" else "topLL"][str(l)] = tops[j]
            for n_, v in per_item.items():
                PB[INFO[n_]["id"]][lens_name][str(l)] = v
        del H
    del partB_acts
    result["partB"] = {"layers": RO_LAYERS, "fields": ["B_tok", "B_surf", "fB_first", "relation", "Bp_tok"],
                       "layout": "per layer: positions (final, then desc...) x fields, [rank, prob]", "items": PB}
    result["seconds"]["partB"] = time.time() - t0
    log(f"part B readouts on {len(cand)} PROD prompts ({time.time()-t0:.0f}s)")

    # gate A: B's leading-space token in the J top-50 at the final position at some layer 16-49
    gA = {}
    for n_, info in enumerate(INFO):
        rec = PB[info["id"]]
        rk = [(l, rec["J"][str(l)][0][0]) for l in GATE_LAYERS]
        best = min(rk, key=lambda x: (x[1], x[0]))
        first50 = next((l for l, r_ in rk if r_ <= GATE_RANK), None)
        gA[n_] = {"pass": first50 is not None, "first_layer_top50": first50, "best_layer": best[0], "best_rank": best[1]}

    # clean one-step readouts and NAME generation; coordinates on FC and BR (Part C prompts)
    t0 = time.time()
    fcbr = [INFO[n_]["rows"][k] for n_ in range(len(cand)) for k in ("fc0", "fc1", "br")]
    clean1: dict = {}
    for g_ in groups(fcbr):
        o = run_rows(g_, clean_edit_coords)
        keep_coords()
        clean1.update(o)
    others = [INFO[n_]["rows"][k] for n_ in range(len(cand)) for k in ("kb0", "kb1", "fcd0", "fcd1", "h2b")]
    clean1.update(run_rows(others))
    name_keys = [INFO[n_]["rows"]["br"] for n_ in range(len(cand))]
    kind_name = {k: "name" for k in name_keys}
    name_clean = run_rows(name_keys, gen={"name": (NAME_MAX, name_done)}, kind_of=kind_name)
    result["seconds"]["clean"] = time.time() - t0

    # Part B extra: B's J rank at FC's and BR's final positions (layers 16-59)
    t0 = time.time()
    fin_rank: dict = {}
    for g_ in groups(fcbr):
        rows_ = [ROWS[k] for k in g_]
        b = batch_of([r["ids"] for r in rows_])
        cp = torch.as_tensor([[r["final"]] for r in rows_], device=dev)
        ro = lm.run(b, capture=RO_LAYERS, capture_pos=cp)
        for l in RO_LAYERS:
            z = ops.readout(ro.acts[l][:, 0].float(), l).float()
            z[:, ~valid] = float("-inf")
            tb = torch.as_tensor([INFO[r["item"]]["tB"] for r in rows_], device=dev)
            rk = ((z > z.gather(1, tb[:, None])).sum(-1) + 1).tolist()
            for j, r in enumerate(rows_):
                fin_rank.setdefault(r["key"], {})[str(l)] = int(rk[j])
            del z
        del b, ro
    result["seconds"]["partB_fcbr"] = time.time() - t0

    def lo_choice(z0, z1):
        """log-odds favoring f(B') averaged over the orders (order 0: A = f(B); order 1: A = f(B'))"""
        return 0.5 * (-z0 + z1)

    kept, gate_rows = [], {}
    for n_, info in enumerate(INFO):
        R_ = info["rows"]
        z0, z1 = clean1[R_["fc0"]]["z"], clean1[R_["fc1"]]["z"]
        k0, k1 = clean1[R_["kb0"]]["z"], clean1[R_["kb1"]]["z"]
        code = code_prod(R20, prod_clean[R_["prod"]]["text"], info["sets"])
        g = {"A_top50": gA[n_]["pass"], "fc_fB_both": bool(z0 > 0 and z1 < 0), "prod_fB": code == "fB", "kb_fBp_both": bool(k0 < 0 and k1 > 0)}
        nm = R16.score_answer(name_clean[R_["br"]]["text"], cand[n_]["bridge"], cand[n_]["bridge_accept"], "twohop")
        gate_rows[info["id"]] = {**g, **gA[n_], "fc_z": [z0, z1], "kb_z": [k0, k1], "prod_text": prod_clean[R_["prod"]]["text"], "prod_code": code,
                                 "name_text": name_clean[R_["br"]]["text"], "name_lenient": nm["lenient"], "br_lo": clean1[R_["br"]]["lo"],
                                 "fcd_z": [clean1[R_["fcd0"]]["z"], clean1[R_["fcd1"]]["z"]], "h2b_lo": clean1[R_["h2b"]]["lo"],
                                 "fc_final_rankB": fin_rank[R_["fc0"]], "br_final_rankB": fin_rank[R_["br"]]}
        if all(g.values()) or not gate_on:
            kept.append(n_)
    result["gate"] = {"rows": gate_rows, "counts": {k: int(sum(gate_rows[INFO[n_]["id"]][k] for n_ in range(len(cand))))
                                                   for k in ("A_top50", "fc_fB_both", "prod_fB", "kb_fBp_both")}, "n_cand": len(cand),
                      "n_kept": len(kept), "gate_on": gate_on}
    if cfg.get("max_items") and len(kept) > int(cfg["max_items"]):
        multi_b = {cand[n_]["bridge"] for n_ in kept if sum(cand[m]["bridge"] == cand[n_]["bridge"] for m in kept) >= 2}
        pri = sorted(kept, key=lambda n_: (cand[n_]["bridge"] not in multi_b, n_))
        kept = sorted(pri[: int(cfg["max_items"])])
        result["gate"]["capped_to"] = len(kept)
    result["kept"] = [cand[n_]["id"] for n_ in kept]
    by_b: dict = {}
    for n_ in kept:
        by_b.setdefault(cand[n_]["bridge"], []).append(cand[n_]["id"])
    result["gate"]["kept_bridges"] = len(by_b)
    result["gate"]["multi"] = {b: v for b, v in by_b.items() if len(v) >= 2}
    log(f"gate: kept {len(kept)} of {len(cand)} ({result['gate']['counts']}); {len(by_b)} bridges, "
        f"{len(result['gate']['multi'])} with 2+ relations ({sum(len(v) for v in result['gate']['multi'].values())} items)")
    save()
    if not kept:
        result["done"] = True
        log("no item kept; stopping")
        save()
        return json.loads(json.dumps(result, default=str))

    # ---------------------------------------------------------------- variant sets (Run 16's rule) for Part B categories; Part D clusters
    t0 = time.time()

    def cos_rows(l: int, cids: list):
        """cosine of every valid token's J atom with each canonical token's J atom at layer l -> [n, V] (Run 16's arithmetic)"""
        norms = ops.atom_norms(l)
        Jl = ops.J(l)
        ct = torch.as_tensor(cids, device=dev)
        Ac = (ops.W[ct].float() * ops.g) @ Jl
        Y = (Ac @ Jl.T) / norms[ct][:, None]
        cos = torch.empty(len(cids), ops.V, device=dev, dtype=torch.float32)
        for s in range(0, ops.V, 16384):
            Wv = ops.W[s : s + 16384].float() * ops.g
            cos[:, s : s + 16384] = (Y @ Wv.T) / norms[s : s + 16384][None, :]
            del Wv
        cos[:, ~valid] = float("-inf")
        sc_ = cos[torch.arange(len(cids), device=dev), ct]
        if float((sc_ - 1).abs().max()) > 1e-3:
            raise RuntimeError(f"self cosine check failed at layer {l}: {float((sc_ - 1).abs().max())}")
        del Y, Ac
        return cos

    canon_v = sorted({INFO[n_]["tB"] for n_ in kept} | {INFO[n_]["tid"] for n_ in kept})
    cnt = {c: {} for c in canon_v}
    MAJ = len(LATE) // 2 + 1
    for l in LATE:
        cos = cos_rows(l, canon_v)
        hit = cos >= TAU
        nz = hit.nonzero(as_tuple=False).tolist()
        vals = cos[hit].tolist()
        for (j, v), cv in zip(nz, vals):
            e = cnt[canon_v[j]].setdefault(int(v), [0, 0.0])
            e[0] += 1
            e[1] += cv
        del cos, hit
    VAR = {}
    for n_ in kept:
        info = INFO[n_]
        for kind, c, surf in (("B", info["tB"], info["B_surf"]), ("fB", info["tid"], info["g_surf"])):
            wh = sorted(set(surf) | {c})
            extra = sorted([v for v, e in cnt[c].items() if e[0] >= MAJ and v not in set(wh)], key=lambda v: (-cnt[c][v][0], -cnt[c][v][1]))
            VAR[(kind, n_)] = wh + extra[: max(0, VAR_CAP - len(wh))]
    result["partB"]["variants"] = {f"{k}|{cand[n_]['id']}": v for (k, n_), v in VAR.items()}
    ids_seen = {int(t_) for rec in PB.values() for key in ("topJ", "topLL") for v in rec[key].values() for t_ in v} | {t_ for v in VAR.values() for t_ in v}
    result["partB"]["strings"] = {str(t_): tok.decode([t_]) for t_ in sorted(ids_seen)}
    # Part D clusters per layer: bridge (minus f(B) forms and f(B)'s cluster) and control concept (minus the bridge cluster too)
    CL = {}
    clu_stats = {"bridge_size": [], "ctrl_size": [], "bridge_minus_gold": [], "ctrl_has_B": 0}
    dl = sorted({l for v in BANDS_D.values() for l in v})
    canon_d = sorted({INFO[n_]["tB"] for n_ in kept} | {INFO[n_]["tCtrl"] for n_ in kept} | {INFO[n_]["tid"] for n_ in kept})
    cpos_d = {c: j for j, c in enumerate(canon_d)}
    for l in dl:
        cos = cos_rows(l, canon_d)
        for n_ in kept:
            info = INFO[n_]
            gold_clu = set((cos[cpos_d[info["tid"]]] >= TAU).nonzero(as_tuple=False)[:, 0].tolist()) | set(info["g_surf"]) | {info["tid"]}

            def clu(c, surf, minus, row):
                idx = (row >= TAU).nonzero(as_tuple=False)[:, 0]
                order = idx[row[idx].argsort(descending=True)].tolist()
                base = [t for t in sorted(set(surf) | {c}) if t not in minus]
                extra = [t for t in order if t not in set(base) and t not in minus]
                return base + extra[: max(0, VAR_CAP - len(base))]

            sb = clu(info["tB"], info["B_surf"], gold_clu, cos[cpos_d[info["tB"]]])
            sc = clu(info["tCtrl"], info["C_surf"], gold_clu | set(sb), cos[cpos_d[info["tCtrl"]]])
            CL[(n_, l)] = (sb, sc)
            if l == dl[0]:
                clu_stats["bridge_size"].append(len(sb))
                clu_stats["ctrl_size"].append(len(sc))
                full_b = set((cos[cpos_d[info["tB"]]] >= TAU).nonzero(as_tuple=False)[:, 0].tolist())
                clu_stats["bridge_minus_gold"].append(len(full_b & gold_clu))
        del cos
    result["partD"]["clusters"] = {"layer": dl[0], "bridge_size_median": float(np.median(clu_stats["bridge_size"])),
                                   "ctrl_size_median": float(np.median(clu_stats["ctrl_size"])),
                                   "bridge_tokens_dropped_as_gold_median": float(np.median(clu_stats["bridge_minus_gold"])),
                                   "examples": {cand[n_]["id"]: {"bridge": [tok.decode([t]) for t in CL[(n_, dl[0])][0][:16]],
                                                                 "ctrl": [tok.decode([t]) for t in CL[(n_, dl[0])][1][:16]]} for n_ in kept[:6]}}
    result["seconds"]["variants_clusters"] = time.time() - t0
    log(f"variant sets and Part D clusters ({time.time()-t0:.0f}s): bridge cluster median {result['partD']['clusters']['bridge_size_median']}, "
        f"control {result['partD']['clusters']['ctrl_size_median']}; e.g. {list(result['partD']['clusters']['examples'].items())[:2]}")
    save()

    # ---------------------------------------------------------------- equivalence checks (one small batch)
    t0 = time.time()
    k_chk = [INFO[n_]["rows"]["fc0"] for n_ in kept[:8]]
    rows_c = [ROWS[k] for k in k_chk]
    b = batch_of([r["ids"] for r in rows_c])
    l_c = 30
    h_c = lm.run(b, capture=[l_c]).acts[l_c].float()
    iB = torch.as_tensor([UPOS[INFO[r["item"]]["tB"]] for r in rows_c], device=dev)
    iP = torch.as_tensor([UPOS[INFO[r["item"]]["tBp"]] for r in rows_c], device=dev)
    A_c = torch.stack([ATOM[l_c][iB], ATOM[l_c][iP]], 1)
    P_c = ls_rows(A_c)
    mine = torch.einsum("rkd,rtd->rtk", P_c, h_c)
    ref = torch.stack([interv.atom_coords(A_c[j], h_c[j]) for j in range(len(rows_c))])
    result["checks"]["coords_vs_interv"] = float((mine - ref).abs().max() / ref.abs().max().clamp_min(1e-9))
    # clamp to perturbed coordinates (the Part C clamp's arithmetic) vs interv.atom_clamp row by row
    tgt = mine + 0.5
    mk_ = posmask(rows_c, [list(range(len(r["ids"]))) for r in rows_c], h_c.shape[1])
    ref_c = torch.stack([interv.atom_clamp(A_c[j], tgt[j : j + 1])(h_c[j : j + 1].clone())[0] for j in range(len(rows_c))])
    mine_c = clamp_core(h_c.clone(), A_c, P_c, tgt, mk_)
    real = b.attn.bool()
    result["checks"]["clamp_vs_interv"] = float(((mine_c - ref_c)[real]).abs().max() / ref_c[real].abs().max())
    for nm_, v_ in (("coords_vs_interv", result["checks"]["coords_vs_interv"]), ("clamp_vs_interv", result["checks"]["clamp_vs_interv"])):
        if v_ > 1e-3:
            raise RuntimeError(f"{nm_} check failed: {v_}")
    # ll_atoms vs the shared operator's definition (unit g * W_U rows)
    llr = (ops.W[uid_t[:4]].float() * ops.g)
    llr = llr / llr.norm(dim=-1, keepdim=True)
    result["checks"]["ll_atoms"] = float((llr - LLA[:4]).abs().max())
    del h_c, b
    result["seconds"]["checks"] = time.time() - t0
    log(f"checks: coords vs interv {result['checks']['coords_vs_interv']:.2e}, clamp vs interv.atom_clamp {result['checks']['clamp_vs_interv']:.2e}, "
        f"ll atoms {result['checks']['ll_atoms']:.2e}; cos(u_B, u_B') median/max by layer {result['checks']['cos_uB_uBp']}")

    # ---------------------------------------------------------------- Part C edits
    def row_tensors(rows_):
        idx = {k: torch.as_tensor([UPOS[INFO[r["item"]][k]] for r in rows_], device=dev) for k in ("tB", "tBp", "tC", "tCp")}
        idx["item"] = [r["item"] for r in rows_]
        idx["vB"] = torch.as_tensor([INFO[r["item"]]["tB"] for r in rows_], device=dev)
        idx["vBp"] = torch.as_tensor([INFO[r["item"]]["tBp"] for r in rows_], device=dev)
        return idx

    def swap_fn(l: int, kind: str, mask, idx, diag=None):
        if kind == "J":
            dX = None
        elif kind == "LL":
            dX = LLA[idx["tBp"]] - LLA[idx["tB"]]
        elif kind == "NB":
            dX = ATOM[l][idx["tCp"]] - ATOM[l][idx["tC"]]
        elif kind == "RND":
            dX = torch.stack([rnd_pair(n_, l)[1] - rnd_pair(n_, l)[0] for n_ in idx["item"]])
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
            d, a = swap_delta(h, ATOM[l][idx["tB"]][r_], ATOM[l][idx["tBp"]][r_], None if dX is None else dX[r_])
            if diag is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                diag["a_over_h"].append(float((a.abs() / hn).mean()))
                diag["d_over_h"].append(float((d.norm(dim=-1) / hn).mean()))
                diag["a_pos"].append(float((a > 0).float().mean()))
                if diag.get("rank_at") is not None:  # J ranks of B and B' at each row's last swapped position, before and after the edit
                    q = torch.as_tensor(diag["rank_at"], device=dev)
                    pm = sel[:, 1] == q[r_]
                    rr = r_[pm]
                    for nm_, hh in (("before", h[pm]), ("after", (h + d)[pm])):
                        z = ops.readout(hh, l).float()
                        z[:, ~valid] = float("-inf")
                        zt = {}
                        for t_nm, tv in (("B", idx["vB"][rr]), ("Bp", idx["vBp"][rr])):
                            zt[t_nm] = z.gather(1, tv[:, None])
                            diag.setdefault(f"{t_nm}_{nm_}", []).extend(((z > zt[t_nm]).sum(-1) + 1).tolist())
                        diag.setdefault(f"lo_{nm_}", []).extend([round(x, 4) for x in (zt["Bp"] - zt["B"])[:, 0].tolist()])
                        del z
                    diag.setdefault("a_at", []).extend([round(x, 4) for x in a[pm].tolist()])
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + d).to(resid.dtype)
            return out_

        return fn

    def clamp_fn(l: int, mask, idx, ccb):
        Tn = mask.shape[1]

        def fn(resid):
            if resid.shape[1] != Tn or not bool(mask.any()):
                return resid
            A = torch.stack([ATOM[l][idx["tB"]], ATOM[l][idx["tBp"]]], 1)
            return clamp_core(resid, A, ls_rows(A), ccb, mask).to(resid.dtype)

        return fn

    def cc_padded(rows_, Tn):
        """clean coordinates of the rows' prompt positions, [R, Tn, n_layers, 2] (zeros beyond each prompt)"""
        out = torch.zeros(len(rows_), Tn, len(ALL_L), 2, dtype=torch.float32, device=dev)
        for j, r in enumerate(rows_):
            n = min(Tn, CC[r["key"]].shape[1])
            out[j, :n] = CC[r["key"]][:, :n].permute(1, 0, 2)
        return out

    def c_edit_builder(cond: dict, diag: dict | None):
        w0 = cond["w0"]
        wl = list(range(w0, w0 + WLEN))

        def build(rows_, b, step):
            Tn = b.ids.shape[1]
            idx = row_tensors(rows_)
            sw = [[r["final"]] if cond["pos"] == "final" else list(r["desc"]) for r in rows_]
            m = posmask(rows_, sw, Tn)
            eds = []
            for l in (wl if cond["kind"] != "NONE" else []):
                dg = None
                if diag is not None and step == 0:
                    dg = diag.setdefault(l, {"a_over_h": [], "d_over_h": [], "a_pos": []})
                    dg["rank_at"] = [s_[-1] for s_ in sw] if l == w0 else None
                eds.append((l, swap_fn(l, cond["kind"], m, idx, dg)))
            if cond["clamp"]:
                st = [(r["final"] if cond["pos"] == "final" else r["desc"][0]) for r in rows_]
                mc = posmask(rows_, [list(range(s_, r["final"] + 1)) for s_, r in zip(st, rows_)], Tn)
                ccp = cc_padded(rows_, Tn)
                for l in range(w0 + WLEN, LMAX + 1):
                    eds.append((l, clamp_fn(l, mc, idx, ccp[:, :, ALL_L.index(l)])))
            return eds

        return build

    c_keys = [INFO[n_]["rows"][k] for n_ in kept for k in ("fc0", "fc1", "br", "prod")]

    def summarize_c(o: dict) -> dict:
        per = {}
        for n_ in kept:
            info = INFO[n_]
            R_ = info["rows"]
            z0, z1 = o[R_["fc0"]]["z"], o[R_["fc1"]]["z"]
            pr = o[R_["prod"]]
            per[info["id"]] = {"z": [z0, z1], "lo_fc": round(lo_choice(z0, z1), 4), "ch": [int(z0 < 0), int(z1 > 0)],
                               "mass": [o[R_["fc0"]]["mass"], o[R_["fc1"]]["mass"]], "br_lo": o[R_["br"]]["lo"], "br_top": o[R_["br"]]["top"],
                               "prod_lo": pr["lo"], "prod_text": pr.get("text", ""), "prod_code": code_prod(R20, pr.get("text", ""), info["sets"]),
                               "prod_stop": pr.get("stop")}
        return per

    def run_c(cond_s: str) -> None:
        cond = parse_cond(cond_s)
        t_c = time.time()
        diag: dict = {}
        o = run_rows(c_keys, c_edit_builder(cond, diag), gen={"prod": (PROD_MAX, prod_done)}, deadline=t_hard)
        per = summarize_c(o)
        result["conds"][cond_s] = per
        result["diag"][cond_s] = {str(l): {"a_over_h": round(float(np.mean(v["a_over_h"])), 5) if v.get("a_over_h") else None,
                                           "d_over_h": round(float(np.mean(v["d_over_h"])), 5) if v.get("d_over_h") else None,
                                           "a_pos": round(float(np.mean(v["a_pos"])), 4) if v.get("a_pos") else None,
                                           **{k_: v[k_] for k_ in ("B_before", "Bp_before", "B_after", "Bp_after", "lo_before", "lo_after", "a_at")
                                              if k_ in v}} for l, v in diag.items()}
        if any(p_.get("prod_stop") == "t_hard" for p_ in per.values()):
            result["skipped"].append([cond_s, "prod steps after t_hard"])
        ch = np.mean([x for p_ in per.values() for x in p_["ch"]])
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: P(choose f(B')) {ch:.3f}, mean lo shift {np.mean([p_['lo_fc'] - clean_c[i]['lo_fc'] for i, p_ in per.items()]):+.3f}, "
            f"prod f(B') {np.mean([p_['prod_code'] == 'fBp' for p_ in per.values()]):.3f}, BR B' {np.mean([p_['br_lo'] > 0 for p_ in per.values()]):.3f} "
            f"({time.time()-t_c:.0f}s)")
        save()

    # clean reference in the Part C format (no edits), from the clean passes
    o_clean = {}
    for n_ in kept:
        R_ = INFO[n_]["rows"]
        for k in ("fc0", "fc1", "br"):
            o_clean[R_[k]] = clean1[R_[k]]
        o_clean[R_["prod"]] = prod_clean[R_["prod"]]
    clean_c = summarize_c(o_clean)
    result["conds"]["clean"] = clean_c
    log(f"clean (kept): P(choose f(B')) {np.mean([x for p_ in clean_c.values() for x in p_['ch']]):.3f}, prod f(B) "
        f"{np.mean([p_['prod_code'] == 'fB' for p_ in clean_c.values()]):.3f}, BR B {np.mean([p_['br_lo'] < 0 for p_ in clean_c.values()]):.3f}")
    # clamp identity check: no swap, clamp on from layer 20 at every prompt position from the description on (FC and BR prompts): the
    # outputs should equal the clean pass's up to batch-composition rounding
    t0 = time.time()
    keys_id = [INFO[n_]["rows"][k] for n_ in kept for k in ("fc0", "fc1", "br")]
    o_id = run_rows(keys_id, c_edit_builder({"kind": "NONE", "w0": 16, "pos": "desc", "clamp": True, "name": "NONE"}, None))
    dz = [abs(o_id[k]["z"] - clean1[k]["z"]) for k in keys_id if "z" in o_id[k]]
    dlo = [abs(o_id[k]["lo"] - clean1[k]["lo"]) for k in keys_id if "lo" in o_id[k]]
    flips = sum(int((o_id[k]["z"] > 0) != (clean1[k]["z"] > 0)) for k in keys_id if "z" in o_id[k])
    result["checks"]["clamp_identity"] = {"max_dz": float(max(dz)) if dz else None, "median_dz": float(np.median(dz)) if dz else None,
                                          "max_dlo_br": float(max(dlo)) if dlo else None, "fc_flips": int(flips), "n_fc": len(dz),
                                          "seconds": time.time() - t0}
    log(f"clamp identity check (no swap, clamp 20-{LMAX} from the description on): {result['checks']['clamp_identity']}")
    save()

    # ---------------------------------------------------------------- Part D
    def part_d() -> None:
        t0 = time.time()
        TX = R4.TEXT
        pool_tasks = json.load(open(PATHS["pool"]))["tasks"]
        tcand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
        pick = sorted(np.random.default_rng(TX["seed"]).choice(tcand, min(TX["n"], len(tcand)), replace=False).tolist())
        if smoke:
            pick = pick[: int(cfg.get("text_smoke_n", 12))]
        tt = [pool_tasks[i]["text"] for i in pick]
        tc = [lm.chat(t) for t in tt]
        MU = {}
        for key, texts in (("chat", tc),):  # Run 20's class_means (run20_chatmu._run20's closure, line for line), chat-wrapped texts, folds averaged
            acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in dl}
            cnt_ = torch.zeros(6, dtype=torch.float64, device=dev)
            fold = np.arange(len(texts)) % 2
            for idx_ in token_batches(lm, texts, max_tokens=TX["mt"], max_rows=TX["mr"]):
                bb = lm.encode([texts[i] for i in idx_])
                attn = bb.attn.bool()
                cls = R2._position_classes(attn)
                W = R2._class_onehot(cls, torch.as_tensor(fold[idx_], device=dev))
                cnt_ += W.sum((0, 1)).double()
                lm.run(bb, edits=[(l, R2._class_observer(l, W, acc)) for l in dl])
                del bb
            if bool((cnt_ <= 0).any()):
                raise RuntimeError(f"empty position class: {cnt_.tolist()}")
            m_ = {l: (s / cnt_[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}
            MU[key] = {l: v.mean(0) for l, v in m_.items()}  # [3, D]: first, middle, last
        result["partD"]["means"] = {"n_texts": len(pick), "recipe": "Run 20's class_means (run20_chatmu.py): Run 4's 300 texts wrapped as chat "
                                    "turns (lm.chat), class means of the first, middle and last real token, folds averaged; the chat means are used "
                                    "for every Part D prompt (raw clozes included), as the coordinator asked", "mu": "chat"}
        log(f"Part D means ({time.time()-t0:.0f}s)")
        d_keys = [INFO[n_]["rows"][k] for n_ in kept for k in ("fcd0", "fcd1", "h2b")]
        nm_keys = [INFO[n_]["rows"]["br"] for n_ in kept]

        def d_builder(mode: str, band: str, stats: dict):
            layers = BANDS_D[band]

            def build(rows_, b, step):
                attn = b.attn.bool()
                return [(l, d_fn(l, mode, rows_, attn, stats)) for l in layers]

            return build

        def d_fn(l, mode, rows_, attn, stats):
            items_u = sorted({r["item"] for r in rows_})
            upos = torch.as_tensor([items_u.index(r["item"]) for r in rows_], device=dev)

            def setA(which):
                """unit J atoms of each item's cluster at this layer, [U, m, D] (zero rows pad), and its ridged Gram matrix"""
                lists = [CL[(n_, l)][which] for n_ in items_u]
                m = max(1, max(len(x) for x in lists))
                ids = torch.zeros(len(items_u), m, dtype=torch.long, device=dev)
                ok = torch.zeros(len(items_u), m, dtype=torch.float32, device=dev)
                for j, x in enumerate(lists):
                    if x:
                        ids[j, : len(x)] = torch.as_tensor(x, device=dev)
                        ok[j, : len(x)] = 1.0
                A = ops.atoms(l, ids.reshape(-1)).reshape(len(items_u), m, -1) * ok[..., None]
                G = A @ A.transpose(1, 2) + 1e-6 * torch.eye(m, device=dev)[None]
                return A, G

            def proj(A, G, x):
                """P_S x per row (Run 16's set_edit arithmetic), S the row's item's cluster"""
                Ar = A[upos]
                c = torch.linalg.solve(G[upos], torch.einsum("bmd,btd->bmt", Ar, x))
                return torch.einsum("bmt,bmd->btd", c, Ar)

            def fn(resid):
                Tn = resid.shape[1]
                if Tn != attn.shape[1]:
                    return resid
                cls = R2._position_classes(attn)
                x = resid.float() - MU["chat"][l].to(dev)[cls.clamp_min(0)]  # [3, D] indexed by the position class -> [R, T, D]
                dB = proj(*setA(0), x)
                if mode == "bclu":
                    d = dB
                else:
                    dC = proj(*setA(1), x)
                    nb, nc = dB.norm(dim=-1, keepdim=True), dC.norm(dim=-1, keepdim=True)
                    stats.setdefault("ratio_nat", []).append(float((nc[attn] / nb[attn].clamp_min(1e-9)).median()))
                    if mode == "cnat":
                        d = dC
                    else:
                        sc = torch.where(nc > 1e-6, nb / nc.clamp_min(1e-6), torch.zeros_like(nc))
                        d = dC * sc
                        stats.setdefault("scale", []).append(sc[attn].flatten().cpu())
                d = d * attn[..., None].float()
                hn = resid.float().norm(dim=-1).clamp_min(1e-9)
                stats.setdefault("rem", []).append(float((d.norm(dim=-1) / hn)[attn].mean()))
                return resid - d.to(resid.dtype)

            return fn

        def summarize_d(o1, on):
            per = {}
            for n_ in kept:
                info = INFO[n_]
                R_ = info["rows"]
                z0, z1 = o1[R_["fcd0"]]["z"], o1[R_["fcd1"]]["z"]
                nm = R16.score_answer(on[R_["br"]].get("text", ""), cand[n_]["bridge"], cand[n_]["bridge_accept"], "twohop")
                per[info["id"]] = {"z": [z0, z1], "margin": round(0.5 * (z0 - z1), 4), "name_text": on[R_["br"]].get("text", ""),
                                   "name": nm["lenient"], "name_lo": on[R_["br"]]["lo"], "h2b_lo": o1[R_["h2b"]]["lo"]}
            return per

        o1c = {k: clean1[k] for k in d_keys}
        onc = {INFO[n_]["rows"]["br"]: name_clean[INFO[n_]["rows"]["br"]] for n_ in kept}
        result["partD"]["clean"] = summarize_d(o1c, onc)
        for band in BANDS_D:
            for mode in DMODES:
                if time.time() - t_start > t_max:
                    result["skipped"].append([f"D|{band}|{mode}", "t_max"])
                    log(f"D {band} {mode} skipped (t_max)")
                    continue
                t1 = time.time()
                st: dict = {}
                o1 = run_rows(d_keys, d_builder(mode, band, st))
                on = run_rows(nm_keys, d_builder(mode, band, {}), gen={"name": (NAME_MAX, name_done)}, kind_of=kind_name, deadline=t_hard)
                per = summarize_d(o1, on)
                sc_all = torch.cat(st["scale"]).numpy() if st.get("scale") else None
                result["partD"][f"{band}|{mode}"] = {"per": per, "removed": float(np.mean(st["rem"])) if st.get("rem") else None,
                                                     "ratio_nat_median": float(np.median(st["ratio_nat"])) if st.get("ratio_nat") else None,
                                                     "scale": [float(np.median(sc_all)), float(np.percentile(sc_all, 90))] if sc_all is not None else None}
                cl_ = result["partD"]["clean"]
                log(f"D {band} {mode}: margin drop {np.mean([cl_[i]['margin'] - p_['margin'] for i, p_ in per.items()]):+.3f}, naming "
                    f"{np.mean([p_['name'] for p_ in per.values()]):.3f} (clean {np.mean([p_['name'] for p_ in cl_.values()]):.3f}), h2b drop "
                    f"{np.mean([cl_[i]['h2b_lo'] - p_['h2b_lo'] for i, p_ in per.items() if p_['h2b_lo'] is not None and cl_[i]['h2b_lo'] is not None]):+.3f}, "
                    f"removed {result['partD'][f'{band}|{mode}']['removed']}"
                    f" ({time.time()-t1:.0f}s)")
                save()
        result["seconds"]["partD"] = time.time() - t0

    # ---------------------------------------------------------------- blocks in order
    for bname, conds in blocks:
        for cond_s in conds:
            if time.time() - t_start > t_max:
                result["skipped"].append([cond_s, "t_max"])
                continue
            try:
                if cond_s == "partD":
                    part_d()
                else:
                    run_c(cond_s)
            except Exception as e:  # noqa: BLE001
                import traceback
                result.setdefault("errors", {})[cond_s] = traceback.format_exc()[-3000:]
                log(f"{cond_s}: ERROR {type(e).__name__}: {str(e)[:300]}")
                save()
        log(f"block {bname} finished")
    if result["skipped"]:
        log(f"skipped {len(result['skipped'])}: first {result['skipped'][:3]}")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 20's image)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP22", "lw600-r22"))
    hf_vol = modal.Volume.from_name("jspace-hf-cache", create_if_missing=True)
    res_vol = modal.Volume.from_name("paperA-results", create_if_missing=True)
    _img = (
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
        .add_local_file(str(WS / POOL_REL), PATHS["pool"])
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "run16_mhanomia.py"), f"{CODE}/run16_mhanomia.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(_HERE.parent / "run20_chatmu.py"), f"{CODE}/run20_chatmu.py")
        .add_local_file(str(WS / ITEMS_REL), PATHS["items"])
    )
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=24 * 60, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2)
    def run22(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run22(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
