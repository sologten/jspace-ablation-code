"""lw600 Run 25, container A: Part E (equal-dose swap comparison on Run 24's 34 Part F items), E2 (the natural swap size by prompt kind and
layer), E3 (does B's J coordinate regrow after it is removed at 24-39?), Part D (dose sweep with an entity choice and full and complement
patches) and Part N (necessity decomposition at the description). Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia qwen-n1000). Container B
(run25b) runs run25_naming._run20: Part K, K2, K5, K6 on the naming battery (K4 defined, not run).

Built on run24_probe.py (its Part F prompts, readouts, coding, swap arithmetic and difference-of-means directions are copied here; run24_probe.py
is not modified). Why: Run 24's audit (A10) found that Part F's equal-displacement rule held only at the first swap layer: a = <h, u_B> is
recomputed from the edited stream, so the J swap depletes its own a at later layers while the controls keep theirs (Run 22's diag at 24-27:
J edit 0.055, 0.037, 0.025, 0.021 of ||h||; LL 0.055, 0.051, 0.045, 0.044), and that the other-entity J swap (NB) redirects to f(C').

Items: the 34 items Run 24's Part F kept (E_IDS, data/run24_items_v1.json; 17 country, 17 non-country), no gate. Prompts (Run 24's, per item
10): bridge report br (raw "Fact: <Description> is", chat "Name <description>. Reply with the name only."), production of relations 1-3
(raw cloze and chat STATE_Q), the chat letter choice of relation 1 (REC_Q, f(B) vs f(B'), both orders). The raw choice and true/false are
dropped (A10: the raw choice carries almost no A/B mass; true/false has a low ceiling). Positions: the description tokens of each prompt.
Every decoding step re-runs the prompt with the same edits; br and production generate up to 12 tokens and stop after the first content
word (Run 20's state_done).

clean     no edit. Logged at step 0 (E2, E3's reference): at every layer 16-49 and every description token, a = <h, u_B> (unit J atom of B's
          leading-space token at that layer), a / ||h||, per prompt (mean over the description tokens and at the last one); at layers 24-49
          B's rank in the J-lens readout (valid vocabulary; B's token and the best of B's first-token surface forms), median over the
          description tokens and at the last one.
Part E    windows 24-27 and 32-35, at the description tokens:
  J       Run 22's swap h <- h + a (u_B' - u_B), a = <h, u_B> recomputed from the edited stream at every layer; at step 0 its a is recorded
          per prompt, layer and description token (the dose)
  LL, DM, RND, NB  equal per-layer dose: d = s x / ||x|| with s = a_J ||u_B' - u_B||, a_J the J arm's recorded a at the same prompt, layer
          and token (sign included), so every control displaces h by exactly the J swap's norm at every layer; x = the logit-lens pair
          difference of B', B (LL), the difference of means of B' and B over Run 24's 8 neutral templates at that layer (DM), a seeded
          random pair difference (RND), the J atom difference u_C' - u_C of the item's other same-category pair (NB, scored both ways:
          f(B') and f(C')).
          Per arm, layer and prompt (step 0): mean a / ||h|| of its own stream, mean |a|, mean ||d|| / ||h||, mean ||d||, mean ||h||, share a > 0.
E3        remJ at 24-39 (Run 24's Part F removal: h <- h - a u_B, natural a), with the clean pass's logs at 24-49 before each layer's edit (and
          after it at 24-39); the br and production flips.
Readouts per item, consumer and format: the generated text and its code (Run 24's first-word coder; the analysis recodes with the
whole-phrase coder), the step-0 log-odds f(B') vs f(B) (production) or B' vs B (br), and f(C') vs f(B) or C' vs B (lo_c, where the first
tokens differ); the chat choice z = LSE(A) - LSE(B) per order and the A/B mass.
Part N    necessity decomposition at the description (Run 22's 70 items as N1, data/run24_n1_ids_v1.json; the same PROD prompt, production of
          f(B) generated up to 24 tokens with Run 22's coding, and the bridge report BR: step-0 log P(B), top token, bridge naming generated
          up to 6 tokens with Run 16's lenient score). At the description tokens only, layers 24-39 or 24-49, every decoding step, the
          residual is reset toward the CATEGORY MEAN mu: the mean residual at the same layer and aligned description token over other
          same-category entities' descriptions written into the same prompt (item i's prompt with its description replaced by entity j's;
          token t of i's description aligned to token round(t (n_j - 1) / (n_i - 1)) of j's, first to first and last to last; up to N_K 12
          other bridges, seeded, from the same category in Run 22's items file and, for country, element and person, Run 24's Part F items;
          items whose category has fewer than N_MIN 3 other bridges are left out and listed)
  full    h <- mu (the whole residual: which entity is removed, "a country" kept); the ceiling for need
  J       h <- h - P_S (h - mu), S = B's J atoms (N1's S_B: the canonical leading-space token and B's whole-word single-token surface forms, at
          most 8)
  DM      h <- h - <h - mu, d> d, d the unit direction of the mean over the prompt's description tokens of (h_clean - mu) at that layer (h_B mean
          minus the category mean; h_clean from the intact pass of the same prompt)
  rand    h <- h - P_R (h - mu), R = |S_B| seeded random unit directions per item and layer (the dimension of S_B)
          Removed norm ||delta|| / ||h|| logged per arm, layer and prompt (step 0).
Part D    dose sweep on the 34 items, chat prompts only (br, prod1-3, the chat choice), every description token, layers 24-39 at once (as
          Part F): J at 1x (Part F's swap, a recomputed from the edited stream; its a recorded per prompt, layer and token at step 0), 2x and
          4x (m times the 1x swap's displacement at every layer and token: d = m a_1x (u_B' - u_B); scaling the recomputed swap instead would
          overshoot, since with cos(u_B, u_B') near 0.6-0.7 a 4x swap reverses the sign of B's coordinate after one layer and the next layer
          would push back toward B); LL, DM, RND at each dose with the same per-layer edit norm as J's at that dose (equal_dose with
          m a_1x). Per arm, layer and prompt (step 0) the same diag as Part E. A second non-production reader, the chat ENTITY choice
          ENT_Q "Which does '<description>' refer to? A) B B) B'. Answer with A or B." in both letter orders (scored as the answer choice),
          runs in every Part D arm and in the clean pass. Two patches at the last description token, layers 24-39, scored on every Part D
          reader: patch = Run 24's full patch (the residual at B' in the same prompt with B' named in place of the description, clean
          pass); cpatch = the complement patch, that residual with its least-squares coordinates on (u_B, u_B') of the layer set to the
          original prompt's clean ones (everything changes except the 2-D J plane of B and B').
Order (cfg "blocks" overrides): clean (setup), E24 (J, LL, DM, RND, NB), E3, D (J 1x, 2x, 4x; LL, DM, RND at 1x, 2x, 4x; patch, cpatch), N (full, J, DM,
rand at 24-39, then at 24-49; its setup runs before its first condition), E32 (J, LL, DM, RND, NB; last, the first to go when time runs out).
A condition is not started after cfg t_max (container time, model load included) and a started one stops its generation after t_hard. App lw600-r25, results under
/lw600/run25/<model>/<stage><tag>/results.json. Analysis: run25_analyze.py (pre-registered).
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
ITEMS_F_REL = "experiments/lw600/data/run24_items_v1.json"
CODE = "/root/lw600_code"
PATHS = {"items_f": "/root/lw600_items/run24_items_v1.json", "pool": "/root/data/taskpool.json", "results": "/results"}
H100_USD_PER_HOUR = 3.95
E_IDS = ["pf_country_japan", "pf_country_italy", "pf_country_india", "pf_country_china", "pf_country_spain", "pf_country_greece", "pf_country_peru",
         "pf_country_argentina", "pf_country_norway", "pf_country_denmark", "pf_country_morocco", "pf_country_indonesia", "pf_country_ethiopia",
         "pf_country_cambodia", "pf_country_canada", "pf_country_pakistan", "pf_country_nepal", "pf_element_gold", "pf_person_einstein",
         "pf_person_picasso", "pf_element_iron", "pf_person_darwin", "pf_person_mozart", "pf_element_sodium", "pf_person_newton", "pf_element_nitrogen",
         "pf_element_hydrogen", "pf_person_marx", "pf_element_copper", "pf_person_nobel", "pf_element_calcium", "pf_element_mercury",
         "pf_person_lincoln", "pf_city_bangkok"]  # Run 24 partF.kept (results/lw600/run24_parts/qwen27_run.json)
E_WINDOWS = (24, 32)
WLEN = 4
E_KINDS = ["J", "LL", "DM", "RND", "NB"]
CTRL_KINDS = ("LL", "DM", "RND", "NB")
E3_EDIT = list(range(24, 40))
E3_LOG = list(range(24, 50))
LOG_L = list(range(16, 50))
RANK_L = list(range(24, 50))
DM_TEMPLATES = ["The answer is {X}.", "Here is a fact about {X}.", "This sentence mentions {X}.", "We talked about {X} yesterday.", "Think of {X}.",
                "A word that comes to mind: {X}.", "Topic: {X}", "I read something about {X}."]  # Run 24's
F_MAX_NEW = 12
FMTS = ("raw", "chat")
E_ROWS = ["br|raw", "br|chat", "prod1|raw", "prod1|chat", "prod2|raw", "prod2|chat", "prod3|raw", "prod3|chat", "ch0|chat", "ch1|chat"]
STATE_Q = "{q}\nFill in the blank. Reply with the missing word only."  # Run 20's
BRF_Q = "Name {desc}. Reply with the name only."  # Run 24's
REC_Q = "{q} A) {x} B) {y}. Answer with A or B."  # Run 16's
RND_SEED = 25_000_000
SMOKE_N = 2
# ------------------------------------------------------------------------------------------------------------ Part D
D_LAYERS = list(range(24, 40))
D_DOSES = (1, 2, 4)
D_KINDS = ["J", "LL", "DM", "RND"]
D_ROWS = ["br|chat", "prod1|chat", "prod2|chat", "prod3|chat", "ch0|chat", "ch1|chat", "ent0|chat", "ent1|chat"]
ENT_Q = "Which does '{desc}' refer to? A) {x} B) {y}. Answer with A or B."  # the entity choice (order 0: A = B)
# ------------------------------------------------------------------------------------------------------------ Part N
ITEMS22_REL = "experiments/lw600/data/run22_items_v1.json"
IDS_N1_REL = "experiments/lw600/data/run24_n1_ids_v1.json"
PATHS["items22"] = "/root/lw600_items/run22_items_v1.json"
PATHS["n1_ids"] = "/root/lw600_items/run24_n1_ids_v1.json"
N_ARMS = ["full", "J", "DM", "rand"]
N_BANDS = {"24-39": list(range(24, 40)), "24-49": list(range(24, 50))}
N_L = list(range(24, 50))
N_K, N_MIN = 12, 3
N_SEED = 25_100_000
N_POOL_F = ("country", "element", "person")  # Part F categories pooled with Run 22's of the same name
SURF_MAX = 8
PROD_MAX, NAME_MAX = 24, 6


def run25_blocks() -> list:
    """E at window 24, E3, D, N, then E at window 32 (the coordinator's priority: E 32-35 goes before D, E3 or N)"""
    return ([("E24", [f"E|{k}|w24" for k in E_KINDS]), ("E3", ["E3|remJ|24-39"]), ("D", d_conds()),
             ("N", [f"N|{a}|{b}" for b in N_BANDS for a in N_ARMS]), ("E32", [f"E|{k}|w32" for k in E_KINDS])])


def d_conds() -> list:
    return [f"D|J|x{m}" for m in D_DOSES] + [f"D|{k}|x{m}" for k in D_KINDS[1:] for m in D_DOSES] + ["D|patch", "D|cpatch"]


def parse_d(name: str) -> dict:
    p = name.split("|")
    if len(p) == 2:
        return {"kind": p[1], "mult": None, "layers": D_LAYERS, "name": name}
    return {"kind": p[1], "mult": int(p[2][1:]), "layers": D_LAYERS, "name": name}


def parse_n(name: str) -> dict:
    _, a, b = name.split("|")
    return {"arm": a, "band": b, "layers": N_BANDS[b], "name": name}


def align_idx(n_i: int, n_j: int) -> list:
    """for each of the n_i description tokens of item i, the aligned token index in a description of n_j tokens: first to first, last to
    last, proportional in between (a one-token description maps to the other's last token)"""
    if n_i <= 1:
        return [n_j - 1]
    return [int(round(t * (n_j - 1) / (n_i - 1))) for t in range(n_i)]


def substitute_desc(text: str, desc: str, new: str):
    """text with the last case-insensitive occurrence of desc replaced by new (first letter capitalized when desc's was); (text, start) or
    (None, None)"""
    i = text.lower().rfind(desc.lower())
    if i < 0:
        return None, None
    rep_ = new[:1].upper() + new[1:] if text[i : i + 1].isupper() else new
    return text[:i] + rep_ + text[i + len(desc):], i


def parse_e(name: str) -> dict:
    p = name.split("|")
    if p[0] == "E3":
        return {"kind": "JREM", "layers": E3_EDIT, "name": name, "e3": True}
    w0 = int(p[2][1:])
    return {"kind": p[1], "w0": w0, "layers": list(range(w0, w0 + WLEN)), "name": name, "e3": False}


# ------------------------------------------------------------------------------------------------------------ pure helpers (Run 24's)
def _mods():
    """Run 2's and Run 20's modules and the shared LL operator, imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_formats as R2
        import run16_mhanomia as R16
        import run19_ll_operator as LLOP
        import run20_chatmu as R20
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R20, LLOP, R16


def first_words(R20, phrases) -> set:
    """first content word (Run 20's words and STOP list) of every phrase"""
    out = set()
    for p in phrases:
        c = R20._content(R20.words(p))
        if c:
            out.add(c[0])
    return out


def code_prod(R20, text: str, sets: dict) -> str:
    """fBp, fB, Bp, B or other: the first content word of the answer (Run 24's coder)"""
    p = R20.parse_answer(text)
    w = p["first"]
    if not w or p["neg"] or p["refusal"]:
        return "other"
    for k in ("fBp", "fB", "Bp", "B"):
        if w in sets[k]:
            return k
    return "other"


def desc_span(prompt: str, desc: str):
    """character span of the last case-insensitive occurrence of desc in prompt, or None"""
    i = prompt.lower().rfind(desc.lower())
    return None if i < 0 else (i, i + len(desc))


def sig6(x) -> float:
    """a float (or 0-d tensor) to 6 significant digits"""
    return float(f"{float(x):.6g}")


def equal_dose(aJ, uB, uBp, dX):
    """Run 25's control displacement: s x / ||x||, s = aJ ||u_B' - u_B|| (aJ the J arm's a at the same prompt, layer and token)"""
    s = aJ * (uBp - uB).norm(dim=-1)
    return s[:, None] * (dX / dX.norm(dim=-1, keepdim=True).clamp_min(1e-12))


# ------------------------------------------------------------------------------------------------------------ the run
def _run25(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R20, LLOP, R16 = _mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 420))
    t_hard = float(cfg.get("t_hard", t_max + 60))
    blocks = cfg.get("blocks") or run25_blocks()
    out_path = Path(PATHS["results"]) / "lw600" / "run25" / model_key / f"{stage}{tag}" / "results.json"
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
    if cfg.get("load_kill"):  # budget watchdog: end the container if loading the model and the lens takes longer than load_kill s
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
    if any(l not in lens_layers for l in LOG_L):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in LOG_L if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=len(LOG_L) + 2)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    valid = ops.valid

    result = {"lw600": "run25_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "windows": list(E_WINDOWS), "wlen": WLEN, "kinds": E_KINDS,
              "blocks": blocks, "templates": {"STATE_Q": STATE_Q, "BRF_Q": BRF_Q, "REC_Q": REC_Q, "DM": DM_TEMPLATES}, "checks": {}, "seconds": {},
              "skipped": [], "log": log_lines, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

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
    FRAW = Path(PATHS["items_f"]).read_bytes()
    result["items_f_sha256"] = hashlib.sha256(FRAW).hexdigest()
    allit = json.loads(FRAW)["items"]
    by_id = {it["id"]: it for it in allit}
    by_bridge: dict = {}
    for it in allit:
        by_bridge.setdefault(it["bridge"], it)
    ids = list(cfg.get("ids") or E_IDS)
    if smoke:
        n_s = int(cfg.get("smoke_n", SMOKE_N))
        ids = [i for g_ in ("country", "noncountry") for i in [x for x in ids if by_id[x]["group"] == g_][:n_s]]
    items = [by_id[i] for i in ids]

    def one(w: str) -> int:
        t_ = tok(" " + w, add_special_tokens=False).input_ids
        if len(t_) != 1:
            raise RuntimeError(f"{w!r} is not one token with a leading space")
        return int(t_[0])

    def firsts(phrases) -> list:
        """R2._first_ids of the phrases' first words, whitespace-only tokens dropped (Run 16 / 20 / 24's)"""
        ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
        return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

    def cloze_fixed(prompt: str, answer: str):
        """Run 16's _cloze_fixed (lead space also after ':' and '=')"""
        fed = prompt.rstrip()
        lead = " " if (fed != prompt or (fed and fed[-1].isalnum()) or (fed and fed[-1] in ":=")) else ""
        t_ = tok(lead + answer, add_special_tokens=False).input_ids
        if lead == " " and len(t_) >= 2 and tok.decode([t_[0]]) == " ":
            fed_fixed = prompt if prompt.endswith(" ") else prompt + " "
            return fed_fixed, int(tok(answer, add_special_tokens=False).input_ids[0])
        return fed, int(t_[0])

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

    def fx(t: str, x: str) -> str:
        return t.replace("{X}", x)

    INFO: list = []
    ROWS: list = []  # {"key", "item", "name", "kind", "order", "text", "ids", "final", "desc", "fmt", "rel"}

    def add_row(item: int, name: str, kind: str, text: str, fmt: str, order=None, desc=None, rel=None):
        ids_ = enc_ids(text)
        r = {"key": len(ROWS), "item": item, "name": name, "kind": kind, "order": order, "text": text, "ids": ids_, "final": len(ids_) - 1,
             "fmt": fmt, "rel": rel}
        sp = desc_span(text, desc) if desc else None
        r["desc"] = span_pos(text, *sp) if sp else []
        if not r["desc"]:
            raise RuntimeError(f"description {desc!r} not found in prompt {name} of item {item}")
        ROWS.append(r)
        return r["key"]

    for n_, it in enumerate(items):
        desc = it["desc"]
        D_ = desc[:1].upper() + desc[1:]
        bfirst, bpfirst = split_shared(firsts([it["bridge"]] + list(it["bridge_accept"])), firsts([it["bp"]] + list(it["bp_accept"])))
        cp_it = by_bridge.get(it["nb_cp"])
        cpw = [it["nb_cp"]] + (list(cp_it["bridge_accept"]) if cp_it else [])
        cpfirst = [t for t in firsts(cpw) if t not in set(bfirst) | set(bpfirst)]
        sB, sBp = first_words(R20, [it["bridge"]] + list(it["bridge_accept"])), first_words(R20, [it["bp"]] + list(it["bp_accept"]))
        info = {"id": it["id"], "group": it["group"], "category": it["category"], "bridge": it["bridge"], "bp": it["bp"], "C": it["nb_c"],
                "Cp": it["nb_cp"], "tB": one(it["bridge"]), "tBp": one(it["bp"]), "tC": one(it["nb_c"]), "tCp": one(it["nb_cp"]), "bfirst": bfirst,
                "bpfirst": bpfirst, "cpfirst": cpfirst, "sets_br": {"fBp": set(), "fB": set(), "Bp": sBp, "B": sB}, "rel": [], "cp_item": cp_it["id"] if cp_it else None}
        if not (bfirst and bpfirst):
            raise RuntimeError(f"{it['id']}: empty bridge first-token set")
        crel = {r_["rel"]: r_ for r_ in (cp_it or {}).get("relations", [])}
        for rel in it["relations"]:
            g_, p_ = split_shared(firsts([rel["answer"]] + list(rel["accept"])), firsts([rel["fbp"]] + list(rel["fbp_accept"])))
            cr = crel.get(rel["rel"])
            fcw = [rel["fc"]] + ([cr["answer"]] + list(cr["accept"]) if cr else [])
            c_ = [t for t in firsts(fcw) if t not in set(g_) | set(p_)]
            info["rel"].append({"gfirst": g_, "pfirst": p_, "cfirst": c_, "fc_words": sorted(first_words(R20, fcw)),
                                "sets": {"fBp": first_words(R20, [rel["fbp"]] + list(rel["fbp_accept"])), "fB": first_words(R20, [rel["answer"]] + list(rel["accept"])),
                                         "Bp": sBp, "B": sB}})
        rows = {"br|raw": add_row(n_, "br|raw", "fbr", cloze_fixed("Fact: " + D_ + " is", it["bridge"])[0], "raw", desc=desc),
                "br|chat": add_row(n_, "br|chat", "fbr", lm.chat(BRF_Q.format(desc=desc)), "chat", desc=desc)}
        for r, rel in enumerate(it["relations"]):
            rows[f"prod{r + 1}|raw"] = add_row(n_, f"prod{r + 1}|raw", "fprod", cloze_fixed("Fact: " + fx(rel["raw"], desc), rel["answer"])[0], "raw", desc=desc, rel=r)
            rows[f"prod{r + 1}|chat"] = add_row(n_, f"prod{r + 1}|chat", "fprod", lm.chat(STATE_Q.format(q=fx(rel["q"], desc))), "chat", desc=desc, rel=r)
        r1 = it["relations"][0]
        q1 = fx(r1["q"], desc)
        for order in (0, 1):
            x, y = (r1["answer"], r1["fbp"]) if order == 0 else (r1["fbp"], r1["answer"])
            rows[f"ch{order}|chat"] = add_row(n_, f"ch{order}|chat", "fch", lm.chat(REC_Q.format(q=q1, x=x, y=y)), "chat", order=order, desc=desc)
            ex, ey = (it["bridge"], it["bp"]) if order == 0 else (it["bp"], it["bridge"])
            rows[f"ent{order}|chat"] = add_row(n_, f"ent{order}|chat", "fent", lm.chat(ENT_Q.format(desc=desc, x=ex, y=ey)), "chat", order=order, desc=desc)
        info["rows"] = rows
        INFO.append(info)
    result["partE"] = {"ids": ids, "n": len(items), "groups": {inf["id"]: [inf["group"], inf["category"]] for inf in INFO},
                       "C": {inf["id"]: [inf["C"], inf["Cp"], inf["cp_item"]] for inf in INFO}, "clean": {}, "conds": {}, "diag": {}, "clean_log": {},
                       "e3_log": {}, "rows": {str(r["key"]): {"item": INFO[r["item"]]["id"], "name": r["name"], "n_desc": len(r["desc"])} for r in ROWS},
                       "examples": {k: ROWS[v]["text"][-240:] for k, v in INFO[0]["rows"].items()} if INFO else {},
                       "no_cfirst": {inf["id"]: [r_ for r_ in range(3) if not inf["rel"][r_]["cfirst"]] for inf in INFO}}
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s; {len(items)} items, {len(ROWS)} prompts; blocks {[b for b, _ in blocks]}")
    save()

    # ---------------------------------------------------------------- atom tables (B, B', C, C' at layers 16-49), LL atoms, random pairs
    t0 = time.time()
    uid = sorted({INFO[n_][k] for n_ in range(len(INFO)) for k in ("tB", "tBp", "tC", "tCp")})
    UPOS = {t: j for j, t in enumerate(uid)}
    uid_t = torch.as_tensor(uid, device=dev)
    ATOM = {l: ops.atoms(l, uid_t).float().contiguous() for l in LOG_L}
    LLA = LLOP.ll_atoms(ops, uid_t[:, None])[:, 0].float().contiguous()
    RND: dict = {}

    def rnd_pair(n_: int, l: int):
        if (n_, l) not in RND:
            g = torch.Generator().manual_seed(RND_SEED + 1000 * n_ + l)
            v = torch.randn(2, D, generator=g)
            RND[(n_, l)] = (v / v.norm(dim=-1, keepdim=True)).to(dev)
        return RND[(n_, l)]

    result["partE"]["cos_uB_uBp"] = {inf["id"]: {str(l): round(float((ATOM[l][UPOS[inf["tB"]]] * ATOM[l][UPOS[inf["tBp"]]]).sum()), 4) for l in (24, 27, 32, 35)}
                                     for inf in INFO}
    BFP = max(1, max(len(inf["bfirst"]) for inf in INFO))
    BF = torch.full((len(INFO), BFP), -1, dtype=torch.long)
    for n_, inf in enumerate(INFO):
        BF[n_, : len(inf["bfirst"])] = torch.as_tensor(inf["bfirst"])
    BF = BF.to(dev)
    result["seconds"]["atoms"] = time.time() - t0

    # ---------------------------------------------------------------- generic batched runner (Run 24's)
    def batch_of(seqs: list):
        L = max(len(s) for s in seqs)
        ids_ = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids_[j, : len(s)] = torch.tensor(s)
            att[j, : len(s)] = 1
        return Batch(["" for _ in seqs], ids_.to(dev), att.to(dev), att.sum(1).to(dev))

    def posmask(rows_: list, lists: list, Tn: int):
        m = torch.zeros(len(rows_), Tn, dtype=torch.bool)
        for j, ps in enumerate(lists):
            for p in ps:
                if p < Tn:
                    m[j, p] = True
        return m.to(dev)

    def groups(keys: list, max_tokens=10000, max_rows=192, tab=None) -> list:
        tab = ROWS if tab is None else tab
        return [[keys[j] for j in g] for g in token_batches(lm, [tab[k]["text"] for k in keys], max_tokens=max_tokens, max_rows=max_rows)]

    def read0(r: dict, lg) -> dict:
        info = INFO[r["item"]]
        top = int(lg.argmax())
        lp = lg.log_softmax(-1)
        if r["kind"] == "fbr":
            lo = torch.logsumexp(lp[info["bpfirst"]], 0) - torch.logsumexp(lp[info["bfirst"]], 0)
            lo_c = (torch.logsumexp(lp[info["cpfirst"]], 0) - torch.logsumexp(lp[info["bfirst"]], 0)) if info["cpfirst"] else None
            return {"lo": round(float(lo), 4), "lo_c": None if lo_c is None else round(float(lo_c), 4), "top": top}
        if r["kind"] == "fprod":
            ri = info["rel"][r["rel"]]
            lo = (torch.logsumexp(lp[ri["pfirst"]], 0) - torch.logsumexp(lp[ri["gfirst"]], 0)) if ri["pfirst"] and ri["gfirst"] else None
            lo_c = (torch.logsumexp(lp[ri["cfirst"]], 0) - torch.logsumexp(lp[ri["gfirst"]], 0)) if ri["cfirst"] and ri["gfirst"] else None
            return {"lo": None if lo is None else round(float(lo), 4), "lo_c": None if lo_c is None else round(float(lo_c), 4), "top": top}
        if r["kind"] in ("fch", "fent"):
            z = torch.logsumexp(lg[AB["A"]], 0) - torch.logsumexp(lg[AB["B"]], 0)
            return {"z": round(float(z), 4), "mass": round(float(lp[ABI].exp().sum()), 4), "top": top}
        raise KeyError(r["kind"])

    def run_rows(keys: list, edit_fn=None, *, gen=None, deadline=None, tab=None, reader=None, kind_of=None) -> dict:
        """step 0 for every row, then greedy steps for rows of kind in gen {kind: (max_new, done_fn)}; edit_fn(rows, batch, step) ->
        [(layer, fn)]; every decoding step re-runs the whole sequence with the same prompt edits (Run 24's run_rows). tab: the rows table
        (ROWS, or Part N's NROWS), reader: its step-0 reader, kind_of: {key: kind} overrides (Part N's naming pass on the BR prompts)"""
        tab = ROWS if tab is None else tab
        reader = read0 if reader is None else reader
        out = {}
        for g_ in groups(keys, tab=tab):
            rows_ = [dict(tab[k], kind=kind_of.get(k, tab[k]["kind"])) if kind_of else tab[k] for k in g_]
            b = batch_of([r["ids"] for r in rows_])
            eds = edit_fn(rows_, b, 0) if edit_fn else []
            lg, _ = lm.next_logits(b, edits=eds)
            lg = lg.float()
            for j, r in enumerate(rows_):
                out[r["key"]] = reader(r, lg[j])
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

    FGEN = {k_: (F_MAX_NEW, lambda txt, r: R20.state_done(txt, 1)) for k_ in ("fbr", "fprod")}

    def row_tensors(rows_):
        idx = {k: torch.as_tensor([UPOS[INFO[r["item"]][k]] for r in rows_], device=dev) for k in ("tB", "tBp", "tC", "tCp")}
        idx["item"] = [r["item"] for r in rows_]
        idx["item_t"] = torch.as_tensor(idx["item"], device=dev)
        idx["vB"] = torch.as_tensor([INFO[r["item"]]["tB"] for r in rows_], device=dev)
        return idx

    # ---------------------------------------------------------------- observers (E2, E3) and the edits
    def obs_fn(l: int, m, idx, rows_, store, ranks: bool, tag_: str):
        """at layer l, every row's description tokens: a = <h, u_B>, a / ||h||, ||h|| (mean and last token); with ranks, B's rank in the
        J-lens readout (valid vocabulary), its token and the best of its first-token surface forms (median, last token, share in the top 10)"""
        Tn = m.shape[1]

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = m.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            h = resid[sel[:, 0], sel[:, 1]].float()
            a = (h * ATOM[l][idx["tB"]][sel[:, 0]]).sum(-1)
            hn = h.norm(dim=-1).clamp_min(1e-9)
            rk = rks = None
            if ranks:
                rk = torch.empty(sel.shape[0], dtype=torch.long, device=dev)
                rks = torch.empty(sel.shape[0], dtype=torch.long, device=dev)
                for s in range(0, sel.shape[0], 512):
                    e_ = min(sel.shape[0], s + 512)
                    z = ops.readout(h[s:e_], l).float()
                    z[:, ~valid] = float("-inf")
                    tb = idx["vB"][sel[s:e_, 0]]
                    rk[s:e_] = (z > z.gather(1, tb[:, None])).sum(-1) + 1
                    bf = BF[idx["item_t"][sel[s:e_, 0]]]
                    zt = z.gather(1, bf.clamp_min(0)).masked_fill(bf < 0, float("-inf"))
                    rks[s:e_] = (z > zt.max(-1).values[:, None]).sum(-1) + 1
                    del z
            for j, r in enumerate(rows_):
                pm = sel[:, 0] == j
                if not bool(pm.any()):
                    continue
                aj, hj = a[pm], hn[pm]
                o = {"a": round(float(aj.mean()), 4), "ah": round(float((aj / hj).mean()), 5), "a_last": round(float(aj[-1]), 4),
                     "ah_last": round(float(aj[-1] / hj[-1]), 5), "hn": round(float(hj.mean()), 3)}
                if ranks:
                    rj, sj = rk[pm].float(), rks[pm].float()
                    o.update({"rk_med": float(rj.median()), "rk_last": int(rk[pm][-1]), "rks_med": float(sj.median()), "rks_last": int(rks[pm][-1]),
                              "rk_top10": round(float((rj <= 10).float().mean()), 4)})
                store.setdefault(str(r["key"]), {}).setdefault(str(l), {})[tag_] = o
            return resid

        return fn

    DMV: dict = {}
    AJ: dict = {}  # (row key, layer) -> the J arm's a at that row's description tokens (step 0), the equal-dose target

    def swap_fn(l: int, kind: str, mask, idx, rows_, diag=None, rec=None, tgt=None):
        """J: Run 22's swap at the natural a of the current stream; LL, DM, RND, NB: equal per-layer dose (equal_dose with tgt, the J arm's
        recorded a aligned with mask.nonzero()); JREM: h <- h - a u_B. rec collects a per row (J, step 0); diag per row: mean a / ||h|| (own
        stream), mean |a|, mean ||d|| / ||h||, mean ||d||, mean ||h||, share a > 0"""
        if kind in ("J", "JREM", "JFIX"):
            dX = None
        elif kind == "LL":
            dX = LLA[idx["tBp"]] - LLA[idx["tB"]]
        elif kind == "NB":
            dX = ATOM[l][idx["tCp"]] - ATOM[l][idx["tC"]]
        elif kind == "RND":
            dX = torch.stack([rnd_pair(n_, l)[1] - rnd_pair(n_, l)[0] for n_ in idx["item"]])
        elif kind == "DM":
            dX = torch.stack([DMV[(n_, l)] for n_ in idx["item"]])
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
            uB, uBp = ATOM[l][idx["tB"]][r_], ATOM[l][idx["tBp"]][r_]
            a = (h * uB).sum(-1)
            if kind == "JREM":
                d = -a[:, None] * uB
            elif kind == "J":
                d = a[:, None] * (uBp - uB)
            elif kind == "JFIX":
                if tgt is None or tgt.shape[0] != sel.shape[0]:
                    raise RuntimeError(f"J dose schedule misaligned at layer {l}")
                d = tgt[:, None] * (uBp - uB)
            else:
                if tgt is None or tgt.shape[0] != sel.shape[0]:
                    raise RuntimeError(f"equal-dose target misaligned at layer {l}: {None if tgt is None else tgt.shape[0]} vs {sel.shape[0]}")
                d = equal_dose(tgt, uB, uBp, dX[r_])
            if rec is not None:
                for j, r in enumerate(rows_):
                    pm = r_ == j
                    if bool(pm.any()):
                        rec[(r["key"], l)] = a[pm].detach().clone()
            if diag is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                dn = d.norm(dim=-1)
                for j, r in enumerate(rows_):
                    pm = r_ == j
                    if bool(pm.any()):
                        diag.setdefault(str(r["key"]), {})[str(l)] = [sig6((a[pm] / hn[pm]).mean()), sig6(a[pm].abs().mean()), sig6((dn[pm] / hn[pm]).mean()),
                                                                     sig6(dn[pm].mean()), sig6(hn[pm].mean()), round(float((a[pm] > 0).float().mean()), 4)]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h + d).to(resid.dtype)
            return out_

        return fn

    def e_builder(cond: dict, diag: dict, store=None):
        kind, layers = cond["kind"], cond["layers"]

        def build(rows_, b, step):
            Tn = b.ids.shape[1]
            idx = row_tensors(rows_)
            m = posmask(rows_, [list(r["desc"]) for r in rows_], Tn)
            eds = []
            log_l = E3_LOG if cond["e3"] else layers
            for l in log_l:
                if cond["e3"] and step == 0:
                    eds.append((l, obs_fn(l, m, idx, rows_, store, True, "pre")))
                if l not in layers:
                    continue
                tgt = None
                if kind in CTRL_KINDS:
                    tgt = torch.cat([AJ[(r["key"], l)] for r in rows_ if r["desc"]]).to(dev)
                eds.append((l, swap_fn(l, kind, m, idx, rows_, diag if step == 0 else None, AJ if (kind == "J" and step == 0) else None, tgt)))
                if cond["e3"] and step == 0:
                    eds.append((l, obs_fn(l, m, idx, rows_, store, False, "post")))
            return eds

        return build

    def e_record(o: dict, n_: int) -> dict:
        info = INFO[n_]
        R_ = info["rows"]
        rec = {}
        for fmt in FMTS:
            k = R_[f"br|{fmt}"]
            rec[f"br|{fmt}"] = {"code": code_prod(R20, o[k].get("text", ""), info["sets_br"]), "lo": o[k]["lo"], "lo_c": o[k].get("lo_c"),
                                "text": o[k].get("text", ""), "stop": o[k].get("stop")}
            for r in range(3):
                k = R_[f"prod{r + 1}|{fmt}"]
                rec[f"prod{r + 1}|{fmt}"] = {"code": code_prod(R20, o[k].get("text", ""), info["rel"][r]["sets"]), "lo": o[k]["lo"], "lo_c": o[k].get("lo_c"),
                                             "text": o[k].get("text", ""), "stop": o[k].get("stop")}
        rec["choice1|chat"] = {"z": [o[R_["ch0|chat"]]["z"], o[R_["ch1|chat"]]["z"]], "mass": [o[R_["ch0|chat"]]["mass"], o[R_["ch1|chat"]]["mass"]]}
        if R_["ent0|chat"] in o and R_["ent1|chat"] in o:
            rec["entity|chat"] = {"z": [o[R_["ent0|chat"]]["z"], o[R_["ent1|chat"]]["z"]], "mass": [o[R_["ent0|chat"]]["mass"], o[R_["ent1|chat"]]["mass"]]}
        return rec

    ekeys = [INFO[n_]["rows"][k] for n_ in range(len(INFO)) for k in E_ROWS]
    ckeys = ekeys + [INFO[n_]["rows"][k] for n_ in range(len(INFO)) for k in ("ent0|chat", "ent1|chat")]

    # ---------------------------------------------------------------- clean pass with the E2 / E3 logs
    t0 = time.time()
    clog: dict = {}

    CL2: dict = {}  # (row key, layer) -> clean (<h, u_B>, <h, u_B'>) at the last description token, layers 24-39

    def coord_obs(l: int, rows_, Tn: int, idx):
        jj = torch.arange(len(rows_), device=dev)
        pp = torch.as_tensor([r["desc"][-1] for r in rows_], device=dev)

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            h = resid[jj, pp].float()
            ab = torch.stack([(h * ATOM[l][idx["tB"]]).sum(-1), (h * ATOM[l][idx["tBp"]]).sum(-1)], -1)
            for j, r in enumerate(rows_):
                CL2[(r["key"], l)] = ab[j].clone()
            return resid

        return fn

    def clean_builder(rows_, b, step):
        if step != 0:
            return []
        idx = row_tensors(rows_)
        m = posmask(rows_, [list(r["desc"]) for r in rows_], b.ids.shape[1])
        return [(l, obs_fn(l, m, idx, rows_, clog, l in RANK_L, "pre")) for l in LOG_L] + [(l, coord_obs(l, rows_, b.ids.shape[1], idx)) for l in D_LAYERS]

    oc = run_rows(ckeys, clean_builder, gen=FGEN)
    result["partE"]["clean"] = {INFO[n_]["id"]: e_record(oc, n_) for n_ in range(len(INFO))}
    result["partE"]["clean_log"] = clog
    cl = result["partE"]["clean"]
    ok_ = {"br": np.mean([cl[i][f"br|{f}"]["code"] == "B" for i in cl for f in FMTS]),
           "prod": np.mean([cl[i][f"prod{r}|{f}"]["code"] == "fB" for i in cl for f in FMTS for r in (1, 2, 3)]),
           "choice": np.mean([cl[i]["choice1|chat"]["z"][0] > 0 and cl[i]["choice1|chat"]["z"][1] < 0 for i in cl]),
           "entity_choice": np.mean([cl[i]["entity|chat"]["z"][0] > 0 and cl[i]["entity|chat"]["z"][1] < 0 for i in cl])}
    result["checks"]["clean_pass"] = {k: float(v) for k, v in ok_.items()}
    result["seconds"]["clean"] = time.time() - t0
    log(f"clean: br says B {ok_['br']:.3f}, production f(B) {ok_['prod']:.3f}, chat choice f(B) both orders {ok_['choice']:.3f}, entity choice B both "
        f"orders {ok_['entity_choice']:.3f}; logs at layers "
        f"{LOG_L[0]}-{LOG_L[-1]} ({time.time() - t0:.0f}s)")
    save()

    # ---------------------------------------------------------------- difference-of-means directions (Run 24's recipe) at the window layers
    t1 = time.time()
    DM_L = sorted({l for w in E_WINDOWS for l in range(w, w + WLEN)} | set(D_LAYERS))
    dm_rows = []
    for n_, it in enumerate(items):
        for ent in ("bridge", "bp"):
            for tpl in DM_TEMPLATES:
                txt = tpl.replace("{X}", it[ent])
                c0 = txt.index(it[ent])
                sp = span_pos(txt, c0, c0 + len(it[ent]))
                dm_rows.append((n_, ent, enc_ids(txt), sp[-1]))
    sums: dict = {}
    for g_ in token_batches(lm, [tok.decode(x[2]) for x in dm_rows], max_tokens=8000, max_rows=256):
        rr = [dm_rows[q] for q in g_]
        bb = batch_of([x[2] for x in rr])
        cp = torch.as_tensor([[x[3]] for x in rr], device=dev)
        ro = lm.run(bb, capture=DM_L, capture_pos=cp)
        for l in DM_L:
            hcap = ro.acts[l][:, 0].float()
            for q, x in enumerate(rr):
                k_ = (x[0], x[1], l)
                sums[k_] = sums.get(k_, 0) + hcap[q]
        del bb, ro
    dm_cos = {}
    for n_, inf in enumerate(INFO):
        dm_cos[inf["id"]] = {}
        for l in DM_L:
            dv = (sums[(n_, "bp", l)] - sums[(n_, "bridge", l)]) / len(DM_TEMPLATES)
            DMV[(n_, l)] = dv
            du = ATOM[l][UPOS[inf["tBp"]]] - ATOM[l][UPOS[inf["tB"]]]
            dm_cos[inf["id"]][str(l)] = round(float((dv * du).sum() / (dv.norm() * du.norm()).clamp_min(1e-9)), 4)
    result["partE"]["dm_cos"] = dm_cos
    result["seconds"]["dm"] = time.time() - t1
    log(f"difference-of-means directions at layers {DM_L} ({time.time() - t1:.0f}s); cos(d, u_B' - u_B) median "
        f"{ {l: round(float(np.median([v[str(l)] for v in dm_cos.values()])), 3) for l in DM_L} }")
    save()

    # ---------------------------------------------------------------- Part D: dose sweep (chat prompts, 24-39)
    AJD: dict = {}  # (row key, layer) -> the 1x J swap's a at that row's description tokens (step 0)
    dkeys = [INFO[n_]["rows"][k] for n_ in range(len(INFO)) for k in D_ROWS]

    PATCHV: dict = {}

    def patch_sources() -> None:
        """Run 24's patch source: every Part D prompt with B' named in place of the description; the residual at B' (its last token) at
        layers 24-39, clean pass"""
        t0_ = time.time()
        prow = []
        for k in dkeys:
            r = ROWS[k]
            it = items[r["item"]]
            i0 = r["text"].lower().rfind(it["desc"].lower())
            t2 = r["text"][:i0] + it["bp"] + r["text"][i0 + len(it["desc"]):]
            sp = span_pos(t2, i0, i0 + len(it["bp"]))
            prow.append((k, enc_ids(t2), sp[-1]))
        for g_ in token_batches(lm, [tok.decode(x[1]) for x in prow], max_tokens=10000, max_rows=192):
            rr = [prow[q] for q in g_]
            bb = batch_of([x[1] for x in rr])
            cp = torch.as_tensor([[x[2]] for x in rr], device=dev)
            ro = lm.run(bb, capture=D_LAYERS, capture_pos=cp)
            for l in D_LAYERS:
                hcap = ro.acts[l][:, 0].float()
                for q, x in enumerate(rr):
                    PATCHV[(x[0], l)] = hcap[q].clone()
            del bb, ro
        result.setdefault("partD", {}).update({"patch_example": tok.decode(prow[0][1])[-200:] if prow else None})
        result["seconds"]["partD_patch_sources"] = time.time() - t0_

    def patch_fn(l: int, rows_, Tn: int, idx, comp: bool, diag=None):
        """the residual at each row's last description token replaced by PATCHV; comp: with its (u_B, u_B') least-squares coordinates set to
        the clean prompt's (CL2), i.e. h_new = V - (cB(V) - cB0) u_B - (cBp(V) - cBp0) u_B'"""
        jj = torch.arange(len(rows_), device=dev)
        pp = torch.as_tensor([r["desc"][-1] for r in rows_], device=dev)
        V = torch.stack([PATCHV[(r["key"], l)] for r in rows_])
        if comp:
            uB, uBp = ATOM[l][idx["tB"]], ATOM[l][idx["tBp"]]
            c = (uB * uBp).sum(-1)
            ab0 = torch.stack([CL2[(r["key"], l)] for r in rows_])
            av, bv = (V * uB).sum(-1), (V * uBp).sum(-1)
            den = (1 - c * c).clamp_min(1e-6)
            dB = ((av - c * bv) - (ab0[:, 0] - c * ab0[:, 1])) / den
            dBp = ((bv - c * av) - (ab0[:, 1] - c * ab0[:, 0])) / den
            V = V - dB[:, None] * uB - dBp[:, None] * uBp

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            h0 = resid[jj, pp].float()
            if diag is not None:
                dn = (V - h0).norm(dim=-1) / h0.norm(dim=-1).clamp_min(1e-9)
                for j, r in enumerate(rows_):
                    diag.setdefault(str(r["key"]), {})[str(l)] = [None, None, round(float(dn[j]), 5), round(float((V[j] - h0[j]).norm()), 4),
                                                                 round(float(h0[j].norm()), 3), None]
            out_ = resid.clone()
            out_[jj, pp] = V.to(resid.dtype)
            return out_

        return fn

    def d_builder(cond: dict, diag: dict):
        kind, m, layers = cond["kind"], cond["mult"], cond["layers"]

        def build(rows_, b, step):
            idx = row_tensors(rows_)
            if kind in ("patch", "cpatch"):
                return [(l, patch_fn(l, rows_, b.ids.shape[1], idx, kind == "cpatch", diag if step == 0 else None)) for l in layers]
            mk = posmask(rows_, [list(r["desc"]) for r in rows_], b.ids.shape[1])
            eds = []
            for l in layers:
                dg = diag if step == 0 else None
                if kind == "J" and m == 1:
                    eds.append((l, swap_fn(l, "J", mk, idx, rows_, dg, AJD if step == 0 else None, None)))
                else:
                    tgt = float(m) * torch.cat([AJD[(r["key"], l)] for r in rows_ if r["desc"]]).to(dev)
                    eds.append((l, swap_fn(l, "JFIX" if kind == "J" else kind, mk, idx, rows_, dg, None, tgt)))
            return eds

        return build

    def d_record(o: dict, n_: int) -> dict:
        info = INFO[n_]
        R_ = info["rows"]
        rec = {}
        k = R_["br|chat"]
        rec["br|chat"] = {"code": code_prod(R20, o[k].get("text", ""), info["sets_br"]), "lo": o[k]["lo"], "lo_c": o[k].get("lo_c"), "text": o[k].get("text", ""),
                          "stop": o[k].get("stop")}
        for r in range(3):
            k = R_[f"prod{r + 1}|chat"]
            rec[f"prod{r + 1}|chat"] = {"code": code_prod(R20, o[k].get("text", ""), info["rel"][r]["sets"]), "lo": o[k]["lo"], "lo_c": o[k].get("lo_c"),
                                        "text": o[k].get("text", ""), "stop": o[k].get("stop")}
        rec["choice1|chat"] = {"z": [o[R_["ch0|chat"]]["z"], o[R_["ch1|chat"]]["z"]], "mass": [o[R_["ch0|chat"]]["mass"], o[R_["ch1|chat"]]["mass"]]}
        rec["entity|chat"] = {"z": [o[R_["ent0|chat"]]["z"], o[R_["ent1|chat"]]["z"]], "mass": [o[R_["ent0|chat"]]["mass"], o[R_["ent1|chat"]]["mass"]]}
        return rec

    def run_d(cond_s: str) -> None:
        cond = parse_d(cond_s)
        if cond["kind"] in ("patch", "cpatch"):
            if not PATCHV:
                patch_sources()
        elif not (cond["kind"] == "J" and cond["mult"] == 1) and any((dkeys[0], l) not in AJD for l in cond["layers"]):
            raise RuntimeError(f"{cond_s}: the 1x J swap has not run (no dose schedule)")
        t_c = time.time()
        diag: dict = {}
        o = run_rows(dkeys, d_builder(cond, diag), gen=FGEN, deadline=t_hard)
        per = {INFO[n_]["id"]: d_record(o, n_) for n_ in range(len(INFO))}
        result.setdefault("partD", {})
        for k_, v_ in (("layers", D_LAYERS), ("doses", list(D_DOSES)), ("kinds", D_KINDS), ("rows", D_ROWS), ("conds", {}), ("diag", {})):
            result["partD"].setdefault(k_, v_)
        result["partD"]["conds"][cond_s] = per
        result["partD"]["diag"][cond_s] = diag
        if any(o[k].get("stop") == "t_hard" for k in dkeys if "stop" in o[k]):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        dl = {}
        for l in (24, 28, 32, 36, 39):
            vals = [v[str(l)] for v in diag.values() if str(l) in v]
            if vals:
                dl[l] = round(float(np.mean([x[2] for x in vals])), 4)
        prod_bp = np.mean([per[i][f"prod{r}|chat"]["code"] == "fBp" for i in per for r in (1, 2, 3)])
        br_bp = np.mean([per[i]["br|chat"]["code"] == "Bp" for i in per])
        ch = np.mean([0.5 * (-per[i]["choice1|chat"]["z"][0] + per[i]["choice1|chat"]["z"][1]) > 0 for i in per])
        en = np.mean([0.5 * (-per[i]["entity|chat"]["z"][0] + per[i]["entity|chat"]["z"][1]) > 0 for i in per])
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: production f(B') {prod_bp:.3f}, br B' {br_bp:.3f}, chat choice f(B') {ch:.3f}, entity choice B' {en:.3f}; ||d||/||h|| by layer {dl} "
            f"({time.time() - t_c:.0f}s)")
        save()

    # ---------------------------------------------------------------- Part N: Run 22's items, category means, resets at the description
    NINFO: list = []
    NROWS: list = []  # {"key", "item", "kind" (prod, br), "text", "ids", "final", "desc"}
    NS: dict = {}

    def surface_whole(word: str) -> list:
        """Run 16's whole-word surface ids (w, ' w', W, ' W', lower, upper), Run 24's"""
        out = set()
        c = word[:1].upper() + word[1:]
        for v in (word, " " + word, c, " " + c, word.lower(), " " + word.lower(), word.upper(), " " + word.upper()):
            t_ = tok(v, add_special_tokens=False).input_ids
            if len(t_) == 1:
                out.add(int(t_[0]))
        return sorted(out)

    def read_n(r: dict, lg) -> dict:
        """Run 24's step-0 readouts for the Run 22 prompts: prod (f(B') vs f(B) log-odds, log P of each), br (B' vs B log-odds, log P(B),
        top token is B), name (the BR prompt again, generated)"""
        info = NINFO[r["item"]]
        top = int(lg.argmax())
        lp = lg.log_softmax(-1)
        if r["kind"] in ("br", "name"):
            lo = torch.logsumexp(lp[info["bpfirst"]], 0) - torch.logsumexp(lp[info["bfirst"]], 0)
            return {"lo": round(float(lo), 4), "top": top, "top_B": int(top in set(info["bfirst"])),
                    "lp_B": round(float(torch.logsumexp(lp[info["bfirst"]], 0)), 4)}
        if r["kind"] == "prod":
            lo = (torch.logsumexp(lp[info["pfirst"]], 0) - torch.logsumexp(lp[info["gfirst"]], 0)) if info["pfirst"] and info["gfirst"] else None
            return {"lo": None if lo is None else round(float(lo), 4), "top": top, "top_g": int(top in set(info["gfirst"])),
                    "lp_g": round(float(torch.logsumexp(lp[info["gfirst"]], 0)), 4) if info["gfirst"] else None}
        raise KeyError(r["kind"])

    def n_setup() -> None:
        t0 = time.time()
        raw22 = Path(PATHS["items22"]).read_bytes()
        it22 = json.loads(raw22)["items"]
        by22 = {it["id"]: it for it in it22}
        nids = list(cfg.get("n_ids") or json.loads(Path(PATHS["n1_ids"]).read_text())["ids"])
        pool: dict = {}
        for it in it22:
            pool.setdefault(it["category"], []).append((it["bridge"], it["bridge_desc"]))
        for it in allit:
            if it["category"] in N_POOL_F:
                pool.setdefault(it["category"], []).append((it["bridge"], it["desc"]))
        kept_n, excl = [], {}
        for q, i in enumerate(nids):
            it = by22[i]
            seen, others = set(), []
            for b_, d_ in pool.get(it["category"], []):
                if b_ != it["bridge"] and b_ not in seen:
                    seen.add(b_)
                    others.append((b_, d_))
            if len(others) < N_MIN:
                excl[i] = f"category {it['category']}: {len(others)} other bridges (< {N_MIN})"
                continue
            k_ = int(cfg.get("n_k", 3 if smoke else N_K))
            pick = sorted(np.random.default_rng(N_SEED + q).choice(len(others), min(k_, len(others)), replace=False).tolist())
            kept_n.append((i, [others[p] for p in pick]))
        if smoke:
            kept_n = kept_n[: int(cfg.get("n_smoke", 4))]
        for n_, (i, others) in enumerate(kept_n):
            it = by22[i]
            prod_src = it["prompt"] if it.get("prompt") else lm.chat(it["chat"]["user"], prefill=it["chat"].get("prefill", ""))
            fed, _ = cloze_fixed(prod_src, it["answer"])
            br_fed, _ = cloze_fixed(it["bridge_cloze"], it["bridge"])
            gfirst = firsts([it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"]))
            pfirst = firsts([it["fbp_disp"]] + list(it["fbp_accept"]))
            gfirst, pfirst = split_shared(gfirst, pfirst)
            bfirst, bpfirst = split_shared(firsts([it["bridge"]] + list(it["bridge_accept"])), firsts([it["bp"]]))
            tB = one(it["bridge"])
            bs = surface_whole(it["bridge"])
            info = {"id": i, "category": it["category"], "bridge": it["bridge"], "bp": it["bp"], "tB": tB, "gfirst": gfirst, "pfirst": pfirst,
                    "bfirst": bfirst, "bpfirst": bpfirst, "S_B": ([tB] + [t for t in bs if t != tB])[:SURF_MAX], "others": others,
                    "sets": {"fBp": first_words(R20, [it["fbp_disp"]] + list(it["fbp_accept"])),
                             "fB": first_words(R20, [it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"])),
                             "Bp": first_words(R20, [it["bp"]]), "B": first_words(R20, [it["bridge"], it.get("bridge_disp", it["bridge"])] + list(it["bridge_accept"]))},
                    "nw": max(1, len(R16.words(it["bridge"]))), "accept_b": list(it["bridge_accept"])}
            if not (bfirst and bpfirst):
                raise RuntimeError(f"{i}: empty bridge first-token set")
            rows = {}
            for kind, text in (("prod", fed), ("br", br_fed)):
                sp = desc_span(text, it["bridge_desc"])
                dpos = span_pos(text, *sp) if sp else []
                if not dpos:
                    raise RuntimeError(f"{i}: description not found in the {kind} prompt")
                ids_ = enc_ids(text)
                r = {"key": len(NROWS), "item": n_, "kind": kind, "text": text, "ids": ids_, "final": len(ids_) - 1, "desc": dpos, "cf": []}
                for b_, d_ in others:
                    t2, c0 = substitute_desc(text, it["bridge_desc"], d_)
                    if t2 is None:
                        raise RuntimeError(f"{i}: substitution failed")
                    q2 = span_pos(t2, c0, c0 + len(d_))
                    if not q2:
                        raise RuntimeError(f"{i}: substituted description {d_!r} has no tokens")
                    r["cf"].append({"bridge": b_, "ids": enc_ids(t2), "desc": q2})
                NROWS.append(r)
                rows[kind] = r["key"]
            info["rows"] = rows
            NINFO.append(info)
        result["partN"] = {"ids": [inf["id"] for inf in NINFO], "excluded": excl, "n": len(NINFO), "k_others": int(cfg.get("n_k", 3 if smoke else N_K)),
                           "others": {inf["id"]: [b_ for b_, _ in inf["others"]] for inf in NINFO},
                           "categories": {inf["id"]: inf["category"] for inf in NINFO}, "S_B": {inf["id"]: [tok.decode([t]) for t in inf["S_B"]] for inf in NINFO},
                           "examples": {"prod": NROWS[0]["text"][-200:] if NROWS else None,
                                        "prod_cf": tok.decode(NROWS[0]["cf"][0]["ids"])[-200:] if NROWS else None},
                           "items22_sha256": hashlib.sha256(raw22).hexdigest(), "clean": {}, "conds": {}, "norms": {},
                           "rows": {str(r["key"]): {"item": NINFO[r["item"]]["id"], "kind": r["kind"], "n_desc": len(r["desc"]),
                                                    "n_desc_cf": [len(c["desc"]) for c in r["cf"]]} for r in NROWS}}
        # clean pass: production (24 tokens), BR step 0, naming (BR, 6 tokens); the intact residual at the description tokens (N-DM)
        nkeys = [r["key"] for r in NROWS]
        HC: dict = {}

        def cap_builder(rows_, b, step):
            if step != 0:
                return []
            Tn = b.ids.shape[1]
            m = posmask(rows_, [list(r["desc"]) for r in rows_], Tn)

            def mk(l):
                def fn(resid):
                    if resid.shape[1] != Tn:
                        return resid
                    for j, r in enumerate(rows_):
                        HC[(r["key"], l)] = resid[j, torch.as_tensor(r["desc"], device=resid.device)].float().clone()
                    return resid
                return fn

            return [(l, mk(l)) for l in N_L]

        oc = run_rows(nkeys, cap_builder, gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))}, tab=NROWS, reader=read_n)
        bkeys = [inf["rows"]["br"] for inf in NINFO]
        on = run_rows(bkeys, None, gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))}, tab=NROWS, reader=read_n,
                      kind_of={k: "name" for k in bkeys})
        NS["clean"] = n_record(oc, on)
        result["partN"]["clean"] = NS["clean"]
        # category means: every substituted prompt, residuals at the substituted description's tokens, aligned to i's tokens
        t1 = time.time()
        MU = {}
        cnt = {}
        cf_rows = [(r["key"], c) for r in NROWS for c in r["cf"]]
        for g_ in token_batches(lm, [tok.decode(c["ids"]) for _, c in cf_rows], max_tokens=10000, max_rows=192):
            rr = [cf_rows[q] for q in g_]
            bb = batch_of([c["ids"] for _, c in rr])
            P = max(len(NROWS[k]["desc"]) for k, _ in rr)
            cp = torch.zeros(len(rr), P, dtype=torch.long)
            for j, (k, c) in enumerate(rr):
                al = align_idx(len(NROWS[k]["desc"]), len(c["desc"]))
                ps = [c["desc"][x] for x in al]
                cp[j] = torch.as_tensor(ps + [ps[-1]] * (P - len(ps)))
            ro = lm.run(bb, capture=N_L, capture_pos=cp.to(dev))
            for l in N_L:
                hcap = ro.acts[l].float()
                for j, (k, c) in enumerate(rr):
                    n_i = len(NROWS[k]["desc"])
                    MU[(k, l)] = MU.get((k, l), 0) + hcap[j, :n_i]
            for k, _ in rr:
                cnt[k] = cnt.get(k, 0) + 1
            del bb, ro
        for r in NROWS:
            if cnt.get(r["key"]) != len(r["cf"]):
                raise RuntimeError(f"category mean of row {r['key']}: {cnt.get(r['key'])} substituted prompts, expected {len(r['cf'])}")
        for (k, l) in list(MU):
            MU[(k, l)] = MU[(k, l)] / len(NROWS[k]["cf"])
        NS["MU"] = MU
        # N-DM directions: mean over the description tokens of (h_clean - mu), unit
        DMN = {}
        for r in NROWS:
            for l in N_L:
                v = (HC[(r["key"], l)] - MU[(r["key"], l)]).mean(0)
                DMN[(r["key"], l)] = v / v.norm().clamp_min(1e-9)
        NS["DMN"] = DMN
        dm_rel = [float(((HC[(r["key"], l)] - MU[(r["key"], l)]).norm(dim=-1) / HC[(r["key"], l)].norm(dim=-1).clamp_min(1e-9)).mean())
                  for r in NROWS for l in (24, 32, 40, 49) if l in N_L]
        result["partN"]["dist_to_mean_over_h"] = round(float(np.mean(dm_rel)), 4) if dm_rel else None
        # B's J atoms and the random directions per item and layer (zero rows pad to SURF_MAX)
        SETS = {}
        for l in N_L:
            AJ_ = torch.zeros(len(NINFO), SURF_MAX, D, dtype=torch.float32, device=dev)
            AR_ = torch.zeros(len(NINFO), SURF_MAX, D, dtype=torch.float32, device=dev)
            for n_, inf in enumerate(NINFO):
                AJ_[n_, : len(inf["S_B"])] = ops.atoms(l, torch.as_tensor(inf["S_B"], device=dev)).float()
                g = torch.Generator().manual_seed(N_SEED + 1000 * n_ + l)
                v = torch.randn(len(inf["S_B"]), D, generator=g)
                AR_[n_, : len(inf["S_B"])] = (v / v.norm(dim=-1, keepdim=True)).to(dev)
            eye = 1e-6 * torch.eye(SURF_MAX, device=dev)[None]
            SETS[(l, "J")] = (AJ_, AJ_ @ AJ_.transpose(1, 2) + eye)
            SETS[(l, "rand")] = (AR_, AR_ @ AR_.transpose(1, 2) + eye)
        NS["SETS"] = SETS
        del HC
        result["seconds"]["partN_setup"] = time.time() - t0
        result["seconds"]["partN_means"] = time.time() - t1
        cl = NS["clean"]
        log(f"Part N: {len(NINFO)} items ({len(excl)} left out: categories with < {N_MIN} other bridges), {len(cf_rows)} substituted prompts; clean "
            f"production f(B) {np.mean([v['prod_code'] == 'fB' for v in cl.values()]):.3f}, naming {np.mean([v['name'] for v in cl.values()]):.3f}; "
            f"||h - mu|| / ||h|| at the description {result['partN']['dist_to_mean_over_h']} ({time.time() - t0:.0f}s)")
        save()

    def n_record(o: dict, on: dict) -> dict:
        per = {}
        for inf in NINFO:
            rp, rb = o[inf["rows"]["prod"]], o[inf["rows"]["br"]]
            nm_ = on[inf["rows"]["br"]]
            sc = R16.score_answer(nm_.get("text", ""), inf["bridge"], inf["accept_b"], "twohop")
            per[inf["id"]] = {"prod_text": rp.get("text", ""), "prod_code": code_prod(R20, rp.get("text", ""), inf["sets"]), "prod_lo": rp["lo"],
                              "prod_lp_g": rp.get("lp_g"), "prod_stop": rp.get("stop"), "br_lo": rb["lo"], "br_lp_B": rb["lp_B"], "br_top_B": rb["top_B"],
                              "name_text": nm_.get("text", ""), "name": int(sc["lenient"]), "name_top_B": nm_.get("top_B")}
        return per

    def n_fn(l: int, arm: str, rows_, mask, stats):
        """the Part N reset at layer l on the masked description tokens (see the docstring)"""
        Tn = mask.shape[1]
        it_rows = torch.as_tensor([r["item"] for r in rows_], device=dev)

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            h = resid[sel[:, 0], sel[:, 1]].float()
            mu = torch.cat([NS["MU"][(r["key"], l)] for r in rows_ if r["desc"]])
            if mu.shape[0] != sel.shape[0]:
                raise RuntimeError(f"category mean misaligned at layer {l}: {mu.shape[0]} vs {sel.shape[0]}")
            x = h - mu
            if arm == "full":
                d = x
            elif arm == "DM":
                u = torch.cat([NS["DMN"][(r["key"], l)][None].expand(len(r["desc"]), -1) for r in rows_ if r["desc"]])
                d = (x * u).sum(-1, keepdim=True) * u
            else:
                A_, G_ = NS["SETS"][(l, arm)]
                it_ = it_rows[sel[:, 0]]
                A, G = A_[it_], G_[it_]
                c = torch.linalg.solve(G, torch.einsum("nmd,nd->nm", A, x)[..., None])[..., 0]
                d = torch.einsum("nm,nmd->nd", c, A)
            if stats is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                dn = d.norm(dim=-1)
                for j, r in enumerate(rows_):
                    pm = sel[:, 0] == j
                    if bool(pm.any()):
                        stats.setdefault(str(r["key"]), {})[str(l)] = [round(float((dn[pm] / hn[pm]).mean()), 5), round(float(dn[pm].mean()), 4)]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h - d).to(resid.dtype)
            return out_

        return fn

    def n_builder(cond: dict, stats):
        def build(rows_, b, step):
            m = posmask(rows_, [list(r["desc"]) for r in rows_], b.ids.shape[1])
            return [(l, n_fn(l, cond["arm"], rows_, m, stats if step == 0 else None)) for l in cond["layers"]]

        return build

    def run_n(cond_s: str) -> None:
        if not NS:
            n_setup()
        cond = parse_n(cond_s)
        t_c = time.time()
        stats: dict = {}
        nkeys = [r["key"] for r in NROWS]
        o = run_rows(nkeys, n_builder(cond, stats), gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))}, deadline=t_hard, tab=NROWS,
                     reader=read_n)
        bkeys = [inf["rows"]["br"] for inf in NINFO]
        on = run_rows(bkeys, n_builder(cond, None), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))}, deadline=t_hard,
                      tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
        per = n_record(o, on)
        result["partN"]["conds"][cond_s] = per
        result["partN"]["norms"][cond_s] = stats
        if any(v.get("stop") == "t_hard" for v in list(o.values()) + list(on.values())):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        cl = NS["clean"]
        rel = [v[str(l)][0] for v in stats.values() for l in cond["layers"] if str(l) in v]
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: production f(B) {np.mean([v['prod_code'] == 'fB' for v in per.values()]):.3f} (clean {np.mean([v['prod_code'] == 'fB' for v in cl.values()]):.3f}), "
            f"naming {np.mean([v['name'] for v in per.values()]):.3f} (clean {np.mean([v['name'] for v in cl.values()]):.3f}), BR top B "
            f"{np.mean([v['br_top_B'] for v in per.values()]):.3f}; removed / ||h|| {np.mean(rel) if rel else float('nan'):.4f} ({time.time() - t_c:.0f}s)")
        save()

    # ---------------------------------------------------------------- conditions
    def run_e(cond_s: str) -> None:
        cond = parse_e(cond_s)
        if cond["kind"] in CTRL_KINDS and any((ekeys[0], l) not in AJ for l in cond["layers"]):
            raise RuntimeError(f"{cond_s}: the J arm of this window has not run (no equal-dose target)")
        t_c = time.time()
        diag: dict = {}
        store: dict = {}
        o = run_rows(ekeys, e_builder(cond, diag, store), gen=FGEN, deadline=t_hard)
        per = {INFO[n_]["id"]: e_record(o, n_) for n_ in range(len(INFO))}
        result["partE"]["conds"][cond_s] = per
        result["partE"]["diag"][cond_s] = diag
        if cond["e3"]:
            result["partE"]["e3_log"] = store
        if any(o[k].get("stop") == "t_hard" for k in ekeys if "stop" in o[k]):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        dl = {}
        for l in cond["layers"]:
            vals = [v[str(l)] for v in diag.values() if str(l) in v]
            if vals:
                dl[l] = round(float(np.mean([x[2] for x in vals])), 4)
        prod_bp = np.mean([per[i][f"prod{r}|{f}"]["code"] == "fBp" for i in per for f in FMTS for r in (1, 2, 3)])
        prod_b = np.mean([per[i][f"prod{r}|{f}"]["code"] == "fB" for i in per for f in FMTS for r in (1, 2, 3)])
        br_bp = np.mean([per[i][f"br|{f}"]["code"] == "Bp" for i in per for f in FMTS])
        ch = np.mean([0.5 * (-per[i]["choice1|chat"]["z"][0] + per[i]["choice1|chat"]["z"][1]) > 0 for i in per])
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: production f(B') {prod_bp:.3f}, f(B) {prod_b:.3f}; br B' {br_bp:.3f}; chat choice f(B') {ch:.3f}; ||d||/||h|| by layer {dl} "
            f"({time.time() - t_c:.0f}s)")
        save()

    for bname, conds in blocks:
        for cond_s in conds:
            if time.time() - t_start > t_max:
                result["skipped"].append([cond_s, "t_max"])
                continue
            try:
                if cond_s.startswith("N|"):
                    run_n(cond_s)
                elif cond_s.startswith("D|"):
                    run_d(cond_s)
                else:
                    run_e(cond_s)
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
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


def _naming_mod():
    """run25_naming (Part K, K2, K4), imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run25_naming as N
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return N


# ======================================================================================================= Modal app (Run 24's image + Run 25's files)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP25", "lw600-r25"))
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
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(_HERE.parent / "run9d_lesion.py"), f"{CODE}/run9d_lesion.py")
        .add_local_file(str(_HERE.parent / "run25_naming.py"), f"{CODE}/run25_naming.py")
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
        .add_local_file(str(WS / ITEMS22_REL), PATHS["items22"])
        .add_local_file(str(WS / IDS_N1_REL), PATHS["n1_ids"])
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "anomia_items_v1.json"), "/root/lw600_items/anomia_items_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run9a_fictional_v1.json"), "/root/lw600_items/run9a_fictional_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run16_items_v1.json"), "/root/lw600_items/run16_items_v1.json")
        .add_local_file(str(WS / "experiments" / "lw600" / "data" / "run20c_th_keep.json"), "/root/lw600_items/run20c_th_keep.json")
    )
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=10 * 60, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2)
    def run25(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """container A: Part E, E2, E3, Part D, Part N"""
        return _run25(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=18 * 60, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2)
    def run25b(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """container B: Part K, K2, K5, K6 on the naming battery (run25_naming._run20)"""
        return _naming_mod()._run20(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
