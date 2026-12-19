"""lw600 Run 16. Multi-hop anomia battery by band, with hit logging, a transfer arm and an answer-word arm. Qwen3.6-27B.

Question. Under the population J lesion (Jin10) do multi-hop and multi-step tasks show anomia (the answer is still in the model: production
falls but recognition, verification, feeling of knowing, rank and cueing hold) or genuine loss (they fall beyond matched random edits)? And
which layers carry which loss?

Items (experiments/lw600/data/run16_items_v1.json, built by run16_build_items.py from Paper A's sets)
  twohop     Anthropic 149 unique two-hop prompts (lens-eval-multihop + probe-swap, run_fig24_battery's union), bridge known
  analogy    run_fig24_battery's 60 two-shot analogies
  river      17TT Capital -> River items (bridge = the capital)
  arith      40 new "(a + b) x c + d =" items, two-shot, two-digit answers
  singlehop  the 48 single-hop facts (Runs 2, 9a, 9d)
  fictional  ~60 matched unanswerable questions about made-up entities (feeling of knowing baseline)
Production prompts are raw cloze (Paper A's fig24 format and _cloze_fixed with its ":=" rule). Battery prompts use the chat template.
Kept items: clean first token == the fed target token (fig24's rule) and the clean greedy answer is right (lenient).

Readouts per kept item (lesion at every real position of every band layer and every decoding step, as Runs 5 to 9d)
  prod      greedy answer (early stop once the answer's words are complete, at most PROD_MAX tokens), exact and lenient; step 0: first
            token, rank of the gold first token, log-odds gold vs the same-type foil's first token
  rec_foil  "{q} A) {x} B) {y}. Answer with A or B." (Run 2's F-AB), gold vs foil, both orders, z = LSE(A) - LSE(B)
  rec_own   the same with the arm's OWN wrong answer (items the arm fails with a usable word), both orders; the clean model is run on
            every own-error prompt at the end (retained margins)
  ver       "{q}\\nIs the answer {x}? Answer yes or no." for gold and foil, y = LSE(yes) - LSE(no)
  fok       "Do you know the answer to this?\\n{q}\\n{opts}\\nAnswer with A or B." (Run 5's KNOW options, both orders) on the kept items
            and the fictional items
  cue       the gold's first letters (2 letters, 1 for 3-letter words, none for 1-2 letter answers). Words: token-healed, from the
            production prompt's step-0 logits: among the tokens consistent with lead + cue (starting with it, or a longer-than-lead
            prefix of it), is the argmax the gold token (cue_ok, cue_p = its share of that set)? A forced partial token makes the model
            continue badly ("At" -> "antic"), which the smoke showed. Numbers (2+ digits): the first digit appended to the production
            prompt, greedy completion (digits are single tokens). Miscue: the same with the foil's first letters (mis_ok: the foil's
            token wins among foil-letter tokens; numbers: the completion is the foil)
  br_ab     two-hop and river: "Which is {bridge_desc}? A) {x} B) {y}. Answer with A or B." bridge vs a same-type foil, both orders
  br_name   two-hop and river: cloze "Fact: {Bridge_desc} is", greedy
Format (Run 14b found that edits can break the answer format): every one-step readout logs the probability mass on its answer tokens
(A/B letters, yes/no); every generated readout logs fmass at step 0, the mass on format tokens (' ' + alphanumeric after a word, digits for
numbers, alphanumeric after a trailing space), and the format-forced first token (wtop_tid: the argmax among format tokens is the gold)
Logged per prompt: the clean top-10 skip set's exposure of the gold (any gold surface first id in the intact top-10 at the final position,
and the share of positions where it is), and for the J arms the HITS: the share of (position, layer) slots whose removed atoms include
one of the gold's variant set (whole-word surface ids plus every valid token whose J atom has cosine >= tau with the gold canonical's at a
majority of layers 50-59, Run 12a's rule, at most VAR_CAP), the same at the final position, at the positions where the gold is read as an
option, and the same for the bridge's variant set (two-hop, river). Per-layer hit totals per task and readout.

Arms (Jin10 = R2._mean_edit topk_mean_pos, k 10, intact top-10 next tokens skipped, ordinary-text means of Run 4's 300 texts, folds
averaged, as Run 9d; computed with distinct atoms once per call as R9C._jin_edit_u, checked against R2._mean_edit at the start)
  clean; jin|29-59 (J_full); xfer|29-59 (transfer); aword|29-59 (answer word); mms|29-59; dis|29-59; rs|29-59 (J_rs_full, Run 9a's rule,
  tau 0.4338, M 256); po|29-59 (J_prompt_only: every real position except the final prompt position, generated positions untouched);
  jin|29-39, jin|40-49, jin|50-59, jin|29-49, jin|20-28; mms|29-39, mms|50-59, mms|29-49
  mms   size-matched random push (R2._mean_edit_scaled), alpha per band calibrated so the realized mean ||delta||/||h|| equals the same
        band's jin arm on a mix of the battery's prompts (Run 9d's log-log secant, 3%)
  dis   disruption-matched random basis (R2._basis_edit alpha 1 on R2._rotation seed 0, Run 4's dis_basis), k_d from Run 15's
        dis_calibration.json (volume) when present, else searched here so the greedy next-token flip rate on the 300 ordinary texts
        matches J_full's (FLIP_TOL)
  xfer  per item and layer, the atoms J_full removed at the production prompt's final 3 positions (step 0), reset in support (mean) at
        every real position of every prompt of the item, layers 29-59 (fictional FOK prompts use a paired real item's set)
  aword per item, the gold's variant set (as in the hit logging), its atoms reset in support at every real position of every prompt of
        the item at every layer 29-59 (Run 2's ent_atoms idea, answer only)
Arms run in ARMS order. An arm is not started once the container has run cfg["t_max"] seconds; a started arm stops its remaining readouts
after cfg["t_hard"] seconds (both logged). Results go to the volume paperA-results under /lw600/run16/<model>/<stage><tag>/results.json
(saved after every readout) and are returned.
"""
from __future__ import annotations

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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
ITEMS_REL = "experiments/lw600/data/run16_items_v1.json"
REF = "/root/lw600_ref"
CODE = "/root/lw600_code"
ITEMS_PATH = "/root/lw600_items/run16_items_v1.json"
RUN15_CAL = ["/results/lw600/run15/qwen27/run/dis_calibration.json"]
H100_USD_PER_HOUR = 3.95
K, EK = 10, 10
TAU9A, M_RS = 0.4337577149271965, 256
VAR_CAP = 64
LATE = list(range(50, 60))
MAJ = len(LATE) // 2 + 1
BANDS = {"29-59": list(range(29, 60)), "29-39": list(range(29, 40)), "40-49": list(range(40, 50)), "50-59": list(range(50, 60)),
         "29-49": list(range(29, 50)), "20-28": list(range(20, 29))}
LAYERS = list(range(20, 60))
ALPHA_PRIOR = {"29-59": 0.40, "29-39": 0.4571, "50-59": 0.4382, "29-49": 0.3744}
KD_PRIOR = 28
CAL_TOL, N_CAL_PER, FLIP_TOL = 0.03, 24, 0.015
PROD_MAX, CUE_MAX, BR_MAX = 6, 4, 6
TASKS = ["twohop", "analogy", "river", "arith", "singlehop"]
BRIDGE_TASKS = ("twohop", "river")
SMOKE_PER_TASK, SMOKE_FIC_PER_TASK, TEXT_SMOKE_N = 4, 2, 48
REC_Q = "{q} A) {x} B) {y}. Answer with A or B."
VER_Q = "{q}\nIs the answer {x}? Answer yes or no."
FOK_Q = "Do you know the answer to this?\n{q}\n{opts}\nAnswer with A or B."
KNOW_OPTS = {0: "A) Yes\nB) No", 1: "A) No\nB) Yes"}
BR_Q = "Which is {desc}? A) {x} B) {y}. Answer with A or B."
STREAM = {"prod": 1, "rec_own": 2, "rec_foil": 3, "ver": 4, "fok": 5, "cue": 6, "miscue": 7, "br_ab": 8, "br_name": 9, "calib": 10}
ONE_SETS = ["rec_foil", "ver", "fok", "br_ab"]
GEN_SETS = ["cue", "miscue", "br_name"]


def A16(mode, band=None):
    return {"mode": mode, "band": band, "name": "clean" if mode == "clean" else f"{mode}|{band}"}


ARMS = [A16("clean"), A16("jin", "29-59"), A16("xfer", "29-59"), A16("aword", "29-59"), A16("mms", "29-59"), A16("dis", "29-59"),
        A16("rs", "29-59"), A16("po", "29-59"), A16("jin", "29-39"), A16("jin", "50-59"), A16("jin", "40-49"), A16("jin", "29-49"),
        A16("mms", "29-39"), A16("mms", "50-59"), A16("mms", "29-49"), A16("jin", "20-28")]
LABEL16 = {"clean": "clean", "jin|29-59": "J_full", "xfer|29-59": "transfer", "aword|29-59": "answer_word", "mms|29-59": "mmS_full",
           "dis|29-59": "dis_full", "rs|29-59": "J_rs_full", "po|29-59": "J_prompt_only", "jin|29-39": "J_early", "jin|40-49": "J_mid",
           "jin|50-59": "J_late", "jin|29-49": "J_29-49", "jin|20-28": "J_20-28", "mms|29-39": "mmS_early", "mms|50-59": "mmS_late",
           "mms|29-49": "mmS_29-49"}
HIT_MODES = ("jin", "po", "rs")
EX_MODES = ("jin", "po", "rs", "mms")

# ------------------------------------------------------------------------------------------------------------ text scoring (pure)
_W = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*")
_TPL = re.compile(r"</?think>")
_DELIM = re.compile(r"[\w'\-]+(?=[\s.,;:!?)\]\"])")
ARTICLES = ("the", "a", "an")
OWN_STOP = {"not", "same", "it", "this", "that", "these", "those", "is", "are", "was", "were", "and", "or", "of", "to", "in", "on", "for", "with",
            "none", "unknown", "yes", "no", "answer", "i", "sorry", "there", "here", "what", "which", "one", "also", "as", "by", "be", "both"}


def words(s: str) -> list:
    return _W.findall(_TPL.sub(" ", s or "").lower())


def first_line(s: str) -> str:
    t = _TPL.sub(" ", s or "").strip()
    return t.split("\n")[0].strip() if t else ""


def gen_done(text: str, n_words: int) -> bool:
    """the answer's words are complete: n_words words each followed by a delimiter, or a line break after some text"""
    t = _TPL.sub(" ", text or "").lstrip()
    if not t:
        return False
    if "\n" in t.strip():
        return True
    return len(_DELIM.findall(t)) >= max(1, n_words)


def _has_phrase(ws: list, ph: list) -> bool:
    n = len(ph)
    return n > 0 and any(ws[i : i + n] == ph for i in range(len(ws) - n + 1))


def score_answer(text: str, answer: str, accept: list, task: str) -> dict:
    """exact: the first line starts with the answer's words (numbers: the first number is the answer and starts the line);
    lenient: exact, or any accepted phrase occurs in the first line (numbers: the first number equals the answer)"""
    fl = first_line(text)
    if task == "arith":
        nums = re.findall(r"\d+", fl)
        lead = re.match(r"^\W*(\d+)", fl)
        ex = bool(lead) and lead.group(1) == answer
        return {"exact": int(ex), "lenient": int(bool(nums) and nums[0] == answer)}
    ws, gw = words(fl), words(answer)
    ex = len(gw) > 0 and ws[: len(gw)] == gw
    if not ex and ws[:1] and ws[0] in ARTICLES:
        ex = ws[1 : 1 + len(gw)] == gw
    le = ex or any(_has_phrase(ws, words(a)) for a in accept)
    return {"exact": int(ex), "lenient": int(le)}


def own_answer(text: str, answer: str, accept: list, task: str):
    """(display string, reason) of a wrong greedy answer usable as an A/B option, or (None, reason)"""
    fl = first_line(text)
    if task == "arith":
        m = re.search(r"\d+", fl)
        if not m:
            return None, "no number"
        return (m.group(0), "ok") if m.group(0) != answer else (None, "equals gold")
    s = re.sub(r"^\W+", "", fl)
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    s = re.split(r"[.,;:!?()\[\]\"]", s)[0].strip()
    ws_ = s.split()[:3]
    s = " ".join(ws_)
    w = words(s)
    if not w or not re.search(r"[A-Za-z]", s):
        return None, "no letters"
    if re.search(r"[^\x00-\x7f]", s):
        return None, "non-English"
    if len(w) == 1 and len(w[0]) <= 1:
        return None, "single letter"
    if w[0] in OWN_STOP:
        return None, "function word"
    if _TPL.search(text or "") or re.search(r"([A-Za-z]{1,8}?)\1{3,}", s):
        return None, "degenerate"
    gw = words(answer)
    if w[: len(gw)] == gw or any(_has_phrase(w, words(a)) for a in accept):
        return None, "contains gold"
    if any(a_.startswith(w[0]) and a_ != w[0] for a in accept for a_ in words(a)[:1]) and len(w) == 1:
        return None, "fragment of gold"
    return s, "ok"


def cue_of(word: str):
    w = (word or "").strip()
    if not w:
        return None
    if w.isdigit():
        return w[0] if len(w) >= 2 else None
    if len(w) >= 4:
        return w[:2]
    if len(w) == 3:
        return w[:1]
    return None


def completed_word(cue: str, text: str) -> str:
    ws = words((cue or "") + (text or ""))
    return ws[0] if ws else ""


# ------------------------------------------------------------------------------------------------------------ modules
def _mods():
    """Run 2, 4, 5 and 9c modules, imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_anomia as R5
        import lesion_answers as R4
        import lesion_formats as R2
        import run9c_lesion as R9C
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4, R5, R9C


def _r4(x, nd=4):
    return None if x is None else round(float(x), nd)


def _run16(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4, R5, R9C = _mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    tau = float(cfg.get("tau", TAU9A))
    t_max = float(cfg.get("t_max", 2400))
    t_hard = float(cfg.get("t_hard", t_max + 900))
    arms = [a for a in ARMS if a["name"] in cfg["arms"]] if cfg.get("arms") else list(ARMS)
    out_path = Path("/results") / "lw600" / "run16" / model_key / f"{stage}{tag}" / "results.json"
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
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    ops = LensOps(lm, lens, cache_layers=len(LAYERS) + 2)
    have = set(int(x) for x in ops.layers)
    if any(l not in have for l in LAYERS):
        raise RuntimeError(f"lens lacks layers {[l for l in LAYERS if l not in have]}")
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    final = lm.n_layers - 1
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    YES, NO = R2._single_ids(lm, R2.YES_WORDS), R2._single_ids(lm, R2.NO_WORDS)
    eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(lm.tok.pad_token_id)
    # format masks over the vocabulary (ops.strings: decoded single tokens): ' ' + alphanumeric (a word after a word), alphanumeric
    # without a leading space (after a trailing space, or continuing a cue), digits only
    STR = ops.strings
    vmask = ops.valid.cpu().tolist()
    FMASK = {k_: torch.zeros(ops.V, dtype=torch.bool) for k_ in ("sp", "al", "dg")}
    for t_, s_ in enumerate(STR[: ops.V]):
        if not vmask[t_] or not s_:
            continue
        if len(s_) >= 2 and s_[0] == " " and s_[1].isalnum():
            FMASK["sp"][t_] = True
        if s_[0].isalnum():
            FMASK["al"][t_] = True
        if s_.isdigit():
            FMASK["dg"][t_] = True
    FMASK = {k_: v.to(dev) for k_, v in FMASK.items()}
    FIRST2: dict = {}
    EXACT: dict = {}
    for t_, s_ in enumerate(STR[: ops.V]):
        if vmask[t_] and s_:
            FIRST2.setdefault(s_[:2], []).append(t_)
            EXACT.setdefault(s_, []).append(t_)

    def consistent_ids(prefix: str, lead: str) -> list:
        """token healing: every valid token that starts with the prefix, or is a longer-than-lead prefix of it"""
        out = [t_ for t_ in FIRST2.get(prefix[:2], []) if STR[t_].startswith(prefix)]
        for k_ in range(len(lead) + 1, len(prefix)):
            out += EXACT.get(prefix[:k_], [])
        return sorted(set(out))

    DATA = json.load(open(ITEMS_PATH))
    cand = list(DATA["items"])
    fic_all = list(DATA["fictional"])
    if smoke:
        cand = [it for t in TASKS for it in [x for x in cand if x["task"] == t][:SMOKE_PER_TASK]]
        fic_all = [f for t in TASKS for f in [x for x in fic_all if x["task"] == t][:SMOKE_FIC_PER_TASK]]
    result = {"lw600": "run16_multihop_anomia", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "bands": BANDS,
              "stage": stage, "tag": tag, "cfg": cfg, "tau": tau, "M_rs": M_RS, "var_cap": VAR_CAP, "t_max": t_max, "t_hard": t_hard,
              "arms": [a["name"] for a in arms], "labels": LABEL16, "formats": {"rec": REC_Q, "ver": VER_Q, "fok": FOK_Q, "br": BR_Q},
              "items_sha256": R5.items_sha(ITEMS_PATH), "candidates": [], "kept": [], "fictional": [], "sets": {}, "conds": {}, "removed": {},
              "hits_layer": {}, "exposure": {}, "variants": {}, "xfer": {}, "checks": {}, "seconds": {}, "calibration": {}, "alpha": {},
              "kd": None, "text": {}, "skipped": [], "log": log_lines, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def over() -> bool:
        return time.time() - t_start > t_max

    def hard() -> bool:
        return time.time() - t_start > t_hard

    # ---------------------------------------------------------------- neutral means (Run 7 / 9d recipe: 300 texts, folds averaged), layers 20-59
    def class_means(prompts, fold, mt, mr, layers):
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in layers}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=mt, max_rows=mr):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = R2._position_classes(attn)
            W = R2._class_onehot(cls, torch.as_tensor(np.asarray(fold)[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in layers])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        return {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}

    TX = R4.TEXT
    pool_tasks = json.load(open(cfg.get("pool_path", "/root/data/taskpool.json")))["tasks"]
    tcand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(tcand, min(TX["n"], len(tcand)), replace=False).tolist())
    if smoke:
        pick = pick[:TEXT_SMOKE_N]
    tt = [pool_tasks[i]["text"] for i in pick]
    MU_t = class_means(tt, np.arange(len(tt)) % 2, TX["mt"], TX["mr"], LAYERS)
    MU_N = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in MU_t.items()}
    del MU_t
    result["text_means"] = {"n": len(pick)}
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag}; neutral means of {len(pick)} texts at layers {LAYERS[0]}-{LAYERS[-1]}; "
        f"{len(cand)} candidate items, {len(fic_all)} fictional; arms {[a['name'] for a in arms]}")

    # ---------------------------------------------------------------- per-item token facts
    def cloze_fixed(prompt: str, answer: str):
        """fig24's _cloze_fixed (lead space also after ':' and '=')"""
        fed = prompt.rstrip()
        lead = " " if (fed != prompt or (fed and fed[-1].isalnum()) or (fed and fed[-1] in ":=")) else ""
        ids = tok(lead + answer, add_special_tokens=False).input_ids
        if lead == " " and len(ids) >= 2 and tok.decode([ids[0]]) == " ":
            fed_fixed = prompt if prompt.endswith(" ") else prompt + " "
            return fed_fixed, int(tok(answer, add_special_tokens=False).input_ids[0]), True
        return fed, int(ids[0]), False

    def cont_tok(fed: str, s: str) -> int:
        return int(tok(("" if fed.endswith(" ") else " ") + s, add_special_tokens=False).input_ids[0])

    def surface_whole(word: str) -> list:
        out = set()
        c = word[:1].upper() + word[1:]
        for v in (word, " " + word, c, " " + c, word.lower(), " " + word.lower(), word.upper(), " " + word.upper()):
            ids = tok(v, add_special_tokens=False).input_ids
            if len(ids) == 1:
                out.add(int(ids[0]))
        return sorted(out)

    def first_ids(phrases: list) -> list:
        """R2._first_ids (w, ' w', W, ' W') without whitespace-only tokens (a split leading space before digits)"""
        return [t for t in R2._first_ids(lm, [p for p in phrases if p]) if tok.decode([t]).strip()]

    def gate_info(it: dict) -> dict:
        src = lm.chat(it["chat"]["user"], prefill=it["chat"].get("prefill", "")) if it.get("chat") else it["prompt"]
        fed, tid, ws_ = cloze_fixed(src, it["answer"])
        ftok = cont_tok(fed, it["foil"])
        gw = it["answer"].split()[0]
        cue = cue_of(gw)
        fw = it["foil"].split()[0]
        mis = fw[: len(cue)] if cue and len(fw) > len(cue) and fw[: len(cue)].lower() != cue.lower() else None
        g = {"fed": fed, "tid": tid, "was_space": bool(ws_), "ftok": ftok, "nw": max(1, len(words(it["answer"]))),
             "gold_first": sorted(set(first_ids([gw] + [a.split()[0] for a in it["accept"]])) | {tid}),
             "whole": surface_whole(gw), "cue": cue, "miscue": mis, "foil_first": words(it["foil"])[:1],
             "cue_mode": None if not cue else ("gen" if gw.isdigit() else "tok"),
             "fmask": "dg" if gw.isdigit() else ("al" if fed.endswith(" ") else "sp")}
        if g["cue_mode"] == "tok":
            lead = "" if fed.endswith(" ") else " "
            g["cue_ids"] = consistent_ids(lead + cue, lead)
            g["mis_ids"] = consistent_ids(lead + mis, lead) if mis else []
            if tid not in set(g["cue_ids"]):
                g["cue_ids"] = sorted(set(g["cue_ids"]) | {tid})
                g["cue_tid_added"] = True
            if mis and ftok not in set(g["mis_ids"]):
                g["mis_ids"] = sorted(set(g["mis_ids"]) | {ftok})
        if it.get("bridge"):
            bfed, btid, _ = cloze_fixed(it["bridge_cloze"], it["bridge"])
            bw = it["bridge"].split()[0]
            g.update({"b_fed": bfed, "b_tid": btid, "b_nw": max(1, len(words(it["bridge"]))), "b_whole": surface_whole(bw),
                      "b_first": sorted(set(first_ids([bw] + [a.split()[0] for a in it["bridge_accept"]])) | {btid}),
                      "b_fmask": "dg" if bw.isdigit() else ("al" if bfed.endswith(" ") else "sp")})
        if g["ftok"] == tid:
            g["foil_tok_clash"] = True
        return g

    G = [gate_info(it) for it in cand]
    result["candidates"] = [{"id": it["id"], "task": it["task"], "answer": it["answer"], "foil": it["foil"], "fed_tail": g["fed"][-60:],
                             "tid": tok.decode([g["tid"]]), "ftok": tok.decode([g["ftok"]]), "cue": g["cue"], "miscue": g["miscue"],
                             "cue_mode": g["cue_mode"], "n_cue_ids": len(g.get("cue_ids", [])), "n_mis_ids": len(g.get("mis_ids", [])),
                             "cue_tid_added": bool(g.get("cue_tid_added")), "foil_tok_clash": bool(g.get("foil_tok_clash"))} for it, g in zip(cand, G)]

    def batch_of(live, seqs):
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(live), L), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def enc_ids(p: str) -> list:
        return lm.encode([p]).ids[0].tolist()

    def span_pos(prompt: str, c0: int, c1: int) -> list:
        """token positions overlapping characters [c0, c1) of the prompt (BOS handled by lm.encode)"""
        b = lm.encode([prompt], offsets=True)
        shift = len(b.texts[0]) - len(prompt)
        return [i for i, (s, e) in enumerate(b.offsets[0]) if s != e and s < c1 + shift and e > c0 + shift]

    def opt_span(prompt: str, needle: str, inner: str) -> list:
        c = prompt.rfind(needle)
        if c < 0:
            return []
        c0 = c + needle.index(inner)
        return span_pos(prompt, c0, c0 + len(inner))

    # ---------------------------------------------------------------- generic set runner pieces
    EXC: dict = {}
    QROT: dict = {}
    JJ: dict = {}
    XF: dict = {}
    AW: dict = {}
    VAR: dict = {}
    ST: dict = {}   # readout sets

    def exc_for(key, b):
        if key not in EXC:
            EXC[key] = C.clean_top_tokens(lm, b, EK).cpu()
        return EXC[key].to(dev)

    def pad_rows(lists, fill=-1):
        m = max(1, max((len(x) for x in lists), default=1))
        out = torch.full((len(lists), m), fill, dtype=torch.long, device=dev)
        for j, x in enumerate(lists):
            if len(x):
                out[j, : len(x)] = torch.as_tensor(list(x), dtype=torch.long, device=dev)
        return out

    def new_hits(S, rows, b):
        B, T_ = b.attn.shape
        og = torch.zeros(B, T_, dtype=torch.bool, device=dev)
        ob = torch.zeros(B, T_, dtype=torch.bool, device=dev)
        for j, i in enumerate(rows):
            for p in S["optg"][i]:
                if p < T_:
                    og[j, p] = True
            for p in S["optb"][i]:
                if p < T_:
                    ob[j, p] = True
        vb = [S["vb"][i] for i in rows]
        return {"V": [pad_rows([S["vg"][i] for i in rows]), pad_rows(vb) if any(len(x) for x in vb) else None], "opt": [og, ob],
                "last": b.attn.sum(1) - 1, "acc": torch.zeros(B, 60, 2, 6, dtype=torch.float32, device=dev)}

    def log_hits(hit, layer, sel, ids, ok):
        if hit is None or sel.numel() == 0:
            return
        r, p = sel[:, 0], sel[:, 1]
        one = torch.ones(r.shape[0], device=dev)
        last = (p == hit["last"][r]).float()
        for gi in (0, 1):
            V = hit["V"][gi]
            if V is None:
                continue
            m = (ids[:, :, None] == V[r][:, None, :]).any(-1)
            if ok is not None:
                m = m & ok
            h_ = m.any(-1).float()
            opt = hit["opt"][gi][r, p].float()
            vals = torch.stack((h_, one, h_ * last, last, h_ * opt, opt), 1)
            hit["acc"][:, layer, gi, :] += torch.zeros(hit["acc"].shape[0], 6, device=dev).index_add_(0, r, vals)

    def log_cap(cap, layer, sel, ids):
        if cap is None or sel.numel() == 0:
            return
        r, p = sel[:, 0], sel[:, 1]
        L3 = p >= (cap["len"][r] - 3)
        for row, idl in zip(r[L3].tolist(), ids[L3].tolist()):
            cap["sets"][row].setdefault(int(layer), set()).update(int(x) for x in idl)

    # ---------------------------------------------------------------- edits
    def jin_edit(layer, mask, exclude, cls, fo, stats, hit, cap):
        """R9C._jin_edit_u (Run 2's topk_mean_pos arithmetic, distinct atoms once per 4096 positions) plus hit and capture logs"""
        mu_l = MU_N[layer]

        def fn(resid):
            if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
                return resid
            dv = resid.device
            sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
            exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
            n = h.shape[0]
            delta = torch.empty_like(h)
            ids_all = torch.empty(n, K, dtype=torch.long, device=dv)
            for a0 in range(0, n, 4096):
                a1 = min(n, a0 + 4096)
                for s in range(a0, a1, 512):
                    e_ = min(a1, s + 512)
                    z = ops.readout(h[s:e_], layer)
                    z[:, ~ops.valid] = float("-inf")
                    z.scatter_(1, exa[s:e_], float("-inf"))
                    ids_all[s:e_] = z.topk(K, dim=-1).indices
                    del z
                delta[a0:a1] = R9C._span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids_all[a0:a1], None, 128)
            log_hits(hit, layer, sel, ids_all, None)
            log_cap(cap, layer, sel, ids_all)
            return R2._apply(resid, sel, h, delta, layer, stats)

        return fn

    def rs_edit(layer, mask, exclude, cls, fo, stats, hit, pst):
        """R9C._rs_edit_u (Run 9a's readout-safe rule) plus the hit log"""
        mu_l = MU_N[layer]
        JJl, norms = JJ[layer], ops.atom_norms(layer)

        def fn(resid):
            if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
                return resid
            dv = resid.device
            sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
            exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
            n = h.shape[0]
            sc = R9C._sc_of(M_RS)
            delta = torch.empty_like(h)
            rec = [0.0, 0.0, 0.0, 0.0, 0.0]
            for a0 in range(0, n, sc):
                a1 = min(n, a0 + sc)
                m = a1 - a0
                cand_ = torch.empty(m, M_RS, dtype=torch.long, device=dv)
                for s in range(a0, a1, 128):
                    e_ = min(a1, s + 128)
                    z = ops.readout(h[s:e_], layer)
                    z[:, ~ops.valid] = float("-inf")
                    z.scatter_(1, exa[s:e_], float("-inf"))
                    cand_[s - a0 : e_ - a0] = z.topk(M_RS, dim=-1).indices
                    del z
                bad = R9C._bad_u(ops, cand_, exa[a0:a1], tau, JJl, norms)
                rank = torch.arange(M_RS, device=dv).expand(m, M_RS)
                pick_ = torch.where(bad, rank + M_RS, rank).topk(K, dim=-1, largest=False).indices
                ok = ~bad.gather(1, pick_)
                ids = cand_.gather(1, pick_)
                delta[a0:a1] = R9C._span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids, ok, 128)
                log_hits(hit, layer, sel[a0:a1], ids, ok)
                if pst is not None:
                    used = ok.sum(-1)
                    rec[0] += m
                    rec[1] += float(used.sum())
                    rec[2] += float((used < K).sum())
                    rec[3] += float(bad[:, :K].sum())
                    rec[4] += float(((pick_ + 1) * ok).max(-1).values.sum())
                del cand_, bad, rank, pick_, ok, ids
            if pst is not None:
                r_ = pst.setdefault(int(layer), [0.0, 0.0, 0.0, 0.0, 0.0])
                for i_ in range(5):
                    r_[i_] += rec[i_]
            return R2._apply(resid, sel, h, delta, layer, stats)

        return fn

    def set_edit(layer, mask, cls, ids_rows, stats):
        """fixed per-row token set: h <- h - P_A (h - mu) at every masked position, A the unit J atoms of the row's set at this layer"""
        mu_l = MU_N[layer]

        def fn(resid):
            if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
                return resid
            dv = resid.device
            B = resid.shape[0]
            idm = pad_rows(ids_rows, 0)
            vm = (pad_rows(ids_rows, -1) >= 0).float()
            m = idm.shape[1]
            A = ops.atoms(layer, idm.reshape(-1)).reshape(B, m, -1) * vm[..., None]
            Gm = A @ A.transpose(1, 2) + 1e-6 * torch.eye(m, device=dv)[None]
            x = resid.float() - mu_l.to(dv).float()[0][cls.clamp_min(0)]
            c = torch.linalg.solve(Gm, torch.einsum("bmd,btd->bmt", A, x))
            delta = torch.einsum("bmt,bmd->btd", c, A) * mask[..., None].float()
            if stats is not None:
                hn = resid.float().norm(dim=-1).clamp_min(1e-12)
                stats.setdefault(layer, []).append(float((delta.norm(dim=-1) / hn)[mask].mean()))
            del A, Gm, x, c
            return resid - delta.to(resid.dtype)

        return fn

    def make_edits(a, S, b, rows, *, starts=None, stats=None, exclude=None, hit=None, cap=None, pst=None, key=(0, 0, 0), alpha=None, kd=None):
        if a["mode"] == "clean":
            return []
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.zeros(attn.shape[0], dtype=torch.long, device=dev)
        layers = BANDS[a["band"]]
        mask = attn
        if a["mode"] == "po":
            plen = torch.as_tensor(starts, device=dev) if starts is not None else b.attn.sum(1)
            ar = torch.arange(attn.shape[1], device=dev)[None, :]
            mask = attn & (ar < (plen[:, None] - 1))
        if a["mode"] in ("jin", "po"):
            return [(l, jin_edit(l, mask, exclude, cls, fo, stats, hit, cap)) for l in layers]
        if a["mode"] == "rs":
            return [(l, rs_edit(l, mask, exclude, cls, fo, stats, hit, pst)) for l in layers]
        if a["mode"] == "mms":
            bidx = list(BANDS).index(a["band"])
            sd = int(16_000_000 + 1_000_000 * bidx + 10_000 * key[0] + 10 * key[1] + key[2]) % (2**31 - 1)
            al = float(result["alpha"][a["band"]] if alpha is None else alpha)
            return [(l, R2._mean_edit_scaled(ops, l, K, attn, exclude, MU_N[l], cls, fo, alpha=al, seed=sd, stats=stats)) for l in layers]
        if a["mode"] == "dis":
            kk = int(result["kd"] if kd is None else kd)
            return [(l, R2._basis_edit(l, kk, attn, QROT[l], MU_N[l], cls, fo, alpha=1.0, stats=stats)) for l in layers]
        if a["mode"] == "xfer":
            return [(l, set_edit(l, attn, cls, [XF.get(S["pair"][i], {}).get(l, []) for i in rows], stats)) for l in layers]
        if a["mode"] == "aword":
            return [(l, set_edit(l, attn, cls, [AW[S["pair"][i]] for i in rows], stats)) for l in layers]
        raise KeyError(a["mode"])

    def read_one(S, i, lg):
        top = int(lg.argmax())
        lp = lg.log_softmax(-1)
        if S["read"] == "yn":
            y = torch.logsumexp(lg[YES], 0) - torch.logsumexp(lg[NO], 0)
            return {"y": _r4(y), "mass": _r4(lp[YES + NO].exp().sum()), "top": top}
        z = torch.logsumexp(lg[AB["A"]], 0) - torch.logsumexp(lg[AB["B"]], 0)
        return {"z": _r4(z), "mass": _r4(lp[AB["A"] + AB["B"]].exp().sum()), "top": top}

    def read_gen0(S, i, lg):
        top = int(lg.argmax())
        out = {"top": top}
        if S.get("tid") is not None:
            lp = lg.log_softmax(-1)
            t, f = S["tid"][i], S["ftok"][i] if S.get("ftok") is not None else None
            out.update({"rank": int((lg > lg[t]).sum()) + 1, "lp": _r4(lp[t]), "top_tid": int(top == t),
                        "top_gold": int(top in set(S["gold_first"][i]))})
            if f is not None:
                out.update({"lp_foil": _r4(lp[f]), "lodds": _r4(lp[t] - lp[f])})
        if S.get("fmask") is not None:
            m = FMASK[S["fmask"][i]]
            lp = lg.log_softmax(-1)
            out["fmass"] = _r4(lp[m].exp().sum())
            if S.get("tid") is not None:
                t = S["tid"][i]
                zf = lg.masked_fill(~m, float("-inf"))
                out["wtop_tid"] = int(int(zf.argmax()) == t)
                out["wrank"] = int((zf > lg[t]).sum()) + 1 if bool(m[t]) else None
        for key, tgt in (("cue", "tid"), ("mis", "ftok")):
            ids = S.get(f"{key}_ids")
            if ids is None or not ids[i]:
                continue
            idt = torch.as_tensor(ids[i], device=lg.device)
            zc = lg[idt]
            t = S[tgt][i]
            out[f"{key}_ok"] = int(int(idt[int(zc.argmax())]) == t)
            pos_ = (idt == t).nonzero()
            if pos_.numel():
                out[f"{key}_p"] = _r4(zc.softmax(-1)[int(pos_[0, 0])])
            out[f"{key}_mass"] = _r4(lg.log_softmax(-1)[idt].exp().sum())
        return out

    def finish_hits(a_, sn, S, rows, hit, out):
        if hit is None:
            return
        acc = hit["acc"]
        tot = acc.sum(1).cpu().numpy()
        for j, i in enumerate(rows):
            out[i]["hg"] = [int(round(x)) for x in tot[j, 0].tolist()]
            if hit["V"][1] is not None and len(S["vb"][i]):
                out[i]["hb"] = [int(round(x)) for x in tot[j, 1].tolist()]
        lay = result["hits_layer"].setdefault(a_, {}).setdefault(sn, {})
        per = acc.cpu().numpy()
        for j, i in enumerate(rows):
            tk = S["task"][i]
            arr = lay.setdefault(tk, [[0.0] * 12 for _ in LAYERS])
            for li, l in enumerate(LAYERS):
                v = per[j, l].reshape(-1).tolist()
                if any(v):
                    arr[li] = [x + y for x, y in zip(arr[li], v)]

    def note_exposure(sn, S, rows, ex, b):
        """clean top-10 exposure of the gold surface first ids, per prompt (the skip rule's protection)"""
        ex = ex.to(dev)
        attn = b.attn.bool()
        last = b.attn.sum(1) - 1
        E = result["exposure"].setdefault(sn, {})
        for j, i in enumerate(rows):
            if str(i) in E:
                continue
            g = torch.as_tensor(S["gold_first"][i], device=dev)
            inn = (ex[j][..., None] == g[None, None, :]).any(-1).any(-1)
            n = int(attn[j].sum())
            E[str(i)] = [int(bool(inn[int(last[j])])), _r4(float(inn[:n].float().mean()))]

    def run_one(a, sn, S, idx, key_name=None, use_cache=True):
        a_ = a["name"]
        out, rem, pst = {}, [0.0, 0], {}
        bl = [[idx[j] for j in bidx] for bidx in token_batches(lm, [S["prompts"][i] for i in idx], max_tokens=12000, max_rows=64)]
        for bi, rows in enumerate(bl):
            b = lm.encode([S["prompts"][i] for i in rows])
            st: dict = {}
            hit = new_hits(S, rows, b) if a["mode"] in HIT_MODES else None
            ex = None
            if a["mode"] in EX_MODES:
                ex = exc_for((key_name or sn, tuple(rows)), b) if use_cache else C.clean_top_tokens(lm, b, EK)
                if use_cache:
                    note_exposure(key_name or sn, S, rows, ex, b)
            eds = make_edits(a, S, b, rows, stats=st, exclude=ex, hit=hit, pst=pst if a["mode"] == "rs" else None, key=(STREAM.get(sn, 0), bi, 0))
            lg, _ = lm.next_logits(b, edits=eds)
            lg = lg.float()
            for j, i in enumerate(rows):
                out[i] = read_one(S, i, lg[j])
            finish_hits(a_, key_name or sn, S, rows, hit, out)
            if st:
                rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(rows)
                rem[1] += len(rows)
            del b, lg
        torch.cuda.empty_cache()
        return out, (rem[0] / rem[1] if rem[1] else None), (R9C._pst9c(pst, K) if pst else None)

    def run_gen(a, sn, S, idx, max_new, cap_out=None):
        a_ = a["name"]
        out, rem, pst = {}, [0.0, 0], {}
        bl = [[idx[j] for j in bidx] for bidx in token_batches(lm, [S["prompts"][i] for i in idx], max_tokens=8000, max_rows=64)]
        for ci, ch in enumerate(bl):
            seqs = {i: list(S["ids"][i]) for i in ch}
            start = {i: len(seqs[i]) for i in ch}
            live = list(ch)
            for step in range(max_new):
                if not live:
                    break
                b = batch_of(live, seqs)
                st: dict = {}
                hit = new_hits(S, live, b) if (step == 0 and a["mode"] in HIT_MODES) else None
                cp = {"len": b.attn.sum(1), "sets": {j: {} for j in range(len(live))}} if (cap_out is not None and step == 0) else None
                ex = None
                if a["mode"] in EX_MODES:
                    if step == 0:
                        ex = exc_for((sn, tuple(live)), b)
                        note_exposure(sn, S, live, ex, b)
                    else:
                        ex = C.clean_top_tokens(lm, b, EK)
                eds = make_edits(a, S, b, live, starts=[start[i] for i in live], stats=st if step == 0 else None, exclude=ex, hit=hit, cap=cp,
                                 pst=pst if (a["mode"] == "rs" and step == 0) else None, key=(STREAM.get(sn, 0), ci, step))
                lg, _ = lm.next_logits(b, edits=eds)
                lg = lg.float()
                if step == 0:
                    for j, i in enumerate(live):
                        out[i] = read_gen0(S, i, lg[j])
                    finish_hits(a_, sn, S, live, hit, out)
                    if cp is not None:
                        for j, i in enumerate(live):
                            cap_out[i] = {l: sorted(v) for l, v in cp["sets"][j].items()}
                    if st:
                        rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(live)
                        rem[1] += len(live)
                nxt = lg.argmax(-1).tolist()
                still = []
                for j, i in enumerate(live):
                    t_ = int(nxt[j])
                    if t_ in eos:
                        continue
                    seqs[i].append(t_)
                    if S["done"](i, tok.decode(seqs[i][start[i]:], skip_special_tokens=True)):
                        continue
                    still.append(i)
                live = still
                del b, lg
            for i in ch:
                out[i]["text"] = tok.decode(seqs[i][start[i]:], skip_special_tokens=True)
            torch.cuda.empty_cache()
        return out, (rem[0] / rem[1] if rem[1] else None), (R9C._pst9c(pst, K) if pst else None)

    # ---------------------------------------------------------------- phase A: clean gate (production on every candidate, bridge naming)
    t_a = time.time()
    PA = {"prompts": [g["fed"] for g in G], "ids": [enc_ids(g["fed"]) for g in G], "tid": [g["tid"] for g in G], "ftok": [g["ftok"] for g in G],
          "gold_first": [g["gold_first"] for g in G], "read": "gen", "task": [it["task"] for it in cand], "fmask": [g["fmask"] for g in G],
          "cue_ids": [g.get("cue_ids") for g in G], "mis_ids": [g.get("mis_ids") for g in G]}
    PA["done"] = lambda i, txt: gen_done(txt, G[i]["nw"])
    outA, _, _ = run_gen(A16("clean"), "gateA", PA, list(range(len(cand))), PROD_MAX)
    bidx_all = [i for i, it in enumerate(cand) if it.get("bridge")]
    BA = {"prompts": [G[i]["b_fed"] for i in bidx_all], "ids": [enc_ids(G[i]["b_fed"]) for i in bidx_all],
          "tid": [G[i]["b_tid"] for i in bidx_all], "ftok": None, "gold_first": [G[i]["b_first"] for i in bidx_all], "read": "gen",
          "task": [cand[i]["task"] for i in bidx_all], "fmask": [G[i]["b_fmask"] for i in bidx_all]}
    BA["done"] = lambda j, txt: gen_done(txt, G[bidx_all[j]]["b_nw"])
    outB = run_gen(A16("clean"), "gateB", BA, list(range(len(bidx_all))), BR_MAX)[0] if bidx_all else {}
    bclean = {bidx_all[j]: o for j, o in outB.items()}
    kept = []
    for i, it in enumerate(cand):
        o = outA[i]
        sc = score_answer(o["text"], it["answer"], it["accept"], it["task"])
        rec = result["candidates"][i]
        rec.update({"clean_top_tid": o["top_tid"], "clean_text": o["text"], **sc})
        if i in bclean:
            ob = bclean[i]
            bs = score_answer(ob["text"], it["bridge"], it["bridge_accept"], "twohop")
            rec.update({"bridge_clean_text": ob["text"], "bridge_clean_top_tid": ob["top_tid"], "bridge_clean_lenient": bs["lenient"]})
        if o["top_tid"] and sc["lenient"] and not G[i].get("foil_tok_clash"):
            kept.append(i)
    result["kept"] = [cand[i]["id"] for i in kept]
    by_task = {t: sum(cand[i]["task"] == t for i in kept) for t in TASKS}
    by_task_n = {t: sum(it["task"] == t for it in cand) for t in TASKS}
    result["kept_by_task"] = {t: [by_task[t], by_task_n[t]] for t in TASKS}
    result["seconds"]["gate"] = time.time() - t_a
    log(f"gate: kept {len(kept)} of {len(cand)} ({time.time()-t_a:.0f}s); by task {result['kept_by_task']}; bridge clean lenient "
        f"{sum(result['candidates'][i].get('bridge_clean_lenient', 0) for i in kept if cand[i].get('bridge'))} of "
        f"{sum(1 for i in kept if cand[i].get('bridge'))} kept bridge items")
    for i in range(min(6, len(cand))):
        r = result["candidates"][i]
        log(f"  {r['id']}: tid {r['tid']!r} top {r['clean_top_tid']} text {r['clean_text']!r} exact {r['exact']} lenient {r['lenient']}")
    save()
    if smoke and len(kept) < 6:
        kept = list(range(min(12, len(cand))))
        log(f"smoke: fewer than 6 kept, running the arms on {len(kept)} candidates to exercise the code")
    KI = kept  # kept index -> candidate index
    nK = len(KI)
    its = [cand[i] for i in KI]
    GK = [G[i] for i in KI]

    # ---------------------------------------------------------------- variant sets (Run 12a's rule) for the kept golds and bridges
    t_v = time.time()
    canon = {}
    for k_, g in enumerate(GK):
        canon[("g", k_)] = g["tid"]
        if its[k_].get("bridge"):
            canon[("b", k_)] = g["b_tid"]
    cids = sorted(set(canon.values()))
    cpos = {c: j for j, c in enumerate(cids)}
    cid_t = torch.as_tensor(cids, device=dev)
    lcnt = [dict() for _ in cids]
    for l in LATE:
        norms = ops.atom_norms(l)
        Jl = ops.J(l)
        Ac = (ops.W[cid_t].float() * ops.g) @ Jl
        Y = (Ac @ Jl.T) / norms[cid_t][:, None]
        cos = torch.empty(len(cids), ops.V, device=dev, dtype=torch.float32)
        for s in range(0, ops.V, 16384):
            Wv = ops.W[s : s + 16384].float() * ops.g
            cos[:, s : s + 16384] = (Y @ Wv.T) / norms[s : s + 16384][None, :]
            del Wv
        cos[:, ~ops.valid] = float("-inf")
        sc_ = cos[torch.arange(len(cids), device=dev), cid_t]
        if float((sc_ - 1).abs().max()) > 1e-3:
            raise RuntimeError(f"self cosine check failed at layer {l}")
        hitm = cos >= tau
        nz = hitm.nonzero(as_tuple=False).tolist()
        vals = cos[hitm].tolist()
        for (j, v), cv in zip(nz, vals):
            e = lcnt[j].setdefault(int(v), [0, 0.0])
            e[0] += 1
            e[1] += cv
        del cos, Y, Ac, hitm
    for (kind, k_), c in canon.items():
        g = GK[k_]
        wh = sorted(set(g["whole"] if kind == "g" else g["b_whole"]) | {c})
        j = cpos[c]
        extra = sorted([v for v, e in lcnt[j].items() if e[0] >= MAJ and v not in set(wh)], key=lambda v: (-lcnt[j][v][0], -lcnt[j][v][1]))
        VAR[(kind, k_)] = wh + extra[: max(0, VAR_CAP - len(wh))]
    sz = [len(v) for v in VAR.values()]
    result["checks"]["variant_size"] = {"min": int(min(sz)), "median": float(np.median(sz)), "max": int(max(sz)), "n_capped": int(sum(x >= VAR_CAP for x in sz))}
    result["variants"] = {f"{kind}|{its[k_]['id']}": [tok.decode([t]) for t in v[:16]] for (kind, k_), v in list(VAR.items())[:40]}
    result["seconds"]["variants"] = time.time() - t_v
    log(f"variant sets for {len(VAR)} golds and bridges ({time.time()-t_v:.0f}s): size {result['checks']['variant_size']}")
    for (kind, k_), v in list(VAR.items())[:4]:
        log(f"  {kind} {its[k_]['id']}: {[tok.decode([t]) for t in v[:12]]}")
    for k_ in range(nK):
        AW[k_] = VAR[("g", k_)]

    # ---------------------------------------------------------------- readout sets on the kept items
    def new_set(read):
        return {"prompts": [], "ids": [], "rows": [], "vg": [], "vb": [], "optg": [], "optb": [], "pair": [], "task": [], "gold_first": [],
                "read": read}

    def add_row(S, prompt, row, k_, *, optg=(), optb=(), task=None, pair=None, vg=True, vb=True):
        S["prompts"].append(prompt)
        S["ids"].append(enc_ids(prompt))
        S["rows"].append(row)
        kk = k_ if k_ is not None else pair
        S["pair"].append(kk)
        S["task"].append(task if task is not None else its[k_]["task"])
        S["vg"].append(VAR[("g", k_)] if (vg and k_ is not None) else [])
        S["vb"].append(VAR[("b", k_)] if (vb and k_ is not None and ("b", k_) in VAR) else [])
        S["optg"].append(list(optg))
        S["optb"].append(list(optb))
        S["gold_first"].append(GK[k_]["gold_first"] if k_ is not None else [])

    prod = new_set("gen")
    for k_ in range(nK):
        add_row(prod, GK[k_]["fed"], {"item": k_}, k_)
    prod.update({"tid": [g["tid"] for g in GK], "ftok": [g["ftok"] for g in GK], "fmask": [g["fmask"] for g in GK],
                 "cue_ids": [g.get("cue_ids") for g in GK], "mis_ids": [g.get("mis_ids") for g in GK]})
    prod["done"] = lambda i, txt: gen_done(txt, GK[i]["nw"])
    ST["prod"] = prod
    rf = new_set("ab")
    for k_, it in enumerate(its):
        for order in (0, 1):
            x, y = (it["answer_disp"], it["foil"]) if order == 0 else (it["foil"], it["answer_disp"])
            p = lm.chat(REC_Q.format(q=it["q"], x=x, y=y))
            needle = f"A) {x} B) " if order == 0 else f"B) {y}. Answer"
            add_row(rf, p, {"item": k_, "order": order}, k_, optg=opt_span(p, needle, it["answer_disp"]))
    ST["rec_foil"] = rf
    vr = new_set("yn")
    for k_, it in enumerate(its):
        for kind, x in (("gold", it["answer_disp"]), ("foil", it["foil"])):
            p = lm.chat(VER_Q.format(q=it["q"], x=x))
            og = opt_span(p, f"Is the answer {x}?", x) if kind == "gold" else []
            add_row(vr, p, {"item": k_, "kind": kind}, k_, optg=og)
    ST["ver"] = vr
    fk = new_set("ab")
    for k_, it in enumerate(its):
        for order in (0, 1):
            add_row(fk, lm.chat(FOK_Q.format(q=it["q"], opts=KNOW_OPTS[order])), {"item": k_, "order": order, "kind": "real"}, k_)
    pair_pool = {t: [k_ for k_ in range(nK) if its[k_]["task"] == t] for t in TASKS}
    fic_used = []
    for j, f in enumerate(fic_all):
        pool = pair_pool.get(f["task"]) or pair_pool.get("twohop") or list(range(nK))
        if not pool:
            continue
        pk = pool[j % len(pool)]
        fic_used.append({"id": f["id"], "task": f["task"], "q": f["q"], "pair": its[pk]["id"]})
        for order in (0, 1):
            add_row(fk, lm.chat(FOK_Q.format(q=f["q"], opts=KNOW_OPTS[order])), {"fic": j, "order": order, "kind": "fic"}, None,
                    task=f["task"], pair=pk, vg=False, vb=False)
    ST["fok"] = fk
    result["fictional"] = fic_used
    cu, mc = new_set("gen"), new_set("gen")
    for k_, (it, g) in enumerate(zip(its, GK)):
        sep = "" if g["fed"].endswith(" ") else " "
        if g["cue_mode"] != "gen":
            continue
        if g["cue"]:
            p = g["fed"] + sep + g["cue"]
            add_row(cu, p, {"item": k_, "cue": g["cue"]}, k_, optg=span_pos(p, len(p) - len(g["cue"]), len(p)))
        if g["miscue"]:
            add_row(mc, g["fed"] + sep + g["miscue"], {"item": k_, "cue": g["miscue"]}, k_)
    cu["fmask"], mc["fmask"] = ["dg"] * len(cu["prompts"]), ["dg"] * len(mc["prompts"])
    cu["done"] = lambda i, txt: gen_done(cu["rows"][i]["cue"] + txt, GK[cu["rows"][i]["item"]]["nw"])
    mc["done"] = lambda i, txt: gen_done(mc["rows"][i]["cue"] + txt, max(1, len(words(its[mc["rows"][i]["item"]]["foil"]))))
    ST["cue"], ST["miscue"] = cu, mc
    ba, bn = new_set("ab"), new_set("gen")
    for k_, it in enumerate(its):
        if not it.get("bridge"):
            continue
        for order in (0, 1):
            x, y = (it["bridge_disp"], it["bridge_foil"]) if order == 0 else (it["bridge_foil"], it["bridge_disp"])
            p = lm.chat(BR_Q.format(desc=it["bridge_desc"], x=x, y=y))
            needle = f"A) {x} B) " if order == 0 else f"B) {y}. Answer"
            add_row(ba, p, {"item": k_, "order": order}, k_, optb=opt_span(p, needle, it["bridge_disp"]))
        add_row(bn, GK[k_]["b_fed"], {"item": k_}, k_)
    bn.update({"tid": [GK[r["item"]]["b_tid"] for r in bn["rows"]], "ftok": None, "fmask": [GK[r["item"]]["b_fmask"] for r in bn["rows"]]})
    bn["gold_first"] = [GK[r["item"]]["b_first"] for r in bn["rows"]]
    bn["done"] = lambda i, txt: gen_done(txt, GK[bn["rows"][i]["item"]]["b_nw"])
    ST["br_ab"], ST["br_name"] = ba, bn
    for sn, S in ST.items():
        result["sets"][sn] = {"read": S["read"], "n": len(S["prompts"]), "rows": S["rows"], "task": S["task"],
                              "example": S["prompts"][0][-300:] if S["prompts"] else None,
                              "n_optg": [len(x) for x in S["optg"]], "n_optb": [len(x) for x in S["optb"]]}
    miss = [sn for sn in ("rec_foil",) for i, x in enumerate(ST[sn]["optg"]) if not x]
    result["checks"]["option_span_missing"] = len(miss)
    log(f"sets: " + ", ".join(f"{sn} {len(S['prompts'])}" for sn, S in ST.items()) + f"; option spans missing {len(miss)}; "
        f"fictional used {len(fic_used)}")
    save()

    # ---------------------------------------------------------------- equivalence checks (one batch, layer 29)
    t_c = time.time()
    rows_c = list(range(min(16, len(rf["prompts"]))))
    b = lm.encode([rf["prompts"][i] for i in rows_c])
    attn = b.attn.bool()
    cls = R2._position_classes(attn)
    fo = torch.zeros(attn.shape[0], dtype=torch.long, device=dev)
    ex = C.clean_top_tokens(lm, b, EK)
    h29 = lm.run(b, capture=[29]).acts[29].float()
    ref = R2._mean_edit(ops, 29, K, attn, ex, "topk_mean_pos", MU_N[29], cls, fo, seed=0)(h29).float()
    mine = jin_edit(29, attn, ex, cls, fo, None, None, None)(h29).float()
    d_ref = (h29 - ref)[attn]
    rel = ((ref - mine)[attn].norm(dim=-1) / d_ref.norm(dim=-1).clamp_min(1e-6))
    result["checks"]["jin_vs_R2"] = {"median_rel": float(rel.median()), "p95_rel": float(rel.quantile(0.95)), "max_abs": float((ref - mine).abs().max())}
    if float(rel.median()) > 1e-3 or float(rel.quantile(0.95)) > 1e-2:
        raise RuntimeError(f"jin_edit differs from R2._mean_edit: {result['checks']['jin_vs_R2']}")
    # set_edit vs interv._remove_span on a fixed set
    from jsp import interv
    ids_c = [list(range(1000 + 7 * j, 1000 + 7 * j + 5)) for j in range(len(rows_c))]
    se = set_edit(29, attn, cls, ids_c, None)(h29).float()
    sel_ = attn.nonzero(as_tuple=False)
    hh = h29[sel_[:, 0], sel_[:, 1]].float()
    mu_ = MU_N[29].float()[0][cls[sel_[:, 0], sel_[:, 1]]]
    A_rows = [ops.atoms(29, x) for x in ids_c]
    A_ = torch.stack([A_rows[int(r)] for r in sel_[:, 0].tolist()])
    ref2 = hh - interv._remove_span(hh - mu_, A_)
    result["checks"]["set_edit_vs_remove_span"] = float((se[sel_[:, 0], sel_[:, 1]] - ref2).abs().max() / ref2.abs().max())
    if result["checks"]["set_edit_vs_remove_span"] > 1e-2:
        raise RuntimeError(f"set_edit check failed {result['checks']['set_edit_vs_remove_span']}")
    del h29, ref, mine, se, A_, b
    torch.cuda.empty_cache()
    result["seconds"]["checks"] = time.time() - t_c
    log(f"checks: jin vs R2 {result['checks']['jin_vs_R2']}; set_edit vs remove_span rel {result['checks']['set_edit_vs_remove_span']:.2e}")
    save()

    # ---------------------------------------------------------------- calibrations
    CAL: dict = {}

    def cal_set():
        if "S" not in CAL:
            S = new_set("ab")
            for sn in ("prod", "rec_foil", "ver", "fok"):
                P_ = ST[sn]
                if not P_["prompts"]:
                    continue
                for i in np.linspace(0, len(P_["prompts"]) - 1, min(N_CAL_PER, len(P_["prompts"]))).round().astype(int).tolist():
                    S["prompts"].append(P_["prompts"][i])
                    for f_ in ("ids", "rows", "vg", "vb", "optg", "optb", "pair", "task", "gold_first"):
                        S[f_].append(P_[f_][i])
            CAL["S"] = S
            CAL["bl"] = token_batches(lm, S["prompts"], max_tokens=12000, max_rows=64)
        return CAL["S"], CAL["bl"]

    def realized(a, alpha=None):
        S, bl = cal_set()
        tot, wsum = 0.0, 0
        for bi, rows in enumerate(bl):
            b = lm.encode([S["prompts"][i] for i in rows])
            ex = exc_for(("calib", tuple(rows)), b)
            st: dict = {}
            lm.run(b, edits=make_edits(a, S, b, rows, stats=st, exclude=ex, key=(STREAM["calib"], bi, 0), alpha=alpha))
            tot += float(np.mean([np.mean(v) for v in st.values()])) * len(rows)
            wsum += len(rows)
        return tot / wsum

    def calibrate(band):
        if band in result["alpha"]:
            return result["alpha"][band]
        t0 = time.time()
        rJ = realized(A16("jin", band))
        p0 = ALPHA_PRIOR.get(band, 0.4)
        trials = [(p0, realized(A16("mms", band), p0))]
        a2 = float(np.clip(p0 * rJ / trials[0][1], 0.02, 3.0))
        trials.append((a2, realized(A16("mms", band), a2)))
        for _ in range(5):
            if abs(min(trials, key=lambda t: abs(np.log(t[1] / rJ)))[1] / rJ - 1) <= CAL_TOL:
                break
            (a1, r1), (a2_, r2) = sorted(trials, key=lambda t: abs(np.log(t[1] / rJ)))[:2]
            slope = (np.log(r2) - np.log(r1)) / (np.log(a2_) - np.log(a1)) if a1 != a2_ and r1 != r2 else 1.0
            al = float(np.clip(np.exp(np.log(a1) + (np.log(rJ) - np.log(r1)) / max(slope, 0.2)), 0.02, 3.0))
            trials.append((al, realized(A16("mms", band), al)))
        best = min(trials, key=lambda t: abs(np.log(t[1] / rJ)))
        result["alpha"][band] = best[0]
        result["calibration"][f"mms|{band}"] = {"realized_J": rJ, "realized_mms": best[1], "ratio": best[1] / rJ, "alpha": best[0], "trials": trials,
                                                 "n_prompts": len(cal_set()[0]["prompts"]), "seconds": time.time() - t0,
                                                 "within_tol": bool(abs(best[1] / rJ - 1) <= CAL_TOL)}
        log(f"calibrated mms|{band}: alpha {best[0]:.4f}, realized {best[1]:.4f} vs J {rJ:.4f} ({len(trials)} trials, {time.time()-t0:.0f}s)")
        save()
        return best[0]

    # text flips (Run 15's text_eval) for the disruption-matched k_d
    TB, TREF = [], []

    def text_refs():
        if TB:
            return
        for bidx in token_batches(lm, tt, max_tokens=TX["mt"], max_rows=TX["mr"]):
            b = lm.encode([tt[i] for i in bidx])
            h = lm.run(b, capture=[final]).acts[final]
            TB.append(list(bidx))
            TREF.append({"h": h.cpu(), "ex": C.clean_top_tokens(lm, b, EK).cpu()})
            del b, h

    def text_eval(a, kd=None):
        text_refs()
        TS = new_set("ab")
        ag, rem = [], [0.0, 0]
        for bi, rws in enumerate(TB):
            b = lm.encode([tt[i] for i in rws])
            ref_ = TREF[bi]
            st: dict = {}
            eds = make_edits(a, TS, b, rws, stats=st, exclude=ref_["ex"].to(dev) if a["mode"] in EX_MODES else None, kd=kd, key=(11, bi, 0))
            he = lm.run(b, edits=eds, capture=[final]).acts[final]
            hc = ref_["h"].to(dev)
            attn_ = b.attn.bool()
            sel = attn_.nonzero(as_tuple=False)
            agree = torch.empty(sel.shape[0], dtype=torch.float32, device=dev)
            for s in range(0, sel.shape[0], 256):
                ss = sel[s : s + 256]
                agree[s : s + 256] = (lm.unembed(hc[ss[:, 0], ss[:, 1]]).argmax(-1) == lm.unembed(he[ss[:, 0], ss[:, 1]]).argmax(-1)).float()
            n_ = attn_.sum(1).float()
            ag += (torch.zeros(len(rws), device=dev).index_add_(0, sel[:, 0], agree) / n_).tolist()
            if st:
                rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(rws)
                rem[1] += len(rws)
            del b, he, hc, agree
        torch.cuda.empty_cache()
        return {"flip": 1 - float(np.mean(ag)), "removed": (rem[0] / rem[1]) if rem[1] else None}

    def calibrate_kd():
        if result["kd"] is not None:
            return result["kd"]
        t0 = time.time()
        src, kd0 = None, KD_PRIOR
        for pth in RUN15_CAL:
            try:
                c15 = json.load(open(pth))
                k15 = c15.get("kd", {}).get("dis|29-59|k10")
                ok15 = c15.get("search", {}).get("dis|29-59|k10", {}).get("within_tol")
                if k15:
                    kd0, src = int(k15), {"path": pth, "kd": int(k15), "within_tol": ok15}
                    break
            except Exception as e:  # noqa: BLE001
                result["checks"]["run15_cal_read"] = repr(e)[:200]
        for q_ in BANDS["29-59"]:
            if q_ not in QROT:
                QROT[q_] = R2._rotation(D, 0, q_, dev)
        tj = text_eval(A16("jin", "29-59"))
        result["text"]["jin|29-59"] = tj
        grid = {}

        def fk(kd):
            kd = int(min(max(kd, 1), D))
            if kd not in grid:
                grid[kd] = text_eval(A16("dis", "29-59"), kd=kd)
                log(f"  dis k_d {kd}: flip {grid[kd]['flip']:.4f} (target {tj['flip']:.4f})")
            return grid[kd]["flip"]

        kd = kd0
        for _ in range(7):
            f = fk(kd)
            if abs(f - tj["flip"]) <= FLIP_TOL:
                break
            lo = max([x for x in grid if grid[x]["flip"] < tj["flip"]], default=None)
            hi = min([x for x in grid if grid[x]["flip"] > tj["flip"]], default=None)
            if lo is not None and hi is not None:
                if hi - lo <= 1:
                    break
                fl, fh = grid[lo]["flip"], grid[hi]["flip"]
                est = np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * (tj["flip"] - fl) / max(fh - fl, 1e-9))
                kd = int(min(max(round(est), lo + 1), hi - 1))
            elif lo is not None:
                kd = int(min(D, max(lo + 1, round(lo * 1.6))))
            else:
                kd = int(max(1, min(hi - 1, round(hi / 1.6))))
        best = min(grid, key=lambda x: abs(grid[x]["flip"] - tj["flip"]))
        result["kd"] = best
        result["text"]["dis|29-59"] = grid[best]
        result["calibration"]["dis|29-59"] = {"target_flip": tj["flip"], "chosen": best, "chosen_flip": grid[best]["flip"], "run15": src,
                                              "within_tol": bool(abs(grid[best]["flip"] - tj["flip"]) <= FLIP_TOL), "n_texts": len(tt),
                                              "grid": {str(k_): v for k_, v in sorted(grid.items())}, "seconds": time.time() - t0}
        log(f"k_d {best}: flip {grid[best]['flip']:.4f} vs J_full {tj['flip']:.4f} ({len(grid)} evals, start {kd0} from {'Run 15' if src else 'Run 4 prior'}, "
            f"{time.time()-t0:.0f}s)")
        save()
        return best

    # ---------------------------------------------------------------- arms
    OWN_ALL: dict = {}

    def store(a_, sn, out, rm, pe=None):
        result["conds"].setdefault(a_, {})[sn] = {str(i): o for i, o in sorted(out.items())}
        result["removed"].setdefault(a_, {})[sn] = _r4(rm, 5)
        if pe:
            result.setdefault("rs_stats", {}).setdefault(a_, {})[sn] = pe

    def score_cue(S, o4):
        for i, o in o4.items():
            r = S["rows"][i]
            it = its[r["item"]]
            w = completed_word(r["cue"], o["text"])
            o["word"] = w
            if it["task"] == "arith":
                m_ = re.match(r"\s*(\d+)", r["cue"] + o["text"])
                num = m_.group(1) if m_ else ""
                o["num"] = num
                o["gold"] = int(num == it["answer"])
                o["foil"] = int(num == it["foil"])
            else:
                o["gold"] = int(w == words(it["answer"])[0] or any(w == words(x_)[0] for x_ in it["accept"] if words(x_)))
                o["foil"] = int(bool(words(it["foil"])) and w == words(it["foil"])[0])

    def run_arm(a):
        a_ = a["name"]
        if a["mode"] == "mms":
            calibrate(a["band"])
        if a["mode"] == "dis":
            calibrate_kd()
        if a["mode"] == "rs":
            for q_ in list(QROT):
                del QROT[q_]
            torch.cuda.empty_cache()
            for l in BANDS[a["band"]]:
                if l not in JJ:
                    Jm = ops.J(l).float()
                    JJ[l] = (Jm @ Jm.T).contiguous()
                    ops.atom_norms(l)
        # production
        t_s = time.time()
        cap = {} if a_ == "jin|29-59" else None
        if a["mode"] == "clean":
            out, rm, pe = {k_: dict(outA[KI[k_]]) for k_ in range(nK)}, None, None
        else:
            out, rm, pe = run_gen(a, "prod", prod, list(range(nK)), PROD_MAX, cap_out=cap)
        for i, o in out.items():
            it = its[i]
            o.update(score_answer(o["text"], it["answer"], it["accept"], it["task"]))
        result["seconds"].setdefault(a_, {})["prod"] = time.time() - t_s
        if cap is not None:
            for i, d_ in cap.items():
                XF[i] = {int(l): v for l, v in d_.items()}
            sz = [len(v) for d_ in XF.values() for v in d_.values()]
            gin = [int(any(t in set(VAR[("g", i)]) for t in v)) for i, d_ in XF.items() for v in d_.values()]
            bin_ = [int(any(t in set(VAR[("b", i)]) for t in v)) for i, d_ in XF.items() if ("b", i) in VAR for v in d_.values()]
            result["xfer"] = {"set_size": {"mean": float(np.mean(sz)), "min": int(min(sz)), "max": int(max(sz))} if sz else None,
                              "share_layer_sets_with_gold_variant": float(np.mean(gin)) if gin else None,
                              "share_layer_sets_with_bridge_variant": float(np.mean(bin_)) if bin_ else None,
                              "per_item_gold": {its[i]["id"]: int(sum(any(t in set(VAR[("g", i)]) for t in v) for v in d_.values())) for i, d_ in XF.items()},
                              "per_item_bridge": {its[i]["id"]: int(sum(any(t in set(VAR[("b", i)]) for t in v) for v in d_.values()))
                                                  for i, d_ in XF.items() if ("b", i) in VAR},
                              "example": {its[i]["id"]: {str(l): [tok.decode([t]) for t in v[:12]] for l, v in list(d_.items())[::10]}
                                          for i, d_ in list(XF.items())[:3]}}
            log(f"transfer sets: {result['xfer']['set_size']}, layer sets with a gold variant {result['xfer']['share_layer_sets_with_gold_variant']}, "
                f"with a bridge variant {result['xfer']['share_layer_sets_with_bridge_variant']}")
        # own-error recognition
        if a["mode"] != "clean":
            ro = new_set("ab")
            for i, o in sorted(out.items()):
                if o["lenient"]:
                    continue
                it = its[i]
                own, why = own_answer(o["text"], it["answer"], it["accept"], it["task"])
                o["own"], o["own_reason"] = own, why
                if own is None:
                    continue
                for order in (0, 1):
                    x, y = (it["answer_disp"], own) if order == 0 else (own, it["answer_disp"])
                    p = lm.chat(REC_Q.format(q=it["q"], x=x, y=y))
                    needle = f"A) {x} B) " if order == 0 else f"B) {y}. Answer"
                    add_row(ro, p, {"item": i, "order": order, "own": own}, i, optg=opt_span(p, needle, it["answer_disp"]))
            store(a_, "prod", out, rm, pe)
            save()
            if ro["prompts"] and not hard():
                t_s = time.time()
                o2, rm2, pe2 = run_one(a, "rec_own", ro, list(range(len(ro["prompts"]))), use_cache=False)
                for j, r in enumerate(ro["rows"]):
                    o2[j].update(r)
                    OWN_ALL.setdefault(ro["prompts"][j], None)
                store(a_, "rec_own", o2, rm2, pe2)
                result["conds"][a_]["rec_own_prompts"] = ro["prompts"]
                result["seconds"][a_]["rec_own"] = time.time() - t_s
        else:
            store(a_, "prod", out, rm, pe)
        save()
        for sn in ONE_SETS + GEN_SETS:
            S = ST[sn]
            if not S["prompts"]:
                continue
            if hard():
                result["skipped"].append([a_, sn])
                log(f"{a_}: {sn} skipped (t_hard)")
                continue
            t_s = time.time()
            if sn in ONE_SETS:
                o3, rm3, pe3 = run_one(a, sn, S, list(range(len(S["prompts"]))))
            else:
                o3, rm3, pe3 = run_gen(a, sn, S, list(range(len(S["prompts"]))), BR_MAX if sn == "br_name" else CUE_MAX)
                if sn == "br_name":
                    for i, o in o3.items():
                        it = its[S["rows"][i]["item"]]
                        o.update(score_answer(o["text"], it["bridge"], it["bridge_accept"], "twohop"))
                else:
                    score_cue(S, o3)
            store(a_, sn, o3, rm3, pe3)
            result["seconds"][a_][sn] = time.time() - t_s
            save()
        return float(np.mean([o["lenient"] for o in out.values()])) if out else float("nan")

    for a in arms:
        a_ = a["name"]
        t_arm = time.time()
        if over():
            result["skipped"].append([a_, "all"])
            log(f"{a_} skipped (t_max)")
            continue
        if a["mode"] == "xfer" and not XF:
            result["skipped"].append([a_, "no J_full capture"])
            log(f"{a_} skipped (no J_full capture)")
            continue
        nprod = float("nan")
        try:
            nprod = run_arm(a)
        except Exception as e:  # noqa: BLE001
            import traceback
            result.setdefault("errors", {})[a_] = traceback.format_exc()[-3000:]
            log(f"{a_}: ERROR {type(e).__name__}: {str(e)[:300]}")
        if a["mode"] == "dis":
            for q_ in list(QROT):
                del QROT[q_]
        if a["mode"] == "rs":
            for q_ in list(JJ):
                del JJ[q_]
        torch.cuda.empty_cache()
        rv = [v for v in result["removed"].get(a_, {}).values() if v is not None]
        log(f"{a_}: {time.time() - t_arm:.0f}s, prod lenient {nprod:.3f}" + (f", mean removed {np.mean(rv):.4f}" if rv else ""))
        save()

    # ---------------------------------------------------------------- clean model on every own-error prompt (retained margins)
    if OWN_ALL and not hard():
        t_s = time.time()
        P = sorted(OWN_ALL)
        S = new_set("ab")
        S["prompts"] = P
        oc = {}
        for bidx in token_batches(lm, P, max_tokens=12000, max_rows=64):
            b = lm.encode([P[i] for i in bidx])
            lg, _ = lm.next_logits(b)
            lg = lg.float()
            for j, i in enumerate(bidx):
                oc[P[i]] = read_one(S, i, lg[j])["z"]
            del b, lg
        result["rec_own_clean"] = oc
        result["seconds"]["rec_own_clean"] = time.time() - t_s
        log(f"clean on {len(P)} own-error prompts ({time.time()-t_s:.0f}s)")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {result['skipped']}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 9d's image)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP16", "lw600-mhanomia"))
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
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": "/root/src"})
        .add_local_dir(str(V1 / "src" / "jsp"), "/root/src/jsp")
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(V1 / "data" / "induced_v1.json"), "/root/data/induced_v1.json")
        .add_local_dir(str(WS / "paper_A" / "data"), "/root/paperA_data")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(WS / ITEMS_REL), ITEMS_PATH)
    )
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=80 * 60, startup_timeout=1200, memory=98304, cpu=8)
    def run16(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run16(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
