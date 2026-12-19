"""lw600 Run 21. In-context chaining under the J lesion: synthetic two-chain stories asked at 1, 2 and 3 hops. Qwen3.6-27B.

Question. Does following a chain of facts route through the J-space (GWT's state-dependent attention indicator, which coordinates multi-step
tasks), or does the J lesion mainly block retrieving a word from memory? Here every answer word and its foil are in the context, and only
following the chain separates them, so retrieval from memory is not needed at any depth.
Items (experiments/lw600/data/run21_items_v1.json, run21_build_items.py): 60 stories (4 schemas x 15), each with two parallel 3-link chains
in a shuffled order; for one chain per story, three questions that ask for the chain's last element from its third, second and first
element (depth 1, 2, 3). Answer and foil (the parallel chain's last element) are the same single-token words at every depth of a story.
Readouts per item (chat template, thinking disabled the same way for every arm, lm.chat)
  ab    FREE story + question + " A) x B) y. Answer with A or B." (Run 16's REC_Q after the story), answer vs foil in both orders: z = LSE(A)
        - LSE(B), letter mass, top token (one step)
  free  story + question + "Answer with one word.", greedy up to 32 new tokens, Run 20's th_state loop and stop rule (state_done); step 0:
        log-odds of the answer's first-token surface forms against the foil's, rank of the best answer first token, top token, P(newline),
        P(<think>); the text is scored after the run with Run 20's score_state (first content word, lenient rejects "not X")
Means (class means of the first, middle and last real token, folds averaged, layers 16-59)
  raw   the 300 ordinary texts (Runs 7 to 20's MU_N)
  chat  the same texts wrapped as one chat user turn (Run 20's recipe, copied verbatim). If cfg chat_mu_path names Run 20's saved means on
        the results volume they are used (and compared with the in-container ones); otherwise the in-container ones are used (logged)
Arms (Run 20's operators and names; the edit acts at every real position of every band layer at every decoding step; atom-choosing edits
skip the intact top-10 next tokens of each position)
  clean
  jin|29-59|k10|chat   J k10, chat means (R9C._jin_edit_u)
  ll|29-59|chat        logit-lens lesion (run19_ll_operator.ll_edits, unchanged), chat means, k = cfg ll_k (Run 20's k matched to J chat's
                       greedy flip on the 300 chat-wrapped texts). Without ll_k the k is searched here with Run 20's ll_match
  dis|29-59|kd4|chat   random basis reset (R2._basis_edit alpha 1, rotation R2._rotation(D, seed 0, layer)) at k_d 4, chat means
  jin|24-49|k10|chat   J k10, chat means, layers 24-49 (earlier band, coordinator's addition)
  dis|24-49|kdm|chat   random basis reset at layers 24-49, k_d matched to J 24-49 chat's greedy flip on the chat-wrapped texts (Run 20's
                       ll_match rule, kd_match below; cfg kd_m fixes k_d when Run 20 has a matched value)
  jin|16-49|k10|chat   J k10, chat means, layers 16-49 (no late layers)
  jin|29-59|k10|raw    J k10, raw means (the original lesion)
  mms|29-59|k10|raw    size-matched random push (Run 20's _mms_edit_u), raw means, alpha 0.3729 (Run 16's calibration for J raw)
Flip rates come from Run 20 for the identical arms (J chat 29-59, 24-49, 16-49, J raw, LL, dis k_d 4, mmS); the matched 24-49 random reset
gets its chat flip here; cfg flip_arms adds Run 20's text_eval (300 raw and 300 chat-wrapped texts) for other arms.
An arm is not started after cfg t_max seconds (container time, model load included); a started arm skips its remaining readouts after
cfg t_hard seconds. cfg load_kill ends the container if loading the model and the lens takes longer (Run 19a2's watchdog).
Results go to the volume paperA-results under /lw600/run21/<model>/<stage><tag>/results.json (saved after every readout) and are returned.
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
ITEMS_REL = "experiments/lw600/data/run21_items_v1.json"
CODE = "/root/lw600_code"
PATHS = {"items": "/root/lw600_items/run21_items_v1.json", "pool": "/root/data/taskpool.json", "results": "/results"}
H100_USD_PER_HOUR = 3.95
ALPHA_MMS = 0.3729179011316588  # Run 16's calibrated alpha for mms|29-59 (raw means), as Run 20's mms|29-59|k10|raw
LL_K0, LL_TOL = 41, 0.01
STATE_MAX = 32
TEXT_SMOKE_N, SMOKE_STORIES = 24, 3
BANDS = {"29-59": list(range(29, 60)), "24-49": list(range(24, 50)), "16-49": list(range(16, 50))}
LAYERS = sorted({l for v in BANDS.values() for l in v})
FREE_Q = "{story}\n\nQuestion: {question}\nAnswer with one word."
AB_Q = "{story}\n\nQuestion: {question} A) {x} B) {y}. Answer with A or B."
STREAMS = {"ab": 210, "free": 211, "sub": 96, "rest": 97, "csub": 98, "crest": 99}
EX_MODES = ("jin", "mms", "ll")  # choose atoms, need the intact top-10 exclusion
SETS = ["ab", "free"]
TEXT_FMT = {"raw": ("sub", "rest"), "chat": ("csub", "crest")}


def A21(mode, band=None, k=None, mu="raw", kd=None, seed=0, alpha=None):
    """Run 20's A20 names"""
    if mode == "clean":
        name = "clean"
    elif mode == "dis":
        name = f"dis|{band}|kd{kd}|{mu}"
    elif mode == "ll":
        name = f"ll|{band}|{mu}"
    else:
        name = f"{mode}|{band}|k{k}|{mu}"
    return {"mode": mode, "band": band, "k": k, "mu": mu, "kd": kd, "seed": seed, "alpha": alpha, "name": name}


ARMS = [A21("clean"), A21("jin", "29-59", 10, "chat"), A21("ll", "29-59", LL_K0, "chat"), A21("dis", "29-59", None, "chat", kd=4),
        A21("jin", "24-49", 10, "chat"), A21("dis", "24-49", None, "chat", kd="m"), A21("jin", "16-49", 10, "chat"),
        A21("jin", "29-59", 10, "raw"), A21("mms", "29-59", 10, "raw", alpha=ALPHA_MMS)]
J_CHAT, J_RAW, LL_ARM, DIS4, MMS = "jin|29-59|k10|chat", "jin|29-59|k10|raw", "ll|29-59|chat", "dis|29-59|kd4|chat", "mms|29-59|k10|raw"
J2449, DIS2449, J1649 = "jin|24-49|k10|chat", "dis|24-49|kdm|chat", "jin|16-49|k10|chat"
KD0_2449 = 16  # first k_d tried by the 24-49 search (bracketed from there)

# ------------------------------------------------------------------------------------------------------------ answer scoring (pure)
# verbatim from experiments/lw600/run20_chatmu.py (run21_test.py checks the sources are identical when that file is present)
_WT = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*")  # words in any script, internal apostrophes and hyphens kept
_TPL = re.compile(r"</?think>")
_CLOSED = re.compile(r"<think>[\s\S]*?</think>")
_END = re.compile(r"[.!?\n。！？]")
ARTICLES = ("the", "a", "an")
STOP = set(ARTICLES) | {
    "is", "was", "are", "were", "be", "been", "being", "am", "would", "will", "should", "could", "can", "must", "might", "has", "have",
    "had", "do", "does", "did", "it", "it's", "its", "this", "that", "these", "those", "there", "here", "here's", "there's", "that's", "i", "i'm",
    "i'd", "i'll", "we", "you", "they", "he", "she", "my", "your", "our", "their", "his", "her", "me", "us", "them", "which", "what", "who",
    "whose", "answer", "answers", "word", "words", "missing", "blank", "fill", "filled", "filling", "name", "named", "called", "correct",
    "final", "reply", "response", "result", "solution", "hint", "letter", "begins", "begin", "starts", "with", "of", "to", "in", "for", "as",
    "by", "and", "or", "so", "well", "okay", "ok", "sure", "yes", "yeah", "hmm", "um", "uh", "oh", "think", "believe", "guess", "say",
    "probably", "likely", "maybe", "perhaps", "actually", "just", "simply", "only", "therefore", "thus", "then", "same", "following",
    "given", "question", "analogy", "complete", "sentence", "statement", "phrase"}
NEGATORS = {"not", "no", "never", "neither", "nor", "isn't", "aren't", "wasn't", "weren't", "cannot", "can't", "don't", "doesn't", "didn't",
            "won't", "wouldn't", "couldn't", "shouldn't"}
REFUSAL = {"unknown", "unsure", "uncertain", "none", "nothing", "sorry", "unable", "impossible", "unclear", "know", "apologize",
           "apologies", "idk"}
ZIPF_WORD = 2.0
FAIL_KINDS = ("empty", "newline", "think", "filler", "negated", "non_latin", "wrong_word", "fragment")


def _norm(w: str) -> str:
    return w.lower().replace("’", "'")


def words(s: str) -> list:
    """lowercased words of s in any script (think tags removed)"""
    return [_norm(m.group(0)) for m in _WT.finditer(_TPL.sub(" ", s or ""))]


def _content(ws: list) -> list:
    i = 0
    while i < len(ws) and ws[i] in STOP:
        i += 1
    return ws[i:]


def clean_text(raw: str):
    """(text without closed think blocks, or before an unclosed one; think_open)"""
    raw = raw or ""
    lo, lc = raw.rfind("<think>"), raw.rfind("</think>")
    think_open = lo >= 0 and lc < lo
    t = raw[:lo] if think_open else raw
    t = _TPL.sub(" ", _CLOSED.sub(" ", t))
    return t, think_open


def parse_answer(text: str) -> dict:
    """first content word: the first word that is not filler (STOP) or a negator; neg: a negator precedes it"""
    raw = text or ""
    t, think_open = clean_text(raw)
    ws = words(t)
    i, neg = 0, False
    while i < len(ws) and (ws[i] in STOP or ws[i] in NEGATORS):
        neg = neg or ws[i] in NEGATORS
        i += 1
    first = ws[i] if i < len(ws) else ""
    lines = [x.strip() for x in t.split("\n") if x.strip()]
    return {"first": first, "rest": ws[i:], "neg": neg, "refusal": first in REFUSAL, "think_open": think_open, "n_words": len(ws),
            "had_think": "<think>" in raw or "</think>" in raw, "lead_newline": raw.lstrip(" ").startswith("\n"),
            "first_line": lines[0] if lines else ""}


def score_state(text: str, answer: str, accept: list) -> dict:
    """lenient: the first content word starts an accepted answer (its leading filler dropped; the answer's further words must match when
    present), no negator before it, not a refusal; exact: Run 16's exact rule on the cleaned first line (it starts with the answer's
    words, after an optional article); anywhere: an accepted answer occurs in the cleaned text, not right after a negator (diagnostic)"""
    p = parse_answer(text)
    acc = [_content(words(a)) for a in list(accept) + [answer]]
    acc = [a for a in acc if a]
    rest = p["rest"]
    le = (not p["neg"]) and (not p["refusal"]) and bool(p["first"]) and any(
        rest[0] == a[0] and all(r == x for r, x in zip(rest[1 : len(a)], a[1:])) for a in acc)
    fl, gw = words(p["first_line"]), words(answer)
    ex = len(gw) > 0 and (fl[: len(gw)] == gw or (bool(fl) and fl[0] in ARTICLES and fl[1 : 1 + len(gw)] == gw))
    allw = words(clean_text(text)[0])
    anyw = any(allw[j : j + len(a)] == a and not (j > 0 and allw[j - 1] in NEGATORS) for a in acc for j in range(len(allw) - len(a) + 1))
    return {"exact": int(bool(ex)), "lenient": int(le), "anywhere": int(anyw), "first": p["first"], "neg": int(p["neg"]),
            "think_open": int(p["think_open"]), "had_think": int(p["had_think"]), "lead_newline": int(p["lead_newline"])}


def fail_kind(text: str, ok: bool, zipf=None, vocab=frozenset()) -> str:
    """ok, or the failure kind of a generated answer (FAIL_KINDS)"""
    if ok:
        return "ok"
    raw = text or ""
    if not raw.strip():
        return "newline" if "\n" in raw else "empty"
    p = parse_answer(raw)
    if not p["first"]:
        if p["think_open"]:
            return "think"
        if p["n_words"]:
            return "filler"
        if p["had_think"]:
            return "think"
        return "newline" if "\n" in raw else "empty"
    if p["refusal"]:
        return "filler"
    if p["neg"]:
        return "negated"
    if re.search(r"[^\x00-\x7f]", p["first"]):
        return "non_latin"
    real = p["first"] in vocab or (zipf is not None and zipf >= ZIPF_WORD)
    return "wrong_word" if real else "fragment"


def state_done(text: str, n_words: int = 1) -> bool:
    """the stated answer is complete: outside an open think block, the first content word is followed by a non-word character, and after
    it either a sentence end (. ! ? newline) or n_words complete words"""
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


def score_free(text: str, it: dict) -> dict:
    """Run 20's score_state plus: foil = the first content word is the foil's (a wrong-chain answer, no negator before it)"""
    s = score_state(text, it["answer"], it["accept"])
    p = parse_answer(text)
    fw = _content(words(it["foil"]))
    s["foil"] = int((not p["neg"]) and bool(p["first"]) and bool(fw) and p["first"] == fw[0])
    return s


# ------------------------------------------------------------------------------------------------------------ modules
def _mods():
    """Run 2, 4, 5 and 9c modules and the shared LL operator, imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_anomia as R5
        import lesion_answers as R4
        import lesion_formats as R2
        import run19_ll_operator as LLOP
        import run9c_lesion as R9C
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4, R5, R9C, LLOP


def _mms_edit_u(ops, R2, R9C, layer: int, k: int, mask, exclude, mu_l, cls, fo, *, alpha: float, seed: int = 0, stats=None, pos_chunk: int = 512,
                rm_chunk: int = 128, sc: int = 4096):
    """Run 15/16's _mms_edit_u (R2._mean_edit_scaled with the atoms of each call computed once per distinct token); verbatim from Run 20"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        gen = torch.Generator(device=dv).manual_seed(seed + 7919 * layer)
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        d0n = torch.empty(n, 1, dtype=h.dtype, device=dv)
        for a0 in range(0, n, sc):
            a1 = min(n, a0 + sc)
            ids = torch.empty(a1 - a0, k, dtype=torch.long, device=dv)
            for s in range(a0, a1, pos_chunk):
                e_ = min(a1, s + pos_chunk)
                z = ops.readout(h[s:e_], layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, exa[s:e_], float("-inf"))
                ids[s - a0 : e_ - a0] = z.topk(k, dim=-1).indices
                del z
            d0n[a0:a1] = R9C._span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids, None, rm_chunk).norm(dim=-1, keepdim=True)
            del ids
        delta = torch.empty_like(h)
        for s in range(0, n, pos_chunk):
            e_ = min(n, s + pos_chunk)
            u = torch.randn((e_ - s, h.shape[1]), generator=gen, device=dv)
            u = u / u.norm(dim=-1, keepdim=True)
            delta[s:e_] = float(alpha) * u * d0n[s:e_]
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _load_mu(path: str, layers, D: int):
    """Run 20's saved means: a torch file holding {layer: [2, 3, D] or [3, D]} (optionally under "chat" or "mu"); None if absent or unusable"""
    import torch

    if not path or not os.path.exists(path):
        return None, f"not found: {path}"
    try:
        ob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        return None, f"load failed: {e!r}"[:300]
    for key in ("chat", "mu_chat", "MU_chat", "mu"):
        if isinstance(ob, dict) and key in ob and isinstance(ob[key], dict):
            ob = ob[key]
            break
    if not isinstance(ob, dict):
        return None, f"unexpected type {type(ob).__name__}"
    out = {}
    for l in layers:
        v = ob.get(l, ob.get(str(l)))
        if v is None:
            return None, f"layer {l} missing"
        v = torch.as_tensor(v).float()
        if v.dim() == 2 and v.shape == (3, D):
            v = v[None]
        if v.dim() != 3 or v.shape[-1] != D or v.shape[-2] != 3:
            return None, f"layer {l} shape {tuple(v.shape)}"
        out[l] = v.mean(0, keepdim=True).expand(2, 3, D).contiguous()
    return out, "ok"


def _run21(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4, R5, R9C, LLOP = _mods()
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 840))
    t_hard = float(cfg.get("t_hard", t_max + 120))
    arms = [dict(a) for a in ARMS if not cfg.get("arms") or a["name"] in cfg["arms"]]
    out_path = Path(PATHS["results"]) / "lw600" / "run21" / model_key / f"{stage}{tag}" / "results.json"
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
    if cfg.get("load_kill"):  # budget watchdog (Run 19a2): end the container if loading the model and the lens takes longer than load_kill s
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
    if list(spec["band"]) != BANDS["29-59"]:
        raise RuntimeError(f"unexpected band {spec['band']}")
    lens_layers = sorted(int(l) for l in lens.jacobians)
    if any(l not in lens_layers for l in LAYERS):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in LAYERS if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=len(LAYERS) + 2)
    dev, D = lm.device, lm.d_model
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(lm.tok.pad_token_id)
    final = lm.n_layers - 1
    tok = lm.tok
    dec_all = tok.batch_decode([[i] for i in range(len(tok))])
    NL_IDS = [i for i, s in enumerate(dec_all) if "\n" in s and not s.strip()]
    THINK_ID = int(tok.convert_tokens_to_ids("<think>"))
    del dec_all
    try:
        from wordfreq import zipf_frequency
    except Exception as e:  # noqa: BLE001
        zipf_frequency = None
        print(f"wordfreq unavailable: {e!r}", flush=True)
    ZC: dict = {}

    def zipf(w: str):
        if not w or zipf_frequency is None:
            return None
        if w not in ZC:
            ZC[w] = float(zipf_frequency(w, "en"))
        return ZC[w]

    result = {"lw600": "run21_chain", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "bands": BANDS, "stage": stage,
              "tag": tag, "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "arms": [a["name"] for a in arms], "arm_specs": {a["name"]: a for a in arms},
              "d_model": int(D), "n_layers": int(lm.n_layers), "load_s": t_load, "nl_ids": len(NL_IDS), "think_id": THINK_ID,
              "templates": {"FREE_Q": FREE_Q, "AB_Q": AB_Q}, "sets": {}, "removed": {}, "seconds": {}, "text": {}, "ll": {}, "kd_match": {}, "skipped": [],
              "log": log_lines, "wordfreq": zipf_frequency is not None, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def class_means(prompts, fold, mt, mr, layers):
        """Pass 1 of run_multimodel_jabl.run_set (as Runs 1 to 20), at every layer of LAYERS"""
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

    # ---------------------------------------------------------------- the 300 texts, raw and chat-wrapped, and their class means (Run 20)
    TX = R4.TEXT
    pool_tasks = json.load(open(PATHS["pool"]))["tasks"]
    cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())
    if smoke:
        pick = pick[: int(cfg.get("text_smoke_n", TEXT_SMOKE_N))]
    tt = [pool_tasks[i]["text"] for i in pick]
    tc = [lm.chat(t) for t in tt]
    MU = {}
    t0 = time.time()
    for key, texts in (("raw", tt), ("chat", tc)):
        m_ = class_means(texts, np.arange(len(texts)) % 2, TX["mt"], TX["mr"], LAYERS)
        MU[key] = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in m_.items()}
        del m_
    mu_src = {"raw": "in-container (Run 16/20 recipe)", "chat": "in-container (Run 20's recipe, copied verbatim)"}
    art, why = _load_mu(str(cfg.get("chat_mu_path") or ""), LAYERS, D)
    cmp_ = None
    CL = [l for l in (29, 39, 49, 59) if l in LAYERS] or LAYERS[:1]
    if art is not None:
        cmp_ = {str(l): [float((art[l][0, c_].to(dev) - MU["chat"][l][0, c_]).norm() / MU["chat"][l][0, c_].norm()) for c_ in range(3)]
                for l in CL}
        MU["chat"] = {l: v.to(dev) for l, v in art.items()}
        mu_src["chat"] = f"Run 20 artifact {cfg.get('chat_mu_path')}"
    result["means"] = {"n_texts": len(pick), "chat_example": tc[0][-160:], "layers": [LAYERS[0], LAYERS[-1]], "source": mu_src,
                       "artifact": {"path": cfg.get("chat_mu_path"), "status": why, "rel_diff_vs_in_container": cmp_},
                       "chat_vs_raw_rel": {str(l): [float((MU["chat"][l][0, c_] - MU["raw"][l][0, c_]).norm() / MU["raw"][l][0, c_].norm()) for c_ in range(3)]
                                           for l in CL}, "seconds": time.time() - t0}
    log(f"loaded {model_key} lens {lens_rev} in {t_load:.0f}s, stage {stage}{tag}; raw and chat means of {len(pick)} texts ({time.time()-t0:.0f}s); "
        f"chat means: {mu_src['chat']} (artifact {why}{'' if cmp_ is None else ', rel diff L' + str(CL[0]) + ' ' + str([round(x, 5) for x in cmp_[str(CL[0])]])}); "
        f"arms {[a['name'] for a in arms]}")

    # ---------------------------------------------------------------- items and readout sets
    DATA = json.load(open(PATHS["items"]))
    items = list(DATA["items"])
    if smoke:
        sids = []
        for it in items:
            if it["story_id"] not in sids:
                sids.append(it["story_id"])
        keep = set(sids[:: max(1, len(sids) // int(cfg.get("smoke_stories", SMOKE_STORIES)))][: int(cfg.get("smoke_stories", SMOKE_STORIES))])
        items = [it for it in items if it["story_id"] in keep]

    def firsts(phrases):
        """R2._first_ids of the phrases' first words, whitespace-only tokens dropped (Run 16/20's first_ids)"""
        ws_ = [str(p).split()[0] for p in phrases if p and str(p).split()]
        return [t for t in R2._first_ids(lm, ws_) if tok.decode([t]).strip()]

    info = []
    for n_, it in enumerate(items):
        gold = firsts([it["answer"]] + list(it["accept"]))
        foil = firsts([it["foil"]])
        sh = set(gold) & set(foil)
        info.append({"item": n_, "id": it["id"], "depth": it["depth"], "gold_ids": [g for g in gold if g not in sh],
                     "foil_ids": [f for f in foil if f not in sh], "n_words": max(1, len(words(it["answer"]))), "shared": sorted(sh)})
    allr = list(range(len(items)))
    ST = {}
    abp, abr = [], []
    for n_, it in enumerate(items):
        for order in (0, 1):
            x, y = (it["answer_disp"], it["foil_disp"]) if order == 0 else (it["foil_disp"], it["answer_disp"])
            abp.append(lm.chat(AB_Q.format(story=it["story"], question=it["question"], x=x, y=y)))
            abr.append({"item": n_, "order": order})
    ST["ab"] = {"prompts": abp, "rows": abr, "fold": [r["item"] % 2 for r in abr], "read": "ab", "max_new": 1, "les_idx": list(range(len(abp)))}
    ST["free"] = {"prompts": [lm.chat(FREE_Q.format(story=items[n_]["story"], question=items[n_]["question"])) for n_ in allr],
                  "rows": [{"item": n_} for n_ in allr], "fold": [n_ % 2 for n_ in allr], "read": "state", "max_new": int(cfg.get("max_new", STATE_MAX)),
                  "gold": [info[n_]["gold_ids"] for n_ in allr], "foil": [info[n_]["foil_ids"] for n_ in allr],
                  "nw": [info[n_]["n_words"] for n_ in allr], "les_idx": allr}
    for sn, S in ST.items():
        result["sets"][sn] = {"read": S["read"], "rows": S["rows"], "conds": {}, "example": S["prompts"][0][-400:] if S["prompts"] else "",
                              "n": len(S["prompts"])}
    plen = [len(lm.encode([p]).ids[0]) for p in ST["ab"]["prompts"] + ST["free"]["prompts"]]
    result["items"] = {"ids": [it["id"] for it in items], "story_ids": [it["story_id"] for it in items], "depth": [it["depth"] for it in items],
                       "schema": [it["schema"] for it in items], "info": info, "sha256": R5.items_sha(PATHS["items"]), "version": DATA.get("version"),
                       "prompt_tokens": {"min": int(min(plen)), "max": int(max(plen)), "mean": float(np.mean(plen))}}
    if any(not r_["gold_ids"] or not r_["foil_ids"] for r_ in info):
        raise RuntimeError(f"items without separate gold or foil first tokens: {[r_['id'] for r_ in info if not r_['gold_ids'] or not r_['foil_ids']]}")
    log(f"sets: ab {len(abp)} prompts, free {len(allr)} prompts ({len(set(result['items']['story_ids']))} stories); prompt tokens "
        f"{result['items']['prompt_tokens']}")
    save()

    # ---------------------------------------------------------------- rotations (dis, kept on the CPU)
    QROT: dict = {}

    def qrot(layers, seed=0):
        for l in layers:
            if (seed, l) not in QROT:
                QROT[(seed, l)] = R2._rotation(D, int(seed), l, dev).cpu()
        return {l: QROT[(seed, l)].to(dev) for l in layers}

    # ---------------------------------------------------------------- edits (Run 20's make_edits without the rs branch)
    def make_edits(a, S, b, rows_idx, stream, bi, stats, exclude, Q=None):
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.as_tensor(1 - np.asarray(S["fold"])[rows_idx], device=dev)
        layers = BANDS[a["band"]]
        mu_ = MU[a["mu"]]
        k = int(a["k"]) if a.get("k") is not None else None
        if a["mode"] == "dis":
            return [(l, R2._basis_edit(l, int(a["kd"]), attn, Q[l], mu_[l], cls, fo, alpha=1.0, stats=stats)) for l in layers]
        if a["mode"] == "mms":
            sd = S2._jab_seed(0, stream + 100 * list(BANDS).index(a["band"]), bi,
                              R4.code4({"mode": "matched_scaled", "k": k, "seed": 0, "band": "main", "rank": None}))
            return [(l, _mms_edit_u(ops, R2, R9C, l, k, attn, exclude, mu_[l], cls, fo, alpha=float(a["alpha"]), seed=sd, stats=stats)) for l in layers]
        if a["mode"] == "jin":
            return [(l, R9C._jin_edit_u(ops, R2, l, k, attn, exclude, mu_[l], cls, fo, stats=stats)) for l in layers]
        if a["mode"] == "ll":
            return LLOP.ll_edits(ops, R2, layers, k, attn, exclude, mu_, cls, fo, stats=stats)
        raise KeyError(a["mode"])

    def batch_of(live, seqs):
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(live), L), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def read0(S, i, lg):
        """step-0 readouts (Run 20's read0): state: gold vs foil first tokens; ab: z and letter mass"""
        top = int(lg.argmax())
        if S["read"] == "state":
            g, f = S["gold"][i], S["foil"][i]
            lp = lg.log_softmax(-1)
            o = {"top": top, "top_gold": int(top in set(g)), "top_foil": int(top in set(f)), "p_nl": float(lp[NL_IDS].exp().sum()),
                 "p_think": float(lp[THINK_ID].exp())}
            if g:
                o["rank"] = int((lg > lg[g].max()).sum()) + 1
                o["lp_gold"] = float(torch.logsumexp(lp[g], 0))
            if f:
                o["lp_foil"] = float(torch.logsumexp(lp[f], 0))
            if g and f:
                o["lodds"] = float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[f], 0))
            return o
        la, lb = torch.logsumexp(lg[AB["A"]], 0), torch.logsumexp(lg[AB["B"]], 0)
        return {"z": float(la - lb), "mass": float(lg.log_softmax(-1)[ABI].exp().sum()), "top": top}

    EXC1: dict = {}

    def run_set(a, sn, S, stream, Q=None):
        """Run 20's loop: greedy, the edit at every real position of every step, the intact top-10 recomputed each step (the step-0 one of a
        batch is the same for every arm and computed once). State readouts stop a row once its stated answer is complete (state_done)"""
        max_new = int(S["max_new"])
        out, rem = {}, [0.0, 0]
        plist = list(range(len(S["prompts"]))) if a["mode"] == "clean" else S["les_idx"]
        if not plist:
            return out, None
        bl = [[plist[j] for j in bidx] for bidx in token_batches(lm, [S["prompts"][i] for i in plist],
                                                                     max_tokens=12000 if max_new == 1 else 8000, max_rows=64)]
        for ci, ch in enumerate(bl):
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch}
            start = {i: len(seqs[i]) for i in ch}
            why = {i: "max" for i in ch}
            live = list(ch)
            for step in range(max_new):
                if not live:
                    break
                b = batch_of(live, seqs)
                st: dict = {}
                if a["mode"] == "clean":
                    eds = []
                else:
                    ex = None
                    if a["mode"] in EX_MODES:
                        if step == 0:
                            if (sn, ci) not in EXC1:
                                EXC1[(sn, ci)] = C.clean_top_tokens(lm, b, R2.EK).cpu()
                            ex = EXC1[(sn, ci)].to(dev)
                        else:
                            ex = C.clean_top_tokens(lm, b, R2.EK)
                    eds = make_edits(a, S, b, live, stream, ci * 1000 + step, st if step == 0 else None, ex, Q=Q)
                lg, _ = lm.next_logits(b, edits=eds)
                lg = lg.float()
                if step == 0:
                    for j, i in enumerate(live):
                        out[i] = read0(S, i, lg[j])
                    if st:
                        rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(live)
                        rem[1] += len(live)
                nxt = lg.argmax(-1).tolist()
                still = []
                for j, i in enumerate(live):
                    if int(nxt[j]) in eos:
                        why[i] = "eos"
                        continue
                    seqs[i].append(int(nxt[j]))
                    if S["read"] == "state" and state_done(tok.decode(seqs[i][start[i]:], skip_special_tokens=True), S["nw"][i]):
                        why[i] = "done"
                        continue
                    still.append(i)
                live = still
                del b, lg
            if max_new > 1:
                for i in ch:
                    txt = tok.decode(seqs[i][start[i]:], skip_special_tokens=True)
                    out[i].update({"text_raw": txt, "n_new": len(seqs[i]) - start[i], "stop": why[i], "zipf": zipf(parse_answer(txt)["first"])})
                    out[i]["text"] = txt.strip()
            torch.cuda.empty_cache()
        return out, (rem[0] / rem[1] if rem[1] else None)

    # ---------------------------------------------------------------- general damage on the texts (Run 20's, only for cfg flip_arms or the LL search)
    TS = {"prompts": tt, "fold": np.arange(len(tt)) % 2}
    sub_ix = list(range(0, len(tt), 3))
    rest_ix = [i for i in range(len(tt)) if i % 3 != 0]
    TXT = {"sub": tt, "rest": tt, "csub": tc, "crest": tc}
    TB, TREF = {}, {}

    def text_refs(part):
        if part in TB:
            return
        t0_ = time.time()
        ix = sub_ix if part in ("sub", "csub") else rest_ix
        src = TXT[part]
        TB[part] = [[ix[j] for j in bidx] for bidx in token_batches(lm, [src[i] for i in ix], max_tokens=TX["mt"], max_rows=TX["mr"])]
        TREF[part] = []
        for rows in TB[part]:
            b = lm.encode([src[i] for i in rows])
            h = lm.run(b, capture=[final]).acts[final]
            ex = C.clean_top_tokens(lm, b, R2.EK)
            TREF[part].append({"h": h.cpu(), "ex": ex.cpu()})
            del b, h, ex
        torch.cuda.empty_cache()
        result.setdefault("text_meta", {})[part] = {"n": len(ix), "n_batches": len(TB[part]), "seconds": time.time() - t0_}

    def text_eval(a, part, Q=None):
        """per text: share of real positions whose greedy next token matches the clean pass, mean KL(clean || edited); removed norm"""
        text_refs(part)
        ag, kl, rem = {}, {}, [0.0, 0]
        src = TXT[part]
        for bi, rws in enumerate(TB[part]):
            b = lm.encode([src[i] for i in rws])
            ref = TREF[part][bi]
            st: dict = {}
            eds = make_edits(a, TS, b, rws, STREAMS[part], bi, st, ref["ex"].to(dev) if a["mode"] in EX_MODES else None, Q=Q)
            he = lm.run(b, edits=eds, capture=[final]).acts[final]
            hc = ref["h"].to(dev)
            attn = b.attn.bool()
            sel = attn.nonzero(as_tuple=False)
            agree = torch.empty(sel.shape[0], dtype=torch.float32, device=dev)
            klp = torch.empty(sel.shape[0], dtype=torch.float32, device=dev)
            for s in range(0, sel.shape[0], 256):
                ss = sel[s : s + 256]
                lc = lm.unembed(hc[ss[:, 0], ss[:, 1]]).float().log_softmax(-1)
                le = lm.unembed(he[ss[:, 0], ss[:, 1]]).float().log_softmax(-1)
                agree[s : s + 256] = (lc.argmax(-1) == le.argmax(-1)).float()
                klp[s : s + 256] = (lc.exp() * (lc - le)).sum(-1)
                del lc, le
            rid = sel[:, 0]
            n_ = attn.sum(1).float()
            ag_r = torch.zeros(len(rws), device=dev).index_add_(0, rid, agree) / n_
            kl_r = torch.zeros(len(rws), device=dev).index_add_(0, rid, klp) / n_
            for j, i in enumerate(rws):
                ag[int(i)] = float(ag_r[j])
                kl[int(i)] = float(kl_r[j])
            if st:
                rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(rws)
                rem[1] += len(rws)
            del b, he, hc, agree, klp
        torch.cuda.empty_cache()
        return {"flip": 1 - float(np.mean(list(ag.values()))), "kl": float(np.mean(list(kl.values()))),
                "removed": (rem[0] / rem[1]) if rem[1] else None, "agree": ag, "kl_text": kl}

    def combine(rs_, rr):
        ag = {**rs_["agree"], **rr["agree"]}
        kl = {**rs_["kl_text"], **rr["kl_text"]}
        n_s, n_r = len(rs_["agree"]), len(rr["agree"])
        rem = None
        if rs_["removed"] is not None and rr["removed"] is not None:
            rem = (rs_["removed"] * n_s + rr["removed"] * n_r) / (n_s + n_r)
        return {"flip": 1 - float(np.mean(list(ag.values()))), "kl": float(np.mean(list(kl.values()))), "removed": rem, "sub_flip": rs_["flip"],
                "sub_kl": rs_["kl"], "rest_flip": rr["flip"], "rest_kl": rr["kl"], "agree": {str(i): round(v, 5) for i, v in sorted(ag.items())}}

    def text_arm(a, Q=None, pre=None, fmts=("raw", "chat")):
        """flip, KL and removed norm on the 300 raw texts and the 300 chat-wrapped texts (pre: part results already computed)"""
        t0_ = time.time()
        pre = pre or {}
        out = {}
        for fmt in fmts:
            ps, pr = TEXT_FMT[fmt]
            out[fmt] = combine(pre.get(ps) or text_eval(a, ps, Q=Q), pre.get(pr) or text_eval(a, pr, Q=Q))
        out["seconds"] = time.time() - t0_
        result["text"][a["name"]] = out
        log(f"text {a['name']}: " + "; ".join(f"{f} flip {out[f]['flip']:.4f} (sub {out[f]['sub_flip']:.4f}), kl {out[f]['kl']:.4f}" for f in fmts)
            + f" ({out['seconds']:.0f}s)")
        save()
        return out

    def ll_match(a):
        """Run 20's ll_match: LL k against J10 chat's greedy flip on the chat-wrapped texts (subset search)"""
        t0_ = time.time()
        fmt = "chat"
        ps, pr = TEXT_FMT[fmt]
        jt = result["text"].get(J_CHAT, {}).get(fmt)
        if not jt:
            jt = text_arm(next(x for x in ARMS if x["name"] == J_CHAT), fmts=(fmt,))[fmt]
        target, target_sub = jt["flip"], jt["sub_flip"]
        kmax = int(cfg.get("k_max", 200))
        grid: dict = {}

        def fk(kk):
            kk = int(min(max(kk, 1), kmax))
            if kk not in grid:
                grid[kk] = text_eval(dict(a, k=kk), ps)
                log(f"  ll k {kk}: {fmt} subset flip {grid[kk]['flip']:.4f} (J10 chat {target_sub:.4f})")
            return grid[kk]["flip"]

        k0 = int(a["k"])
        f0 = fk(k0)
        best = None
        if abs(f0 - target_sub) <= LL_TOL:
            best = k0
        if best is None:
            kk, lo, hi = k0, None, None
            for _ in range(int(cfg.get("ll_evals", 8))):
                f = fk(kk)
                if abs(f - target_sub) <= LL_TOL:
                    break
                if f < target_sub:
                    lo = kk if lo is None or kk > lo else lo
                else:
                    hi = kk if hi is None or kk < hi else hi
                if lo is not None and hi is not None:
                    if hi - lo <= 1:
                        break
                    flo, fhi = grid[lo]["flip"], grid[hi]["flip"]
                    kk = int(min(max(round(lo + (target_sub - flo) / max(fhi - flo, 1e-6) * (hi - lo)), lo + 1), hi - 1))
                elif lo is not None:
                    kk = int(min(kmax, max(lo + 1, round(lo * 1.5))))
                    if kk == lo:
                        break
                else:
                    kk = int(max(1, min(hi - 1, round(hi * 0.66))))
                    if kk >= hi:
                        break
            best = min(grid, key=lambda x: abs(grid[x]["flip"] - target_sub))
        result["ll"] = {"k": int(best), "k0": k0, "source": "searched here (Run 20's ll_match)", "match_on": fmt, "target_flip": target,
                        "target_sub_flip": target_sub, "grid": {str(x): {"flip": r["flip"], "kl": r["kl"], "removed": r["removed"]} for x, r in sorted(grid.items())},
                        "seconds": time.time() - t0_}
        log(f"LL k {best} (k0 {k0}: chat subset flip {f0:.4f}; J10 chat {target_sub:.4f}; {len(grid)} subset evals, {time.time()-t0_:.0f}s)")
        save()
        return int(best)

    def kd_match(a, Q):
        """the random reset's k_d matched to a J arm's greedy flip on the chat-wrapped texts, with Run 20's ll_match rule (subset search on
        every third text, tolerance 0.01, bracketing by x1.5 / x0.66 then linear interpolation, closest k_d kept). The target is the J arm of
        the same band (cfg kd_target_flip / kd_target_sub_flip when Run 20 measured it, else measured here). The chosen k_d then gets the
        full 300-text chat flip"""
        t0_ = time.time()
        fmt = "chat"
        ps, pr = TEXT_FMT[fmt]
        jn = f"jin|{a['band']}|k10|chat"
        if cfg.get("kd_target_sub_flip") is not None:
            target, target_sub, tsrc = cfg.get("kd_target_flip"), float(cfg["kd_target_sub_flip"]), str(cfg.get("kd_target_source", "cfg"))
        else:
            jt = (result["text"].get(jn) or {}).get(fmt) or text_arm(next(x for x in ARMS if x["name"] == jn), fmts=(fmt,))[fmt]
            target, target_sub, tsrc = jt["flip"], jt["sub_flip"], "measured here"
        kmax = int(cfg.get("kd_max", 512))
        grid: dict = {}

        def fk(kk):
            kk = int(min(max(kk, 1), kmax))
            if kk not in grid:
                grid[kk] = text_eval(dict(a, kd=kk), ps, Q=Q)
                log(f"  dis {a['band']} k_d {kk}: chat subset flip {grid[kk]['flip']:.4f} (J {a['band']} chat {target_sub:.4f})")
            return grid[kk]["flip"]

        kk, lo, hi = int(cfg.get("kd0", KD0_2449)), None, None
        for _ in range(int(cfg.get("kd_evals", 8))):
            f = fk(kk)
            if abs(f - target_sub) <= LL_TOL:
                break
            if f < target_sub:
                lo = kk if lo is None or kk > lo else lo
            else:
                hi = kk if hi is None or kk < hi else hi
            if lo is not None and hi is not None:
                if hi - lo <= 1:
                    break
                flo, fhi = grid[lo]["flip"], grid[hi]["flip"]
                kk = int(min(max(round(lo + (target_sub - flo) / max(fhi - flo, 1e-6) * (hi - lo)), lo + 1), hi - 1))
            elif lo is not None:
                kk = int(min(kmax, max(lo + 1, round(lo * 1.5))))
                if kk == lo:
                    break
            else:
                kk = int(max(1, min(hi - 1, round(hi * 0.66))))
                if kk >= hi:
                    break
        best = min(grid, key=lambda x: abs(grid[x]["flip"] - target_sub))
        full = combine(grid[best], text_eval(dict(a, kd=best), pr, Q=Q))
        result["text"][a["name"]] = {"chat": full, "kd": int(best)}
        result["kd_match"] = {"band": a["band"], "kd": int(best), "target_arm": jn, "target_flip": target, "target_sub_flip": target_sub, "target_source": tsrc,
                              "chosen_sub_flip": grid[best]["flip"], "chosen_full_flip": full["flip"],
                              "grid": {str(x): {"flip": r["flip"], "kl": r["kl"], "removed": r["removed"]} for x, r in sorted(grid.items())},
                              "seconds": time.time() - t0_}
        log(f"dis {a['band']} k_d {best}: chat flip {full['flip']:.4f} (subset {grid[best]['flip']:.4f}) vs J {a['band']} chat "
            f"{'--' if target is None else f'{target:.4f}'} (subset {target_sub:.4f}, {tsrc}); {len(grid)} subset evals, {time.time()-t0_:.0f}s")
        save()
        return int(best)

    # ---------------------------------------------------------------- arms outer, readouts inner
    flip_arms = set(cfg.get("flip_arms", []))

    def run_arm(a, a_):
        """one arm: rotations, matched k_d or LL k, optional text flips, then the readouts (ab, free)"""
        Q = None
        if a["mode"] == "dis":
            Q = qrot(BANDS[a["band"]], a.get("seed", 0))
            if a["kd"] == "m":
                if cfg.get("kd_m") is not None:
                    a["kd"] = int(cfg["kd_m"])
                    result["kd_match"] = {"band": a["band"], "kd": a["kd"], "source": str(cfg.get("kd_m_source", "cfg kd_m"))}
                else:
                    a["kd"] = kd_match(a, Q)
                result["arm_specs"][a_]["kd"] = int(a["kd"])
        if a["mode"] == "ll":
            if cfg.get("ll_k") is not None:
                a["k"] = int(cfg["ll_k"])
                result["ll"] = {"k": a["k"], "source": str(cfg.get("ll_source", "cfg ll_k"))}
            else:
                a["k"] = ll_match(a)
            result["arm_specs"][a_]["k"] = int(a["k"])
        if a_ in flip_arms and a["mode"] != "clean":
            text_arm(a, Q=Q)
        for sn in SETS:
            if time.time() - t_start > t_hard:
                result["skipped"].append([a_, sn])
                log(f"{a_} {sn} skipped (t_hard {t_hard:.0f}s)")
                continue
            S = ST[sn]
            t_s = time.time()
            out, rm = run_set(a, sn, S, STREAMS[sn], Q=Q)
            if sn == "free":
                for i, o in out.items():
                    o.update(score_free(o["text_raw"], items[S["rows"][i]["item"]]))
            result["sets"][sn]["conds"][a_] = {str(i): o for i, o in sorted(out.items())}
            result["removed"].setdefault(a_, {})[sn] = rm
            result["seconds"].setdefault(a_, {})[sn] = time.time() - t_s
            save()
        del Q

    for a in arms:
        a_ = a["name"]
        t_c = time.time()
        if time.time() - t_start > t_max:
            result["skipped"].append([a_, "all"])
            log(f"{a_} skipped (t_max {t_max:.0f}s)")
            save()
            continue
        try:
            run_arm(a, a_)
        except Exception as e:  # noqa: BLE001  (Run 16's rule: log the arm's error and go on with the next arm)
            import traceback

            result.setdefault("errors", {})[a_] = traceback.format_exc()[-3000:]
            log(f"{a_}: ERROR {type(e).__name__}: {str(e)[:300]}")
            save()
        torch.cuda.empty_cache()
        result["seconds"].setdefault(a_, {})["arm"] = time.time() - t_c
        # one-line progress: A/B both-orders accuracy and free lenient by depth
        msg = []
        ab = result["sets"]["ab"]["conds"].get(a_)
        fr = result["sets"]["free"]["conds"].get(a_)
        for dd in (1, 2, 3):
            ixs = [n_ for n_, it in enumerate(items) if it["depth"] == dd]
            if ab:
                z = {(r["item"], r["order"]): ab[str(j)]["z"] for j, r in enumerate(ST["ab"]["rows"]) if str(j) in ab}
                acc = np.mean([(z.get((n_, 0), 0) > 0) and (z.get((n_, 1), 0) < 0) for n_ in ixs])
                msg.append(f"d{dd} A/B {acc:.2f}")
            if fr:
                msg.append(f"free {np.mean([fr[str(n_)]['lenient'] for n_ in ixs if str(n_) in fr]):.2f}")
        rv = [v for v in result["removed"].get(a_, {}).values() if v is not None]
        log(f"{a_}: {time.time() - t_c:.0f}s; " + ", ".join(msg) + (f"; removed {np.mean(rv):.4f}" if rv else ""))
        save()
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {len(result['skipped'])}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 20's image)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP21", "lw600-r21"))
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
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(WS / ITEMS_REL), PATHS["items"])
    )
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=18 * 60, startup_timeout=1200, memory=98304, cpu=8, scaledown_window=2)
    def run21(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run21(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
