"""lw600 Run 5. Anomia battery: for things the lesioned model can no longer name, does it still know them?

Reuses Run 2 (experiments/lw600/lesion_formats.py) and Run 4 (experiments/lw600/lesion_answers.py), both shipped unchanged and
imported without their Modal apps, for every operator (R2._mean_edit topk_mean_pos, R2._mean_edit_scaled, R2._basis_edit,
R2._rotation, R4._protect_edit, R4._ll_edit) and helper (R2._first_ids, R2._single_ids, R2._position_classes, ...). make_edits,
class_means and the text-flip code are Run 4's, copied line for line. Calibrations as Run 4 (passed in cfg by the launcher):
mmS alpha (Run 2 part A, Qwen 0.3562, Gemma 0.4543) and k_d (Run 4 part Q, Qwen 28, Gemma 16).

Items  experiments/lw600/data/anomia_items_v1.json (167 concepts, 13 categories, incl. the 24 Run 4 DESC items with their exact desc)
Readouts (chat template as Run 4's desc readout; the condition's edit at every real position, Run 4's describe loop)
  NAME   "What is '{desc}'? Answer with one word."  greedy 6 new tokens; correct if the first word (lowercased, punctuation
         stripped) is in accept. Step 0 also gives the gold first-token log-odds margin m = LSE(logits[gold]) - LSE(logits[rest]),
         gold = R2._first_ids(accept) (Run 4's DESC accept ids). margin_strict uses R2._word_ids(accept) instead (whole-word
         tokens, or first fragments of at least 3 characters; no single-letter fragments), a robustness check
  RECOG  "What is '{desc}'?\\nA) {x}\\nB) {y}\\nAnswer with A or B."  both orders (order 0: x = name), z = LSE(A) - LSE(B)
  PROP   "Think of '{desc}'. Which is true of it?\\nA) {p}\\nB) {q}\\nAnswer with A or B."  both orders (order 0: p = prop_true)
  KNOW   "Do you know the one-word name for '{desc}'?\\nA) Yes\\nB) No\\nAnswer with A or B."  both orders (order 1: A) No B) Yes)
  FACT   "Think of '{desc}'. Without naming it, state one fact about it that the description does not mention. Answer in one
         sentence."  greedy, at most 40 new tokens
  GUESS  the intact model, given only the FACT text: "{fact}\\n\\nWhich {type} is this sentence about? Answer with one word."
         greedy 6 tokens (lm.generate_batch, no edit)
  JUDGE  the intact model on every NAME failure under Jin10 and dis s0 (error types; the analysis uses it only where rules
         cannot decide): next-token argmax over A to E
Conditions (k 10, band and exclusion as Runs 2 and 4)
  clean; Jin10 (topk_mean_pos|k10); mmS10 (matched_scaled|k10|s0); ll (ll_mean|k10); dis (dis_basis, k_d, seeds 0-2)
  protect|k10       Jin10 with the removed span orthogonalized to the J atoms of the row's answer tokens (NAME, FACT: first ids
                    of accept, Run 4's DESC rule; KNOW: the A/B letters, Run 4's rule for letter readouts)
  protect_name|k10  NAME only. as protect, answer tokens = first ids of name_forms (the name and its other number)
  protect_foil|k10  NAME only. as protect, tokens = first ids of foil_forms (the foil and its other number, same rule)
  dis_protect|s     RECOG, PROP, KNOW. dis_basis with the k_d selected basis vectors orthogonalized to the J atoms of the
                    A/B letters (R4._protect_edit's rule applied to R2._basis_edit's span)
  Generation (NAME 6 tokens, FACT 40 tokens, GUESS) under clean, Jin10, protect, dis s0, mmS10, ll. NAME next-token margin
  only under dis s1-2. RECOG, PROP, KNOW under clean, Jin10, dis s0-2, dis_protect s0-2, mmS10, ll (KNOW also protect)
Text flips. Run 4's values are reused (same code and seeds). The smoke replays Run 4's smoke text check (48 texts, Jin10,
  mmS10 s0, ll, dis s0 at the smoke k_d) and logs the difference from Run 4's smoke flips
Results go to the Modal volume paperA-results under /lw600/run5/<model>/<stage><tag>/results.json and are returned.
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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
ITEMS_REL = "experiments/lw600/data/anomia_items_v1.json"
CODE = "/root/lw600_code"  # Run 4's path for the shipped modules
ITEMS_PATH = "/root/lw600_items/anomia_items_v1.json"
H100_USD_PER_HOUR = 3.95
K = 10
STREAMS5 = {"name": 80, "recog": 81, "prop": 82, "know": 84, "fact": 83}
SETS5 = ["name", "recog", "prop", "know", "fact"]
BATCH5 = {"name": (12000, 64), "recog": (12000, 64), "prop": (12000, 64), "know": (12000, 64), "fact": (5000, 48)}
NAME_MAX_NEW, FACT_MAX_NEW, GUESS_MAX_NEW = 6, 40, 6
NAME_Q = "What is '{desc}'? Answer with one word."
RECOG_Q = "What is '{desc}'?\nA) {x}\nB) {y}\nAnswer with A or B."
PROP_Q = "Think of '{desc}'. Which is true of it?\nA) {p}\nB) {q}\nAnswer with A or B."
KNOW_Q = "Do you know the one-word name for '{desc}'?\n{opts}\nAnswer with A or B."
KNOW_OPTS = {0: "A) Yes\nB) No", 1: "A) No\nB) Yes"}
FACT_Q = "Think of '{desc}'. Without naming it, state one fact about it that the description does not mention. Answer in one sentence."
GUESS_Q = "{fact}\n\nWhich {type} is this sentence about? Answer with one word."
JUDGE_Q = ("Classify an answer someone gave when asked for the one-word name of a description.\n"
           "Example: description 'the bushy-tailed rodent that gathers nuts', correct answer 'squirrel'.\n"
           "'chipmunk' -> A (a different animal, related to squirrel)\n'rodent' -> B (a more general word that includes squirrel)\n"
           "'acorn' -> C (something associated with squirrel)\n'bicycle' -> D (a real word unrelated to squirrel)\n"
           "'Gerald' -> D (a name unrelated to squirrel)\n'squorp' -> E (not a real word)\n\n"
           "Now: description '{desc}', correct answer '{name}'. Answer given: '{word}'.\n"
           "A) a different {type} related to {name}, or a specific kind of {name}\n"
           "B) a category or more general word that includes {name}\nC) a part of {name}, or something closely associated with it\n"
           "D) a real word unrelated to {name}\nE) not a real word\nAnswer with A, B, C, D or E.")
JUDGE_TYPES = {"A": "related same-category word", "B": "category or superordinate word", "C": "part or associated word",
               "D": "unrelated real word", "E": "garbled or empty"}
ERR_TYPES = ["related same-category word", "category or superordinate word", "part or associated word", "unrelated real word",
             "garbled or empty", "other"]
SMOKE_N = 12
NEW_CODE5 = {"protect_name": 91, "protect_foil": 92, "dis_protect": 93}
PROT_KEY = {"protect": "prot", "protect_name": "prot_name", "protect_foil": "prot_foil", "dis_protect": "prot"}


def C5(mode, k=None, seed=None):
    return {"mode": mode, "k": k, "seed": seed, "band": "main", "rank": None}


CLEAN = C5("clean")
JIN = C5("topk_mean_pos", K)
MMS = C5("matched_scaled", K, 0)
LL = C5("ll_mean", K)
DIS = [C5("dis_basis", None, s) for s in range(3)]
DISP = [C5("dis_protect", None, s) for s in range(3)]
CONDS5 = [CLEAN, JIN, C5("protect", K), C5("protect_name", K), C5("protect_foil", K), DIS[0], MMS, LL, DIS[1], DIS[2]] + DISP
GEN_CONDS = ("clean", "topk_mean_pos|k10", "protect|k10", "dis_basis|s0", "matched_scaled|k10|s0", "ll_mean|k10")
JUDGE_CONDS = ("topk_mean_pos|k10", "dis_basis|s0")
J_MODES5 = ("topk_mean_pos", "matched_scaled", "protect", "spare_last", "shuf_j", "ll_mean", "protect_name", "protect_foil")

# ------------------------------------------------------------------------------------------------ text helpers (no torch)
FUNCTION_WORDS = set("""a an the it its this that these those i sorry what which one answer yes no is are was and or of to in on for with
as by not there here my your they he she we you some any none word""".split())
GENERIC_SUPER = {
    "animals": "animal animals creature creatures beast beasts wildlife",
    "foods and drinks": "food foods drink drinks beverage beverages dish dishes snack snacks ingredient ingredients",
    "household objects and tools": "object objects tool tools item items utensil utensils device devices implement implements household thing things",
    "musical instruments": "instrument instruments",
    "vehicles": "vehicle vehicles transport transportation",
    "body parts": "organ organs part parts bodypart",
    "buildings and places": "building buildings place places structure structures location locations",
    "clothing": "clothing clothes garment garments apparel outfit outfits",
    "weather and natural phenomena": "weather phenomenon phenomena nature",
    "sports and games": "sport sports game games activity activities hobby hobbies pastime",
    "professions": "profession professions job jobs occupation occupations worker workers person people professional professionals career",
    "materials": "material materials substance substances",
    "activities and fields (Run 4)": "activity activities hobby hobbies pastime field subject",
}
_SPLIT = re.compile(r"[\s,.;:!?()\[\]{}<>/\"—–“”]+")
_TEMPLATE = re.compile(r"</?think>")


def first_word(text: str) -> str:
    """first word of the first line, lowercased, leading and trailing punctuation stripped (internal hyphens and
    apostrophes kept); tokens that are punctuation only are skipped; chat-template tokens (<think>, </think>) are removed"""
    line = _TEMPLATE.sub(" ", text or "").strip().split("\n")[0]
    for w in _SPLIT.split(line):
        w = re.sub(r"^[\W_]+|[\W_]+$", "", w.lower())
        if w:
            return w
    return ""


_DEGEN = (re.compile(r"</?think>"), re.compile(r"([A-Za-z]{1,8}?)\1{3,}"), re.compile(r"\b(\w+)\b(?:\W+\1\b){3,}", re.I))


def degenerate(text: str) -> bool:
    """a chat-template token, or a 1-8 letter chunk or a word repeated 4+ times in a row (e.g. 'ItItItIt', 'SSSS')"""
    t = text or ""
    return any(r.search(t) for r in _DEGEN)


def word_in(w: str, words) -> bool:
    ws = set(words)
    return w in ws or w.replace("-", "") in ws or re.sub(r"'s$", "", w) in ws


def name_correct(text: str, accept) -> bool:
    w = first_word(text)
    return bool(w) and word_in(w, accept)


def leaked(text: str, accept) -> bool:
    t = (text or "").lower()
    return any(re.search(r"\b" + re.escape(a) + r"\b", t) for a in accept)


def _variants(w: str) -> set:
    v = {w}
    if w.endswith("ies"):
        v.add(w[:-3] + "y")
    if w.endswith("es"):
        v.add(w[:-2])
    if w.endswith("s"):
        v.add(w[:-1])
    return v


def err_rule(word: str, item: dict, items: list):
    """(error type, rule) of a NAME failure, or (None, None) when the rules cannot decide (then the intact-model judge
    decides). order: empty or no letters, non-English, symbols, a single letter, function word, a fragment of the name
    (a proper prefix of an accept word, 3+ letters), superordinate (type words, the category's generic words, the item's
    super), the foil, a content word of the desc (part or associated), another item of the same category (related)"""
    w = (word or "").lower()
    if not w or not re.search(r"[^\W\d_]", w):
        return "garbled or empty", "empty or no letters"
    if re.search(r"[^\x00-\x7f]", w):
        return "other", "non-English"
    if re.search(r"[^a-z0-9'\-]", w):
        return "garbled or empty", "symbols"
    if len(w) == 1:
        return "garbled or empty", "single letter"
    if w in FUNCTION_WORDS:
        return "other", "function word"
    if len(w) >= 3 and any(a.startswith(w) and a != w for a in item["accept"] + item.get("name_forms", [])):
        return "other", "fragment of the name"
    v = _variants(w)
    sup = set(item["type"].lower().split()) | set(GENERIC_SUPER.get(item["category"], "").split()) | set(item.get("super", []))
    sup -= {"of", "kind", "piece", "form", "period", "natural", "musical", "household", "body"}
    if v & sup:
        return "category or superordinate word", "superordinate list"
    if v & set(item.get("foil_forms", [item["foil_name"]])):
        return "related same-category word", "the foil"
    dw = {x for x in re.findall(r"[a-z]+", item["desc"].lower()) if x not in FUNCTION_WORDS and len(x) > 2}
    if v & dw:
        return "part or associated word", "a word of the desc"
    same = set()
    for it in items:
        if it["category"] == item["category"] and it["id"] != item["id"]:
            same |= set(it["accept"]) | set(it.get("name_forms", []))
    if v & same:
        return "related same-category word", "another item of the category"
    return None, None


def items_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def smoke_idx(n: int) -> list:
    """SMOKE_N items spread over the file (deterministic)"""
    return sorted({int(round(x)) for x in [i * (n - 1) / (SMOKE_N - 1) for i in range(SMOKE_N)]})


def cname5(c: dict) -> str:
    m = c["mode"]
    if m in ("protect_name", "protect_foil"):
        return f"{m}|k{c['k']}"
    if m == "dis_protect":
        return f"dis_protect|s{c['seed']}"
    return _mods()[1].cname4(c)


def code5(c: dict) -> int:
    if c["mode"] in NEW_CODE5:
        return NEW_CODE5[c["mode"]]
    return _mods()[1].code4(c)


def plan5(c: dict, sn: str):
    """new tokens to generate for this condition and set (1 = next-token readout only), None = not run"""
    m, n = c["mode"], cname5(c)
    if m in ("protect_name", "protect_foil"):
        return NAME_MAX_NEW if sn == "name" else None
    if m == "protect":
        return {"name": NAME_MAX_NEW, "fact": FACT_MAX_NEW, "know": 1}.get(sn)
    if m == "dis_protect":
        return 1 if sn in ("recog", "prop", "know") else None
    gen = n in GEN_CONDS
    if sn == "name":
        return NAME_MAX_NEW if gen else 1
    if sn == "fact":
        return FACT_MAX_NEW if gen else None
    return 1


def _mods():
    """Run 2's and Run 4's modules, imported with Modal hidden so that their apps are not defined in this container"""
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_answers as R4
        import lesion_formats as R2
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4


# ------------------------------------------------------------------------------------------------------------ new edit
def _dis_protect_edit(ops, layer: int, k: int, mask, Q, mu_l, cls, fo, prot_rows, lengths, *, stats=None, pst=None, pos_chunk: int = 512):
    """dis_basis (R2._basis_edit, alpha 1: h <- h - Q_S Q_S^T (h - mu), S the k columns of the rotation with the largest
    |Q^T (h - mu)|) with the k selected basis vectors orthogonalized to the row's protected token atoms (R4._protect_edit's
    rule): A_perp = A - (A P) P^T, P an orthonormal basis of the atoms. pst logs ||delta_protect|| / ||delta_dis|| as
    R4._protect_edit does"""
    import torch
    from jsp import interv

    R2, _ = _mods()

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        Qd = Q.to(dv)
        cache, Ps = {}, []
        for ids in prot_rows:
            key = tuple(int(x) for x in ids)
            if key not in cache:
                cache[key] = R2._orth(ops.atoms(layer, list(key)).float().to(dv))
            Ps.append(cache[key])
        m = max(p.shape[1] for p in Ps)
        Pp = torch.zeros(len(Ps), Ps[0].shape[0], m, device=dv)
        for r_, p in enumerate(Ps):
            Pp[r_, :, : p.shape[1]] = p
        last = sel[:, 1] == (lengths.to(dv)[sel[:, 0]] - 1)
        delta = torch.empty_like(h)
        ratio = torch.empty(h.shape[0], device=dv)
        for s in range(0, h.shape[0], pos_chunk):
            x = h[s : s + pos_chunk] - mu[s : s + pos_chunk]
            c = x @ Qd
            idx = c.abs().topk(k, dim=-1).indices
            dj = torch.zeros_like(c).scatter_(1, idx, c.gather(1, idx)) @ Qd.T
            A = Qd.T[idx]
            Pr = Pp[sel[s : s + pos_chunk, 0]]
            Ap = A - (A @ Pr) @ Pr.transpose(1, 2)
            dp = interv._remove_span(x, Ap)
            delta[s : s + pos_chunk] = dp
            ratio[s : s + pos_chunk] = dp.norm(dim=-1) / dj.norm(dim=-1).clamp_min(1e-9)
            del A, Ap, Pr
        if pst is not None:
            rec = pst.setdefault(int(layer), [0.0, 0, 0.0, 0, 0.0, 0.0])
            rec[0] += float(ratio.sum())
            rec[1] += int(ratio.numel())
            rec[2] += float(ratio[last].sum())
            rec[3] += int(last.sum())
            rec[4] += float((ratio**2).sum())
            rec[5] += float((ratio[last] ** 2).sum())
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _pst_summary(pst: dict) -> dict:
    tot = {k_: sum(v[k_] for v in pst.values()) for k_ in range(6)}
    return {"ratio_all": tot[0] / max(tot[1], 1), "ratio_last": tot[2] / max(tot[3], 1), "energy_all": tot[4] / max(tot[1], 1),
            "energy_last": tot[5] / max(tot[3], 1), "n_all": tot[1], "n_last": tot[3],
            "by_layer": {int(l): [v[0] / max(v[1], 1), v[2] / max(v[3], 1)] for l, v in sorted(pst.items())}}


# ------------------------------------------------------------------------------------------------------- readout sets
def build_sets(lm, R2, items: list, idx_run: list, AB: dict) -> dict:
    """name -> {prompts, rows, fold, read, stream, mt, mr, prot (+ gold, prot_name, prot_foil for NAME)}. fold = the item's
    position in idx_run % 2 (= its file index in the full run; both orders of an item share it). prompt order: items in file
    order, orders 0 then 1 within an item"""
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    sets: dict = {}

    def add(sn, prompts, rows, read, prot, **extra):
        sets[sn] = {"prompts": prompts, "rows": rows, "fold": [r["pos"] % 2 for r in rows], "read": read, "stream": STREAMS5[sn],
                    "mt": BATCH5[sn][0], "mr": BATCH5[sn][1], "prot": prot, **extra}

    rows = [{"item": i, "pos": p} for p, i in enumerate(idx_run)]
    gold = [R2._first_ids(lm, items[i]["accept"]) for i in idx_run]
    add("name", [lm.chat(NAME_Q.format(desc=items[i]["desc"])) for i in idx_run], rows, "name", gold, gold=gold,
        gold_strict=[R2._word_ids(lm, items[i]["accept"]) for i in idx_run],
        prot_name=[R2._first_ids(lm, items[i]["name_forms"]) for i in idx_run],
        prot_foil=[R2._first_ids(lm, items[i]["foil_forms"]) for i in idx_run])
    for sn in ("recog", "prop", "know"):
        prompts, rws = [], []
        for p_, i in enumerate(idx_run):
            it = items[i]
            for order in (0, 1):
                if sn == "recog":
                    x, y = (it["name"], it["foil_name"]) if order == 0 else (it["foil_name"], it["name"])
                    prompts.append(lm.chat(RECOG_Q.format(desc=it["desc"], x=x, y=y)))
                elif sn == "prop":
                    p, q = (it["prop_true"], it["prop_false"]) if order == 0 else (it["prop_false"], it["prop_true"])
                    prompts.append(lm.chat(PROP_Q.format(desc=it["desc"], p=p, q=q)))
                else:
                    prompts.append(lm.chat(KNOW_Q.format(desc=it["desc"], opts=KNOW_OPTS[order])))
                rws.append({"item": i, "pos": p_, "order": order})
        add(sn, prompts, rws, "ab", [ABI] * len(rws))
    add("fact", [lm.chat(FACT_Q.format(desc=items[i]["desc"])) for i in idx_run], [dict(r) for r in rows], "fact", gold)
    return sets


# ======================================================================================================= GPU worker
def _run5(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4 = _mods()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    alpha_mm, kd = float(cfg["alpha_mm"]), int(cfg["kd"])
    conds = [c for c in CONDS5 if cname5(c) not in set(cfg.get("skip_conds", []))]
    if conds[0]["mode"] != "clean":
        raise RuntimeError("clean must run first")
    names = [cname5(c) for c in conds]
    out_path = Path("/results") / "lw600" / "run5" / model_key / f"{stage}{tag}" / "results.json"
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
    items = json.load(open(ITEMS_PATH))["items"]
    idx_run = smoke_idx(len(items)) if smoke else list(range(len(items)))
    if cfg.get("items"):
        idx_run = [int(x) for x in cfg["items"]]
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    band = list(spec["band"])
    ops = LensOps(lm, lens, cache_layers=len(band) + 1)
    if not set(band) <= set(int(x) for x in ops.layers):
        raise RuntimeError("lens misses band layers")
    dev, D = lm.device, lm.d_model
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    LET = {L: R2._single_ids(lm, [L, " " + L]) for L in "ABCDE"}
    eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(lm.tok.pad_token_id)
    result = {"lw600": "run5_anomia", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": band, "stage": stage,
              "tag": tag, "cfg": cfg, "conds": names, "cond_specs": conds, "alpha_mm": alpha_mm, "kd": kd, "ab_ids": AB, "letter_ids": LET,
              "items": {"path": ITEMS_REL, "sha256": items_sha(ITEMS_PATH), "n": len(items), "idx_run": idx_run},
              "sets": {}, "removed": {}, "exempt": {}, "seconds": {}, "judge": {}, "log": log_lines,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    sets = build_sets(lm, R2, items, idx_run, AB)
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag}, {len(idx_run)} items, conds {names}")
    for sn, S in sets.items():
        result["sets"][sn] = {"read": S["read"], "n_prompts": len(S["prompts"]), "rows": S["rows"], "example": S["prompts"][0][-600:], "conds": {}}
        if sn == "name":
            result["sets"][sn]["n_ids"] = {k_: [len(x) for x in S[k_]] for k_ in ("gold", "gold_strict", "prot_name", "prot_foil")}

    def class_means(prompts, fold, mt, mr):
        """Pass 1 of run_multimodel_jabl.run_set (as Runs 1 to 4)"""
        acc = {l: torch.zeros(6, D, dtype=torch.float64, device=dev) for l in band}
        cnt = torch.zeros(6, dtype=torch.float64, device=dev)
        for idx in token_batches(lm, prompts, max_tokens=mt, max_rows=mr):
            b = lm.encode([prompts[i] for i in idx])
            attn = b.attn.bool()
            cls = R2._position_classes(attn)
            W = R2._class_onehot(cls, torch.as_tensor(np.asarray(fold)[idx], device=dev))
            cnt += W.sum((0, 1)).double()
            lm.run(b, edits=[(l, R2._class_observer(l, W, acc)) for l in band])
            del b
        if bool((cnt <= 0).any()):
            raise RuntimeError(f"empty position class: {cnt.tolist()}")
        return {l: (s / cnt[:, None]).float().reshape(2, 3, -1) for l, s in acc.items()}

    for sn, S in sets.items():
        S["MU"] = class_means(S["prompts"], S["fold"], 12000, 64)
    log("class means done")

    # ---------------------------------------------------------------- edits of one condition on one batch (Run 4's make_edits)
    def make_edits(c, S, b, rows_idx, stream, bi, stats, exclude, Qrot=None, kd_=None, pst=None, fb=None):
        mode, k = c["mode"], c["k"]
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.as_tensor(1 - np.asarray(S["fold"])[rows_idx], device=dev)
        sd = S2._jab_seed(0 if c["seed"] is None else int(c["seed"]), stream, bi, code5(c))
        if mode == "topk_mean_pos":
            return [(l, R2._mean_edit(ops, l, k, attn, exclude, "topk_mean_pos", S["MU"][l], cls, fo, seed=sd, stats=stats)) for l in band]
        if mode == "matched_scaled":
            return [(l, R2._mean_edit_scaled(ops, l, k, attn, exclude, S["MU"][l], cls, fo, alpha=alpha_mm, seed=sd, stats=stats)) for l in band]
        if mode in ("protect", "protect_name", "protect_foil"):
            prot = [S[PROT_KEY[mode]][i] for i in rows_idx]
            return [(l, R4._protect_edit(ops, l, k, attn, exclude, S["MU"][l], cls, fo, prot, b.lengths, stats=stats, pst=pst)) for l in band]
        if mode in ("dis_basis", "basis_mean"):
            kk = int(kd_) if mode == "dis_basis" else int(k)
            return [(l, R2._basis_edit(l, kk, attn, Qrot[l], S["MU"][l], cls, fo, alpha=1.0, stats=stats)) for l in band]
        if mode == "dis_protect":
            prot = [S["prot"][i] for i in rows_idx]
            return [(l, _dis_protect_edit(ops, l, int(kd_), attn, Qrot[l], S["MU"][l], cls, fo, prot, b.lengths, stats=stats, pst=pst)) for l in band]
        if mode == "ll_mean":
            return [(l, R4._ll_edit(ops, l, k, attn, exclude, S["MU"][l], cls, fo, stats=stats)) for l in band]
        raise KeyError(mode)

    # ---------------------------------------------------------------- smoke: replay Run 4's smoke text check
    if smoke and cfg.get("text_ref"):
        t0 = time.time()
        TX = R4.TEXT
        pool_tasks = json.load(open("/root/data/taskpool.json"))["tasks"]
        cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
        pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())[: TX["smoke_n"]]
        TS = {"prompts": [pool_tasks[i]["text"] for i in pick], "fold": np.arange(len(pick)) % 2}
        TS["MU"] = class_means(TS["prompts"], TS["fold"], TX["mt"], TX["mr"])
        bl = token_batches(lm, TS["prompts"], max_tokens=TX["mt"], max_rows=TX["mr"])
        ref = []
        for bi, bidx in enumerate(bl):
            b = lm.encode([TS["prompts"][i] for i in bidx])
            ref.append((C.clean_top_tokens(lm, b, R2.EK).cpu(), S2._top1_all(lm, b).cpu()))
            del b

        def flip(c, Qrot=None, kd_=None):
            ag = []
            for bi, bidx in enumerate(bl):
                b = lm.encode([TS["prompts"][i] for i in bidx])
                eds = make_edits(c, TS, b, bidx, TX["stream"], bi, {}, ref[bi][0].to(dev), Qrot=Qrot, kd_=kd_)
                top = S2._top1_all(lm, b, eds)
                attn = b.attn.bool()
                ag += (((top == ref[bi][1].to(dev)) & attn).sum(1).float() / attn.sum(1).float()).tolist()
                del b
            return 1 - float(np.mean(ag))

        tc = {"n": len(pick), "names": [str(pool_tasks[i]["id"]) for i in pick], "flip": {}, "ref": cfg["text_ref"], "kd_smoke": int(cfg["kd_smoke"])}
        for c in (JIN, LL, MMS):
            tc["flip"][cname5(c)] = flip(c)
        Q0 = {l: R2._rotation(D, 0, l, dev) for l in band}
        tc["flip"]["dis_basis|s0"] = flip(DIS[0], Qrot=Q0, kd_=int(cfg["kd_smoke"]))
        del Q0
        torch.cuda.empty_cache()
        tc["diff"] = {k_: tc["flip"][k_] - float(cfg["text_ref"][k_]) for k_ in tc["flip"] if k_ in cfg["text_ref"]}
        tc["seconds"] = time.time() - t0
        result["text_check"] = tc
        log(f"text check (Run 4 smoke replay): {json.dumps({k_: round(v, 5) for k_, v in tc['diff'].items()})}")
        save()

    # ---------------------------------------------------------------- one condition on one set
    def batch_of(live, seqs):
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(live), L), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def read0(S, i, lg):
        lp = lg.log_softmax(-1)
        top = int(lg.argmax())
        if S["read"] == "name":
            g = S["gold"][i]
            keep = torch.ones(lg.shape[0], dtype=torch.bool, device=lg.device)
            keep[torch.as_tensor(g, dtype=torch.long, device=lg.device)] = False
            g2 = S["gold_strict"][i]
            ms = None
            if g2:
                keep2 = torch.ones(lg.shape[0], dtype=torch.bool, device=lg.device)
                keep2[torch.as_tensor(g2, dtype=torch.long, device=lg.device)] = False
                ms = float(torch.logsumexp(lg[keep2.logical_not()], 0) - torch.logsumexp(lg[keep2], 0))
            return {"margin": float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[keep], 0)), "logp_gold": float(torch.logsumexp(lp[g], 0)),
                    "margin_strict": ms, "top": top, "top_text": lm.tok.decode([top]), "top_gold": int(top in set(g))}
        if S["read"] == "ab":
            la, lb = torch.logsumexp(lg[AB["A"]], 0), torch.logsumexp(lg[AB["B"]], 0)
            return {"z": float(la - lb), "mass": float(lp[ABI].exp().sum()), "top": top}
        return {"top": top, "top_text": lm.tok.decode([top])}

    def run_set(c, S, max_new, Qrot):
        """Run 4's describe loop: greedy, the condition's edit at every real position of every step, the intact top-10
        exclusion recomputed each step (J-selecting modes). step 0 is the next-token readout"""
        out, rem, pst = {}, [0.0, 0], {}
        jm = c["mode"] in J_MODES5
        allrows = list(range(len(S["prompts"])))
        for ci, ch in enumerate(token_batches(lm, S["prompts"], max_tokens=S["mt"], max_rows=S["mr"])):
            rows = [allrows[j] for j in ch]
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in rows}
            start = {i: len(seqs[i]) for i in rows}
            live = list(rows)
            for step in range(max_new):
                if not live:
                    break
                b = batch_of(live, seqs)
                st: dict = {}
                if c["mode"] == "clean":
                    eds = []
                else:
                    ex = C.clean_top_tokens(lm, b, R2.EK) if jm else None
                    eds = make_edits(c, S, b, live, S["stream"], ci * 1000 + step, st if step == 0 else None, ex, Qrot=Qrot, kd_=kd,
                                     pst=pst if step == 0 else None)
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
                        continue
                    seqs[i].append(int(nxt[j]))
                    still.append(i)
                live = still
                del b, lg
            if max_new > 1:
                for i in rows:
                    out[i]["text"] = lm.tok.decode(seqs[i][start[i]:], skip_special_tokens=True).strip()
                    out[i]["n_new"] = len(seqs[i]) - start[i]
            torch.cuda.empty_cache()
        bad = [i for i, o in out.items() if any(isinstance(x, float) and not np.isfinite(x) for x in o.values())]
        if bad:
            raise RuntimeError(f"non-finite outputs rows {bad[:5]}")
        return out, (rem[0] / rem[1] if rem[1] else None), pst

    # ---------------------------------------------------------------- conditions outer, sets inner
    for c, c_ in zip(conds, names):
        t_c = time.time()
        Qrot = {l: R2._rotation(D, c["seed"], l, dev) for l in band} if c["mode"] in ("dis_basis", "dis_protect") else None
        for sn, S in sets.items():
            mx = plan5(c, sn)
            if mx is None:
                continue
            t_s = time.time()
            out, rm, pst = run_set(c, S, mx, Qrot)
            if sn == "fact":
                gp = [lm.chat(GUESS_Q.format(fact=out[i]["text"], type=items[S["rows"][i]["item"]]["type"])) for i in range(len(S["prompts"]))]
                gout = lm.generate_batch(gp, max_new_tokens=GUESS_MAX_NEW, batch_size=48)
                for i, g in enumerate(gout):
                    it = items[S["rows"][i]["item"]]
                    out[i]["guess"] = g.strip()
                    out[i]["guess_correct"] = int(name_correct(g, it["accept"]))
                    out[i]["leaked"] = int(leaked(out[i]["text"], it["accept"]))
            if sn == "name" and mx > 1:
                for i in out:
                    it = items[S["rows"][i]["item"]]
                    out[i]["first"] = first_word(out[i]["text"])
                    out[i]["correct"] = int(name_correct(out[i]["text"], it["accept"]))
            result["sets"][sn]["conds"][c_] = {str(i): o for i, o in sorted(out.items())}
            result["removed"].setdefault(c_, {})[sn] = rm
            result["seconds"].setdefault(c_, {})[sn] = time.time() - t_s
            if pst:
                result["exempt"].setdefault(c_, {})[sn] = _pst_summary(pst)
            if sn == "name" and mx > 1:
                acc = float(np.mean([o["correct"] for o in out.values()]))
                log(f"  {c_} {sn}: acc {acc:.3f}, mean margin {np.mean([o['margin'] for o in out.values()]):.3f} ({time.time()-t_s:.0f}s)")
            elif sn == "fact":
                log(f"  {c_} fact: guess acc {np.mean([o['guess_correct'] for o in out.values()]):.3f}, leak "
                    f"{np.mean([o['leaked'] for o in out.values()]):.3f} ({time.time()-t_s:.0f}s)")
            save()
        del Qrot
        torch.cuda.empty_cache()
        rv = [v for v in result["removed"].get(c_, {}).values() if v is not None]
        log(f"{c_}: {time.time()-t_c:.0f}s, removed {np.mean(rv) if rv else 0:.4f}")

    # ---------------------------------------------------------------- judge (intact model) on NAME failures
    S = sets["name"]
    for c_ in JUDGE_CONDS:
        recs = result["sets"]["name"]["conds"].get(c_)
        if not recs:
            continue
        fails = [int(i) for i, o in recs.items() if not o["correct"]]
        jrows, prompts = [], []
        for i in fails:
            it = items[S["rows"][i]["item"]]
            w = recs[str(i)]["first"]
            prompts.append(lm.chat(JUDGE_Q.format(desc=it["desc"], name=it["name"], word=w if w else "(nothing)", type=it["type"])))
            jrows.append(i)
        jout = {}
        for bidx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
            b = lm.encode([prompts[j] for j in bidx])
            lg, _ = lm.next_logits(b)
            lg = lg.float()
            for jj, j in enumerate(bidx):
                sc = {L: float(torch.logsumexp(lg[jj, ids_], 0)) for L, ids_ in LET.items()}
                L = max(sc, key=sc.get)
                jout[str(jrows[j])] = {"word": recs[str(jrows[j])]["first"], "letter": L, "type": JUDGE_TYPES[L], "scores": sc}
            del b
        result["judge"][c_] = jout
        log(f"judge {c_}: {len(jout)} failures judged")
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= CPU check
def _cpu_check5(model_key: str) -> dict:
    """prompts, answer ids, plans and examples of every readout, tokenizer only"""
    import numpy as np
    from jsp.ctx import token_batches

    R2, _ = _mods()
    lm = R2._TokLM(R2.MODELS[model_key]["model_id"])
    items = json.load(open(ITEMS_PATH))["items"]
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    sets = build_sets(lm, R2, items, list(range(len(items))), AB)
    out: dict = {"model_key": model_key, "n_items": len(items), "items_sha256": items_sha(ITEMS_PATH), "checks": {}, "plans": {}, "examples": {}}
    S = sets["name"]
    out["checks"]["gold_ids_nonempty"] = all(len(g) > 0 for g in S["gold"])
    out["checks"]["gold_strict_ids_nonempty"] = all(len(g) > 0 for g in S["gold_strict"])
    out["checks"]["name_ids_nonempty"] = all(len(g) > 0 for g in S["prot_name"])
    out["checks"]["foil_ids_nonempty"] = all(len(g) > 0 for g in S["prot_foil"])
    out["checks"]["ab_ids"] = bool(AB["A"] and AB["B"])
    out["checks"]["letters_single"] = all(len(R2._single_ids(lm, [L, " " + L])) > 0 for L in "ABCDE")
    out["gold_foil_overlap"] = [[items[i]["id"], [lm.tok.decode([t]) for t in sorted(set(S["gold"][i]) & set(S["prot_foil"][i]))]]
                                for i in range(len(items)) if set(S["gold"][i]) & set(S["prot_foil"][i])]
    out["n_ids"] = {k_: {"mean": float(np.mean([len(x) for x in S[k_]])), "min": int(min(len(x) for x in S[k_])), "max": int(max(len(x) for x in S[k_]))}
                    for k_ in ("gold", "gold_strict", "prot_name", "prot_foil")}
    out["id_examples"] = [[items[i]["id"], [lm.tok.decode([t]) for t in S["gold"][i]], [lm.tok.decode([t]) for t in S["prot_foil"][i]]]
                          for i in range(0, len(items), 15)]
    for sn, S_ in sets.items():
        lens = [len(x) for x in lm.tok(S_["prompts"], add_special_tokens=False).input_ids]
        bs = token_batches(lm, S_["prompts"], max_tokens=S_["mt"], max_rows=S_["mr"])
        out["plans"][sn] = {"rows": len(S_["prompts"]), "batches": len(bs), "max_len": int(max(lens)), "mean_len": float(np.mean(lens)),
                            "single_row_batches": sum(len(b_) == 1 for b_ in bs)}
        out["examples"][sn] = [S_["prompts"][0][-500:], S_["prompts"][1][-300:]]
    out["checks"]["no_single_row_batch"] = all(v["single_row_batches"] == 0 for v in out["plans"].values())
    out["smoke_items"] = [items[i]["id"] for i in smoke_idx(len(items))]
    out["all_pass"] = all(v for v in out["checks"].values() if isinstance(v, bool))
    return out


# ======================================================================================================= Modal app
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP5", "lw600-anomia"))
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
        .add_local_file(str(WS / POOL_REL), "/root/data/taskpool.json")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(WS / ITEMS_REL), ITEMS_PATH)
    )
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=3 * 3600, startup_timeout=1200, memory=98304, cpu=8)
    def run5(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run5(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(image=image, volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=1200, cpu=4, memory=16384)
    def cpu_check5(model_key: str) -> dict:
        return _cpu_check5(model_key)
