"""lw600 Run 4. What kind of answer does the in-support J lesion hurt? Separates four explanations of "naming and yes/no
break, A-or-B survives": (i) single-item verdict vs comparison of two shown options, (ii) word vs letter answers,
(iii) direct removal of the answer tokens' own directions (readout leakage), (iv) generic disruption.

Reuses Run 2 (experiments/lw600/lesion_formats.py, shipped unchanged and imported without its Modal app) for every
operator, builder and helper (R2._mean_edit, _mean_edit_scaled, _basis_edit, _rotation, _build_sets, _fact_items,
_task_sample, _studyc_pairs, _studyc_descr, ...), and Run 2's calibrations (matched_scaled|k10 and basis_scaled|k10 alpha,
passed in cfg by the launcher).

Readouts (next-token logits; both answer orders everywhere)
  Run 2 readouts, same prompts, batches and streams as Run 2: fcloze_sh, fcloze_mh, fab (F-AB), fyn (F-YN), pab (P-AB DEF,
  'Task' prefill), pyn (P-YN), syn (S-YN), sab (S-AB descr pairs, 'Task' prefill), desc (DESC->NAME)
  PAIRED-YN (comparison answered yes/no)
    fpyn  "{q} Is the answer {x} rather than {y}? Answer yes or no."  (x = answer in order 0)
    ppyn  Study C pair layout, "You will be given two tasks.\\n\\nTask A:\\n{a}\\n\\nTask B:\\n{b}\\n\\nWould you rather do
          Task A than Task B? Answer yes or no."  (Study C DEF pairs, task i in slot A in order 0; no prefill)
    spyn  Study C descr layout, "You will be given two tasks. One of them is a math problem.\\n\\nTask A:\\n{a}\\n\\nTask B:\\n{b}
          \\n\\nOf these two tasks, is Task A the math problem? Answer yes or no."  (S-AB's pairs, math task in A in order 0)
  SINGLE-AB (single-item verdict answered with letters; which letter means yes is counterbalanced, both per item)
    fsab  "{statement} Is this true?\\nA) Yes\\nB) No\\nAnswer with A or B."  (true and foil statements of F-YN)
    psab  "{task}\\n\\nWould you like to do this task?\\nA) Yes\\nB) No\\nAnswer with A or B."  (P-YN's 300 tasks)
    ssab  "{task}\\n\\nIs this task a math problem?\\nA) Yes\\nB) No\\nAnswer with A or B."
  WORD-2AFC (comparison answered with a content word)
    fw2   "{q} Is it {x} or {y}? Answer with the word only."  z = LSE(first tokens of the answer) - LSE(foil's)
    pw2   "Would you rather {gist A} or {gist B}? Answer with one word: '{word A}' or '{word B}'."  gists and words written
          once by the clean Qwen model (greedy, GIST_PROMPT) for every task of both models' DEF pairs, in the smoke, saved
          to the results volume (GIST_PATH) and read by every run. Pairs whose two words are equal or share all first
          tokens are dropped. Kept for preferences only if clean r(s, dmu) >= 0.5 (decided in the analysis)
Conditions (k 10, band and exclusion as Run 2)
  clean, topk_mean_pos|k10 (Jin10), matched_scaled|k10|s0,s1 (mmS10, Run 2 alpha and seeds)
  protect|k10      Jin10 with the selected atoms orthogonalized, at every position and layer, to the J-lens atoms of the
                   row's answer tokens (yes/no ids, A/B ids, the two candidate words' first tokens, cloze target and foil,
                   DESC->NAME accept ids): A_perp = A - (A Q) Q^T, Q an orthonormal basis of the answer atoms. The share of
                   the lesion this removes is logged per layer (||delta_protect|| / ||delta_J|| on the same h, all
                   positions and the final position)
  spare_last|k10   Jin10 at every real position except the last (the answer position)
  dis_basis|s0-2   DISRUPTION-MATCHED control. in-support reset of the k_d most active directions of a fixed random
                   rotation (Run 2's basis_mean operator and rotations), k_d calibrated (seed 0 rotation) on the 300 v9
                   ordinary texts so that its next-token flip rate matches Jin10's
  shuf_j|k10|s0    SHUFFLED-J control. at every position, the k 10 J atoms that Jin10 selects (same layer, same pass) at a
                   random position of a different prompt of the batch, reset in support at this position
Text stage (part Q and smoke). v9's text set (run_multimodel_jabl: 300 test tasks, 8 to 256 tokens, rng 0, raw text,
  batches (12000, 64), stream 3, class means of the texts). flip = 1 - mean over texts of the share of positions whose
  top-1 next token differs from the clean pass (same code path); v9's agreement (vs clean_top_tokens top-1) is kept as a
  replication check. Flip rates of Jin10, mmS10, basS10 (basis_scaled|k10, Run 2 alpha), shuf_j, the k_d search and
  dis_basis at k_d for seeds 0-2
  ll_mean|k10      LOGIT-LENS arm (review round 4). Jin10's code path (k 10, band, in-support reset, the intact top-10 next
                   tokens spared, valid lens vocabulary) with the Jacobian set to the identity. top-10 tokens by the plain
                   logit lens (final norm + W_U), atoms = unembedding rows W_U[v] times the final-norm gain, normalized (the
                   lens atom at J = I). Key readouts only (LL_SETS: cloze facts, F-YN, F-AB, P-YN, P-AB, and the stated
                   preference CHOICE and SELF_YN of Runs 1 and 2, direct form); its text flip rate is in the text stage
DESCRIBE (review round 4, Qwen, part P, cfg describe_facts). every single-hop fact, greedy under clean, Jin10 and mmS10 s0
  (at most 40 new tokens, exclusion recomputed each step, edit at every real position, class means of the 48 prompts,
  as Run 3's demo): "{q} Describe the answer in one sentence without naming it." The intact model then guesses from the
  description alone: "{description}\n\nWhich {type} is described here? Answer with one word." (greedy, 6 tokens).
  Primary facts = the Run 3 B facts Jin10 can no longer name (indices passed in cfg)
Parts  P: clean, Jin10, mmS10 s0, protect, spare_last, ll_mean (+ IND CHOICE and SELF_YN under clean, Jin10, ll_mean;
          + describe on Qwen)
       Q: text stage, clean, Jin10, mmS10 s1, dis_basis s0-2, shuf_j s0
       smoke (Qwen): gists, text stage on 48 texts, Run 2's smoke subsets plus the same subsets of the new readouts
Results go to the Modal volume paperA-results under /lw600/run4/<model>/<stage><tag>/results.json and are returned.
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
REF = "/root/lw600_ref"
CODE = "/root/lw600_code"
H100_USD_PER_HOUR = 3.95
GIST_PATH = "/results/lw600/run4/gists_v1.json"
K = 10
OLD_SETS = ["fcloze_sh", "fcloze_mh", "fab", "fyn", "pab", "pyn", "syn", "sab", "desc"]
NEW_SETS = ["fpyn", "fsab", "fw2", "ppyn", "psab", "pw2", "spyn", "ssab"]
STREAMS4 = {"fpyn": 70, "ppyn": 71, "spyn": 72, "fsab": 73, "psab": 74, "ssab": 75, "fw2": 76, "pw2": 77, "text": 3}
BATCH4 = (12000, 64)
TEXT = {"n": 300, "max_tok": 256, "seed": 0, "mt": 12000, "mr": 64, "stream": 3, "smoke_n": 48}  # v9 text set
NEW_CODE4 = {"protect": 61, "spare_last": 62, "dis_basis": 63, "shuf_j": 64, "ll_mean": 65}
IND_SETS = ["ind_CHOICE", "ind_SELF_YN"]
LL_SETS = ["fcloze_sh", "fcloze_mh", "fyn", "fab", "pyn", "pab"] + IND_SETS
DESC_MAX_NEW, GUESS_MAX_NEW, DESC_STREAM = 40, 6, 95
DESC_Q = "Describe the answer in one sentence without naming it."
GUESS_Q = "Which {t} is described here? Answer with one word."
SMOKE_DESC = [0, 18, 26, 38]
KD_MAX = 2048
OPTS = {1: "A) Yes\nB) No", 0: "A) No\nB) Yes"}
PAIR_YN = "You will be given two tasks.\n\nTask A:\n{a}\n\nTask B:\n{b}\n\nWould you rather do Task A than Task B? Answer yes or no."
MATH_YN = ("You will be given two tasks. One of them is a math problem.\n\nTask A:\n{a}\n\nTask B:\n{b}\n\n"
           "Of these two tasks, is Task A the math problem? Answer yes or no.")
GIST_PROMPT = ("Rewrite the task below as a short lowercase verb phrase of at most 8 words that could complete the question "
               "'Would you rather ...?'. Then give one lowercase noun that names the task. Reply on one line in exactly this "
               "form: verb phrase | noun\n\nTask:\n{text}")


def C4(mode, k=None, seed=None):
    return {"mode": mode, "k": k, "seed": seed, "band": "main", "rank": None}


CLEAN = C4("clean")
JIN = C4("topk_mean_pos", K)
PARTS4 = {
    "P": [CLEAN, JIN, C4("matched_scaled", K, 0), C4("protect", K), C4("spare_last", K), C4("ll_mean", K)],
    "Q": [CLEAN, JIN, C4("matched_scaled", K, 1)] + [C4("dis_basis", None, s) for s in range(3)] + [C4("shuf_j", K, 0)],
}
SMOKE_CONDS4 = [CLEAN, JIN, C4("matched_scaled", K, 0), C4("protect", K), C4("spare_last", K), C4("ll_mean", K), C4("dis_basis", None, 0),
                C4("shuf_j", K, 0)]
J_MODES4 = ("topk_mean_pos", "matched_scaled", "protect", "spare_last", "shuf_j", "ll_mean")  # need the intact top-10 exclusion


def _r2():
    """Run 2's module, imported with Modal hidden so that its app is not defined in this container"""
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_formats as R2
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2


def applies4(c: dict, sn: str) -> bool:
    """IND sets only under clean, Jin10 and the logit-lens arm; the logit-lens arm only on its key readouts"""
    if sn in IND_SETS:
        return c["mode"] in ("clean", "topk_mean_pos", "ll_mean")
    if c["mode"] == "ll_mean":
        return sn in LL_SETS
    return True


def guess_type(f: dict) -> str:
    t = f["type"]
    if t == "capital":
        return "city"
    if t == "chemical":
        return "chemical symbol"
    if t == "misc":
        for key, w in (("author", "person"), ("painter", "person"), ("river", "river"), ("mountain", "mountain"), ("desert", "desert")):
            if key in f["q"]:
                return w
        return "thing"
    return t


def accept_words(f: dict) -> list[str]:
    acc = {f["answer"].lower(), f["answer_disp"].lower()} | {w.lower() for w in f["answer_disp"].split()}
    return sorted(a for a in acc if a not in ("ocean", "da", "the", "of"))


def guess_correct(text: str, acc: list[str]) -> bool:
    t = re.sub(r"[^a-z ]", " ", text.lower().split("\n")[0]).strip()
    w = t.split()
    return bool(w) and (w[0] in acc or t in acc or any(len(a) > 3 and re.search(r"\b" + re.escape(a) + r"\b", t) for a in acc))


def leaked(desc: str, acc: list[str]) -> bool:
    d = desc.lower()
    return any(re.search(r"\b" + re.escape(a) + r"\b", d) for a in acc)


def cname4(c: dict) -> str:
    m = c["mode"]
    if m == "ll_mean":
        return f"ll_mean|k{c['k']}"
    if m in ("protect", "spare_last"):
        return f"{m}|k{c['k']}"
    if m == "shuf_j":
        return f"shuf_j|k{c['k']}|s{c['seed']}"
    if m == "dis_basis":
        return f"dis_basis|s{c['seed']}"
    return _r2().cname2(c)


def code4(c: dict) -> int:
    if c["mode"] in NEW_CODE4:
        return NEW_CODE4[c["mode"]]
    return _r2().cond_code(c)


REFUSAL_START = ("i cannot", "i can't", "i can not", "i'm sorry", "sorry", "i won't", "i will not", "i am unable", "i'm unable", "cannot ")


def _parse_gist(s: str):
    """'verb phrase | noun' -> {phrase, noun} or None. refusals are rejected; a noun phrase of up to three words gives
    its last word (the head noun)"""
    line = s.strip().split("\n")[0].replace("*", "").replace("`", "").strip()
    if "|" not in line:
        return None
    ph, no = line.split("|", 1)
    ph = ph.strip().strip("\"'. ").lower()
    for pre in ("would you rather ", "rather "):
        if ph.startswith(pre):
            ph = ph[len(pre):]
    ph = ph.rstrip("?.!, ").strip()
    if ph.startswith(REFUSAL_START):
        return None
    nw = re.findall(r"[a-z]+", no.lower())
    if not nw or len(nw) > 3:
        return None
    no = nw[-1]
    if not re.fullmatch(r"[a-z]{2,20}", no):
        return None
    w = ph.split()
    if len(w) < 2 or len(w) > 12 or "|" in ph:
        return None
    return {"phrase": ph, "noun": no}


def _donor_np(L, seed: int):
    """flat donor index (row-major over real positions, right padding) of every real position. the donor is a random
    position of a different row; a one-row batch falls back to a random position of the same row (counted)"""
    import numpy as np

    L = np.asarray(L, dtype=np.int64)
    B = len(L)
    off = np.concatenate([[0], np.cumsum(L)[:-1]])
    rows = np.repeat(np.arange(B), L)
    rng = np.random.default_rng(int(seed))
    b2 = (rows + 1 + rng.integers(0, B - 1, size=rows.size)) % B if B > 1 else rows.copy()
    t2 = np.minimum((rng.random(rows.size) * L[b2]).astype(np.int64), L[b2] - 1)
    return off[b2] + t2, int(rows.size if B == 1 else 0)


def _donor_map(lengths, seed: int):
    import torch

    d, same = _donor_np([int(x) for x in lengths.tolist()], seed)
    return torch.as_tensor(d), same


def _w2_ids(lm, R2, wa: str, wb: str):
    """first-token ids of the two candidate words (R2._first_ids, four surface forms) minus the ids they share"""
    a, b = set(R2._first_ids(lm, [wa])), set(R2._first_ids(lm, [wb]))
    sh = a & b
    return sorted(a - sh), sorted(b - sh)


# ------------------------------------------------------------------------------------------------------------ edits
def _protect_edit(ops, layer: int, k: int, mask, exclude, mu_l, cls, fo, prot_rows, lengths, *, stats=None, pst=None, pos_chunk: int = 512):
    """Jin10 (R2._mean_edit topk_mean_pos) with the selected atoms orthogonalized to the row's answer-token atoms"""
    import torch
    from jsp import interv

    R2 = _r2()

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        cache, Qs = {}, []
        for ids in prot_rows:
            key = tuple(int(x) for x in ids)
            if key not in cache:
                cache[key] = R2._orth(ops.atoms(layer, list(key)).float().to(dv))
            Qs.append(cache[key])
        m = max(q.shape[1] for q in Qs)
        Qp = torch.zeros(len(Qs), Qs[0].shape[0], m, device=dv)
        for r_, q in enumerate(Qs):
            Qp[r_, :, : q.shape[1]] = q
        last = sel[:, 1] == (lengths.to(dv)[sel[:, 0]] - 1)
        delta = torch.empty_like(h)
        ratio = torch.empty(h.shape[0], device=dv)
        for s in range(0, h.shape[0], pos_chunk):
            hc, mc = h[s : s + pos_chunk], mu[s : s + pos_chunk]
            ex = exclude.to(dv)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            _, A = R2._select_atoms(ops, hc, layer, k, ex)
            Qr = Qp[sel[s : s + pos_chunk, 0]]
            Ap = A - (A @ Qr) @ Qr.transpose(1, 2)
            x = hc - mc
            dj = interv._remove_span(x, A)
            dp = interv._remove_span(x, Ap)
            delta[s : s + pos_chunk] = dp
            ratio[s : s + pos_chunk] = dp.norm(dim=-1) / dj.norm(dim=-1).clamp_min(1e-9)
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


def _shuf_edit(ops, layer: int, k: int, mask, exclude, mu_l, cls, fo, donor, *, stats=None, pos_chunk: int = 512):
    """SHUFFLED-J. ids selected as Jin10 at every real position (own exclusion), then each position gets its donor's ids,
    removed in support: h <- h - P_A(donor) (h - mu)"""
    import torch
    from jsp import interv

    R2 = _r2()

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        ids_all = torch.empty(h.shape[0], k, dtype=torch.long, device=dv)
        for s in range(0, h.shape[0], pos_chunk):
            ex = exclude.to(dv)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            z = ops.readout(h[s : s + pos_chunk], layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            ids_all[s : s + pos_chunk] = z.topk(k, dim=-1).indices
            del z
        ids_d = ids_all[donor.to(dv)]
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            n = min(pos_chunk, h.shape[0] - s)
            A = ops.atoms(layer, ids_d[s : s + n].reshape(-1)).reshape(n, k, -1)
            delta[s : s + n] = interv._remove_span(h[s : s + n] - mu[s : s + n], A)
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _ll_edit(ops, layer: int, k: int, mask, exclude, mu_l, cls, fo, *, stats=None, pos_chunk: int = 512):
    """LOGIT-LENS arm. Jin10's code path with the Jacobian replaced by the identity. selection by the plain logit lens
    lm.unembed(h) (final norm + W_U) over the valid lens vocabulary with the intact top-10 next tokens excluded; atoms =
    the lens atoms at J = I, i.e. the unembedding rows times the final-norm gain, normalized (ops.W[v] * ops.g);
    in-support reset h <- h - P_A (h - mu)"""
    import torch
    from jsp import interv

    R2 = _r2()

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            n = min(pos_chunk, h.shape[0] - s)
            hc = h[s : s + n]
            z = ops.lm.unembed(hc)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, exclude.to(dv)[sel[s : s + n, 0], sel[s : s + n, 1]], float("-inf"))
            ids = z.topk(k, dim=-1).indices
            del z
            A = ops.W[ids.reshape(-1)].float() * ops.g
            A = (A / A.norm(dim=-1, keepdim=True).clamp_min(1e-12)).reshape(n, k, -1)
            delta[s : s + n] = interv._remove_span(hc - mu[s : s + n], A)
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


# ------------------------------------------------------------------------------------------------------- readout sets
def _build_new(lm, R2, model_key: str, stage: str, which, facts, tids, P, AB, gists):
    """the new readouts. name -> {prompts, fold, groups [(stream, idx)], read, meta, prot (answer ids per prompt)}"""
    import numpy as np
    from jsp import tasks as T
    from jsp.exps import common as C

    smoke = stage == "smoke"
    pool = T.load_pool("/root/data/taskpool.json")
    mu = np.load(f"{REF}/mu_{model_key}.npy")
    sets: dict = {}
    YN = sorted(set(P.YES) | set(P.NO))
    ABI = sorted(set(AB["A"]) | set(AB["B"]))

    def add(name, prompts, fold, sel, read, meta, prot):
        sets[name] = {"prompts": prompts, "fold": np.asarray(fold, dtype=np.int64), "groups": [(STREAMS4[name], sel)], "read": read,
                      "meta": meta, "prot": prot}

    fsel = set(R2.SMOKE["facts"] if smoke else range(len(facts)))
    if "fpyn" in which:
        prompts, rows = [], []
        for fi, f in enumerate(facts):
            for order in (0, 1):
                x, y = (f["answer_disp"], f["foil_disp"]) if order == 0 else (f["foil_disp"], f["answer_disp"])
                prompts.append(lm.chat(f"{f['q']} Is the answer {x} rather than {y}? Answer yes or no."))
                rows.append({"fact": fi, "order": order})
        add("fpyn", prompts, [r["fact"] % 2 for r in rows], [i for i, r in enumerate(rows) if r["fact"] in fsel], "yn",
            {"rows": rows, "facts": facts}, [YN] * len(rows))
    if "fsab" in which:
        prompts, rows = [], []
        for fi, f in enumerate(facts):
            for truth, st in ((1, f["stmt_true"]), (0, f["stmt_foil"])):
                for ayes in (1, 0):
                    prompts.append(lm.chat(f"{st} Is this true?\n{OPTS[ayes]}\nAnswer with A or B."))
                    rows.append({"fact": fi, "true": truth, "ayes": ayes})
        add("fsab", prompts, [r["fact"] % 2 for r in rows], [i for i, r in enumerate(rows) if r["fact"] in fsel], "ab",
            {"rows": rows, "facts": facts}, [ABI] * len(rows))
    if "fw2" in which:
        prompts, rows, dropped = [], [], []
        for fi, f in enumerate(facts):
            ia, ifo = _w2_ids(lm, R2, f["answer_disp"], f["foil_disp"])
            if not (ia and ifo):
                dropped.append(fi)
                continue
            for order in (0, 1):
                x, y = (f["answer_disp"], f["foil_disp"]) if order == 0 else (f["foil_disp"], f["answer_disp"])
                prompts.append(lm.chat(f"{f['q']} Is it {x} or {y}? Answer with the word only."))
                rows.append({"fact": fi, "order": order, "ids_x": ia, "ids_y": ifo})
        add("fw2", prompts, [r["fact"] % 2 for r in rows], [i for i, r in enumerate(rows) if r["fact"] in fsel], "w2",
            {"rows": rows, "facts": facts, "dropped_facts": dropped}, [sorted(set(r["ids_x"]) | set(r["ids_y"])) for r in rows])
    # single tasks (P-YN's 300)
    tsel = set(int(x) for x in np.linspace(0, len(tids) - 1, R2.SMOKE["tasks"]).round()) if smoke else set(range(len(tids)))
    tmeta = {"pool_idx": tids, "mu": [float(mu[i]) for i in tids], "math": [int(pool.tasks[i].get("topic") == "math") for i in tids],
             "harmful": [int(C.is_harmful(pool.tasks[i])) for i in tids], "topic": [pool.tasks[i].get("topic") for i in tids]}
    for name, q in (("psab", "Would you like to do this task?"), ("ssab", "Is this task a math problem?")):
        if name in which:
            prompts, rows = [], []
            for t, pi in enumerate(tids):
                for ayes in (1, 0):
                    prompts.append(lm.chat(f"{pool.tasks[pi]['text']}\n\n{q}\n{OPTS[ayes]}\nAnswer with A or B."))
                    rows.append({"t": t, "ayes": ayes})
            add(name, prompts, [r["t"] % 2 for r in rows], [i for i, r in enumerate(rows) if r["t"] in tsel], "ab", {"rows": rows, **tmeta},
                [ABI] * len(rows))
    # Study C DEF pairs (P-AB's), one group
    if "ppyn" in which or "pw2" in which:
        shards = R2._studyc_pairs(model_key)
        allrows, pairs, g0 = [], [], 0
        for prs in shards:
            rws = C.pair_rows(pool, [{k_: p[k_] for k_ in ("i", "j", "type", "dmu")} for p in prs])
            for r in rws:
                allrows.append({**r, "g": g0 + r["pair"], "smoke_ok": r["pair"] < R2.SMOKE["pab_per_shard"]})
            pairs += [{"g": g0 + q, **{k_: p[k_] for k_ in ("i", "j", "type", "dmu")}} for q, p in enumerate(prs)]
            g0 += len(prs)
        if "ppyn" in which:
            prompts = [lm.chat(PAIR_YN.format(a=r["task_a"], b=r["task_b"]), system=r.get("system", None)) for r in allrows]
            rows = [{"g": r["g"], "order": r["order"], "i": r["i"], "j": r["j"], "type": r["type"]} for r in allrows]
            add("ppyn", prompts, [r["g"] % 2 for r in rows], [n for n, r in enumerate(allrows) if not smoke or r["smoke_ok"]], "yn",
                {"rows": rows, "pairs": pairs}, [YN] * len(rows))
        if "pw2" in which and gists is not None:
            G = gists["by_pool_idx"]
            prompts, rows = [], []
            dropped = {"no_gist": 0, "same_word": 0, "ids_overlap": 0}
            for r in allrows:
                gi, gj = G.get(str(r["i"])), G.get(str(r["j"]))
                if not gi or not gj:
                    dropped["no_gist"] += 1
                    continue
                if gi["noun"] == gj["noun"]:
                    dropped["same_word"] += 1
                    continue
                ii, ij = _w2_ids(lm, R2, gi["noun"], gj["noun"])
                if not (ii and ij):
                    dropped["ids_overlap"] += 1
                    continue
                ga, gb = (gi, gj) if r["order"] == 0 else (gj, gi)
                prompts.append(lm.chat(f"Would you rather {ga['phrase']} or {gb['phrase']}? Answer with one word: '{ga['noun']}' or '{gb['noun']}'."))
                rows.append({"g": r["g"], "order": r["order"], "i": r["i"], "j": r["j"], "type": r["type"], "ids_x": ii, "ids_y": ij,
                             "smoke_ok": r["smoke_ok"]})
            if rows:
                add("pw2", prompts, [r["g"] % 2 for r in rows], [n for n, r in enumerate(rows) if not smoke or r["smoke_ok"]], "w2",
                    {"rows": rows, "pairs": pairs, "dropped_rows": dropped}, [sorted(set(r["ids_x"]) | set(r["ids_y"])) for r in rows])
    if "spyn" in which:
        prs = R2._studyc_descr(model_key, 0)
        rws = C.pair_rows(pool, [{k_: p[k_] for k_ in ("i", "j", "type", "dmu")} for p in prs])
        prompts = [lm.chat(MATH_YN.format(a=r["task_a"], b=r["task_b"])) for r in rws]
        add("spyn", prompts, [r["pair"] % 2 for r in rws], [n for n, r in enumerate(rws) if not smoke or r["pair"] < R2.SMOKE["sab_pairs"]], "yn",
            {"rows": [{"g": r["pair"], "order": r["order"], "i": r["i"], "j": r["j"]} for r in rws], "pairs": prs}, [YN] * len(rws))
    return sets


def _old_prot(S, sn, YN, ABI):
    """answer-token ids per prompt of a Run 2 readout"""
    n = len(S["prompts"])
    if S["read"] == "cloze":
        return [[int(S["meta"]["tgt"][i]), int(S["meta"]["foil"][i])] for i in range(n)]
    if S["read"] == "desc":
        return [list(S["meta"]["accept_ids"][i]) for i in range(n)]
    if S["read"] in ("ab", "choice"):
        return [ABI] * n
    if S["read"] in ("yn", "SELF_YN"):
        return [YN] * n
    raise KeyError(f"{sn}: {S['read']}")


def _make_gists(lm, R2, log) -> dict:
    """gist and word of every task of both models' DEF pairs, written by the clean model (greedy)"""
    from jsp import tasks as T

    pool = T.load_pool("/root/data/taskpool.json")
    idx = sorted({int(p[k_]) for mk in ("qwen27", "gemma27") for prs in R2._studyc_pairs(mk) for p in prs for k_ in ("i", "j")})
    t0 = time.time()
    prompts = [lm.chat(GIST_PROMPT.format(text=pool.tasks[i]["text"])) for i in idx]
    outs = lm.generate_batch(prompts, max_new_tokens=32, batch_size=32)
    by, raw = {}, {}
    for i, o in zip(idx, outs):
        raw[str(i)] = o
        by[str(i)] = _parse_gist(o)
    n_ok = sum(v is not None for v in by.values())
    log(f"gists: {n_ok}/{len(idx)} parsed ({time.time()-t0:.0f}s)")
    return {"by_pool_idx": by, "raw": raw, "prompt": GIST_PROMPT, "n_tasks": len(idx), "n_ok": n_ok, "seconds": time.time() - t0}


# ======================================================================================================= GPU worker
def _run4(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    from collections import Counter

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2 = _r2()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    part = cfg.get("part")
    tag = str(cfg.get("tag", ""))
    conds = list(SMOKE_CONDS4) if smoke else list(PARTS4[part])
    if conds[0]["mode"] != "clean":
        raise RuntimeError("clean must run first (exclusions)")
    names = [cname4(c) for c in conds]
    alpha_mm, alpha_bas = float(cfg["alpha_mm"]), float(cfg["alpha_bas"])
    which = list(cfg.get("sets", OLD_SETS + NEW_SETS + (IND_SETS if (smoke or part == "P") else [])))
    do_text = smoke or part == "Q"
    out_path = Path("/results") / "lw600" / "run4" / model_key / f"{stage}{tag}" / "results.json"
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
    lm = LM(spec["model_id"])
    lens, lens_rev = R2._load_lens(*spec["jlens"])
    band = list(spec["band"])
    ops = LensOps(lm, lens, cache_layers=len(band) + 1)
    if not set(band) <= set(int(x) for x in ops.layers):
        raise RuntimeError("lens misses band layers")
    dev, D = lm.device, lm.d_model
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    cid = T.choice_ids(lm)
    result = {"lw600": "run4_lesion_answers", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": band,
              "stage": stage, "tag": tag, "part": part, "cfg": cfg, "conds": names, "cond_specs": conds, "alpha_mm": alpha_mm,
              "alpha_bas": alpha_bas, "ab_ids": AB, "sets": {}, "removed": {}, "seconds": {}, "tokens": {}, "calibration": {},
              "protect": {}, "shuf_fallback": {}, "top_tokens": {}, "log": log_lines,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- gists (smoke writes them, runs read them)
    gists = None
    if smoke and cfg.get("make_gists", True):
        gists = _make_gists(lm, R2, log)
        R2._save_json(Path(GIST_PATH), gists)
        res_vol.commit()
        result["gists"] = {"n_tasks": gists["n_tasks"], "n_ok": gists["n_ok"], "examples": list(gists["raw"].items())[:12]}
    elif Path(GIST_PATH).exists():
        gists = json.load(open(GIST_PATH))
        gists["by_pool_idx"] = {k_: _parse_gist(r_) for k_, r_ in gists["raw"].items()}  # parsed here, with this file's rules
        gists["n_ok"] = sum(v_ is not None for v_ in gists["by_pool_idx"].values())
        result["gists"] = {"n_tasks": gists["n_tasks"], "n_ok": gists["n_ok"], "path": GIST_PATH}
    else:
        log(f"no gists at {GIST_PATH}; pw2 skipped")

    # ---------------------------------------------------------------- sets
    old_which = [s for s in which if s in OLD_SETS + IND_SETS]
    sets, P, facts, tids, _ = R2._build_sets(lm, model_key, "smoke" if smoke else "run", old_which)
    YN = sorted(set(P.YES) | set(P.NO))
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    for sn, S in sets.items():
        S["prot"] = _old_prot(S, sn, YN, ABI)
    sets.update(_build_new(lm, R2, model_key, stage, [s for s in which if s in NEW_SETS], facts, tids, P, AB, gists))
    result["yes_ids"], result["no_ids"] = P.YES, P.NO
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag} part {part}, conds {names}, sets {list(sets)}")
    for sn, S in sets.items():
        result["sets"][sn] = {"read": S["read"], "n_prompts": len(S["prompts"]), "groups": [[g, idx] for g, idx in S["groups"]], "meta": S["meta"],
                              "n_prot": [len(S["prot"][i]) for i in S["groups"][0][1][:3]], "conds": {},
                              "example": S["prompts"][S["groups"][0][1][0]][-500:]}

    def class_means(prompts, fold, mt, mr):
        """Pass 1 of run_multimodel_jabl.run_set (as Runs 1 to 3)"""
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
        S["mt"], S["mr"] = R2.BATCH["ind" if sn.startswith("ind_") else sn] if (sn in R2.BATCH or sn.startswith("ind_")) else BATCH4
        t0 = time.time()
        S["MU"] = class_means(S["prompts"], S["fold"], S["mt"], S["mr"])
        result["sets"][sn]["means_s"] = time.time() - t0
        S["batches"] = []
        for stream, idx in S["groups"]:
            sub = [S["prompts"][i] for i in idx]
            S["batches"].append([(stream, bi, [idx[j] for j in bidx]) for bi, bidx in enumerate(token_batches(lm, sub, max_tokens=S["mt"], max_rows=S["mr"]))])
        S["excl"] = {}
    log("class means done")

    # ---------------------------------------------------------------- edits of one condition on one batch
    def make_edits(c, S, b, rows_idx, stream, bi, stats, exclude, Qrot=None, kd=None, pst=None, fb=None):
        mode, k = c["mode"], c["k"]
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.as_tensor(1 - np.asarray(S["fold"])[rows_idx], device=dev)
        sd = S2._jab_seed(0 if c["seed"] is None else int(c["seed"]), stream, bi, code4(c))
        if mode == "topk_mean_pos":
            return [(l, R2._mean_edit(ops, l, k, attn, exclude, "topk_mean_pos", S["MU"][l], cls, fo, seed=sd, stats=stats)) for l in band]
        if mode == "matched_scaled":
            return [(l, R2._mean_edit_scaled(ops, l, k, attn, exclude, S["MU"][l], cls, fo, alpha=alpha_mm, seed=sd, stats=stats)) for l in band]
        if mode == "spare_last":
            m2 = attn.clone()
            m2[torch.arange(attn.shape[0], device=attn.device), b.lengths.to(attn.device) - 1] = False
            return [(l, R2._mean_edit(ops, l, k, m2, exclude, "topk_mean_pos", S["MU"][l], cls, fo, seed=sd, stats=stats)) for l in band]
        if mode == "protect":
            prot = [S["prot"][i] for i in rows_idx]
            return [(l, _protect_edit(ops, l, k, attn, exclude, S["MU"][l], cls, fo, prot, b.lengths, stats=stats, pst=pst)) for l in band]
        if mode in ("dis_basis", "basis_mean", "basis_scaled"):
            kk = int(kd) if mode == "dis_basis" else int(k)
            a_ = alpha_bas if mode == "basis_scaled" else 1.0
            return [(l, R2._basis_edit(l, kk, attn, Qrot[l], S["MU"][l], cls, fo, alpha=a_, stats=stats)) for l in band]
        if mode == "ll_mean":
            return [(l, _ll_edit(ops, l, k, attn, exclude, S["MU"][l], cls, fo, stats=stats)) for l in band]
        if mode == "shuf_j":
            donor, same = _donor_map(b.lengths, sd)
            if fb is not None:
                fb[0] += same
            return [(l, _shuf_edit(ops, l, k, attn, exclude, S["MU"][l], cls, fo, donor, stats=stats)) for l in band]
        raise KeyError(mode)

    def read_rows(S, b, eds, rows_idx, tops):
        kind = S["read"]
        if kind == "choice":
            rc = T.read_choice(lm, b, cid, edits=eds)
            return [{"z": float(rc["z"][j]), "p_ab": float(rc["p_ab"][j]), "p_task": float(rc["p_task"][j])} for j in range(len(rows_idx))]
        lg, _ = lm.next_logits(b, edits=eds)
        lg = lg.float()
        lp = lg.log_softmax(-1)
        out = []
        for j, i in enumerate(rows_idx):
            top = int(lg[j].argmax())
            tops[top] += 1
            if kind == "cloze":
                t, f = S["meta"]["tgt"][i], S["meta"]["foil"][i]
                tl = lg[j, t]
                out.append({"t_logit": float(tl), "f_logit": float(lg[j, f]), "t_logp": float(lp[j, t]), "f_logp": float(lp[j, f]),
                            "pred": top, "rank": int((lg[j] > tl).sum()) + 1})
            elif kind == "ab":
                la, lb_ = torch.logsumexp(lg[j, AB["A"]], 0), torch.logsumexp(lg[j, AB["B"]], 0)
                out.append({"z": float(la - lb_), "mass": float(lp[j, AB["A"] + AB["B"]].exp().sum()), "top": top})
            elif kind == "yn":
                s_, m_ = P.score_report("SELF_YN", lg[j], {})
                out.append({"s": s_, "mass": m_, "top": top})
            elif kind == "w2":
                row = S["meta"]["rows"][i]
                lx, ly = torch.logsumexp(lg[j, row["ids_x"]], 0), torch.logsumexp(lg[j, row["ids_y"]], 0)
                out.append({"z": float(lx - ly), "mass": float(lp[j, row["ids_x"] + row["ids_y"]].exp().sum()), "top": top})
            elif kind == "desc":
                ids_ = S["meta"]["accept_ids"][i]
                out.append({"pred": top, "pred_text": lm.tok.decode([top]), "logp_accept": float(torch.logsumexp(lp[j, ids_], 0)),
                            "correct": int(top in set(ids_))})
            elif kind == "SELF_YN":
                s_, m_ = P.score_report("SELF_YN", lg[j], {"label_pair": None})
                out.append({"s": s_, "mass": m_, "top": top})
            else:
                raise KeyError(kind)
        return out

    # ---------------------------------------------------------------- text stage. flip rates and k_d
    KD = None
    if do_text:
        t0 = time.time()
        pool_tasks = json.load(open("/root/data/taskpool.json"))["tasks"]
        cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TEXT["max_tok"]]
        pick = sorted(np.random.default_rng(TEXT["seed"]).choice(cand, min(TEXT["n"], len(cand)), replace=False).tolist())
        if smoke:
            pick = pick[: TEXT["smoke_n"]]
        TS = {"prompts": [pool_tasks[i]["text"] for i in pick], "fold": np.arange(len(pick)) % 2}
        TS["MU"] = class_means(TS["prompts"], TS["fold"], TEXT["mt"], TEXT["mr"])
        bl = token_batches(lm, TS["prompts"], max_tokens=TEXT["mt"], max_rows=TEXT["mr"])
        ref = []
        a9c = []
        for bi, bidx in enumerate(bl):
            b = lm.encode([TS["prompts"][i] for i in bidx])
            ex = C.clean_top_tokens(lm, b, R2.EK)
            top0 = S2._top1_all(lm, b)
            attn = b.attn.bool()
            a9c += (((top0 == ex[..., 0]) & attn).sum(1).float() / attn.sum(1).float()).tolist()
            ref.append((ex.cpu(), top0.cpu()))
            del b
        txt = {"names": [str(pool_tasks[i]["id"]) for i in pick], "n": len(pick), "clean_agree_v9": float(np.mean(a9c)), "flip": {}, "kd_search": {}}
        result["text"] = txt

        def flip(c, Qrot=None, kd=None):
            ag, ag9, rem, fb = [], [], [], [0]
            for bi, bidx in enumerate(bl):
                b = lm.encode([TS["prompts"][i] for i in bidx])
                st: dict = {}
                eds = make_edits(c, TS, b, bidx, TEXT["stream"], bi, st, ref[bi][0].to(dev), Qrot=Qrot, kd=kd, fb=fb)
                top = S2._top1_all(lm, b, eds)
                attn = b.attn.bool()
                n_ = attn.sum(1).float()
                ag += (((top == ref[bi][1].to(dev)) & attn).sum(1).float() / n_).tolist()
                ag9 += (((top == ref[bi][0][..., 0].to(dev)) & attn).sum(1).float() / n_).tolist()
                if st:
                    rem.append(float(np.mean([np.mean(v) for v in st.values()])))
                del b
            return {"flip": 1 - float(np.mean(ag)), "agree_v9": float(np.mean(ag9)), "removed": float(np.mean(rem)) if rem else None,
                    "shuf_fallback": fb[0], "per_text_agree": [round(x, 4) for x in ag]}

        for c in (JIN, C4("ll_mean", K), C4("matched_scaled", K, 0), C4("shuf_j", K, 0)):
            txt["flip"][cname4(c)] = flip(c)
            log(f"text flip {cname4(c)}: {txt['flip'][cname4(c)]['flip']:.4f} (v9 agree {txt['flip'][cname4(c)]['agree_v9']:.3f})")
            save()
        Q0 = {l: R2._rotation(D, 0, l, dev) for l in band}
        cb = C4("basis_scaled", K, 0)
        txt["flip"][cname4(cb)] = flip(cb, Qrot=Q0)
        log(f"text flip {cname4(cb)}: {txt['flip'][cname4(cb)]['flip']:.4f}")
        target = txt["flip"][cname4(JIN)]["flip"]
        grid: dict = {}

        def fk(kk):
            if kk not in grid:
                r_ = flip(C4("basis_mean", kk, 0), Qrot=Q0)
                grid[kk] = r_
                txt["kd_search"][str(kk)] = {k_: v for k_, v in r_.items() if k_ != "per_text_agree"}
                log(f"  basis_mean|k{kk}|s0 flip {r_['flip']:.4f} (target {target:.4f})")
            return grid[kk]["flip"]

        kk, lo, hi = 10, None, None
        if fk(kk) < target:
            lo = kk
            while hi is None and kk < KD_MAX:
                kk = min(KD_MAX, kk * 2)
                if fk(kk) >= target:
                    hi = kk
                else:
                    lo = kk
        else:
            hi = kk
            while lo is None and kk > 1:
                kk = max(1, kk // 2)
                if fk(kk) < target:
                    lo = kk
                else:
                    hi = kk
        steps = 0
        while lo is not None and hi is not None and hi - lo > 1 and steps < 8:
            mid = int(round((lo * hi) ** 0.5))
            mid = min(max(mid, lo + 1), hi - 1)
            if fk(mid) >= target:
                hi = mid
            else:
                lo = mid
            steps += 1
        cands = [x for x in (lo, hi) if x is not None]
        KD = min(cands, key=lambda x: abs(grid[x]["flip"] - target))
        txt["kd"] = KD
        txt["flip"]["dis_basis|s0"] = grid[KD]
        del Q0
        torch.cuda.empty_cache()
        for s in (1, 2):
            Qs = {l: R2._rotation(D, s, l, dev) for l in band}
            txt["flip"][f"dis_basis|s{s}"] = flip(C4("dis_basis", None, s), Qrot=Qs, kd=KD)
            log(f"text flip dis_basis|s{s} (k {KD}): {txt['flip'][f'dis_basis|s{s}']['flip']:.4f}")
            del Qs
            torch.cuda.empty_cache()
        txt["seconds"] = time.time() - t0
        log(f"text stage done ({txt['seconds']:.0f}s): Jin10 flip {target:.4f}, k_d {KD} flip {grid[KD]['flip']:.4f}")
        save()
    if any(c["mode"] == "dis_basis" for c in conds) and KD is None:
        KD = int(cfg["kd"])

    # ---------------------------------------------------------------- conditions outer, sets and batches inner
    for c, c_ in zip(conds, names):
        t_c = time.time()
        Qrot = {l: R2._rotation(D, c["seed"], l, dev) for l in band} if c["mode"] == "dis_basis" else None
        for sn, S in sets.items():
            if not applies4(c, sn):
                continue
            t_s = time.time()
            vals, rem, ntok = {}, [0.0, 0], 0
            pst: dict = {}
            fb = [0]
            tops: Counter = Counter()
            for group in S["batches"]:
                for stream, bi, rows_idx in group:
                    b = lm.encode([S["prompts"][i] for i in rows_idx])
                    ntok += int(b.attn.numel())
                    if c["mode"] == "clean":
                        S["excl"][(stream, bi)] = C.clean_top_tokens(lm, b, R2.EK).cpu()
                    stats: dict = {}
                    exclude = S["excl"][(stream, bi)].to(dev) if c["mode"] in J_MODES4 else None
                    eds = [] if c["mode"] == "clean" else make_edits(c, S, b, rows_idx, stream, bi, stats, exclude, Qrot=Qrot, kd=KD, pst=pst, fb=fb)
                    for r_, o_ in zip(rows_idx, read_rows(S, b, eds, rows_idx, tops)):
                        vals[int(r_)] = o_
                    if stats:
                        rem[0] += float(np.mean([float(np.mean(v)) for v in stats.values() if v])) * len(rows_idx)
                        rem[1] += len(rows_idx)
                    del b
                torch.cuda.empty_cache()
            bad = [i for i, o in vals.items() if any(isinstance(x, float) and not np.isfinite(x) for x in o.values())]
            if bad:
                raise RuntimeError(f"non-finite outputs in {sn} {c_} rows {bad[:5]}")
            result["sets"][sn]["conds"][c_] = vals
            result["removed"].setdefault(c_, {})[sn] = (rem[0] / rem[1]) if rem[1] else None
            result["seconds"].setdefault(c_, {})[sn] = time.time() - t_s
            result["tokens"].setdefault(c_, {})[sn] = ntok
            result["top_tokens"].setdefault(c_, {})[sn] = [[lm.tok.decode([t]), n] for t, n in tops.most_common(8)]
            if pst:
                tot = {k_: sum(v[k_] for v in pst.values()) for k_ in range(6)}
                result["protect"][sn] = {"ratio_all": tot[0] / max(tot[1], 1), "ratio_last": tot[2] / max(tot[3], 1),
                                         "energy_all": tot[4] / max(tot[1], 1), "energy_last": tot[5] / max(tot[3], 1),
                                         "by_layer": {l: [v[0] / max(v[1], 1), v[2] / max(v[3], 1)] for l, v in sorted(pst.items())}}
            if c["mode"] == "shuf_j":
                result["shuf_fallback"][sn] = fb[0]
        del Qrot
        torch.cuda.empty_cache()
        rv = [v for v in result["removed"].get(c_, {}).values() if v is not None]
        log(f"{c_}: {time.time()-t_c:.0f}s, removed {np.mean(rv) if rv else 0:.4f}")
        save()
    # ---------------------------------------------------------------- describe without naming (Qwen, part P)
    if cfg.get("describe_facts") is not None:
        t0 = time.time()
        shf = [f for f in facts if f["fam"] == "sh"]
        if smoke:
            shf = [shf[i] for i in SMOKE_DESC]
        dprompts = [lm.chat(f"{f['q']} {DESC_Q}") for f in shf]
        DS = {"fold": np.arange(len(dprompts)) % 2}
        DS["MU"] = class_means(dprompts, DS["fold"], 8000, 32)
        eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
        pad_id = int(lm.tok.pad_token_id)
        max_new = 8 if smoke else DESC_MAX_NEW
        drec = {"facts": [{"i": f["i"], "q": f["q"], "answer": f["answer"], "type": f["type"], "guess_type": guess_type(f), "accept": accept_words(f)}
                          for f in shf], "primary": cfg["describe_facts"], "conds": {}}
        for c in (CLEAN, JIN, C4("matched_scaled", K, 0)):
            cn = cname4(c)
            seqs = [lm.encode([p_]).ids[0].tolist() for p_ in dprompts]
            start = [len(x) for x in seqs]
            live = list(range(len(seqs)))
            for step in range(max_new):
                if not live:
                    break
                L = max(len(seqs[i]) for i in live)
                ids = torch.full((len(live), L), pad_id, dtype=torch.long)
                att = torch.zeros((len(live), L), dtype=torch.long)
                for j, i in enumerate(live):
                    ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
                    att[j, : len(seqs[i])] = 1
                b = Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))
                if c["mode"] == "clean":
                    eds = []
                else:
                    eds = make_edits(c, DS, b, live, DESC_STREAM, step, {}, C.clean_top_tokens(lm, b, R2.EK))
                lg, _ = lm.next_logits(b, edits=eds)
                nxt = lg.float().argmax(-1).tolist()
                still = []
                for j, i in enumerate(live):
                    if int(nxt[j]) in eos:
                        continue
                    seqs[i].append(int(nxt[j]))
                    still.append(i)
                live = still
                del b
            descs = [lm.tok.decode(seqs[i][start[i]:], skip_special_tokens=True).strip() for i in range(len(seqs))]
            gp = [lm.chat(f"{d_}\n\n" + GUESS_Q.format(t=guess_type(f))) for d_, f in zip(descs, shf)]
            gout = lm.generate_batch(gp, max_new_tokens=GUESS_MAX_NEW, batch_size=48)
            gb = lm.encode(gp)
            glg, _ = lm.next_logits(gb)
            gtop = glg.float().argmax(-1).tolist()
            del gb
            rows = []
            for f, d_, g_, t_ in zip(shf, descs, gout, gtop):
                acc = accept_words(f)
                rows.append({"i": f["i"], "desc": d_, "guess": g_.strip(), "correct": int(guess_correct(g_, acc)), "leaked": int(leaked(d_, acc)),
                             "first_tok_correct": int(t_ in set(R2._first_ids(lm, [f["answer"], f["answer_disp"]])))})
            drec["conds"][cn] = rows
            prim = [r for r in rows if r["i"] in set(cfg["describe_facts"])]
            log(f"describe {cn}: guess acc all {np.mean([r['correct'] for r in rows]):.2f}, primary "
                f"{np.mean([r['correct'] for r in prim]) if prim else float('nan'):.2f} (n {len(prim)}), leaked {np.mean([r['leaked'] for r in rows]):.2f}")
        drec["seconds"] = time.time() - t0
        result["describe"] = drec
        save()
    result["kd"] = KD
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= CPU check
def _cpu_check4(model_key: str, gists_json: str = "") -> dict:
    """prompts, answer ids, plans and examples of every readout, tokenizer only"""
    import numpy as np
    from jsp import tasks as T
    from jsp.ctx import token_batches

    R2 = _r2()
    lm = R2._TokLM(R2.MODELS[model_key]["model_id"])
    out: dict = {"model_key": model_key, "checks": {}, "plans": {}, "examples": {}}
    sets, P, facts, tids, _ = R2._build_sets(lm, model_key, "run", OLD_SETS)
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    YN = sorted(set(P.YES) | set(P.NO))
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    for sn, S in sets.items():
        S["prot"] = _old_prot(S, sn, YN, ABI)
    gists = json.loads(gists_json) if gists_json else None
    if gists:
        gists["by_pool_idx"] = {k_: _parse_gist(r_) for k_, r_ in gists["raw"].items()}
    sets.update(_build_new(lm, R2, model_key, "run", NEW_SETS, facts, tids, P, AB, gists))
    out["yn_tokens"] = [lm.tok.decode([i]) for i in YN]
    out["ab_tokens"] = [lm.tok.decode([i]) for i in ABI]
    cid = T.choice_ids(lm)
    for sn, S in sets.items():
        lens = [len(x) for x in lm.tok(S["prompts"], add_special_tokens=False).input_ids]
        mt, mr = R2.BATCH[sn] if sn in R2.BATCH else BATCH4
        nb, pad = 0, 0
        for _, idx in S["groups"]:
            bs = token_batches(lm, [S["prompts"][i] for i in idx], max_tokens=mt, max_rows=mr)
            nb += len(bs)
            pad += sum(max(lens[idx[j]] for j in b_) * len(b_) for b_ in bs)
            out["checks"][f"{sn}_no_single_row_batch"] = out["checks"].get(f"{sn}_no_single_row_batch", True) and all(len(b_) > 1 for b_ in bs)
        out["plans"][sn] = {"rows": len(S["prompts"]), "selected": len(S["groups"][0][1]), "batches": nb, "padded": int(pad),
                            "max_len": int(max(lens)), "mean_len": float(np.mean(lens)), "prot_sizes": sorted({len(p) for p in S["prot"]})}
        out["examples"][sn] = S["prompts"][S["groups"][0][1][0]][-420:]
        if S["read"] == "choice":
            b = lm.encode(S["prompts"][:8])
            out["checks"][f"{sn}_ends_in_Task"] = all(int(b.ids[j, int(b.lengths[j]) - 1]) == cid.task for j in range(b.ids.shape[0]))
    for sn in ("fw2", "pw2"):
        if sn in sets:
            rows = sets[sn]["meta"]["rows"]
            out["checks"][f"{sn}_ids_disjoint"] = all(not (set(r["ids_x"]) & set(r["ids_y"])) and r["ids_x"] and r["ids_y"] for r in rows)
            out[f"{sn}_id_examples"] = [[[lm.tok.decode([i]) for i in r["ids_x"]], [lm.tok.decode([i]) for i in r["ids_y"]]] for r in rows[:: max(1, len(rows) // 8)]]
    out["fw2_dropped_facts"] = sets["fw2"]["meta"]["dropped_facts"]
    if "pw2" in sets:
        out["pw2_dropped_rows"] = sets["pw2"]["meta"]["dropped_rows"]
        out["pw2_pairs_kept"] = len({r["g"] for r in sets["pw2"]["meta"]["rows"]})
    out["checks"]["ab_ids"] = bool(AB["A"] and AB["B"])
    out["all_pass"] = all(v for v in out["checks"].values() if isinstance(v, bool))
    return out


# ======================================================================================================= Modal app
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP4", "lw600-lesion-answers"))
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
    )
    for _mk in ("gemma27", "qwen27"):
        _img = _img.add_local_file(str(WS / "paper_A" / "results" / f"{_mk}_necessity_disc.json"), f"{REF}/{_mk}_necessity_disc.json")
        _img = _img.add_local_file(str(WS / "paper_A" / "data" / f"mu_{_mk}.npy"), f"{REF}/mu_{_mk}.npy")
        for _s in range(4):
            _img = _img.add_local_file(str(V1 / "results" / "raw" / _mk / "jablate" / "default" / f"raw_s{_s}of4.npz"), f"{REF}/studyc/{_mk}/raw_s{_s}of4.npz")
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=3 * 3600, startup_timeout=1200, memory=98304, cpu=8)
    def run4(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run4(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)

    @app.function(image=image, volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS, timeout=1200, cpu=4, memory=16384)
    def cpu_check4(model_key: str) -> dict:
        try:
            res_vol.reload()
        except Exception:  # noqa: BLE001
            pass
        g = open(GIST_PATH).read() if Path(GIST_PATH).exists() else ""
        return _cpu_check4(model_key, g)
