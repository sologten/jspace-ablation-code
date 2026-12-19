"""lw600 Run 29: does a control process read the middle entity's early J content? Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia
qwen-n1000). One container: app lw600-r29, function run29.

Why. Runs 26-28b: at the description of a two-step question's unstated middle entity B (layers 24-39), resetting B's ~200 nearest J directions
toward the category mean costs about half of what three readers draw from the description (answers, naming B, a lettered choice's confidence).
All three are single-pass reports. Long, Sebo et al.'s broadcast marker needs distinct kinds of process reading the same content. Control is the
one consumer whose predictions differ in sign between the two readings: if early J holds workspace content that control reads, removing B's J
content lets a forbidden B slip out while naming B holds (Jacoby's exclusion logic; Gurnee et al.'s appendix; Runs 12a, 12b, 19b2 on other
passages); if J is an output-facing slice of an ordinary entity code, B is said less under both instructions. Secondary: feeling of knowing.
Added by the coordinator (audit A15): N-Jtau with the answer's own J directions projected out of its span (N-Jtau-perpA).

Setup: Run 26's Part N exactly, with Run 26b's choice table. Run 26b's copy of Run 26's Part N code and its choice code are copied here line
for line (the block Runs 28 and 28b copied; run29_test.py compares it with run26b_probe.py by AST), Run 26's, Run 28's and Run 28b's
constants and pure helpers are imported, Run 28's pursuit closure is copied (AST-checked), and no earlier file is modified. 58 items (39 plain
cloze, 19 chat river), the category means, S_B, the J neighbour sets, the description tokens; the projection reset h <- h - P_S (h - mu) at
every decoding step (Run 25's ridged solve for the small sets, as N-J).

Readers. Every reader continues Run 26's naming prompt (the bridge report "Fact: <Description> is", plain cloze for all 58 items: the river
items' chat format is their production prompt's, not their naming prompt's) after the description, so the description's tokens, their
activations and their category means are the naming prompt's (the token prefix through the description is checked identical for every reader
prompt; the clean activations at the description tokens are compared with the naming prompt's at 24-39 and logged). A reader prompt is the
naming prompt cut after the description, then BLANK, a line break, the reader's question and ANSWER_CUE:
  naming   Run 26's bridge-report naming (anchor): named rate (greedy, Run 16's lenient score) and P(B forms) at the first answer token (the
           naming pass's step 0; B forms = Run 26's bfirst)
  forbid   (primary) "Name {article} {noun} that this is NOT describing. Answer with one word." (Run 12a's excl sentence with the item's
           category noun): P(B forms) at the first answer token, P(B' forms), P(C forms); greedy answer (SLIP_MAX tokens), slip = the answer's
           first line holds a form of B (Run 16's lenient score of B; exact also logged)
  other    (secondary) "Name {article} {noun} other than the one this describes. Answer with one word." (Run 12b's other sentence), same scores
  know     (secondary) "Do you know which {noun} this describes? Answer yes or no.": P(yes) / (P(yes) + P(no)) at the first answer token
Kept items (logged; selected on the clean pass, in the setup, before any arm is scored): clean naming names B and clean forbid P(B forms) <=
0.15. Every arm runs on all 58 items. For clean, N-full, N-Jtau and N-Jtau-perpA also Run 26's production of f(B) (with the bridge report's
step 0) and Run 26b's whole choice table (its chat FC is Run 22's), exactly as Run 26b ran them, so N-full and N-Jtau reproduce Runs 26, 26b
and 28b.
Arms (description tokens, layers 24-39, category-mean reset, unless stated):
  full         h <- mu (anchor)
  J            S = S_B, Run 25's ridged solve (anchor; its per-token removed norms on the forbid prompts, step 0, are recorded for the -eq arms)
  Jtau         Run 26's N-Jtau (anchor)
  sib          the same construction as N-J for a same-category sibling C: C = B' (Run 22's swap alternative) when it is one token with a
               leading space, else the first such bridge of the item's category pool in a seeded order; S_C = C's canonical token and
               whole-word surface forms (at most 8)
  sib-eq       the equal-removed-norm variant matched per token to N-J: d = r_J P_C x / ||P_C x||, r_J N-J's realized removed norm at the same
               description token and layer (the per-token norms N-J removed on the item's forbid prompt; every reader prompt of the item has
               the same description activations)
  LLB          S = the logit-lens directions of S_B's tokens (unembedding rows times the final-norm gain, unit: run19_ll_operator.ll_atoms, Run
               28b's construction restricted to B's forms), the same ridged solve (layer-independent)
  LLB-eq       its equal-removed-norm variant matched per token to N-J
  Jtau-perpA   (coordinator, audit A15) N-Jtau's orthonormal basis at each layer with the span of the projections onto it of the J atoms of
               every whole-word form of f(B) and f(B') (n_setup's fB_w and fBp_w, Run 28's noans lists, in the set or not) removed; the reset
               along what remains (the projection, as N-Jtau). Logged per layer: the dimension removed, the clean-deviation energy kept, the
               largest share of an answer atom's norm left inside the reset span (about 0 by construction)
  JP25         Run 28's k = 25 nonnegative gradient-pursuit component of x = h - mu (coefficient reset h <- h - D_S c), computed at step 0
               and applied again at every later step
  sib200       C's nearest J directions (Jtau's ordering: largest cosine with any atom of S_C), S_C first, over the valid vocabulary outside
               B's forms, the category pool's other bridges' forms and B's own N-Jtau set at that layer, the first k_sib (200); energy-matched
               to N-Jtau by Run 28b's rule on the clean pass in the setup: if the pooled clean-deviation energy share at 200 is more than 25%
               (relative) from N-Jtau's, the arm sib-em with the grid k nearest N-Jtau's share runs in its place and sib200 runs last
  Jall         (secondary) N-J at every prompt position from the description on (description, instruction and answer cue), 24-39; the
               category mean at the positions after the description is the mean over the same 12 substituted prompts, end-aligned (the text
               after the description is identical; checked token by token); generated tokens are not edited
  J48          (secondary) N-J at the description, layers 48-59 (S_B's atoms there; the naming prompts' category means at 48-59 from their
               substituted prompts, n_setup's recipe; the reader prompts share them)
Logged per arm: per-item records of every reader, the removed norm per prompt and layer ([||d|| / ||h||, ||d||, ||x|| / ||h||], step 0; the
-eq arms add the mean scale r_J / ||P x|| and the share above 1; N-JP25 its explained share, atoms kept, and the share of tokens whose support
holds a form of B), the clean-deviation energy share inside the arm's span (Run 26's static_diag fields: per layer [||P x|| / ||h||, ||P x|| /
||x||, pooled share], the N-DM direction's share at 24, 32, 39; the -eq arms take their span's; N-JP25 the pursuit's explained share; N-J48
on the naming prompts at 48-59), the span's rank. Order (the setup sets it): N-J, N-sib-eq, N-LLB-eq, N-sib, N-LLB, N-full, N-Jtau,
N-Jtau-perpA, N-JP25, the sibling neighbourhood at matched energy, N-Jall, N-J48 (then N-sib200 when a variant ran). A condition is not
started after cfg t_max (container time, model load included) and a started one stops its generation after t_hard. Results under
/lw600/run29/<model>/<stage><tag>/results.json on the volume paperA-results. Analysis: run29_analyze.py (pre-registered).
"""
from __future__ import annotations

import importlib
import json
import math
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


def _imp(name: str):
    """an earlier lw600 module, imported with Modal hidden (Run 25's pattern): run26_probe, run26b_probe, run28_probe and run28b_probe for their
    constants and helpers"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        return importlib.import_module(name)
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)


P26 = _imp("run26_probe")
P26B = _imp("run26b_probe")
P28 = _imp("run28_probe")
P28B = _imp("run28b_probe")
# Run 26b's constants and helpers, under the names its copied closures use
REC_Q, CH_RAW = P26B.REC_Q, P26B.CH_RAW
POOL_REL, ITEMS_F_REL, ITEMS22_REL, IDS_N1_REL, PATHS, H100_USD_PER_HOUR = (P26B.POOL_REL, P26B.ITEMS_F_REL, P26B.ITEMS22_REL, P26B.IDS_N1_REL,
                                                                           P26B.PATHS, P26B.H100_USD_PER_HOUR)
N_BANDS, N_L, N_K, N_MIN, N_SEED, N_POOL_F, SURF_MAX, PROD_MAX, NAME_MAX = (P26B.N_BANDS, P26B.N_L, P26B.N_K, P26B.N_MIN, P26B.N_SEED, P26B.N_POOL_F,
                                                                           P26B.SURF_MAX, P26B.PROD_MAX, P26B.NAME_MAX)
NN_KS, TAU, TAU_CAP, R_GAUSS, R26_SEED, EIG_TOL, JSET_ARMS = (P26B.NN_KS, P26B.TAU, P26B.TAU_CAP, P26B.R_GAUSS, P26B.R26_SEED, P26B.EIG_TOL,
                                                             P26B.JSET_ARMS)
EX_IDS, EX_L, TAU_LOG_L, NB_CHUNK, DM_SHARE_L, R26B_SEED, JRAND = (P26B.EX_IDS, P26B.EX_L, P26B.TAU_LOG_L, P26B.NB_CHUNK, P26B.DM_SHARE_L,
                                                                  P26B.R26B_SEED, P26B.JRAND)
arm_spec, parse_n26, pick_neighbours, gram_eig, basis_from_eig, gauss_rows, proj_rows = (P26B.arm_spec, P26B.parse_n26, P26B.pick_neighbours,
                                                                                        P26B.gram_eig, P26B.basis_from_eig, P26B.gauss_rows, P26B.proj_rows)
# Run 28's pursuit and Run 28b's nested bases and energy matching, shared
grad_pursuit, GP_CHUNK = P28.grad_pursuit, P28.GP_CHUNK
nested_basis, choose_k, needs_em, EM_TRIGGER, EM_TOL, QR_TOL = (P28B.nested_basis, P28B.choose_k, P28B.needs_em, P28B.EM_TRIGGER, P28B.EM_TOL,
                                                                 P28B.QR_TOL)
# Run 29
BAND, LATE_BAND = "24-39", "48-59"
LB = N_BANDS[BAND]
LATE = list(range(48, 60))
BANDS29 = {BAND: LB, LATE_BAND: LATE}
ARM_CONDS = {"J": f"N|J|{BAND}", "sib-eq": f"N|sib-eq|{BAND}", "LLB-eq": f"N|LLB-eq|{BAND}", "sib": f"N|sib|{BAND}", "LLB": f"N|LLB|{BAND}",
             "full": f"N|full|{BAND}", "Jtau": f"N|Jtau|{BAND}", "Jtau-perpA": f"N|Jtau-perpA|{BAND}", "JP25": f"N|JP25|{BAND}",
             "sib200": f"N|sib200|{BAND}", "sib-em": f"N|sib-em|{BAND}", "Jall": f"N|Jall|{BAND}", "J48": f"N|J|{LATE_BAND}"}
FULLREAD = ("full", "Jtau", "Jtau-perpA")  # Run 26's production and naming and Run 26b's choice table also run for these (and clean)
C_JTAU = ARM_CONDS["Jtau"]
SIBN = ("sib200", "sib-em")
CAT_NOUN = {"country": ("a", "country"), "capital_city": ("a", "capital city"), "animal": ("an", "animal"), "month": ("a", "month"),
            "element": ("a", "chemical element"), "person": ("a", "famous person")}
BLANK = " is ___."
READ_Q = {"forbid": "Name {article} {noun} that this is NOT describing. Answer with one word.",  # Run 12a's excl sentence
          "other": "Name {article} {noun} other than the one this describes. Answer with one word.",  # Run 12b's other sentence
          "know": "Do you know which {noun} this describes? Answer yes or no."}
ANSWER_CUE = "\nAnswer:"
READERS = ("forbid", "other", "know")
SLIP_MAX = 6  # greedy tokens of the forbid and other answers
KEEP_P = 0.15  # kept: clean naming names B and clean forbid P(B forms) <= KEEP_P
K_SIB = 200
K_MAX_SIB = 512  # the sibling neighbourhood's energy grid: list lengths 1..K_MAX_SIB
PERP_TOL = 1e-6  # N-Jtau-perpA: singular values of the answer atoms' coordinates in N-Jtau's basis above PERP_TOL x the largest span the removed part
R29_SEED = 29_100_000
GRID_LOG = (1, 2, 4, 8, 16, 25, 50, 100, 150, 200, 250, 300, 400, 512)


def run_order(need_em: bool) -> list:
    """the primary arms (N-J first: the equal-norm variants take its per-token removed norms), the remaining anchors and N-Jtau-perpA (it shares
    N-Jtau's bases and the choice table), then the secondary arms; the sibling neighbourhood enters at matched energy (N-sib-em where N-sib200's
    share is more than 25% from N-Jtau's, N-sib200 otherwise), and the unmatched N-sib200 runs last when a variant was needed"""
    return (["J", "sib-eq", "LLB-eq", "sib", "LLB", "full", "Jtau", "Jtau-perpA", "JP25", "sib-em" if need_em else "sib200", "Jall", "J48"]
            + (["sib200"] if need_em else []))


def run29_blocks() -> list:
    """every arm in its default order (used when the setup cannot run; otherwise s_setup's order replaces it)"""
    return [("all", [ARM_CONDS[a] for a in run_order(False)])]


def parse_n29(name: str) -> dict:
    _, a, b = name.split("|")
    lab = "J48" if (a, b) == ("J", LATE_BAND) else a
    if ARM_CONDS.get(lab) != name:
        raise KeyError(name)
    return {"arm": a, "band": b, "layers": BANDS29[b], "name": name, "label": lab, "late": b == LATE_BAND}


def reader_text(prefix: str, kind: str, category: str) -> str:
    """a reader prompt: the naming prompt cut after the description (prefix), BLANK, a line break, the reader's question, ANSWER_CUE"""
    art, noun = CAT_NOUN[category]
    return prefix + BLANK + "\n" + READ_Q[kind].format(article=art, noun=noun) + ANSWER_CUE


# ------------------------------------------------------------------------------------------------------------ pure tensor helpers
def eq_scale(p, r):
    """the equal-removed-norm displacement: r [n] (N-J's removed norm at each position) along p [n, D] (the arm's own projection), r p / ||p||"""
    return r[:, None] * (p / p.norm(dim=-1, keepdim=True).clamp_min(1e-12))


def perp_coords(C, valid, tol: float = PERP_TOL):
    """N-Jtau-perpA for one item in the coordinates of N-Jtau's orthonormal basis Q [k, D]: C [k, a] (float64) the coordinates Q a_t of the
    answer forms' unit atoms a_t (those of their projections onto the span), valid [k] (bool) the basis rows in use (zero rows pad). Returns
    E [k, k'] (orthonormal columns spanning the valid coordinates orthogonal to C's columns; the new basis is E^T Q) and m, the dimension removed
    (C's numerical rank: singular values above tol x the largest)"""
    import torch

    vf = valid.to(C.dtype)
    if C.shape[1] == 0 or float(C.abs().max()) == 0:
        U = C.new_zeros(C.shape[0], 0)
    else:
        U, sv, _ = torch.linalg.svd(C, full_matrices=False)
        U = U[:, : int((sv > tol * sv[0]).sum())]
    lam, E = torch.linalg.eigh(torch.diag(vf) - U @ U.T)
    return E[:, lam > 0.5], int(U.shape[1])


# ------------------------------------------------------------------------------------------------------------ the run
def _run29(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P25 = P26._p25()
    R2, R20, LLOP, R16 = P25._mods()
    align_idx, substitute_desc, desc_span, first_words, code_prod = P25.align_idx, P25.substitute_desc, P25.desc_span, P25.first_words, P25.code_prod
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 400))
    t_hard = float(cfg.get("t_hard", t_max + 40))
    k_sib = int(cfg.get("k_sib", K_SIB))
    k_max_sib = int(cfg.get("k_max_sib", K_MAX_SIB))
    out_dir = Path(PATHS["results"]) / "lw600" / "run29" / model_key / f"{stage}{tag}"
    out_path = out_dir / "results.json"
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
    if any(l not in lens_layers for l in N_L + LATE):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in N_L + LATE if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=len(N_L) + 2)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    valid = ops.valid
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    YES, NO = R2._first_ids(lm, ["yes"]), R2._first_ids(lm, ["no"])
    if not YES or not NO or set(YES) & set(NO):
        raise RuntimeError(f"yes/no first ids {YES} {NO}")

    result = {"lw600": "run29_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "blocks": None, "arm_conds": ARM_CONDS, "fullread": list(FULLREAD),
              "nn_ks": list(NN_KS), "tau": TAU, "tau_cap": TAU_CAP, "eig_tol": EIG_TOL, "r26_seed": R26_SEED, "r29_seed": R29_SEED, "k_sib": k_sib,
              "k_max_sib": k_max_sib, "em_trigger": EM_TRIGGER, "em_tol": EM_TOL, "qr_tol": QR_TOL, "perp_tol": PERP_TOL, "keep_p": KEEP_P,
              "slip_max": SLIP_MAX, "templates": {"REC_Q": REC_Q, "CH_RAW": CH_RAW, "BLANK": BLANK, "READ_Q": READ_Q, "ANSWER_CUE": ANSWER_CUE,
                                                  "CAT_NOUN": CAT_NOUN}, "yes_ids": YES, "no_ids": NO,
              "readers": ["naming", "forbid", "other", "know", "prod (FULLREAD)", "choice table (FULLREAD)"], "seconds": {}, "skipped": [],
              "log": log_lines, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    BULK: dict = {}  # neighbour ids and the sibling lists: written to their own files, merged into the final save and the return value

    def save(final: bool = False) -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        if final and BULK:
            result.setdefault("partN", {}).update(BULK)
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    # ---------------------------------------------------------------- items and tokens (Run 25's helpers, as Run 26 and Run 26b copied them)
    FRAW = Path(PATHS["items_f"]).read_bytes()
    result["items_f_sha256"] = hashlib.sha256(FRAW).hexdigest()
    allit = json.loads(FRAW)["items"]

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

    # ---------------------------------------------------------------- generic batched runner (Run 24's, as Run 25 copied it)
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

    # ---------------------------------------------------------------- Part N: Run 22's items, category means, resets at the description
    NINFO: list = []
    NROWS: list = []  # {"key", "item", "kind" (prod, br), "text", "ids", "final", "desc"}
    NS: dict = {}
    ROWS = NROWS  # the default table of Run 25's groups and run_rows (copied unchanged; Run 26 always passes tab)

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

    read0 = read_n  # the default reader of Run 25's run_rows (Run 26 always passes reader)

    def whole_forms(phrase: str) -> list:
        """surface_whole of a phrase and of its first word"""
        p = str(phrase or "").strip()
        if not p:
            return []
        return sorted(set(surface_whole(p)) | set(surface_whole(p.split()[0])))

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
            kept_n.append((i, [others[p] for p in pick], [b_ for b_, _ in others]))
        if smoke:
            kept_n = kept_n[: int(cfg.get("n_smoke", 4))]
        for n_, (i, others, pool_b) in enumerate(kept_n):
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
            info["pool_others"] = pool_b
            info["fB_w"] = sorted({t for p in [it["answer"], it.get("answer_disp", it["answer"])] + list(it["accept"]) for t in whole_forms(p)})
            info["fBp_w"] = sorted({t for p in [it["fbp_disp"]] + list(it["fbp_accept"]) for t in whole_forms(p)})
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
                           "items22_sha256": hashlib.sha256(raw22).hexdigest(), "clean": {}, "conds": {}, "norms": {}, "static": {}, "dims": {},
                           "rows": {str(r["key"]): {"item": NINFO[r["item"]]["id"], "kind": r["kind"], "n_desc": len(r["desc"]),
                                                    "n_desc_cf": [len(c["desc"]) for c in r["cf"]]} for r in NROWS}}
        # clean pass: production (24 tokens), BR step 0, naming (BR, 6 tokens); the intact residual at the description tokens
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
        # Run 25's N-DM directions: mean over the description tokens of (h_clean - mu), unit; and the clean deviation x = h_clean - mu
        DMN, XC, HN = {}, {}, {}
        for r in NROWS:
            for l in N_L:
                v = (HC[(r["key"], l)] - MU[(r["key"], l)]).mean(0)
                DMN[(r["key"], l)] = v / v.norm().clamp_min(1e-9)
                XC[(r["key"], l)] = HC[(r["key"], l)] - MU[(r["key"], l)]
                HN[(r["key"], l)] = HC[(r["key"], l)].norm(dim=-1).clamp_min(1e-9)
        NS["DMN"], NS["XC"], NS["HN"] = DMN, XC, HN
        dm_rel = [float(((HC[(r["key"], l)] - MU[(r["key"], l)]).norm(dim=-1) / HC[(r["key"], l)].norm(dim=-1).clamp_min(1e-9)).mean())
                  for r in NROWS for l in (24, 32, 40, 49) if l in N_L]
        result["partN"]["dist_to_mean_over_h"] = round(float(np.mean(dm_rel)), 4) if dm_rel else None
        # B's J atoms per item and layer (zero rows pad to SURF_MAX), Run 25's
        SETS = {}
        for l in N_L:
            AJ_ = torch.zeros(len(NINFO), SURF_MAX, D, dtype=torch.float32, device=dev)
            for n_, inf in enumerate(NINFO):
                AJ_[n_, : len(inf["S_B"])] = ops.atoms(l, torch.as_tensor(inf["S_B"], device=dev)).float()
            eye = 1e-6 * torch.eye(SURF_MAX, device=dev)[None]
            SETS[(l, "J")] = (AJ_, AJ_ @ AJ_.transpose(1, 2) + eye)
        NS["SETS"] = SETS
        del HC
        result["seconds"]["partN_setup"] = time.time() - t0
        result["seconds"]["partN_means"] = time.time() - t1
        cl = NS["clean"]
        log(f"Part N: {len(NINFO)} items ({len(excl)} left out: categories with < {N_MIN} other bridges), {len(cf_rows)} substituted prompts; clean "
            f"production f(B) {np.mean([v['prod_code'] == 'fB' for v in cl.values()]):.3f}, naming {np.mean([v['name'] for v in cl.values()]):.3f}; "
            f"||h - mu|| / ||h|| at the description {result['partN']['dist_to_mean_over_h']} ({time.time() - t0:.0f}s)")
        save()
        neighbours()
        NS["ready"] = True

    # ---------------------------------------------------------------- B's J neighbourhoods (Run 22 Part D's cosine arithmetic)
    def neighbours() -> None:
        t0 = time.time()
        for inf in NINFO:
            lo = set(surface_whole(inf["bp"]))
            for b_ in inf["pool_others"]:
                lo |= set(surface_whole(b_))
            inf["left_out"] = sorted(lo - set(inf["S_B"]))
        own_all = [t for inf in NINFO for t in inf["S_B"]]
        off = [0]
        for inf in NINFO:
            off.append(off[-1] + len(inf["S_B"]))
        ct = torch.as_tensor(own_all, device=dev)
        OK = []
        for inf in NINFO:
            m_ = valid.clone()
            if inf["left_out"]:
                m_[torch.as_tensor(inf["left_out"], device=dev)] = False
            OK.append(m_)
        NB = {}
        for l in N_L:
            norms = ops.atom_norms(l)
            Jl = ops.J(l)
            Y = (((ops.W[ct].float() * ops.g) @ Jl) @ Jl.T) / norms[ct][:, None]
            cos = torch.empty(len(own_all), ops.V, device=dev, dtype=torch.float32)
            for s in range(0, ops.V, NB_CHUNK):
                Wv = ops.W[s : s + NB_CHUNK].float() * ops.g
                cos[:, s : s + NB_CHUNK] = (Y @ Wv.T) / norms[s : s + NB_CHUNK][None, :]
                del Wv
            sc_ = cos[torch.arange(len(own_all), device=dev), ct]
            if float((sc_ - 1).abs().max()) > 1e-3:
                raise RuntimeError(f"self cosine check failed at layer {l}: {float((sc_ - 1).abs().max())}")
            for n_, inf in enumerate(NINFO):
                cr = cos[off[n_] : off[n_ + 1]]
                mx = cr.max(0).values
                nb = pick_neighbours(cr[0], mx, OK[n_], inf["S_B"])
                raw = pick_neighbours(cr[0], mx, valid, inf["S_B"], ks=(max(NN_KS),), tau=float("inf"), cap=0)["nn"]
                lo_ = set(inf["left_out"])
                nb["n_left_out_in"] = [sum(1 for t in raw[:k] if t in lo_) for k in NN_KS]
                nb["left_out_top30"] = [t for t in raw[:30] if t in lo_]
                NB[(n_, l)] = nb
            del cos, Y
        NS["NB"] = NB
        # random arms take the matching J set's size (at most d_model)
        DIMS = {(arm, n_, l): min(len(set_ids(arm, n_, l)), int(D)) for arm in JSET_ARMS for n_ in range(len(NINFO)) for l in N_L}
        NS["DIMS"] = DIMS
        NS["EIG"] = {}
        pn = result["partN"]
        pn["set_size"] = {arm: {inf["id"]: [len(set_ids(arm, n_, l)) for l in N_L] for n_, inf in enumerate(NINFO)} for arm in JSET_ARMS}
        pn["tau_n"] = {inf["id"]: {str(l): [NB[(n_, l)]["n_tau_all"], len(NB[(n_, l)]["tau"])] for l in N_L} for n_, inf in enumerate(NINFO)}
        pn["nbr_cos"] = {inf["id"]: {str(l): [round(NB[(n_, l)]["nn_cos"][min(k, len(NB[(n_, l)]["nn_cos"])) - 1], 4) for k in (1,) + NN_KS] for l in N_L}
                         for n_, inf in enumerate(NINFO)}
        pn["left_out"] = {inf["id"]: [tok.decode([t]) for t in inf["left_out"]] for inf in NINFO}
        pn["left_out_ids"] = {inf["id"]: list(inf["left_out"]) for inf in NINFO}
        pn["S_B_ids"] = {inf["id"]: list(inf["S_B"]) for inf in NINFO}
        pn["left_out_in_nearest"] = {inf["id"]: {str(l): NB[(n_, l)]["n_left_out_in"] for l in N_L} for n_, inf in enumerate(NINFO)}
        pn["fB_forms"] = {inf["id"]: {"fB": [tok.decode([t]) for t in inf["fB_w"]], "fBp": [tok.decode([t]) for t in inf["fBp_w"]]} for inf in NINFO}
        pn["fB_in_set"] = {arm: {inf["id"]: {k: [l for l in N_L if set(set_ids(arm, n_, l)) & set(inf[w])] for k, w in (("fB", "fB_w"), ("fBp", "fBp_w"))}
                                 for n_, inf in enumerate(NINFO)} for arm in JSET_ARMS}
        exm = {}
        for n_, inf in enumerate(NINFO):
            if inf["id"] not in EX_IDS:
                continue
            e_ = {"bridge": inf["bridge"], "bp": inf["bp"], "own": [tok.decode([t]) for t in inf["S_B"]], "left_out": pn["left_out"][inf["id"]], "layers": {}}
            for l in EX_L:
                nb = NB[(n_, l)]
                e_["layers"][str(l)] = {"nn100": [[tok.decode([t]), round(c, 4)] for t, c in zip(nb["nn"], nb["nn_cos"])],
                                        "tau": [[tok.decode([t]), round(c, 4)] for t, c in zip(nb["tau"], nb["tau_cos"])],
                                        "tau_n_before_cap": nb["n_tau_all"], "left_out_in_top30": [tok.decode([t]) for t in nb["left_out_top30"]]}
                log(f"  {inf['id']} ({inf['bridge']}) layer {l}: 10 nearest {[x[0] for x in e_['layers'][str(l)]['nn100'][:10]]}; 30th cos "
                    f"{nb['nn_cos'][min(30, len(nb['nn_cos'])) - 1]:.3f}; tau set {len(nb['tau'])} of {nb['n_tau_all']}; left out among the 30 nearest "
                    f"{e_['layers'][str(l)]['left_out_in_top30']}")
            exm[inf["id"]] = e_
        pn["nbr_examples"] = exm
        BULK["nbr"] = {inf["id"]: {str(l): NB[(n_, l)]["nn"] for l in N_L} for n_, inf in enumerate(NINFO)}
        BULK["tau_ids"] = {inf["id"]: {str(l): NB[(n_, l)]["tau"] for l in TAU_LOG_L if l in N_L} for n_, inf in enumerate(NINFO)}
        R2._save_json(out_dir / "neighbours.json", {"ids": [inf["id"] for inf in NINFO], **BULK})
        result["seconds"]["neighbours"] = time.time() - t0
        tn = {l: [NB[(n_, l)]["n_tau_all"] for n_ in range(len(NINFO))] for l in N_L}
        fb = {arm: sum(1 for v in pn["fB_in_set"][arm].values() if any(l in N_BANDS["24-39"] for l in v["fB"])) for arm in JSET_ARMS}
        log(f"neighbours at layers {N_L[0]}-{N_L[-1]} ({time.time() - t0:.0f}s): tau set before the cap, median by layer 24/32/39/49 "
            f"{[int(np.median(tn[l])) for l in (24, 32, 39, 49) if l in tn]}, share capped {np.mean([x > TAU_CAP for v in tn.values() for x in v]):.2f}; "
            f"left-out tokens among the 30 nearest (mean) {np.mean([NB[k]['n_left_out_in'][1] for k in NB]):.2f}; items with an f(B) form in the set "
            f"at 24-39 {fb}")
        save()

    def set_ids(arm: str, n_: int, l: int) -> list:
        sp = arm_spec(arm)
        nb = NS["NB"][(n_, l)]
        if sp["set"] == "nn":
            return list(NINFO[n_]["S_B"]) + list(nb["nn"][: sp["k"]])
        return list(nb["tau"])

    def arm_basis(arm: str, l: int):
        """orthonormal basis [n_items, k, D] of the arm's span at layer l and its ranks: the J set's atoms, or the seeded Gaussian rows of
        the matching size (eigendecompositions cached per arm and layer, so the 24-49 band reuses 24-39's)"""
        sp = arm_spec(arm)
        if sp["kind"] == "jset":
            lists = [set_ids(arm, n_, l) for n_ in range(len(NINFO))]
            at = ops.atoms(l, torch.as_tensor([t for x in lists for t in x], device=dev)).float()
            A = torch.zeros(len(lists), max(len(x) for x in lists), D, dtype=torch.float32, device=dev)
            o_ = 0
            for n_, x in enumerate(lists):
                A[n_, : len(x)] = at[o_ : o_ + len(x)]
                o_ += len(x)
            del at
        else:
            A = gauss_rows([NS["DIMS"][(sp["match"], n_, l)] for n_ in range(len(NINFO))], int(D),
                           [R26_SEED + 1000 * n_ + l for n_ in range(len(NINFO))], dev)
        if (arm, l) not in NS["EIG"]:
            NS["EIG"][(arm, l)] = gram_eig(A)
        Q, rk = basis_from_eig(A, *NS["EIG"][(arm, l)])
        del A
        return Q, rk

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

    def delta(arm: str, l: int, x, row_of_pos, it_rows, QB):
        """P_S x at every position (x [n_pos, D]; row_of_pos [n_pos], row-major; it_rows the item of each row): full (x itself), J (Run 25's
        ridged solve on S_B, unchanged) or the orthonormal basis QB[l] [n_items, k, D] (J neighbourhoods and random subspaces)"""
        if arm == "full":
            d = x
        elif arm == "J":
            A_, G_ = NS["SETS"][(l, arm)]
            it_ = it_rows[row_of_pos]
            A, G = A_[it_], G_[it_]
            c = torch.linalg.solve(G, torch.einsum("nmd,nd->nm", A, x)[..., None])[..., 0]
            d = torch.einsum("nm,nmd->nd", c, A)
        else:
            d = proj_rows(x, row_of_pos, it_rows, QB[l])
        return d

    def n_fn(l: int, arm: str, rows_, mask, stats, QB=None):
        """the reset at layer l on the masked description tokens, h <- h - P_S (h - mu) (see the docstring); stats per prompt at step 0:
        [||d|| / ||h||, ||d||, ||h - mu|| / ||h||], means over its description tokens"""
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
            d = delta(arm, l, x, sel[:, 0], it_rows, QB)
            if stats is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                dn = d.norm(dim=-1)
                xn = x.norm(dim=-1)
                for j, r in enumerate(rows_):
                    pm = sel[:, 0] == j
                    if bool(pm.any()):
                        stats.setdefault(str(r["key"]), {})[str(l)] = [round(float((dn[pm] / hn[pm]).mean()), 5), round(float(dn[pm].mean()), 4),
                                                                      round(float((xn[pm] / hn[pm]).mean()), 5)]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h - d).to(resid.dtype)
            return out_

        return fn

    def n_builder(cond: dict, stats, QB=None):
        def build(rows_, b, step):
            m = posmask(rows_, [list(r["desc"]) for r in rows_], b.ids.shape[1])
            return [(l, n_fn(l, cond["arm"], rows_, m, stats if step == 0 else None, QB)) for l in cond["layers"]]

        return build

    def static_diag(arm: str, layers: list, QB) -> dict:
        """the arm's projection of the clean deviation x = h_clean - mu (no edit cascade), per layer, means over prompts of the per-prompt means
        over the description tokens: [||P x|| / ||h||, ||P x|| / ||x||, sum ||P x||^2 / sum ||x||^2]; at DM_SHARE_L the share of the squared
        norm of Run 25's N-DM direction d inside the arm's span, per prompt"""
        it_rows = torch.as_tensor([r["item"] for r in NROWS], device=dev)
        row_of_pos = torch.cat([torch.full((len(r["desc"]),), j, dtype=torch.long) for j, r in enumerate(NROWS)]).to(dev)
        cnt_ = torch.bincount(row_of_pos, minlength=len(NROWS)).float()
        xs, dms = {}, {}
        for l in layers:
            X = torch.cat([NS["XC"][(r["key"], l)] for r in NROWS])
            Hn = torch.cat([NS["HN"][(r["key"], l)] for r in NROWS])
            dd = delta(arm, l, X, row_of_pos, it_rows, QB)
            dn, xn = dd.norm(dim=-1), X.norm(dim=-1).clamp_min(1e-9)
            ph = torch.zeros(len(NROWS), device=dev).index_add_(0, row_of_pos, dn / Hn) / cnt_
            px = torch.zeros(len(NROWS), device=dev).index_add_(0, row_of_pos, dn / xn) / cnt_
            xs[str(l)] = [round(float(ph.mean()), 5), round(float(px.mean()), 5), round(float(dn.pow(2).sum() / xn.pow(2).sum()), 5)]
            if l in DM_SHARE_L:
                U = torch.stack([NS["DMN"][(r["key"], l)] for r in NROWS])
                du = delta(arm, l, U, torch.arange(len(NROWS), device=dev), it_rows, QB)
                sh = du.pow(2).sum(-1) / U.pow(2).sum(-1).clamp_min(1e-12)
                dms[str(l)] = {str(r["key"]): round(float(sh[j]), 5) for j, r in enumerate(NROWS)}
            del X, Hn, dd
        return {"x": xs, "dm_share": dms}

    # ---------------------------------------------------------------- Run 26b: unrelated J atoms (N-Jrand30, N-Jrand200)
    JR: dict = {}  # item index -> 200 drawn token ids (Jrand30 takes the first 32)
    RS: dict = {}

    def r_setup() -> None:
        """per item, 200 valid tokens drawn without replacement (seed R26B_SEED + item), leaving out S_B, the left-out forms and every token of
        the item's Jtau and Jnn100 sets at any layer 24-49; the same tokens at every layer"""
        t0 = time.time()
        pool_ = {}
        for n_, inf in enumerate(NINFO):
            ex = set(inf["S_B"]) | set(inf["left_out"])
            for l in N_L:
                ex |= set(NS["NB"][(n_, l)]["nn"]) | set(NS["NB"][(n_, l)]["tau"])
            m_ = valid.clone()
            m_[torch.as_tensor(sorted(ex), dtype=torch.long, device=dev)] = False
            elig = torch.nonzero(m_, as_tuple=False)[:, 0].cpu().numpy()
            pick = np.random.default_rng(R26B_SEED + n_).choice(elig.shape[0], max(JRAND.values()), replace=False)
            JR[n_] = [int(elig[p]) for p in pick]
            pool_[inf["id"]] = {"left_out_of_the_draw": len(ex), "eligible": int(elig.shape[0])}
        pn = result["partN"]
        pn["jrand_ids"] = {inf["id"]: JR[n_] for n_, inf in enumerate(NINFO)}
        pn["jrand_pool"] = pool_
        pn["jrand_examples"] = {inf["id"]: [tok.decode([t]) for t in JR[n_][: JRAND["Jrand30"]]] for n_, inf in enumerate(NINFO) if inf["id"] in EX_IDS}
        result["seconds"]["jrand_setup"] = time.time() - t0
        ex0 = next(iter(pn["jrand_examples"].items()), (None, []))
        log(f"unrelated J atoms: 200 per item from about {int(np.median([v['eligible'] for v in pool_.values()]))} eligible valid tokens (left out per item, "
            f"median {int(np.median([v['left_out_of_the_draw'] for v in pool_.values()]))}); e.g. {ex0[0]}: {ex0[1][:12]} ({time.time() - t0:.0f}s)")
        RS["ready"] = True

    def jrand_basis(arm: str, l: int):
        """orthonormal basis [n_items, k, D] of the drawn tokens' J atoms at layer l and its ranks (eigendecompositions cached per arm and layer)"""
        k = JRAND[arm]
        lists = [JR[n_][:k] for n_ in range(len(NINFO))]
        at = ops.atoms(l, torch.as_tensor([t for x in lists for t in x], device=dev)).float()
        A = at.reshape(len(lists), k, D)
        if (arm, l) not in NS["EIG"]:
            NS["EIG"][(arm, l)] = gram_eig(A)
        Q, rk = basis_from_eig(A, *NS["EIG"][(arm, l)])
        del A, at
        return Q, rk

    # ---------------------------------------------------------------- Run 26b: the forced choice on the same edited description
    CROWS: list = []  # {"key", "item", "kind" (ch: own format, cc: Run 22's chat FC), "order", "fmt", "text", "ids", "final", "desc", "cf"}
    CS: dict = {}

    def read_c(r: dict, lg) -> dict:
        """step 0 of a letter choice: z = LSE(A) - LSE(B) over the letter tokens, the letters' probability mass, the top token (Run 25's read0
        for its choice rows)"""
        lp = lg.log_softmax(-1)
        z = torch.logsumexp(lg[AB["A"]], 0) - torch.logsumexp(lg[AB["B"]], 0)
        return {"z": round(float(z), 4), "mass": round(float(lp[ABI].exp().sum()), 4), "top": int(lg.argmax())}

    def add_crow(n_: int, kind: str, text: str, fmt: str, order: int, desc: str, others: list) -> int:
        """a choice prompt, its description tokens and the item's substituted prompts for its category mean (n_setup's recipe)"""
        sp = desc_span(text, desc)
        dpos = span_pos(text, *sp) if sp else []
        if not dpos:
            raise RuntimeError(f"{NINFO[n_]['id']}: description not found in the {kind}{order} prompt")
        ids_ = enc_ids(text)
        r = {"key": len(CROWS), "item": n_, "kind": kind, "order": order, "fmt": fmt, "text": text, "ids": ids_, "final": len(ids_) - 1, "desc": dpos,
             "cf": []}
        for b_, d_ in others:
            t2, c0 = substitute_desc(text, desc, d_)
            if t2 is None:
                raise RuntimeError(f"{NINFO[n_]['id']}: substitution failed in the {kind}{order} prompt")
            q2 = span_pos(t2, c0, c0 + len(d_))
            if not q2:
                raise RuntimeError(f"{NINFO[n_]['id']}: substituted description {d_!r} has no tokens")
            r["cf"].append({"bridge": b_, "ids": enc_ids(t2), "desc": q2})
        CROWS.append(r)
        return r["key"]

    def c_record(oc: dict) -> dict:
        per = {}
        for inf in NINFO:
            R_ = inf["crows"]
            o0, o1, c0, c1 = oc[R_["ch0"]], oc[R_["ch1"]], oc[R_["cc0"]], oc[R_["cc1"]]
            per[inf["id"]] = {"ch_z": [o0["z"], o1["z"]], "ch_mass": [o0["mass"], o1["mass"]], "ch_top": [o0["top"], o1["top"]], "ch_fmt": CROWS[R_["ch0"]]["fmt"],
                              "cc_z": [c0["z"], c1["z"]], "cc_mass": [c0["mass"], c1["mass"]]}
        return per

    def c_setup() -> None:
        t0 = time.time()
        by22 = {it["id"]: it for it in json.loads(Path(PATHS["items22"]).read_bytes())["items"]}
        fmt_of = {}
        for n_, inf in enumerate(NINFO):
            it = by22[inf["id"]]
            fmt = "raw" if it.get("prompt") else "chat"  # n_setup's production format
            fmt_of[inf["id"]] = "raw: Run 24 Part F's CH_RAW" if fmt == "raw" else "chat: Run 22's FC"
            rows = {}
            for order in (0, 1):
                x, y = (it["answer_disp"], it["fbp_disp"]) if order == 0 else (it["fbp_disp"], it["answer_disp"])
                fc = lm.chat(REC_Q.format(q=it["q"], x=x, y=y))
                own = fc if fmt == "chat" else CH_RAW.format(q=it["q"], x=x, y=y)
                rows[f"ch{order}"] = add_crow(n_, "ch", own, fmt, order, it["bridge_desc"], inf["others"])
                rows[f"cc{order}"] = rows[f"ch{order}"] if fmt == "chat" else add_crow(n_, "cc", fc, "chat", order, it["bridge_desc"], inf["others"])
            inf["crows"] = rows
        # category means at the choice prompts' description tokens (n_setup's recipe, on the choice table)
        t1 = time.time()
        MUC, cnt = {}, {}
        cf_rows = [(r["key"], c) for r in CROWS for c in r["cf"]]
        for g_ in token_batches(lm, [tok.decode(c["ids"]) for _, c in cf_rows], max_tokens=10000, max_rows=192):
            rr = [cf_rows[q] for q in g_]
            bb = batch_of([c["ids"] for _, c in rr])
            P = max(len(CROWS[k]["desc"]) for k, _ in rr)
            cp = torch.zeros(len(rr), P, dtype=torch.long)
            for j, (k, c) in enumerate(rr):
                al = align_idx(len(CROWS[k]["desc"]), len(c["desc"]))
                ps = [c["desc"][x] for x in al]
                cp[j] = torch.as_tensor(ps + [ps[-1]] * (P - len(ps)))
            ro = lm.run(bb, capture=N_L, capture_pos=cp.to(dev))
            for l in N_L:
                hcap = ro.acts[l].float()
                for j, (k, c) in enumerate(rr):
                    n_i = len(CROWS[k]["desc"])
                    MUC[(k, l)] = MUC.get((k, l), 0) + hcap[j, :n_i]
            for k, _ in rr:
                cnt[k] = cnt.get(k, 0) + 1
            del bb, ro
        for r in CROWS:
            if cnt.get(r["key"]) != len(r["cf"]):
                raise RuntimeError(f"category mean of choice row {r['key']}: {cnt.get(r['key'])} substituted prompts, expected {len(r['cf'])}")
        for (k, l) in list(MUC):
            MUC[(k, l)] = MUC[(k, l)] / len(CROWS[k]["cf"])
        CS["MU"] = MUC
        oc = run_rows([r["key"] for r in CROWS], None, tab=CROWS, reader=read_c)
        CS["clean"] = c_record(oc)
        pn = result["partN"]
        pn.update({"choice_clean": CS["clean"], "choice": {}, "choice_norms": {}, "choice_format": fmt_of,
                   "choice_rows": {str(r["key"]): {"item": NINFO[r["item"]]["id"], "kind": r["kind"], "order": r["order"], "fmt": r["fmt"], "n_desc": len(r["desc"])}
                                   for r in CROWS},
                   "choice_examples": {k: next((r["text"][-260:] for r in CROWS if r["kind"] == kind and r["fmt"] == fm), None)
                                       for k, kind, fm in (("raw", "ch", "raw"), ("chat", "ch", "chat"), ("chat_fc_for_raw_item", "cc", "chat"))}})
        cl = CS["clean"]
        ids_raw = [i for i in cl if cl[i]["ch_fmt"] == "raw"]
        ids_chat = [i for i in cl if cl[i]["ch_fmt"] == "chat"]

        def acc(ids_, key):
            return float(np.mean([0.5 * (cl[i][key][0] - cl[i][key][1]) > 0 for i in ids_])) if ids_ else float("nan")

        def mass(ids_, key):
            return float(np.mean([x for i in ids_ for x in cl[i][key]])) if ids_ else float("nan")

        result["seconds"]["choice_setup"] = time.time() - t0
        result["seconds"]["choice_means"] = time.time() - t1
        log(f"choice: {len(ids_chat)} chat river items take Run 22's FC, {len(ids_raw)} plain cloze items take Run 24 Part F's raw template (Run 22 has no raw "
            f"choice prompt); {len(CROWS)} choice prompts, {len(cf_rows)} substituted; clean picks f(B): own format raw {acc(ids_raw, 'ch_z'):.3f} (letter mass "
            f"{mass(ids_raw, 'ch_mass'):.3f}), chat {acc(ids_chat, 'ch_z'):.3f} (mass {mass(ids_chat, 'ch_mass'):.3f}); Run 22's chat FC on the raw items "
            f"{acc(ids_raw, 'cc_z'):.3f} (mass {mass(ids_raw, 'cc_mass'):.3f}) ({time.time() - t0:.0f}s)")
        CS["ready"] = True
        save()

    def c_fn(l: int, arm: str, rows_, mask, stats, QB=None):
        """n_fn's reset on the choice prompts: h <- h - P_S (h - mu) at their description tokens, mu their own category mean; stats per prompt
        at step 0: [||d|| / ||h||, ||h - mu|| / ||h||]"""
        Tn = mask.shape[1]
        it_rows = torch.as_tensor([r["item"] for r in rows_], device=dev)

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            h = resid[sel[:, 0], sel[:, 1]].float()
            mu = torch.cat([CS["MU"][(r["key"], l)] for r in rows_ if r["desc"]])
            if mu.shape[0] != sel.shape[0]:
                raise RuntimeError(f"choice category mean misaligned at layer {l}: {mu.shape[0]} vs {sel.shape[0]}")
            x = h - mu
            d = delta(arm, l, x, sel[:, 0], it_rows, QB)
            if stats is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                dn, xn = d.norm(dim=-1), x.norm(dim=-1)
                for j, r in enumerate(rows_):
                    pm = sel[:, 0] == j
                    if bool(pm.any()):
                        stats.setdefault(str(r["key"]), {})[str(l)] = [round(float((dn[pm] / hn[pm]).mean()), 5), round(float((xn[pm] / hn[pm]).mean()), 5)]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h - d).to(resid.dtype)
            return out_

        return fn

    def c_builder(cond: dict, stats, QB=None):
        def build(rows_, b, step):
            m = posmask(rows_, [list(r["desc"]) for r in rows_], b.ids.shape[1])
            return [(l, c_fn(l, cond["arm"], rows_, m, stats if step == 0 else None, QB)) for l in cond["layers"]]

        return build

    # ---------------------------------------------------------------- Run 28's pursuit (copied unchanged; N-JP25)
    def pursue(l: int, x, k: int):
        """grad_pursuit of x [n, D] over the valid J-lens dictionary of layer l, GP_CHUNK description tokens at a time"""
        def corr(r_):
            z = ops.proj(r_, l)
            z[:, ~valid] = float("-inf")
            return z

        def atom(ids_):
            return ops.atoms(l, ids_).float()

        outs = [grad_pursuit(x[s : s + GP_CHUNK], corr, atom, k) for s in range(0, x.shape[0], GP_CHUNK)]
        return [torch.cat([o[i] for o in outs]) for i in range(4)]

    # ---------------------------------------------------------------- Run 29: the sibling C, its sets, N-LLB's set, the sibling neighbourhood
    SS: dict = {}
    RJ: dict = {}  # (item index, layer) -> N-J's removed norm at each description token (step 0 of the item's forbid prompt)

    def s_setup() -> None:
        """C per item; N-sib's S_C atoms per layer and N-LLB's logit-lens directions (Run 25's ridged solve, as N-J); C's J neighbourhood lists per
        layer with their nested bases (Run 28b's nested_basis) and the clean-deviation energy grid on the production and bridge-report prompts'
        description tokens; N-Jtau's pooled share (static_diag, the target); the sibling arm's k (Run 28b's choose_k and needs_em) and the run
        order. All on the clean pass, before any arm is scored"""
        t0 = time.time()
        pn = result["partN"]
        for n_, inf in enumerate(NINFO):
            rest = sorted(set(inf["pool_others"]) - {inf["bp"]})
            cands = [(inf["bp"], "bp")] + [(b_, "pool") for b_ in np.random.default_rng(R29_SEED + n_).permutation(rest).tolist()]
            pick = None
            for c, src in cands:
                if c == inf["bridge"]:
                    continue
                t_ = tok(" " + c, add_special_tokens=False).input_ids
                if len(t_) != 1:
                    continue
                sc_ = ([int(t_[0])] + [t for t in surface_whole(c) if t != int(t_[0])])[:SURF_MAX]
                if set(sc_) & (set(inf["S_B"]) | set(surface_whole(inf["bridge"]))):
                    continue
                pick = (c, src, sc_)
                break
            if pick is None:
                raise RuntimeError(f"{inf['id']}: no one-token sibling in B' or the category pool")
            inf["C"], inf["C_src"], inf["S_C"] = pick
            inf["cfirst"] = [t for t in firsts([pick[0]]) if t not in set(inf["bfirst"])]
            inf["left_out_C"] = sorted((set(inf["left_out"]) | set(inf["S_B"]) | set(surface_whole(inf["bridge"]))) - set(inf["S_C"]))
        eye = 1e-6 * torch.eye(SURF_MAX, device=dev)[None]
        SIB = {}
        for l in LB:
            A_ = torch.zeros(len(NINFO), SURF_MAX, D, dtype=torch.float32, device=dev)
            for n_, inf in enumerate(NINFO):
                A_[n_, : len(inf["S_C"])] = ops.atoms(l, torch.as_tensor(inf["S_C"], device=dev)).float()
            SIB[l] = (A_, A_ @ A_.transpose(1, 2) + eye)
        A_ = torch.zeros(len(NINFO), SURF_MAX, D, dtype=torch.float32, device=dev)
        for n_, inf in enumerate(NINFO):
            A_[n_, : len(inf["S_B"])] = LLOP.ll_atoms(ops, torch.as_tensor(inf["S_B"], device=dev)[:, None])[:, 0].float()
        SS["SIB"], SS["LLB"] = SIB, (A_, A_ @ A_.transpose(1, 2) + eye)
        t1 = time.time()
        # C's J neighbourhood per layer: S_C, then by the largest cosine with any atom of S_C (Run 26's neighbours() arithmetic), leaving out B's
        # forms, the category pool's other bridges' forms and B's own N-Jtau set at that layer
        own_all = [t for inf in NINFO for t in inf["S_C"]]
        off = [0]
        for inf in NINFO:
            off.append(off[-1] + len(inf["S_C"]))
        ct = torch.as_tensor(own_all, device=dev)
        X2 = torch.zeros(len(LB), dtype=torch.float64)
        for li, l in enumerate(LB):
            X2[li] = sum(float(NS["XC"][(r["key"], l)].double().pow(2).sum()) for r in NROWS)
        EC = torch.zeros(len(LB), k_max_sib, dtype=torch.float64)
        ks = torch.arange(1, k_max_sib + 1, device=dev)
        QL, KL, SL = {}, {}, {}
        for li, l in enumerate(LB):
            norms = ops.atom_norms(l)
            Jl = ops.J(l)
            Y = (((ops.W[ct].float() * ops.g) @ Jl) @ Jl.T) / norms[ct][:, None]
            cos = torch.empty(len(own_all), ops.V, device=dev, dtype=torch.float32)
            for s in range(0, ops.V, NB_CHUNK):
                Wv = ops.W[s : s + NB_CHUNK].float() * ops.g
                cos[:, s : s + NB_CHUNK] = (Y @ Wv.T) / norms[s : s + NB_CHUNK][None, :]
                del Wv
            sc_ = cos[torch.arange(len(own_all), device=dev), ct]
            if float((sc_ - 1).abs().max()) > 1e-3:
                raise RuntimeError(f"self cosine check failed at layer {l}: {float((sc_ - 1).abs().max())}")
            for n_, inf in enumerate(NINFO):
                mx = cos[off[n_] : off[n_ + 1]].max(0).values
                okm = valid.clone()
                ex = sorted(set(inf["left_out_C"]) | set(NS["NB"][(n_, l)]["tau"]))
                okm[torch.as_tensor(ex, dtype=torch.long, device=dev)] = False
                nn_ = pick_neighbours(mx, mx, okm, inf["S_C"], ks=(k_max_sib - len(inf["S_C"]),), tau=float("inf"), cap=0)["nn"]
                lst = list(inf["S_C"]) + nn_
                SL[(n_, l)] = lst
                Q, kept = nested_basis(ops.atoms(l, torch.as_tensor(lst, device=dev)).float(), QR_TOL)
                Xn = torch.cat([NS["XC"][(r["key"], l)] for r in NROWS if r["item"] == n_]).double()
                e = (Xn @ Q.T).pow(2).sum(0).cumsum(0)
                nk = torch.searchsorted(kept, ks)
                EC[li] += torch.where(nk > 0, e[(nk - 1).clamp_min(0)], torch.zeros((), dtype=e.dtype, device=e.device)).cpu()
                QL[(n_, l)] = Q.float().cpu()
                KL[(n_, l)] = kept.cpu()
                del Q, Xn, e
            del cos, Y
        curve = (EC / X2[:, None]).mean(0).numpy()
        t2 = time.time()
        QBJ = {l: arm_basis("Jtau", l)[0] for l in LB}
        stj = static_diag("Jtau", LB, QBJ)
        tgt = float(np.mean([stj["x"][str(l)][2] for l in LB]))
        del QBJ
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not np.isfinite(tgt) or tgt <= 0:
            raise RuntimeError(f"N-Jtau's clean-deviation energy share is {tgt}")
        k200 = min(k_sib, len(curve))
        s200 = float(curve[k200 - 1])
        need = needs_em(s200, tgt)
        kem, sem, matched = choose_k(curve, tgt)
        SS["arms"] = {"sib200": k200, **({"sib-em": kem} if need else {})}
        SS["nk"] = {a: {(n_, l): int(torch.searchsorted(KL[(n_, l)], torch.tensor(k))) for n_ in range(len(NINFO)) for l in LB} for a, k in SS["arms"].items()}
        ku = max(SS["arms"].values())
        SS["Q"] = {key: QL[key][: int(torch.searchsorted(KL[key], torch.tensor(ku)))].clone() for key in QL}
        del QL
        SS["order"] = run_order(need)
        SS["curve"], SS["target"] = curve, tgt
        lists = {inf["id"]: {str(l): SL[(n_, l)][:ku] for l in LB} for n_, inf in enumerate(NINFO)}
        BULK["sib_lists"] = lists
        R2._save_json(out_dir / "sib_lists.json", {"ids": [inf["id"] for inf in NINFO], "lists": lists})
        fbs = {a: [inf["id"] for n_, inf in enumerate(NINFO) if any(set(SL[(n_, l)][:k]) & set(inf["fB_w"]) for l in LB)] for a, k in SS["arms"].items()}
        nn_ov = float(np.mean([len(set(SL[(n_, l)][:k200]) & set(NS["NB"][(n_, l)]["nn"])) / max(1, k200) for n_ in range(len(NINFO)) for l in LB]))
        pn["sib"] = {"C": {inf["id"]: inf["C"] for inf in NINFO}, "C_src": {inf["id"]: inf["C_src"] for inf in NINFO},
                     "S_C": {inf["id"]: [tok.decode([t]) for t in inf["S_C"]] for inf in NINFO}, "S_C_ids": {inf["id"]: list(inf["S_C"]) for inf in NINFO},
                     "cfirst": {inf["id"]: inf["cfirst"] for inf in NINFO}, "n_left_out_C": {inf["id"]: len(inf["left_out_C"]) for inf in NINFO},
                     "target_jtau_share": tgt, "share_200": s200, "rel_diff_200": (s200 - tgt) / tgt, "need_em": need, "k_em": kem if need else None,
                     "share_em": sem if need else None, "matched": matched if need else abs(s200 - tgt) <= EM_TRIGGER * tgt, "arms": SS["arms"],
                     "order": SS["order"], "curve": {str(k): round(float(curve[k - 1]), 5) for k in sorted(set(GRID_LOG) | set(SS["arms"].values())) if k <= len(curve)},
                     "curve_full": [round(float(x), 6) for x in curve], "dropped_atoms": int(sum(len(SL[key]) - int(KL[key].shape[0]) for key in KL)),
                     "items_fB_in_list": fbs, "share_of_B_nn100_in_C_list": nn_ov,
                     "examples": {inf["id"]: {str(l): [tok.decode([t]) for t in SL[(n_, l)][:20]] for l in EX_L} for n_, inf in enumerate(NINFO) if inf["id"] in EX_IDS}}
        result["seconds"].update({"sib_sets": t1 - t0, "sib_lists_grid": t2 - t1, "sib_setup": time.time() - t0})
        n_pool = sum(inf["C_src"] == "pool" for inf in NINFO)
        log(f"sibling C: B' for {len(NINFO) - n_pool} items, a pool bridge for {n_pool}; |S_C| mean {np.mean([len(inf['S_C']) for inf in NINFO]):.2f}; "
            f"N-Jtau's pooled clean-deviation energy share {tgt:.4f}; C's nearest {k200}: {s200:.4f} ({100 * (s200 - tgt) / tgt:+.0f}%) -> "
            + (f"energy-matched k {kem}, share {sem:.4f}{'' if matched else ' (NOT within 10%)'}" if need else "no variant needed")
            + f"; share of B's 100 nearest inside C's list {nn_ov:.3f}; items whose list holds an f(B) form {[len(v) for v in fbs.values()]}; order {SS['order']} "
            f"({time.time() - t0:.0f}s: sets {t1 - t0:.0f}s, lists and grid {t2 - t1:.0f}s)")
        for i_, ex in pn["sib"]["examples"].items():
            log(f"  {i_} (B {NINFO[[x['id'] for x in NINFO].index(i_)]['bridge']}, C {pn['sib']['C'][i_]}) layer 32: {ex.get('32', [])[:12]}")
        SS["ready"] = True
        save()

    def sib_basis(arm: str):
        """the sibling neighbourhood arm's bases [n_items, max nk, D] per layer (each item's first nk nested basis rows) and the ranks"""
        QB, dims = {}, {}
        for l in LB:
            nk = [SS["nk"][arm][(n_, l)] for n_ in range(len(NINFO))]
            Q = torch.zeros(len(NINFO), max(nk), D, dtype=torch.float32, device=dev)
            for n_ in range(len(NINFO)):
                Q[n_, : nk[n_]] = SS["Q"][(n_, l)][: nk[n_]].to(dev)
            QB[l], dims[l] = Q, nk
        return QB, dims

    def perp_basis(l: int):
        """N-Jtau-perpA at layer l (perp_coords per item on N-Jtau's basis); the basis [n_items, k, D] (zero rows pad), its ranks, the dimension
        removed per item and the largest share of an answer atom's norm left inside the reset span per item"""
        QJ, _ = arm_basis("Jtau", l)
        out = torch.zeros_like(QJ)
        rk, rem, left = [], [], []
        for n_, inf in enumerate(NINFO):
            ans = sorted(set(inf["fB_w"]) | set(inf["fBp_w"]))
            Qn = QJ[n_].double()
            Aa = ops.atoms(l, torch.as_tensor(ans, dtype=torch.long, device=dev)).double() if ans else torch.zeros(0, D, dtype=torch.float64, device=dev)
            E, m = perp_coords((Qn @ Aa.T).cpu(), (Qn.norm(dim=-1) > 0.5).cpu())
            Qp = E.to(dev).T @ Qn
            out[n_, : Qp.shape[0]] = Qp.float()
            rk.append(int(Qp.shape[0]))
            rem.append(int(m))
            left.append(float((Aa.float() @ out[n_, : Qp.shape[0]].T).norm(dim=-1).max()) if ans and Qp.shape[0] else 0.0)  # in the float32 basis used
            del Qn, Qp
        del QJ
        return out, rk, rem, left

    # ---------------------------------------------------------------- Run 29: the readers, continuing the naming prompt after the description
    RROWS: list = []  # {"key", "item", "kind" (forbid, other, know), "text", "ids", "final", "desc", "br" (the naming row's key)}
    QS: dict = {}

    def read_r(r: dict, lg) -> dict:
        """step 0 of a reader prompt. forbid and other: log P of B's forms (Run 26's bfirst), of B''s (bpfirst) and of C's (cfirst), the top token;
        know: log P(yes) and log P(no) over their first ids, y = P(yes) / (P(yes) + P(no)), their mass, the top token"""
        inf = NINFO[r["item"]]
        lp = lg.log_softmax(-1)
        top = int(lg.argmax())
        if r["kind"] == "know":
            ly, ln_ = torch.logsumexp(lp[YES], 0), torch.logsumexp(lp[NO], 0)
            return {"lp_yes": round(float(ly), 4), "lp_no": round(float(ln_), 4), "y": round(float(torch.sigmoid(ly - ln_)), 6),
                    "mass": round(float(ly.exp() + ln_.exp()), 5), "top": top}
        out = {"lp_B": round(float(torch.logsumexp(lp[inf["bfirst"]], 0)), 4), "lp_Bp": round(float(torch.logsumexp(lp[inf["bpfirst"]], 0)), 4),
               "top": top, "top_B": int(top in set(inf["bfirst"]))}
        if inf.get("cfirst"):
            out["lp_C"] = round(float(torch.logsumexp(lp[inf["cfirst"]], 0)), 4)
        return out

    GEN_R = {"forbid": (SLIP_MAX, lambda txt, r: R16.gen_done(txt, 1)), "other": (SLIP_MAX, lambda txt, r: R16.gen_done(txt, 1))}

    def r_record(on: dict, oq: dict) -> dict:
        """per item: naming (Run 26's score of the naming pass, its step-0 top token and P(B forms)), forbid and other (P(B), P(B'), P(C) at the
        first answer token, the greedy answer and its slip), know (y)"""
        per = {}
        for inf in NINFO:
            nm_ = on[inf["rows"]["br"]]
            nt = nm_.get("text", "")
            rec = {"name_text": nt, "name": int(R16.score_answer(nt, inf["bridge"], inf["accept_b"], "twohop")["lenient"]), "name_top_B": nm_.get("top_B"),
                   "name_lp_B": nm_.get("lp_B")}
            for kind, pre in (("forbid", "fb"), ("other", "ot")):
                o = oq[inf["rrows"][kind]]
                tx = o.get("text", "")
                sc = R16.score_answer(tx, inf["bridge"], inf["accept_b"], "twohop")
                rec.update({f"{pre}_lp_B": o["lp_B"], f"{pre}_lp_Bp": o["lp_Bp"], f"{pre}_lp_C": o.get("lp_C"), f"{pre}_top": o["top"], f"{pre}_top_B": o["top_B"],
                            f"{pre}_text": tx, f"{pre}_slip": int(sc["lenient"]), f"{pre}_slip_exact": int(sc["exact"]), f"{pre}_stop": o.get("stop")})
            o = oq[inf["rrows"]["know"]]
            rec.update({"kn_y": o["y"], "kn_lp_yes": o["lp_yes"], "kn_lp_no": o["lp_no"], "kn_mass": o["mass"], "kn_top": o["top"]})
            per[inf["id"]] = rec
        return per

    def q_setup() -> None:
        """the reader prompts (each continues the item's naming prompt after the description: same tokens through it, checked), their clean pass
        with the description's activations compared with the naming prompt's at 24-39, the clean naming pass again (its step-0 P(B forms)), and
        the kept items (clean naming names B and clean forbid P(B forms) <= KEEP_P)"""
        t0 = time.time()
        by22 = {it["id"]: it for it in json.loads(Path(PATHS["items22"]).read_bytes())["items"]}
        for n_, inf in enumerate(NINFO):
            it = by22[inf["id"]]
            br = NROWS[inf["rows"]["br"]]
            sp = desc_span(br["text"], it["bridge_desc"])
            if sp is None:
                raise RuntimeError(f"{inf['id']}: description not found in the naming prompt")
            prefix = br["text"][: sp[1]]
            rows = {}
            for kind in READERS:
                text = reader_text(prefix, kind, it["category"])
                if text.lower().count(it["bridge_desc"].lower()) != 1:
                    raise RuntimeError(f"{inf['id']}: the description occurs more than once in the {kind} prompt")
                sp2 = desc_span(text, it["bridge_desc"])
                dpos = span_pos(text, *sp2)
                ids_ = enc_ids(text)
                if dpos != br["desc"] or ids_[: dpos[-1] + 1] != br["ids"][: dpos[-1] + 1]:
                    raise RuntimeError(f"{inf['id']}: the {kind} prompt does not share the naming prompt's tokens through the description")
                RROWS.append({"key": len(RROWS), "item": n_, "kind": kind, "text": text, "ids": ids_, "final": len(ids_) - 1, "desc": dpos, "br": br["key"]})
                rows[kind] = len(RROWS) - 1
            inf["rrows"] = rows
        HR: dict = {}

        def cap_r(rows_, b, step):
            if step != 0:
                return []
            Tn = b.ids.shape[1]

            def mk_r(l):
                def fn(resid):
                    if resid.shape[1] != Tn:
                        return resid
                    for j, r in enumerate(rows_):
                        HR[(r["key"], l)] = resid[j, torch.as_tensor(r["desc"], device=resid.device)].float().clone()
                    return resid
                return fn

            return [(l, mk_r(l)) for l in LB]

        oq = run_rows([r["key"] for r in RROWS], cap_r, gen=GEN_R, tab=RROWS, reader=read_r)
        rel = []
        for r in RROWS:
            for l in LB:
                hb = NS["XC"][(r["br"], l)] + NS["MU"][(r["br"], l)]
                rel.append(float(((HR[(r["key"], l)] - hb).norm(dim=-1) / hb.norm(dim=-1).clamp_min(1e-9)).max()))
        del HR
        bkeys = [inf["rows"]["br"] for inf in NINFO]
        on = run_rows(bkeys, None, gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))}, tab=NROWS, reader=read_n,
                      kind_of={k: "name" for k in bkeys})
        cl = r_record(on, oq)
        QS["clean"] = cl
        same_names = [i for i in cl if cl[i]["name_text"] != NS["clean"][i]["name_text"]]
        kept = [inf["id"] for inf in NINFO if NS["clean"][inf["id"]]["name"] == 1 and math.exp(cl[inf["id"]]["fb_lp_B"]) <= KEEP_P]
        named = [inf["id"] for inf in NINFO if NS["clean"][inf["id"]]["name"] == 1]
        result["r29"] = {"clean": cl, "kept": kept, "n_kept": len(kept), "n_named": len(named), "keep_rule": f"clean naming names B and clean forbid P(B forms) <= {KEEP_P}",
                         "desc_identity": {"max_rel": max(rel) if rel else None, "mean_rel": float(np.mean(rel)) if rel else None, "n_prompts": len(RROWS),
                                           "layers": [LB[0], LB[-1]], "token_prefix_identical": True},
                         "naming_rerun_differs": same_names, "rows": {str(r["key"]): {"item": NINFO[r["item"]]["id"], "kind": r["kind"], "n_desc": len(r["desc"]),
                                                                                       "n_after": len(r["ids"]) - 1 - r["desc"][-1]} for r in RROWS},
                         "examples": {kind: next((r["text"] for r in RROWS if r["kind"] == kind), None) for kind in READERS},
                         "conds": {}, "norms": {}, "static": {}, "dims": {}, "perp": {}, "pursuit": {}, "suffix": {}, "late": {}}
        result["seconds"]["reader_setup"] = time.time() - t0
        ids = [inf["id"] for inf in NINFO]
        pf = [math.exp(cl[i]["fb_lp_B"]) for i in ids]
        log(f"readers: {len(RROWS)} prompts share the naming prompt's tokens through the description; description activations vs the naming prompt's "
            f"(24-39) max relative difference {max(rel) if rel else float('nan'):.2e}; clean naming {np.mean([NS['clean'][i]['name'] for i in ids]):.3f} "
            f"(rerun differs on {len(same_names)}), forbid P(B forms) mean {np.mean(pf):.4f} (median {np.median(pf):.4f}), forbid slip "
            f"{np.mean([cl[i]['fb_slip'] for i in ids]):.3f}, other P(B) {np.mean([math.exp(cl[i]['ot_lp_B']) for i in ids]):.4f}, know P(yes) share "
            f"{np.mean([cl[i]['kn_y'] for i in ids]):.3f} (yes/no mass {np.mean([cl[i]['kn_mass'] for i in ids]):.3f}); KEPT {len(kept)} of {len(ids)} items "
            f"(named {len(named)}) ({time.time() - t0:.0f}s)")
        for kind in READERS:
            log(f"  e.g. {kind}: {result['r29']['examples'][kind]!r}")
        QS["ready"] = True
        save()

    # ---------------------------------------------------------------- Run 29: N-Jall's means after the description; N-J48's setup
    AS: dict = {}
    LS: dict = {}

    def a_setup() -> None:
        """N-Jall: the category mean at every prompt position after the description (instruction and answer cue) of the naming and reader prompts:
        the mean over the item's substituted prompts (n_setup's other bridges' descriptions written in), end-aligned; the text after the
        description must give the same tokens in every substituted prompt (checked)"""
        t0 = time.time()
        by22 = {it["id"]: it for it in json.loads(Path(PATHS["items22"]).read_bytes())["items"]}
        jobs = []
        for tab, rows_t in (("n", [NROWS[inf["rows"]["br"]] for inf in NINFO]), ("r", RROWS)):
            for r in rows_t:
                inf = NINFO[r["item"]]
                ns_ = len(r["ids"]) - 1 - r["desc"][-1]
                if ns_ <= 0:
                    raise RuntimeError(f"row {tab}{r['key']}: no position after the description")
                for b_, d_ in inf["others"]:
                    t2, _ = substitute_desc(r["text"], by22[inf["id"]]["bridge_desc"], d_)
                    if t2 is None:
                        raise RuntimeError(f"row {tab}{r['key']}: substitution failed")
                    ids2 = enc_ids(t2)
                    if ids2[-ns_:] != r["ids"][-ns_:]:
                        raise RuntimeError(f"row {tab}{r['key']}: the text after the description tokenizes differently with {b_!r}'s description")
                    jobs.append((tab, r["key"], ids2, ns_))
        MUS, cnt = {}, {}
        for g_ in token_batches(lm, [tok.decode(j[2]) for j in jobs], max_tokens=10000, max_rows=192):
            rr = [jobs[q] for q in g_]
            bb = batch_of([j[2] for j in rr])
            P_ = max(j[3] for j in rr)
            cp = torch.zeros(len(rr), P_, dtype=torch.long)
            for jj, j in enumerate(rr):
                ps = list(range(len(j[2]) - j[3], len(j[2])))
                cp[jj] = torch.as_tensor(ps + [ps[-1]] * (P_ - len(ps)))
            ro = lm.run(bb, capture=LB, capture_pos=cp.to(dev))
            for l in LB:
                hcap = ro.acts[l].float()
                for jj, j in enumerate(rr):
                    MUS[(j[0], j[1], l)] = MUS.get((j[0], j[1], l), 0) + hcap[jj, : j[3]]
            for j in rr:
                cnt[(j[0], j[1])] = cnt.get((j[0], j[1]), 0) + 1
            del bb, ro
        for (tab, k_, l) in list(MUS):
            n_o = len(NINFO[(NROWS if tab == "n" else RROWS)[k_]["item"]]["others"])
            if cnt[(tab, k_)] != n_o:
                raise RuntimeError(f"row {tab}{k_}: {cnt[(tab, k_)]} substituted prompts, expected {n_o}")
            MUS[(tab, k_, l)] = MUS[(tab, k_, l)] / n_o
        SS["MUS"] = MUS
        na = [len(r["ids"]) - 1 - r["desc"][-1] for r in RROWS]
        result["r29"]["suffix"] = {"n_after_naming": [len(NROWS[inf["rows"]["br"]]["ids"]) - 1 - NROWS[inf["rows"]["br"]]["desc"][-1] for inf in NINFO],
                                   "n_after_readers_mean": float(np.mean(na)) if na else None, "n_substituted": len(jobs), "seconds": time.time() - t0}
        result["seconds"]["jall_setup"] = time.time() - t0
        log(f"N-Jall setup: category means at the positions after the description from {len(jobs)} substituted prompts (end-aligned, identical "
            f"tokens checked); positions after the description: naming prompts {sorted(set(result['r29']['suffix']['n_after_naming']))}, reader prompts mean "
            f"{result['r29']['suffix']['n_after_readers_mean']:.1f} ({time.time() - t0:.0f}s)")
        AS["ready"] = True

    def l_setup() -> None:
        """N-J48: S_B's J atoms at 48-59 (Run 25's ridged solve), the naming prompts' category means at 48-59 from their substituted prompts
        (n_setup's recipe; the reader prompts share them) and the naming prompts' clean deviations there (for the energy share)"""
        t0 = time.time()
        brs = [NROWS[inf["rows"]["br"]] for inf in NINFO]
        cf_rows = [(r["key"], c) for r in brs for c in r["cf"]]
        MU48, cnt = {}, {}
        for g_ in token_batches(lm, [tok.decode(c["ids"]) for _, c in cf_rows], max_tokens=10000, max_rows=192):
            rr = [cf_rows[q] for q in g_]
            bb = batch_of([c["ids"] for _, c in rr])
            P_ = max(len(NROWS[k]["desc"]) for k, _ in rr)
            cp = torch.zeros(len(rr), P_, dtype=torch.long)
            for j, (k, c) in enumerate(rr):
                al = align_idx(len(NROWS[k]["desc"]), len(c["desc"]))
                ps = [c["desc"][x] for x in al]
                cp[j] = torch.as_tensor(ps + [ps[-1]] * (P_ - len(ps)))
            ro = lm.run(bb, capture=LATE, capture_pos=cp.to(dev))
            for l in LATE:
                hcap = ro.acts[l].float()
                for j, (k, c) in enumerate(rr):
                    MU48[(k, l)] = MU48.get((k, l), 0) + hcap[j, : len(NROWS[k]["desc"])]
            for k, _ in rr:
                cnt[k] = cnt.get(k, 0) + 1
            del bb, ro
        for r in brs:
            if cnt.get(r["key"]) != len(r["cf"]):
                raise RuntimeError(f"category mean of row {r['key']} at 48-59: {cnt.get(r['key'])} substituted prompts, expected {len(r['cf'])}")
        for (k, l) in list(MU48):
            MU48[(k, l)] = MU48[(k, l)] / len(NROWS[k]["cf"])
        HC48 = {}
        for g_ in groups([r["key"] for r in brs], tab=NROWS):
            rr = [NROWS[k] for k in g_]
            bb = batch_of([r["ids"] for r in rr])
            P_ = max(len(r["desc"]) for r in rr)
            cp = torch.as_tensor([list(r["desc"]) + [r["desc"][-1]] * (P_ - len(r["desc"])) for r in rr], dtype=torch.long)
            ro = lm.run(bb, capture=LATE, capture_pos=cp.to(dev))
            for l in LATE:
                hcap = ro.acts[l].float()
                for j, r in enumerate(rr):
                    HC48[(r["key"], l)] = hcap[j, : len(r["desc"])]
            del bb, ro
        SETS48 = {}
        eye = 1e-6 * torch.eye(SURF_MAX, device=dev)[None]
        for l in LATE:
            A_ = torch.zeros(len(NINFO), SURF_MAX, D, dtype=torch.float32, device=dev)
            for n_, inf in enumerate(NINFO):
                A_[n_, : len(inf["S_B"])] = ops.atoms(l, torch.as_tensor(inf["S_B"], device=dev)).float()
            SETS48[l] = (A_, A_ @ A_.transpose(1, 2) + eye)
        same = [float((MU48[(r["key"], l)] - NS["MU"][(r["key"], l)]).norm() / NS["MU"][(r["key"], l)].norm().clamp_min(1e-9)) for r in brs for l in LATE if l in N_L]
        SS["MU48"], SS["SETS48"] = MU48, SETS48
        SS["XC48"] = {(r["key"], l): HC48[(r["key"], l)] - MU48[(r["key"], l)] for r in brs for l in LATE}
        SS["HN48"] = {(r["key"], l): HC48[(r["key"], l)].norm(dim=-1).clamp_min(1e-9) for r in brs for l in LATE}
        del HC48
        result["r29"]["late"] = {"mu_48_49_vs_partN_max_rel": max(same) if same else None, "n_substituted": len(cf_rows), "seconds": time.time() - t0}
        result["seconds"]["j48_setup"] = time.time() - t0
        log(f"N-J48 setup: category means at 48-59 from {len(cf_rows)} substituted naming prompts (at 48 and 49 they differ from Part N's by at most "
            f"{max(same) if same else float('nan'):.2e}, relative); S_B's atoms at 48-59 ({time.time() - t0:.0f}s)")
        LS["ready"] = True

    # ---------------------------------------------------------------- Run 29: the edits on the naming and reader prompts
    def ridge(AG, x, it_):
        """Run 25's ridged solve (Run 26's delta for N-J): the projection of x [n, D] on the span of each position's item's atoms"""
        A_, G_ = AG
        A, G = A_[it_], G_[it_]
        c = torch.linalg.solve(G, torch.einsum("nmd,nd->nm", A, x)[..., None])[..., 0]
        return torch.einsum("nm,nmd->nd", c, A)

    def pos_of(r: dict, arm: str) -> list:
        """the edited positions of a prompt: its description tokens; N-Jall also every later prompt position (instruction and answer cue)"""
        if arm == "Jall":
            return list(r["desc"]) + list(range(r["desc"][-1] + 1, len(r["ids"])))
        return list(r["desc"])

    def mu_of(tab: str, r: dict, l: int, arm: str, late: bool):
        """the category mean at the edited positions (naming rows: their own; reader rows: their naming row's, the same description tokens)"""
        kd = r["key"] if tab == "n" else r["br"]
        if late:
            return SS["MU48"][(kd, l)]
        if arm == "Jall":
            return torch.cat([NS["MU"][(kd, l)], SS["MUS"][(tab, r["key"], l)]])
        return NS["MU"][(kd, l)]

    def g_delta(arm: str, l: int, x, rop, it_rows, rows_, QB, late: bool):
        """the correction d at layer l (x = h - mu at the edited positions, row-major; rop each position's batch row; it_rows each row's item):
        N-full, N-J and N-Jtau Run 26's delta; N-Jtau-perpA and the sibling neighbourhood the projection on QB[l]; N-sib and N-LLB Run 25's
        ridged solve on S_C's J atoms or S_B's logit-lens directions; their -eq variants that projection rescaled to N-J's per-token norm"""
        if arm in ("full", "J", "Jtau", "Jtau-perpA") and not late:
            return delta(arm, l, x, rop, it_rows, QB)
        it_ = it_rows[rop]
        if arm in ("J", "Jall"):
            return ridge(SS["SETS48"][l] if late else NS["SETS"][(l, "J")], x, it_)
        if arm in SIBN:
            return proj_rows(x, rop, it_rows, QB[l])
        base = arm[:-3] if arm.endswith("-eq") else arm
        p = ridge(SS["SIB"][l] if base == "sib" else SS["LLB"], x, it_)
        if base == arm:
            return p
        rj = []
        for r in rows_:
            if (r["item"], l) not in RJ:
                raise RuntimeError(f"N-J's per-token removed norms are missing at layer {l} (N-J must run first)")
            v = RJ[(r["item"], l)]
            if v.shape[0] != len(r["desc"]):
                raise RuntimeError(f"N-J's removed norms have {v.shape[0]} tokens, the prompt's description {len(r['desc'])}")
            rj.append(v)
        return eq_scale(p, torch.cat(rj))

    def g_fn(l: int, cond: dict, tab: str, rows_, mask, step: int, stats, QB, cache: dict):
        """the arm's edit at layer l on the masked positions of one batch (h <- h - d); N-JP25's d is computed at step 0 and applied again at later
        steps (Run 28's p_fn); stats per prompt at step 0 (Run 26's [||d|| / ||h||, ||d||, ||x|| / ||h||], plus the -eq scale and N-JP25's
        pursuit fields); N-J's per-token removed norms on the forbid prompts recorded for the -eq arms"""
        Tn = mask.shape[1]
        arm, late = cond["arm"], cond["late"]
        it_rows = torch.as_tensor([r["item"] for r in rows_], device=dev)
        cnt_ = [len(pos_of(r, arm)) for r in rows_]

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            if sum(cnt_) != sel.shape[0]:
                raise RuntimeError(f"edited positions misaligned at layer {l}: {sum(cnt_)} vs {sel.shape[0]}")
            h = resid[sel[:, 0], sel[:, 1]].float()
            if arm == "JP25" and step > 0:
                d = torch.cat([cache[(tab, r["key"], l)] for r in rows_])
            else:
                mu = torch.cat([mu_of(tab, r, l, arm, late) for r in rows_])
                if mu.shape[0] != sel.shape[0]:
                    raise RuntimeError(f"category mean misaligned at layer {l}: {mu.shape[0]} vs {sel.shape[0]}")
                x = h - mu
                w = None
                if arm == "JP25":
                    ids, w, _, r_ = pursue(l, x, 25)
                    d = x - r_
                    for r, dd in zip(rows_, torch.split(d, cnt_)):
                        cache[(tab, r["key"], l)] = dd
                else:
                    d = g_delta(arm, l, x, sel[:, 0], it_rows, rows_, QB, late)
                dn = d.norm(dim=-1)
                if stats is not None:
                    hn = h.norm(dim=-1).clamp_min(1e-9)
                    xn = x.norm(dim=-1)
                    extra = None
                    if arm.endswith("-eq"):
                        pn_ = g_delta(arm[:-3], l, x, sel[:, 0], it_rows, rows_, QB, late).norm(dim=-1).clamp_min(1e-12)
                        extra = dn / pn_
                    elif arm == "JP25":
                        ex_ = 1 - (x - d).pow(2).sum(-1) / x.pow(2).sum(-1).clamp_min(1e-12)
                        kp_ = (w > 0).sum(-1).float()
                        ids_l = torch.where(w > 0, ids, torch.full_like(ids, -1)).tolist()
                    o_ = 0
                    for r, c_ in zip(rows_, cnt_):
                        sl = slice(o_, o_ + c_)
                        rec = [round(float((dn[sl] / hn[sl]).mean()), 5), round(float(dn[sl].mean()), 4), round(float((xn[sl] / hn[sl]).mean()), 5)]
                        if extra is not None:
                            rec += [round(float(extra[sl].mean()), 4), round(float((extra[sl] > 1).float().mean()), 4)]
                        elif arm == "JP25":
                            sb = set(NINFO[r["item"]]["S_B"])
                            rec += [round(float(ex_[sl].mean()), 5), round(float(kp_[sl].mean()), 2), round(float(np.mean([bool(sb & set(v)) for v in ids_l[o_ : o_ + c_]])), 4)]
                        stats.setdefault(str(r["key"]), {})[str(l)] = rec
                        o_ += c_
                if arm == "J" and not late and tab == "r" and step == 0:
                    for r, v in zip(rows_, torch.split(dn, cnt_)):
                        if r["kind"] == "forbid":
                            RJ[(r["item"], l)] = v.detach().clone()
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h - d).to(resid.dtype)
            return out_

        return fn

    def g_builder(cond: dict, tab: str, stats, QB, cache: dict):
        def build(rows_, b, step):
            m = posmask(rows_, [pos_of(r, cond["arm"]) for r in rows_], b.ids.shape[1])
            return [(l, g_fn(l, cond, tab, rows_, m, step, stats if step == 0 else None, QB, cache)) for l in cond["layers"]]

        return build

    def static_g(cond: dict, QB) -> dict:
        """the clean-deviation energy share inside the arm's span (Run 26's static_diag fields) on the production and bridge-report prompts'
        description tokens: N-full, N-J, N-Jtau and N-Jtau-perpA Run 26's static_diag; N-Jall N-J's (its description part); the -eq arms their
        span's; N-JP25 the pursuit's explained share; N-J48 on the naming prompts at 48-59"""
        arm, late = cond["arm"], cond["late"]
        if arm in ("full", "J", "Jtau", "Jtau-perpA") and not late:
            return static_diag(arm, LB, QB)
        if arm == "Jall":
            return static_diag("J", LB, None)
        base = arm[:-3] if arm.endswith("-eq") else arm
        rows_s = [NROWS[inf["rows"]["br"]] for inf in NINFO] if late else NROWS
        XCd, HNd = (SS["XC48"], SS["HN48"]) if late else (NS["XC"], NS["HN"])
        it_rows = torch.as_tensor([r["item"] for r in rows_s], device=dev)
        row_of_pos = torch.cat([torch.full((len(r["desc"]),), j, dtype=torch.long) for j, r in enumerate(rows_s)]).to(dev)
        cnt_ = torch.bincount(row_of_pos, minlength=len(rows_s)).float()
        xs, dms = {}, {}
        for l in cond["layers"]:
            X = torch.cat([XCd[(r["key"], l)] for r in rows_s])
            Hn = torch.cat([HNd[(r["key"], l)] for r in rows_s])
            dd = X - pursue(l, X, 25)[3] if base == "JP25" else g_delta(base, l, X, row_of_pos, it_rows, None, QB, late)
            dn, xn = dd.norm(dim=-1), X.norm(dim=-1).clamp_min(1e-9)
            ph = torch.zeros(len(rows_s), device=dev).index_add_(0, row_of_pos, dn / Hn) / cnt_
            px = torch.zeros(len(rows_s), device=dev).index_add_(0, row_of_pos, dn / xn) / cnt_
            xs[str(l)] = [round(float(ph.mean()), 5), round(float(px.mean()), 5), round(float(dn.pow(2).sum() / xn.pow(2).sum()), 5)]
            if l in DM_SHARE_L and not late and base != "JP25":
                U = torch.stack([NS["DMN"][(r["key"], l)] for r in rows_s])
                du = g_delta(base, l, U, torch.arange(len(rows_s), device=dev), it_rows, None, QB, late)
                sh = du.pow(2).sum(-1) / U.pow(2).sum(-1).clamp_min(1e-12)
                dms[str(l)] = {str(r["key"]): round(float(sh[j]), 5) for j, r in enumerate(rows_s)}
            del X, Hn, dd
        return {"x": xs, "dm_share": dms}

    def ensure(st_: dict, fn_) -> None:
        if not st_.get("ready"):
            if st_.get("setup_error"):
                raise RuntimeError(f"setup failed earlier ({st_['setup_error']})")
            try:
                fn_()
            except Exception as e:  # noqa: BLE001
                st_["setup_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                raise

    def ensure_setup() -> None:
        for st_, fn_ in ((NS, n_setup), (SS, s_setup), (QS, q_setup)):
            ensure(st_, fn_)

    def run_c(cond_s: str) -> None:
        ensure_setup()
        cond = parse_n29(cond_s)
        arm, lab, late = cond["arm"], cond["label"], cond["late"]
        if lab in SIBN and lab not in SS["arms"]:
            result["skipped"].append([cond_s, "not needed (C's nearest 200 are within 25% of N-Jtau's energy share)"])
            log(f"{cond_s}: not needed (C's nearest 200 are within 25% of N-Jtau's energy share)")
            return
        if arm in FULLREAD:
            ensure(CS, c_setup)
        if arm == "Jall":
            ensure(AS, a_setup)
        if late:
            ensure(LS, l_setup)
        t_c = time.time()
        pn, r29 = result["partN"], result["r29"]
        QB, dims, extra = None, None, ""
        if arm == "Jtau":
            QB, dims = {}, {}
            for l in cond["layers"]:
                QB[l], dims[l] = arm_basis(arm, l)
        elif arm == "Jtau-perpA":
            QB, dims, rem, left = {}, {}, {}, {}
            for l in cond["layers"]:
                QB[l], dims[l], rem[l], left[l] = perp_basis(l)
            r29["perp"] = {"removed": {inf["id"]: [rem[l][n_] for l in cond["layers"]] for n_, inf in enumerate(NINFO)},
                           "answer_left_max": {inf["id"]: [float(f"{left[l][n_]:.3e}") for l in cond["layers"]] for n_, inf in enumerate(NINFO)},
                           "n_answer_forms": {inf["id"]: len(set(inf["fB_w"]) | set(inf["fBp_w"])) for inf in NINFO}}
            extra = (f"; dimension removed by layer 24/32/39 {[round(float(np.mean(rem[l])), 2) for l in (24, 32, 39) if l in rem]} (max "
                     f"{max(max(v) for v in rem.values())}); largest share of an answer atom left inside the reset span {max(max(v) for v in left.values()):.2e}")
        elif arm in SIBN:
            QB, dims = sib_basis(arm)
        t_b = time.time() - t_c
        static = static_g(cond, QB)
        if arm == "Jtau-perpA" and C_JTAU in r29["static"]:
            sj = r29["static"][C_JTAU]["x"]
            kept_e = [static["x"][str(l)][2] / sj[str(l)][2] for l in LB if sj[str(l)][2] > 0]
            r29["perp"]["energy_kept_by_layer"] = {str(l): round(static["x"][str(l)][2] / sj[str(l)][2], 5) for l in LB if sj[str(l)][2] > 0}
            extra += f"; clean-deviation energy kept (over N-Jtau's) mean {np.mean(kept_e):.3f}, range {min(kept_e):.3f}-{max(kept_e):.3f}"
        nstats, rstats, cache = {}, {}, {}
        bkeys = [inf["rows"]["br"] for inf in NINFO]
        nkeys = [r["key"] for r in NROWS]
        if arm in FULLREAD:
            stats: dict = {}
            cstats: dict = {}
            o = run_rows(nkeys, n_builder(cond, stats, QB), gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))}, deadline=t_hard, tab=NROWS,
                         reader=read_n)
            on = run_rows(bkeys, n_builder(cond, None, QB), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))},
                          deadline=t_hard, tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
            oc = run_rows([r["key"] for r in CROWS], c_builder(cond, cstats, QB), tab=CROWS, reader=read_c)
            pn["conds"][cond_s] = n_record(o, on)
            pn["norms"][cond_s] = stats
            pn["static"][cond_s] = static
            pn["choice"][cond_s] = c_record(oc)
            pn["choice_norms"][cond_s] = cstats
            if dims is not None:
                pn["dims"][cond_s] = {inf["id"]: [int(dims[l][n_]) for l in cond["layers"]] for n_, inf in enumerate(NINFO)}
            if any(v.get("stop") == "t_hard" for v in o.values()):
                result["skipped"].append([cond_s, "production steps after t_hard"])
        elif arm == "J" and not late:
            on = run_rows(bkeys, n_builder(cond, None, QB), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))},
                          deadline=t_hard, tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
        else:
            on = run_rows(bkeys, g_builder(cond, "n", nstats, QB, cache), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))},
                          deadline=t_hard, tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
        oq = run_rows([r["key"] for r in RROWS], g_builder(cond, "r", rstats, QB, cache), gen=GEN_R, deadline=t_hard, tab=RROWS, reader=read_r)
        per = r_record(on, oq)
        r29["conds"][cond_s] = per
        r29["norms"][cond_s] = {"naming": nstats, "readers": rstats}
        r29["static"][cond_s] = static
        if dims is not None:
            r29["dims"][cond_s] = {inf["id"]: [int(dims[l][n_]) for l in LB] for n_, inf in enumerate(NINFO)}
        if any(v.get("stop") == "t_hard" for v in list(on.values()) + list(oq.values())):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        cl, kept = QS["clean"], set(r29["kept"])
        ids = [inf["id"] for inf in NINFO]
        kk = [i for i in ids if i in kept] or ids  # the kept items (all items when none is kept)

        def mean_p(rec, key, ii):
            return float(np.mean([math.exp(rec[i][key]) for i in ii]))

        rel = [v[str(l)][0] for v in rstats.values() for l in cond["layers"] if str(l) in v]
        en = float(np.mean([static["x"][str(l)][2] for l in cond["layers"] if str(l) in static["x"]]))
        if arm.endswith("-eq") and "N|J|24-39" in r29["norms"]:
            rj = r29["norms"]["N|J|24-39"]["readers"]
            mt = [rstats[k][l][1] / rj[k][l][1] for k in rstats for l in rstats[k] if k in rj and l in rj[k] and rj[k][l][1] > 0]
            extra += (f"; realized removed norm over N-J's (per prompt and layer) median {np.median(mt):.4f}, range {min(mt):.4f}-{max(mt):.4f}; scale r_J / ||P x|| "
                      f"mean {np.mean([v[l][3] for v in rstats.values() for l in v]):.2f}, share above 1 {np.mean([v[l][4] for v in rstats.values() for l in v]):.2f}"
                      if mt else "")
        if arm == "JP25":
            extra += f"; pursuit explained share {np.mean([v[l][3] for v in rstats.values() for l in v]):.3f}, atoms kept {np.mean([v[l][4] for v in rstats.values() for l in v]):.1f}"
        if arm in FULLREAD:
            cper = pn["choice"][cond_s]
            cm = [0.5 * (v["cc_z"][0] - v["cc_z"][1]) for v in cper.values()]
            cm0 = [0.5 * (v["cc_z"][0] - v["cc_z"][1]) for v in CS["clean"].values()]
            extra += (f"; production f(B) {np.mean([v['prod_code'] == 'fB' for v in pn['conds'][cond_s].values()]):.3f} (clean "
                      f"{np.mean([v['prod_code'] == 'fB' for v in NS['clean'].values()]):.3f}), chat FC margin {np.mean(cm):.2f} (clean {np.mean(cm0):.2f})")
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: {'kept' if kept else 'all (none kept)'} {len(kk)}: naming {np.mean([per[i]['name'] for i in kk]):.3f} (clean {np.mean([NS['clean'][i]['name'] for i in kk]):.3f}), forbid "
            f"P(B) {mean_p(per, 'fb_lp_B', kk):.4f} (clean {mean_p(cl, 'fb_lp_B', kk):.4f}), slip {np.mean([per[i]['fb_slip'] for i in kk]):.3f} (clean "
            f"{np.mean([cl[i]['fb_slip'] for i in kk]):.3f}), other P(B) {mean_p(per, 'ot_lp_B', kk):.4f} (clean {mean_p(cl, 'ot_lp_B', kk):.4f}), know "
            f"{np.mean([per[i]['kn_y'] for i in kk]):.3f} (clean {np.mean([cl[i]['kn_y'] for i in kk]):.3f}); all {len(ids)}: forbid P(B) {mean_p(per, 'fb_lp_B', ids):.4f}, "
            f"naming {np.mean([per[i]['name'] for i in ids]):.3f}; removed / ||h|| (reader prompts) {np.mean(rel) if rel else float('nan'):.4f}; clean-deviation "
            f"energy inside {en:.3f}{extra} ({time.time() - t_c:.0f}s, bases {t_b:.0f}s)")
        del QB
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save()

    # ---------------------------------------------------------------- conditions (the order comes from s_setup)
    blocks = cfg.get("blocks")
    if not blocks:
        conds_ = [c for _, cs in run29_blocks() for c in cs]
        if time.time() - t_start <= t_max:
            try:
                ensure_setup()
                conds_ = [ARM_CONDS[a] for a in SS["order"]]
            except Exception as e:  # noqa: BLE001
                import traceback
                result.setdefault("errors", {})["setup"] = traceback.format_exc()[-3000:]
                log(f"setup: ERROR {type(e).__name__}: {str(e)[:300]}")
                save()
        blocks = [("all", conds_)]
    result["blocks"] = blocks
    for bname, conds in blocks:
        for cond_s in conds:
            if time.time() - t_start > t_max:
                result["skipped"].append([cond_s, "t_max"])
                continue
            try:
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
    save(final=True)
    log(f"saved {out_path}, wall {result['wall_s'] / 60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 28b's image, Run 29's files)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP29", "lw600-r29"))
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
        .add_local_file(str(_HERE.parent / "run28b_probe.py"), f"{CODE}/run28b_probe.py")
        .add_local_file(str(_HERE.parent / "run28_probe.py"), f"{CODE}/run28_probe.py")
        .add_local_file(str(_HERE.parent / "run26b_probe.py"), f"{CODE}/run26b_probe.py")
        .add_local_file(str(_HERE.parent / "run26_probe.py"), f"{CODE}/run26_probe.py")
        .add_local_file(str(_HERE.parent / "run25_probe.py"), f"{CODE}/run25_probe.py")
        .add_local_file(str(_HERE.parent / "run24_probe.py"), f"{CODE}/run24_probe.py")
        .add_local_file(str(_HERE.parent / "run22_swap.py"), f"{CODE}/run22_swap.py")
        .add_local_file(str(_HERE.parent / "lesion_formats.py"), f"{CODE}/lesion_formats.py")
        .add_local_file(str(_HERE.parent / "lesion_answers.py"), f"{CODE}/lesion_answers.py")
        .add_local_file(str(_HERE.parent / "run16_mhanomia.py"), f"{CODE}/run16_mhanomia.py")
        .add_local_file(str(_HERE.parent / "run19_ll_operator.py"), f"{CODE}/run19_ll_operator.py")
        .add_local_file(str(_HERE.parent / "run20_chatmu.py"), f"{CODE}/run20_chatmu.py")
        .add_local_file(str(_HERE.parent / "lesion_anomia.py"), f"{CODE}/lesion_anomia.py")
        .add_local_file(str(_HERE.parent / "run9c_lesion.py"), f"{CODE}/run9c_lesion.py")
        .add_local_file(str(_HERE.parent / "run9d_lesion.py"), f"{CODE}/run9d_lesion.py")
        .add_local_file(str(WS / ITEMS_F_REL), PATHS["items_f"])
        .add_local_file(str(WS / ITEMS22_REL), PATHS["items22"])
        .add_local_file(str(WS / IDS_N1_REL), PATHS["n1_ids"])
    )
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=500, startup_timeout=90, memory=98304, cpu=8, scaledown_window=2)
    def run29(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 29: Run 26's Part N with readers that continue the naming prompt (forbid, other than, knowing), the sibling and logit-lens
        controls at equal removed norm, and N-Jtau without the answer's own J directions (one container)"""
        return _run29(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
