"""lw600 Run 28b: is the J neighbourhood privileged, or would any subspace near the entity do? Qwen3.6-27B, Gurnee et al.'s J-lens
(neuronpedia qwen-n1000). One container: app lw600-r28b, function run28b.

Why. Runs 26 and 26b: at the description (layers 24-39), resetting the middle entity B's ~200 nearest J directions toward the category mean
(N-Jtau) costs about half of the whole reset's effect (production 0.38 vs 0.74; naming and the chat choice's margin similar), while 200
unrelated J atoms that remove nearly as much of the deviation's energy (0.109 vs 0.128) cost almost nothing. Unrelated J atoms control for
being J directions, not for closeness to the entity: any subspace chosen near the entity may carry it. Run 28b compares the J neighbourhood with
J-agnostic subspaces near the entity, matched on how much of the clean deviation they hold.

Setup, edits, readers: Run 26b's code is copied here line for line (run28b_test.py compares it with run26b_probe.py by AST), Run 26's and
Run 26b's constants and pure helpers are imported, and no earlier file is modified. 58 items (39 plain cloze, 19 chat river), category means,
S_B, the J neighbour sets, the description tokens, every decoding step; layers 24-39 only. Every arm is the projection reset
h <- h - P_S (h - mu_cat) at the description tokens, S the arm's span for that item (for N-PCA also for that layer and prompt type).
Arms:
  full       h <- mu (anchor: Run 26b's records must reproduce)
  Jtau       Run 26's N-Jtau (anchor)
  LLnn200    the logit-lens neighbourhood: S_B's tokens first (as in Jtau), then the valid tokens whose logit-lens directions (unembedding rows
             times the final-norm gain, unit: run19_ll_operator.ll_atoms, the logit-lens directions of Runs 22-25) are nearest by cosine to tB's,
             leaving out the J sets' left-out forms (B''s and the category pool's other bridges'), 200 tokens in all; S = the span of their
             logit-lens directions (the same at every layer)
  EMBnn200   the same with the input-embedding matrix (rows of get_input_embeddings(), cosine with tB's row; S = the span of the rows)
  PCA200     leave-one-entity-out principal directions: at each layer and prompt type (the production prompt, the bridge report, Run 22's chat
             FC), the clean deviations h - mu_cat at the description tokens of the other items, centred on their mean, their top 200 principal
             directions. Every item with B's bridge is left out of B's fit with it (7 bridges recur among the 58 items, two descriptions
             verbatim), so no deviation of B itself enters it. The chat FC's description precedes its options, so its description tokens are
             the same in both option orders; the fit uses order 0's and serves both (the identity is checked and logged).
  LLnn-em, EMBnn-em, PCA-em  the energy-matched variants. A comparator whose pooled clean-deviation energy share (Run 26's static_diag
             measure: sum ||P x||^2 / sum ||x||^2 over the production and bridge-report prompts' description tokens, x = h_clean - mu_cat, mean
             over layers 24-39) differs from N-Jtau's by more than 25% (relative) gets a variant whose size k (list length: S_B, then by
             nearness; or the number of principal directions, the same at every layer and prompt type) is chosen on the clean pass, before any
             reset is scored: the k of the full integer grid (1 to 4096 tokens, 1 to 340 directions) whose share is nearest N-Jtau's; matched
             when within 10%. The chosen k, the share and the share curve are logged.
Order: the anchors, then the energy-matched comparators (the -em variant where one exists, the 200 arm otherwise), then the other 200 arms.
Readers: Run 26's production of f(B) and bridge naming (the production pass also runs the bridge-report prompts, as Run 26b's); the forced
choice as Run 22's chat FC on all 58 items. The anchors run Run 26b's whole choice table (so their records reproduce Run 26b's), the
comparators its chat FC prompts only (Run 28's cc_record). Logged per arm: the removed norm per prompt and layer (Run 26b's), the clean-deviation
energy share inside the span by layer (static_diag's fields), the same on the chat FC prompts, the N-DM direction's share at 24, 32, 39, the
span's rank per item, and for the comparators the share of N-Jtau's span inside theirs at 24, 32, 39; for N-LLnn and N-EMBnn the overlap of
their 200 tokens with N-Jtau's set, the items whose list holds a whole-word form of f(B), and for N-LLnn the overlap with the neighbourhood
taken on plain unembedding rows. A condition is not started after cfg t_max (container time, model load included) and a started one stops its
generation after t_hard. Results under /lw600/run28b/<model>/<stage><tag>/results.json on the volume paperA-results. Analysis:
run28b_analyze.py (pre-registered).
"""
from __future__ import annotations

import importlib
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
CODE = "/root/lw600_code"


def _imp(name: str):
    """an earlier lw600 module, imported with Modal hidden (Run 25's pattern): run26_probe and run26b_probe for their constants and helpers"""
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
# Run 28b
BAND = "24-39"
LB = N_BANDS[BAND]
ARMS_28B = ["full", "Jtau", "LLnn-em", "EMBnn-em", "PCA-em", "LLnn200", "EMBnn200", "PCA200"]  # every arm; m_setup sets the run order
FAMS = {"LLnn": "ll", "EMBnn": "emb", "PCA": "pca"}
K_CMP = 200  # tokens (N-LLnn200, N-EMBnn200) or principal directions (N-PCA200)
K_MAX_TOK = 4096  # the token grid of the energy-matched variants: 1..K_MAX_TOK tokens
K_MAX_PCA = 340  # the principal-direction grid: 1..K_MAX_PCA (each fit has about 345 nonzero directions)
EM_TRIGGER = 0.25  # an energy-matched variant is added when the 200 arm's share differs from N-Jtau's by more than this (relative)
EM_TOL = 0.10  # matched when the chosen k's share is within this of N-Jtau's (relative)
PCA_TYPES = ("prod", "br", "fc")
PCA_TOL = 1e-10  # principal directions kept while lam > PCA_TOL * lam_max (float64)
QR_TOL = EIG_TOL ** 0.5  # a unit row is dropped from a nested basis when its component orthogonal to the earlier rows is at most this
EIGH_WORKERS = 8
PROJ_CHUNK = 256
GRID_LOG = (1, 2, 4, 8, 16, 25, 50, 100, 150, 200, 300, 340, 400, 600, 800, 1000, 1500, 2000, 3000, 4096)


def run28b_blocks() -> list:
    """every arm in its default order (used when the setup cannot run; otherwise m_setup's order replaces it)"""
    return [(BAND, [f"N|{a}|{BAND}" for a in ARMS_28B])]


def arm_spec_28b(arm: str) -> dict:
    """comparators (kind cmp: family ll, emb or pca; k "cmp" for the 200 arm, "em" for the energy-matched one); the anchors keep Run 26's specs"""
    for f_, fam in FAMS.items():
        if arm == f"{f_}200":
            return {"kind": "cmp", "fam": fam, "k": "cmp"}
        if arm == f"{f_}-em":
            return {"kind": "cmp", "fam": fam, "k": "em"}
    return P26B.arm_spec_b(arm)


def parse_n28b(name: str) -> dict:
    _, a, b = name.split("|")
    return {"arm": a, "band": b, "layers": N_BANDS[b], "name": name, "spec": arm_spec_28b(a)}


def run_order(need_em: dict) -> list:
    """the anchors, then the energy-matched comparators (the -em variant where one is needed, the 200 arm otherwise), then the other 200 arms"""
    return (["full", "Jtau"] + [f"{f_}-em" if need_em[f_] else f"{f_}200" for f_ in FAMS] + [f"{f_}200" for f_ in FAMS if need_em[f_]])


def choose_k(curve, target: float, tol: float = EM_TOL):
    """the k (1-based) of the grid curve [K] (pooled share at list length or number of directions k) nearest the target (the smallest such k),
    its share and whether it is within tol of the target (relative)"""
    import numpy as np

    c = np.asarray(curve, dtype=float)
    j = int(np.argmin(np.abs(c - target)))
    return j + 1, float(c[j]), bool(abs(c[j] - target) <= tol * target)


def needs_em(share: float, target: float, trigger: float = EM_TRIGGER) -> bool:
    return bool(abs(share - target) > trigger * target)


# ------------------------------------------------------------------------------------------------------------ pure tensor helpers
def nested_basis(A, tol: float = QR_TOL, tries: int = 4):
    """orthonormal rows Q [r, D] with span(Q[:j]) = the span of the first j kept rows of A [m, D] (unit rows in priority order), for every j:
    Householder QR of A^T in float64. A row whose component orthogonal to the earlier rows is at most tol is dropped (it adds nothing to the
    span), as is every row past D. Returns Q (float64, on A's device) and kept [r] (long: the kept rows' positions in A, ascending)"""
    import torch

    m, D_ = A.shape
    kept = torch.arange(m, device=A.device)
    for _ in range(tries):
        Q, R = torch.linalg.qr(A[kept].double().T, mode="reduced")
        r = min(int(kept.shape[0]), D_)
        bad = torch.nonzero(R.diagonal().abs()[:r] <= tol, as_tuple=False)[:, 0]
        if bad.numel() == 0:
            return Q[:, :r].T.contiguous(), kept[:r]
        keep = torch.ones(kept.shape[0], dtype=torch.bool, device=A.device)
        keep[bad] = False
        kept = kept[keep]
    raise RuntimeError("nested_basis: rank detection did not settle")


def loo_gram(X, item_of_row, group_of_item):
    """leave-one-group-out PCA, step 1: for item b the rows of every item in b's group (the items with b's bridge) are left out and the rest are
    centred on their mean m_b. X [N, D] float64, item_of_row [N] long, group_of_item [n_items] long. Returns the masked centred Gram matrices
    Gc [n_items, N, N] (zero rows and columns at the left-out rows), the means M [n_items, D] and keep [n_items, N] (bool)"""
    keep = group_of_item[item_of_row][None, :] != group_of_item[:, None]
    kf = keep.to(X.dtype)
    M = (kf @ X) / kf.sum(-1, keepdim=True).clamp_min(1)
    G = X @ X.T
    XM = M @ X.T  # [n_items, N]: m_b . x_i
    MM = (M * M).sum(-1)
    Gc = G[None] - XM[:, :, None] - XM[:, None, :] + MM[:, None, None]
    return Gc * (kf[:, :, None] * kf[:, None, :]), M, keep


def loo_dirs(lam, W, keep, k: int, tol: float = PCA_TOL):
    """leave-one-group-out PCA, step 2, from torch.linalg.eigh(Gc) (ascending): WT [n_items, N, k] = W / sqrt(lam) for the top k eigenpairs with
    lam > tol * lam_max (zero columns otherwise and past N), zero rows at the left-out rows, and the ranks [n_items]. Item b's principal
    directions are V_b = WT_b^T (X - 1 m_b^T), orthonormal rows; V_b y = WT_b^T (X y - (m_b . y) 1)"""
    import torch

    n, N = int(W.shape[0]), int(W.shape[1])
    kk = min(k, N)
    lt = lam.flip(-1)[:, :kk]
    Wt = W.flip(-1)[:, :, :kk]
    ok = lt > tol * lt[:, :1].clamp_min(0)
    ok &= lt > 0
    WT = torch.zeros(n, N, k, dtype=W.dtype, device=W.device)
    WT[:, :, :kk] = Wt / lt.clamp_min(1e-300).sqrt()[:, None, :] * ok[:, None, :].to(W.dtype) * keep[:, :, None].to(W.dtype)
    return WT, ok.sum(-1)


def pca_coef(X, M, WT, items, Y, k=None, chunk: int = PROJ_CHUNK):
    """the coordinates V_b y of queries Y [n, D] on their items' principal directions (items [n]): [n, k]"""
    import torch

    k = WT.shape[2] if k is None else k
    out = torch.empty(Y.shape[0], k, dtype=Y.dtype, device=Y.device)
    for s in range(0, Y.shape[0], chunk):
        y, it = Y[s : s + chunk], items[s : s + chunk]
        z = y @ X.T - (y * M[it]).sum(-1, keepdim=True)
        out[s : s + chunk] = torch.einsum("cn,cnk->ck", z, WT[it, :, :k])
    return out


def pca_proj(X, M, WT, items, Y, k: int, chunk: int = PROJ_CHUNK):
    """P y on the top-k principal directions of each query's item, in the sample space: c = V_b y, P y = X^T (WT_b c) - m_b sum(WT_b c)"""
    import torch

    out = torch.empty_like(Y)
    for s in range(0, Y.shape[0], chunk):
        y, it = Y[s : s + chunk], items[s : s + chunk]
        Wb, Mb = WT[it, :, :k], M[it]
        z = y @ X.T - (y * Mb).sum(-1, keepdim=True)
        u = torch.einsum("ck,cnk->cn", torch.einsum("cn,cnk->ck", z, Wb), Wb)
        out[s : s + chunk] = u @ X - u.sum(-1, keepdim=True) * Mb
    return out


def eigh_pool(mats: list, workers: int = EIGH_WORKERS) -> list:
    """torch.linalg.eigh of each float64 CPU batch in mats, in a pool of threads with one intra-op thread each"""
    import torch
    from concurrent.futures import ThreadPoolExecutor

    nt = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(torch.linalg.eigh, mats))
    finally:
        torch.set_num_threads(nt)


# ------------------------------------------------------------------------------------------------------------ the run
def _run28b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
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
    t_max = float(cfg.get("t_max", 330))
    t_hard = float(cfg.get("t_hard", t_max + 30))
    out_dir = Path(PATHS["results"]) / "lw600" / "run28b" / model_key / f"{stage}{tag}"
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
    if any(l not in lens_layers for l in N_L):
        raise RuntimeError(f"lens has no Jacobian at layers {[l for l in N_L if l not in lens_layers]}")
    ops = LensOps(lm, lens, cache_layers=len(N_L) + 2)
    dev, D = lm.device, lm.d_model
    tok = lm.tok
    pad_id = int(tok.pad_token_id)
    eos = {int(tok.eos_token_id), int(T.eot_token_id(lm))}
    valid = ops.valid
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    k_cmp = int(cfg.get("k_cmp", K_CMP))
    k_max_tok = int(cfg.get("k_max_tok", K_MAX_TOK))
    k_max_pca = int(cfg.get("k_max_pca", K_MAX_PCA))

    result = {"lw600": "run28b_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "blocks": None, "arms": ARMS_28B, "fams": FAMS,
              "k_cmp": k_cmp, "k_max_tok": k_max_tok, "k_max_pca": k_max_pca, "em_trigger": EM_TRIGGER, "em_tol": EM_TOL, "pca_types": list(PCA_TYPES),
              "pca_tol": PCA_TOL, "qr_tol": QR_TOL, "nn_ks": list(NN_KS), "tau": TAU, "tau_cap": TAU_CAP, "eig_tol": EIG_TOL, "r26_seed": R26_SEED,
              "templates": {"REC_Q": REC_Q, "CH_RAW": CH_RAW}, "readers": ["prod", "naming", "choice_chat"], "seconds": {}, "skipped": [], "log": log_lines,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    BULK: dict = {}  # neighbour ids and the comparators' token lists: written to their own files, merged into the final save and the return value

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

    # ---------------------------------------------------------------- Run 28b: J-agnostic comparators near the entity
    MS: dict = {"arms": {}, "sets": {}, "Q": {}, "kept": {}, "curve": {}, "nk": {}, "pca_rank": {}}
    PX: dict = {}  # (prompt type, layer) -> X [N, D] float32: the clean deviations of that type's description tokens, all items
    PM: dict = {}  # (prompt type, layer) -> M [n_items, D]: each item's leave-one-entity-out mean
    PW: dict = {}  # (prompt type, layer) -> WT [n_items, N, k_max_pca] (loo_dirs)
    EMB = lm.hf.get_input_embeddings().weight

    def unit_rows(fam: str, ids_):
        """unit rows of token ids [n]: logit-lens directions (ll: run19_ll_operator.ll_atoms), input-embedding rows (emb), plain unembedding rows
        (plain, descriptive)"""
        if fam == "ll":
            return LLOP.ll_atoms(ops, ids_[:, None])[:, 0].float()
        A = (EMB[ids_] if fam == "emb" else ops.W[ids_]).float()
        return A / A.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def cos_table(fam: str):
        """cosine of every token's unit row with each item's tB row: [n_items, V] (-inf past the matrix's rows)"""
        Vn = min(int(ops.V), int(EMB.shape[0])) if fam == "emb" else int(ops.V)
        U = unit_rows(fam, torch.as_tensor([inf["tB"] for inf in NINFO], device=dev))
        C = torch.full((len(NINFO), int(ops.V)), float("-inf"), dtype=torch.float32, device=dev)
        for s in range(0, Vn, NB_CHUNK):
            C[:, s : min(s + NB_CHUNK, Vn)] = U @ unit_rows(fam, torch.arange(s, min(s + NB_CHUNK, Vn), device=dev)).T
        sc_ = C[torch.arange(len(NINFO), device=dev), torch.as_tensor([inf["tB"] for inf in NINFO], device=dev)]
        if float((sc_ - 1).abs().max()) > 1e-3:
            raise RuntimeError(f"{fam}: self cosine check failed ({float((sc_ - 1).abs().max())})")
        return C, Vn

    def ok_mask(n_: int, Vn: int):
        m_ = valid.clone()
        if NINFO[n_]["left_out"]:
            m_[torch.as_tensor(NINFO[n_]["left_out"], device=dev)] = False
        m_[Vn:] = False
        return m_

    def tok_sets(fam: str) -> dict:
        """each item's list for N-LLnn or N-EMBnn: S_B, then the valid tokens outside S_B and the left-out forms by descending cosine with tB's
        unit row (pick_neighbours, Run 26's), k_max_tok tokens in all; descriptive overlaps"""
        C, Vn = cos_table(fam)
        sets, d_ = [], {"V_rows": Vn}
        for n_, inf in enumerate(NINFO):
            nn_ = pick_neighbours(C[n_], C[n_], ok_mask(n_, Vn), inf["S_B"], ks=(k_max_tok - len(inf["S_B"]),), tau=float("inf"), cap=0)["nn"]
            sets.append(list(inf["S_B"]) + nn_)
        del C
        MS["sets"][fam] = sets
        if fam == "ll":
            Cp, Vp = cos_table("plain")
            ov = []
            for n_, inf in enumerate(NINFO):
                m_ = k_cmp - len(inf["S_B"])
                pl = pick_neighbours(Cp[n_], Cp[n_], ok_mask(n_, Vp), inf["S_B"], ks=(m_,), tau=float("inf"), cap=0)["nn"]
                ov.append(len(set(pl) & set(sets[n_][len(inf["S_B"]) : k_cmp])) / max(1, m_))
            del Cp
            d_["overlap_with_plain_unembedding_nn"] = float(np.mean(ov))
        d_["share_in_Jtau_set"] = {str(l): float(np.mean([len(set(s[len(inf["S_B"]) : k_cmp]) & set(NS["NB"][(n_, l)]["tau"])) / max(1, k_cmp - len(inf["S_B"]))
                                                          for n_, (s, inf) in enumerate(zip(sets, NINFO))])) for l in EX_L}
        d_["items_fB_in_200"] = [inf["id"] for s, inf in zip(sets, NINFO) if set(s[:k_cmp]) & set(inf["fB_w"])]
        d_["items_fBp_in_200"] = [inf["id"] for s, inf in zip(sets, NINFO) if set(s[:k_cmp]) & set(inf["fBp_w"])]
        d_["examples"] = {inf["id"]: [tok.decode([t]) for t in s[:30]] for s, inf in zip(sets, NINFO) if inf["id"] in EX_IDS}
        return d_

    def tok_bases(fam: str) -> None:
        """each list's nested orthonormal basis (nested_basis on its unit rows in list order; kept on the CPU) and the cumulative clean-deviation
        energy at every list length k = 1..k_max_tok on the production and bridge-report prompts' description tokens, layers 24-39 (the grid)"""
        EC = torch.zeros(len(LB), k_max_tok, dtype=torch.float64)
        ks = torch.arange(1, k_max_tok + 1, device=dev)
        Qs, kept_l, dropped = [], [], []
        for n_, inf in enumerate(NINFO):
            ids_ = torch.as_tensor(MS["sets"][fam][n_][:k_max_tok], device=dev)
            Q, kept = nested_basis(unit_rows(fam, ids_), QR_TOL)
            rows_n = [r for r in NROWS if r["item"] == n_]
            npos = sum(len(r["desc"]) for r in rows_n)
            Xn = torch.cat([NS["XC"][(r["key"], l)] for l in LB for r in rows_n]).double()
            e = (Xn @ Q.T).pow(2).reshape(len(LB), npos, -1).sum(1).cumsum(-1)
            nk = torch.searchsorted(kept, ks)
            EC += torch.where(nk[None, :] > 0, e[:, (nk - 1).clamp_min(0)], torch.zeros((), dtype=e.dtype, device=dev)).cpu()
            Qs.append(Q.float().cpu())
            kept_l.append(kept.cpu())
            dropped.append(int(ids_.shape[0]) - int(Q.shape[0]))
            del Q, Xn, e
        MS["Q"][fam], MS["kept"][fam] = Qs, kept_l
        MS["curve"][fam] = (EC / MS["X2"][:, None]).mean(0).numpy()
        MS.setdefault("dropped", {})[fam] = dropped

    def fc_capture() -> None:
        """the clean residual at the description tokens of Run 22's chat FC prompts (both option orders), layers 24-39, minus c_setup's category
        means; the two orders' deviations are compared (the description precedes the options)"""
        fr = sorted({inf["crows"][k] for inf in NINFO for k in ("cc0", "cc1")})
        XCF = {}
        for g_ in groups(fr, tab=CROWS):
            rr = [CROWS[k] for k in g_]
            bb = batch_of([r["ids"] for r in rr])
            P_ = max(len(r["desc"]) for r in rr)
            cp = torch.as_tensor([list(r["desc"]) + [r["desc"][-1]] * (P_ - len(r["desc"])) for r in rr], dtype=torch.long)
            ro = lm.run(bb, capture=LB, capture_pos=cp.to(dev))
            for l in LB:
                hcap = ro.acts[l].float()
                for j, r in enumerate(rr):
                    XCF[(r["key"], l)] = hcap[j, : len(r["desc"])] - CS["MU"][(r["key"], l)]
            del bb, ro
        MS["XCF"], MS["fc_rows"] = XCF, fr
        rel = [float((XCF[(inf["crows"]["cc0"], l)] - XCF[(inf["crows"]["cc1"], l)]).norm() / XCF[(inf["crows"]["cc0"], l)].norm().clamp_min(1e-9))
               for inf in NINFO for l in LB]
        MS["fc_order_rel_diff"] = max(rel) if rel else 0.0

    def pca_fit() -> None:
        """leave-one-entity-out PCA at each layer 24-39 and prompt type (loo_gram; eigh on the CPU in a pool of threads, on the GPU if that fails;
        loo_dirs), stored on the GPU; the grid of its cumulative energy on the production and bridge-report prompts"""
        gmap: dict = {}
        gid = torch.as_tensor([gmap.setdefault(inf["bridge"], len(gmap)) for inf in NINFO], device=dev)
        src = {"prod": ([r for r in NROWS if r["kind"] == "prod"], NS["XC"]), "br": ([r for r in NROWS if r["kind"] == "br"], NS["XC"]),
               "fc": ([CROWS[inf["crows"]["cc0"]] for inf in NINFO], MS["XCF"])}
        EC = torch.zeros(len(LB), k_max_pca, dtype=torch.float64)
        t0 = time.time()
        jobs = []
        for t_, (rows_t, XS) in src.items():
            iot = torch.cat([torch.full((len(r["desc"]),), r["item"], dtype=torch.long) for r in rows_t]).to(dev)
            for l in LB:
                X = torch.cat([XS[(r["key"], l)] for r in rows_t]).double()
                Gc, M, keep = loo_gram(X, iot, gid)
                jobs.append([t_, l, X, iot, M, keep, Gc.cpu()])
                del Gc
        t1 = time.time()
        try:
            eig = eigh_pool([j[6] for j in jobs])
            how = f"CPU pool of {EIGH_WORKERS}"
        except Exception as e:  # noqa: BLE001
            log(f"PCA: the CPU eigh pool failed ({type(e).__name__}: {str(e)[:200]}); eigh on the GPU")
            eig = [tuple(x.cpu() for x in torch.linalg.eigh(j[6].to(dev))) for j in jobs]
            how = "GPU"
        t2 = time.time()
        for j, (lam, W) in zip(jobs, eig):
            t_, l, X, iot, M, keep = j[:6]
            WT, rk = loo_dirs(lam.to(dev), W.to(dev), keep, k_max_pca)
            PX[(t_, l)], PM[(t_, l)], PW[(t_, l)] = X.float(), M.float(), WT.float()
            MS["pca_rank"][(t_, l)] = [int(x) for x in rk.tolist()]
            if t_ in ("prod", "br"):
                EC[LB.index(l)] += pca_coef(X, M, WT, iot, X).pow(2).sum(0).cumsum(0).cpu()
            j[6] = None
            del WT
        del jobs, eig
        MS["curve"]["pca"] = (EC / MS["X2"][:, None]).mean(0).numpy()
        sizes = {}
        for inf in NINFO:
            sizes[inf["bridge"]] = sizes.get(inf["bridge"], 0) + 1
        MS["pca_info"] = {"groups": {b: [inf["id"] for inf in NINFO if inf["bridge"] == b] for b, c in sizes.items() if c > 1},
                          "eigh": how, "seconds": {"gram": t1 - t0, "eigh": t2 - t1, "dirs": time.time() - t2},
                          "n_rows": {t_: sum(len(r["desc"]) for r in src[t_][0]) for t_ in src},
                          "rank_min_mean": {t_: [min(min(MS["pca_rank"][(t_, l)]) for l in LB), float(np.mean([np.mean(MS["pca_rank"][(t_, l)]) for l in LB]))]
                                            for t_ in src}}

    def m_setup() -> None:
        """the comparators: token lists and nested bases, the chat FC clean deviations, the PCA fits, N-Jtau's clean-deviation energy share (the
        target), the energy-matched variants' k and the run order; all on the clean pass, before any reset is scored"""
        t0 = time.time()
        X2 = torch.zeros(len(LB), dtype=torch.float64)
        for li, l in enumerate(LB):
            X2[li] = sum(float(NS["XC"][(r["key"], l)].double().pow(2).sum()) for r in NROWS)
        MS["X2"] = X2
        info = {}
        for fam in ("ll", "emb"):
            info[fam] = tok_sets(fam)
            tok_bases(fam)
        t1 = time.time()
        fc_capture()
        pca_fit()
        t2 = time.time()
        # N-Jtau's pooled clean-deviation energy share (the target) and its share on the chat FC prompts
        QB = {l: arm_basis("Jtau", l)[0] for l in LB}
        stj = static_diag("Jtau", LB, QB)
        tgt = float(np.mean([stj["x"][str(l)][2] for l in LB]))
        if not np.isfinite(tgt) or tgt <= 0:
            raise RuntimeError(f"N-Jtau's clean-deviation energy share is {tgt}")
        fr = MS["fc_rows"]
        it_f = torch.as_tensor([CROWS[k]["item"] for k in fr], device=dev)
        rop_f = torch.cat([torch.full((len(CROWS[k]["desc"]),), j, dtype=torch.long) for j, k in enumerate(fr)]).to(dev)
        jfc = {}
        for l in LB:
            Xf = torch.cat([MS["XCF"][(k, l)] for k in fr])
            jfc[str(l)] = round(float(delta("Jtau", l, Xf, rop_f, it_f, QB).pow(2).sum() / Xf.pow(2).sum().clamp_min(1e-12)), 5)
        del QB
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # the energy-matched variants
        fams, need = {}, {}
        for f_, fam in FAMS.items():
            cur = MS["curve"][fam]
            kc = min(k_cmp, len(cur))
            s200 = float(cur[kc - 1])
            need[f_] = needs_em(s200, tgt)
            kem, sem, matched = choose_k(cur, tgt)
            MS["arms"][f"{f_}200"] = {"fam": fam, "k": kc}
            if need[f_]:
                MS["arms"][f"{f_}-em"] = {"fam": fam, "k": kem}
            fams[f_] = {"share_200": s200, "rel_diff_200": (s200 - tgt) / tgt, "need_em": need[f_], "k_em": kem if need[f_] else None,
                        "share_em": sem if need[f_] else None, "matched": matched if need[f_] else abs(s200 - tgt) <= EM_TRIGGER * tgt,
                        "curve": {str(k): round(float(cur[k - 1]), 5) for k in sorted(set(GRID_LOG) | {kc, kem}) if k <= len(cur)}}
        for arm, sp in MS["arms"].items():
            if sp["fam"] in ("ll", "emb"):
                MS["nk"][arm] = [int(torch.searchsorted(kp, torch.tensor(sp["k"]))) for kp in MS["kept"][sp["fam"]]]
        MS["order"] = run_order(need)
        # keep only what the arms use of the token lists and bases
        for fam in ("ll", "emb"):
            ku = max(sp["k"] for sp in MS["arms"].values() if sp["fam"] == fam)
            MS["Q"][fam] = [q[: int(torch.searchsorted(kp, torch.tensor(ku)))].clone() for q, kp in zip(MS["Q"][fam], MS["kept"][fam])]
            BULK.setdefault("cmp_sets", {})[fam] = {inf["id"]: MS["sets"][fam][n_][:ku] for n_, inf in enumerate(NINFO)}
            for arm, sp in MS["arms"].items():
                if sp["fam"] == fam:
                    info[fam][f"items_fB_in_{arm}"] = [inf["id"] for n_, inf in enumerate(NINFO) if set(MS["sets"][fam][n_][: sp["k"]]) & set(inf["fB_w"])]
        R2._save_json(out_dir / "cmp_sets.json", {"ids": [inf["id"] for inf in NINFO], **BULK.get("cmp_sets", {})})
        pn = result["partN"]
        pn["cmp"] = {"target_jtau_share": tgt, "jtau_x_fc": jfc, "families": fams, "order": MS["order"], "arms": MS["arms"], "sets": info,
                     "curves": {fam: [round(float(x), 6) for x in MS["curve"][fam]] for fam in ("ll", "emb", "pca")},
                     "dropped_atoms": {fam: int(sum(v)) for fam, v in MS.get("dropped", {}).items()}, "pca": MS["pca_info"],
                     "fc_order_rel_diff": MS["fc_order_rel_diff"]}
        pn.setdefault("cmp_conds", {})
        result["seconds"].update({"cmp_tok": t1 - t0, "cmp_pca": t2 - t1, "cmp_setup": time.time() - t0})
        log(f"comparators (clean pass, {time.time() - t0:.0f}s: token lists and bases {t1 - t0:.0f}s, chat FC capture and PCA {t2 - t1:.0f}s, PCA eigh "
            f"{MS['pca_info']['seconds']['eigh']:.0f}s on the {MS['pca_info']['eigh']}): N-Jtau's pooled clean-deviation energy share {tgt:.4f} (on the chat FC "
            f"prompts {np.mean(list(jfc.values())):.4f}); "
            + "; ".join(f"{f_}: {k_cmp} -> {v['share_200']:.4f} ({100 * v['rel_diff_200']:+.0f}%)"
                        + (f", energy-matched k {v['k_em']} -> {v['share_em']:.4f}{'' if v['matched'] else ' (NOT within 10%)'}" if v["need_em"] else ", no variant needed")
                        for f_, v in fams.items())
            + f"; order {MS['order']}")
        log(f"  LL lists: share of the 200's neighbours in N-Jtau's set at 24/32/39 {[round(v, 3) for v in info['ll']['share_in_Jtau_set'].values()]}, overlap "
            f"with the plain-unembedding neighbourhood {info['ll']['overlap_with_plain_unembedding_nn']:.3f}, items with an f(B) form in the 200 "
            f"{len(info['ll']['items_fB_in_200'])}; EMB lists: in N-Jtau's set {[round(v, 3) for v in info['emb']['share_in_Jtau_set'].values()]}, f(B) form "
            f"{len(info['emb']['items_fB_in_200'])}; dropped atoms {pn['cmp']['dropped_atoms']}; PCA groups left out together {MS['pca_info']['groups']}, rank "
            f"min/mean {MS['pca_info']['rank_min_mean']}; chat FC orders' deviations differ by at most {MS['fc_order_rel_diff']:.2e} (relative)")
        for i_, ex in info["ll"]["examples"].items():
            log(f"  {i_}: LL {ex[:12]}; EMB {info['emb']['examples'].get(i_, [])[:12]}")
        MS["ready"] = True
        save()

    def m_load(arm: str) -> None:
        """an LL or EMB arm's bases on the GPU ([n_items, max k, D], each item's first nk rows)"""
        sp = MS["arms"][arm]
        if sp["fam"] in ("ll", "emb"):
            nk = MS["nk"][arm]
            QG = torch.zeros(len(NINFO), max(nk), D, dtype=torch.float32, device=dev)
            for n_ in range(len(NINFO)):
                QG[n_, : nk[n_]] = MS["Q"][sp["fam"]][n_][: nk[n_]].to(dev)
            MS["QG"], MS["NK"] = QG, nk

    def m_unload() -> None:
        MS.pop("QG", None)
        MS.pop("NK", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def m_delta(arm: str, l: int, x, items, tys):
        """P_S x for a comparator at layer l: x [n, D] float32, items [n] (long: each position's item), tys [n] (long: PCA_TYPES index)"""
        sp = MS["arms"][arm]
        d = torch.zeros_like(x)
        if sp["fam"] in ("ll", "emb"):
            QG, nk = MS["QG"], MS["NK"]
            vals, cnts = torch.unique_consecutive(items, return_counts=True)
            o_ = 0
            for b, c_ in zip(vals.tolist(), cnts.tolist()):
                q = QG[b, : nk[b]]
                d[o_ : o_ + c_] = (x[o_ : o_ + c_] @ q.T) @ q
                o_ += c_
            return d
        for ti in torch.unique(tys).tolist():
            m = tys == ti
            t_ = PCA_TYPES[ti]
            d[m] = pca_proj(PX[(t_, l)], PM[(t_, l)], PW[(t_, l)], items[m], x[m], sp["k"])
        return d

    def row_ty(r: dict, tab: str) -> int:
        """the PCA prompt type of a row: Part N's table by its own kind (the naming pass relabels the bridge-report rows), the chat FC rows fc"""
        if tab == "n":
            return PCA_TYPES.index(NROWS[r["key"]]["kind"])
        if CROWS[r["key"]]["fmt"] != "chat":
            raise RuntimeError(f"choice row {r['key']} is not a chat FC prompt")
        return PCA_TYPES.index("fc")

    def m_fn(l: int, arm: str, rows_, mask, stats, tab: str):
        """a comparator's reset at layer l on the masked description tokens, h <- h - P_S (h - mu); tab "n": Part N's table (mu NS["MU"], stats as
        n_fn's [||d|| / ||h||, ||d||, ||h - mu|| / ||h||]), tab "c": the chat FC prompts (mu CS["MU"], stats as c_fn's [||d|| / ||h||, ||h - mu|| / ||h||])"""
        Tn = mask.shape[1]
        MUd = NS["MU"] if tab == "n" else CS["MU"]
        it_rows = torch.as_tensor([r["item"] for r in rows_], device=dev)
        ty_rows = torch.as_tensor([row_ty(r, tab) for r in rows_], device=dev)

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            h = resid[sel[:, 0], sel[:, 1]].float()
            mu = torch.cat([MUd[(r["key"], l)] for r in rows_ if r["desc"]])
            if mu.shape[0] != sel.shape[0]:
                raise RuntimeError(f"category mean misaligned at layer {l}: {mu.shape[0]} vs {sel.shape[0]}")
            x = h - mu
            d = m_delta(arm, l, x, it_rows[sel[:, 0]], ty_rows[sel[:, 0]])
            if stats is not None:
                hn = h.norm(dim=-1).clamp_min(1e-9)
                dn, xn = d.norm(dim=-1), x.norm(dim=-1)
                for j, r in enumerate(rows_):
                    pm = sel[:, 0] == j
                    if bool(pm.any()):
                        if tab == "n":
                            stats.setdefault(str(r["key"]), {})[str(l)] = [round(float((dn[pm] / hn[pm]).mean()), 5), round(float(dn[pm].mean()), 4),
                                                                          round(float((xn[pm] / hn[pm]).mean()), 5)]
                        else:
                            stats.setdefault(str(r["key"]), {})[str(l)] = [round(float((dn[pm] / hn[pm]).mean()), 5), round(float((xn[pm] / hn[pm]).mean()), 5)]
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h - d).to(resid.dtype)
            return out_

        return fn

    def m_builder(arm: str, layers: list, tab: str, stats):
        def build(rows_, b, step):
            m = posmask(rows_, [list(r["desc"]) for r in rows_], b.ids.shape[1])
            return [(l, m_fn(l, arm, rows_, m, stats if step == 0 else None, tab)) for l in layers]

        return build

    def m_rank(arm: str, n_: int, l: int) -> int:
        sp = MS["arms"][arm]
        if sp["fam"] in ("ll", "emb"):
            return int(MS["nk"][arm][n_])
        return int(min(sp["k"], MS["pca_rank"][("prod", l)][n_]))

    def static_cmp(arm: str, layers: list) -> dict:
        """static_diag's projection of the clean deviation for a comparator (the same fields: per layer [||P x|| / ||h||, ||P x|| / ||x||, pooled
        sum ||P x||^2 / sum ||x||^2] and the N-DM direction's share per prompt at DM_SHARE_L), the pooled share on the chat FC prompts (x_fc) and,
        at DM_SHARE_L, the share of N-Jtau's span inside the arm's (N-PCA: the production prompt's fit) and of the arm's inside N-Jtau's"""
        it_rows = torch.as_tensor([r["item"] for r in NROWS], device=dev)
        ty_rows = torch.as_tensor([PCA_TYPES.index(r["kind"]) for r in NROWS], device=dev)
        row_of_pos = torch.cat([torch.full((len(r["desc"]),), j, dtype=torch.long) for j, r in enumerate(NROWS)]).to(dev)
        cnt_ = torch.bincount(row_of_pos, minlength=len(NROWS)).float()
        fr = MS["fc_rows"]
        it_f = torch.cat([torch.full((len(CROWS[k]["desc"]),), CROWS[k]["item"], dtype=torch.long) for k in fr]).to(dev)
        ty_f = torch.full_like(it_f, PCA_TYPES.index("fc"))
        xs, dms, fcs, ov = {}, {}, {}, {}
        for l in layers:
            X = torch.cat([NS["XC"][(r["key"], l)] for r in NROWS])
            Hn = torch.cat([NS["HN"][(r["key"], l)] for r in NROWS])
            dd = m_delta(arm, l, X, it_rows[row_of_pos], ty_rows[row_of_pos])
            dn, xn = dd.norm(dim=-1), X.norm(dim=-1).clamp_min(1e-9)
            ph = torch.zeros(len(NROWS), device=dev).index_add_(0, row_of_pos, dn / Hn) / cnt_
            px = torch.zeros(len(NROWS), device=dev).index_add_(0, row_of_pos, dn / xn) / cnt_
            xs[str(l)] = [round(float(ph.mean()), 5), round(float(px.mean()), 5), round(float(dn.pow(2).sum() / xn.pow(2).sum()), 5)]
            Xf = torch.cat([MS["XCF"][(k, l)] for k in fr])
            fcs[str(l)] = round(float(m_delta(arm, l, Xf, it_f, ty_f).pow(2).sum() / Xf.pow(2).sum().clamp_min(1e-12)), 5)
            if l in DM_SHARE_L:
                U = torch.stack([NS["DMN"][(r["key"], l)] for r in NROWS])
                du = m_delta(arm, l, U, it_rows, ty_rows)
                sh = du.pow(2).sum(-1) / U.pow(2).sum(-1).clamp_min(1e-12)
                dms[str(l)] = {str(r["key"]): round(float(sh[j]), 5) for j, r in enumerate(NROWS)}
                QJ, rkJ = arm_basis("Jtau", l)
                kJ = QJ.shape[1]
                its = torch.arange(len(NINFO), device=dev).repeat_interleave(kJ)
                F = m_delta(arm, l, QJ.reshape(-1, D), its, torch.full_like(its, PCA_TYPES.index("prod"))).pow(2).sum(-1).reshape(len(NINFO), kJ).sum(-1)
                ov[str(l)] = {"jtau_in_arm": round(float(np.mean([float(F[n_]) / max(1, rkJ[n_]) for n_ in range(len(NINFO))])), 5),
                              "arm_in_jtau": round(float(np.mean([float(F[n_]) / max(1, m_rank(arm, n_, l)) for n_ in range(len(NINFO))])), 5)}
                del QJ, F
            del X, Hn, dd
        return {"x": xs, "dm_share": dms, "x_fc": fcs, "jtau_overlap": ov}

    def cc_record(oc: dict) -> dict:
        """the chat FC records of a comparator's choice pass (Run 22's chat FC prompts only; for chat river items they are the own-format choice;
        Run 28's)"""
        per = {}
        for inf in NINFO:
            R_ = inf["crows"]
            c0, c1 = oc[R_["cc0"]], oc[R_["cc1"]]
            fmt = CROWS[R_["ch0"]]["fmt"]
            per[inf["id"]] = {"cc_z": [c0["z"], c1["z"]], "cc_mass": [c0["mass"], c1["mass"]], "ch_fmt": fmt}
            if fmt == "chat":
                per[inf["id"]].update({"ch_z": [c0["z"], c1["z"]], "ch_mass": [c0["mass"], c1["mass"]]})
        return per

    def ensure_setup() -> None:
        for st_, fn_ in ((NS, n_setup), (CS, c_setup), (MS, m_setup)):
            if not st_.get("ready"):
                if st_.get("setup_error"):
                    raise RuntimeError(f"setup failed earlier ({st_['setup_error']})")
                try:
                    fn_()
                except Exception as e:  # noqa: BLE001
                    st_["setup_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    raise

    def run_n(cond_s: str) -> None:
        ensure_setup()
        cond = parse_n28b(cond_s)
        sp, arm = cond["spec"], cond["arm"]
        if sp["kind"] == "cmp" and arm not in MS["arms"]:
            result["skipped"].append([cond_s, "not needed (the 200 arm's energy share is within 25% of N-Jtau's)"])
            log(f"{cond_s}: not needed (the 200 arm's energy share is within 25% of N-Jtau's)")
            return
        t_c = time.time()
        pn = result["partN"]
        stats: dict = {}
        cstats: dict = {}
        nkeys = [r["key"] for r in NROWS]
        bkeys = [inf["rows"]["br"] for inf in NINFO]
        QB, dims = None, None
        if sp["kind"] == "cmp":
            m_load(arm)
            t_b = time.time() - t_c
            static = static_cmp(arm, cond["layers"])
            o = run_rows(nkeys, m_builder(arm, cond["layers"], "n", stats), gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))}, deadline=t_hard,
                         tab=NROWS, reader=read_n)
            on = run_rows(bkeys, m_builder(arm, cond["layers"], "n", None), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))},
                          deadline=t_hard, tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
            ckeys = sorted({inf["crows"][k] for inf in NINFO for k in ("cc0", "cc1")})
            oc = run_rows(ckeys, m_builder(arm, cond["layers"], "c", cstats), tab=CROWS, reader=read_c)
            cper = cc_record(oc)
            pn["dims"][cond_s] = {inf["id"]: [m_rank(arm, n_, l) for l in cond["layers"]] for n_, inf in enumerate(NINFO)}
            fam = MS["arms"][arm]["fam"]
            pn["cmp_conds"][cond_s] = {"fam": fam, "k": MS["arms"][arm]["k"], "grid_share": round(float(MS["curve"][fam][MS["arms"][arm]["k"] - 1]), 5)}
            m_unload()
        else:
            if sp["kind"] in ("jset", "rand"):
                QB, dims = {}, {}
                for l in cond["layers"]:
                    QB[l], dims[l] = arm_basis(arm, l)
            t_b = time.time() - t_c
            static = static_diag(arm, cond["layers"], QB)
            o = run_rows(nkeys, n_builder(cond, stats, QB), gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))}, deadline=t_hard, tab=NROWS,
                         reader=read_n)
            on = run_rows(bkeys, n_builder(cond, None, QB), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))},
                          deadline=t_hard, tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
            oc = run_rows([r["key"] for r in CROWS], c_builder(cond, cstats, QB), tab=CROWS, reader=read_c)
            cper = c_record(oc)
            if dims:
                pn["dims"][cond_s] = {inf["id"]: [int(dims[l][n_]) for l in cond["layers"]] for n_, inf in enumerate(NINFO)}
        pn["static"][cond_s] = static
        per = n_record(o, on)
        pn["conds"][cond_s] = per
        pn["norms"][cond_s] = stats
        pn["choice"][cond_s] = cper
        pn["choice_norms"][cond_s] = cstats
        if any(v.get("stop") == "t_hard" for v in list(o.values()) + list(on.values())):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        cl, ccl = NS["clean"], CS["clean"]
        rel = [v[str(l)][0] for v in stats.values() for l in cond["layers"] if str(l) in v]
        cm = [0.5 * (v["cc_z"][0] - v["cc_z"][1]) for v in cper.values()]
        cm0 = [0.5 * (v["cc_z"][0] - v["cc_z"][1]) for v in ccl.values()]
        en = np.mean([static["x"][str(l)][2] for l in cond["layers"]])
        dmx = [x for v in static["dm_share"].values() for x in v.values()]
        dm_ = pn["dims"].get(cond_s)
        dim_s = f"{np.mean([np.mean(v) for v in dm_.values()]):.1f}" if dm_ else ("d_model" if arm == "full" else "--")
        extra = ""
        if sp["kind"] == "cmp":
            ovl = [v["jtau_in_arm"] for v in static["jtau_overlap"].values()]
            extra = (f"; k {MS['arms'][arm]['k']} (grid share {pn['cmp_conds'][cond_s]['grid_share']:.4f}); on the chat FC prompts {np.mean(list(static['x_fc'].values())):.3f}; "
                     f"N-Jtau's span inside {np.mean(ovl) if ovl else float('nan'):.3f}")
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: production f(B) {np.mean([v['prod_code'] == 'fB' for v in per.values()]):.3f} (clean {np.mean([v['prod_code'] == 'fB' for v in cl.values()]):.3f}); "
            f"chat FC picks f(B) {np.mean([x > 0 for x in cm]):.3f} (clean {np.mean([x > 0 for x in cm0]):.3f}), margin {np.mean(cm):.2f} (clean {np.mean(cm0):.2f}); "
            f"naming {np.mean([v['name'] for v in per.values()]):.3f} (clean {np.mean([v['name'] for v in cl.values()]):.3f}); removed / ||h|| "
            f"{np.mean(rel) if rel else float('nan'):.4f}; dim {dim_s}; clean "
            f"deviation energy inside {en:.3f}; N-DM direction inside {np.mean(dmx) if dmx else float('nan'):.3f}{extra} ({time.time() - t_c:.0f}s, bases {t_b:.0f}s)")
        del QB
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save()

    # ---------------------------------------------------------------- conditions (the order comes from m_setup's energy grid)
    blocks = cfg.get("blocks")
    if not blocks:
        conds_ = [c for _, cs in run28b_blocks() for c in cs]
        if time.time() - t_start <= t_max:
            try:
                ensure_setup()
                conds_ = [f"N|{a}|{BAND}" for a in MS["order"]]
            except Exception as e:  # noqa: BLE001
                import traceback
                result.setdefault("errors", {})["setup"] = traceback.format_exc()[-3000:]
                log(f"setup: ERROR {type(e).__name__}: {str(e)[:300]}")
                save()
        blocks = [(BAND, conds_)]
    result["blocks"] = blocks
    for bname, conds in blocks:
        for cond_s in conds:
            if time.time() - t_start > t_max:
                result["skipped"].append([cond_s, "t_max"])
                continue
            try:
                run_n(cond_s)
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


# ======================================================================================================= Modal app (Run 26b's image, Run 28b's files)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP28B", "lw600-r28b"))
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
                  timeout=410, startup_timeout=90, memory=98304, cpu=8, scaledown_window=2)
    def run28b(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 28b: Run 26b's Part N with J-agnostic comparators near the entity (logit-lens and input-embedding neighbourhoods, leave-one-entity-out
        PCA), matched on clean-deviation energy (one container)"""
        return _run28b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
