"""lw600 Run 28: is the middle entity in the J-space on Gurnee et al.'s own terms? Qwen3.6-27B, Gurnee et al.'s J-lens (neuronpedia
qwen-n1000). One container: app lw600-r28, function run28.

Why. Runs 26 and 26b found that at the description (layers 24-39), resetting the middle entity B's ~200 nearest J directions toward the category
mean (N-Jtau) costs about half of what the whole-description reset costs, for production, naming and the forced choice's margin, while 200
unrelated J atoms removing nearly as much of the deviation's energy cost almost nothing. Two open points. (1) Gurnee et al. define J-space
content as a sparse nonnegative combination of J-lens vectors found by gradient pursuit (k = 25 for intermediate probes); our sets are cosine
neighbourhoods of the entity's token, not pursuit components. (2) In 37 of 58 items the Jtau set holds a whole-word form of the answer f(B).

Setup, edits, readers: Run 26b's code is copied here line for line (run28_test.py compares it with run26b_probe.py by AST; Run 26b's own test
compares it with Run 26's), Run 26's and Run 26b's constants and pure helpers are imported, and no earlier file is modified. 58 items (39 plain
cloze, 19 chat river), category means, S_B, the neighbour sets, the description tokens, every decoding step; layers 24-39 only.
Arms, in this order (t_max cuts the tail; N-JP100 also starts only if its estimated time fits before t_hard):
  full        h <- mu (anchor: Run 26's and Run 26b's records must reproduce)
  Jtau        Run 26's N-Jtau (anchor)
  JP25        at every description token and layer: x = h - mu_cat is decomposed by nonnegative gradient pursuit (grad_pursuit: Blumensath and
              Davies 2008, in the form Nanda et al. 2024 and Gurnee et al. use) over the J-lens dictionary of that layer (unit atoms of the
              valid vocabulary, LensOps.valid), k = 25 iterations; the component is reset: h <- h - D_S c (S the atoms with c > 0)
  JP25rand    25 unrelated J atoms per item (Run 26b's Jrand draw, the first 25 of its 200: valid tokens outside S_B, the left-out forms and the
              item's Jtau and Jnn100 sets at every layer, seed R26B_SEED + item), projection reset h <- h - P_S (h - mu)
  Jtau-noans  N-Jtau's set without every whole-word form of f(B) and f(B') (n_setup's fB_w, fBp_w), projection reset; the number removed is
              logged per item and layer
  JP25proj    N-JP25's support S (stored per prompt, token and layer when N-JP25 ran; selected again by the same pursuit otherwise, logged), the
              full projection reset h <- h - P_S (h - mu), Run 26's formula
  JP100       k = 100 pursuit, projection reset onto its support (if time allows)
The pursuit runs on each prompt's step 0 (the prompt pass); its correction (D_S c or P_S x) is stored per prompt, token and layer and applied
again at every later decoding step: the computation is causal, so the description tokens' residuals at later steps are the step-0 ones, and
the per-step re-run of Run 25-26b applies the same edit. Gradient pursuit selects atoms on bfloat16 inner products with the whole dictionary
(LensOps.proj) and fits the weights in float32 on the exact atoms. Logged per arm, prompt and layer (step 0): ||d|| / ||h||, ||x|| / ||h||, the
explained share 1 - ||x - d||^2 / ||x||^2, the number of atoms kept, and the share of the description tokens whose S holds a form of B (S_B) or
a whole-word form of f(B); the selected tokens with their weights for 5 example items' production prompts at layers 24, 32, 39.
Readers: Run 26's production of f(B) and bridge naming; the forced choice as Run 22's chat FC on all 58 items (Run 26b's choice_chat). The
anchors run Run 26b's whole choice table (both of its readers, so their records reproduce Run 26b's); the other arms run Run 26b's table too,
except the pursuit arms, which run its chat FC prompts only (the raw own-format choice carried 0.03 letter mass in Run 26b). A condition is not
started after cfg t_max (container time, model load included) and a started one stops its generation after t_hard. Results under
/lw600/run28/<model>/<stage><tag>/results.json on the volume paperA-results. Analysis: run28_analyze.py (pre-registered).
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
EX_IDS, EX_L, TAU_LOG_L, NB_CHUNK, DM_SHARE_L, R26B_SEED = P26B.EX_IDS, P26B.EX_L, P26B.TAU_LOG_L, P26B.NB_CHUNK, P26B.DM_SHARE_L, P26B.R26B_SEED
arm_spec, parse_n26, pick_neighbours, gram_eig, basis_from_eig, gauss_rows, proj_rows = (P26B.arm_spec, P26B.parse_n26, P26B.pick_neighbours,
                                                                                        P26B.gram_eig, P26B.basis_from_eig, P26B.gauss_rows, P26B.proj_rows)
JRAND = {**P26B.JRAND, "JP25rand": 25}  # Run 26b's draw size (max, 200) is kept, so JP25rand is the first 25 of Run 26b's Jrand draw
# Run 28
BAND = "24-39"
ARMS_28 = ["full", "Jtau", "JP25", "JP25rand", "Jtau-noans", "JP25proj", "JP100"]
PURSUIT = {"JP25": {"k": 25, "reset": "coef"}, "JP25proj": {"k": 25, "reset": "proj", "support_from": "JP25"}, "JP100": {"k": 100, "reset": "proj"}}
GP_CHUNK = 512  # description tokens per pursuit chunk ([GP_CHUNK, V] inner products at a time)
PROJ_CHUNK = 128
EST_SAFETY = 1.3


def run28_blocks() -> list:
    return [(BAND, [f"N|{a}|{BAND}" for a in ARMS_28])]


def arm_spec_28(arm: str) -> dict:
    """pursuit arms, the noans neighbourhood, the 25 unrelated atoms; otherwise Run 26b's (Run 26's) spec"""
    if arm in PURSUIT:
        return {"kind": "pursuit", **PURSUIT[arm]}
    if arm == "Jtau-noans":
        return {"kind": "noans", "set": "tau"}
    if arm == "JP25rand":
        return {"kind": "jrand", "k": JRAND[arm]}
    return P26B.arm_spec_b(arm)


def parse_n28(name: str) -> dict:
    _, a, b = name.split("|")
    return {"arm": a, "band": b, "layers": N_BANDS[b], "name": name, "spec": arm_spec_28(a)}


# ------------------------------------------------------------------------------------------------------------ pure tensor helpers
def grad_pursuit(x, corr_fn, atom_fn, k: int):
    """nonnegative gradient pursuit (Blumensath and Davies 2008; the form of Nanda et al. 2024 and Gurnee et al.): each iteration adds the atom
    with the largest inner product with the residual to the support (the atoms with nonzero weight plus this one), takes one gradient step on
    the support's weights along their inner products with the residual, with the exact line search, and sets negative weights to zero; k
    iterations, so at most k atoms. x [n, D] float32; corr_fn(r) -> [n, V] inner products of r with every unit atom (atoms outside the
    dictionary at -inf); atom_fn(ids [m]) -> [m, D] float32 unit atoms. Returns ids [n, k] (-1 pads), w [n, k] (>= 0), A [n, k, D] the slots'
    atoms, r [n, D] = x - w A"""
    import torch

    n, D_ = x.shape
    dev_ = x.device
    ids = torch.full((n, k), -1, dtype=torch.long, device=dev_)
    w = torch.zeros(n, k, dtype=torch.float32, device=dev_)
    A = torch.zeros(n, k, D_, dtype=torch.float32, device=dev_)
    cnt = torch.zeros(n, dtype=torch.long, device=dev_)
    r = x.clone()
    for _ in range(k):
        j = corr_fn(r).argmax(-1)
        hit = ids == j[:, None]
        new = ~hit.any(-1)
        if bool(new.any()):
            rows = torch.nonzero(new, as_tuple=False)[:, 0]
            slot = cnt[rows]
            ids[rows, slot] = j[rows]
            A[rows, slot] = atom_fn(j[rows])
            cnt[rows] += 1
            hit = ids == j[:, None]
        sel = (w > 0) | hit
        grad = torch.einsum("nkd,nd->nk", A, r) * sel
        c = torch.einsum("nk,nkd->nd", grad, A)
        step = (c * r).sum(-1) / (c * c).sum(-1).clamp_min(1e-12)
        w = torch.relu(w + step[:, None] * grad)
        r = x - torch.einsum("nk,nkd->nd", w, A)
    return ids, w, A, r


def proj_support(x, A, keep):
    """P_S x per row: the least-squares projection of x [n, D] onto the span of A [n, k, D]'s rows where keep [n, k] (float64 solve with Run 25's
    1e-6 ridge) -> [n, D] float32"""
    import torch

    Am = (A * keep[..., None]).double()
    G = Am @ Am.transpose(1, 2) + 1e-6 * torch.eye(A.shape[1], dtype=torch.float64, device=A.device)[None]
    c = torch.linalg.solve(G, torch.einsum("nkd,nd->nk", Am, x.double())[..., None])[..., 0]
    return torch.einsum("nk,nkd->nd", c, Am).float()


# ------------------------------------------------------------------------------------------------------------ the run
def _run28(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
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
    blocks = cfg.get("blocks") or run28_blocks()
    out_dir = Path(PATHS["results"]) / "lw600" / "run28" / model_key / f"{stage}{tag}"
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

    result = {"lw600": "run28_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "blocks": blocks, "arms": ARMS_28, "pursuit": PURSUIT, "jrand": JRAND,
              "nn_ks": list(NN_KS), "tau": TAU, "tau_cap": TAU_CAP, "eig_tol": EIG_TOL, "r26_seed": R26_SEED, "r26b_seed": R26B_SEED,
              "templates": {"REC_Q": REC_Q, "CH_RAW": CH_RAW}, "readers": ["prod", "naming", "choice_chat"], "seconds": {}, "skipped": [], "log": log_lines,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    BULK: dict = {}  # neighbour ids: written once to neighbours.json, merged into the final save and the return value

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

    # ---------------------------------------------------------------- Run 28: N-Jtau without the answer's forms
    def noans_basis(l: int):
        """orthonormal basis of each item's Jtau set at layer l without the whole-word forms of f(B) and f(B') (n_setup's fB_w, fBp_w), its
        ranks and the number of tokens removed per item (eigendecompositions cached per layer)"""
        lists, removed = [], []
        for n_, inf in enumerate(NINFO):
            ans = set(inf["fB_w"]) | set(inf["fBp_w"])
            tau = list(NS["NB"][(n_, l)]["tau"])
            keep = [t for t in tau if t not in ans]
            lists.append(keep)
            removed.append(len(tau) - len(keep))
        at = ops.atoms(l, torch.as_tensor([t for x in lists for t in x], device=dev)).float()
        A = torch.zeros(len(lists), max(len(x) for x in lists), D, dtype=torch.float32, device=dev)
        o_ = 0
        for n_, x in enumerate(lists):
            A[n_, : len(x)] = at[o_ : o_ + len(x)]
            o_ += len(x)
        del at
        if ("Jtau-noans", l) not in NS["EIG"]:
            NS["EIG"][("Jtau-noans", l)] = gram_eig(A)
        Q, rk = basis_from_eig(A, *NS["EIG"][("Jtau-noans", l)])
        del A
        return Q, rk, removed

    # ---------------------------------------------------------------- Run 28: the pursuit component (Gurnee et al.'s J-space content)
    SC: dict = {}  # (pass, row key, layer) -> N-JP25's kept support ids [n_desc, 25] (-1 where unused), for N-JP25proj
    EXS: dict = {}  # (item id, layer) -> the example production prompt's support ids and weights per description token (current condition)
    PSEL: dict = {}  # per condition: support re-selected for N-JP25proj (N-JP25 missing)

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

    def support_atoms(l: int, ids):
        """[n, k, D] unit atoms of ids [n, k] (zero rows where -1) and the mask of used slots"""
        keep = ids >= 0
        A = torch.zeros(*ids.shape, D, dtype=torch.float32, device=dev)
        if bool(keep.any()):
            A[keep] = ops.atoms(l, ids[keep]).float()
        return A, keep

    def p_delta(arm: str, l: int, pass_: str, rows_, x):
        """the arm's correction d at layer l for the description tokens of rows_ (x [n, D] = h - mu, row-major): N-JP25 D_S c, N-JP25proj P_S x on
        N-JP25's stored support, N-JP100 P_S x on its own k = 100 support. Returns d, the support ids [n, k] (-1 where unused), the kept mask,
        the pursuit weights (None for a stored support)"""
        sp = PURSUIT[arm]
        cnt_ = [len(r["desc"]) for r in rows_]
        src = sp.get("support_from")
        if src and all((pass_, r["key"], l) in SC for r in rows_):
            ids = torch.cat([SC[(pass_, r["key"], l)] for r in rows_])
            A, keep = support_atoms(l, ids)
            w = None
        else:
            if src:
                PSEL["reselected"] = PSEL.get("reselected", 0) + 1
            ids, w, A, r_ = pursue(l, x, sp["k"])
            keep = w > 0
            ids = torch.where(keep, ids, torch.full_like(ids, -1))
        if sp["reset"] == "coef" and not src:
            d = x - r_
        else:
            d = torch.cat([proj_support(x[s : s + PROJ_CHUNK], A[s : s + PROJ_CHUNK], keep[s : s + PROJ_CHUNK]) for s in range(0, x.shape[0], PROJ_CHUNK)])
        if arm == "JP25":
            for r, ii in zip(rows_, torch.split(ids, cnt_)):
                SC[(pass_, r["key"], l)] = ii.clone()
        del A
        return d, ids, keep, w

    def p_stats(stats, l: int, rows_, h, x, d, ids, keep, w, cnt_) -> None:
        """per prompt at step 0: [||d|| / ||h||, ||x|| / ||h||, explained share 1 - ||x - d||^2 / ||x||^2, atoms kept, share of tokens whose S holds a
        form of B (S_B), share whose S holds a whole-word form of f(B)] (means over the description tokens); the example items' supports"""
        hn = h.norm(dim=-1).clamp_min(1e-9)
        ex = 1 - (x - d).pow(2).sum(-1) / x.pow(2).sum(-1).clamp_min(1e-12)
        dn, xn, nk = d.norm(dim=-1), x.norm(dim=-1), keep.sum(-1).float()
        ids_l = ids.tolist()
        o_ = 0
        for r, c_ in zip(rows_, cnt_):
            inf = NINFO[r["item"]]
            sb, fb = set(inf["S_B"]), set(inf["fB_w"])
            ii = ids_l[o_ : o_ + c_]
            sl = slice(o_, o_ + c_)
            stats.setdefault(str(r["key"]), {})[str(l)] = [round(float((dn[sl] / hn[sl]).mean()), 5), round(float((xn[sl] / hn[sl]).mean()), 5),
                                                          round(float(ex[sl].mean()), 5), round(float(nk[sl].mean()), 2),
                                                          round(float(np.mean([bool(sb & set(v)) for v in ii])), 4), round(float(np.mean([bool(fb & set(v)) for v in ii])), 4)]
            if r.get("kind") == "prod" and inf["id"] in EX_IDS and l in EX_L:
                EXS[(inf["id"], l)] = {"ids": ii, "w": None if w is None else [[round(float(z), 4) for z in row] for row in w[sl].tolist()]}
            o_ += c_

    def p_fn(l: int, arm: str, pass_: str, rows_, mask, step: int, stats, MUd: dict, PC: dict):
        """a pursuit arm's reset at layer l on the masked description tokens: at step 0 the correction is computed (p_delta) and stored per
        prompt, at later steps the stored correction is applied again"""
        Tn = mask.shape[1]

        def fn(resid):
            if resid.shape[1] != Tn:
                return resid
            sel = mask.nonzero(as_tuple=False)
            if sel.numel() == 0:
                return resid
            h = resid[sel[:, 0], sel[:, 1]].float()
            cnt_ = [len(r["desc"]) for r in rows_]
            if sum(cnt_) != sel.shape[0]:
                raise RuntimeError(f"description tokens misaligned at layer {l}: {sum(cnt_)} vs {sel.shape[0]}")
            if step == 0:
                mu = torch.cat([MUd[(r["key"], l)] for r in rows_ if r["desc"]])
                x = h - mu
                d, ids, keep, w = p_delta(arm, l, pass_, rows_, x)
                for r, dd in zip(rows_, torch.split(d, cnt_)):
                    PC[(pass_, r["key"], l)] = dd
                if stats is not None:
                    p_stats(stats, l, rows_, h, x, d, ids, keep, w, cnt_)
            else:
                d = torch.cat([PC[(pass_, r["key"], l)] for r in rows_])
            out_ = resid.clone()
            out_[sel[:, 0], sel[:, 1]] = (h - d).to(resid.dtype)
            return out_

        return fn

    def p_builder(arm: str, layers: list, pass_: str, stats, MUd: dict, PC: dict):
        def build(rows_, b, step):
            m = posmask(rows_, [list(r["desc"]) for r in rows_], b.ids.shape[1])
            return [(l, p_fn(l, arm, pass_, rows_, m, step, stats if step == 0 else None, MUd, PC)) for l in layers]

        return build

    def cc_record(oc: dict) -> dict:
        """the chat FC records of a pursuit arm's choice pass (Run 22's chat FC prompts only; for chat river items they are the own-format choice)"""
        per = {}
        for inf in NINFO:
            R_ = inf["crows"]
            c0, c1 = oc[R_["cc0"]], oc[R_["cc1"]]
            fmt = CROWS[R_["ch0"]]["fmt"]
            per[inf["id"]] = {"cc_z": [c0["z"], c1["z"]], "cc_mass": [c0["mass"], c1["mass"]], "ch_fmt": fmt}
            if fmt == "chat":
                per[inf["id"]].update({"ch_z": [c0["z"], c1["z"]], "ch_mass": [c0["mass"], c1["mass"]]})
        return per

    def est_time(arm: str):
        """for a pursuit arm with k above N-JP25's: Jtau's time plus N-JP25's extra time scaled by k / 25 (x EST_SAFETY), or None"""
        sp = PURSUIT.get(arm)
        sc = result["seconds"].get("conds", {})
        t25, tb = sc.get(f"N|JP25|{BAND}"), sc.get(f"N|Jtau|{BAND}")
        if not sp or sp["k"] <= 25 or t25 is None or tb is None:
            return None
        return tb + max(0.0, t25 - tb) * sp["k"] / 25 * EST_SAFETY

    def run_n(cond_s: str) -> None:
        for st_, fn_ in ((NS, n_setup), (RS, r_setup), (CS, c_setup)):
            if not st_.get("ready"):
                if st_.get("setup_error"):
                    raise RuntimeError(f"setup failed earlier ({st_['setup_error']})")
                try:
                    fn_()
                except Exception as e:  # noqa: BLE001
                    st_["setup_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    raise
        cond = parse_n28(cond_s)
        sp, arm = cond["spec"], cond["arm"]
        t_c = time.time()
        pn = result["partN"]
        QB, dims, removed = None, None, None
        if sp["kind"] in ("jset", "rand", "jrand", "noans"):
            QB, dims, removed = {}, {}, {}
            for l in cond["layers"]:
                if sp["kind"] == "noans":
                    QB[l], dims[l], removed[l] = noans_basis(l)
                elif sp["kind"] == "jrand":
                    QB[l], dims[l] = jrand_basis(arm, l)
                else:
                    QB[l], dims[l] = arm_basis(arm, l)
        t_b = time.time() - t_c
        stats: dict = {}
        cstats: dict = {}
        nkeys = [r["key"] for r in NROWS]
        bkeys = [inf["rows"]["br"] for inf in NINFO]
        if sp["kind"] == "pursuit":
            PC: dict = {}
            EXS.clear()
            PSEL.clear()
            o = run_rows(nkeys, p_builder(arm, cond["layers"], "main", stats, NS["MU"], PC), gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))},
                         deadline=t_hard, tab=NROWS, reader=read_n)
            on = run_rows(bkeys, p_builder(arm, cond["layers"], "name", None, NS["MU"], PC),
                          gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))}, deadline=t_hard, tab=NROWS, reader=read_n,
                          kind_of={k: "name" for k in bkeys})
            ckeys = sorted({inf["crows"][k] for inf in NINFO for k in ("cc0", "cc1")})
            oc = run_rows(ckeys, p_builder(arm, cond["layers"], "choice", cstats, CS["MU"], PC), tab=CROWS, reader=read_c)
            cper = cc_record(oc)
            pn.setdefault("pursuit", {})[cond_s] = {"reselected_supports": PSEL.get("reselected", 0),
                                                    "examples": {f"{i}|{l}": {"tokens": [[tok.decode([t]) for t in row if t >= 0] for row in v["ids"]],
                                                                              "ids": v["ids"], "w": v["w"]} for (i, l), v in EXS.items()}}
            del PC
        else:
            static = static_diag(arm, cond["layers"], QB)
            o = run_rows(nkeys, n_builder(cond, stats, QB), gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))}, deadline=t_hard, tab=NROWS,
                         reader=read_n)
            on = run_rows(bkeys, n_builder(cond, None, QB), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))},
                          deadline=t_hard, tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
            oc = run_rows([r["key"] for r in CROWS], c_builder(cond, cstats, QB), tab=CROWS, reader=read_c)
            cper = c_record(oc)
            pn["static"][cond_s] = static
        per = n_record(o, on)
        pn["conds"][cond_s] = per
        pn["norms"][cond_s] = stats
        pn["choice"][cond_s] = cper
        pn["choice_norms"][cond_s] = cstats
        if dims:
            pn["dims"][cond_s] = {inf["id"]: [int(dims[l][n_]) for l in cond["layers"]] for n_, inf in enumerate(NINFO)}
        if removed:
            pn["noans_removed"] = {inf["id"]: [int(removed[l][n_]) for l in cond["layers"]] for n_, inf in enumerate(NINFO)}
        if any(v.get("stop") == "t_hard" for v in list(o.values()) + list(on.values())):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        cl, ccl = NS["clean"], CS["clean"]
        rel = [v[str(l)][0] for v in stats.values() for l in cond["layers"] if str(l) in v]
        extra = ""
        if sp["kind"] == "pursuit":
            ex_l = {l: np.mean([v[str(l)][2] for v in stats.values() if str(l) in v]) for l in cond["layers"]}
            extra = (f"; explained share of ||x||^2 by layer 24/32/39 {[round(float(ex_l[l]), 3) for l in (24, 32, 39) if l in ex_l]}, atoms kept "
                     f"{np.mean([v[str(l)][3] for v in stats.values() for l in cond['layers'] if str(l) in v]):.1f}, tokens whose S holds a form of B "
                     f"{np.mean([v[str(l)][4] for v in stats.values() for l in cond['layers'] if str(l) in v]):.3f}, of f(B) "
                     f"{np.mean([v[str(l)][5] for v in stats.values() for l in cond['layers'] if str(l) in v]):.3f}")
        elif removed:
            extra = f"; f(B)/f(B') forms removed per item and layer {np.mean([x for v in removed.values() for x in v]):.2f}"
        cm = [0.5 * (v["cc_z"][0] - v["cc_z"][1]) for v in cper.values()]
        cm0 = [0.5 * (v["cc_z"][0] - v["cc_z"][1]) for v in ccl.values()]
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: production f(B) {np.mean([v['prod_code'] == 'fB' for v in per.values()]):.3f} (clean {np.mean([v['prod_code'] == 'fB' for v in cl.values()]):.3f}); "
            f"chat FC picks f(B) {np.mean([x > 0 for x in cm]):.3f} (clean {np.mean([x > 0 for x in cm0]):.3f}), margin {np.mean(cm):.2f} (clean {np.mean(cm0):.2f}); "
            f"naming {np.mean([v['name'] for v in per.values()]):.3f} (clean {np.mean([v['name'] for v in cl.values()]):.3f}); removed / ||h|| "
            f"{np.mean(rel) if rel else float('nan'):.4f}{extra} ({time.time() - t_c:.0f}s, bases {t_b:.0f}s)")
        del QB
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save()

    # ---------------------------------------------------------------- conditions
    for bname, conds in blocks:
        for cond_s in conds:
            if time.time() - t_start > t_max:
                result["skipped"].append([cond_s, "t_max"])
                continue
            est = est_time(cond_s.split("|")[1])
            if est is not None and time.time() - t_start + est > t_hard:
                result["skipped"].append([cond_s, f"estimated {est:.0f}s would pass t_hard"])
                log(f"{cond_s}: skipped (estimated {est:.0f}s from N-JP25's time would pass t_hard)")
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


# ======================================================================================================= Modal app (Run 26b's image, Run 28's files)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP28", "lw600-r28"))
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
    def run28(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 28: Run 26b's Part N with Gurnee et al.'s pursuit component and N-Jtau without the answer's forms (one container)"""
        return _run28(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
