"""lw600 Run 26: is the bridge entity carried by its J neighbourhood at the description? Necessity of B's J neighbourhood, Qwen3.6-27B,
Gurnee et al.'s J-lens (neuronpedia qwen-n1000). One container: app lw600-r26, function run26.

Why. Run 25 Part N reset only the middle entity B's own J directions (S_B, 1 to 5 token forms) at the description tokens and found they
carry about a tenth of what the whole description carries (the whole-activation reset to the category mean, N-full, costs 0.74-0.79 of the
production answers f(B); B's own J directions, N-J, 0.07-0.09). Our lesion results show that an answer's near-duplicates (other forms and
languages) carry the word, so removing only B's own forms may leave near-duplicates (for Brazil: Brasil, 巴西) that still carry B. Run 26
resets B's J neighbourhood instead.

Items, prompts, readers and the category means are Run 25 Part N's, unchanged. The Part N code of run25_probe._run25 is copied here (it lives
inside that function's closure; the generic helpers and runner are copied line for line, run26_test.py checks it), run25_probe.py's pure
helpers are imported, and no earlier file is modified. Run 22's 70 items (data/run24_n1_ids_v1.json), 58 kept (39 plain cloze, 19 chat
river; categories with fewer than 3 other bridges left out). Readers: production of f(B) (PROD prompt, greedy up to 24 tokens, Run 22's
coding), the bridge report BR (step-0 log P(B) and top token) and bridge naming (the BR prompt generated up to 6 tokens, Run 16's lenient
score). Category mean mu: the mean residual at the same layer and aligned description token over up to 12 other same-category bridges'
descriptions written into the same prompt (Run 25's seeds).

Edits: at the description tokens only, at every decoding step, layers 24-39 or 24-49: h <- h - P_S (h - mu), P_S the orthogonal projection
onto the span of S at that layer.
  full      h <- mu (Run 25's N-full; an anchor: its texts must reproduce Run 25's)
  J         S = S_B, B's J atoms (the canonical leading-space token and B's whole-word single-token surface forms, at most 8), with Run 25's
            ridged solve, unchanged (an anchor, as full)
  Jnn10, Jnn30, Jnn100
            S = S_B plus the 10, 30 or 100 tokens whose unit J atom at that layer has the highest cosine with u_B (the atom of B's canonical
            token), over the valid vocabulary (LensOps.valid: no special, blank or partial-byte tokens), leaving out S_B itself, the
            whole-word single-token surface forms of the alternative B' and of every other bridge in the item's category pool (the pool the
            category means are drawn from: Run 22's items and, for country, element and person, Run 24 Part F's). The 10 and 30 sets are the
            first 10 and 30 of the 100.
  Jtau      S = S_B plus every valid, not left-out token whose atom has cosine >= TAU (0.43376, Run 9a's tau as in Run 22 Part D; 0.4338 in
            the brief) with any atom of S_B, the highest such cosine first, at most TAU_CAP 200 directions in all (S_B included); the count
            before the cap is logged per item and layer
  randnn10, randnn30, randnn100, randtau
            S = a random subspace whose dimension is the matching J set's size at that item and layer (|S_B| + 10, + 30, + 100, the Jtau
            count; at most d_model): the span of the first D rows of a seeded Gaussian [200, d_model] per item and layer (seed R26_SEED +
            1000 item + layer), so an item's four random subspaces at a layer are nested
  The J neighbourhood and random arms project through an orthonormal basis of their span (W^T A / sqrt(lambda) from the float64
  eigendecomposition of the Gram matrix, eigenvalues below 1e-6 dropped; the rank is logged and equals the set size unless atoms are
  linearly dependent); full and J keep Run 25's arithmetic exactly.
Logged: for every item and layer 24-49 the 100 nearest tokens (ids; cosines at ranks 1, 10, 30, 100), the Jtau count before and after the
cap (ids at layers 24, 32, 39, 49), how many left-out tokens would have ranked among the 10, 30 and 100 nearest, and the layers where a
whole-word form of f(B) or f(B') sits inside a J set; the tokens of 5 example items at layers 24, 32 and 39. Per arm, prompt and layer (step
0): the removed norm ||P_S (h - mu)|| / ||h||, ||P_S (h - mu)|| and ||h - mu|| / ||h|| on the edited stream (means over the description
tokens). Per arm and layer, without the edit cascade: the projection of the clean deviation x = h_clean - mu (||P x|| / ||h||, ||P x|| /
||x||, energy share), and at layers 24, 32 and 39 the share of the squared norm of Run 25's N-DM direction (the unit mean of h_clean - mu over
the description tokens, per prompt) that lies inside the arm's span.
Order: 24-39 (full, J, Jnn30, randnn30, Jnn10, randnn10, Jnn100, randnn100, Jtau, randtau), then 24-49 in the same order. A condition is not
started after cfg t_max (container time, model load included) and a started one stops its generation after t_hard. Results under
/lw600/run26/<model>/<stage><tag>/results.json on the volume paperA-results (the bulky neighbour ids go to neighbours.json there and into the
final save and the return value). Analysis: run26_analyze.py (pre-registered).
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
ITEMS22_REL = "experiments/lw600/data/run22_items_v1.json"
IDS_N1_REL = "experiments/lw600/data/run24_n1_ids_v1.json"
CODE = "/root/lw600_code"
PATHS = {"items_f": "/root/lw600_items/run24_items_v1.json", "pool": "/root/data/taskpool.json", "results": "/results",
         "items22": "/root/lw600_items/run22_items_v1.json", "n1_ids": "/root/lw600_items/run24_n1_ids_v1.json"}
H100_USD_PER_HOUR = 3.95
# Run 25 Part N's constants (run26_test.py checks they equal run25_probe's)
N_BANDS = {"24-39": list(range(24, 40)), "24-49": list(range(24, 50))}
N_L = list(range(24, 50))
N_K, N_MIN = 12, 3
N_SEED = 25_100_000
N_POOL_F = ("country", "element", "person")
SURF_MAX = 8
PROD_MAX, NAME_MAX = 24, 6
# Run 26
NN_KS = (10, 30, 100)
TAU = 0.4337577149271965  # Run 9a's tau (run22_swap.TAU)
TAU_CAP = 200
R_GAUSS = max(SURF_MAX + max(NN_KS), TAU_CAP)  # rows of each item and layer's seeded Gaussian (>= every random arm's dimension)
R26_SEED = 26_100_000
EIG_TOL = 1e-6
ARMS = ["full", "J", "Jnn30", "randnn30", "Jnn10", "randnn10", "Jnn100", "randnn100", "Jtau", "randtau"]
JSET_ARMS = ["Jnn10", "Jnn30", "Jnn100", "Jtau"]
EX_IDS = ["th_carnival-ocean", "th_chem-organic-Z", "th_spider-legs", "riv_France", "th_person-country-napoleon"]
EX_L = (24, 32, 39)
TAU_LOG_L = (24, 32, 39, 49)
DM_SHARE_L = (24, 32, 39)
NB_CHUNK = 16384


def run26_blocks() -> list:
    """24-39 first (the pre-registered band), then 24-49; within a band the anchors, then Jnn30 and its random match (the decisive pair)"""
    return [(b, [f"N|{a}|{b}" for a in ARMS]) for b in N_BANDS]


def arm_spec(arm: str) -> dict:
    """kind full, J (Run 25's), jset (set nn with k, or tau) or rand (match = the J set arm whose size it takes)"""
    if arm in ("full", "J"):
        return {"kind": arm}
    if arm.startswith("Jnn"):
        return {"kind": "jset", "set": "nn", "k": int(arm[3:])}
    if arm == "Jtau":
        return {"kind": "jset", "set": "tau"}
    if arm.startswith("rand") and ("J" + arm[4:]) in JSET_ARMS:
        m = "J" + arm[4:]
        return {**arm_spec(m), "kind": "rand", "match": m}
    raise KeyError(arm)


def parse_n26(name: str) -> dict:
    _, a, b = name.split("|")
    return {"arm": a, "band": b, "layers": N_BANDS[b], "name": name, "spec": arm_spec(a)}


# ------------------------------------------------------------------------------------------------------------ pure tensor helpers
def pick_neighbours(cos_u, maxcos, ok, own, ks=NN_KS, tau=TAU, cap=TAU_CAP) -> dict:
    """one item at one layer. cos_u [V]: cosine of every token's unit J atom with u_B; maxcos [V]: its largest cosine with any atom of S_B;
    ok [V] bool: valid and not left out; own: S_B's ids (never among the neighbours; they head the tau set). Returns nn (the max(ks) ok tokens
    nearest to u_B, descending) with nn_cos, tau (S_B, then the ok tokens with maxcos >= tau by descending maxcos, at most cap ids in all)
    with tau_cos (1.0 for S_B) and n_tau_all (the size before the cap)"""
    import torch

    own = [int(t) for t in own]
    okn = ok.clone()
    if own:
        okn[torch.as_tensor(own, dtype=torch.long, device=ok.device)] = False
    ninf = torch.full_like(cos_u, float("-inf"), dtype=torch.float32)
    c = torch.where(okn, cos_u.float(), ninf)
    v, i = c.topk(min(max(ks), int(okn.sum())))
    f_ = torch.isfinite(v)
    m = torch.where(okn, maxcos.float(), ninf)
    n_hit = int((m >= tau).sum())
    take = min(max(0, cap - len(own)), n_hit)
    tau_ids, tau_cos = own[: max(0, cap)], [1.0] * min(len(own), max(0, cap))
    if take > 0:
        vv, ii = m.topk(take)
        tau_ids, tau_cos = tau_ids + ii.tolist(), tau_cos + vv.tolist()
    return {"nn": i[f_].tolist(), "nn_cos": v[f_].tolist(), "tau": tau_ids, "tau_cos": tau_cos, "n_tau_all": n_hit + len(own)}


def gram_eig(A):
    """eigendecomposition of each item's Gram matrix A A^T (float64, on the CPU), A [n, m, D] -> (lam [n, m] ascending, W [n, m, m])"""
    import torch

    Ad = A.double()
    G = (Ad @ Ad.transpose(1, 2)).cpu()
    del Ad
    return torch.linalg.eigh(G)


def basis_from_eig(A, lam, W, tol: float = EIG_TOL):
    """orthonormal rows spanning each item's rows of A [n, m, D] (zero rows pad): W^T A / sqrt(lam) for the eigenvalues above tol, zero rows
    for the rest -> (Q [n, m, D] float32 on A's device, ranks: list of n ints)"""
    import torch

    lam, W = lam.to(A.device), W.to(A.device)
    keep = lam > tol
    Q = (W.transpose(1, 2) @ A.double()) / lam.clamp_min(tol).sqrt()[..., None]
    Q = torch.where(keep[..., None], Q, torch.zeros_like(Q))
    return Q.float().contiguous(), [int(x) for x in keep.sum(-1).tolist()]


def orth_basis(A, tol: float = EIG_TOL):
    lam, W = gram_eig(A)
    return basis_from_eig(A, lam, W, tol)


def gauss_rows(dims, D: int, seeds, dev, rows: int = R_GAUSS):
    """[n, max(dims), D]: item i's first dims[i] rows of its seeded Gaussian [rows, D] (torch.Generator on dev), zero rows after them"""
    import torch

    k = max([1] + [int(x) for x in dims])
    if k > rows:
        raise ValueError(f"a random arm needs {k} dimensions, more than the {rows} Gaussian rows")
    out = torch.zeros(len(dims), k, D, dtype=torch.float32, device=dev)
    for i, (d_, s) in enumerate(zip(dims, seeds)):
        g = torch.Generator(device=dev).manual_seed(int(s))
        out[i, : int(d_)] = torch.randn(rows, D, generator=g, device=dev, dtype=torch.float32)[: int(d_)]
    return out


def proj_rows(x, row_of_pos, item_of_row, Q):
    """P x per position: x [n_pos, D] with row_of_pos [n_pos] (ascending, positions grouped by row), item_of_row [n_rows], Q [n_items, k, D]
    orthonormal rows (zero rows pad) -> [n_pos, D]"""
    import torch

    n_rows = int(item_of_row.shape[0])
    cnt = torch.bincount(row_of_pos, minlength=n_rows)
    P = int(cnt.max())
    start = torch.cumsum(cnt, 0) - cnt
    slot = torch.arange(x.shape[0], device=x.device) - start[row_of_pos]
    X = x.new_zeros(n_rows, P, x.shape[1])
    X[row_of_pos, slot] = x
    Qr = Q[item_of_row]
    out = torch.bmm(torch.bmm(X, Qr.transpose(1, 2)), Qr)[row_of_pos, slot]
    del X, Qr
    return out


def _p25():
    """run25_probe (its pure helpers and _mods), imported with Modal hidden (Run 25's pattern)"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import run25_probe as P25
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return P25


# ------------------------------------------------------------------------------------------------------------ the run
def _run26(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import hashlib

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    P25 = _p25()
    R2, R20, LLOP, R16 = P25._mods()
    align_idx, substitute_desc, desc_span, first_words, code_prod = P25.align_idx, P25.substitute_desc, P25.desc_span, P25.first_words, P25.code_prod
    torch.set_grad_enabled(False)
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 360))
    t_hard = float(cfg.get("t_hard", t_max + 60))
    blocks = cfg.get("blocks") or run26_blocks()
    out_dir = Path(PATHS["results"]) / "lw600" / "run26" / model_key / f"{stage}{tag}"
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

    result = {"lw600": "run26_probe", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "stage": stage, "tag": tag,
              "cfg": cfg, "t_max": t_max, "t_hard": t_hard, "load_s": t_load, "d_model": int(D), "n_layers": int(lm.n_layers),
              "lens_layers": [lens_layers[0], lens_layers[-1], len(lens_layers)], "blocks": blocks, "arms": ARMS, "nn_ks": list(NN_KS), "tau": TAU,
              "tau_cap": TAU_CAP, "eig_tol": EIG_TOL, "r26_seed": R26_SEED, "seconds": {}, "skipped": [], "log": log_lines,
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

    # ---------------------------------------------------------------- items and tokens (Run 25's helpers, copied unchanged)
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

    def run_n(cond_s: str) -> None:
        if not NS.get("ready"):
            if NS.get("setup_error"):
                raise RuntimeError(f"Part N setup failed earlier ({NS['setup_error']})")
            try:
                n_setup()
            except Exception as e:  # noqa: BLE001
                NS["setup_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                raise
        cond = parse_n26(cond_s)
        sp = cond["spec"]
        t_c = time.time()
        QB, dims = None, None
        n_bad = 0
        if sp["kind"] in ("jset", "rand"):
            QB, dims = {}, {}
            for l in cond["layers"]:
                QB[l], dims[l] = arm_basis(cond["arm"], l)
                want = [NS["DIMS"][(sp.get("match", cond["arm"]), n_, l)] for n_ in range(len(NINFO))]
                bad = [n_ for n_ in range(len(NINFO)) if dims[l][n_] != want[n_]]
                if bad:  # rank below the set size (linearly dependent atoms, or an ill-conditioned draw): recorded, not fatal
                    n_bad += len(bad)
                    result.setdefault("rank_below_size", {}).setdefault(cond_s, {})[str(l)] = {NINFO[n_]["id"]: [dims[l][n_], want[n_]] for n_ in bad}
        t_b = time.time() - t_c
        static = static_diag(cond["arm"], cond["layers"], QB)
        stats: dict = {}
        nkeys = [r["key"] for r in NROWS]
        o = run_rows(nkeys, n_builder(cond, stats, QB), gen={"prod": (PROD_MAX, lambda txt, r: R20.state_done(txt, 1))}, deadline=t_hard, tab=NROWS,
                     reader=read_n)
        bkeys = [inf["rows"]["br"] for inf in NINFO]
        on = run_rows(bkeys, n_builder(cond, None, QB), gen={"name": (NAME_MAX, lambda txt, r: R16.gen_done(txt, NINFO[r["item"]]["nw"]))}, deadline=t_hard,
                      tab=NROWS, reader=read_n, kind_of={k: "name" for k in bkeys})
        per = n_record(o, on)
        result["partN"]["conds"][cond_s] = per
        result["partN"]["norms"][cond_s] = stats
        result["partN"]["static"][cond_s] = static
        if dims is not None:
            result["partN"]["dims"][cond_s] = {inf["id"]: [int(dims[l][n_]) for l in cond["layers"]] for n_, inf in enumerate(NINFO)}
        if any(v.get("stop") == "t_hard" for v in list(o.values()) + list(on.values())):
            result["skipped"].append([cond_s, "generation steps after t_hard"])
        cl = NS["clean"]
        rel = [v[str(l)][0] for v in stats.values() for l in cond["layers"] if str(l) in v]
        en = [static["x"][str(l)][2] for l in cond["layers"]]
        dmx = [x for v in static["dm_share"].values() for x in v.values()]
        dim_s = (f"{np.mean([np.mean(v) for v in dims.values()]):.1f}" if dims else "d_model" if cond["arm"] == "full"
                 else f"{np.mean([len(inf['S_B']) for inf in NINFO]):.1f}")
        result["seconds"].setdefault("conds", {})[cond_s] = time.time() - t_c
        log(f"{cond_s}: production f(B) {np.mean([v['prod_code'] == 'fB' for v in per.values()]):.3f} (clean {np.mean([v['prod_code'] == 'fB' for v in cl.values()]):.3f}), "
            f"naming {np.mean([v['name'] for v in per.values()]):.3f} (clean {np.mean([v['name'] for v in cl.values()]):.3f}), BR top B "
            f"{np.mean([v['br_top_B'] for v in per.values()]):.3f}; removed / ||h|| {np.mean(rel) if rel else float('nan'):.4f}; dim {dim_s} (rank below size {n_bad}); clean deviation "
            f"energy inside {np.mean(en):.3f}; N-DM direction inside {np.mean(dmx) if dmx else float('nan'):.3f} ({time.time() - t_c:.0f}s, bases {t_b:.0f}s)")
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


# ======================================================================================================= Modal app (Run 25's image, Run 26's files)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP26", "lw600-r26"))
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
        .add_local_file(str(_HERE.parent / "run25_probe.py"), f"{CODE}/run25_probe.py")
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
                  timeout=8 * 60, startup_timeout=150, memory=98304, cpu=8, scaledown_window=2)
    def run26(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        """Run 26: Part N with B's J neighbourhoods (one container)"""
        return _run26(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
