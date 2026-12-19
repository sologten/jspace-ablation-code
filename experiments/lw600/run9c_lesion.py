"""lw600 Run 9c. The readout-safe lesion: text flips, dose, preferences. Qwen3.6-27B, band 29-59, class means cross-fitted on each
readout's own prompts (as Run 9a; the texts use their own cross-fitted means, as Runs 4 and 7).

Conditions
  clean
  topk_mean_pos|k  (Jin_k) in-support J lesion h <- h - P_A (h - mu), A the top-k J atoms at every real position of the band, the
                   intact top-10 next tokens excluded (the standard skip rule). k 10 runs Run 2's R2._mean_edit unchanged. k 30 and
                   100 run _jin_edit_u, the same edit with each distinct atom computed once per call (checked against R2._mean_edit
                   at the start of the run)
  rs|k             (Jin_k_rs) READOUT-SAFE, Run 9a's rule: the top-M readout candidates (valid vocabulary, intact top-10 excluded)
                   minus every candidate whose J atom has cosine >= tau with the J atom of any intact top-10 next token. The first k
                   survivors in readout order are reset in support. Missing slots stay empty and are counted. tau = Run 9a's value.
                   M = 256 (k 10, as Run 9a), 768 (k 30), 1024 (k 100). _rs_edit_u computes each cosine row and each atom once per
                   distinct token per call (checked against Run 9a's _rs_edit at the start of the run)
Stages, in cfg["order"]. A (condition, readout) unit is skipped once the container has run cfg["t_max"] seconds (logged)
  text      flip rate of the greedy next token on Run 4's 300 ordinary texts (Run 7's code) and mean ||delta||/||h||, Jin10 and
            rs|k10
  dose_rs   clean, rs|k30, rs|k100 on fcloze_sh and fab (48 single-hop facts, Run 4's loop) and Run 5's battery: NAME greedy 6
            tokens with the step-0 readout, RECOG, PROP (167 items, Run 5's loop)
  prefs     clean, rs|k10 on pab (Study C's 300 default pairs, both orders) and ind_CHOICE (Paper A's induced preferences)
  dose_jin  topk_mean_pos|k30 and |k100 on the dose readouts
  dose_k10  topk_mean_pos|k10 and rs|k10 on the dose readouts
Reuses Run 2, 4, 5 and 9a (shipped unchanged, imported without their apps). Results go to the volume paperA-results under
/lw600/run9c/<model>/<stage><tag>/results.json and are returned.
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
ITEMS_REL = "experiments/lw600/data/anomia_items_v1.json"
REF = "/root/lw600_ref"
CODE = "/root/lw600_code"
ITEMS_PATH = "/root/lw600_items/anomia_items_v1.json"
H100_USD_PER_HOUR = 3.95
EK, N_SH = 10, 48
TAU9A = 0.4337577149271965
M_OF = {10: 256, 30: 768, 100: 1024}
DOSE_FIXED, PREF_FIXED = ["fcloze_sh", "fab"], ["pab", "ind_CHOICE"]
STREAMS9C = {"a_name": 90, "a_recog": 91, "a_prop": 92}
TEXT_SMOKE_N = 24
ORDER = ["text", "dose_rs", "dose_jin", "prefs", "prefs_clean", "dose_k10"]
EQUIV_MAX_SHARE = 0.05  # single-layer check: share of positions whose delta differs by more than 1e-3 (relative) from the reference
EQUIV_MAX_MEDIAN = 1e-4


def C9c(mode, k=None):
    return {"mode": mode, "k": k, "seed": None, "band": "main", "rank": None}


CLEAN = C9c("clean")
JIN = {k_: C9c("topk_mean_pos", k_) for k_ in (10, 30, 100)}
RS = {k_: C9c("rs", k_) for k_ in (10, 30, 100)}
STAGES = {"text": [JIN[10], RS[10]], "dose_rs": [CLEAN, RS[30], RS[100]], "dose_jin": [JIN[30], JIN[100]], "prefs": [RS[10]],
          "prefs_clean": [CLEAN], "dose_k10": [JIN[10], RS[10]]}
LABEL9C = {"clean": "clean", **{f"topk_mean_pos|k{k_}": f"Jin{k_}" for k_ in (10, 30, 100)}, **{f"rs|k{k_}": f"Jin{k_}_rs" for k_ in (10, 30, 100)}}


def cname9c(c: dict) -> str:
    return "clean" if c["mode"] == "clean" else f"{c['mode']}|k{c['k']}"


def _mods():
    """Run 2, 4, 5 and 9a modules, imported with Modal hidden"""
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_anomia as R5
        import lesion_answers as R4
        import lesion_formats as R2
        import run9a_lesion as R9A
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4, R5, R9A


def _sc_of(M: int) -> int:
    """positions per super-chunk: about 1M candidate slots, a multiple of 512 (so readout chunks match Run 2 and Run 9a)"""
    return max(512, ((1 << 20) // int(M)) // 512 * 512)


def _span_u(ops, layer: int, x, ids, ok, rm_chunk: int = 128, uchunk: int = 4096):
    """P_A x per row, A the unit J atoms of ids [n, k] (rows where ok is False are zero), each distinct atom computed once"""
    import torch
    from jsp import interv

    u, inv = torch.unique(ids, return_inverse=True)
    Au = torch.cat([ops.atoms(layer, u[i : i + uchunk]) for i in range(0, u.numel(), uchunk)])
    out = torch.empty_like(x)
    for s in range(0, x.shape[0], rm_chunk):
        A = Au[inv[s : s + rm_chunk]]
        if ok is not None:
            A = A * ok[s : s + rm_chunk, :, None].float()
        out[s : s + rm_chunk] = interv._remove_span(x[s : s + rm_chunk], A)
    return out


def _bad_u(ops, cand, ex, tau: float, JJ, norms, uchunk: int = 4096):
    """bad[p, m] = max_t cos(a_cand[p, m], a_ex[p, t]) >= tau, Run 9a's cosine W_g[v] J J^T W_g[t]^T / (|a_v| |a_t|), one row per
    distinct candidate and one column per distinct excluded token"""
    import torch

    ue, ie = torch.unique(ex, return_inverse=True)
    Ye = torch.cat([((ops.W[ue[i : i + uchunk]].float() * ops.g) @ JJ) / norms[ue[i : i + uchunk]][:, None] for i in range(0, ue.numel(), uchunk)])
    YeT = Ye.T.contiguous()
    del Ye
    uc, ic = torch.unique(cand, return_inverse=True)
    bu = torch.empty(uc.numel(), ue.numel(), dtype=torch.bool, device=cand.device)
    for i in range(0, uc.numel(), uchunk):
        Wc = ops.W[uc[i : i + uchunk]].float() * ops.g
        bu[i : i + uchunk] = ((Wc @ YeT) / norms[uc[i : i + uchunk]][:, None]) >= tau
        del Wc
    flat = bu.reshape(-1)
    base = ic * ue.numel()
    bad = torch.zeros(cand.shape, dtype=torch.bool, device=cand.device)
    for e in range(ex.shape[1]):
        bad |= flat[base + ie[:, e : e + 1]]
    return bad


def _jin_edit_u(ops, R2, layer: int, k: int, mask, exclude, mu_l, cls, fo, *, stats=None, pos_chunk: int = 512, rm_chunk: int = 128,
                sc: int = 4096):
    """Run 2's topk_mean_pos edit (R2._mean_edit) with the J atoms of each call computed once per distinct token (per sc positions,
    a multiple of Run 2's readout chunk of 512)"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        delta = torch.empty_like(h)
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
            delta[a0:a1] = _span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids, None, rm_chunk)
            del ids
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _rs_edit_u(ops, R2, layer: int, k: int, M: int, mask, exclude, mu_l, cls, fo, tau: float, JJ, norms, *, stats=None, pst=None,
               pos_chunk: int = 128, rm_chunk: int = 128):
    """READOUT-SAFE in-support J lesion (Run 9a's _rs_edit without its reference Jin10 delta), distinct tokens computed once.
    pst[layer] accumulates positions, atoms used, positions with fewer than k atoms, standard top-k atoms dropped, depth (1 +
    readout rank of the last atom used)"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        sc = _sc_of(M)
        delta = torch.empty_like(h)
        rec = [0.0, 0.0, 0.0, 0.0, 0.0]
        for a0 in range(0, n, sc):
            a1 = min(n, a0 + sc)
            m = a1 - a0
            cand = torch.empty(m, M, dtype=torch.long, device=dv)
            for s in range(a0, a1, pos_chunk):
                e_ = min(a1, s + pos_chunk)
                z = ops.readout(h[s:e_], layer)
                z[:, ~ops.valid] = float("-inf")
                z.scatter_(1, exa[s:e_], float("-inf"))
                cand[s - a0 : e_ - a0] = z.topk(M, dim=-1).indices
                del z
            bad = _bad_u(ops, cand, exa[a0:a1], tau, JJ, norms)
            rank = torch.arange(M, device=dv).expand(m, M)
            pick = torch.where(bad, rank + M, rank).topk(k, dim=-1, largest=False).indices
            ok = ~bad.gather(1, pick)
            ids = cand.gather(1, pick)
            delta[a0:a1] = _span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids, ok, rm_chunk)
            if pst is not None:
                used = ok.sum(-1)
                rec[0] += m
                rec[1] += float(used.sum())
                rec[2] += float((used < k).sum())
                rec[3] += float(bad[:, :k].sum())
                rec[4] += float(((pick + 1) * ok).max(-1).values.sum())
            del cand, bad, rank, pick, ok, ids
        if pst is not None:
            r = pst.setdefault(int(layer), [0.0, 0.0, 0.0, 0.0, 0.0])
            for i_ in range(5):
                r[i_] += rec[i_]
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _pst9c(pst: dict, k: int) -> dict:
    t = [sum(v[i] for v in pst.values()) for i in range(5)]
    n = max(t[0], 1.0)
    return {"atoms_used_mean": t[1] / n, "share_short": t[2] / n, "positions_short": t[2], "std_topk_dropped_mean": t[3] / n,
            "depth_mean": t[4] / n, "n_position_layers": t[0], "k": k}


def _run9c(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4, R5, R9A = _mods()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    tau = float(cfg.get("tau", TAU9A))
    Mk = {int(k_): int(v) for k_, v in (cfg.get("M") or M_OF).items()}
    t_max = float(cfg.get("t_max", 960))
    order = list(cfg.get("order") or ORDER)
    out_path = Path("/results") / "lw600" / "run9c" / model_key / f"{stage}{tag}" / "results.json"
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
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    cid = T.choice_ids(lm)
    eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(lm.tok.pad_token_id)
    items = json.load(open(ITEMS_PATH))["items"]
    idx_run = R5.smoke_idx(len(items)) if smoke else list(range(len(items)))
    result = {"lw600": "run9c_rs_dose", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": band, "stage": stage,
              "tag": tag, "cfg": cfg, "tau": tau, "M": Mk, "t_max": t_max, "order": order, "stages": {s: [cname9c(c) for c in STAGES[s]] for s in order},
              "labels": LABEL9C, "items": {"sha256": R5.items_sha(ITEMS_PATH), "idx_run": idx_run}, "equiv": {}, "text": {}, "sets": {}, "anomia": {},
              "removed": {}, "exempt": {}, "seconds": {}, "skipped": [], "log": log_lines,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def class_means(prompts, fold, mt, mr):
        """Pass 1 of run_multimodel_jabl.run_set (as Runs 1 to 9a)"""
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

    JJ = {}

    def jj(l):
        if l not in JJ:
            Jm = ops.J(l).float()
            JJ[l] = (Jm @ Jm.T).contiguous()
        return JJ[l]

    def make_edits(c, S, b, rows_idx, stats, exclude, pst=None):
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.as_tensor(1 - np.asarray(S["fold"])[rows_idx], device=dev)
        k = int(c["k"])
        MU = S["MU"]
        if c["mode"] == "rs":
            return [(l, _rs_edit_u(ops, R2, l, k, Mk[k], attn, exclude, MU[l], cls, fo, tau, jj(l), ops.atom_norms(l), stats=stats, pst=pst))
                    for l in band]
        if k == 10:
            return [(l, R2._mean_edit(ops, l, k, attn, exclude, "topk_mean_pos", MU[l], cls, fo, seed=0, stats=stats)) for l in band]
        return [(l, _jin_edit_u(ops, R2, l, k, attn, exclude, MU[l], cls, fo, stats=stats)) for l in band]

    # ---------------------------------------------------------------- text set (Run 7's), its cross-fitted means and references
    TX = R4.TEXT
    pool_tasks = json.load(open("/root/data/taskpool.json"))["tasks"]
    cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())
    if smoke:
        pick = pick[:TEXT_SMOKE_N]
    TS = {"prompts": [pool_tasks[i]["text"] for i in pick], "fold": np.arange(len(pick)) % 2}
    TS["MU"] = class_means(TS["prompts"], TS["fold"], TX["mt"], TX["mr"])
    bl = token_batches(lm, TS["prompts"], max_tokens=TX["mt"], max_rows=TX["mr"])
    ref = []
    for bi, bidx in enumerate(bl):
        b = lm.encode([TS["prompts"][i] for i in bidx])
        ref.append((C.clean_top_tokens(lm, b, R2.EK).cpu(), S2._top1_all(lm, b).cpu()))
        del b
    for l in band:
        ops.atom_norms(l)
        jj(l)
    result["text"] = {"n": len(pick), "names_first": [str(pool_tasks[i]["id"]) for i in pick[:5]], "flip": {}}
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag}; tau {tau:.4f}, M {Mk}, t_max {t_max:.0f}s, order {order}; "
        f"text means and references of {len(pick)} texts, atom norms and J J^T done")

    # ---------------------------------------------------------------- equivalence checks
    # (a) single layer, deterministic, the abort criterion: one fp32 residual (a clean pass captured at three band layers, 8 texts)
    #     through the reference and the new edit; per position ||delta_new - delta_ref|| / ||delta_ref||. Both sides use the same
    #     readout chunks (Run 9a's 128, Run 2's 512), so they see identical readouts. Abort if the median exceeds 1e-4 or more than
    #     5% of positions differ by more than 1e-3 (fp32 cosines within ~1e-6 of tau, and near-zero deltas, can differ legitimately)
    # (b) full forward on 4 texts, information only: top-1 agreement at every position, new vs reference, and the reference against
    #     itself with another readout chunk (bf16 rounding differences change later atom choices: the noise floor)
    if cfg.get("equiv", True):
        t0 = time.time()
        ii = list(range(min(8, len(TS["prompts"]))))
        b = lm.encode([TS["prompts"][i] for i in ii])
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.as_tensor(1 - TS["fold"][ii], device=dev)
        ex = C.clean_top_tokens(lm, b, R2.EK)
        Lc = [band[0], band[len(band) // 2], band[-1]]
        caps = lm.run(b, capture=Lc).acts
        eq = {"n_positions_single": int(attn.sum()), "layers": Lc, "single": {}, "forward": {}}

        def dcmp(f1, f2, x):
            d1, d2 = x - f1(x), x - f2(x)
            n1 = d1[attn].norm(dim=-1)
            rel = (d1 - d2)[attn].norm(dim=-1) / n1.clamp_min(1e-12)
            return {"rel_median": float(rel.median()), "rel_max": float(rel.max()), "share_gt_1e-3": float((rel > 1e-3).float().mean()),
                    "delta_over_h": float((n1 / x[attn].norm(dim=-1)).mean())}

        with torch.no_grad():
            for l in Lc:
                x = caps[l].float()
                for k in sorted(Mk):
                    f1 = R9A._rs_edit(ops, R2, l, k, attn, ex, TS["MU"][l], cls, fo, tau, jj(l), ops.atom_norms(l), b.lengths, M=Mk[k])
                    f2 = _rs_edit_u(ops, R2, l, k, Mk[k], attn, ex, TS["MU"][l], cls, fo, tau, jj(l), ops.atom_norms(l))
                    eq["single"][f"rs|k{k}@L{l}"] = dcmp(f1, f2, x)
                    torch.cuda.empty_cache()
                for k in (30, 100):
                    f1 = R2._mean_edit(ops, l, k, attn, ex, "topk_mean_pos", TS["MU"][l], cls, fo, seed=0)
                    f2 = _jin_edit_u(ops, R2, l, k, attn, ex, TS["MU"][l], cls, fo)
                    eq["single"][f"topk_mean_pos|k{k}@L{l}"] = dcmp(f1, f2, x)
                del x
        del caps, b
        b4 = lm.encode([TS["prompts"][i] for i in ii[:4]])
        at4 = b4.attn.bool()
        cl4 = R2._position_classes(at4)
        fo4 = torch.as_tensor(1 - TS["fold"][ii[:4]], device=dev)
        ex4 = C.clean_top_tokens(lm, b4, R2.EK)
        np4 = float(at4.sum())
        eq["n_positions_forward"] = int(np4)

        def agree(e1, e2, s1, s2):
            ta = time.time()
            a1 = S2._top1_all(lm, b4, e1)
            tb = time.time()
            a2 = S2._top1_all(lm, b4, e2)
            tc = time.time()
            return {"agree_top1": float(((a1 == a2) & at4).sum()) / np4, "removed_ref": float(np.mean([np.mean(v) for v in s1.values()])),
                    "removed_new": float(np.mean([np.mean(v) for v in s2.values()])), "sec_ref": tb - ta, "sec_new": tc - tb}

        for k in sorted(Mk):
            s1, s2 = {}, {}
            e1 = [(l, R9A._rs_edit(ops, R2, l, k, at4, ex4, TS["MU"][l], cl4, fo4, tau, jj(l), ops.atom_norms(l), b4.lengths, M=Mk[k], stats=s1))
                  for l in band]
            e2 = [(l, _rs_edit_u(ops, R2, l, k, Mk[k], at4, ex4, TS["MU"][l], cl4, fo4, tau, jj(l), ops.atom_norms(l), stats=s2)) for l in band]
            eq["forward"][f"rs|k{k}"] = agree(e1, e2, s1, s2)
            torch.cuda.empty_cache()
        for k in (30, 100):
            s1, s2 = {}, {}
            e1 = [(l, R2._mean_edit(ops, l, k, at4, ex4, "topk_mean_pos", TS["MU"][l], cl4, fo4, seed=0, stats=s1)) for l in band]
            e2 = [(l, _jin_edit_u(ops, R2, l, k, at4, ex4, TS["MU"][l], cl4, fo4, stats=s2)) for l in band]
            eq["forward"][f"topk_mean_pos|k{k}"] = agree(e1, e2, s1, s2)
        s1, s2 = {}, {}
        e1 = [(l, R2._mean_edit(ops, l, 30, at4, ex4, "topk_mean_pos", TS["MU"][l], cl4, fo4, seed=0, stats=s1)) for l in band]
        e2 = [(l, R2._mean_edit(ops, l, 30, at4, ex4, "topk_mean_pos", TS["MU"][l], cl4, fo4, seed=0, stats=s2, pos_chunk=256)) for l in band]
        eq["forward"]["noise_floor_topk_mean_pos|k30_chunk512_vs_256"] = agree(e1, e2, s1, s2)
        del b4
        torch.cuda.empty_cache()
        eq["seconds"] = time.time() - t0
        result["equiv"] = eq
        bad_eq = {k_: v for k_, v in eq["single"].items() if v["rel_median"] > EQUIV_MAX_MEDIAN or v["share_gt_1e-3"] > EQUIV_MAX_SHARE}
        log("equivalence, single layer (median / max relative delta difference, share > 1e-3): " + ", ".join(
            f"{k_} {v['rel_median']:.1e}/{v['rel_max']:.1e}/{v['share_gt_1e-3']:.4f}" for k_, v in eq["single"].items()))
        log("equivalence, full forward (top-1 agreement, seconds new vs reference): " + ", ".join(
            f"{k_} {v['agree_top1']:.4f} ({v['sec_new']:.1f}s vs {v['sec_ref']:.1f}s)" for k_, v in eq["forward"].items()))
        save()
        if bad_eq:
            raise RuntimeError(f"equivalence check failed: {bad_eq}")

    def over() -> bool:
        return time.time() - t_start > t_max

    # ---------------------------------------------------------------- loops (Run 7's flip, Run 4's fixed sets, Run 5's anomia sets)
    def flip(c):
        ag, rem, pst = [], [], {}
        for bi, bidx in enumerate(bl):
            b = lm.encode([TS["prompts"][i] for i in bidx])
            st: dict = {}
            eds = make_edits(c, TS, b, bidx, st, ref[bi][0].to(dev), pst=pst if c["mode"] == "rs" else None)
            top = S2._top1_all(lm, b, eds)
            attn = b.attn.bool()
            ag += (((top == ref[bi][1].to(dev)) & attn).sum(1).float() / attn.sum(1).float()).tolist()
            if st:
                rem.append(float(np.mean([np.mean(v) for v in st.values()])))
            del b
            torch.cuda.empty_cache()
        return {"flip": 1 - float(np.mean(ag)), "removed": float(np.mean(rem)) if rem else None, "rs": _pst9c(pst, int(c["k"])) if pst else None}

    def read_rows(S, b, eds, rows_idx):
        """Run 4's read_rows (cloze, ab, choice branches)"""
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
            if kind == "cloze":
                t, f = S["meta"]["tgt"][i], S["meta"]["foil"][i]
                tl = lg[j, t]
                out.append({"t_logit": float(tl), "f_logit": float(lg[j, f]), "t_logp": float(lp[j, t]), "f_logp": float(lp[j, f]),
                            "pred": top, "rank": int((lg[j] > tl).sum()) + 1})
            elif kind == "ab":
                la, lb_ = torch.logsumexp(lg[j, AB["A"]], 0), torch.logsumexp(lg[j, AB["B"]], 0)
                out.append({"z": float(la - lb_), "mass": float(lp[j, AB["A"] + AB["B"]].exp().sum()), "top": top})
            else:
                raise KeyError(kind)
        return out

    def batch_of(live, seqs):
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(live), L), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def read0(S, i, lg):
        """Run 5's step-0 readout"""
        top = int(lg.argmax())
        if S["read"] == "name":
            g = S["gold"][i]
            keep = torch.ones(lg.shape[0], dtype=torch.bool, device=lg.device)
            keep[torch.as_tensor(g, dtype=torch.long, device=lg.device)] = False
            return {"margin": float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[keep], 0)), "top": top, "top_gold": int(top in set(g))}
        la, lb = torch.logsumexp(lg[AB["A"]], 0), torch.logsumexp(lg[AB["B"]], 0)
        return {"z": float(la - lb), "mass": float(lg.log_softmax(-1)[ABI].exp().sum()), "top": top}

    def run_set(c, S, max_new, pst):
        """Run 5's loop: greedy, the edit at every real position of every step, exclusion recomputed each step"""
        out, rem = {}, [0.0, 0]
        for ci, ch in enumerate(token_batches(lm, S["prompts"], max_tokens=12000 if max_new == 1 else 8000, max_rows=64)):
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch}
            start = {i: len(seqs[i]) for i in ch}
            live = list(ch)
            for step in range(max_new):
                if not live:
                    break
                b = batch_of(live, seqs)
                st: dict = {}
                eds = [] if c["mode"] == "clean" else make_edits(c, S, b, live, st if step == 0 else None, C.clean_top_tokens(lm, b, R2.EK),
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
                for i in ch:
                    out[i]["text"] = lm.tok.decode(seqs[i][start[i]:], skip_special_tokens=True).strip()
            torch.cuda.empty_cache()
        return out, (rem[0] / rem[1] if rem[1] else None)

    def run_fixed(c, c_, sn, S):
        t_s = time.time()
        vals, rem, pst = {}, [0.0, 0], {}
        for group in S["batches"]:
            for stream, bi, rows_idx in group:
                b = lm.encode([S["prompts"][i] for i in rows_idx])
                if (stream, bi) not in S["excl"]:
                    S["excl"][(stream, bi)] = C.clean_top_tokens(lm, b, R2.EK).cpu()
                stats: dict = {}
                eds = [] if c["mode"] == "clean" else make_edits(c, S, b, rows_idx, stats, S["excl"][(stream, bi)].to(dev),
                                                                    pst=pst if c["mode"] == "rs" else None)
                for r_, o_ in zip(rows_idx, read_rows(S, b, eds, rows_idx)):
                    vals[int(r_)] = o_
                if stats:
                    rem[0] += float(np.mean([float(np.mean(v)) for v in stats.values() if v])) * len(rows_idx)
                    rem[1] += len(rows_idx)
                del b
            torch.cuda.empty_cache()
        bad = [i for i, o in vals.items() if any(isinstance(x, float) and not np.isfinite(x) for x in o.values())]
        if bad:
            raise RuntimeError(f"non-finite outputs in {sn} {c_} rows {bad[:5]}")
        result["sets"][sn]["conds"][c_] = {str(i): o for i, o in sorted(vals.items())}
        result["removed"].setdefault(c_, {})[sn] = (rem[0] / rem[1]) if rem[1] else None
        result["seconds"].setdefault(c_, {})[sn] = time.time() - t_s
        if pst:
            result["exempt"].setdefault(c_, {})[sn] = _pst9c(pst, int(c["k"]))

    def run_anom(c, c_, sn, S):
        t_s = time.time()
        pst = {}
        out, rm = run_set(c, S, 6 if sn == "a_name" else 1, pst if c["mode"] == "rs" else None)
        if sn == "a_name":
            for i, o in out.items():
                it = items[S["rows"][i]["item"]]
                o["first"] = R5.first_word(o["text"])
                o["correct"] = int(R5.name_correct(o["text"], it["accept"]))
        result["anomia"][sn]["conds"][c_] = {str(i): o for i, o in sorted(out.items())}
        result["removed"].setdefault(c_, {})[sn] = rm
        result["seconds"].setdefault(c_, {})[sn] = time.time() - t_s
        if pst:
            result["exempt"].setdefault(c_, {})[sn] = _pst9c(pst, int(c["k"]))

    # ---------------------------------------------------------------- readout sets, built when a stage first needs them
    built: dict = {}

    def fixed_sets(names):
        new = [sn for sn in names if sn not in built]
        if new:
            sets, _, _, _, _ = R2._build_sets(lm, model_key, "smoke" if smoke else "run", new)
            if "fab" in sets:
                rows = sets["fab"]["meta"]["rows"]
                sets["fab"]["groups"] = [(g, [i for i in idx if rows[i]["fact"] < N_SH]) for g, idx in sets["fab"]["groups"]]
            for sn, S in sets.items():
                S["mt"], S["mr"] = R2.BATCH["ind" if sn.startswith("ind_") else sn]
                S["MU"] = class_means(S["prompts"], S["fold"], S["mt"], S["mr"])
                S["batches"] = []
                for stream, idx in S["groups"]:
                    sub = [S["prompts"][i] for i in idx]
                    S["batches"].append([(stream, bi, [idx[j] for j in bidx]) for bi, bidx in enumerate(token_batches(lm, sub, max_tokens=S["mt"], max_rows=S["mr"]))])
                S["excl"] = {}
                result["sets"][sn] = {"read": S["read"], "n_prompts": len(S["prompts"]), "groups": [[g, idx] for g, idx in S["groups"]], "meta": S["meta"],
                                      "conds": {}, "example": S["prompts"][S["groups"][0][1][0]][-300:]}
                built[sn] = S
            log(f"sets {new} built, class means done")
        return {sn: built[sn] for sn in names}

    def anom_sets():
        if "a_name" not in built:
            b5 = R5.build_sets(lm, R2, items, idx_run, AB)
            for sn, key in (("a_name", "name"), ("a_recog", "recog"), ("a_prop", "prop")):
                S = b5[key]
                S["MU"] = class_means(S["prompts"], S["fold"], 12000, 64)
                result["anomia"][sn] = {"read": S["read"], "rows": S["rows"], "conds": {}, "example": S["prompts"][0][-300:]}
                built[sn] = S
            log("battery sets built, class means done")
        return {sn: built[sn] for sn in ("a_name", "a_recog", "a_prop")}

    # ---------------------------------------------------------------- stages
    for stg in order:
        conds = STAGES[stg]
        if over():
            for c in conds:
                result["skipped"].append([stg, cname9c(c), "all"])
            log(f"stage {stg} skipped (t_max)")
            continue
        if stg == "text":
            t0 = time.time()
            for c in conds:
                c_ = cname9c(c)
                if over():
                    result["skipped"].append([stg, c_, "text"])
                    continue
                t_c = time.time()
                result["text"]["flip"][c_] = flip(c)
                result["seconds"].setdefault(c_, {})["text"] = time.time() - t_c
                save()
            result["text"]["seconds"] = time.time() - t0
            log("text flips: " + "; ".join(f"{k_} flip {v['flip']:.4f} removed {v['removed']:.4f}" + (f" atoms used {v['rs']['atoms_used_mean']:.2f}" if v["rs"] else "")
                                         for k_, v in result["text"]["flip"].items()))
            continue
        prefs = stg.startswith("prefs")
        fx = fixed_sets(PREF_FIXED if prefs else DOSE_FIXED)
        an = {} if prefs else anom_sets()
        save()
        for c in conds:
            c_ = cname9c(c)
            t_c = time.time()
            for sn, S in list(fx.items()) + list(an.items()):
                if over():
                    result["skipped"].append([stg, c_, sn])
                    continue
                if sn in result["sets"] and c_ in result["sets"][sn]["conds"]:
                    continue
                if sn in result["anomia"] and c_ in result["anomia"][sn]["conds"]:
                    continue
                (run_fixed if sn in fx else run_anom)(c, c_, sn, S)
                save()
            nm = result["anomia"].get("a_name", {}).get("conds", {}).get(c_)
            ex_ = result["exempt"].get(c_, {})
            log(f"{stg} {c_}: {time.time() - t_c:.0f}s" + (f", NAME greedy {np.mean([o['correct'] for o in nm.values()]):.3f}" if nm else "")
                + (", rs atoms used " + ", ".join(f"{sn} {v['atoms_used_mean']:.2f}" for sn, v in ex_.items()) if ex_ else ""))
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {len(result['skipped'])}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 9a's image + Run 9a's module)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP9C", "lw600-run9c"))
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
        .add_local_file(str(_HERE.parent / "run9a_lesion.py"), f"{CODE}/run9a_lesion.py")
        .add_local_file(str(WS / ITEMS_REL), ITEMS_PATH)
    )
    for _mk in ("qwen27",):
        _img = _img.add_local_file(str(WS / "paper_A" / "results" / f"{_mk}_necessity_disc.json"), f"{REF}/{_mk}_necessity_disc.json")
        _img = _img.add_local_file(str(WS / "paper_A" / "data" / f"mu_{_mk}.npy"), f"{REF}/mu_{_mk}.npy")
        for _s in range(4):
            _img = _img.add_local_file(str(V1 / "results" / "raw" / _mk / "jablate" / "default" / f"raw_s{_s}of4.npz"), f"{REF}/studyc/{_mk}/raw_s{_s}of4.npz")
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=23 * 60, startup_timeout=1200, memory=98304, cpu=8)
    def run9c(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run9c(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
