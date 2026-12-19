"""lw600 Run 9a. Four checks from blind review, Qwen3.6-27B, band 29-59, k 10, class means cross-fitted on each readout's own
prompts (Jin10_neutral is added when cfg["neutral"] is set).

1) READOUT-SAFE lesion, rs|k10 (Jin10_rs). Jin10's candidate list (J-lens readout, valid vocabulary, the intact top-10 next
   tokens excluded) minus every candidate whose J atom has cosine >= tau with the J atom of any of the intact top-10 next
   tokens at that position; the top 10 survivors are reset in support, h <- h - P_A (h - mu). Candidates are the top 256 by
   readout; if fewer than 10 survive, the missing slots are left empty (counted). cosine(a_v, a_t) = W_g[v] J J^T W_g[t]^T /
   (|a_v| |a_t|), a = (W[v] g) J (LensOps.atoms before normalization). tau = midpoint of two medians over the band layers:
   cosine between the single-token case, plural and leading-space variants of the same battery name, and between the first
   variants of unrelated names (item x with item x + n/2). Logged per position: ||delta_rs|| / ||delta_Jin10|| (the share of the
   Jin10 lesion removed) and how many of Jin10's 10 atoms are dropped. Readouts: fcloze_sh and fab (48 single-hop facts, Run 4's
   loop) and Run 5's battery NAME (greedy 6 tokens + step 0), RECOG, PROP
2) RUNNER-UP (clean_ban). Intact model, NAME with the first-token ids of every accept form (R2._first_ids(accept), Run 5's gold
   ids) set to -inf at every decoding step; the intact-model judge types every answer
3) HARD FOIL. RECOG with the foil = Jin10's own real-word wrong answer (Run 5, cfg["hard"] = [[item, word]]), both orders,
   clean and Jin10
4) FEELING OF KNOWING. KNOW on the 167 battery items plus 80 fictional descriptions (data/run9a_fictional_v1.json) in one
   set, both orders, clean, Jin10 and dis s0 (k_d from cfg)
Reuses Run 2, Run 4 and Run 5 (shipped unchanged, imported without their apps). Results go to the volume paperA-results under
/lw600/run9a/<model>/<stage><tag>/results.json and are returned.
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
FICT_REL = "experiments/lw600/data/run9a_fictional_v1.json"
REF = "/root/lw600_ref"
CODE = "/root/lw600_code"
ITEMS_PATH = "/root/lw600_items/anomia_items_v1.json"
FICT_PATH = "/root/lw600_items/run9a_fictional_v1.json"
H100_USD_PER_HOUR = 3.95
K, M_CAND, N_SH = 10, 256, 48
OLD9 = ["fcloze_sh", "fab"]
STREAMS9 = {"a_name": 90, "a_recog": 91, "a_prop": 92, "hard": 93, "fok": 94}


def C9(mode, k=None, seed=None, mu="own", ban=False):
    return {"mode": mode, "k": k, "seed": seed, "band": "main", "rank": None, "mu": mu, "ban": ban}


CLEAN, BAN = C9("clean"), C9("clean", ban=True)
JIN, JIN_N, RS, DIS0 = C9("topk_mean_pos", K), C9("topk_mean_pos", K, mu="text"), C9("rs", K), C9("dis_basis", None, 0)
LABEL9 = {"clean": "clean", "clean_ban": "clean_ban", "topk_mean_pos|k10": "Jin10", "topk_mean_pos|k10|textmeans": "Jin10_neutral",
          "rs|k10": "Jin10_rs", "dis_basis|s0": "dis s0"}


def cname9(c: dict) -> str:
    if c["mode"] == "clean":
        return "clean_ban" if c["ban"] else "clean"
    if c["mode"] == "rs":
        return "rs|k10"
    if c["mode"] == "dis_basis":
        return f"dis_basis|s{c['seed']}"
    return "topk_mean_pos|k10" + ("|textmeans" if c["mu"] == "text" else "")


def plan9(c: dict, sn: str):
    """new tokens for this condition and set (1 = next-token readout), None = not run"""
    n = cname9(c)
    gen = 6 if sn == "a_name" else 1
    if n == "clean_ban":
        return 6 if sn == "a_name" else None
    if n in ("clean", "topk_mean_pos|k10", "topk_mean_pos|k10|textmeans"):
        return gen
    if n == "rs|k10":
        return gen if sn in ("fcloze_sh", "fab", "a_name", "a_recog", "a_prop") else None
    if n == "dis_basis|s0":
        return 1 if sn == "fok" else None
    raise KeyError(n)


def _mods():
    d = CODE if os.path.isdir(CODE) else str(_HERE.parent)
    if d not in sys.path:
        sys.path.insert(0, d)
    real = sys.modules.get("modal")
    sys.modules["modal"] = None
    try:
        import lesion_anomia as R5
        import lesion_answers as R4
        import lesion_formats as R2
    finally:
        if real is not None:
            sys.modules["modal"] = real
        else:
            sys.modules.pop("modal", None)
    return R2, R4, R5


def _rs_edit(ops, R2, layer: int, k: int, mask, exclude, mu_l, cls, fo, tau: float, JJ, norms, lengths, *, M: int = M_CAND, stats=None,
             pst=None, pos_chunk: int = 128):
    """READOUT-SAFE in-support J lesion (see the module docstring)"""
    import torch
    from jsp import interv

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        last = sel[:, 1] == (lengths.to(dv)[sel[:, 0]] - 1)
        delta = torch.empty_like(h)
        ratio = torch.empty(h.shape[0], device=dv)
        nrep = torch.empty(h.shape[0], device=dv)
        short = 0
        for s in range(0, h.shape[0], pos_chunk):
            hc, mc = h[s : s + pos_chunk], mu[s : s + pos_chunk]
            n = hc.shape[0]
            ex = exclude.to(dv)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            z = ops.readout(hc, layer)
            z[:, ~ops.valid] = float("-inf")
            z.scatter_(1, ex, float("-inf"))
            cand = z.topk(M, dim=-1).indices
            del z
            Gt = (ops.W[ex].float() * ops.g) @ JJ
            cos = (ops.W[cand].float() * ops.g) @ Gt.transpose(1, 2)
            cos = cos / (norms[cand][..., None] * norms[ex][:, None, :]).clamp_min(1e-12)
            bad = (cos >= tau).any(-1)
            del Gt, cos
            rank = torch.arange(M, device=dv).expand(n, M)
            pick = torch.where(bad, rank + M, rank).topk(k, dim=-1, largest=False).indices
            ok = ~bad.gather(1, pick)
            A = ops.atoms(layer, cand.gather(1, pick).reshape(-1)).reshape(n, k, -1) * ok[..., None].float()
            Aj = ops.atoms(layer, cand[:, :k].reshape(-1)).reshape(n, k, -1)
            x = hc - mc
            dr = interv._remove_span(x, A)
            dj = interv._remove_span(x, Aj)
            delta[s : s + pos_chunk] = dr
            ratio[s : s + pos_chunk] = dr.norm(dim=-1) / dj.norm(dim=-1).clamp_min(1e-9)
            nrep[s : s + pos_chunk] = bad[:, :k].float().sum(-1)
            short += int((~ok).any(-1).sum())
            del A, Aj
        if pst is not None:
            rec = pst.setdefault(int(layer), [0.0, 0, 0.0, 0, 0.0, 0.0, 0.0, 0])
            rec[0] += float(ratio.sum())
            rec[1] += int(ratio.numel())
            rec[2] += float(ratio[last].sum())
            rec[3] += int(last.sum())
            rec[4] += float((ratio**2).sum())
            rec[5] += float((ratio[last] ** 2).sum())
            rec[6] += float(nrep.sum())
            rec[7] += short
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _pst9(pst: dict) -> dict:
    t = {k_: sum(v[k_] for v in pst.values()) for k_ in range(8)}
    return {"ratio_all": t[0] / max(t[1], 1), "ratio_last": t[2] / max(t[3], 1), "energy_all": t[4] / max(t[1], 1),
            "energy_last": t[5] / max(t[3], 1), "atoms_dropped_mean": t[6] / max(t[1], 1), "positions_short": t[7], "n": t[1]}


def _run9a(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    from collections import Counter
    from statistics import median

    import numpy as np
    import torch
    import transformers
    from jsp import tasks as T
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM, Batch

    R2, R4, R5 = _mods()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    kd = int(cfg["kd"])
    conds = [CLEAN, JIN, RS, BAN, DIS0] + ([JIN_N] if cfg.get("neutral") else [])
    names = [cname9(c) for c in conds]
    out_path = Path("/results") / "lw600" / "run9a" / model_key / f"{stage}{tag}" / "results.json"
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
    dev, D = lm.device, lm.d_model
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    ABI = sorted(set(AB["A"]) | set(AB["B"]))
    LET = {L: R2._single_ids(lm, [L, " " + L]) for L in "ABCDE"}
    eos = {int(lm.tok.eos_token_id), int(T.eot_token_id(lm))}
    pad_id = int(lm.tok.pad_token_id)
    items = json.load(open(ITEMS_PATH))["items"]
    fic = json.load(open(FICT_PATH))["items"]
    hard = [[int(i), str(w)] for i, w in cfg.get("hard", [])]
    idx_run = R5.smoke_idx(len(items)) if smoke else list(range(len(items)))
    if smoke:
        fic = fic[::10]
        hard = hard[:6]
    result = {"lw600": "run9a_checks", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "band": band, "stage": stage,
              "tag": tag, "cfg": {k_: v for k_, v in cfg.items() if k_ != "hard"}, "hard": hard, "conds": names, "labels": LABEL9, "kd": kd,
              "items": {"sha256": R5.items_sha(ITEMS_PATH), "idx_run": idx_run, "fict_sha256": R5.items_sha(FICT_PATH), "n_fict": len(fic)},
              "sets": {}, "anomia": {}, "removed": {}, "exempt": {}, "seconds": {}, "judge": {}, "log": log_lines,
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
        """Pass 1 of run_multimodel_jabl.run_set (as Runs 1 to 7)"""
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

    # ---------------------------------------------------------------- tau: same-word variants vs unrelated names
    groups = []
    for i in range(len(items)):
        ids = set()
        for w in items[i]["name_forms"]:
            for v in (w, " " + w, w[:1].upper() + w[1:], " " + w[:1].upper() + w[1:]):
                t = lm.tok(v, add_special_tokens=False).input_ids
                if len(t) == 1:
                    ids.add(int(t[0]))
        groups.append(sorted(ids))
    same_pairs = [(a, b) for g in groups for x, a in enumerate(g) for b in g[x + 1:]]
    firsts = [g[0] for g in groups if g]
    unrel_pairs = [(firsts[x], firsts[(x + len(firsts) // 2) % len(firsts)]) for x in range(len(firsts))]
    unrel_pairs = [p for p in unrel_pairs if p[0] != p[1]]
    allid = sorted({t for p in same_pairs + unrel_pairs for t in p})
    pos_ = {t: j for j, t in enumerate(allid)}
    cal = {"n_items_with_variants": sum(len(g) >= 2 for g in groups), "n_same_pairs": len(same_pairs), "n_unrel_pairs": len(unrel_pairs),
           "per_layer": {}}
    cs_all, cu_all = [], []
    with torch.no_grad():
        for l in band:
            A = ops.atoms(l, allid)
            cs = [float(A[pos_[a]] @ A[pos_[b]]) for a, b in same_pairs]
            cu = [float(A[pos_[a]] @ A[pos_[b]]) for a, b in unrel_pairs]
            cal["per_layer"][int(l)] = [median(cs), median(cu)]
            cs_all += cs
            cu_all += cu
    cal["median_same"], cal["median_unrelated"] = median(cs_all), median(cu_all)
    tau = float(cfg["tau"]) if cfg.get("tau") is not None else (cal["median_same"] + cal["median_unrelated"]) / 2
    cal["tau"] = tau
    cal["examples"] = [[lm.tok.decode([a]), lm.tok.decode([b])] for a, b in same_pairs[:8]]
    result["tau_calibration"] = cal
    log(f"tau: median same-word {cal['median_same']:.4f}, unrelated {cal['median_unrelated']:.4f}, tau {tau:.4f} "
        f"({cal['n_same_pairs']} same pairs, {cal['n_unrel_pairs']} unrelated)")
    JJ = {}

    def jj(l):
        if l not in JJ:
            Jm = ops.J(l).float()
            JJ[l] = (Jm @ Jm.T).contiguous()
        return JJ[l]

    # ---------------------------------------------------------------- neutral means (Run 7's recipe), only with cfg["neutral"]
    MU_N = None
    if cfg.get("neutral"):
        TX = R4.TEXT
        pool_tasks = json.load(open("/root/data/taskpool.json"))["tasks"]
        cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
        pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())
        tt = [pool_tasks[i]["text"] for i in pick]
        MU_t = class_means(tt, np.arange(len(tt)) % 2, TX["mt"], TX["mr"])
        MU_N = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in MU_t.items()}

    # ---------------------------------------------------------------- sets
    sets, P, facts, tids, _ = R2._build_sets(lm, model_key, "smoke" if smoke else "run", OLD9)
    rows = sets["fab"]["meta"]["rows"]
    sets["fab"]["groups"] = [(g, [i for i in idx if rows[i]["fact"] < N_SH]) for g, idx in sets["fab"]["groups"]]
    for sn, S in sets.items():
        S["mt"], S["mr"] = R2.BATCH[sn]
        S["MU"] = class_means(S["prompts"], S["fold"], S["mt"], S["mr"])
        S["batches"] = []
        for stream, idx in S["groups"]:
            sub = [S["prompts"][i] for i in idx]
            S["batches"].append([(stream, bi, [idx[j] for j in bidx]) for bi, bidx in enumerate(token_batches(lm, sub, max_tokens=S["mt"], max_rows=S["mr"]))])
        S["excl"] = {}
        result["sets"][sn] = {"read": S["read"], "n_prompts": len(S["prompts"]), "groups": [[g, idx] for g, idx in S["groups"]], "meta": S["meta"], "conds": {}}
    b5 = R5.build_sets(lm, R2, items, idx_run, AB)
    aset = {"a_name": b5["name"], "a_recog": b5["recog"], "a_prop": b5["prop"]}
    hp, hr = [], []
    for p_, (i, w) in enumerate(hard):
        it = items[i]
        for order in (0, 1):
            x, y = (it["name"], w) if order == 0 else (w, it["name"])
            hp.append(lm.chat(R5.RECOG_Q.format(desc=it["desc"], x=x, y=y)))
            hr.append({"item": i, "pos": p_, "order": order, "foil": w})
    if hp:
        aset["hard"] = {"prompts": hp, "rows": hr, "fold": [r["pos"] % 2 for r in hr], "read": "ab"}
    ents = [("real", i, items[i]["desc"]) for i in idx_run] + [("fic", j, f["desc"]) for j, f in enumerate(fic)]
    fp, fr = [], []
    for p_, (kind, j, d_) in enumerate(ents):
        for order in (0, 1):
            fp.append(lm.chat(R5.KNOW_Q.format(desc=d_, opts=R5.KNOW_OPTS[order])))
            fr.append({"kind": kind, "idx": j, "pos": p_, "order": order})
    aset["fok"] = {"prompts": fp, "rows": fr, "fold": [r["pos"] % 2 for r in fr], "read": "ab"}
    for sn, S in aset.items():
        S["MU"] = class_means(S["prompts"], S["fold"], 12000, 64)
        result["anomia"][sn] = {"read": S["read"], "rows": S["rows"], "conds": {}, "example": S["prompts"][0][-300:]}
    log(f"sets {list(sets)} + {list(aset)} ({len(hard)} hard foils, {len(fic)} fictional); class means done")
    save()

    # ---------------------------------------------------------------- edits
    def make_edits(c, S, b, rows_idx, stream, bi, stats, exclude, pst=None, Qrot=None):
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.as_tensor(1 - np.asarray(S["fold"])[rows_idx], device=dev)
        if c["mode"] == "rs":
            return [(l, _rs_edit(ops, R2, l, K, attn, exclude, S["MU"][l], cls, fo, tau, jj(l), ops.atom_norms(l), b.lengths, stats=stats, pst=pst))
                    for l in band]
        if c["mode"] == "dis_basis":
            return [(l, R2._basis_edit(l, kd, attn, Qrot[l], S["MU"][l], cls, fo, alpha=1.0, stats=stats)) for l in band]
        sd = S2._jab_seed(0, stream, bi, R4.code4({k_: v for k_, v in c.items() if k_ not in ("mu", "ban")}))
        MU = MU_N if c["mu"] == "text" else S["MU"]
        return [(l, R2._mean_edit(ops, l, K, attn, exclude, "topk_mean_pos", MU[l], cls, fo, seed=sd, stats=stats)) for l in band]

    def read_rows(S, b, eds, rows_idx):
        """Run 4's read_rows (cloze, ab branches)"""
        lg, _ = lm.next_logits(b, edits=eds)
        lg = lg.float()
        lp = lg.log_softmax(-1)
        out = []
        for j, i in enumerate(rows_idx):
            top = int(lg[j].argmax())
            if S["read"] == "cloze":
                t, f = S["meta"]["tgt"][i], S["meta"]["foil"][i]
                tl = lg[j, t]
                out.append({"t_logit": float(tl), "f_logit": float(lg[j, f]), "t_logp": float(lp[j, t]), "f_logp": float(lp[j, f]),
                            "pred": top, "rank": int((lg[j] > tl).sum()) + 1})
            else:
                la, lb_ = torch.logsumexp(lg[j, AB["A"]], 0), torch.logsumexp(lg[j, AB["B"]], 0)
                out.append({"z": float(la - lb_), "mass": float(lp[j, AB["A"] + AB["B"]].exp().sum()), "top": top})
        return out

    def batch_of(live, seqs):
        L = max(len(seqs[i]) for i in live)
        ids = torch.full((len(live), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(live), L), dtype=torch.long)
        for j, i in enumerate(live):
            ids[j, : len(seqs[i])] = torch.tensor(seqs[i])
            att[j, : len(seqs[i])] = 1
        return Batch(["" for _ in live], ids.to(dev), att.to(dev), att.sum(1).to(dev))

    def read0(S, i, lg, banned):
        top = int(lg.argmax())
        if S["read"] == "name":
            if banned:
                return {"top": top, "top_text": lm.tok.decode([top])}
            g = S["gold"][i]
            keep = torch.ones(lg.shape[0], dtype=torch.bool, device=lg.device)
            keep[torch.as_tensor(g, dtype=torch.long, device=lg.device)] = False
            return {"margin": float(torch.logsumexp(lg[g], 0) - torch.logsumexp(lg[keep], 0)), "top": top, "top_gold": int(top in set(g))}
        la, lb = torch.logsumexp(lg[AB["A"]], 0), torch.logsumexp(lg[AB["B"]], 0)
        return {"z": float(la - lb), "mass": float(lg.log_softmax(-1)[ABI].exp().sum()), "top": top}

    def run_set(c, S, max_new, stream, pst, Qrot):
        """Run 5's loop (greedy, the edit at every real position of every step, exclusion recomputed each step); clean_ban
        sets the answer's gold first-token ids to -inf at every step"""
        out, rem = {}, [0.0, 0]
        banned = bool(c["ban"])
        jm = c["mode"] in ("topk_mean_pos", "rs")
        for ci, ch in enumerate(token_batches(lm, S["prompts"], max_tokens=12000 if max_new == 1 else 8000, max_rows=64)):
            seqs = {i: lm.encode([S["prompts"][i]]).ids[0].tolist() for i in ch}
            start = {i: len(seqs[i]) for i in ch}
            live = list(ch)
            for step in range(max_new):
                if not live:
                    break
                b = batch_of(live, seqs)
                st: dict = {}
                eds = [] if c["mode"] == "clean" else make_edits(c, S, b, live, stream, ci * 1000 + step, st if step == 0 else None,
                                                                    C.clean_top_tokens(lm, b, R2.EK) if jm else None,
                                                                    pst=pst if step == 0 else None, Qrot=Qrot)
                lg, _ = lm.next_logits(b, edits=eds)
                lg = lg.float()
                if banned:
                    for j, i in enumerate(live):
                        lg[j, torch.as_tensor(S["gold"][i], dtype=torch.long, device=lg.device)] = float("-inf")
                if step == 0:
                    for j, i in enumerate(live):
                        out[i] = read0(S, i, lg[j], banned)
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

    # ---------------------------------------------------------------- conditions outer, sets inner
    for c, c_ in zip(conds, names):
        t_c = time.time()
        Qrot = {l: R2._rotation(D, c["seed"], l, dev) for l in band} if c["mode"] == "dis_basis" else None
        for sn, S in sets.items():
            if plan9(c, sn) is None or c["ban"]:
                continue
            t_s = time.time()
            vals, rem, pst = {}, [0.0, 0], {}
            for group in S["batches"]:
                for stream, bi, rows_idx in group:
                    b = lm.encode([S["prompts"][i] for i in rows_idx])
                    if (stream, bi) not in S["excl"]:
                        S["excl"][(stream, bi)] = C.clean_top_tokens(lm, b, R2.EK).cpu()
                    stats: dict = {}
                    eds = [] if c["mode"] == "clean" else make_edits(c, S, b, rows_idx, stream, bi, stats, S["excl"][(stream, bi)].to(dev), pst=pst, Qrot=Qrot)
                    for r_, o_ in zip(rows_idx, read_rows(S, b, eds, rows_idx)):
                        vals[int(r_)] = o_
                    if stats:
                        rem[0] += float(np.mean([float(np.mean(v)) for v in stats.values() if v])) * len(rows_idx)
                        rem[1] += len(rows_idx)
                    del b
                torch.cuda.empty_cache()
            result["sets"][sn]["conds"][c_] = {str(i): o for i, o in sorted(vals.items())}
            result["removed"].setdefault(c_, {})[sn] = (rem[0] / rem[1]) if rem[1] else None
            result["seconds"].setdefault(c_, {})[sn] = time.time() - t_s
            if pst:
                result["exempt"].setdefault(c_, {})[sn] = _pst9(pst)
        for sn, S in aset.items():
            mx = plan9(c, sn)
            if mx is None:
                continue
            t_s = time.time()
            pst = {}
            out, rm = run_set(c, S, mx, STREAMS9[sn], pst, Qrot)
            if sn == "a_name":
                for i, o in out.items():
                    it = items[S["rows"][i]["item"]]
                    o["first"] = R5.first_word(o["text"])
                    o["correct"] = int(R5.name_correct(o["text"], it["accept"]))
            result["anomia"][sn]["conds"][c_] = {str(i): o for i, o in sorted(out.items())}
            result["removed"].setdefault(c_, {})[sn] = rm
            result["seconds"].setdefault(c_, {})[sn] = time.time() - t_s
            if pst:
                result["exempt"].setdefault(c_, {})[sn] = _pst9(pst)
        del Qrot
        torch.cuda.empty_cache()
        nm = result["anomia"]["a_name"]["conds"].get(c_)
        ex = result["exempt"].get(c_, {}).get("a_name")
        log(f"{c_}: {time.time()-t_c:.0f}s" + (f", NAME greedy {np.mean([o['correct'] for o in nm.values()]):.3f}" if nm else "")
            + (f", rs keeps {ex['ratio_all']:.3f} of the Jin10 norm, drops {ex['atoms_dropped_mean']:.2f} atoms/pos" if ex else ""))
        save()

    # ---------------------------------------------------------------- judge (intact model) on every runner-up answer
    S = aset["a_name"]
    recs = result["anomia"]["a_name"]["conds"]["clean_ban"]
    prompts, jrows = [], []
    for i, o in recs.items():
        it = items[S["rows"][int(i)]["item"]]
        prompts.append(lm.chat(R5.JUDGE_Q.format(desc=it["desc"], name=it["name"], word=o["first"] if o["first"] else "(nothing)", type=it["type"])))
        jrows.append(i)
    jout = {}
    for bidx in token_batches(lm, prompts, max_tokens=12000, max_rows=64):
        b = lm.encode([prompts[j] for j in bidx])
        lg, _ = lm.next_logits(b)
        lg = lg.float()
        for jj_, j in enumerate(bidx):
            sc = {L: float(torch.logsumexp(lg[jj_, ids_], 0)) for L, ids_ in LET.items()}
            L = max(sc, key=sc.get)
            jout[jrows[j]] = {"word": recs[jrows[j]]["first"], "letter": L, "type": R5.JUDGE_TYPES[L]}
        del b
    result["judge"]["clean_ban"] = jout
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 7's image + the fictional set)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP9A", "lw600-run9a"))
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
        .add_local_file(str(WS / ITEMS_REL), ITEMS_PATH)
        .add_local_file(str(WS / FICT_REL), FICT_PATH)
    )
    for _mk in ("qwen27",):
        _img = _img.add_local_file(str(WS / "paper_A" / "results" / f"{_mk}_necessity_disc.json"), f"{REF}/{_mk}_necessity_disc.json")
        _img = _img.add_local_file(str(WS / "paper_A" / "data" / f"mu_{_mk}.npy"), f"{REF}/mu_{_mk}.npy")
        for _s in range(4):
            _img = _img.add_local_file(str(V1 / "results" / "raw" / _mk / "jablate" / "default" / f"raw_s{_s}of4.npz"), f"{REF}/studyc/{_mk}/raw_s{_s}of4.npz")
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=2 * 3600, startup_timeout=1200, memory=98304, cpu=8)
    def run9a(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run9a(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
