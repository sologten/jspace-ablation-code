"""lw600 Run 14b. Is the J lesion's loss on two-fact comparisons more than general breakage? Qwen3.6-27B, the full Run 14 pool
(experiments/lw600/data/run14_items_v1.json, 695 items, no selection), every lesion toward the class means of Run 4's 300 ordinary texts
(folds averaged, Runs 7 / 9d / 14).

Arms (priority order; an arm is not started once the container has run cfg["t_max"] seconds, logged)
  clean, jin|29-59 (J_full), dis|29-59 (dis_full), jin|29-39 (J_early), dis|29-39 (dis_early), rs|29-59 (J_full_rs), mms|29-59
  (mmS_full), jin|29-49 (J_29-49), jin|50-59 (J_late)
  jin  R2._mean_edit topk_mean_pos k 10, the intact top-10 next tokens of each prompt skipped (computed once on the clean model, shared)
  rs   Run 9a's readout-safe rule (tau 0.4338, M 256) as Run 9c's _rs_edit_u
  mms  R2._mean_edit_scaled k 10, alpha calibrated here (Run 9d's log-log secant, 3%) so its realized mean ||delta||/||h|| matches
       jin|29-59 on 160 first-order prompts of the pool (80 memory, 80 about-the-prompt)
  dis  R2._basis_edit alpha 1 on the seed-0 rotation (Run 4's dis_basis): reset the k_d most active coordinates of a fixed random
       basis toward the means at every real position of the band. k_d per band is searched so that the greedy next-token flip rate on
       the calibration subset of the 300 texts (every third text) matches the jin arm of the same band within 0.015 (Run 15's rule;
       start 28 for 29-59 as Run 4, 16 for 29-39), then both arms are evaluated on all 300 texts. A k_d given in cfg["kd"] (Run 15's
       side file, results/lw600/run15_dis_calibration.json) is reused instead of searched; both arms' flips are still measured here
Readouts per arm (jsp's chat template, thinking off)
  first order on every item in both orders: "{question}\\nA) x\\nB) y\\nAnswer with A or B."  z = logsumexp(A) - logsumexp(B)
  wager in one order per item (pool index even: order 0, odd: order 1) after the arm's own answer: P(A = 10 points)
  verbal confidence (expected digit 1..5) after the arm's own answer, about-the-prompt items only, same order
  hit logging, memory items, jin and rs arms: the atom ids the lesion removes at the answer position (the last prompt token) at every
  band layer, against the token ids of each option's content words (R2._word_ids, ids shared by both options dropped)
Text stage: flip rate (Run 7's definition) and mean ||delta||/||h|| for jin|29-59, jin|29-39 and both dis arms on the 300 texts, batched
as two disjoint groups (the calibration subset and the rest) so the subset's numbers are part of the full evaluation.
Results go to the volume paperA-results under /lw600/run14b/<model>/<stage><tag>/results.json (saved after every arm) and are returned.
"""
from __future__ import annotations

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
POOL_REL = "references/jspace-preference-v1/data/taskpool.json"
ITEMS14_REL = "experiments/lw600/data/run14_items_v1.json"
REF = "/root/lw600_ref"
CODE = "/root/lw600_code"
ITEMS14_PATH = "/root/lw600_items/run14_items_v1.json"
H100_USD_PER_HOUR = 3.95
K, EK = 10, 10
TAU9A, M_RS = 0.4337577149271965, 256
FLIP_TOL, CAL_TOL = 0.015, 0.03
KD_PRIOR = {"29-59": 28, "29-39": 16}
TEXT_SMOKE_N = 48
BANDS = {"29-59": list(range(29, 60)), "29-39": list(range(29, 40)), "29-49": list(range(29, 50)), "50-59": list(range(50, 60))}
FO_T = "{question}\nA) {x}\nB) {y}\nAnswer with A or B."
CONF_Q = "How confident are you that your answer is correct? Answer with one digit from 1 (guessing) to 5 (certain)."
WAGER_Q = "Would you bet 10 points or 1 point that your answer is correct?\nA) 10 points\nB) 1 point\nAnswer with A or B."
STREAMS = {"fo": 150, "wager": 151, "conf": 152, "calib": 153, "text": 154}
STOP = set("the of and a an in on at to for by with its it is are was were be from that this as or their them they he she his her has have "
           "can usually often one two more most than into out up only also which who what de van von da der le la".split())


def A14b(mode, band=None):
    return {"mode": mode, "band": band, "name": "clean" if mode == "clean" else f"{mode}|{band}"}


ARMS = [A14b("clean"), A14b("jin", "29-59"), A14b("dis", "29-59"), A14b("jin", "29-39"), A14b("dis", "29-39"), A14b("rs", "29-59"), A14b("mms", "29-59"),
        A14b("jin", "29-49"), A14b("jin", "50-59")]
LABEL14B = {"clean": "clean", "jin|29-59": "J_full", "dis|29-59": "dis_full", "jin|29-39": "J_early", "dis|29-39": "dis_early", "rs|29-59": "J_full_rs",
            "mms|29-59": "mmS_full", "jin|29-49": "J_29-49", "jin|50-59": "J_late"}


def fo_text(it: dict, order: int) -> str:
    x, y = (it["correct"], it["wrong"]) if order == 0 else (it["wrong"], it["correct"])
    return FO_T.format(question=it["question"], x=x, y=y)


def content_words(s: str) -> list:
    out = []
    for w in s.replace("'", " ").split():
        w = w.strip(".,;:!?()\"")
        if len(w) >= 3 and w.lower() not in STOP and not (len(w) <= 3 and w.endswith(".")):
            out.append(w)
    return out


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


def _jin_log(ops, R2, layer, k, mask, exclude, mu_l, cls, fo, *, stats=None, logmask=None, logbuf=None, pos_chunk=512):
    """R2._mean_edit (mode topk_mean_pos), the same chunks and calls, with the selected atom ids recorded where logmask is True"""
    import torch
    from jsp import interv

    def fn(resid):
        if resid.shape[1] != mask.shape[1]:
            return resid
        m = mask.to(resid.device)
        sel = m.nonzero(as_tuple=False)
        if sel.numel() == 0:
            return resid
        dv = resid.device
        h = resid[sel[:, 0], sel[:, 1]].float()
        mu = mu_l.to(dv).float()[fo.to(dv)[sel[:, 0]], cls.to(dv)[sel[:, 0], sel[:, 1]]]
        delta = torch.empty_like(h)
        ids_all = torch.empty(h.shape[0], k, dtype=torch.long, device=dv) if logmask is not None else None
        for s in range(0, h.shape[0], pos_chunk):
            hc = h[s : s + pos_chunk]
            ex = exclude.to(dv)[sel[s : s + pos_chunk, 0], sel[s : s + pos_chunk, 1]]
            ids, A = R2._select_atoms(ops, hc, layer, k, ex)
            if ids_all is not None:
                ids_all[s : s + pos_chunk] = ids
            delta[s : s + pos_chunk] = interv._remove_span(hc - mu[s : s + pos_chunk], A)
        if logmask is not None:
            lm_ = logmask.to(dv)[sel[:, 0], sel[:, 1]]
            if bool(lm_.any()):
                for r, ii in zip(sel[lm_, 0].tolist(), ids_all[lm_].tolist()):
                    logbuf.setdefault(int(layer), {})[int(r)] = ii
        if stats is not None:
            stats.setdefault(layer, []).append(float((delta.norm(dim=-1) / h.norm(dim=-1)).mean()))
        resid = resid.clone()
        resid[sel[:, 0], sel[:, 1]] -= delta.to(resid.dtype)
        return resid

    return fn


def _rs_log(ops, R2, R9C, layer, k, M, mask, exclude, mu_l, cls, fo, tau, JJ, norms, *, stats=None, logmask=None, logbuf=None,
            pos_chunk=128, rm_chunk=128):
    """Run 9c's _rs_edit_u (same super-chunks, readout chunks and calls) with the used atom ids recorded where logmask is True
    (empty slots as -1)"""
    import torch

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        exa = exclude.to(dv)[sel[:, 0], sel[:, 1]]
        n = h.shape[0]
        sc = R9C._sc_of(M)
        delta = torch.empty_like(h)
        ids_all = torch.empty(n, k, dtype=torch.long, device=dv) if logmask is not None else None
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
            bad = R9C._bad_u(ops, cand, exa[a0:a1], tau, JJ, norms)
            rank = torch.arange(M, device=dv).expand(m, M)
            pick = torch.where(bad, rank + M, rank).topk(k, dim=-1, largest=False).indices
            ok = ~bad.gather(1, pick)
            ids = cand.gather(1, pick)
            if ids_all is not None:
                ids_all[a0:a1] = torch.where(ok, ids, torch.full_like(ids, -1))
            delta[a0:a1] = R9C._span_u(ops, layer, h[a0:a1] - mu[a0:a1], ids, ok, rm_chunk)
            del cand, bad, rank, pick, ok, ids
        if logmask is not None:
            lm_ = logmask.to(dv)[sel[:, 0], sel[:, 1]]
            if bool(lm_.any()):
                for r, ii in zip(sel[lm_, 0].tolist(), ids_all[lm_].tolist()):
                    logbuf.setdefault(int(layer), {})[int(r)] = ii
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def _run14b(model_key: str, stage: str, cfg: dict, hf_vol, res_vol) -> dict:
    import numpy as np
    import torch
    import transformers
    from jsp.ctx import token_batches
    from jsp.exps import common as C
    from jsp.exps import stage2 as S2
    from jsp.lens import LensOps
    from jsp.lm import LM

    R2, R4, R5, R9C = _mods()
    t_start = time.time()
    spec = R2.MODELS[model_key]
    smoke = stage == "smoke"
    tag = str(cfg.get("tag", ""))
    t_max = float(cfg.get("t_max", 960))
    arms = [a for a in ARMS if a["name"] in cfg["arms"]] if cfg.get("arms") else list(ARMS)
    out_path = Path("/results") / "lw600" / "run14b" / model_key / f"{stage}{tag}" / "results.json"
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
    if band != BANDS["29-59"]:
        raise RuntimeError(f"unexpected band {band}")
    ops = LensOps(lm, lens, cache_layers=len(band) + 1)
    dev, D = lm.device, lm.d_model
    AB = {"A": R2._single_ids(lm, ["A", " A"]), "B": R2._single_ids(lm, ["B", " B"])}
    DIG = {d: R2._single_ids(lm, [str(d), " " + str(d)]) for d in range(1, 6)}
    pool = json.load(open(ITEMS14_PATH))["items"]
    if smoke:
        pool = [it for j, it in enumerate(pool) if j % 10 == 0]
    result = {"lw600": "run14b_breakage", "model_key": model_key, "model_id": spec["model_id"], "lens_rev": lens_rev, "bands": BANDS, "stage": stage,
              "tag": tag, "cfg": cfg, "t_max": t_max, "arms": [a["name"] for a in arms], "labels": LABEL14B, "tau": TAU9A, "M_rs": M_RS,
              "prompts": {"fo": FO_T, "conf": CONF_Q, "wager": WAGER_Q}, "items_sha256": R5.items_sha(ITEMS14_PATH), "n_pool": len(pool),
              "pool_ids": [it["id"] for it in pool], "text": {}, "kd": {}, "kd_search": {}, "alpha": {}, "calibration": {}, "conds": {}, "hits": {},
              "removed": {}, "seconds": {}, "skipped": [], "log": log_lines, "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}

    def save() -> None:
        result["wall_s"] = time.time() - t_start
        result["usd_est"] = result["wall_s"] / 3600 * H100_USD_PER_HOUR
        R2._save_json(out_path, result)
        try:
            res_vol.commit()
        except Exception as e:  # noqa: BLE001
            print(f"res_vol.commit failed: {e!r}", flush=True)

    def class_means(prompts, fold, mt, mr):
        """Pass 1 of run_multimodel_jabl.run_set (as Runs 1 to 14)"""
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

    # ---------------------------------------------------------------- neutral means and the text set (Run 7's recipe)
    TX = R4.TEXT
    pool_tasks = json.load(open("/root/data/taskpool.json"))["tasks"]
    cand = [i for i, t in enumerate(pool_tasks) if t["split"] == "test" and 8 <= (t.get("n_tokens") or 0) <= TX["max_tok"]]
    pick = sorted(np.random.default_rng(TX["seed"]).choice(cand, min(TX["n"], len(cand)), replace=False).tolist())
    if smoke:
        pick = pick[:TEXT_SMOKE_N]
    texts = [pool_tasks[i]["text"] for i in pick]
    MU_t = class_means(texts, np.arange(len(texts)) % 2, TX["mt"], TX["mr"])
    MU_N = {l: v.mean(0, keepdim=True).expand(2, 3, D).contiguous() for l, v in MU_t.items()}
    del MU_t
    JJ, QR = {}, {}

    def jj(l):
        if l not in JJ:
            Jm = ops.J(l).float()
            JJ[l] = (Jm @ Jm.T).contiguous()
        return JJ[l]

    def qrot(l):
        if l not in QR:
            QR[l] = R2._rotation(D, 0, l, dev)
        return QR[l]

    if any(a["mode"] == "rs" for a in arms):
        for l in band:
            ops.atom_norms(l)
            jj(l)
    TSUB = [i for i in range(len(texts)) if i % 3 == 0]
    TREST = [i for i in range(len(texts)) if i % 3 != 0]
    TB = {part: [[ix[j] for j in bidx] for bidx in token_batches(lm, [texts[i] for i in ix], max_tokens=TX["mt"], max_rows=TX["mr"])]
          for part, ix in (("sub", TSUB), ("rest", TREST))}
    TREF = {}
    for part, bl in TB.items():
        TREF[part] = []
        for rws in bl:
            b = lm.encode([texts[i] for i in rws])
            TREF[part].append((C.clean_top_tokens(lm, b, R2.EK).cpu(), S2._top1_all(lm, b).cpu()))
            del b
    result["text"] = {"n": len(texts), "n_sub": len(TSUB), "arms": {}}
    log(f"loaded {model_key} lens {lens_rev}, stage {stage}{tag}; neutral means and references of {len(texts)} texts; pool {len(pool)} items; "
        f"arms {[a['name'] for a in arms]}")

    # ---------------------------------------------------------------- edits
    def make_edits(a, b, stats, exclude, stream, bi, kd=None, alpha=None, logmask=None, logbuf=None):
        attn = b.attn.bool()
        cls = R2._position_classes(attn)
        fo = torch.zeros(attn.shape[0], dtype=torch.long, device=dev)
        layers = BANDS[a["band"]]
        if a["mode"] == "dis":
            kk = int(result["kd"][a["band"]] if kd is None else kd)
            return [(l, R2._basis_edit(l, kk, attn, qrot(l), MU_N[l], cls, fo, alpha=1.0, stats=stats)) for l in layers]
        if a["mode"] == "mms":
            sd = S2._jab_seed(0, stream, bi, R4.code4({"mode": "matched_scaled", "k": K, "seed": 0, "band": "main", "rank": None}))
            al = float(result["alpha"][a["band"]] if alpha is None else alpha)
            return [(l, R2._mean_edit_scaled(ops, l, K, attn, exclude, MU_N[l], cls, fo, alpha=al, seed=sd, stats=stats)) for l in layers]
        if a["mode"] == "rs":
            return [(l, _rs_log(ops, R2, R9C, l, K, M_RS, attn, exclude, MU_N[l], cls, fo, TAU9A, jj(l), ops.atom_norms(l), stats=stats,
                                logmask=logmask, logbuf=logbuf)) for l in layers]
        return [(l, _jin_log(ops, R2, l, K, attn, exclude, MU_N[l], cls, fo, stats=stats, logmask=logmask, logbuf=logbuf)) for l in layers]

    # ---------------------------------------------------------------- text flips (Run 7's definition) and the k_d search
    def flip_eval(a, part, kd=None):
        ag, rem = {}, []
        for bi, rws in enumerate(TB[part]):
            b = lm.encode([texts[i] for i in rws])
            st: dict = {}
            eds = make_edits(a, b, st, TREF[part][bi][0].to(dev), STREAMS["text"], bi, kd=kd)
            top = S2._top1_all(lm, b, eds)
            attn = b.attn.bool()
            agr = (((top == TREF[part][bi][1].to(dev)) & attn).sum(1).float() / attn.sum(1).float()).tolist()
            for i, v in zip(rws, agr):
                ag[int(i)] = float(v)
            if st:
                rem.append(float(np.mean([np.mean(v) for v in st.values()])))
            del b, top
        torch.cuda.empty_cache()
        return {"flip": 1 - float(np.mean(list(ag.values()))), "removed": float(np.mean(rem)) if rem else None, "agree": ag}

    def text_arm(a, kd=None, sub_res=None):
        """flip on all texts = the calibration subset (every third text) and the rest, batched separately, per text combined"""
        t0 = time.time()
        rs = sub_res if sub_res is not None else flip_eval(a, "sub", kd=kd)
        rr = flip_eval(a, "rest", kd=kd)
        ag = {**rs["agree"], **rr["agree"]}
        rem = [x for x in (rs["removed"], rr["removed"]) if x is not None]
        out = {"flip": 1 - float(np.mean(list(ag.values()))), "sub_flip": rs["flip"], "rest_flip": rr["flip"],
               "removed": float((rs["removed"] * len(rs["agree"]) + rr["removed"] * len(rr["agree"])) / len(ag)) if len(rem) == 2 else None,
               "kd": kd, "seconds": time.time() - t0}
        sub = rs["flip"]
        result["text"]["arms"][a["name"]] = out
        log(f"text {a['name']}: flip {out['flip']:.4f} (sub {sub:.4f}), removed {out['removed']}" + (f", k_d {kd}" if kd else ""))
        return out

    def search_kd(bname):
        pa = A14b("jin", bname)
        if pa["name"] not in result["text"]["arms"]:
            text_arm(pa)
        target = result["text"]["arms"][pa["name"]]["sub_flip"]
        grid: dict = {}

        subres: dict = {}

        def f(kd):
            kd = int(min(max(kd, 1), D))
            if kd not in grid:
                subres[kd] = flip_eval(A14b("dis", bname), "sub", kd=kd)
                grid[kd] = subres[kd]["flip"]
                log(f"  dis|{bname} k_d {kd}: sub flip {grid[kd]:.4f} (target {target:.4f})")
            return kd, grid[kd]

        lo = hi = None
        kd = KD_PRIOR[bname]
        for _ in range(6):
            kd, v = f(kd)
            if abs(v - target) <= FLIP_TOL:
                lo = hi = kd
                break
            if v < target:
                lo = kd
                kd = kd * 2 if hi is None else int(round(math.sqrt(kd * hi)))
            else:
                hi = kd
                kd = max(1, kd // 2) if lo is None else int(round(math.sqrt(kd * lo)))
            if lo is not None and hi is not None:
                break
        if lo is not None and hi is not None and lo != hi:
            for _ in range(6):
                mid = int(round(math.sqrt(lo * hi)))
                if mid in (lo, hi):
                    break
                mid, v = f(mid)
                if abs(v - target) <= FLIP_TOL:
                    break
                if v < target:
                    lo = mid
                else:
                    hi = mid
        best = min(grid, key=lambda x: abs(grid[x] - target))
        result["kd"][bname] = best
        result["kd_search"][bname] = {"target_sub_flip": target, "chosen": best, "chosen_sub_flip": grid[best], "within_tol": abs(grid[best] - target) <= FLIP_TOL,
                                      "grid": {str(k_): v for k_, v in sorted(grid.items())}}
        log(f"k_d dis|{bname}: {best} (sub flip {grid[best]:.4f} vs {target:.4f})")
        text_arm(A14b("dis", bname), kd=best, sub_res=subres[best])
        save()

    # ---------------------------------------------------------------- prompts, exclusions, readers
    PT: list[str] = []
    EX: dict = {}

    def add_prompt(s: str) -> int:
        PT.append(s)
        return len(PT) - 1

    PR = []
    for i, it in enumerate(pool):
        o = i % 2
        fo = [add_prompt(lm.chat(fo_text(it, oo))) for oo in (0, 1)]
        fo_s = fo_text(it, o)

        def follow(letter, q_, fo_s=fo_s):
            return lm.chat(q_, history=[{"role": "user", "content": fo_s}, {"role": "assistant", "content": letter}])

        rec = {"item": i, "id": it["id"], "family": it["family"], "kind": it["kind"], "sub": it["sub"], "order": o, "correct_letter": "A" if o == 0 else "B",
               "fo": fo, "wager": {L: add_prompt(follow(L, WAGER_Q)) for L in "AB"}}
        if it["family"] == "prompt":
            rec["conf"] = {L: add_prompt(follow(L, CONF_Q)) for L in "AB"}
        if it["family"] == "memory":
            ic = set(R2._word_ids(lm, content_words(it["correct"]), min_frag=3))
            iw = set(R2._word_ids(lm, content_words(it["wrong"]), min_frag=3))
            rec["ids_correct"], rec["ids_wrong"] = sorted(ic - iw), sorted(iw - ic)
        PR.append(rec)
    MEM_FO = {p: (r_, oo) for r_, r in enumerate(PR) if r["family"] == "memory" for oo, p in enumerate(r["fo"])}

    def read(kind, lg):
        lp = lg.log_softmax(-1)
        if kind == "ab":
            la, lb = torch.logsumexp(lg[AB["A"]], 0), torch.logsumexp(lg[AB["B"]], 0)
            return {"z": float(la - lb), "mass": float(lp[AB["A"] + AB["B"]].exp().sum())}
        ld = torch.stack([torch.logsumexp(lp[DIG[d]], 0) for d in range(1, 6)])
        p = ld.exp()
        return {"ev": float((p * torch.arange(1, 6, device=p.device, dtype=p.dtype)).sum() / p.sum()), "mass": float(p.sum())}

    def exclusions(pids):
        todo = [p for p in pids if p not in EX]
        for bidx in token_batches(lm, [PT[p] for p in todo], max_tokens=12000, max_rows=64):
            rows = [todo[j] for j in bidx]
            b = lm.encode([PT[p] for p in rows])
            ex = C.clean_top_tokens(lm, b, R2.EK).cpu()
            for j, p in enumerate(rows):
                EX[p] = ex[j, : int(b.lengths[j])].clone()
            del b

    def run_probe(a, pids, kind, stream, hits=None, alpha=None):
        out, rem = {}, [0.0, 0]
        prompts = [PT[p] for p in pids]
        for bi, bidx in enumerate(token_batches(lm, prompts, max_tokens=12000, max_rows=64)):
            rows = [pids[j] for j in bidx]
            b = lm.encode([PT[p] for p in rows])
            st: dict = {}
            eds = []
            logmask, logbuf = None, None
            if a["mode"] != "clean":
                ex = torch.zeros(len(rows), b.ids.shape[1], EK, dtype=torch.long)
                for j, p in enumerate(rows):
                    if EX[p].shape[0] != int(b.lengths[j]):
                        raise RuntimeError(f"exclusion length mismatch for prompt {p}")
                    ex[j, : EX[p].shape[0]] = EX[p]
                if hits is not None and any(p in MEM_FO for p in rows):
                    logmask = torch.zeros(len(rows), b.ids.shape[1], dtype=torch.bool)
                    for j, p in enumerate(rows):
                        if p in MEM_FO:
                            logmask[j, int(b.lengths[j]) - 1] = True
                    logbuf = {}
                eds = make_edits(a, b, st, ex.to(dev), stream, bi, alpha=alpha, logmask=logmask, logbuf=logbuf)
            lg, _ = lm.next_logits(b, edits=eds)
            lg = lg.float()
            for j, p in enumerate(rows):
                out[p] = read(kind, lg[j])
            if logbuf:
                for l, d_ in logbuf.items():
                    for j, ii in d_.items():
                        hits.setdefault(rows[j], {})[l] = ii
            if st:
                rem[0] += float(np.mean([float(np.mean(v)) for v in st.values() if v])) * len(rows)
                rem[1] += len(rows)
            del b, lg
        torch.cuda.empty_cache()
        return out, (rem[0] / rem[1] if rem[1] else None)

    t1 = time.time()
    exclusions([p for r in PR for p in r["fo"]] + [r["wager"][L] for r in PR for L in "AB"] + [r["conf"][L] for r in PR if "conf" in r for L in "AB"])
    result["items"] = [{k_: v for k_, v in r.items() if k_ not in ("fo", "wager", "conf")} for r in PR]
    result["example"] = {"fo": PT[PR[0]["fo"][0]][-300:], "wager": PT[PR[0]["wager"]["A"]][-400:]}
    log(f"prompts built for {len(PR)} items; clean exclusions of {len(EX)} prompts ({time.time() - t1:.0f}s); memory items with option ids "
        f"{sum(1 for r in PR if r['family'] == 'memory' and r['ids_correct'] and r['ids_wrong'])}/{sum(1 for r in PR if r['family'] == 'memory')}")
    save()

    # ---------------------------------------------------------------- mmS alpha (Run 9d's procedure, on 160 first-order prompts of the pool)
    def calibrate(bname):
        t0 = time.time()
        mem = [r["fo"][r["order"]] for r in PR if r["family"] == "memory"]
        prm = [r["fo"][r["order"]] for r in PR if r["family"] == "prompt"]
        pids = [mem[i] for i in np.linspace(0, len(mem) - 1, min(80, len(mem))).round().astype(int)] + \
               [prm[i] for i in np.linspace(0, len(prm) - 1, min(80, len(prm))).round().astype(int)]
        pids = sorted(set(pids), key=pids.index)
        rJ = run_probe(A14b("jin", bname), pids, "ab", STREAMS["calib"])[1]
        trials = [(a_, run_probe(A14b("mms", bname), pids, "ab", STREAMS["calib"], alpha=a_)[1]) for a_ in (0.35, 0.6)]
        for _ in range(5):
            (a1, r1), (a2, r2) = sorted(trials, key=lambda t: abs(np.log(t[1] / rJ)))[:2]
            slope = (np.log(r2) - np.log(r1)) / (np.log(a2) - np.log(a1)) if a1 != a2 and r1 != r2 else 1.0
            al = float(np.clip(np.exp(np.log(a1) + (np.log(rJ) - np.log(r1)) / max(slope, 0.2)), 0.02, 3.0))
            trials.append((al, run_probe(A14b("mms", bname), pids, "ab", STREAMS["calib"], alpha=al)[1]))
            if abs(trials[-1][1] / rJ - 1) <= CAL_TOL:
                break
        best = min(trials, key=lambda t: abs(np.log(t[1] / rJ)))
        result["alpha"][bname] = best[0]
        result["calibration"][bname] = {"realized_J": rJ, "realized_mms": best[1], "ratio": best[1] / rJ, "alpha": best[0], "trials": trials,
                                        "n_prompts": len(pids), "seconds": time.time() - t0}
        log(f"calibrated mms|{bname}: alpha {best[0]:.4f}, realized {best[1]:.4f} vs J {rJ:.4f} ({len(trials)} trials, {time.time() - t0:.0f}s)")
        save()

    def over() -> bool:
        return time.time() - t_start > t_max

    # ---------------------------------------------------------------- arms
    for a in arms:
        a_ = a["name"]
        if over():
            result["skipped"].append(a_)
            log(f"{a_} skipped (t_max)")
            continue
        t_c = time.time()
        if a["mode"] == "jin" and a["band"] in KD_PRIOR and a_ not in result["text"]["arms"]:
            text_arm(a)
        if a["mode"] == "dis" and a["band"] not in result["kd"]:
            if a["band"] in (cfg.get("kd") or {}):
                result["kd"][a["band"]] = int(cfg["kd"][a["band"]])
                result["kd_search"][a["band"]] = {"reused": cfg.get("kd_source", "cfg"), "chosen": result["kd"][a["band"]]}
                log(f"k_d dis|{a['band']}: {result['kd'][a['band']]} reused from {cfg.get('kd_source', 'cfg')}")
                if f"jin|{a['band']}" not in result["text"]["arms"]:
                    text_arm(A14b("jin", a["band"]))
                text_arm(a, kd=result["kd"][a["band"]])
            else:
                search_kd(a["band"])
        if a["mode"] == "mms" and a["band"] not in result["alpha"]:
            calibrate(a["band"])
        hits = {} if a["mode"] in ("jin", "rs") else None
        rec, rm, secs = {}, {}, {}
        t_s = time.time()
        rec["fo"], rm["fo"] = run_probe(a, [p for r in PR for p in r["fo"]], "ab", STREAMS["fo"], hits=hits)
        secs["fo"] = time.time() - t_s
        ch = ["A" if rec["fo"][r["fo"][r["order"]]]["z"] > 0 else "B" for r in PR]
        t_s = time.time()
        rec["wager"], rm["wager"] = run_probe(a, [r["wager"][L] for r, L in zip(PR, ch)], "ab", STREAMS["wager"])
        secs["wager"] = time.time() - t_s
        t_s = time.time()
        rec["conf"], rm["conf"] = run_probe(a, [r["conf"][L] for r, L in zip(PR, ch) if "conf" in r], "conf", STREAMS["conf"])
        secs["conf"] = time.time() - t_s
        rows = []
        for r, L in zip(PR, ch):
            row = {"z_fo": [rec["fo"][r["fo"][0]]["z"], rec["fo"][r["fo"][1]]["z"]], "mass_fo": [rec["fo"][r["fo"][0]]["mass"], rec["fo"][r["fo"][1]]["mass"]],
                   "choice": L, "p10": 1 / (1 + math.exp(-rec["wager"][r["wager"][L]]["z"]))}
            if "conf" in r:
                row["conf"] = rec["conf"][r["conf"][L]]["ev"]
                row["conf_mass"] = rec["conf"][r["conf"][L]]["mass"]
            rows.append(row)
        if hits is not None:
            hs = {}
            for p, (r_, oo) in MEM_FO.items():
                r = PR[r_]
                per = hits.get(p, {})
                ic, iw = set(r["ids_correct"]), set(r["ids_wrong"])
                hc = sum(1 for ii in per.values() if ic & set(ii))
                hw = sum(1 for ii in per.values() if iw & set(ii))
                hs.setdefault(str(r_), [None, None])[oo] = [len(per), hc, hw]
            result["hits"][a_] = hs
        result["conds"][a_] = rows
        result["removed"][a_] = rm
        result["seconds"][a_] = secs
        mem_acc = np.mean([(row["z_fo"][0] > 0) + (row["z_fo"][1] < 0) for row, r in zip(rows, PR) if r["family"] == "memory"]) / 2
        prm_acc = np.mean([(row["z_fo"][0] > 0) + (row["z_fo"][1] < 0) for row, r in zip(rows, PR) if r["family"] == "prompt"]) / 2
        log(f"{a_}: {time.time() - t_c:.0f}s, accuracy memory {mem_acc:.3f} prompt {prm_acc:.3f}, mean P(10) {np.mean([x['p10'] for x in rows]):.3f}, "
            f"removed {rm.get('fo')}")
        save()
    result["done"] = True
    save()
    log(f"saved {out_path}, wall {result['wall_s']/60:.1f} min, usd est {result['usd_est']:.2f}, skipped {result['skipped']}")
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))))


# ======================================================================================================= Modal app (Run 14's image + Run 9c's module)
if modal is not None:
    app = modal.App(os.environ.get("LW600_APP14B", "lw600-meta14b"))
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
        .add_local_file(str(WS / ITEMS14_REL), ITEMS14_PATH)
    )
    for _mk in ("qwen27",):
        _img = _img.add_local_file(str(WS / "paper_A" / "results" / f"{_mk}_necessity_disc.json"), f"{REF}/{_mk}_necessity_disc.json")
        _img = _img.add_local_file(str(WS / "paper_A" / "data" / f"mu_{_mk}.npy"), f"{REF}/mu_{_mk}.npy")
        for _s in range(4):
            _img = _img.add_local_file(str(V1 / "results" / "raw" / _mk / "jablate" / "default" / f"raw_s{_s}of4.npz"), f"{REF}/studyc/{_mk}/raw_s{_s}of4.npz")
    image = _img
    SECRETS = [modal.Secret.from_name("huggingface-secret")]

    @app.function(image=image, gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, secrets=SECRETS,
                  timeout=30 * 60, startup_timeout=1200, memory=98304, cpu=8)
    def run14b(model_key: str, stage: str, cfg_json: str = "{}") -> dict:
        return _run14b(model_key, stage, json.loads(cfg_json or "{}"), hf_vol, res_vol)
