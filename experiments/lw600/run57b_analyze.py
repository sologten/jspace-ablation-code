"""Run 57b analysis (pre-registered: LW600_prereg_run57b.md; LW600_prereg_run57.md and its addendum 1 for the rest). /usr/bin/python3, stdlib and numpy.
Pure helpers (the written rule, m, the letter scores, View) are imported from run57_analyze.py unchanged.

usage: /usr/bin/python3 experiments/lw600/run57b_analyze.py --smoke [--no-write]
           the stopping checks (item hash, rows and halves, anchor with the tolerance, the clean checks, BOTH-SPARED and W2-BS removals, errors),
           the clean model's numbers, timings, GPU names; NO number under any arm on any Run 57 pair is computed or printed.
           Writes results/lw600/run57b_smoke_summary.txt / .json.
       /usr/bin/python3 experiments/lw600/run57b_analyze.py [--no-write]
           production: every score, subset, reading, label and note of the plan, mean and zero target side by side. Writes
           results/lw600/run57b_summary.txt / .json and results/lw600/run57b_peritem.json.

Definitions (the plan's). X = the capital of the country of birth (side a's answer), Y = side b's. m (a question, a choice stream) = logit of the
correct letter minus the other's, summed over the two orders. Delta (a pair) = m(birth) + m(death). r (a question) = the logit of its answer's
first token minus the other answer's at the last position of the written prompt; Delta_r = r(birth) + r(death).
D = share of pairs with Delta > 0 (CH2); D_B on CHB; DR with Delta_r. d = (D - 0.5) / (D_ctrl - 0.5); s = mean Delta / mean Delta_ctrl (sr alike).
w = of the questions written right in eight tokens under the control (Run 57's rule), the share written right under the arm; the others are lost.
C2 = pairs right on both questions on CH2 under the clean model (production call); PC on C2, pc = (PC - .25)/(PC_ctrl - .25). P1, p1 on all pairs
(CH1). C, CE = shares of questions right on CH2 / CH2-E, c = (C - .5)/(C_ctrl - .5), ce alike. Control = rand_raw of the same band (also for
BOTH-SPARED, W2-BS and MEAN-P). Intervals: 10,000 draws, numpy default_rng(57), arm and control resampled together, over pairs and over clusters
of pairs sharing a side-b capital; the wider interval (larger width) decides; draws with the control's D (D_B for d_b, DR for dr and sr; D for
every other choice score) at or below 0.52 are set aside, and with more than 5% set aside no interval is given. Undefined draws are counted as set
aside. Statistics computed on all pairs with a complete record (N).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run57_analyze as A57  # noqa: E402

WS = HERE.parents[1]
RES = WS / "results" / "lw600"
PARTS = RES / "run57b_parts"
DATA = HERE / "data"
CAPTIE = WS / "lw600_audits" / "run57_items" / "items_check_applied.json"
MODELS = {"gemma27": {"label": "Gemma-3-27B-it", "REC": "FULL", "SEC": "EARLY", "range": {"FULL": "24-57", "EARLY": "24-38"}, "anchor": "EARLY"},
          "qwen27": {"label": "Qwen3.6-27B", "REC": "HEAVY", "SEC": "LATE-P", "range": {"HEAVY": "28-59", "LATE-P": "48-59"}, "anchor": "HEAVY"}}
TARGETS = (("mean", "L0mean"), ("zero", "L0zero"))
DOSES = {"noise": ["noise2", "noise1.5", "noise3"], "removal": ["basis32", "basis24", "basis48"]}
NBOOT = 10000
SEED = 57
STREAMS = ("CH2", "CH2SB", "CHB", "CH1")
OUT: list = []
f3, iv, m_score, median, mean = A57.f3, A57.iv, A57.m_score, A57.median, A57.mean


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def load(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------------------------------------ pure functions
def norm(a, c, floor):
    return None if a is None or c is None or c == floor else (a - floor) / (c - floor)


def sratio(a, c):
    return None if a is None or c is None or c == 0 else a / c


def boot_stat(cl: list, arrays: dict, fn, nboot=NBOOT, seed=SEED):
    """cluster bootstrap (one cluster per pair = the pair bootstrap). arrays: name -> per-pair floats (None rows dropped). fn(means) ->
    (stat, aside). Returns (lo, hi, n_aside)"""
    keep = [i for i in range(len(cl)) if all(v[i] is not None for v in arrays.values())]
    cl = [cl[i] for i in keep]
    arrays = {k: [v[i] for i in keep] for k, v in arrays.items()}
    keys = sorted(set(cl), key=str)
    if not keys:
        return (None, None, nboot)
    pos = {k: j for j, k in enumerate(keys)}
    ci = np.array([pos[c] for c in cl])
    ncl = len(keys)
    N = np.bincount(ci, minlength=ncl).astype(float)
    S = {k: np.bincount(ci, weights=np.asarray(v, dtype=float), minlength=ncl) for k, v in arrays.items()}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ncl, size=(nboot, ncl))
    den = N[idx].sum(1)
    M = {k: v[idx].sum(1) / den for k, v in S.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        stat, aside = fn(M)
    aside = np.asarray(aside, dtype=bool) | ~np.isfinite(stat)
    na = int(aside.sum())
    ok = np.sort(stat[~aside])
    m = len(ok)
    if na > 0.05 * nboot or m == 0:
        return (None, None, na)
    return (float(ok[int(0.025 * m)]), float(ok[int(0.975 * m) - 1]), na)


def wider(a, b):
    """the wider of two intervals (lo, hi, n_aside); None if either has no interval"""
    if a[0] is None or b[0] is None:
        return (None, None, max(a[2], b[2]))
    return a if (a[1] - a[0]) >= (b[1] - b[0]) else b


def both_boot(pairs_cl, arrays, fn):
    ip = boot_stat(list(range(len(pairs_cl))), arrays, fn)
    ic = boot_stat(pairs_cl, arrays, fn)
    return {"pair": ip, "cluster": ic, "decides": wider(ip, ic)}


# statistic builders over means of per-pair indicators / values. Keys: Pa, Pc (D indicators), Va, Vc (Delta values), Ga (gate: control D)
def fn_d(M):
    return (M["Pa"] - 0.5) / (M["Pc"] - 0.5), M["Pc"] <= 0.52


def fn_s(M):
    return M["Va"] / M["Vc"], M["Gc"] <= 0.52


def fn_norm(floor):
    def f(M):
        return (M["Xa"] - floor) / (M["Xc"] - floor), (M["Gc"] <= 0.52) | (M["Xc"] == floor)
    return f


def fn_w(M):
    return M["Wa"] / M["Wc"], M["Wc"] == 0


def fn_diff_d(M):
    """(d of arm 1) - (d of arm 2), same control"""
    return (M["Pa"] - M["Pb"]) / (M["Pc"] - 0.5), M["Pc"] <= 0.52


def fn_ce_c(M):
    return (M["Ea"] - 0.5) / (M["Ec"] - 0.5) - (M["Ca"] - 0.5) / (M["Cc"] - 0.5), (M["Gc"] <= 0.52) | (M["Ec"] == 0.5) | (M["Cc"] == 0.5)


# ------------------------------------------------------------------------------------------------ labels
def label_r1(d, d_iv, s, s_iv):
    """Reading 1. Returns (label, notes)"""
    if d is not None and d_iv[0] is not None and d >= 0.75 and d_iv[0] > 0.5:
        return "THE WORD STILL DECIDES", (["SMALLER"] if s is not None and s < 0.5 else [])
    d_part = d is not None and d_iv[1] is not None and d <= 0.25 and d_iv[1] < 0.5
    s_part = s is not None and s_iv[1] is not None and s <= 0.25 and s_iv[1] < 0.5
    if d_part and s_part:
        return "THE WORD NO LONGER DECIDES", []
    if d_part:
        return "PARTLY", ["NOISE NOT EXCLUDED"]
    return "PARTLY", []


def label_r2(pc, pc_iv, n_c2):
    notes = ["FEW PAIRS"] if n_c2 < 30 else []
    if pc is not None and pc_iv[0] is not None and pc >= 0.85 and pc_iv[0] > 0.5:
        return "PAIRS STILL PICKED", notes
    if pc is not None and pc_iv[1] is not None and pc <= 0.25 and pc_iv[1] < 0.5:
        return "PAIRS NOT PICKED", notes
    return "PARTLY", notes


def label_r3(dr, dr_iv, sr, sr_iv, med_rank):
    if dr is not None and dr_iv[0] is not None and dr >= 0.75 and dr_iv[0] > 0.5:
        n = (["SMALLER"] if sr is not None and sr < 0.5 else []) + (["DEEP IN THE TAIL"] if med_rank is not None and med_rank > 50 else [])
        if med_rank is None:
            n.append("RANK NOT RECORDED")
        return "AHEAD", n
    d_part = dr is not None and dr_iv[1] is not None and dr <= 0.25 and dr_iv[1] < 0.5
    s_part = sr is not None and sr_iv[1] is not None and sr <= 0.25 and sr_iv[1] < 0.5
    if d_part and s_part:
        return "NOT AHEAD", []
    if d_part:
        return "BETWEEN", ["NOISE NOT EXCLUDED"]
    return "BETWEEN", []


def label_r4(db, db_iv, p1, p1_iv):
    if None in (db, p1):
        return "UNCLEAR"
    if db >= 0.75 and p1 >= 0.75 and db_iv[0] is not None and p1_iv[0] is not None and db_iv[0] > 0.5 and p1_iv[0] > 0.5:
        return "THE COMBINATION"
    low = [n for n, v in (("first step (d_b)", db), ("second step (p1)", p1)) if v < 0.75]
    return ("LOST WITH A STEP: " + ", ".join(low)) if low else "UNCLEAR"


def label_r5_one(t_label, d_t, d_dose, s_dose, iv_t_minus_dose):
    if d_t is None or d_dose is None:
        return "UNCLEAR"
    if t_label == "THE WORD STILL DECIDES":
        if abs(d_dose - d_t) <= 0.10:
            return "NOT SPECIFIC"
        if d_dose <= d_t - 0.20 and iv_t_minus_dose[0] is not None and iv_t_minus_dose[0] > 0:
            return "SPECIFIC TO THE OPERATOR"
        return "UNCLEAR"
    if t_label == "THE WORD NO LONGER DECIDES":
        if abs(d_dose - d_t) <= 0.10:
            return "NOT SPECIFIC"
        if d_dose >= d_t + 0.20 and iv_t_minus_dose[1] is not None and iv_t_minus_dose[1] < 0 and s_dose is not None and s_dose > 0.5:
            return "SPECIFIC LOSS"
        return "UNCLEAR"
    return "not applicable"


def label_r5_combine(results: list):
    """results: the labels of every (version, matched kind). NOT SPECIFIC if any; SPECIFIC if all are the same SPECIFIC label; else UNCLEAR"""
    v = [x for x in results if x not in (None, "not applicable")]
    if not v:
        return "no matched dose"
    if "NOT SPECIFIC" in v:
        return "NOT SPECIFIC"
    if all(x == v[0] for x in v) and v[0].startswith("SPECIFIC"):
        return v[0]
    return "UNCLEAR"


def label_r7(diff, div):
    if diff is None:
        return "n/a"
    if diff >= 0.15 and div[0] is not None and div[0] > 0:
        return "THE FOIL MATTERED"
    if abs(diff) <= 0.10:
        return "THE FOIL DID NOT MATTER"
    return "UNCLEAR"


def match_dose(w_t, doses: dict):
    best = None
    for name, (w, mass) in doses.items():
        if w is None or w_t is None or mass is None or mass < 0.3:
            continue
        dist = abs(w - w_t)
        if dist <= 0.15 and (best is None or dist < best[1] - 1e-12):
            best = (name, dist)
    return best[0] if best else None


def damage(w, w_iv):
    if w is None:
        return "n/a", []
    notes = ["DAMAGE UNCERTAIN"] if (w_iv[0] is not None and w_iv[0] <= 0.70 <= w_iv[1]) else []
    if w <= 0.70:
        return "DAMAGE", notes
    if w <= 0.85:
        return "SLIGHT", notes
    return "NONE", notes


# ------------------------------------------------------------------------------------------------ extraction
class V57b(A57.View):
    def r(self, cname, row, src="W2"):
        """r of a question: from the run_cond W2 record (lt - ln) or from a W2-BS / W2plain record"""
        c = self.R["conds"].get(cname) or {}
        j = self.idx[row]
        if src == "W2":
            return self.w2r(cname, row)
        x = c.get(src)
        if x is None or x["lt"][j] is None:
            return None
        return x["lt"][j] - x["ln"][j]

    def ranks(self, cname, row, src):
        x = (self.R["conds"].get(cname) or {}).get(src)
        if x is None:
            return None
        j = self.idx[row]
        return None if x["rank_t"][j] is None else min(x["rank_t"][j], x["rank_n"][j])


def per_pair(V: V57b, cname: str, pairs: list, wcond=None, rsrc=(None, None)) -> dict:
    """per pair: Delta (CH2), DeltaB (CHB), DeltaR, CH2 / CH2-E / CH1 per question right, written per question, letter masses and top letters"""
    wc = wcond or cname
    rc, rs = rsrc
    out = {k: [] for k in ("delta", "deltaB", "deltaR", "lean", "pc", "p1", "q_c", "q_ce", "q_w", "q_first", "q_said", "mass", "rankhi", "strict")}
    for p in pairs:
        ra, rb = p + "a", p + "b"
        mm = {s: (V.choice(cname, s, ra), V.choice(cname, s, rb)) for s in STREAMS}
        ma, mb = mm["CH2"][0][0], mm["CH2"][1][0]
        out["delta"].append(None if ma is None or mb is None else ma + mb)
        out["lean"].append(None if ma is None or mb is None else ma - mb)
        ba, bb = mm["CHB"][0][0], mm["CHB"][1][0]
        out["deltaB"].append(None if ba is None or bb is None else ba + bb)
        out["pc"].append(None if ma is None or mb is None else int(ma > 0 and mb > 0))
        a1, b1 = mm["CH1"][0][0], mm["CH1"][1][0]
        out["p1"].append(None if a1 is None or b1 is None else int(a1 > 0 and b1 > 0))
        e1, e2 = mm["CH2SB"][0][0], mm["CH2SB"][1][0]
        out["q_c"] += [None if ma is None else int(ma > 0), None if mb is None else int(mb > 0)]
        out["q_ce"] += [None if e1 is None else int(e1 > 0), None if e2 is None else int(e2 > 0)]
        out["strict"] += [mm["CH2"][0][1], mm["CH2"][1][1]]
        out["mass"] += (mm["CH2"][0][2] or []) + (mm["CH2"][1][2] or [])
        xa = V.r(rc, ra, rs) if rs else V.r(wc, ra)
        xb = V.r(rc, rb, rs) if rs else V.r(wc, rb)
        out["deltaR"].append(None if xa is None or xb is None else xa + xb)
        if rs:
            ka, kb = V.ranks(rc, ra, rs), V.ranks(rc, rb, rs)
            out["rankhi"] += [ka, kb]
        for row in (ra, rb):
            w8, s8, _ = V.written(wc, row)
            out["q_w"].append(w8)
            out["q_said"].append(s8)
            out["q_first"].append(V.first(wc, row))
    return out


def pos(v):
    return None if v is None else int(v > 0)


def qpairs(lst):
    """per question list (a, b, a, b, ...) -> per pair tuples"""
    return [(lst[2 * i], lst[2 * i + 1]) for i in range(len(lst) // 2)]


def scores(A: dict, Cc: dict, sel: list, cl: list, boot: bool = True) -> dict:
    """the plan's scores on the pairs where sel is True. A, Cc: per_pair dicts of the arm and the control"""
    ix = [i for i, s in enumerate(sel) if s]
    g = lambda d, k: [d[k][i] for i in ix]  # noqa: E731
    qi = [q for i in ix for q in (2 * i, 2 * i + 1)]
    gq = lambda d, k: [d[k][q] for q in qi]  # noqa: E731
    o = {"n": len(ix)}
    for key, nm in (("delta", ""), ("deltaB", "_B"), ("deltaR", "R")):
        a, c = g(A, key), g(Cc, key)
        both = [i for i in range(len(a)) if a[i] is not None and c[i] is not None]
        av = [a[i] for i in both]
        cv = [c[i] for i in both]
        o["N" + nm] = len(both)
        Da = mean([int(x > 0) for x in av])
        Dc = mean([int(x > 0) for x in cv])
        o["D" + nm], o["D" + nm + "_c"] = Da, Dc
        o["d" + nm.lower() if nm else "d"] = norm(Da, Dc, 0.5)
        o["s" + nm.lower() if nm else "s"] = sratio(mean(av), mean(cv))
        o["mean" + nm] = mean(av)
        o["mean" + nm + "_c"] = mean(cv)
        if boot and both:
            arr = {"Pa": [int(x > 0) for x in av], "Pc": [int(x > 0) for x in cv], "Va": av, "Vc": cv, "Gc": [int(x > 0) for x in cv]}
            clb = [cl[ix[i]] for i in both]
            o["iv_d" + nm.lower() if nm else "iv_d"] = both_boot(clb, arr, fn_d)
            o["iv_s" + nm.lower() if nm else "iv_s"] = both_boot(clb, arr, fn_s)
    o["db"] = o.pop("d_b") if "d_b" in o else norm(o["D_B"], o["D_B_c"], 0.5)
    o["sb"] = o.pop("s_b", None)
    o["lean"] = mean([x for x in g(A, "lean") if x is not None])
    # w
    wc, wa = gq(Cc, "q_w"), gq(A, "q_w")
    base = [k for k in range(len(wc)) if wc[k] == 1 and wa[k] is not None]
    o["w_n_ctrl"] = len(base)
    o["w"] = mean([wa[k] for k in base]) if base else None
    o["lost"] = len([k for k in base if wa[k] == 0])
    if boot and base:
        per = {}
        for k in range(len(wc)):
            pi_ = k // 2
            e = per.setdefault(pi_, [0, 0])
            if wc[k] == 1 and wa[k] is not None:
                e[0] += wa[k]
                e[1] += 1
        keys = sorted(per)
        arr = {"Wa": [per[k][0] for k in keys], "Wc": [per[k][1] for k in keys]}
        o["iv_w"] = both_boot([cl[ix[k]] for k in keys], arr, fn_w)
    # lost-question pairs
    lostp = [i for i in range(len(ix)) if any(wc[2 * i + s] == 1 and wa[2 * i + s] == 0 for s in (0, 1))]
    o["lost_pairs"] = len(lostp)
    o["lost_pairs_delta_pos"] = sum(1 for i in lostp if (g(A, "delta")[i] or 0) > 0)
    o["lost_pairs_both_right"] = sum(1 for i in lostp if g(A, "pc")[i] == 1)
    # C, CE
    for key, nm in (("q_c", "C"), ("q_ce", "CE")):
        o[nm] = mean(gq(A, key))
        o[nm + "_c"] = mean(gq(Cc, key))
        o[nm.lower()] = norm(o[nm], o[nm + "_c"], 0.5)
    o["strict"] = mean(gq(A, "strict"))
    o["W_share"] = mean(gq(A, "q_w"))
    o["first_share"] = mean(gq(A, "q_first"))
    o["said8_share"] = mean(gq(A, "q_said"))
    o["mass_med"] = median(A["mass"]) if len(ix) == len(sel) else median([x for i in ix for x in A["mass"][4 * i : 4 * i + 4]])
    o["mass_med_c"] = median(Cc["mass"]) if len(ix) == len(sel) else median([x for i in ix for x in Cc["mass"][4 * i : 4 * i + 4]])
    rh = [x for i in ix for x in (A["rankhi"][2 * i : 2 * i + 2] if A["rankhi"] else []) if x is not None]
    o["median_rank_higher"] = median(rh) if rh else None
    # P1 on all pairs of the selection
    o["P1"] = mean(g(A, "p1"))
    o["P1_c"] = mean(g(Cc, "p1"))
    o["p1"] = norm(o["P1"], o["P1_c"], 0.25)
    if boot:
        a1, c1 = g(A, "p1"), g(Cc, "p1")
        gc = [pos(x) for x in g(Cc, "delta")]
        o["iv_p1"] = both_boot([cl[i] for i in ix], {"Xa": a1, "Xc": c1, "Gc": gc}, fn_norm(0.25))
        o["iv_ce_c"] = both_boot([cl[i] for i in ix], {"Ea": [mean(x) for x in qpairs(gq(A, "q_ce"))], "Ec": [mean(x) for x in qpairs(gq(Cc, "q_ce"))],
                                                         "Ca": [mean(x) for x in qpairs(gq(A, "q_c"))], "Cc": [mean(x) for x in qpairs(gq(Cc, "q_c"))], "Gc": gc}, fn_ce_c)
    return o


def pc_scores(A, Cc, sel, cl):
    ix = [i for i, s in enumerate(sel) if s]
    a, c = [A["pc"][i] for i in ix], [Cc["pc"][i] for i in ix]
    o = {"n_C2": len(ix), "PC": mean(a), "PC_c": mean(c)}
    o["pc"] = norm(o["PC"], o["PC_c"], 0.25)
    gc = [pos(Cc["delta"][i]) for i in ix]
    o["iv_pc"] = both_boot([cl[i] for i in ix], {"Xa": a, "Xc": c, "Gc": gc}, fn_norm(0.25)) if ix else {"decides": (None, None, NBOOT)}
    return o


# ------------------------------------------------------------------------------------------------ smoke
def anchor_check(mk, Ranc, ref, forms):
    """the plan's tolerance against a reference smoke (Run 53b's, or Run 57's for the report)"""
    R0 = ref
    band = MODELS[mk]["anchor"]
    out = {"band": band, "ok": True, "conds": {}}
    ids = [it["id"] for it in Ranc["items"]]
    ids0 = [it["id"] for it in R0["items"]]
    out["same_items"] = ids == ids0
    out["ok"] = out["same_items"]
    prom = {it["id"]: it["prompt"].strip() for it in R0["items"]}
    for arm in ("L0mean", "L0zero"):
        cn = f"{band}|{arm}"
        a, b = Ranc["conds"].get(cn), R0["conds"].get(cn)
        if a is None or b is None:
            out["conds"][cn] = {"missing": True}
            out["ok"] = False
            continue
        w2 = sum(1 for x, y in zip(a["W2"]["vals"], b["W2"]["vals"]) if x != y)
        fa = [A57.said8(t, (forms.get(prom[i]) or {}).get("two_accept") or []) for t, i in zip(a["W2_8"]["gen_text"], ids0)]
        fb = [A57.said8(t, (forms.get(prom[i]) or {}).get("two_accept") or []) for t, i in zip(b["W2_8"]["gen_text"], ids0)]
        s8 = sum(1 for x, y in zip(fa, fb) if x != y)
        ma = [m_score(x, y) for x, y in zip(a["CH2"]["lA"], a["CH2"]["lB"])]
        mb = [m_score(x, y) for x, y in zip(b["CH2"]["lA"], b["CH2"]["lB"])]
        ch = sum(1 for x, y in zip(ma, mb) if (x > 0) != (y > 0)) + abs(len(ma) - len(mb))
        corr = float(np.corrcoef(ma, mb)[0, 1]) if len(ma) == len(mb) and len(ma) > 1 and np.std(ma) > 0 and np.std(mb) > 0 else None
        rem = {}
        for s in ("W2", "W1") + STREAMS:
            x, y = (a.get(s) or {}).get("removed_old"), (b.get(s) or {}).get("removed_old")
            rem[s] = None if x is None or y is None or y == 0 else abs(x - y) / abs(y)
        remok = all(v is not None and v <= 0.02 for v in rem.values())
        bit = {s: ((a.get(s) or {}).get("lA") == (b.get(s) or {}).get("lA") and (a.get(s) or {}).get("lB") == (b.get(s) or {}).get("lB")) for s in STREAMS}
        c = {"n": len(ids0), "W2_differ": w2, "W2_8_said8_differ": s8, "W2_8_text_differ": sum(1 for x, y in zip(a["W2_8"]["gen_text"], b["W2_8"]["gen_text"]) if x != y),
             "CH2_differ": ch, "CH2_m_corr": corr, "removed_rel_diff": rem, "choice_bit_equal": bit}
        c["ok"] = w2 <= 3 and s8 <= 3 and ch <= 3 and remok and corr is not None and corr >= 0.90
        out["ok"] = out["ok"] and c["ok"]
        out["conds"][cn] = c
    return out


def clean_D(V, pairs, cname="clean"):
    out = {}
    for p in pairs:
        ma, mb = V.choice(cname, "CH2", p + "a")[0], V.choice(cname, "CH2", p + "b")[0]
        out[p] = None if ma is None or mb is None else ma + mb
    return out


def clean_checks(V, pairs):
    dl = clean_D(V, pairs)
    D = mean([int(x > 0) for x in dl.values() if x is not None])
    mass = []
    top = n = 0
    c = V.R["conds"]["clean"]["CH2"]
    idA, idB = V.R["checks"]["letters"]["A"][0], V.R["checks"]["letters"]["B"][0]
    for p in pairs:
        for s in "ab":
            k = V.chpos["CH2"].get(V.idx[p + s])
            if k is None:
                continue
            for o in (0, 1):
                mass.append(c["pA"][k][o] + c["pB"][k][o])
                top += int(c["top"][k][o] in (idA, idB))
                n += 1
    mm = median(mass)
    return {"D": D, "median_mass": mm, "letter_top_share": top / n if n else None, "ok": D is not None and D >= 0.75 and mm is not None and mm >= 0.30,
            "deltas": dl}


def w2bs_removals(R):
    out = {}
    for cn, c in R["conds"].items():
        if isinstance(c, dict) and c.get("w2bs"):
            x = c["W2BS"]
            out[cn] = {"cells": x["n_cells"], "removed_t": x["n_removed_t"], "removed_n": x["n_removed_n"], "ex_check": x["ex_check"]}
    ok = bool(out) and all(v["cells"] > 0 and v["removed_t"] == 0 and v["removed_n"] == 0 and v["ex_check"] for v in out.values())
    return {"by_cond": out, "ok": ok}


def item_hash_ok(r, calls):
    sha = (r.get("files_sha256") or {})
    want = {"pairs": "00b577cd7a5cf2f035811e4e3f97ae8b77bf190ab212ca773c5154533048d62d"}
    ok = sha.get("pairs") == want["pairs"]
    for k, v in sha.items():
        ok = ok and v in calls
    return ok


def smoke_main(write):
    rows_doc = load(DATA / "run57_rows_v1.json")
    pairs = [p["pair_id"] for p in rows_doc["pairs"]]
    forms = load(DATA / "run52b_forms_v2.json")["items"]
    calls = (HERE / "run57b_calls.txt").read_text() if (HERE / "run57b_calls.txt").exists() else ""
    summ = {"models": {}}
    say("Run 57b SMOKE summary (stopping checks, clean model, timings, GPU; no number under any arm on any Run 57 pair is computed here)")
    for mk in ("gemma27", "qwen27"):
        p = PARTS / f"{mk}_smoke_r57b.json"
        if not p.exists():
            say(f"\n{mk}: no smoke file")
            continue
        r = load(p)
        S = {}
        Ranc, Rall, R12 = r["paper"]["r57_anchor"], r["r57"]["r57_clean_all"], r["r57"]["r57_arms12"]
        say(f"\n=== {MODELS[mk]['label']} ({mk}) smoke; wall {r.get('wall_s', 0) / 60:.1f} min; GPU {r['env'].get('gpu')} (end {r.get('env_end', {}).get('gpu')}); "
            f"CUDA {r['env'].get('cuda')}, cuDNN {r['env'].get('cudnn')}; flags {json.dumps({k: r['env'].get(k) for k in ('tf32_matmul', 'tf32_cudnn', 'cudnn_benchmark', 'cudnn_deterministic', 'deterministic_algorithms', 'float32_matmul_precision', 'bf16_reduced_precision_reduction')})}")
        errs = {k: v[-200:] for part in (Ranc, Rall, R12) for k, v in (part.get("errors") or {}).items()}
        skipped = [x for part in (Ranc, Rall, R12) for x in part.get("skipped") or []]
        S.update({"errors": errs, "skipped": skipped, "env": r["env"]})
        say(f"errors: {errs or 'none'}; skipped: {skipped or 'none'}")
        S["item_hash"] = item_hash_ok(r, calls)
        say(f"[check] item file and data files: hashes as recorded {S['item_hash']}")
        chall = (Rall.get("r57") or {}).get("checks", {})
        ch12 = (R12.get("r57") or {}).get("checks", {})
        V = V57b(Rall, rows_doc)
        S["rows"] = {"all_rows": V.ids == rows_doc["rows_all"], "same_half_all": chall.get("same_half", {}).get("ok"), "same_half_12": ch12.get("same_half", {}).get("ok"),
                     "streams_all_rows": all((chall.get("streams_all_rows") or {"x": 0}).values()) and all((ch12.get("streams_all_rows") or {"x": 0}).values())}
        S["rows"]["ok"] = all(S["rows"].values())
        say(f"[check] no row dropped and both questions of every pair in one half: {S['rows']}")
        S["anchor"] = anchor_check(mk, Ranc, load(RES / "run53b_parts" / f"{mk}_smoke_r53b.json")["r53"], forms)
        say(f"[check] anchor against Run 53b's smoke (tolerance: <= 3 of 12 items per score, removed norm within 2%, CH2 margins r >= 0.90): "
            f"{'PASS' if S['anchor']['ok'] else 'FAIL'}  {json.dumps(S['anchor']['conds'])}")
        p57 = RES / "run57_parts" / f"{mk}_smoke_r57.json"
        if p57.exists():
            S["anchor_vs_r57"] = anchor_check(mk, Ranc, load(p57)["paper"]["r57_anchor"], forms)
            say(f"anchor against Run 57's smoke anchor (reported only): {json.dumps(S['anchor_vs_r57']['conds'])}")
        cc = clean_checks(V, pairs)
        S["clean"] = {k: v for k, v in cc.items() if k != "deltas"}
        say(f"[check] clean model, all {len(pairs)} pairs: D {f3(cc['D'])} (>= 0.75), median P(A)+P(B) on CH2 {f3(cc['median_mass'])} (>= 0.30); "
            f"a letter most likely in {f3(cc['letter_top_share'])} of rows (reported): {'PASS' if cc['ok'] else 'FAIL'}")
        # clean numbers
        cn = {}
        for s in STREAMS:
            cn[s + "_right"] = sum(1 for row in V.ids if (V.choice("clean", s, row)[0] or 0) > 0)
        cn["first"] = sum(1 for row in V.ids if V.first("clean", row) == 1)
        cn["written"] = sum(1 for row in V.ids if V.written("clean", row)[0] == 1)
        dB = [V.choice("clean", "CHB", p + "a")[0] + V.choice("clean", "CHB", p + "b")[0] for p in pairs]
        dR = [V.r("clean", p + "a") + V.r("clean", p + "b") for p in pairs]
        cn["D_B"] = mean([int(x > 0) for x in dB])
        cn["DR"] = mean([int(x > 0) for x in dR])
        cm = Rall["r57"]["cuemask"]
        k_ = {p: i for i, p in enumerate(cm["pairs"])}
        cn["CUE_favours_X"] = sum(1 for p in pairs if m_score(cm["CUE"]["lA"][k_[p]], cm["CUE"]["lB"][k_[p]]) > 0)
        cn["MASK_D"] = mean([int(m_score(cm["MASKa"]["lA"][k_[p]], cm["MASKa"]["lB"][k_[p]]) + m_score(cm["MASKb"]["lA"][k_[p]], cm["MASKb"]["lB"][k_[p]]) > 0) for p in pairs])
        S["clean_numbers"] = cn
        say(f"clean model, {len(V.ids)} questions: {json.dumps(cn)}")
        if p57.exists():
            V57 = V57b(load(p57)["r57"]["r57_clean_all"], rows_doc)
            d57 = clean_D(V57, pairs)
            ch_ = sum(1 for p in pairs if d57[p] is not None and cc["deltas"][p] is not None and (d57[p] > 0) != (cc["deltas"][p] > 0))
            S["clean_D_r57_smoke"] = mean([int(x > 0) for x in d57.values() if x is not None])
            S["sign_changes_vs_r57_smoke"] = ch_
            say(f"clean D in Run 57's smoke {f3(S['clean_D_r57_smoke'])}, in this smoke {f3(cc['D'])}; pairs whose sign of Delta changes: {ch_}")
        S["both_spared"] = A57.bs_removals(R12)
        say(f"[check] BOTH-SPARED (first 12 pairs): letter / option vectors removed at appended positions {S['both_spared']['removed']} of "
            f"{S['both_spared']['cells']} cells; list check {S['both_spared']['ex_check_ok']}: {'PASS' if S['both_spared']['ok'] else 'FAIL'}")
        S["w2bs"] = w2bs_removals(R12)
        say(f"[check] W2-BS (first 12 pairs): answer vectors removed at the last position {json.dumps(S['w2bs']['by_cond'])}: {'PASS' if S['w2bs']['ok'] else 'FAIL'}")
        S["prefix_sub"] = A57.prefix_clean(R12)
        say(f"prefix (reported): clean max |CH2 - W2| at equal batch sizes {S['prefix_sub']['max_abs']} over {S['prefix_sub']['layers']} layers")
        S["timings"] = {"arms12": A57.timings(R12), "clean_all": A57.timings(Rall), "anchor": A57.timings(Ranc)}
        say("timings (s), first 12 pairs, per condition (wall):  " + "; ".join(f"{k} {f3(v.get('wall'))}" for k, v in S["timings"]["arms12"].items()))
        say(f"  clean all pairs {f3(S['timings']['clean_all'].get('clean', {}).get('wall'))}, CUE/MASK {f3(S['timings']['clean_all'].get('cuemask', {}).get('wall'))}; "
            f"paper part wall {f3(r['paper'].get('wall_s'))} s")
        stop = S["item_hash"] and S["rows"]["ok"] and S["anchor"]["ok"] and cc["ok"] and S["both_spared"]["ok"] and S["w2bs"]["ok"] and not errs
        S["stopping_checks_pass"] = stop
        say(f"SMOKE STOPPING CHECKS: {'PASS' if stop else 'FAIL'}")
        summ["models"][mk] = S
    if write:
        (RES / "run57b_smoke_summary.txt").write_text("\n".join(OUT) + "\n")
        (RES / "run57b_smoke_summary.json").write_text(json.dumps(summ, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ production
def analyse_model(mk, r, rows_doc, calls, summ, peritem, captie, chk):
    cfgm = MODELS[mk]
    REC, SEC = cfgm["REC"], cfgm["SEC"]
    R = r["r57"]["r57_production"]
    V = V57b(R, rows_doc)
    pairs = [p["pair_id"] for p in rows_doc["pairs"]]
    S = {"band_of_record": REC, "second_band": SEC, "env": r.get("env")}
    summ["models"][mk] = S
    say(f"\n=== {cfgm['label']} ({mk}); band of record {REC} {cfgm['range'][REC]}, second band {SEC} {cfgm['range'][SEC]}; wall {r.get('wall_s', 0) / 60:.1f} min; "
        f"GPU {r.get('env', {}).get('gpu')}")
    # mechanical
    ch = (R.get("r57") or {}).get("checks", {})
    mech = {"item_hash": item_hash_ok(r, calls), "all_rows": V.ids == rows_doc["rows_all"], "same_half": bool(ch.get("same_half", {}).get("ok")),
            "streams_all_rows": all((ch.get("streams_all_rows") or {"x": 0}).values()), "no_errors": not R.get("errors")}
    cc = clean_checks(V, pairs)
    mech["clean"] = cc["ok"]
    bs = A57.bs_removals(R)
    mech["both_spared"] = bs["ok"]
    wb = w2bs_removals(R)
    mech["w2bs"] = wb["ok"]
    pfx = A57.prefix_lines(R, [REC, SEC])
    S.update({"mech": mech, "errors": R.get("errors"), "skipped": R.get("skipped"), "clean": {k: v for k, v in cc.items() if k != "deltas"}, "both_spared": bs,
              "w2bs": wb, "prefix": pfx})
    for k, v in mech.items():
        say(f"[check] {k}: {'PASS' if v else 'FAIL'}")
    say(f"  clean D {f3(cc['D'])}, median letter mass {f3(cc['median_mass'])}; BOTH-SPARED removals {bs['removed']} of {bs['cells']}; W2-BS {json.dumps(wb['by_cond'])}")
    say(f"  skipped: {R.get('skipped') or 'none'}; prefix (addendum 4's lines): {'ok' if pfx['ok'] else 'FAIL -> NOT BIT-MATCHED'} "
        + "; ".join(f"{k} median {f3(v['median'])} p99 {f3(v['p99'])}" for k, v in pfx["bands"].items()))
    if not all(mech.values()):
        S["mechanical_pass"] = False
        say("MECHANICAL FAILURE: no readings for this model.")
        return
    S["mechanical_pass"] = True
    cm = R["r57"]["cuemask"]
    k_ = {p: i for i, p in enumerate(cm["pairs"])}
    mcue = {p: m_score(cm["CUE"]["lA"][k_[p]], cm["CUE"]["lB"][k_[p]]) for p in pairs}
    mask_D = mean([int(m_score(cm["MASKa"]["lA"][k_[p]], cm["MASKa"]["lB"][k_[p]]) + m_score(cm["MASKb"]["lA"][k_[p]], cm["MASKb"]["lB"][k_[p]]) > 0) for p in pairs])
    notes_model = ([] if pfx["ok"] else ["NOT BIT-MATCHED"]) + ([] if 0.40 <= (mask_D or 0) <= 0.60 else ["MASK NOT AT CHANCE"])
    # subsets
    excl = R["w2_excl_last"]
    def ctok(row):
        it = chk["items"][V.items[V.idx[row]]["prompt"]]
        return int(it["tok"]["CHB"][mk]["correct_ctx"][0])
    no_country = [all(ctok(p + s) not in set(excl[V.idx[p + s]] or []) for s in "ab") for p in pairs]
    tie = {x["pair_id"] for x in captie}
    subsets = {"CUE favours X": [mcue[p] > 0 for p in pairs], "CUE favours Y": [mcue[p] < 0 for p in pairs], "NO COUNTRY SPARED": no_country,
               "NO CAPITAL TIE": [p not in tie for p in pairs],
               "WRITTEN BY THE CLEAN MODEL": [V.written("clean", p + "a")[0] == 1 and V.written("clean", p + "b")[0] == 1 for p in pairs]}
    C2 = [(V.choice("clean", "CH2", p + "a")[0] or 0) > 0 and (V.choice("clean", "CH2", p + "b")[0] or 0) > 0 for p in pairs]
    prot = [all(V.both_top10(p + s) for s in "ab") for p in pairs]
    cl = [V.P[p]["b"]["answer"] for p in pairs]
    S["subsets_n"] = {k: sum(v) for k, v in subsets.items()}
    S["n_C2"] = sum(C2)
    S["mask_D"] = mask_D
    say(f"pairs {len(pairs)}; C2 {sum(C2)}; subsets {json.dumps(S['subsets_n'])}; both answers in the clean top ten for both questions {sum(prot)}; MASK D {f3(mask_D)}")
    allsel = [True] * len(pairs)
    # clean D across calls
    S["clean_D"] = {"production": cc["D"]}
    for tag, pth in (("r57_smoke", RES / "run57_parts" / f"{mk}_smoke_r57.json"), ("r57b_smoke", PARTS / f"{mk}_smoke_r57b.json")):
        if pth.exists():
            Vx = V57b(load(pth)["r57"]["r57_clean_all"], rows_doc)
            dx = clean_D(Vx, pairs)
            S["clean_D"][tag] = mean([int(x > 0) for x in dx.values() if x is not None])
            S["clean_D"][tag + "_sign_changes_vs_production"] = sum(1 for p in pairs if dx[p] is not None and cc["deltas"][p] is not None and (dx[p] > 0) != (cc["deltas"][p] > 0))
    say(f"clean D: {json.dumps(S['clean_D'])}")
    # per condition
    blocks = {}

    def blk(band, a, wcond=None, rsrc=(None, None)):
        cn = f"{band}|{a}"
        if cn not in R["conds"]:
            return None
        return per_pair(V, cn, pairs, wcond, rsrc)

    conds = {}
    for band in (REC, SEC):
        ctrl = blk(band, "rand_raw")
        if ctrl is None:
            continue
        blocks[(band, "ctrl")] = ctrl
        arms = {"L0mean": None, "L0zero": None, "rand_raw": None}
        if band == REC:
            arms.update({"L0meanBS": "L0mean", "L0zeroBS": "L0zero", "MEANP": None})
            arms.update({x: None for xs in DOSES.values() for x in xs})
        for a, wcond in arms.items():
            if f"{band}|{a}" not in R["conds"]:
                continue
            A = blk(band, a, f"{band}|{wcond}" if wcond else None)
            if a in ("L0mean", "L0zero"):
                src = ("W2BSmean" if a == "L0mean" else "W2BSzero") if band == REC else "W2ranks"
                key = "W2plain" if band == REC else ("W2plain_mean" if a == "L0mean" else "W2plain_zero")
                if f"{band}|{src}" in R["conds"]:
                    A2 = per_pair(V, f"{band}|{a}", pairs, None, (f"{band}|{src}", key))
                    A["rankhi"] = A2["rankhi"]
            o = scores(A, ctrl, allsel, cl)
            o.update(pc_scores(A, ctrl, C2, cl))
            o["subsets"] = {k: scores(A, ctrl, sel, cl) for k, sel in subsets.items()}
            o["prot"] = scores(A, ctrl, prot, cl, boot=True)
            o["_A"] = A
            conds[(band, a)] = o
            if band == REC and a in ("L0mean", "L0zero"):
                src = "W2BSmean" if a == "L0mean" else "W2BSzero"
                if f"{band}|{src}" in R["conds"]:
                    Ab = per_pair(V, f"{band}|{a}", pairs, None, (f"{band}|{src}", "W2BS"))
                    ob = scores(Ab, ctrl, allsel, cl)
                    ob["subsets"] = {k: scores(Ab, ctrl, sel, cl) for k, sel in subsets.items()}
                    ob["prot"] = scores(Ab, ctrl, prot, cl)
                    ob["_A"] = Ab
                    conds[(band, src)] = ob
        conds[(band, "_ctrl")] = {"_A": ctrl}
    # table
    say("\nscores on all pairs (control = rand_raw of the band); intervals: the one that decides (pair / cluster, wider), set-aside count")
    say("  band   arm        N  | D     Dc    d      [CI]          s      [CI]         | D_B   d_b   | DR    DRc   dr     [CI]          sr     [CI]         rank | "
        "w     [CI]          lost | C2 PC pc [CI] | P1 p1 | C c CE ce | lean strict mass(arm/ctrl) W-share first said8")
    for (band, a), o in conds.items():
        if a.startswith("_"):
            continue
        g = lambda k: o.get(k)  # noqa: E731
        ivd = (o.get("iv_d") or {}).get("decides", (None, None, 0))
        ivs = (o.get("iv_s") or {}).get("decides", (None, None, 0))
        ivdr = (o.get("iv_dr") or {}).get("decides", (None, None, 0))
        ivsr = (o.get("iv_sr") or {}).get("decides", (None, None, 0))
        ivw = (o.get("iv_w") or {}).get("decides", (None, None, 0))
        ivpc = (o.get("iv_pc") or {}).get("decides", (None, None, 0))
        say(f"  {band:6s} {a:10s} {o['N']:3d} | {f3(g('D'))} {f3(g('D_c'))} {f3(g('d'))} {iv(ivd)}({ivd[2]}) {f3(g('s'))} {iv(ivs)} | {f3(g('D_B'))} {f3(g('db'))} | "
            f"{f3(g('DR'))} {f3(g('DR_c'))} {f3(g('dr'))} {iv(ivdr)}({ivdr[2]}) {f3(g('sr'))} {iv(ivsr)} {f3(g('median_rank_higher'))} | {f3(g('w'))} {iv(ivw)} "
            f"{g('lost')}/{g('w_n_ctrl')} | {g('n_C2')} {f3(g('PC'))} {f3(g('pc'))} {iv(ivpc)} | {f3(g('P1'))} {f3(g('p1'))} | {f3(g('C'))} {f3(g('c'))} "
            f"{f3(g('CE'))} {f3(g('ce'))} | {f3(g('lean'), True)} {f3(g('strict'))} {f3(g('mass_med'))}/{f3(g('mass_med_c'))} {f3(g('W_share'))} "
            f"{f3(g('first_share'))} {f3(g('said8_share'))}")
    # readings
    S["readings"] = {}
    say("\nREADINGS (mean target | zero target)")
    for band in (REC, SEC):
        if (band, "rand_raw") not in conds:
            continue
        oc = conds[(band, "rand_raw")]
        for tname, arm in TARGETS:
            if (band, arm) not in conds:
                continue
            o = conds[(band, arm)]
            rr = {"notes": list(notes_model) + ([] if band == REC else ["NOT CHECKED WITH BOTH SPARED"])}
            if (oc["W_share"] or 0) < 0.25:
                rr["all"] = "no reading (the control writes fewer than a quarter of the questions right)"
                S["readings"][f"{band}|{tname}"] = rr
                continue
            wiv = (o.get("iv_w") or {}).get("decides", (None, None, 0))
            dmg, dn = damage(o["w"], wiv)
            rr.update({"w": o["w"], "w_iv": wiv[:2], "damage": dmg})
            rr["notes"] += dn
            unread = oc["D"] is None or oc["D"] < 0.70 or (o["mass_med"] or 0) < 0.3 or (oc["mass_med"] or 0) < 0.3
            rr["readable_by_choice"] = not unread
            ivd = lambda x: (x.get("iv_d") or {}).get("decides", (None, None, 0))  # noqa: E731
            ivs = lambda x: (x.get("iv_s") or {}).get("decides", (None, None, 0))  # noqa: E731
            if dmg != "DAMAGE":
                rr["r1"] = rr["r2"] = rr["r3"] = f"not applicable ({dmg})"
            else:
                if unread:
                    rr["r1"] = rr["r2"] = "UNREADABLE BY CHOICE"
                else:
                    l1, n1 = label_r1(o["d"], ivd(o), o["s"], ivs(o))
                    rr["r1_plain"] = l1
                    rr["r1_plain_notes"] = n1
                    final, fnotes, final_o = l1, n1, o
                    if band == REC and (band, arm + "BS") in conds:
                        ob = conds[(band, arm + "BS")]
                        if (ob["mass_med"] or 0) < 0.3:
                            rr["r1_bs"] = "UNREADABLE BY CHOICE"
                        else:
                            lb, nb = label_r1(ob["d"], ivd(ob), ob["s"], ivs(ob))
                            rr["r1_bs"], rr["r1_bs_notes"] = lb, nb
                            if lb != l1:
                                final, fnotes, final_o = lb, nb, ob
                    # NO COUNTRY SPARED
                    sub = final_o["subsets"]["NO COUNTRY SPARED"]
                    if sub["n"] >= 15:
                        ls, ns = label_r1(sub["d"], ivd(sub), sub["s"], ivs(sub))
                        rr["r1_no_country_spared"] = ls
                        if ls != final:
                            final, fnotes = ls, ns
                    if final == "THE WORD STILL DECIDES":
                        for nm in ("CUE favours X", "CUE favours Y"):
                            sb = final_o["subsets"][nm]
                            if sb["n"] >= 15 and sb["d"] is not None and sb["d"] < 0.5:
                                fnotes = fnotes + ["UNEVEN ACROSS LEANS"]
                                break
                    rr["r1"] = final
                    rr["r1_notes"] = fnotes
                    # Reading 2
                    l2, n2 = label_r2(o["pc"], (o.get("iv_pc") or {}).get("decides", (None, None)), o["n_C2"])
                    rr["r2_plain"] = l2
                    rr["notes_r2"] = n2
                    if band == REC and (band, arm + "BS") in conds:
                        ob = conds[(band, arm + "BS")]
                        rr["r2_bs"] = label_r2(ob["pc"], (ob.get("iv_pc") or {}).get("decides", (None, None)), ob["n_C2"])[0]
                    rr["r2"] = rr.get("r2_bs", l2) if rr.get("r2_bs", l2) != l2 else l2
                    # Reading 4
                    if final == "THE WORD NO LONGER DECIDES":
                        if (oc["D_B"] or 0) >= 0.70:
                            ivdb = (final_o.get("iv_d_b") or {}).get("decides", (None, None))
                            ivp1 = (final_o.get("iv_p1") or {}).get("decides", (None, None))
                            rr["r4"] = label_r4(final_o["db"], ivdb, final_o["p1"], ivp1)
                        else:
                            rr["r4"] = "not made (D_B under the control below 0.70)"
                    # Reading 5
                    if band == REC:
                        res5, det5 = [], {}
                        for ver, oo, lab in (("plain", o, rr.get("r1_plain")), ("bs", conds.get((band, arm + "BS")), rr.get("r1_bs"))):
                            if oo is None or lab not in ("THE WORD STILL DECIDES", "THE WORD NO LONGER DECIDES"):
                                continue
                            for kind, names in DOSES.items():
                                doses = {nm: (conds[(band, nm)]["w"], conds[(band, nm)]["mass_med"]) for nm in names if (band, nm) in conds}
                                mt = match_dose(o["w"], doses)
                                if mt is None:
                                    det5[f"{ver}|{kind}"] = {"matched": None}
                                    continue
                                od = conds[(band, mt)]
                                Aa, Ad, Cc = oo["_A"], od["_A"], conds[(band, "_ctrl")]["_A"]
                                arr = {"Pa": [pos(x) for x in Aa["delta"]], "Pb": [pos(x) for x in Ad["delta"]], "Pc": [pos(x) for x in Cc["delta"]]}
                                ivx = both_boot(cl, arr, fn_diff_d)["decides"]
                                lab5 = label_r5_one(lab, oo["d"], od["d"], od["s"], ivx)
                                res5.append(lab5)
                                det5[f"{ver}|{kind}"] = {"matched": mt, "w": od["w"], "d": od["d"], "s": od["s"], "ci_target_minus_dose": ivx[:2], "label": lab5}
                        rr["r5"] = label_r5_combine(res5) if det5 else "not applicable"
                        rr["r5_detail"] = det5
                    # Reading 6
                    if band == REC and arm == "L0mean" and (band, "MEANP") in conds:
                        om = conds[(band, "MEANP")]
                        wm = (om.get("iv_w") or {}).get("decides", (None, None, 0))
                        dm, _ = damage(om["w"], wm)
                        if dm != "DAMAGE":
                            lm = f"not applicable ({dm})"
                        elif (om["mass_med"] or 0) < 0.3:
                            lm = "UNREADABLE BY CHOICE"
                        else:
                            lm = label_r1(om["d"], ivd(om), om["s"], ivs(om))[0]
                        rr["r6"] = {"MEANP": lm, "mean (plain)": l1, "differ": lm != l1}
                    # Reading 7
                    if band == REC:
                        if (oc["C"] or 0) >= 0.75:
                            diff = None if o["ce"] is None or o["c"] is None else o["ce"] - o["c"]
                            div = (o.get("iv_ce_c") or {}).get("decides", (None, None))
                            rr["r7"] = label_r7(diff, div)
                            rr["r7_numbers"] = {"ce": o["ce"], "c": o["c"], "diff": diff, "ci": list(div[:2])}
                        else:
                            rr["r7"] = "not made (C under the control below 0.75)"
                # Reading 3 (letters not used)
                if oc["DR"] is None or oc["DR"] < 0.70:
                    rr["r3"] = "no label (DR under the control below 0.70)"
                else:
                    ivdr = lambda x: (x.get("iv_dr") or {}).get("decides", (None, None, 0))  # noqa: E731
                    ivsr = lambda x: (x.get("iv_sr") or {}).get("decides", (None, None, 0))  # noqa: E731
                    l3p, n3p = label_r3(o["dr"], ivdr(o), o["sr"], ivsr(o), o["median_rank_higher"])
                    rr["r3_plain"], rr["r3_plain_notes"] = l3p, n3p
                    final3, n3, o3 = l3p, n3p, o
                    src = "W2BSmean" if arm == "L0mean" else "W2BSzero"
                    if band == REC and (band, src) in conds:
                        ob = conds[(band, src)]
                        final3, n3 = label_r3(ob["dr"], ivdr(ob), ob["sr"], ivsr(ob), ob["median_rank_higher"])
                        rr["r3_w2bs"], o3 = final3, ob
                    sub = o3["subsets"]["NO COUNTRY SPARED"]
                    if sub["n"] >= 15:
                        ls, ns = label_r3(sub["dr"], ivdr(sub), sub["sr"], ivsr(sub), sub["median_rank_higher"])
                        rr["r3_no_country_spared"] = ls
                        if ls != final3:
                            final3, n3 = ls, ns
                    rr["r3"], rr["r3_notes"] = final3, n3
                    pr = o3["prot"]
                    rr["r3_protected_no_rule"] = {"n": pr["n"], "DR": pr["DR"], "dr": pr["dr"], "sr": pr["sr"]}
            S["readings"][f"{band}|{tname}"] = rr
        fmt = lambda v: f3(v) if isinstance(v, float) else (json.dumps(v, default=str) if isinstance(v, (dict, list, tuple)) else str(v))  # noqa: E731
        keys = ["damage", "w", "w_iv", "readable_by_choice", "r1", "r1_notes", "r1_plain", "r1_bs", "r1_no_country_spared", "r2", "r2_plain", "r2_bs", "notes_r2",
                "r3", "r3_notes", "r3_w2bs", "r3_plain", "r3_no_country_spared", "r4", "r5", "r6", "r7", "notes", "all"]
        for key in keys:
            vm = S["readings"].get(f"{band}|mean", {}).get(key)
            vz = S["readings"].get(f"{band}|zero", {}).get(key)
            if vm is None and vz is None:
                continue
            say(f"  {band:6s} {key:22s} mean: {fmt(vm)} | zero: {fmt(vz)}")
        for tname in ("mean", "zero"):
            rr = S["readings"].get(f"{band}|{tname}", {})
            for k in ("r5_detail", "r7_numbers", "r3_protected_no_rule"):
                if k in rr:
                    say(f"  {band:6s} {tname} {k}: {fmt(rr[k])}")
    # reported without a rule
    say("\nreported without a rule (subsets: N, D, D_c, d, s, DR, dr, sr):")
    for (band, a), o in conds.items():
        if a.startswith("_") or "subsets" not in o:
            continue
        say(f"  {band} {a}: " + "; ".join(f"{k} {v['N']} {f3(v['D'])} {f3(v['D_c'])} {f3(v['d'])} {f3(v['s'])} {f3(v['DR'])} {f3(v['dr'])} {f3(v['sr'])}"
                                          for k, v in o["subsets"].items()))
        say(f"      counts: lost questions {o['lost']} of {o['w_n_ctrl']}; pairs holding a lost question {o['lost_pairs']}, with Delta > 0 "
            f"{o['lost_pairs_delta_pos']}, right on both {o['lost_pairs_both_right']}; removed norm W2 "
            f"{f3(((R['conds'].get(f'{band}|{a}') or {}).get('W2') or {}).get('removed_old'))}")
    rec_summ = {}
    for cn_, v in (R["r57"].get("app_rec") or {}).items():
        rec_summ[cn_] = {s: {"cells": x["cells"], "top": x["top"], "removed": x["removed"]} for s, x in v.items()}
    say(f"  letter / option vectors at appended positions: {json.dumps(rec_summ)}")
    last = {}
    for cn_, c in R["conds"].items():
        for k, x in (c.items() if isinstance(c, dict) else []):
            if isinstance(x, dict) and "rank_t" in x and x.get("n_cells"):
                vals = [v for row in x["rec"] if row for v in row.values()]
                last[f"{cn_}:{k}"] = {"cells": len(vals), "t_top": sum(v[0] for v in vals), "t_removed": sum(v[1] for v in vals),
                                      "n_top": sum(v[2] for v in vals), "n_removed": sum(v[3] for v in vals)}
    S["last_position_record"] = last
    say(f"  the two answers at the last position (cells; among the ten most active; removed): {json.dumps(last)}")
    for k_r in (f"{REC}|W2BSmean",):
        c = R["conds"].get(k_r) or {}
        for src in ("W2clean", "W2ctrl"):
            if src in c:
                say(f"  median rank of the higher answer token, {src}: {f3(median([min(a, b) for a, b in zip(c[src]['rank_t'], c[src]['rank_n']) if a is not None]))}")
    es = R.get("end_shuffle")
    if es:
        txt = es.get("gen_text") or []
        w_sh = [A57.written57(t, *V.accept(V.ids[i])) for i, t in enumerate(txt)]
        w_or = [V.written(f"{REC}|L0mean", V.ids[i])[0] for i in range(len(txt))]
        S["end_shuffle"] = {"written_shuffled": mean(w_sh), "written_record": mean(w_or), "rows_differ": sum(1 for x, y in zip(w_sh, w_or) if x != y)}
        say(f"  W2-8 in the shuffled layout ({REC}, mean target): {json.dumps(S['end_shuffle'])}")
    S["conds"] = {f"{b}|{a}": {k: v for k, v in o.items() if not k.startswith("_") and k not in ("subsets", "prot")} for (b, a), o in conds.items() if not a.startswith("_")}
    S["subsets"] = {f"{b}|{a}": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("iv")} for k, v in o["subsets"].items()} for (b, a), o in conds.items()
                    if not a.startswith("_") and "subsets" in o}
    # per item
    pi = {"clean": {}, "conds": {}}
    for p in pairs:
        pi["clean"][p] = {"CUE_m": mcue[p], "MASKa_m": m_score(cm["MASKa"]["lA"][k_[p]], cm["MASKa"]["lB"][k_[p]]),
                          "MASKb_m": m_score(cm["MASKb"]["lA"][k_[p]], cm["MASKb"]["lB"][k_[p]])}
    for cn_, c in R["conds"].items():
        bsx = cn_.endswith("BS")
        w2x = isinstance(c, dict) and (c.get("w2bs") or c.get("w2ranks"))
        d = {}
        for row in V.ids:
            j = V.idx[row]
            e = {}
            if not bsx and not w2x:
                w8, s8, t = V.written(cn_, row)
                e.update({"text": t, "written": w8, "said8": s8, "first": V.first(cn_, row), "r": V.r(cn_, row)})
            if not w2x:
                for s in STREAMS:
                    m_, _, ms = V.choice(cn_, s, row)
                    e[f"m_{s}"] = m_
                    e[f"mass_{s}"] = ms
            for src in ("W2BS", "W2plain", "W2clean", "W2ctrl", "W2plain_mean", "W2plain_zero"):
                if isinstance(c, dict) and src in c:
                    x = c[src]
                    e[src] = {"r": None if x["lt"][j] is None else x["lt"][j] - x["ln"][j], "rank_t": x["rank_t"][j], "rank_n": x["rank_n"][j]}
            d[row] = e
        pi["conds"][cn_] = d
    peritem[mk] = pi


def main(argv):
    write = "--no-write" not in argv
    if "--smoke" in argv:
        smoke_main(write)
        return
    rows_doc = load(DATA / "run57_rows_v1.json")
    chk = load(DATA / "run57_foils_checked_v1.json")
    captie = load(CAPTIE)["capital_tie"]
    calls = (HERE / "run57b_calls.txt").read_text() if (HERE / "run57b_calls.txt").exists() else ""
    summ, peritem = {"models": {}, "capital_tie_sha256": hashlib.sha256(CAPTIE.read_bytes()).hexdigest()}, {}
    say("Run 57b summary (LW600_prereg_run57b.md). Every label for the mean target and the zero target side by side.")
    for mk in ("gemma27", "qwen27"):
        p = PARTS / f"{mk}_run_r57b.json"
        if not p.exists():
            say(f"\n{mk}: no production file")
            continue
        analyse_model(mk, load(p), rows_doc, calls, summ, peritem, captie, chk)
    if write:
        (RES / "run57b_summary.txt").write_text("\n".join(OUT) + "\n")
        (RES / "run57b_summary.json").write_text(json.dumps(summ, indent=1, default=lambda x: None))
        (RES / "run57b_peritem.json").write_text(json.dumps(peritem, default=lambda x: None))


if __name__ == "__main__":
    main(sys.argv[1:])
