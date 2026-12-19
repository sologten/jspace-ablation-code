"""Run 57 analysis (pre-registered: LW600_prereg_run57.md). /usr/bin/python3, stdlib and numpy only.

usage: /usr/bin/python3 experiments/lw600/run57_analyze.py --smoke [--no-write]
           smoke: the stopping checks (anchor against Run 53b's smoke, letters, production list size, prefix at equal batch sizes, BOTH-SPARED
           removals, errors), the clean model's numbers on every pair, timings; NO accuracy under any arm is computed or printed. Writes
           results/lw600/run57_smoke_summary.txt / .json and, once per model, results/lw600/run57_production_list_<model>.json (never overwritten).
       /usr/bin/python3 experiments/lw600/run57_analyze.py [--no-write]
           production: every score, subset, reading, label and note of the plan, mean and zero target side by side. Writes
           results/lw600/run57_summary.txt / .json and results/lw600/run57_peritem.json.
Inputs: results/lw600/run57_parts/<model>_<smoke|run>_r57.json, experiments/lw600/data/run57_rows_v1.json, experiments/lw600/run57_calls.txt,
results/lw600/run53b_parts/<model>_smoke_r53b.json (anchor), experiments/lw600/data/run52b_forms_v2.json (the anchor's SAID8 forms).

Definitions (the plan's):
  written right (W2-8, this run): an accepted form of the answer appears as a whole word in the eight written tokens (case ignored, accents
    folded) and no accepted form of the pair's other answer appears before it. Run 52b's plain rule (any accepted form) beside it.
  choice: m = (logit A - logit B) in order 0 (A correct) + (logit B - logit A) in order 1; right if m > 0; strict: correct letter ahead in both.
  kept pairs: pairs of the production list whose two questions are right on W2-8 and on CH2 under the clean model in the production call.
  W, C: share of kept questions right on W2-8 / CH2; w = W / W(control). PW, PC, PE, PB, P1, PR: share of kept pairs with both questions right
    on W2-8, CH2, CH2-E, CHB, CH1, and W2R > 0. D: share of kept pairs with m(a) + m(b) > 0.
  pw = PW / PW(ctrl); pc = (PC - 0.25) / (PC(ctrl) - 0.25), pe, pb, p1, pr alike; pc0 = max(pc, 0); d = (D - 0.5) / (D(ctrl) - 0.5);
  R = (pc - pw) / (1 - pw). Control = rand_raw on the same band (also for the BOTH-SPARED and MEAN-P arms).
  Bootstrap: 10,000 draws, numpy default_rng(57), over pairs; draws with pw >= 0.999 (or a statistic undefined) set aside and counted; more than
    5% set aside: no interval. Beside: the same with pairs that share a side-b capital drawn together. Percentile interval 2.5 / 97.5.
  pb and p1, and Reading 2's pc, on the kept pairs right as pairs on CHB and on CH1 under the clean model.
  Damage: w <= 0.70; SLIGHT 0.70 < w <= 0.85 (no label); else none (no label).
  UNREADABLE BY CHOICE: under the control C < 0.85 or PC < 0.70, or the median letter mass (CH2, kept questions, both orders) under the arm < 0.3.
  UNREADABLE: PW under the control < 0.70.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
RES = WS / "results" / "lw600"
PARTS = RES / "run57_parts"
DATA = HERE / "data"
MODELS = {"gemma27": {"label": "Gemma-3-27B-it", "REC": "FULL", "SEC": "EARLY", "range": {"FULL": "24-57", "EARLY": "24-38"}, "anchor": "EARLY"},
          "qwen27": {"label": "Qwen3.6-27B", "REC": "HEAVY", "SEC": "LATE-P", "range": {"HEAVY": "28-59", "LATE-P": "48-59"}, "anchor": "HEAVY"}}
TARGETS = (("mean", "L0mean"), ("zero", "L0zero"))
NOISE = ("1.5", "2", "3")
BASIS = (24, 32, 48)
NBOOT = 10000
SEED = 57
STREAMS = ("CH2", "CH2SB", "CHB", "CH1")
OUT: list = []


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def f3(x, sign=False):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def iv(t):
    return "n/a" if t is None or t[0] is None else f"[{f3(t[0], True)}, {f3(t[1], True)}]"


# ------------------------------------------------------------------------------------------------ pure functions (run57_cputest.py tests them)
def fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)).lower()


def first_pos(text: str, forms) -> int | None:
    """earliest start of an accepted form as a whole word (case ignored, accents folded), or None"""
    t = fold(text or "")
    best = None
    for f in forms:
        w = fold(f).strip()
        if not w:
            continue
        m = re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", t)
        if m and (best is None or m.start() < best):
            best = m.start()
    return best


def written57(text, accept, other_accept) -> int:
    """this run's written score: an accepted form of the answer as a whole word, and no accepted form of the other answer before it"""
    pa = first_pos(text, accept)
    if pa is None:
        return 0
    po = first_pos(text, other_accept)
    return int(po is None or po >= pa)


def said8(text, forms) -> int:
    return int(first_pos(text, forms) is not None)


def m_score(lA, lB):
    if lA is None or lB is None or None in lA or None in lB:
        return None
    return (lA[0] - lB[0]) + (lB[1] - lA[1])


def strict(lA, lB):
    if lA is None or lB is None or None in lA or None in lB:
        return None
    return int(lA[0] > lB[0] and lB[1] > lA[1])


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def pnorm(a, c, floor=0.25):
    return None if a is None or c is None or c == floor else (a - floor) / (c - floor)


def r_of(pc, pw):
    return None if pc is None or pw is None or pw >= 0.999 else (pc - pw) / (1 - pw)


def wilson(k: int, n: int):
    if n == 0:
        return (None, None)
    z = 1.959964
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def block_rows(pair_ids: list) -> list:
    out = []
    for k in range(0, len(pair_ids), 2):
        blk = pair_ids[k : k + 2]
        out += [p + "a" for p in blk] + [p + "b" for p in blk]
    return out


def production_list(order: list, ok: dict, cap: int = 100) -> list:
    """pairs in file order whose two questions are right (ok[pair] True), at most cap, the last dropped if the count is odd"""
    sel = [p for p in order if ok.get(p)][:cap]
    return sel[: len(sel) - (len(sel) % 2)]


def boot(cl: list, arrays: dict, fn, nboot=NBOOT, seed=SEED):
    """cluster bootstrap (a cluster per pair gives the pair bootstrap). arrays: name -> per-pair 0/1 or float list. fn(means dict) -> (stat
    array, setaside bool array). Returns (lo, hi, n_set_aside, n_draws) or (None, None, ...) when more than 5% are set aside"""
    cl = list(cl)
    keep = [i for i in range(len(cl)) if all(v[i] is not None for v in arrays.values())]
    cl = [cl[i] for i in keep]
    arrays = {k: [v[i] for i in keep] for k, v in arrays.items()}
    keys = sorted(set(cl))
    ci = np.array([keys.index(c) for c in cl])
    ncl = len(keys)
    if ncl == 0:
        return (None, None, nboot, nboot)
    N = np.bincount(ci, minlength=ncl).astype(float)
    S = {k: np.bincount(ci, weights=np.asarray(v, dtype=float), minlength=ncl) for k, v in arrays.items()}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ncl, size=(nboot, ncl))
    den = N[idx].sum(1)
    M = {k: v[idx].sum(1) / den for k, v in S.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        stat, aside = fn(M)
    aside = aside | ~np.isfinite(stat)
    na = int(aside.sum())
    ok = np.sort(stat[~aside])
    m = len(ok)
    if na > 0.05 * nboot or m == 0:
        return (None, None, na, nboot)
    return (float(ok[int(0.025 * m)]), float(ok[int(0.975 * m) - 1]), na, nboot)


def fn_R(M):
    pw = M["PWa"] / M["PWc"]
    pc = (M["PCa"] - 0.25) / (M["PCc"] - 0.25)
    aside = (pw >= 0.999) | (M["PWc"] == 0) | (M["PCc"] == 0.25)
    return (pc - pw) / (1 - pw), aside


def fn_diff(M):
    """(X - 0.25)/(Xc - 0.25) - (Y - 0.25)/(Yc - 0.25)"""
    x = (M["X"] - 0.25) / (M["Xc"] - 0.25)
    y = (M["Y"] - 0.25) / (M["Yc"] - 0.25)
    return x - y, (M["Xc"] == 0.25) | (M["Yc"] == 0.25)


def damage_of(w):
    if w is None:
        return "n/a"
    return "DAMAGE" if w <= 0.70 else ("SLIGHT" if w <= 0.85 else "NONE")


def label_r1(pc, R, Riv, d, subsets=None):
    """Reading 1. subsets: list of (name, n, pc) for the band of record (None elsewhere). Returns (label, notes)"""
    notes = []
    lo, hi = (Riv[0], Riv[1]) if Riv else (None, None)
    sub_ok = True
    if subsets is not None:
        for name, n, pcs in subsets:
            if n >= 15:
                sub_ok = sub_ok and pcs is not None and pcs >= 0.85
            else:
                notes.append(f"SHORTCUT NOT EXCLUDED ({name}, {n} pairs)")
    if pc is not None and R is not None and lo is not None and pc >= 0.85 and R >= 0.75 and lo > 0.25 and sub_ok:
        return "PICKED BY BOTH STEPS", notes
    if R is not None and hi is not None and d is not None and R <= 0.25 and hi < 0.75 and d <= 0.25:
        return "NOT PICKED WHEN BOTH STEPS ARE NEEDED", []
    if pc is not None and d is not None and pc < 0.85 and d >= 0.75:
        return "LEAN", []
    return "PARTLY", []


def label_r2(pb, p1):
    if pb is None or p1 is None:
        return "n/a (pb or p1 undefined)"
    if pb >= 0.75 and p1 >= 0.75:
        return "THE COMBINATION"
    which = [n for n, v in (("first step (pb)", pb), ("second step (p1)", p1)) if v < 0.75]
    return "LOST WITH A STEP: " + ", ".join(which)


def label_r3(diff, div):
    if diff is None:
        return "n/a"
    if diff >= 0.15 and div and div[0] is not None and div[0] > 0:
        return "THE FOIL MATTERED"
    if abs(diff) <= 0.10:
        return "THE FOIL DID NOT MATTER"
    return "UNCLEAR"


def label_r4(pr, pr_sub, n_sub):
    if pr is None:
        return "n/a", []
    if pr >= 0.75:
        if n_sub >= 15:
            return ("AHEAD", []) if (pr_sub is not None and pr_sub >= 0.75) else ("BETWEEN", [])
        return "AHEAD", ["UNEQUAL PROTECTION NOT EXCLUDED"]
    if pr <= 0.25:
        return "NOT AHEAD", []
    return "BETWEEN", []


def match_dose(w_t, doses: dict):
    """doses: name -> (w, median letter mass). The dose with w nearest w_t within 0.15, letter mass >= 0.3; a tie goes to the first listed"""
    best = None
    for name, (w, mass) in doses.items():
        if w is None or w_t is None or mass is None or mass < 0.3:
            continue
        dist = abs(w - w_t)
        if dist <= 0.15 and (best is None or dist < best[1] - 1e-12):
            best = (name, dist)
    return best[0] if best else None


def label_r5_kind(target_label, pc_t, pc_d, div):
    """div: interval of pc(target) - pc(dose)"""
    if pc_t is None or pc_d is None:
        return "UNCLEAR"
    if target_label == "PICKED BY BOTH STEPS":
        if abs(pc_d - pc_t) <= 0.10:
            return "NOT SPECIFIC"
        if pc_d <= pc_t - 0.20 and div and div[0] is not None and div[0] > 0:
            return "SPECIFIC TO THE OPERATOR"
        return "UNCLEAR"
    if target_label == "NOT PICKED WHEN BOTH STEPS ARE NEEDED":
        if abs(pc_d - pc_t) <= 0.10:
            return "NOT SPECIFIC"
        if pc_d >= pc_t + 0.20 and div and div[1] is not None and div[1] < 0:
            return "SPECIFIC LOSS"
        return "UNCLEAR"
    return "not applicable"


def label_r5_band(kinds: dict):
    v = [x for x in kinds.values() if x is not None]
    if not v:
        return "no matched dose"
    if any(x == "NOT SPECIFIC" for x in v):
        return "NOT SPECIFIC"
    if len(v) == 2:
        return v[0] if v[0] == v[1] and v[0].startswith("SPECIFIC") else "UNCLEAR"
    return v[0]


# ------------------------------------------------------------------------------------------------ extraction
def load(p):
    return json.loads(Path(p).read_text())


class View:
    """one Run 57 R (from _r57_main) with the row / pair bookkeeping"""

    def __init__(self, R: dict, rows_doc: dict):
        self.R = R
        self.items = R["items"]
        self.ids = [it["id"] for it in self.items]
        self.idx = {r: j for j, r in enumerate(self.ids)}
        self.P = {p["pair_id"]: p for p in rows_doc["pairs"]}
        self.pairs = []
        for r in self.ids:
            if r[:-1] not in self.pairs:
                self.pairs.append(r[:-1])
        self.chmap = {s: [x["j"] for x in R["ch_rows"][s][0]] for s in R["ch_rows"]}
        self.chpos = {s: {j: k for k, j in enumerate(v)} for s, v in self.chmap.items()}

    def accept(self, row):
        p = self.P[row[:-1]]
        s, o = row[-1], ("b" if row[-1] == "a" else "a")
        return p[s]["accept"], p[o]["accept"]

    def written(self, cname, row):
        c = self.R["conds"].get(cname) or {}
        g = (c.get("W2_8") or {}).get("gen_text")
        if g is None:
            return None, None, None
        t = g[self.idx[row]]
        if t is None:
            return None, None, None
        acc, oth = self.accept(row)
        return written57(t, acc, oth), said8(t, acc), t

    def first(self, cname, row):
        c = self.R["conds"].get(cname) or {}
        v = (c.get("W2") or {}).get("vals")
        return None if v is None else v[self.idx[row]]

    def w2r(self, cname, row):
        c = (self.R["conds"].get(cname) or {}).get("W2") or {}
        j = self.idx[row]
        if c.get("lt") is None or c["lt"][j] is None or c["ln"][j] is None:
            return None
        return c["lt"][j] - c["ln"][j]

    def choice(self, cname, s, row):
        c = (self.R["conds"].get(cname) or {}).get(s)
        k = self.chpos.get(s, {}).get(self.idx[row])
        if c is None or k is None:
            return None, None, None
        lA, lB = c["lA"][k], c["lB"][k]
        mass = [c["pA"][k][o] + c["pB"][k][o] for o in (0, 1) if c["pA"][k][o] is not None]
        return m_score(lA, lB), strict(lA, lB), mass

    def both_top10(self, row):
        j = self.idx[row]
        it = self.items[j]
        ex = set(self.R["w2_excl_last"][j] or [])
        return "W2R_tok" in it and int(it["target"]) in ex and int(it["W2R_tok"]) in ex


def pair_block(V: View, cname: str, pairs: list, wcond: str | None = None) -> dict:
    """per pair arrays under one condition (wcond: the condition whose written / W2R values are used; BOTH-SPARED has no written stream)"""
    wc = wcond or cname
    out = {k: [] for k in ("Wa", "Wb", "Fa", "Fb", "PW", "PF", "C2a", "C2b", "PC", "PE", "PB", "P1", "PR", "D", "mass", "Sa", "Sb", "PS")}
    for p in pairs:
        ra, rb = p + "a", p + "b"
        wa, _, _ = V.written(wc, ra)
        wb, _, _ = V.written(wc, rb)
        fa, fb = V.first(wc, ra), V.first(wc, rb)
        out["Wa"].append(wa)
        out["Wb"].append(wb)
        out["Fa"].append(fa)
        out["Fb"].append(fb)
        out["PW"].append(None if wa is None or wb is None else int(wa and wb))
        out["PF"].append(None if fa is None or fb is None else int(fa and fb))
        ms = {}
        for s in STREAMS:
            ma, sa, massa = V.choice(cname, s, ra)
            mb, sb, massb = V.choice(cname, s, rb)
            ms[s] = (ma, mb)
            if s == "CH2":
                out["mass"] += (massa or []) + (massb or [])
                out["Sa"].append(sa)
                out["Sb"].append(sb)
                out["PS"].append(None if sa is None or sb is None else int(sa and sb))
        pair = lambda a, b: None if a is None or b is None else int(a > 0 and b > 0)  # noqa: E731
        out["C2a"].append(None if ms["CH2"][0] is None else int(ms["CH2"][0] > 0))
        out["C2b"].append(None if ms["CH2"][1] is None else int(ms["CH2"][1] > 0))
        out["PC"].append(pair(*ms["CH2"]))
        out["PE"].append(pair(*ms["CH2SB"]))
        out["PB"].append(pair(*ms["CHB"]))
        out["P1"].append(pair(*ms["CH1"]))
        out["D"].append(None if None in ms["CH2"] else int(ms["CH2"][0] + ms["CH2"][1] > 0))
        xa, xb = V.w2r(wc, ra), V.w2r(wc, rb)
        out["PR"].append(None if xa is None or xb is None else int(xa > 0 and xb > 0))
    return out


def sub(arr, sel):
    return [x for x, s in zip(arr, sel) if s]


def scores(A: dict, Cc: dict, sel=None) -> dict:
    """shares under the arm (A) and the control (Cc) on the pairs where sel is True, and the normalised scores"""
    n = len(A["PC"])
    sel = sel if sel is not None else [True] * n
    g = lambda d, k: mean(sub(d[k], sel))  # noqa: E731
    o = {"n": sum(1 for s in sel if s)}
    for k in ("PW", "PF", "PC", "PE", "PB", "P1", "PR", "D", "PS"):
        o[k] = g(A, k)
        o[k + "_c"] = g(Cc, k)
    o["W"] = mean(sub(A["Wa"], sel) + sub(A["Wb"], sel))
    o["W_c"] = mean(sub(Cc["Wa"], sel) + sub(Cc["Wb"], sel))
    o["F"] = mean(sub(A["Fa"], sel) + sub(A["Fb"], sel))
    o["C"] = mean(sub(A["C2a"], sel) + sub(A["C2b"], sel))
    o["C_c"] = mean(sub(Cc["C2a"], sel) + sub(Cc["C2b"], sel))
    o["strict"] = mean(sub(A["Sa"], sel) + sub(A["Sb"], sel))
    o["w"] = ratio(o["W"], o["W_c"])
    o["pw"] = ratio(o["PW"], o["PW_c"])
    for k, nm in (("PC", "pc"), ("PE", "pe"), ("PB", "pb"), ("P1", "p1"), ("PR", "pr")):
        o[nm] = pnorm(o[k], o[k + "_c"])
    o["pc0"] = None if o["pc"] is None else max(o["pc"], 0.0)
    o["d"] = pnorm(o["D"], o["D_c"], 0.5)
    o["R"] = r_of(o["pc"], o["pw"])
    o["mass_med"] = median(A["mass"]) if sel is None or all(sel) else None
    return o


# ------------------------------------------------------------------------------------------------ smoke
def anchor_check(mk: str, R57: dict, r53b: dict) -> dict:
    """W2 first token, W2-8 (Run 52b's SAID8 and the exact text) and CH2 (m > 0) item by item against Run 53b's smoke, band and both targets"""
    R0 = r53b["r53"]
    band = MODELS[mk]["anchor"]
    forms = load(DATA / "run52b_forms_v2.json")["items"]
    out = {"band": band, "ok": True, "conds": {}}
    ids57 = [it["id"] for it in R57["items"]]
    ids0 = [it["id"] for it in R0["items"]]
    prom = {it["id"]: it["prompt"].strip() for it in R0["items"]}
    out["same_items"] = ids57 == ids0
    if not out["same_items"]:
        out["ok"] = False
    for arm in ("L0mean", "L0zero"):
        cn = f"{band}|{arm}"
        a, b = R57["conds"].get(cn), R0["conds"].get(cn)
        if a is None or b is None:
            out["conds"][cn] = {"missing": True}
            out["ok"] = False
            continue
        w2 = sum(1 for x, y in zip(a["W2"]["vals"], b["W2"]["vals"]) if x != y)
        ta, tb = a["W2_8"]["gen_text"], b["W2_8"]["gen_text"]
        fa = [said8(t, (forms.get(prom[i]) or {}).get("two_accept") or []) for t, i in zip(ta, ids0)]
        fb = [said8(t, (forms.get(prom[i]) or {}).get("two_accept") or []) for t, i in zip(tb, ids0)]
        s8 = sum(1 for x, y in zip(fa, fb) if x != y)
        txt = sum(1 for x, y in zip(ta, tb) if x != y)
        ma = [m_score(x, y) for x, y in zip(a["CH2"]["lA"], a["CH2"]["lB"])]
        mb = [m_score(x, y) for x, y in zip(b["CH2"]["lA"], b["CH2"]["lB"])]
        ch = sum(1 for x, y in zip(ma, mb) if (x > 0) != (y > 0)) + abs(len(ma) - len(mb))
        mx = max((abs(x - y) for x, y in zip(ma, mb)), default=0.0)
        c = {"n": len(ids0), "W2_differ": w2, "W2_8_said8_differ": s8, "W2_8_text_differ": txt, "CH2_differ": ch, "CH2_rows": len(ma),
             "CH2_max_abs_m_diff": mx}
        c["ok"] = w2 == 0 and s8 == 0 and ch == 0 and len(ma) == len(mb)
        out["ok"] = out["ok"] and c["ok"]
        out["conds"][cn] = c
    return out


def prefix_clean(R: dict) -> dict:
    pc = (R.get("prefix_check") or {}).get("clean") or {}
    mx = max((max(v["max_but_last"], v["max_last"]) for v in pc.values()), default=None)
    return {"layers": len(pc), "max_abs": mx, "ok": bool(pc) and mx is not None and mx < 1e-3}


def letters_clean(V: View, pairs: list) -> dict:
    c = V.R["conds"]["clean"]["CH2"]
    idA, idB = V.R["checks"]["letters"]["A"][0], V.R["checks"]["letters"]["B"][0]
    top, mass, n = 0, [], 0
    for p in pairs:
        for s in "ab":
            k = V.chpos["CH2"].get(V.idx[p + s])
            if k is None:
                continue
            for o in (0, 1):
                n += 1
                top += int(c["top"][k][o] in (idA, idB))
                mass.append(c["pA"][k][o] + c["pB"][k][o])
    return {"rows": n, "letter_top_share": top / n if n else None, "median_mass": median(mass),
            "ok": bool(n) and top / n >= 0.90 and (median(mass) or 0) >= 0.40}


def bs_removals(R: dict) -> dict:
    E = R.get("r57") or {}
    out = {}
    for cn, v in (E.get("app_rec") or {}).items():
        if cn.endswith("BS"):
            out[cn] = {s: {"cells": x["cells"], "any_removed": x["any_removed"]} for s, x in v.items()}
    n = sum(x["any_removed"] for v in out.values() for x in v.values())
    cells = sum(x["cells"] for v in out.values() for x in v.values())
    exok = all(v["ok"] for v in (E.get("ex_check") or {}).values()) and bool(E.get("ex_check"))
    return {"by_cond": out, "removed": n, "cells": cells, "ex_check_ok": exok, "ok": n == 0 and cells > 0 and exok}


def timings(R: dict) -> dict:
    out = {}
    for cn, c in R["conds"].items():
        out[cn] = {"total": c.get("secs"), **{s: (c[s].get("secs") if isinstance(c.get(s), dict) else None) for s in ("W2", "W1") + STREAMS}}
        if isinstance(c.get("W2"), dict):
            out[cn]["W2_gen"] = c["W2"].get("gen_secs")
    for k, v in ((R.get("r57") or {}).get("timing") or {}).items():
        out.setdefault(k, {})["wall"] = v
    return out


def smoke_main(write: bool) -> None:
    rows_doc = load(DATA / "run57_rows_v1.json")
    pair_order = [p["pair_id"] for p in rows_doc["pairs"]]
    summ = {"models": {}}
    allok = True
    say("Run 57 SMOKE summary (stopping checks, clean model, timings; no accuracy under any arm is computed here)")
    say(f"pairs in the item file {rows_doc['n_pairs_file']}, after the tokenizer checks {rows_doc['n_pairs_kept']}, dropped {len(rows_doc['dropped'])}")
    for mk in ("gemma27", "qwen27"):
        p = PARTS / f"{mk}_smoke_r57.json"
        if not p.exists():
            say(f"\n{mk}: no smoke file")
            continue
        r = load(p)
        S = {}
        say(f"\n=== {MODELS[mk]['label']} ({mk}) smoke; wall {r.get('wall_s', 0) / 60:.1f} min")
        Ranc = r["paper"]["r57_anchor"]
        Rall = r["r57"]["r57_clean_all"]
        R12 = r["r57"]["r57_arms12"]
        errs = {k: v[-200:] for part in (Ranc, Rall, R12) for k, v in (part.get("errors") or {}).items()}
        skipped = [x for part in (Ranc, Rall, R12) for x in part.get("skipped") or []]
        S["errors"], S["skipped"] = errs, skipped
        say(f"errors: {errs or 'none'}; skipped: {skipped or 'none'}")
        ref = PARTS.parent / "run53b_parts" / f"{mk}_smoke_r53b.json"
        S["anchor"] = anchor_check(mk, Ranc, load(ref))
        say(f"[check] anchor (Run 57's code, paper's files, Run 53b's smoke items, band {S['anchor']['band']}): "
            f"{'PASS' if S['anchor']['ok'] else 'FAIL'}  {json.dumps(S['anchor']['conds'])}")
        Vall = View(Rall, rows_doc)
        ok = {}
        clean_rows = {}
        for pid in Vall.pairs:
            both = True
            for s in "ab":
                row = pid + s
                f = Vall.first("clean", row)
                w8, s8, t = Vall.written("clean", row)
                m, _, _ = Vall.choice("clean", "CH2", row)
                clean_rows[row] = {"first": f, "written": w8, "said8": s8, "text": t, "CH2_m": m}
                both = both and f == 1 and w8 == 1 and m is not None and m > 0
            ok[pid] = both
        plist = production_list(pair_order, ok)
        S["clean"] = {k: sum(1 for v in clean_rows.values() if v[k] == 1) for k in ("first", "written", "said8")}
        S["clean"]["CH2_right"] = sum(1 for v in clean_rows.values() if v["CH2_m"] is not None and v["CH2_m"] > 0)
        S["clean"]["questions"] = len(clean_rows)
        for s in ("CH2SB", "CHB", "CH1"):
            S["clean"][s + "_right"] = sum(1 for row in clean_rows if (Vall.choice("clean", s, row)[0] or 0) > 0)
        S["clean"]["pairs_all_three"] = sum(ok.values())
        S["production_list_n"] = len(plist)
        say(f"clean model, {len(clean_rows)} questions: right by first token {S['clean']['first']}, written right (this run's rule) "
            f"{S['clean']['written']} (Run 52b's plain rule {S['clean']['said8']}), CH2 {S['clean']['CH2_right']}, CH2-E {S['clean']['CH2SB_right']}, "
            f"CHB {S['clean']['CHB_right']}, CH1 {S['clean']['CH1_right']}; pairs right on all three {S['clean']['pairs_all_three']}; "
            f"production list {len(plist)} pairs")
        cm = Rall.get("r57", {}).get("cuemask")
        if cm:
            mc = [m_score(a, b) for a, b in zip(cm["CUE"]["lA"], cm["CUE"]["lB"])]
            ma = [m_score(a, b) for a, b in zip(cm["MASKa"]["lA"], cm["MASKa"]["lB"])]
            mb = [m_score(a, b) for a, b in zip(cm["MASKb"]["lA"], cm["MASKb"]["lB"])]
            S["cuemask"] = {"pairs": len(mc), "cue_favours_a": sum(1 for x in mc if x > 0), "cue_favours_b": sum(1 for x in mc if x < 0),
                            "mask_pair_right": sum(1 for x, y in zip(ma, mb) if x > 0 and y > 0)}
            say(f"clean CUE / MASK on all pairs: {S['cuemask']}")
        S["letters"] = letters_clean(Vall, plist)
        say(f"[check] letters on the production list (clean CH2, both orders): a letter most likely in {f3(S['letters']['letter_top_share'])} of "
            f"{S['letters']['rows']} rows (>= 0.90), median P(A)+P(B) {f3(S['letters']['median_mass'])} (>= 0.40): {'PASS' if S['letters']['ok'] else 'FAIL'}")
        top5 = (Rall["conds"]["clean"].get("CH2") or {}).get("top5")
        say(f"clean CH2 mean next-token top five: {top5}")
        nok = len(plist) >= 30
        S["n_check"] = {"production_list": len(plist), "ok": nok, "few": 30 <= len(plist) < 40}
        say(f"[check] production list size {len(plist)} (kept pairs can be at most this; below 30 stops, 30-39 FEW PAIRS): {'PASS' if nok else 'FAIL'}")
        S["prefix_sub"] = prefix_clean(R12)
        S["prefix_all"] = prefix_clean(Rall)
        say(f"[check] prefix, clean model, equal batch sizes (first 12 pairs): max |CH2 - W2| {S['prefix_sub']['max_abs']} over "
            f"{S['prefix_sub']['layers']} layers (< 1e-3): {'PASS' if S['prefix_sub']['ok'] else 'FAIL'}; all pairs (reported): {S['prefix_all']['max_abs']}")
        pk = {}
        for key, v in (R12.get("prefix_check") or {}).items():
            if key == "clean":
                continue
            band = key.split("|")[0]
            lays = sorted(v, key=int)
            first = lays[0] if lays else None
            if first is None:
                continue
            e = v[first]
            rel = e.get("rel") or []
            ss = e.get("sel_same") or [0, 0]
            pk[key] = {"first_layer": first, "rel_lt_0.005": (sum(1 for x in rel if x < 0.005) / len(rel)) if rel else None,
                       "sel_same": (ss[0] / ss[1]) if ss[1] else None}
        S["prefix_arms_first_layer"] = pk
        say(f"prefix, L0 arms at the band's first layer (reported): {json.dumps(pk)}")
        S["both_spared"] = bs_removals(R12)
        say(f"[check] BOTH-SPARED: letter / option vectors removed at appended positions {S['both_spared']['removed']} of "
            f"{S['both_spared']['cells']} cells (must be 0); list check {S['both_spared']['ex_check_ok']}: {'PASS' if S['both_spared']['ok'] else 'FAIL'}")
        S["same_half_sub"] = (R12.get("r57") or {}).get("checks", {}).get("same_half")
        S["streams_all_rows"] = (R12.get("r57") or {}).get("checks", {}).get("streams_all_rows")
        say(f"[check] first 12 pairs: both questions of every pair in the same half {S['same_half_sub']}; streams with every row {S['streams_all_rows']}")
        S["option_token_not_prefix"] = {k: (part.get("r57") or {}).get("checks", {}).get("option_token_not_prefix") for k, part in (("all", Rall), ("12", R12))}
        say(f"option first tokens that do not start the option text: {S['option_token_not_prefix']}")
        S["timings"] = {"clean_all": timings(Rall), "arms12": timings(R12), "anchor": timings(Ranc)}
        say("timings (s), first 12 pairs (24 rows), per condition: total / W2 incl. gen / W2 gen / W1 / CH2 / CH2SB / CHB / CH1:")
        for cn, t in S["timings"]["arms12"].items():
            say(f"  {cn:22s} " + " / ".join(f3(t.get(k)) for k in ("total", "W2", "W2_gen", "W1", "CH2", "CH2SB", "CHB", "CH1")) + f"  (wall {f3(t.get('wall'))})")
        say(f"  clean, all pairs: {S['timings']['clean_all'].get('clean')}; CUE/MASK {S['timings']['clean_all'].get('cuemask')}")
        S["wall_s"] = r.get("wall_s")
        S["paper_part_wall"] = r["paper"].get("wall_s")
        stop_ok = (S["anchor"]["ok"] and S["letters"]["ok"] and nok and S["prefix_sub"]["ok"] and S["both_spared"]["ok"] and not errs
                   and bool(S["same_half_sub"] and S["same_half_sub"]["ok"]) and all((S["streams_all_rows"] or {"x": False}).values()))
        S["stopping_checks_pass"] = stop_ok
        allok = allok and stop_ok
        say(f"SMOKE STOPPING CHECKS: {'PASS' if stop_ok else 'FAIL'}")
        rows = block_rows(plist)
        S["production_list"] = plist
        dst = RES / f"run57_production_list_{mk}.json"
        if write and stop_ok:
            if dst.exists():
                say(f"{dst.name} exists: not overwritten (sha256 {hashlib.sha256(dst.read_bytes()).hexdigest()})")
            else:
                dst.write_text(json.dumps({"model": mk, "pairs": plist, "rows": rows, "n_pairs": len(plist), "rule": "pairs in file order whose two "
                                           "questions are right under the clean model by first token, on W2-8 (this run's written rule) and on CH2, at "
                                           "most 100, the last dropped if odd; rows in blocks of two pairs",
                                           "smoke_file_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}, indent=1))
                say(f"wrote {dst.name} sha256 {hashlib.sha256(dst.read_bytes()).hexdigest()}")
        summ["models"][mk] = S
    summ["all_stopping_checks_pass"] = allok
    if write:
        (RES / "run57_smoke_summary.txt").write_text("\n".join(OUT) + "\n")
        (RES / "run57_smoke_summary.json").write_text(json.dumps(summ, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ production
def prefix_lines(R: dict, bands: list) -> dict:
    """addendum 4's lines at the band's first layer: median <= 0.022 and 99th percentile <= 0.20 of the relative difference, every band and
    target; and the clean model's largest absolute difference"""
    out = {"clean": prefix_clean(R), "bands": {}}
    ok = True
    for key, v in (R.get("prefix_check") or {}).items():
        if key == "clean":
            continue
        lays = sorted(v, key=int)
        e = v[lays[0]]
        rel = np.asarray(e.get("rel") or [], dtype=float)
        if not len(rel):
            continue
        med, p99 = float(np.median(rel)), float(np.percentile(rel, 99))
        good = med <= 0.022 and p99 <= 0.20
        ok = ok and good
        out["bands"][key] = {"first_layer": lays[0], "median": med, "p99": p99, "ok": good}
    out["ok"] = ok
    return out


def analyse_model(mk: str, r: dict, rows_doc: dict, plist_doc: dict, calls: str, summ: dict, peritem: dict) -> None:
    cfgm = MODELS[mk]
    REC, SEC = cfgm["REC"], cfgm["SEC"]
    R = r["r57"]["r57_production"]
    V = View(R, rows_doc)
    S = {"band_of_record": REC, "second_band": SEC}
    summ["models"][mk] = S
    say(f"\n=== {cfgm['label']} ({mk}); band of record {REC} {cfgm['range'][REC]}, second band {SEC} {cfgm['range'][SEC]}; wall {r.get('wall_s', 0) / 60:.1f} min")
    # ---------------- mechanical checks
    mech = {}
    sha_pairs = (r.get("files_sha256") or {}).get("pairs")
    mech["item_file_hash"] = bool(sha_pairs) and sha_pairs in calls
    mech["rows_equal_list"] = r["r57_meta"]["rows"] == plist_doc["rows"] and V.ids == plist_doc["rows"]
    ch = (R.get("r57") or {}).get("checks", {})
    mech["no_row_dropped"] = len(V.ids) == len(plist_doc["rows"])
    mech["same_half"] = bool(ch.get("same_half", {}).get("ok"))
    mech["streams_all_rows"] = all((ch.get("streams_all_rows") or {"x": False}).values())
    errs = {k: v[-200:] for k, v in (R.get("errors") or {}).items()}
    mech["no_errors"] = not errs
    kept = []
    for p in V.pairs:
        good = True
        for s in "ab":
            w8, _, _ = V.written("clean", p + s)
            m, _, _ = V.choice("clean", "CH2", p + s)
            good = good and w8 == 1 and m is not None and m > 0
        if good:
            kept.append(p)
    lt = letters_clean(V, V.pairs)
    mech["letters"] = lt["ok"]
    nk = len(kept)
    mech["kept_ge_30"] = nk >= 30
    few = 30 <= nk < 40
    bs = bs_removals(R)
    mech["both_spared_no_removal"] = bs["ok"]
    pfx = prefix_lines(R, [REC, SEC])
    S.update({"mech": mech, "errors": errs, "skipped": R.get("skipped"), "letters": lt, "n_list": len(V.pairs), "n_kept": nk, "both_spared": bs,
              "prefix": pfx})
    say(f"production list {len(V.pairs)} pairs; kept {nk}" + ("  (FEW PAIRS)" if few else ""))
    say(f"[check] item file hash recorded in run57_calls.txt: {mech['item_file_hash']}; rows = production list {mech['rows_equal_list']}; no row dropped "
        f"{mech['no_row_dropped']}; both questions of every pair in the same half {mech['same_half']}; second-/first-step streams have every row "
        f"{mech['streams_all_rows']}")
    say(f"[check] letters (clean CH2 on the production list): a letter most likely in {f3(lt['letter_top_share'])} of {lt['rows']} rows, median mass "
        f"{f3(lt['median_mass'])}: {'PASS' if lt['ok'] else 'FAIL'}; kept >= 30: {mech['kept_ge_30']}")
    say(f"[check] BOTH-SPARED: removed at appended positions {bs['removed']} of {bs['cells']} cells; list check {bs['ex_check_ok']}: {'PASS' if bs['ok'] else 'FAIL'}")
    say(f"[check] errors: {errs or 'none'}; skipped: {R.get('skipped') or 'none'}")
    say(f"prefix (addendum 4's lines, reported; a failure adds NOT BIT-MATCHED): clean max |diff| {pfx['clean']['max_abs']}; "
        + "; ".join(f"{k} median {f3(v['median'])} p99 {f3(v['p99'])} {'ok' if v['ok'] else 'FAIL'}" for k, v in pfx["bands"].items()))
    mech_ok = all(mech.values())
    S["mechanical_pass"] = mech_ok
    if not mech_ok:
        say("MECHANICAL FAILURE: no readings for this model.")
        return
    notes_model = (["FEW PAIRS"] if few else []) + ([] if pfx["ok"] else ["NOT BIT-MATCHED"])
    # ---------------- subsets from the clean model
    cm = R["r57"]["cuemask"]
    cidx = {p: k for k, p in enumerate(cm["pairs"])}
    mcue = {p: m_score(cm["CUE"]["lA"][cidx[p]], cm["CUE"]["lB"][cidx[p]]) for p in kept}
    mma = {p: m_score(cm["MASKa"]["lA"][cidx[p]], cm["MASKa"]["lB"][cidx[p]]) for p in kept}
    mmb = {p: m_score(cm["MASKb"]["lA"][cidx[p]], cm["MASKb"]["lB"][cidx[p]]) for p in kept}
    subsets = {"CUE favours side a": [mcue[p] > 0 for p in kept], "CUE favours side b": [mcue[p] < 0 for p in kept],
               "MASK not right as a pair": [not (mma[p] > 0 and mmb[p] > 0) for p in kept]}
    clean_pb1 = []
    for p in kept:
        okb = all((V.choice("clean", "CHB", p + s)[0] or -1) > 0 for s in "ab")
        ok1 = all((V.choice("clean", "CH1", p + s)[0] or -1) > 0 for s in "ab")
        clean_pb1.append(okb and ok1)
    prot = [V.both_top10(p + "a") and V.both_top10(p + "b") for p in kept]
    capb = [V.P[p]["b"]["answer"] for p in kept]
    S["subsets"] = {k: sum(v) for k, v in subsets.items()}
    S["n_pb1_set"] = sum(clean_pb1)
    S["n_protected"] = sum(prot)
    say(f"kept pairs {nk}: CUE favours a {S['subsets']['CUE favours side a']}, favours b {S['subsets']['CUE favours side b']}, MASK not right as a pair "
        f"{S['subsets']['MASK not right as a pair']}; right as pairs on CHB and CH1 (clean) {S['n_pb1_set']}; both answers' first tokens in the clean "
        f"top ten for both questions {S['n_protected']}; side-b capitals {len(set(capb))}")
    # ---------------- per condition
    conds = {}

    def block(arm_c, band, wcond=None):
        cn = f"{band}|{arm_c}"
        if cn not in R["conds"]:
            return None
        return pair_block(V, cn, kept, (f"{band}|{wcond}" if wcond else None))

    for band in (REC, SEC):
        ctrl = block("rand_raw", band)
        if ctrl is None:
            continue
        arms = ["L0mean", "L0zero", "rand_raw"] + (["L0meanBS", "L0zeroBS", "MEANP"] + [f"noise{x}" for x in NOISE] + [f"basis{k}" for k in BASIS]
                                                   if band == REC else [])
        for a in arms:
            A = block(a, band, a[:-2] if a.endswith("BS") else None)
            if A is None:
                continue
            o = scores(A, ctrl)
            o["mass_med"] = median(A["mass"])
            o["boot_R"] = boot(range(nk), {"PWa": A["PW"], "PWc": ctrl["PW"], "PCa": A["PC"], "PCc": ctrl["PC"]}, fn_R)
            o["boot_R_cluster"] = boot(capb, {"PWa": A["PW"], "PWc": ctrl["PW"], "PCa": A["PC"], "PCc": ctrl["PC"]}, fn_R)
            o["subsets"] = {k: scores(A, ctrl, sel) for k, sel in subsets.items()}
            o["pb1"] = scores(A, ctrl, clean_pb1)
            o["prot"] = scores(A, ctrl, prot)
            # counts
            wc_not_a = [i for i in range(nk) if ctrl["PW"][i] == 1 and A["PW"][i] == 0]
            o["count_lost_written"] = (len(wc_not_a), sum(1 for i in wc_not_a if A["PC"][i] == 1))
            neither = [i for i in range(nk) if A["Wa"][i] == 0 and A["Wb"][i] == 0]
            kk = sum(1 for i in neither if A["PC"][i] == 1)
            o["count_neither_written"] = (len(neither), kk, wilson(kk, len(neither)))
            o["_A"] = A
            conds[(band, a)] = o
        conds[(band, "_ctrl")] = {"_A": ctrl}
    S["conds"] = {f"{b}|{a}": {k: v for k, v in o.items() if not k.startswith("_")} for (b, a), o in conds.items() if not a.startswith("_")}

    # ---------------- table
    say("\nscores on the kept pairs (control = rand_raw of the band). W C w | PW PC PE PB P1 PR D | pw pc (pc0) pe pb p1 pr d | R [pair CI] "
        "[cluster CI] (set aside) | strict, median letter mass, removed norm")
    for (band, a), o in conds.items():
        if a.startswith("_"):
            continue
        A = o["_A"]
        rem = (R["conds"].get(f"{band}|{a}") or {}).get("W2", {}).get("removed_old")
        say(f"  {band:6s} {a:9s} W {f3(o['W'])} C {f3(o['C'])} w {f3(o['w'])} | PW {f3(o['PW'])} PC {f3(o['PC'])} PE {f3(o['PE'])} PB {f3(o['PB'])} "
            f"P1 {f3(o['P1'])} PR {f3(o['PR'])} D {f3(o['D'])} | pw {f3(o['pw'])} pc {f3(o['pc'])} ({f3(o['pc0'])}) pe {f3(o['pe'])} pb* {f3(o['pb1']['pb'])} "
            f"p1* {f3(o['pb1']['p1'])} pr {f3(o['pr'])} d {f3(o['d'])} | R {f3(o['R'], True)} {iv(o['boot_R'])} {iv(o['boot_R_cluster'])} "
            f"({o['boot_R'][2]}) | strict {f3(o['strict'])} mass {f3(o['mass_med'])} removed {f3(rem)} first-token W {f3(o['F'])}")
    say("  (pb*, p1*: on the kept pairs right as pairs on CHB and CH1 under the clean model)")

    # ---------------- readings
    def readable(o_arm, band):
        c = conds[(band, "rand_raw")]
        if c["PW"] is None or c["PW"] < 0.70:
            return "UNREADABLE"
        if c["C"] is None or c["C"] < 0.85 or c["PC"] is None or c["PC"] < 0.70 or o_arm["mass_med"] is None or o_arm["mass_med"] < 0.3:
            return "UNREADABLE BY CHOICE"
        return "readable"

    S["readings"] = {}
    say("\nREADINGS (mean target | zero target)")
    for band in (REC, SEC):
        if (band, "rand_raw") not in conds:
            say(f"  {band}: no control result")
            continue
        for tname, arm in TARGETS:
            if (band, arm) not in conds:
                continue
            o = conds[(band, arm)]
            dmg = damage_of(o["w"])
            rd = readable(o, band)
            rr = {"damage": dmg, "w": o["w"], "readability": rd, "notes": list(notes_model) + ([] if band == REC else ["NOT CHECKED WITH BOTH SPARED"])}
            if rd == "UNREADABLE" or dmg != "DAMAGE":
                rr["r1"] = rd if rd == "UNREADABLE" else ("not applicable (" + dmg + ")")
            elif rd == "UNREADABLE BY CHOICE":
                rr["r1"] = "UNREADABLE BY CHOICE"
            else:
                subl = [(k, v["n"], v["pc"]) for k, v in o["subsets"].items()] if band == REC else None
                lab, nts = label_r1(o["pc"], o["R"], o["boot_R"], o["d"], subl)
                rr["r1_plain"] = lab
                rr["notes"] += nts
                rr["r1"] = lab
                if band == REC:
                    ob = conds.get((band, arm + "BS"))
                    if ob is not None:
                        rdb = readable(ob, band)
                        if rdb != "readable":
                            rr["r1_bs"] = rdb
                        else:
                            subb = [(k, v["n"], v["pc"]) for k, v in ob["subsets"].items()]
                            labb, ntb = label_r1(ob["pc"], ob["R"], ob["boot_R"], ob["d"], subb)
                            rr["r1_bs"] = labb
                            rr["notes"] += [x for x in ntb if x not in rr["notes"]]
                        if rr["r1_bs"] != lab:
                            rr["r1"] = f"{lab} (plain edit) / {rr['r1_bs']} (BOTH-SPARED; the write-up uses this one: the plain edit treats the two options unequally)"
                    else:
                        rr["r1_bs"] = "not run"
                # Reading 2 for each variant that is NOT PICKED
                for var, oo, labv in (("plain", o, rr.get("r1_plain")), ("bs", conds.get((band, arm + "BS")), rr.get("r1_bs"))):
                    if oo is not None and labv == "NOT PICKED WHEN BOTH STEPS ARE NEEDED":
                        rr[f"r2_{var}"] = label_r2(oo["pb1"]["pb"], oo["pb1"]["p1"])
                        rr[f"r2_{var}_numbers"] = {"pc": oo["pb1"]["pc"], "pb": oo["pb1"]["pb"], "p1": oo["pb1"]["p1"], "n": oo["pb1"]["n"]}
            # Reading 4 (letters not used: every band with damage that is not UNREADABLE)
            if dmg == "DAMAGE" and rd != "UNREADABLE":
                l4, n4 = label_r4(o["pr"], o["prot"]["pr"], o["prot"]["n"])
                rr["r4"] = l4
                rr["r4_numbers"] = {"pr": o["pr"], "pr_protected": o["prot"]["pr"], "n_protected": o["prot"]["n"]}
                rr["notes"] += n4
            else:
                rr["r4"] = "not applicable"
            # Reading 3 (band of record, plain edit)
            if band == REC and rd == "readable":
                X = conds[(band, arm)]["_A"]
                Cc = conds[(band, "_ctrl")]["_A"]
                diff = None if o["pe"] is None or o["pc"] is None else o["pe"] - o["pc"]
                div = boot(range(nk), {"X": X["PE"], "Xc": Cc["PE"], "Y": X["PC"], "Yc": Cc["PC"]}, fn_diff)
                rr["r3"] = label_r3(diff, div)
                rr["r3_numbers"] = {"pe": o["pe"], "pc": o["pc"], "diff": diff, "ci": div[:2]}
                ob = conds.get((band, arm + "BS"))
                if ob is not None:
                    rr["r3_bs_numbers_no_rule"] = {"pe": ob["pe"], "pc": ob["pc"]}
            # Reading 5 (band of record, plain label)
            if band == REC and rd == "readable" and rr.get("r1_plain") in ("PICKED BY BOTH STEPS", "NOT PICKED WHEN BOTH STEPS ARE NEEDED"):
                kinds, detail = {}, {}
                for kind, names in (("noise", [f"noise{x}" for x in NOISE]), ("removal", [f"basis{k}" for k in BASIS])):
                    doses = {nm: (conds[(band, nm)]["w"], conds[(band, nm)]["mass_med"]) for nm in names if (band, nm) in conds}
                    mt = match_dose(o["w"], doses)
                    if mt is None:
                        kinds[kind] = None
                        detail[kind] = {"matched": None, "doses": doses}
                        continue
                    od = conds[(band, mt)]
                    Cc = conds[(band, "_ctrl")]["_A"]
                    div = boot(range(nk), {"X": o["_A"]["PC"], "Xc": Cc["PC"], "Y": od["_A"]["PC"], "Yc": Cc["PC"]}, fn_diff)
                    kinds[kind] = label_r5_kind(rr["r1_plain"], o["pc"], od["pc"], div)
                    detail[kind] = {"matched": mt, "w": od["w"], "pc": od["pc"], "ci_target_minus_dose": div[:2], "label": kinds[kind]}
                rr["r5"] = label_r5_band(kinds)
                rr["r5_detail"] = detail
            # Reading 6 (band of record, mean target)
            if band == REC and arm == "L0mean" and (band, "MEANP") in conds:
                om = conds[(band, "MEANP")]
                rdm = readable(om, band)
                dm = damage_of(om["w"])
                if rdm != "readable":
                    lm_ = rdm
                elif dm != "DAMAGE":
                    lm_ = f"not applicable ({dm})"
                else:
                    lm_ = label_r1(om["pc"], om["R"], om["boot_R"], om["d"], [(k, v["n"], v["pc"]) for k, v in om["subsets"].items()])[0]
                rr["r6"] = {"MEANP": {"w": om["w"], "pc": om["pc"], "R": om["R"], "R_ci": om["boot_R"][:2], "label": lm_},
                            "mean": {"w": o["w"], "pc": o["pc"], "R": o["R"], "label": rr.get("r1_plain", rr["r1"])},
                            "labels_differ": lm_ != rr.get("r1_plain", rr["r1"])}
            rr["counts"] = {"written_under_control_not_arm": o["count_lost_written"], "neither_written": o["count_neither_written"]}
            S["readings"][f"{band}|{tname}"] = rr
        # print side by side
        for key in ("damage", "w", "readability", "r1", "r1_plain", "r1_bs", "r2_plain", "r2_bs", "r3", "r4", "r5", "r6", "counts", "notes"):
            vm = S["readings"].get(f"{band}|mean", {}).get(key)
            vz = S["readings"].get(f"{band}|zero", {}).get(key)
            if vm is None and vz is None:
                continue
            fmt = lambda v: f3(v) if isinstance(v, float) else json.dumps(v, default=str) if isinstance(v, (dict, list, tuple)) else str(v)  # noqa: E731
            say(f"  {band:6s} {key:9s} mean: {fmt(vm)} | zero: {fmt(vz)}")
        for tname in ("mean", "zero"):
            rr = S["readings"].get(f"{band}|{tname}", {})
            for k in ("r2_plain_numbers", "r2_bs_numbers", "r3_numbers", "r3_bs_numbers_no_rule", "r4_numbers", "r5_detail"):
                if k in rr:
                    say(f"  {band:6s} {tname} {k}: {json.dumps(rr[k], default=lambda x: None)}")
    # ---------------- reported without a rule
    say("\nreported without a rule:")
    for (band, a), o in conds.items():
        if a.startswith("_") or band != REC:
            continue
        say(f"  {band} {a}: subsets pc " + ", ".join(f"{k} {f3(v['pc'])} (n {v['n']})" for k, v in o["subsets"].items()))
    dirs = {}
    for p in kept:
        k = f"{V.P[p]['a']['bridge']} -> {V.P[p]['b']['bridge']}"
        dirs[k] = dirs.get(k, 0) + 1
    capa = {}
    for p in kept:
        for s in "ab":
            capa.setdefault(V.P[p][s]["answer"], [0, 0])["ab".index(s)] += 1
    S["directions"] = dirs
    S["capital_counts"] = capa
    say(f"  directions (birth country -> death country) among kept pairs: {json.dumps(dirs, ensure_ascii=False)}")
    say(f"  capitals as answers [side a, side b]: {json.dumps(capa, ensure_ascii=False)}")
    E = R["r57"]
    rec_summ = {}
    for cn, v in (E.get("app_rec") or {}).items():
        rec_summ[cn] = {s: {"cells": x["cells"], "top [A, B, optA, optB]": x["top"], "removed": x["removed"]} for s, x in v.items()}
    S["letter_option_record"] = rec_summ
    say(f"  letter / option vectors at appended positions (cells; among the ten most active; removed): {json.dumps(rec_summ)}")
    es = R.get("end_shuffle")
    if es:
        txt = es.get("gen_text") or []
        w_sh = [written57(t, *V.accept(V.ids[i])) for i, t in enumerate(txt)]
        cn = f"{REC}|L0mean"
        w_or = [V.written(cn, V.ids[i])[0] for i in range(len(txt))]
        S["end_shuffle"] = {"band": es.get("band"), "batch_size": es.get("batch_size"), "written_shuffled": mean(w_sh), "written_record": mean(w_or),
                            "rows_differ": sum(1 for x, y in zip(w_sh, w_or) if x != y), "first_token_acc": es.get("acc")}
        say(f"  W2-8 in the shuffled layout ({REC}, mean target): {json.dumps(S['end_shuffle'])}")
    # ---------------- per item
    pi = {"kept": kept, "clean": {}, "conds": {}}
    for p in V.pairs:
        k = cidx.get(p)
        pi["clean"][p] = {"CUE_m": m_score(cm["CUE"]["lA"][k], cm["CUE"]["lB"][k]) if k is not None else None,
                          "MASKa_m": m_score(cm["MASKa"]["lA"][k], cm["MASKa"]["lB"][k]) if k is not None else None,
                          "MASKb_m": m_score(cm["MASKb"]["lA"][k], cm["MASKb"]["lB"][k]) if k is not None else None}
    for cn in R["conds"]:
        bs = cn.endswith("BS")
        wc = cn[:-2] if bs else cn
        d = {}
        for row in V.ids:
            w8, s8, t = V.written(wc, row) if not bs else (None, None, None)
            d[row] = {"text": t, "written": w8, "said8": s8, "first": V.first(wc, row) if not bs else None, "W2R": V.w2r(wc, row) if not bs else None,
                      **{f"m_{s}": V.choice(cn, s, row)[0] for s in STREAMS}}
        pi["conds"][cn] = d
    peritem[mk] = pi


def main(argv):
    write = "--no-write" not in argv
    if "--smoke" in argv:
        smoke_main(write)
        return
    rows_doc = load(DATA / "run57_rows_v1.json")
    calls = (HERE / "run57_calls.txt").read_text() if (HERE / "run57_calls.txt").exists() else ""
    summ = {"models": {}}
    peritem = {}
    say("Run 57 summary (LW600_prereg_run57.md). Every label for the mean target and the zero target side by side.")
    for mk in ("gemma27", "qwen27"):
        p = PARTS / f"{mk}_run_r57.json"
        lp = RES / f"run57_production_list_{mk}.json"
        if not p.exists() or not lp.exists():
            say(f"\n{mk}: no production file or production list")
            continue
        analyse_model(mk, load(p), rows_doc, load(lp), calls, summ, peritem)
    if write:
        (RES / "run57_summary.txt").write_text("\n".join(OUT) + "\n")
        (RES / "run57_summary.json").write_text(json.dumps(summ, indent=1, default=lambda x: None))
        (RES / "run57_peritem.json").write_text(json.dumps(peritem, default=lambda x: None))


if __name__ == "__main__":
    main(sys.argv[1:])
