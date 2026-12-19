"""lw600 Run 55 analysis (experiments/lw600/run55_probe.py). numpy only. The rules are LW600_prereg_run55.md's (binding), implemented below.

usage:  /usr/bin/python3 experiments/lw600/run55_analyze.py [run|smk] [--res DIR] [--a FILE] [--stage2 FILE] [--out STEM]
reads   <res>/run55_parts/qwen27_<stage>_r55.json (or --a); Run 45's stored run (<res>/run45_parts/qwen27_run.json) for the reproduction
        check; Run 49's stored run (<res>/run49_parts/qwen27_run_r49.json) for the HEAVY anchor; data/run55_units_v1.json; with --stage2 the
        stage-2 result (its arms read against stage 1's INTACT and HEAVY); <res>/run55_spend.json if present
writes  <res>/run55_summary.{txt,json} (run55_<stage>_summary.* for other stages; run55_s2_summary.* with --stage2)

Definitions (pre-registration, Scores).
  z: log-odds of yes against no at the answer position (Run 43's YES / NO token sets). Intact z of the PROP statements (types D and N) and of
     the right-letter LETYN statements is Run 45's clean pass run unmodified in this run's container (the pass the reproduction check tests);
     intact z of the wrong-letter LETYN statements and the mask statements, and the intact naming and first letter, are the INTACT arm of
     the harness.
  Units: every item-property pair of the data file (Run 45's non-skipped pairs) whose intact type D and type N z are both at least 1 in size
     with the same sign; a yes-unit (z > 0) or a no-unit. LETYN units: right-letter statements with intact z >= 1 (yes-units) and wrong-letter
     statements with intact z <= -1 (no-units).
  Pairs: PROP, a yes-unit and a no-unit with the same property statement (same category and property; different items by construction).
     LETYN, a yes-unit and a no-unit with the same letter in the statement ("starts with the letter L"); the within-item pairing (right
     against wrong letter of the same item) is reported beside it without a rule.
  AUC: share of pairs with z(yes-unit) > z(no-unit), ties 1/2. kept = (AUC_arm - 1/2) / (AUC_intact - 1/2) on the same pairs.
  NAME-E: right = Run 43's code B (code_prod on the reply); lp = log-probability of the right name's first token (Run 43's bfirst) at step 0.
  U (per arm): items the intact model names and the arm does not, with lp_intact - lp_arm >= 2; other such flips are boundary items.
  Pairs of U: pairs whose yes-unit or no-unit (or both) is an item of U. Pairs of named items: both items named by the arm.
  Item bootstrap: items resampled with replacement (a pair counts with the product of its two items' counts), 2000 resamples, seed 55, 95%
     percentile intervals; one set of resamples for every statistic, so differences are paired.
  Hits / false alarms: shares of yes-units / no-units with z > 0; criterion c = -(Phi^-1(H) + Phi^-1(F)) / 2 with the log-linear correction
     (count + 0.5) / (n + 1). Accuracy: share of units where the sign of z agrees with the intact answer.
  "At least" / "at most" inclusive; label branches checked in the order written, the first that holds is taken.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
NB, SEED, NPERM = 2000, 55, 10000
ZMIN, LP_DROP = 1.0, 2.0
SETS = ["r55_name", "r55_propD", "r55_propN", "r55_mask", "r55_letyn", "r55_let"]
LABELLED = ("HEAVY", "HEAVY-ZERO")
BESIDE = ("LATE", "EARLY", "CONTROL")
HEAVY_NAME = "jin|28-59|k10|chat"
R1_HOLDS, R1_FALLS, R1_INC, R1_PART, R1_NE = ("THE CHAIN HOLDS ON WHAT IT CANNOT NAME", "THE CHAIN FALLS WITH THE NAME", "INCONCLUSIVE", "PARTLY",
                                              "NOT ENOUGH UNNAMED ITEMS")
MASK_NOTE = "DESCRIPTION CUES CAN SETTLE THE PROPERTY"
R3_SPEC, R3_NOT, R3_UNC = "SPECIFIC", "NOT SPECIFIC", "UNCLEAR"
R5_YES = "THE DRAFT MAY SAY THE MODEL HAS PART OF THE WORD'S FORM WITHOUT THE WORD"
R5_NO = "THE DRAFT SAYS NOTHING ABOUT THE WORD'S FORM"


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def fin(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and bool(np.isfinite(x))


def f2(x, nd=3):
    return f"{x:.{nd}f}" if fin(x) else "--"


def ci_s(ci, nd=3):
    return f"[{f2(ci[0], nd)}, {f2(ci[1], nd)}]" if ci else "[--, --]"


def first_alpha(s: str) -> str:
    return next((ch.upper() for ch in str(s) if ch.isalpha()), "")


# ================================================================================================ data per arm
def arm_tables(res: dict, name: str) -> dict:
    """{set: {key: record}} for one arm of a result; keys: name/let -> id; propD/propN/mask -> (id, j); letyn -> (id, which)"""
    A = res.get("anomia", {})
    codes = res.get("r55", {}).get("codes", {})
    out = {}
    for sn in SETS:
        rows = A.get(sn, {}).get("rows", [])
        c = A.get(sn, {}).get("conds", {}).get(name)
        if c is None:
            continue
        t = {}
        for i, o in c.items():
            r = rows[int(i)]
            if sn == "r55_name":
                t[r["id"]] = {"code": codes.get("name", {}).get(name, {}).get(i), "lp": o.get("lp_gold"), "text": o.get("text", "")}
            elif sn == "r55_let":
                t[r["id"]] = {"code": codes.get("let", {}).get(name, {}).get(i), "letter": first_alpha(o.get("text_raw", o.get("text", ""))),
                              "right": r["letter"], "text": o.get("text", "")}
            elif sn == "r55_letyn":
                t[(r["id"], r["which"])] = {"z": o.get("lodds"), "L": r["L"], "mass": _mass(o)}
            else:
                t[(r["id"], int(r["j"]))] = {"z": o.get("lodds"), "mass": _mass(o)}
        out[sn] = t
    return out


def _mass(o):
    a, b = o.get("lp_gold"), o.get("lp_foil")
    return float(np.exp(a) + np.exp(b)) if fin(a) and fin(b) else None


def intact_tables(res: dict, intact_name: str) -> dict:
    """the intact values: harness INTACT, with PROP D / N and right-letter LETYN z replaced by Run 45's clean pass of this container"""
    T = arm_tables(res, intact_name)
    c1 = (res.get("r55", {}).get("r45clean") or {}).get("clean1") or {}
    src = {"propD": [0, 0], "propN": [0, 0], "letyn_right": [0, 0]}
    for sn, pt in (("r55_propD", "D"), ("r55_propN", "N")):
        for (iid, j), rec in T.get(sn, {}).items():
            v = c1.get(iid, {}).get("props", {}).get(str(j), {}).get(pt)
            if v is not None and v[0] is not None:
                rec["z_harness"] = rec["z"]
                rec["z"] = float(v[0])
                src["prop" + pt][0] += 1
            else:
                src["prop" + pt][1] += 1
    for (iid, w), rec in T.get("r55_letyn", {}).items():
        if w != "right":
            continue
        ly = (c1.get(iid, {}).get("LY") or [None])[0]
        if ly is not None and ly[0] is not None:
            rec["z_harness"] = rec["z"]
            rec["z"] = float(ly[0])
            src["letyn_right"][0] += 1
        else:
            src["letyn_right"][1] += 1
    T["_source"] = src
    return T


def units_of(I: dict, item_ids: list) -> dict:
    prop, ly = {}, {}
    for (iid, j), rd in I.get("r55_propD", {}).items():
        rn = I.get("r55_propN", {}).get((iid, j))
        zd, zn = rd.get("z"), (rn or {}).get("z")
        if fin(zd) and fin(zn) and abs(zd) >= ZMIN and abs(zn) >= ZMIN and (zd > 0) == (zn > 0):
            prop[(iid, j)] = zd > 0
    for (iid, w), r in I.get("r55_letyn", {}).items():
        z = r.get("z")
        if not fin(z):
            continue
        if w == "right" and z >= ZMIN:
            ly[(iid, w)] = (True, r["L"])
        if w == "wrong" and z <= -ZMIN:
            ly[(iid, w)] = (False, r["L"])
    return {"prop": prop, "letyn": ly}


def prop_pairs(units: dict, cat_of: dict) -> list:
    g = {}
    for (iid, j), y in units.items():
        g.setdefault((cat_of[iid], j), ([], []))[0 if y else 1].append((iid, j))
    return [(a, b, k) for k, (Y, N) in sorted(g.items()) for a in Y for b in N]


def letyn_pairs(units: dict) -> tuple:
    g = {}
    for k, (y, L) in units.items():
        g.setdefault(L, ([], []))[0 if y else 1].append(k)
    by_letter = [(a, b, L) for L, (Y, N) in sorted(g.items()) for a in Y for b in N if a[0] != b[0]]
    within = [((iid, "right"), (iid, "wrong"), "item") for (iid, w) in units if w == "right" and (iid, "wrong") in units]
    return by_letter, within


# ================================================================================================ AUC, kept, bootstrap
class Boot:
    def __init__(self, item_ids: list, seed=SEED, nb=NB):
        self.ids = list(item_ids)
        self.pos = {i: n for n, i in enumerate(self.ids)}
        rng = np.random.default_rng(seed)
        n = len(self.ids)
        self.C = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(nb)]).astype(float) if n > 1 else np.zeros((0, n))


def _s(za, zb):
    za, zb = np.asarray(za, float), np.asarray(zb, float)
    return (za > zb).astype(float) + 0.5 * (za == zb)


def pair_arrays(pairs, Zarm: dict, Zint: dict, B: Boot):
    """(ia, ib, s_arm, s_int) over the pairs whose four z values are finite"""
    keep = [(a, b) for a, b, _ in pairs if fin(Zarm.get(a)) and fin(Zarm.get(b)) and fin(Zint.get(a)) and fin(Zint.get(b))]
    if not keep:
        return None
    ia = np.array([B.pos[a[0]] for a, _ in keep])
    ib = np.array([B.pos[b[0]] for _, b in keep])
    sa = _s([Zarm[a] for a, _ in keep], [Zarm[b] for _, b in keep])
    si = _s([Zint[a] for a, _ in keep], [Zint[b] for _, b in keep])
    return ia, ib, sa, si, len(keep)


def kept_stats(pa, B: Boot, boot: bool = True) -> dict:
    """point AUC_arm, AUC_intact, kept and (boot) bootstrap arrays of kept and AUC_arm"""
    if pa is None:
        return {"n_pairs": 0, "auc": None, "auc_int": None, "kept": None, "kb": None, "ab": None}
    ia, ib, sa, si, n = pa
    auc, aui = float(sa.mean()), float(si.mean())
    kept = (auc - 0.5) / (aui - 0.5) if abs(aui - 0.5) > 1e-12 else None
    kb = ab = None
    if boot and B.C.shape[0]:
        W = B.C[:, ia] * B.C[:, ib]
        den = W.sum(1)
        ok = den > 0
        A_ = np.full(len(den), np.nan)
        Ai = np.full(len(den), np.nan)
        A_[ok] = (W[ok] @ sa) / den[ok]
        Ai[ok] = (W[ok] @ si) / den[ok]
        with np.errstate(divide="ignore", invalid="ignore"):
            kb = np.where(np.abs(Ai - 0.5) > 1e-12, (A_ - 0.5) / (Ai - 0.5), np.nan)
        ab = A_
    return {"n_pairs": n, "auc": auc, "auc_int": aui, "kept": kept, "kb": kb, "ab": ab}


def ci(arr):
    if arr is None:
        return None
    a = np.asarray(arr, float)
    a = a[np.isfinite(a)]
    if len(a) < 20:
        return None
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def diff_ci(x, y):
    if x is None or y is None:
        return None
    return ci(np.asarray(x, float) - np.asarray(y, float))


def sdt(units: dict, Z: dict) -> dict:
    y = [Z.get(k) for k, v in units.items() if v and fin(Z.get(k))]
    n = [Z.get(k) for k, v in units.items() if not v and fin(Z.get(k))]
    acc = [(Z[k] > 0) == v for k, v in units.items() if fin(Z.get(k))]
    if not y or not n:
        return {"n_yes": len(y), "n_no": len(n), "acc": float(np.mean(acc)) if acc else None}
    hy, fn_ = sum(z > 0 for z in y), sum(z > 0 for z in n)
    H, F = hy / len(y), fn_ / len(n)
    Hc, Fc = (hy + 0.5) / (len(y) + 1), (fn_ + 0.5) / (len(n) + 1)
    c = -(NormalDist().inv_cdf(Hc) + NormalDist().inv_cdf(Fc)) / 2
    return {"n_yes": len(y), "n_no": len(n), "acc": float(np.mean(acc)), "hits": H, "fa": F, "c": c}


# ================================================================================================ per arm
def zmap(T: dict, sn: str) -> dict:
    return {k: v.get("z") for k, v in T.get(sn, {}).items()}


def analyze_arm(lab: str, T: dict, I: dict, U_units: dict, P: dict, B: Boot, item_ids: list) -> dict:
    out = {"label": lab}
    nmI, nmA = I.get("r55_name", {}), T.get("r55_name", {})
    named = [i for i in item_ids if nmA.get(i, {}).get("code") == "B"]
    out["named_share"] = len(named) / len(item_ids) if item_ids else None
    out["n_named"] = len(named)
    U, boundary, drops = [], [], {}
    for i in item_ids:
        a, b = nmI.get(i, {}), nmA.get(i, {})
        if fin(a.get("lp")) and fin(b.get("lp")):
            drops[i] = a["lp"] - b["lp"]
        if a.get("code") == "B" and b.get("code") != "B":
            (U if fin(drops.get(i)) and drops[i] >= LP_DROP else boundary).append(i)
    out.update({"U": U, "n_U": len(U), "boundary": boundary, "n_boundary": len(boundary)})
    Us, Ns = set(U), set(named)
    ZD, ZN, ZL = zmap(T, "r55_propD"), zmap(T, "r55_propN"), zmap(T, "r55_letyn")
    IZD, IZN, IZL = zmap(I, "r55_propD"), zmap(I, "r55_propN"), zmap(I, "r55_letyn")
    sel = {"all": lambda a, b: True, "U": lambda a, b: a[0] in Us or b[0] in Us, "named": lambda a, b: a[0] in Ns and b[0] in Ns}
    for typ, Za, Zi, pairs in (("D", ZD, IZD, P["prop"]), ("N", ZN, IZN, P["prop"]), ("LETYN", ZL, IZL, P["letyn"]),
                               ("LETYN_item", ZL, IZL, P["letyn_item"])):
        for s_, f in sel.items():
            pp = [x for x in pairs if f(x[0], x[1])]
            out[f"{typ}|{s_}"] = kept_stats(pair_arrays(pp, Za, Zi, B), B)
            if typ == "D" and s_ == "U":
                ys = {a for a, b, _ in pp if fin(Za.get(a)) and fin(Za.get(b))}
                ns = {b for a, b, _ in pp if fin(Za.get(a)) and fin(Za.get(b))}
                out["U_yes_units"], out["U_no_units"] = len(ys), len(ns)
    out["sdt_D"] = sdt(U_units["prop"], ZD)
    out["sdt_N"] = sdt(U_units["prop"], ZN)
    out["sdt_LETYN"] = sdt({k: v[0] for k, v in U_units["letyn"].items()}, ZL)
    cats = sorted({x[2][0] for x in P["prop"]})
    out["by_cat_D"] = {c: kept_stats(pair_arrays([x for x in P["prop"] if x[2][0] == c], ZD, IZD, B), B, boot=False) for c in cats}
    # LET
    L = T.get("r55_let", {})
    out["let_all"] = float(np.mean([L[i]["letter"] == L[i]["right"] for i in item_ids if i in L])) if L else None
    lu = [i for i in U if i in L]
    out["let_U"] = float(np.mean([L[i]["letter"] == L[i]["right"] for i in lu])) if lu else None
    if len(lu) >= 2:
        rng = np.random.default_rng(SEED)
        got = np.array([L[i]["letter"] for i in lu])
        tru = np.array([L[i]["right"] for i in lu])
        perm = np.array([float(np.mean(got == tru[rng.permutation(len(tru))])) for _ in range(NPERM)])
        out["let_perm_p95"] = float(np.percentile(perm, 95))
        out["let_perm_mean"] = float(perm.mean())
    else:
        out["let_perm_p95"] = out["let_perm_mean"] = None
    # fallback: fall in lp against the signed change of type D z, per item over its units
    dz = {}
    for (iid, j), y in U_units["prop"].items():
        if fin(ZD.get((iid, j))) and fin(IZD.get((iid, j))):
            dz.setdefault(iid, []).append((1 if y else -1) * (ZD[(iid, j)] - IZD[(iid, j)]))
    xs = [(drops[i], float(np.mean(dz[i]))) for i in item_ids if i in drops and i in dz]
    if len(xs) >= 3 and len({x[0] for x in xs}) > 1 and len({x[1] for x in xs}) > 1:
        a = np.array(xs)
        out["fallback"] = {"n": len(xs), "pearson": float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]),
                           "spearman": float(np.corrcoef(np.argsort(np.argsort(a[:, 0])), np.argsort(np.argsort(a[:, 1])))[0, 1]),
                           "mean_drop": float(a[:, 0].mean()), "mean_signed_dz": float(a[:, 1].mean())}
    else:
        out["fallback"] = None
    out["lp_drop"] = drops
    return out


def reading1(o: dict, mask_note: bool) -> dict:
    s = o["D|U"]
    big = o["n_U"] >= 20 and o.get("U_yes_units", 0) >= 10 and o.get("U_no_units", 0) >= 10
    k, c = s["kept"], ci(s["kb"])
    if not big:
        lab = R1_NE
    elif fin(k) and c and k >= 0.85 and c[0] >= 0.60:
        lab = R1_HOLDS
    elif fin(k) and c and k <= 0.50 and c[1] <= 0.80:
        lab = R1_FALLS
    elif c and c[0] <= 0.50 and c[1] >= 0.85:
        lab = R1_INC
    else:
        lab = R1_PART
    if mask_note and lab != R1_NE:
        lab = f"{lab} [{MASK_NOTE}]"
    return {"label": lab, "large_enough": big, "kept_U": k, "ci": c}


def reading3(gen: dict, heavy: dict) -> dict:
    """stage 2: difference of kept_U (type D) from HEAVY's, on the lesion's own U and on the items it shares with HEAVY's U"""
    out = {}
    for which in ("own", "shared"):
        g, h = gen.get(f"r3_{which}_gen"), gen.get(f"r3_{which}_heavy")
        if not g or not h or not fin(g["kept"]) or not fin(h["kept"]):
            out[which] = {"label": "n/a"}
            continue
        d = g["kept"] - h["kept"]
        c = diff_ci(g["kb"], h["kb"])
        if c and abs(d) >= 0.25 and (c[0] > 0 or c[1] < 0):
            lab = f"{R3_SPEC} ({'the generic lesion keeps more' if d > 0 else 'the generic lesion keeps less'})"
        elif c and c[0] >= -0.15 and c[1] <= 0.15:
            lab = R3_NOT
        else:
            lab = R3_UNC
        out[which] = {"label": lab, "diff": d, "ci": c, "kept_gen": g["kept"], "kept_heavy": h["kept"], "n_pairs": g["n_pairs"]}
    return out


# ================================================================================================ checks
def check_r45(res: dict, r45: dict, ids: list) -> dict:
    c1 = (res.get("r55", {}).get("r45clean") or {}).get("clean1") or {}
    err = (res.get("r55", {}).get("r45clean") or {}).get("error")
    ref = r45.get("clean1", {})
    n = bad = 0
    mx = 0.0
    worst = []
    for iid in ids:
        a, b = c1.get(iid), ref.get(iid)
        if a is None or b is None:
            bad += 1
            worst.append([iid, "missing"])
            continue
        pairs = []
        for j, p in b.get("props", {}).items():
            for pt, v in p.items():
                pairs.append((f"C{j}|{pt}", v, a.get("props", {}).get(j, {}).get(pt)))
        for w, (u, v) in enumerate(zip(b.get("LY") or [], a.get("LY") or [])):
            pairs.append((f"LY{w}", u, v))
        for nm_, u, v in pairs:
            if u is None:
                continue
            n += 1
            if v is None:
                bad += 1
                worst.append([iid, nm_, "missing"])
                continue
            d = abs(u[0] - v[0])
            mx = max(mx, d)
            if d > 0.05 or (u[0] > 0) != (v[0] > 0):
                bad += 1
                worst.append([iid, nm_, u[0], v[0]])
    return {"n": n, "fail": bad, "max_abs_diff": mx, "worst": worst[:10], "error": err, "ok": bool(n) and bad == 0 and not err}


def check_anchor(res: dict, r49: dict) -> dict:
    a = res.get("anomia", {}).get("a_name", {}).get("conds", {}).get(HEAVY_NAME)
    b = r49.get("anomia", {}).get("a_name", {}).get("conds", {}).get(HEAVY_NAME)
    if not a or not b:
        return {"ok": False, "why": "missing"}
    ks = sorted(b, key=int)
    same = sum(1 for k in ks if k in a and a[k].get("correct") == b[k].get("correct"))
    return {"n": len(ks), "same": same, "mean_here": float(np.mean([a[k]["correct"] for k in a])), "mean_r49": float(np.mean([b[k]["correct"] for k in ks])),
            "ok": same == len(ks) and len(a) == len(ks)}


# ================================================================================================ main
def run(res: dict, stage: str, r45: dict, r49: dict, D55: dict, res2=None) -> tuple:
    L = []
    pr = L.append
    item_ids_all = [it["id"] for it in D55["items"]]
    cat_of = {it["id"]: it["category"] for it in D55["items"]}
    arms = res.get("r55", {}).get("arms", [])
    lab2name = {a["label"]: a["name"] for a in arms}
    names_present = set(res.get("anomia", {}).get("r55_propD", {}).get("conds", {}))
    run_ids = [i for i in item_ids_all if i in {r["id"] for r in res.get("anomia", {}).get("r55_name", {}).get("rows", [])}]
    B = Boot(run_ids)
    I = intact_tables(res, lab2name.get("INTACT", "clean"))
    Uu = units_of(I, run_ids)
    P = {"prop": prop_pairs(Uu["prop"], cat_of)}
    P["letyn"], P["letyn_item"] = letyn_pairs(Uu["letyn"])
    S = {"stage": stage, "n_items": len(run_ids), "arms": arms}
    pr(f"LW600 Run 55 analysis, stage {stage}: {len(run_ids)} items; arms {[a['label'] for a in arms]}")
    pr(f"errors {list((res.get('errors') or {}))}; skipped {res.get('skipped')}; wall {res.get('wall55_s', res.get('wall_s', 0)) / 60:.1f} min")
    pr(f"intact z source (Run 45 clean pass / harness INTACT): {I.get('_source')}")
    # ---- mechanical checks
    pr("\n== Mechanical checks")
    m1 = check_r45(res, r45, run_ids if stage != "run" else item_ids_all)
    m1all = check_r45(res, r45, item_ids_all)
    rend = res.get("r55", {}).get("render", {})
    m2 = check_anchor(res, r49)
    nu = len(Uu["prop"])
    m3 = {"units": nu, "pairs": len(P["prop"]), "ok": nu >= 60 and len(P["prop"]) >= 40}
    pr(f"M1 intact z (Run 45 clean pass here) vs Run 45's clean1, statements of {'the smoke items' if stage != 'run' else 'all items'}: "
       f"{m1['n']} compared, {m1['fail']} outside sign or 0.05, max |diff| {m1['max_abs_diff']:.4f} -> {'PASS' if m1['ok'] else 'FAIL'}"
       + (f"; worst {m1['worst']}" if m1['fail'] else "") + (f"; ERROR {str(m1['error'])[-300:]}" if m1["error"] else ""))
    pr(f"   (all 77 items: {m1all['n']} compared, {m1all['fail']} outside, max |diff| {m1all['max_abs_diff']:.4f})")
    pr(f"   rendering: prompts equal to Run 45's rows {rend.get('same_as_run45_rows')}, differ {rend.get('n_differ')}, no Run 45 row "
       f"{rend.get('no_run45_row')}; data texts rebuilt, mismatches {len(res.get('r55', {}).get('rebuild_mismatch') or [])}")
    pr(f"M2 HEAVY naming on Run 49's 153 items vs Run 49: {m2.get('same')}/{m2.get('n')} items equal, here {f2(m2.get('mean_here'))} vs "
       f"Run 49 {f2(m2.get('mean_r49'))} -> {'PASS' if m2['ok'] else 'FAIL'}")
    pr(f"M3 PROP units {nu} (>= 60), pairs with the same property statement {len(P['prop'])} (>= 40) -> "
       + ("PASS" if m3["ok"] else ("FAIL" if stage == "run" else "below (smoke: 10 items, not applied)")))
    mech_ok = m1["ok"] and m2["ok"] and (m3["ok"] or stage != "run") and not rend.get("n_differ")
    pr(f"MECHANICAL: {'all pass' if mech_ok else 'FAILURE - stop and report'}")
    S["mechanical"] = {"M1": m1, "M1_all77": m1all, "render": rend, "M2": m2, "M3": m3, "ok": mech_ok}
    # ---- units
    ny = sum(Uu["prop"].values())
    pr(f"\nUnits: PROP {nu} ({ny} yes, {nu - ny} no) on {len({k[0] for k in Uu['prop']})} items; pairs {len(P['prop'])}; LETYN units "
       f"{len(Uu['letyn'])} ({sum(v[0] for v in Uu['letyn'].values())} yes), letter pairs {len(P['letyn'])}, within-item pairs {len(P['letyn_item'])}")
    hz = [abs(v["z"] - v["z_harness"]) for sn in ("r55_propD", "r55_propN", "r55_letyn") for v in I.get(sn, {}).values()
          if fin(v.get("z_harness")) and fin(v.get("z"))]
    pr(f"Harness INTACT against the Run 45 pass (same statements): n {len(hz)}, max |diff| {f2(max(hz) if hz else None)}, "
       f"share > 0.05 {f2(float(np.mean(np.array(hz) > 0.05)) if hz else None)} (reported, no rule)")
    S["units"] = {"prop": nu, "prop_yes": ny, "pairs": len(P["prop"]), "letyn": len(Uu["letyn"]), "letyn_pairs": len(P["letyn"])}
    # ---- mask arm
    ZM, IZD = zmap(I, "r55_mask"), zmap(I, "r55_propD")
    mk = kept_stats(pair_arrays(P["prop"], ZM, IZD, B), B)
    mci = ci(mk["ab"])
    mask_note = fin(mk["auc"]) and mk["auc"] >= 0.65
    pr(f"\nMask arm (intact): AUC {f2(mk['auc'])} {ci_s(mci)} on {mk['n_pairs']} pairs (intact AUC with the descriptions {f2(mk['auc_int'])})"
       f" -> {'every Reading 1 label carries ' + MASK_NOTE if mask_note else 'below 0.65, no note'}")
    S["mask"] = {"auc": mk["auc"], "ci": mci, "n_pairs": mk["n_pairs"], "note": bool(mask_note)}
    # ---- arms
    A = {}
    order = [a["label"] for a in arms if a["label"] != "INTACT" and a["name"] in names_present]
    for lab in order:
        A[lab] = analyze_arm(lab, arm_tables(res, lab2name[lab]), I, Uu, P, B, run_ids)
    Iself = analyze_arm("INTACT", I, I, Uu, P, B, run_ids)
    pr("\n== Every arm's table (type D / type N / LETYN by letter; kept on all pairs, on U, on named items)")
    hdr = f"{'arm':11s} {'named':>6s} {'U':>3s} {'bnd':>3s} {'AUC_D':>6s} {'kD':>6s} {'kD_U':>6s} {'kD_nm':>6s} {'kN':>6s} {'kN_U':>6s} {'kLY':>6s} {'kLY_U':>6s} {'acc_D':>6s}"
    pr(hdr)
    pr(f"{'INTACT':11s} {f2(Iself['named_share']):>6s} {'-':>3s} {'-':>3s} {f2(Iself['D|all']['auc']):>6s} {'1':>6s} {'-':>6s} {'-':>6s} {'1':>6s} "
       f"{'-':>6s} {'1':>6s} {'-':>6s} {f2(Iself['sdt_D'].get('acc')):>6s}")
    for lab in order:
        o = A[lab]
        pr(f"{lab:11s} {f2(o['named_share']):>6s} {o['n_U']:>3d} {o['n_boundary']:>3d} {f2(o['D|all']['auc']):>6s} {f2(o['D|all']['kept']):>6s} "
           f"{f2(o['D|U']['kept']):>6s} {f2(o['D|named']['kept']):>6s} {f2(o['N|all']['kept']):>6s} {f2(o['N|U']['kept']):>6s} "
           f"{f2(o['LETYN|all']['kept']):>6s} {f2(o['LETYN|U']['kept']):>6s} {f2(o['sdt_D'].get('acc')):>6s}")
    pr("   pairs: " + "; ".join(f"{lab} D all {A[lab]['D|all']['n_pairs']}, D U {A[lab]['D|U']['n_pairs']} ({A[lab].get('U_yes_units', 0)} yes / "
                                f"{A[lab].get('U_no_units', 0)} no units), named {A[lab]['D|named']['n_pairs']}, LETYN U {A[lab]['LETYN|U']['n_pairs']}"
                                for lab in order))
    # ---- Reading 1
    pr("\n== Reading 1. Does the chain hold on what the model cannot name? (PROP type D, kept_U with its item-bootstrap interval)")
    R1 = {}
    for lab in order:
        o = A[lab]
        r1 = reading1(o, mask_note)
        R1[lab] = r1
        tag = "LABEL" if lab in LABELLED else "reported beside"
        pr(f"  {lab:11s} [{tag}] U {o['n_U']} (boundary {o['n_boundary']}), unit pairs {o['D|U']['n_pairs']} ({o.get('U_yes_units', 0)} yes, "
           f"{o.get('U_no_units', 0)} no units), AUC_U {f2(o['D|U']['auc'])} (intact {f2(o['D|U']['auc_int'])}), kept_U {f2(r1['kept_U'])} "
           f"{ci_s(r1['ci'])} -> {r1['label']}")
    side = [f"HEAVY: {R1['HEAVY']['label']}" if "HEAVY" in R1 else "HEAVY: n/a", f"HEAVY-ZERO: {R1['HEAVY-ZERO']['label']}" if "HEAVY-ZERO" in R1 else "HEAVY-ZERO: n/a"]
    pr("  side by side: " + "  |  ".join(side))
    for lab in order:
        if R1[lab]["label"] == R1_NE or not R1[lab]["large_enough"]:
            fb = A[lab]["fallback"]
            if fb:
                pr(f"  fallback ({lab}, U too small): across {fb['n']} items, fall in the right name's first-token log-probability against the "
                   f"signed change of type D z (towards the intact answer positive): Pearson {f2(fb['pearson'])}, Spearman {f2(fb['spearman'])}; "
                   f"mean fall {f2(fb['mean_drop'], 2)} nats, mean signed change {f2(fb['mean_signed_dz'], 2)}")
    # ---- Reading 1b, 2
    pr("\n== Reading 1b. Named against unnamed (kept on pairs of named items minus kept_U, type D)")
    R1b, R2 = {}, {}
    for lab in order:
        o = A[lab]
        d = o["D|named"]["kept"] - o["D|U"]["kept"] if fin(o["D|named"]["kept"]) and fin(o["D|U"]["kept"]) else None
        c = diff_ci(o["D|named"]["kb"], o["D|U"]["kb"])
        R1b[lab] = {"diff": d, "ci": c, "kept_named": o["D|named"]["kept"], "kept_U": o["D|U"]["kept"]}
        words = ("" if d is None else (" (as good on the items it cannot name as on those it can: the interval contains 0)" if c and c[0] <= 0 <= c[1]
                 else (" (worse on the items it cannot name)" if c and c[0] > 0 else (" (better on the items it cannot name)" if c else ""))))
        pr(f"  {lab:11s} kept named {f2(o['D|named']['kept'])} - kept_U {f2(o['D|U']['kept'])} = {f2(d)} {ci_s(c)}{words}")
    pr("\n== Reading 2. Which link fails? (kept type N minus kept type D on the pairs of U)")
    for lab in order:
        o = A[lab]
        d = o["N|U"]["kept"] - o["D|U"]["kept"] if fin(o["N|U"]["kept"]) and fin(o["D|U"]["kept"]) else None
        c = diff_ci(o["N|U"]["kb"], o["D|U"]["kb"])
        R2[lab] = {"diff": d, "ci": c, "kept_N_U": o["N|U"]["kept"], "kept_D_U": o["D|U"]["kept"]}
        pr(f"  {lab:11s} kept_N_U {f2(o['N|U']['kept'])} - kept_D_U {f2(o['D|U']['kept'])} = {f2(d)} {ci_s(c)}")
    # ---- Reading 4
    pr("\n== Reading 4. The lean (PROP units; hits = yes-units answered yes, false alarms = no-units answered yes, criterion c > 0 = lean to no)")
    R4 = {}
    for lab, o in [("INTACT", Iself)] + [(lab, A[lab]) for lab in order]:
        R4[lab] = {"D": o["sdt_D"], "N": o["sdt_N"], "LETYN": o["sdt_LETYN"]}
        for t in ("D", "N", "LETYN"):
            s = o[f"sdt_{t}"]
            pr(f"  {lab:11s} {t:5s} acc {f2(s.get('acc'))} hits {f2(s.get('hits'))} FA {f2(s.get('fa'))} c {f2(s.get('c'), 2)} "
               f"({s.get('n_yes')} yes / {s.get('n_no')} no units)")
    # ---- Reading 5
    pr("\n== Reading 5. The first letter of a name it cannot say (on U)")
    R5 = {}
    for lab in order:
        o = A[lab]
        c = ci(o["LETYN|U"]["kb"])
        ok = fin(o["let_U"]) and fin(o["let_perm_p95"]) and o["let_U"] > o["let_perm_p95"]
        R5[lab] = {"letyn_kept_U": o["LETYN|U"]["kept"], "ci": c, "n_pairs": o["LETYN|U"]["n_pairs"], "let_U": o["let_U"], "perm_p95": o["let_perm_p95"],
                   "perm_mean": o["let_perm_mean"], "statement": R5_YES if ok else R5_NO, "n_U": o["n_U"]}
        pr(f"  {lab:11s} LETYN kept_U {f2(o['LETYN|U']['kept'])} {ci_s(c)} ({o['LETYN|U']['n_pairs']} pairs); LET right on U {f2(o['let_U'])} "
           f"({o['n_U']} items) vs permutation 95th percentile {f2(o['let_perm_p95'])} (mean {f2(o['let_perm_mean'])}) -> {R5[lab]['statement']}"
           f"{'  [label applies to HEAVY / HEAVY-ZERO]' if lab in LABELLED else ''}")
    # ---- reported without a rule
    pr("\n== Reported without a rule")
    pr("  share of the items named (NAME-E, code B): " + ", ".join([f"INTACT {f2(Iself['named_share'])}"] + [f"{lab} {f2(A[lab]['named_share'])}" for lab in order]))
    pr("  LET right on all items: " + ", ".join([f"INTACT {f2(Iself['let_all'])}"] + [f"{lab} {f2(A[lab]['let_all'])}" for lab in order]))
    pr("  PROP type D AUC by category (kept): ")
    for lab, o in [("INTACT", Iself)] + [(lab, A[lab]) for lab in order]:
        pr(f"    {lab:11s} " + "  ".join(f"{c}: {f2(v['auc'])} ({f2(v['kept'])}, {v['n_pairs']})" for c, v in o["by_cat_D"].items()))
    pr("  items shared between arms' U sets:")
    for a_ in order:
        pr(f"    {a_:11s} " + "  ".join(f"{b_} {len(set(A[a_]['U']) & set(A[b_]['U']))}" for b_ in order))
    pr("  removed ||delta|| / ||h|| per arm (step 0, mean over the band's layers, per set):")
    rem = res.get("removed", {})
    for lab in order:
        r_ = rem.get(lab2name[lab], {})
        v = [x for k, x in r_.items() if k.startswith("r55_") and fin(x)]
        pr(f"    {lab:11s} mean over this run's sets {f2(float(np.mean(v)) if v else None, 4)}; " + ", ".join(f"{k} {f2(x, 4)}" for k, x in r_.items()))
    pr("  LETYN within-item pairs (right against wrong letter of the same item), kept on all / on U: "
       + ", ".join(f"{lab} {f2(A[lab]['LETYN_item|all']['kept'])} / {f2(A[lab]['LETYN_item|U']['kept'])}" for lab in order))
    for lab in order:
        if A[lab]["U"]:
            pr(f"  U of {lab}: {', '.join(A[lab]['U'])}")
    # ---- stage 2 (Reading 3)
    R3 = {}
    if res2 is not None and "HEAVY" in A:
        pr("\n== Reading 3. Is it the operator or the damage? (stage 2)")
        arms2 = res2.get("r55", {}).get("arms", [])
        for a2 in arms2:
            T2 = arm_tables(res2, a2["name"])
            o = analyze_arm(a2["label"], T2, I, Uu, P, B, run_ids)
            UH, UG = set(A["HEAVY"]["U"]), set(o["U"])
            ZD2 = zmap(T2, "r55_propD")
            ZH = zmap(arm_tables(res, lab2name["HEAVY"]), "r55_propD")
            for which, uset in (("own", None), ("shared", UH & UG)):
                if which == "own":
                    o["r3_own_gen"] = o["D|U"]
                    o["r3_own_heavy"] = A["HEAVY"]["D|U"]
                else:
                    pp = [x for x in P["prop"] if x[0][0] in uset or x[1][0] in uset]
                    o["r3_shared_gen"] = kept_stats(pair_arrays(pp, ZD2, IZD, B), B)
                    o["r3_shared_heavy"] = kept_stats(pair_arrays(pp, ZH, IZD, B), B)
            R3[a2["label"]] = reading3(o, A["HEAVY"])
            R3[a2["label"]].update({"named_share": o["named_share"], "n_U": o["n_U"], "n_shared": len(UH & UG), "spec": a2.get("spec")})
            for which in ("own", "shared"):
                x = R3[a2["label"]][which]
                pr(f"  {a2['label']:11s} {which:6s} U: kept_U {f2(x.get('kept_gen'))} vs HEAVY {f2(x.get('kept_heavy'))}, diff {f2(x.get('diff'))} "
                   f"{ci_s(x.get('ci'))} -> {x['label']}  (named {f2(o['named_share'])}, U {o['n_U']}, shared with HEAVY {len(UH & UG)})")
    S.update({"reading1": R1, "reading1b": R1b, "reading2": R2, "reading4": R4, "reading5": R5, "reading3": R3,
              "arms_table": {lab: {k: (v if not isinstance(v, dict) or "kb" not in v else {kk: vv for kk, vv in v.items() if kk not in ("kb", "ab")})
                                   for k, v in A[lab].items() if k not in ("lp_drop", "by_cat_D")} for lab in order},
              "by_cat_D": {lab: {c: {"auc": v["auc"], "kept": v["kept"], "n": v["n_pairs"]} for c, v in o["by_cat_D"].items()}
                           for lab, o in [("INTACT", Iself)] + [(lab, A[lab]) for lab in order]},
              "intact_named_share": Iself["named_share"], "removed": rem})
    return L, S


def main(argv) -> None:
    stage = next((a for a in argv if not a.startswith("--") and a not in {_opt(argv, x) for x in ("--res", "--a", "--stage2", "--out")}), "run")
    res_dir = Path(_opt(argv, "--res", str(WS / "results" / "lw600")))
    fa = Path(_opt(argv, "--a", str(res_dir / "run55_parts" / f"qwen27_{stage}_r55.json")))
    res = json.loads(fa.read_text())
    r45 = json.loads((res_dir / "run45_parts" / "qwen27_run.json").read_text())
    r49 = json.loads((res_dir / "run49_parts" / "qwen27_run_r49.json").read_text())
    D55 = json.loads((HERE / "data" / "run55_units_v1.json").read_text())
    s2 = _opt(argv, "--stage2")
    res2 = json.loads(Path(s2).read_text()) if s2 else None
    L, S = run(res, stage, r45, r49, D55, res2)
    sp = res_dir / "run55_spend.json"
    if sp.exists():
        h = json.loads(sp.read_text()).get("checks", [])
        if h:
            L.append(f"\nSpend (modal billing, app lw600-r55): ${h[-1].get('run55_usd', 0):.4f} at {h[-1].get('utc')}")
            S["spend"] = h[-1]
    stem = _opt(argv, "--out") or ("run55_s2_summary" if s2 else ("run55_summary" if stage == "run" else f"run55_{stage}_summary"))
    (res_dir / f"{stem}.txt").write_text("\n".join(L) + "\n")
    (res_dir / f"{stem}.json").write_text(json.dumps(S, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("\n".join(L))
    print(f"\nwrote {res_dir / (stem + '.txt')}")


if __name__ == "__main__":
    main(sys.argv[1:])
