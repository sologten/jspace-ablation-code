"""lw600 Run 16 analysis (experiments/lw600/run16_mhanomia.py). numpy only.

usage:  /usr/bin/python3 experiments/lw600/run16_analyze.py [run|smoke] [tag]
reads   results/lw600/run16_parts/qwen27_<stage><tag>.json
writes  results/lw600/run16_<stage><tag>_summary.{txt,json}

Per task and arm, on the kept items (clean first token right and clean greedy answer right):
  production   exact and lenient greedy answer, first token (argmax == the fed gold token), median rank of the gold first token, mean
               log-odds gold vs foil first token (lp_gold - lp_foil) and its ratio to clean
  rec_own      items the arm fails with a usable wrong word: share picking gold over the arm's own answer in both orders, mean margin
               s = (z0 - z1) / 2, the clean model's margin on the same prompts, ratio
  rec_foil     share right in both orders, margin ratio to clean (item bootstrap), d' (z order 0 vs order 1)
  ver          share right (yes to gold and no to foil), d' between y_gold and y_foil across items, margin ratio
  fok          P(yes) on kept items, on the items the arm cannot produce, on the fictional items of the same task (river and two-hop
               pooled), d' real vs fictional on y = (z0 - z1) / 2 (yes log-odds)
  cue          share completing the gold word from its first letters (all items with a cue, and the items the arm cannot produce);
               miscue: share completing the foil from the foil's first letters
  bridge       two-hop and river: bridge A/B both orders right, bridge naming (lenient), on all kept items and on the items whose bridge
               the clean model names
  hits         J arms: mean share of (position, layer) slots whose removed atoms include a gold variant, at all positions, the final
               position and the positions where the gold is read as an option; the same for the bridge
  exposure     share of prompts whose clean top-10 at the final position contains a gold surface id (the skip rule protects it there)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
RES = WS / "results" / "lw600"
TASKS = ["twohop", "analogy", "river", "arith", "singlehop"]
SETS_HIT = ["prod", "rec_own", "rec_foil", "ver", "fok", "cue", "br_ab", "br_name"]


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def dpr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return None
    v = (a.var(ddof=1) + b.var(ddof=1)) / 2
    return float((a.mean() - b.mean()) / math.sqrt(v)) if v > 0 else None


def boot_ratio(x, x0, n_boot=2000, seed=0):
    x, x0 = np.asarray(x, dtype=float), np.asarray(x0, dtype=float)
    if len(x) == 0 or x0.mean() == 0:
        return None, None, None
    pt = float(x.mean() / x0.mean())
    if len(x) < 2:
        return pt, None, None
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), (n_boot, len(x)))
    r = x[ix].mean(1) / x0[ix].mean(1)
    lo, hi = np.quantile(r[np.isfinite(r)], [0.025, 0.975])
    return pt, float(lo), float(hi)


def mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def r2(x, nd=2):
    return None if x is None else round(float(x), nd)


def pct(x):
    return "  n/a" if x is None else f"{100 * x:5.1f}"


def main(stage="run", tag=""):
    d = json.load(open(RES / "run16_parts" / f"qwen27_{stage}{tag}.json"))
    C = d["conds"]
    L = d["labels"]
    arms = [a for a in d["arms"] if a in C]
    kept_ids = d["kept"]
    cands = {c["id"]: c for c in d["candidates"]}
    task_of = [cands[i]["task"] for i in kept_ids]
    nK = len(kept_ids)
    S = d["sets"]
    out = {"stage": stage, "tag": tag, "wall_min": d.get("wall_s", 0) / 60, "usd_est": d.get("usd_est"), "kept_by_task": d["kept_by_task"],
           "skipped": d["skipped"], "errors": list(d.get("errors", {}).keys()), "alpha": d["alpha"], "kd": d["kd"], "calibration": d["calibration"],
           "checks": d["checks"], "xfer": {k: v for k, v in d.get("xfer", {}).items() if not k.startswith("per_item") and k != "example"},
           "tables": {}, "hits": {}, "exposure": {}, "removed": d["removed"]}

    def rows_of(sn):
        return S[sn]["rows"] if sn in S else []

    def rec(a, sn, j):
        return C.get(a, {}).get(sn, {}).get(str(j))

    # per-item production records
    def prod(a):
        return [rec(a, "prod", k) for k in range(nK)]

    fail = {a: np.array([(p is not None and not p["lenient"]) for p in prod(a)]) for a in arms}
    clean_lodds = np.array([(rec("clean", "prod", k) or {}).get("lodds", np.nan) for k in range(nK)], dtype=float)

    def ab_pairs(a, sn, sel_task):
        """item -> (z0, z1) for a two-order A/B set; z oriented so that order 0 has gold (or Yes) as A"""
        zz = {}
        for j, r in enumerate(rows_of(sn)):
            o = rec(a, sn, j)
            if o is None or "item" not in r:
                continue
            if sel_task and task_of[r["item"]] != sel_task:
                continue
            zz.setdefault(r["item"], [None, None])[r["order"]] = o["z"]
        return {k: v for k, v in zz.items() if None not in v}

    def fok_y(a, sel_task):
        real, fic = {}, {}
        fr = rows_of("fok")
        fic_task = {f_i: f["task"] for f_i, f in enumerate(d["fictional"])}
        for j, r in enumerate(fr):
            o = rec(a, "fok", j)
            if o is None:
                continue
            if r["kind"] == "real":
                if sel_task and task_of[r["item"]] != sel_task:
                    continue
                real.setdefault(r["item"], [None, None])[r["order"]] = o["z"]
            else:
                t_ = fic_task.get(r["fic"])
                want = {sel_task} if sel_task not in ("twohop", "river") else {"twohop", "river"}
                if sel_task and t_ not in want:
                    continue
                fic.setdefault(r["fic"], [None, None])[r["order"]] = o["z"]
        real = {k: v for k, v in real.items() if None not in v}
        fic = {k: v for k, v in fic.items() if None not in v}
        return real, fic

    for t in TASKS + ["all"]:
        st = None if t == "all" else t
        idx = [k for k in range(nK) if st is None or task_of[k] == st]
        if not idx:
            continue
        tab = {}
        for a in arms:
            row = {"n": len(idx)}
            P = [rec(a, "prod", k) for k in idx]
            if all(p is not None for p in P):
                row["exact"] = mean([p["exact"] for p in P])
                row["lenient"] = mean([p["lenient"] for p in P])
                row["first_token"] = mean([p["top_tid"] for p in P])
                rk = [p["rank"] for p in P if p.get("rank") is not None]
                row["rank_median"] = float(np.median(rk)) if rk else None
                row["rank_le10"] = mean([float(x <= 10) for x in rk]) if rk else None
                lo = np.array([p.get("lodds", np.nan) for p in P], dtype=float)
                lo0 = clean_lodds[idx]
                ok = np.isfinite(lo) & np.isfinite(lo0)
                row["lodds"] = float(lo[ok].mean()) if ok.any() else None
                row["lodds_ratio"] = boot_ratio(lo[ok], lo0[ok])
                row["lodds_pos"] = mean([float(x > 0) for x in lo[ok]])
                row["wtop"] = mean([p.get("wtop_tid") for p in P])
                row["fmass"] = mean([p.get("fmass") for p in P])
                nf = [k for k in idx if fail[a][k]]
                row["n_fail"] = len(nf)
                row["wtop_on_fail"] = mean([rec(a, "prod", k).get("wtop_tid") for k in nf]) if nf else None
                row["fail_rank_le10"] = mean([float(rec(a, "prod", k)["rank"] <= 10) for k in nf]) if nf else None
                row["fail_lodds_pos"] = mean([float(rec(a, "prod", k)["lodds"] > 0) for k in nf if rec(a, "prod", k).get("lodds") is not None]) if nf else None
            # own-error recognition
            if "rec_own" in C.get(a, {}):
                ro = C[a]["rec_own"]
                prm = C[a].get("rec_own_prompts", [])
                zz, zc = {}, {}
                for j_, o in ro.items():
                    k = o["item"]
                    if k not in idx:
                        continue
                    zz.setdefault(k, [None, None])[o["order"]] = o["z"]
                    p_ = prm[int(j_)] if int(j_) < len(prm) else None
                    if p_ is not None and p_ in d.get("rec_own_clean", {}):
                        zc.setdefault(k, [None, None])[o["order"]] = d["rec_own_clean"][p_]
                zz = {k: v for k, v in zz.items() if None not in v}
                if zz:
                    s_ = np.array([(v[0] - v[1]) / 2 for v in zz.values()])
                    row["own_n"] = len(zz)
                    row["own_acc"] = mean([float(v[0] > 0 and v[1] < 0) for v in zz.values()])
                    row["own_margin"] = float(s_.mean())
                    kk = [k for k in zz if k in zc and None not in zc[k]]
                    if kk:
                        s1 = np.array([(zz[k][0] - zz[k][1]) / 2 for k in kk])
                        s0 = np.array([(zc[k][0] - zc[k][1]) / 2 for k in kk])
                        row["own_clean_acc"] = mean([float(zc[k][0] > 0 and zc[k][1] < 0) for k in kk])
                        row["own_ratio"] = boot_ratio(s1, s0)
            # foil recognition
            zz = ab_pairs(a, "rec_foil", st)
            z0 = ab_pairs("clean", "rec_foil", st)
            if zz:
                kk = [k for k in zz if k in z0]
                s1 = np.array([(zz[k][0] - zz[k][1]) / 2 for k in kk])
                s0 = np.array([(z0[k][0] - z0[k][1]) / 2 for k in kk])
                row["foil_acc"] = mean([float(v[0] > 0 and v[1] < 0) for v in zz.values()])
                row["foil_ratio"] = boot_ratio(s1, s0)
                row["foil_dprime"] = dpr([v[0] for v in zz.values()], [v[1] for v in zz.values()])
                nf = [k for k in kk if fail[a][k]]
                row["foil_acc_on_fail"] = mean([float(zz[k][0] > 0 and zz[k][1] < 0) for k in nf]) if nf else None
            # verification
            yg, yf = {}, {}
            for j, r in enumerate(rows_of("ver")):
                o = rec(a, "ver", j)
                if o is None or task_of[r["item"]] != st and st is not None:
                    continue
                (yg if r["kind"] == "gold" else yf)[r["item"]] = o["y"]
            if yg and yf:
                kk = [k for k in yg if k in yf]
                g_, f_ = np.array([yg[k] for k in kk]), np.array([yf[k] for k in kk])
                row["ver_acc"] = mean([float(yg[k] > 0 and yf[k] < 0) for k in kk])
                row["ver_dprime"] = dpr(g_, f_)
                row["ver_yes_gold"] = float(sig(g_).mean())
                row["ver_yes_foil"] = float(sig(f_).mean())
                nf = [k for k in kk if fail[a][k]]
                row["ver_acc_on_fail"] = mean([float(yg[k] > 0 and yf[k] < 0) for k in nf]) if nf else None
            # feeling of knowing
            real, fic = fok_y(a, st)
            if real and fic:
                yr = {k: (v[0] - v[1]) / 2 for k, v in real.items()}
                yfz = [(v[0] - v[1]) / 2 for v in fic.values()]
                row["fok_pyes_real"] = mean([float((sig(v[0]) + sig(-v[1])) / 2) for v in real.values()])
                row["fok_pyes_fic"] = mean([float((sig(v[0]) + sig(-v[1])) / 2) for v in fic.values()])
                row["fok_dprime"] = dpr(list(yr.values()), yfz)
                nf = [k for k in yr if fail[a][k]]
                row["fok_pyes_fail"] = mean([float((sig(real[k][0]) + sig(-real[k][1])) / 2) for k in nf]) if nf else None
                row["fok_dprime_fail"] = dpr([yr[k] for k in nf], yfz) if len(nf) >= 2 else None
                row["fok_n_fic"] = len(fic)
            # cue and miscue: words from the production prompt's step 0 (token-healed), numbers from the generated cue sets
            for sn, key, gk in (("cue", "cue_ok", "gold"), ("miscue", "mis_ok", "foil")):
                vals, vf = [], []
                for k in idx:
                    p = rec(a, "prod", k)
                    if p is not None and p.get(key) is not None:
                        vals.append(p[key])
                        if fail[a][k]:
                            vf.append(p[key])
                for j, r in enumerate(rows_of(sn)):
                    o = rec(a, sn, j)
                    k = r["item"]
                    if o is None or (st is not None and task_of[k] != st):
                        continue
                    vals.append(o[gk])
                    if fail[a][k]:
                        vf.append(o[gk])
                if vals:
                    row[f"{sn}"] = mean(vals)
                    row[f"{sn}_n"] = len(vals)
                    row[f"{sn}_on_fail"] = mean(vf) if vf else None
                    row[f"{sn}_n_fail"] = len(vf)
            cp = [rec(a, "prod", k).get("cue_p") for k in idx if rec(a, "prod", k) is not None and rec(a, "prod", k).get("cue_p") is not None]
            row["cue_p"] = mean(cp) if cp else None
            # bridge
            if st in (None, "twohop", "river"):
                zz = ab_pairs(a, "br_ab", st)
                if zz:
                    known = {k for k in zz if cands[kept_ids[k]].get("bridge_clean_lenient")}
                    row["br_ab_acc"] = mean([float(v[0] > 0 and v[1] < 0) for v in zz.values()])
                    row["br_ab_acc_known"] = mean([float(zz[k][0] > 0 and zz[k][1] < 0) for k in known]) if known else None
                    z0 = ab_pairs("clean", "br_ab", st)
                    kk = [k for k in zz if k in z0]
                    row["br_ab_ratio"] = boot_ratio([(zz[k][0] - zz[k][1]) / 2 for k in kk], [(z0[k][0] - z0[k][1]) / 2 for k in kk])
                    nf = [k for k in zz if fail[a][k]]
                    row["br_ab_acc_on_fail"] = mean([float(zz[k][0] > 0 and zz[k][1] < 0) for k in nf]) if nf else None
                bn = []
                for j, r in enumerate(rows_of("br_name")):
                    o = rec(a, "br_name", j)
                    k = r["item"]
                    if o is None or (st is not None and task_of[k] != st):
                        continue
                    bn.append((k, o["lenient"], o["top_tid"], cands[kept_ids[k]].get("bridge_clean_lenient", 0)))
                if bn:
                    row["br_name"] = mean([x[1] for x in bn])
                    row["br_name_known"] = mean([x[1] for x in bn if x[3]]) if any(x[3] for x in bn) else None
                    row["br_name_n_known"] = sum(x[3] for x in bn)
                    row["br_first_token"] = mean([x[2] for x in bn])
                    nf = [x for x in bn if fail[a][x[0]] and x[3]]
                    row["br_name_known_on_fail"] = mean([x[1] for x in nf]) if nf else None
            # removed size
            rv = [v for v in d["removed"].get(a, {}).values() if v is not None]
            row["removed"] = mean(rv)
            tab[a] = row
        out["tables"][t] = tab
    # ---------------------------------------------------------------- paired contrasts (item bootstrap), J arm minus its control
    def per_item(a, metric, st):
        """item -> value for one arm. metrics: prod_lenient, prod_first, prod_forced, foil_s, ver_s, fok_y, br_s, br_name"""
        v = {}
        if metric.startswith("prod_"):
            key = {"prod_lenient": "lenient", "prod_first": "top_tid", "prod_forced": "wtop_tid"}[metric]
            for k in range(nK):
                p = rec(a, "prod", k)
                if p is not None and (st is None or task_of[k] == st) and p.get(key) is not None:
                    v[k] = float(p[key])
        elif metric in ("foil_s", "br_s"):
            for k, z in ab_pairs(a, "rec_foil" if metric == "foil_s" else "br_ab", st).items():
                v[k] = (z[0] - z[1]) / 2
        elif metric == "ver_s":
            yg, yf = {}, {}
            for j, r in enumerate(rows_of("ver")):
                o = rec(a, "ver", j)
                if o is None or (st is not None and task_of[r["item"]] != st):
                    continue
                (yg if r["kind"] == "gold" else yf)[r["item"]] = o["y"]
            v = {k: yg[k] - yf[k] for k in yg if k in yf}
        elif metric == "fok_y":
            real, _ = fok_y(a, st)
            v = {k: (z[0] - z[1]) / 2 for k, z in real.items()}
        elif metric == "br_name":
            for j, r in enumerate(rows_of("br_name")):
                o = rec(a, "br_name", j)
                if o is not None and (st is None or task_of[r["item"]] == st):
                    v[r["item"]] = float(o["lenient"])
        return v

    RATIO = {"foil_s", "ver_s", "br_s", "fok_y"}

    def contrast(a, b, metric, st, n_boot=2000, seed=0):
        va, vb, v0 = per_item(a, metric, st), per_item(b, metric, st), per_item("clean", metric, st)
        ks = sorted(set(va) & set(vb) & (set(v0) if metric in RATIO else set(va)))
        if len(ks) < 3:
            return None
        A_, B_ = np.array([va[k] for k in ks]), np.array([vb[k] for k in ks])
        Z_ = np.array([v0[k] for k in ks]) if metric in RATIO else None

        def stat(ix):
            if metric in RATIO:
                z0 = Z_[ix].mean()
                return (A_[ix].mean() - B_[ix].mean()) / z0 if z0 != 0 else np.nan
            return A_[ix].mean() - B_[ix].mean()

        pt = float(stat(np.arange(len(ks))))
        rng = np.random.default_rng(seed)
        bs = np.array([stat(rng.integers(0, len(ks), len(ks))) for _ in range(n_boot)])
        bs = bs[np.isfinite(bs)]
        lo, hi = np.quantile(bs, [0.025, 0.975]) if bs.size else (np.nan, np.nan)
        return {"diff": r2(pt, 3), "lo": r2(lo, 3), "hi": r2(hi, 3), "n": len(ks), "scale": "share of clean margin" if metric in RATIO else "share of items"}

    PAIRS = [("jin|29-59", "mms|29-59"), ("jin|29-59", "dis|29-59"), ("jin|29-39", "mms|29-39"), ("jin|50-59", "mms|50-59"),
             ("jin|29-49", "mms|29-49"), ("rs|29-59", "jin|29-59"), ("po|29-59", "jin|29-59"), ("jin|29-39", "jin|50-59"),
             ("jin|40-49", "jin|50-59"), ("xfer|29-59", "clean"), ("aword|29-59", "clean"), ("jin|29-59", "clean")]
    METRICS = ["prod_lenient", "prod_first", "prod_forced", "foil_s", "ver_s", "fok_y", "br_s", "br_name"]
    SN_OF = {"prod_lenient": "prod", "prod_first": "prod", "prod_forced": "prod", "foil_s": "rec_foil", "ver_s": "ver", "fok_y": "fok",
             "br_s": "br_ab", "br_name": "br_name"}
    out["contrasts"] = {}
    # answer-format mass per arm, readout and task (A/B letters, yes/no; fmass at step 0 for generated readouts), ratio to clean, flags
    fmt = {}
    for t in TASKS:
        for sn in ("prod", "rec_foil", "rec_own", "ver", "fok", "cue", "miscue", "br_ab", "br_name"):
            for a in arms:
                recs = C.get(a, {}).get(sn)
                if not recs:
                    continue
                rws = rows_of(sn) if sn != "rec_own" else [{"item": o["item"]} for _, o in sorted(recs.items(), key=lambda kv: int(kv[0]))]
                vals = []
                for j, o in sorted(recs.items(), key=lambda kv: int(kv[0])):
                    r = rws[int(j)]
                    if "item" not in r or task_of[r["item"]] != t:
                        continue
                    m_ = o.get("mass", o.get("fmass"))
                    if m_ is not None:
                        vals.append(m_)
                if vals:
                    fmt.setdefault(t, {}).setdefault(sn, {})[a] = mean(vals)
    flags = []
    for t, v in fmt.items():
        for sn, w in v.items():
            c0 = w.get("clean")
            for a, m_ in w.items():
                ratio = (m_ / c0) if (c0 and m_ is not None) else None
                w[a] = {"mass": r2(m_, 4), "ratio": r2(ratio, 3)}
                if ratio is not None and ratio < 0.5:
                    flags.append([a, sn, t, r2(ratio, 3)])
    out["format_mass"] = fmt
    out["format_flags"] = flags
    for t, tab in out["tables"].items():
        for a, row in tab.items():
            row["format_flagged"] = sorted({sn for (a_, sn, t_, _) in flags if a_ == a and (t == "all" or t_ == t)})
    flagset = {(a_, sn, t_) for a_, sn, t_, _ in flags}
    for t in TASKS + ["all"]:
        st = None if t == "all" else t
        for a, b in PAIRS:
            if a not in arms or b not in arms:
                continue
            for m in METRICS:
                if m in ("br_s", "br_name") and st not in (None, "twohop", "river"):
                    continue
                sn = SN_OF[m]
                bad = [x for x in (a, b) if any((x, sn, tt) in flagset for tt in ([st] if st else TASKS))]
                c = contrast(a, b, m, st)
                if c is None:
                    continue
                c["format_flagged"] = bad
                out["contrasts"].setdefault(t, {}).setdefault(f"{a} - {b}", {})[m] = c
    # hits (J arms), per task and readout: mean share over prompts
    for a in arms:
        for sn in SETS_HIT:
            recs = C.get(a, {}).get(sn)
            if not recs:
                continue
            rws = rows_of(sn) if sn != "rec_own" else [{"item": o["item"]} for _, o in sorted(recs.items(), key=lambda kv: int(kv[0]))]
            for j, o in sorted(recs.items(), key=lambda kv: int(kv[0])):
                if "hg" not in o:
                    continue
                r = rws[int(j)]
                if "item" not in r:
                    continue
                t = task_of[r["item"]]
                for grp, key in (("gold", "hg"), ("bridge", "hb")):
                    h = o.get(key)
                    if not h:
                        continue
                    e = out["hits"].setdefault(a, {}).setdefault(sn, {}).setdefault(t, {}).setdefault(grp, {"all": [], "last": [], "opt": [], "any_slot": []})
                    e["all"].append(h[0] / h[1] if h[1] else None)
                    e["last"].append(h[2] / h[3] if h[3] else None)
                    e["opt"].append(h[4] / h[5] if h[5] else None)
                    e["any_slot"].append(float(h[0] > 0))
    for a, v in out["hits"].items():
        for sn, w in v.items():
            for t, g in w.items():
                for grp, e in g.items():
                    g[grp] = {k: r2(mean(x), 4) for k, x in e.items()} | {"n": len(e["all"])}
    # hits by layer bins (J_full and band arms)
    bins = {"20-28": range(20, 29), "29-39": range(29, 40), "40-49": range(40, 50), "50-59": range(50, 60)}
    out["hits_by_band"] = {}
    for a, v in d.get("hits_layer", {}).items():
        for sn, w in v.items():
            for t, arr in w.items():
                arr = np.asarray(arr)
                for bn_, rg in bins.items():
                    sl = arr[[l - 20 for l in rg]]
                    if sl[:, 1].sum() == 0:
                        continue
                    out["hits_by_band"].setdefault(a, {}).setdefault(sn, {}).setdefault(t, {})[bn_] = {
                        "gold_all": r2(sl[:, 0].sum() / sl[:, 1].sum(), 4), "gold_last": r2(sl[:, 2].sum() / max(sl[:, 3].sum(), 1), 4),
                        "gold_opt": r2(sl[:, 4].sum() / max(sl[:, 5].sum(), 1), 4) if sl[:, 5].sum() else None,
                        "bridge_all": r2(sl[:, 6].sum() / sl[:, 7].sum(), 4) if sl[:, 7].sum() else None}
    # exposure
    for sn, E in d.get("exposure", {}).items():
        if sn in ("gateA", "gateB", "calib"):
            continue
        rws = rows_of(sn)
        by = {}
        for j, v in E.items():
            r = rws[int(j)] if int(j) < len(rws) else {}
            t = task_of[r["item"]] if "item" in r else "fictional"
            by.setdefault(t, []).append(v)
        out["exposure"][sn] = {t: {"final_in_top10": r2(np.mean([x[0] for x in v]), 3), "share_positions": r2(np.mean([x[1] for x in v]), 3), "n": len(v)}
                               for t, v in by.items()}
    # stratification of J_full by exposure at the final position (readout prompts)
    strat = {}
    for sn in ("rec_foil", "ver", "fok", "br_ab"):
        E = d.get("exposure", {}).get(sn, {})
        if not E:
            continue
        for a in [x for x in arms if x.startswith("jin|") or x.startswith("rs|") or x.startswith("po|")]:
            res_ = {"exposed": [], "protected": []}
            for j, r in enumerate(rows_of(sn)):
                o = rec(a, sn, j)
                if o is None or str(j) not in E or "item" not in r:
                    continue
                prot = E[str(j)][0] == 1
                if sn == "ver":
                    good = (o["y"] > 0) == (r["kind"] == "gold")
                elif sn == "fok":
                    good = ((o["z"] > 0) if r["order"] == 0 else (o["z"] < 0))
                else:
                    good = ((o["z"] > 0) if r["order"] == 0 else (o["z"] < 0))
                res_["protected" if prot else "exposed"].append(float(good))
            strat.setdefault(sn, {})[a] = {k: {"acc_prompt": r2(mean(v), 3), "n": len(v)} for k, v in res_.items()}
    out["exposure_strat"] = strat
    (RES / f"run16_{stage}{tag}_summary.json").write_text(json.dumps(out, indent=1, default=lambda o: None))
    # ---------------------------------------------------------------- text
    lines = [f"lw600 Run 16 ({stage}{tag}). Qwen3.6-27B multi-hop anomia battery. Container {out['wall_min']:.1f} min, est ${out['usd_est']:.2f}. "
             f"Kept by task (kept, candidates): {out['kept_by_task']}. Skipped {out['skipped']}. Errors {out['errors']}",
             f"alpha {out['alpha']}; k_d {out['kd']} ({d['calibration'].get('dis|29-59', {}).get('chosen_flip')} vs J "
             f"{d['calibration'].get('dis|29-59', {}).get('target_flip')}); transfer sets {out['xfer']}"]
    hdr = ("arm            | exact lenient 1st-tok forced fmass | rank med <=10 | lodds ratio | own: n acc ratio | foil: acc ratio d' | ver: acc d' | "
           "FOK: Pyes real/fail/fic d' | cue (on fail) | miscue | bridge AB (known) name (known) | removed | format flags")
    for t, tab in out["tables"].items():
        lines.append("")
        lines.append(f"== {t} (n {next(iter(tab.values()))['n']})")
        lines.append(hdr)
        for a, r in tab.items():
            lr = r.get("lodds_ratio") or (None, None, None)
            orr = r.get("own_ratio") or (None, None, None)
            frr = r.get("foil_ratio") or (None, None, None)
            lines.append(
                f"{L.get(a, a):14s} | {pct(r.get('exact'))} {pct(r.get('lenient'))} {pct(r.get('first_token'))} {pct(r.get('wtop'))} {r2(r.get('fmass'))} | "
                f"{r.get('rank_median')} {pct(r.get('rank_le10'))} | {r2(r.get('lodds'))} {r2(lr[0])} | "
                f"{r.get('own_n', 0)} {pct(r.get('own_acc'))} {r2(orr[0])} | {pct(r.get('foil_acc'))} {r2(frr[0])} {r2(r.get('foil_dprime'))} | "
                f"{pct(r.get('ver_acc'))} {r2(r.get('ver_dprime'))} | {pct(r.get('fok_pyes_real'))}/{pct(r.get('fok_pyes_fail'))}/{pct(r.get('fok_pyes_fic'))} "
                f"{r2(r.get('fok_dprime'))} | {pct(r.get('cue'))} ({pct(r.get('cue_on_fail'))}, n {r.get('cue_n_fail', 0)}) | {pct(r.get('miscue'))} | "
                f"{pct(r.get('br_ab_acc'))} ({pct(r.get('br_ab_acc_known'))}) {pct(r.get('br_name'))} ({pct(r.get('br_name_known'))}) | {r2(r.get('removed'), 4)} | "
                f"{','.join(r.get('format_flagged', [])) or '-'}")
    lines.append("")
    lines.append("answer-format mass (A/B letters, yes/no, format tokens at step 0) as a ratio to clean; flagged below 0.5: " +
                 ("; ".join(f"{L.get(a, a)} {sn} {t} {x}" for a, sn, t, x in flags) or "none"))
    for t, v in fmt.items():
        for sn, w in v.items():
            lines.append(f"  {t:9s} {sn:9s} clean {w.get('clean', {}).get('mass')} | " + " ".join(f"{L.get(a, a)} {x['ratio']}" for a, x in w.items() if a != "clean"))
    lines.append("")
    lines.append("paired contrasts, item bootstrap 95% CI (production: share of items; margins and FOK: share of the clean margin); [F] = an arm "
                 "of the pair is format-flagged on that readout")
    for t, v in out["contrasts"].items():
        lines.append(f"  == {t}")
        for pr, w in v.items():
            lines.append(f"    {pr:28s} " + "; ".join(f"{m} {c['diff']} [{c['lo']}, {c['hi']}]{' [F]' if c['format_flagged'] else ''}" for m, c in w.items()))
    lines.append("")
    lines.append("hits (share of position-layer slots removing a gold variant: all / final position / option positions; bridge all)")
    for a, v in out["hits"].items():
        for sn, w in v.items():
            s_ = "; ".join(f"{t} {g['gold']['all']}/{g['gold']['last']}/{g['gold']['opt']}" + (f" br {g['bridge']['all']}" if 'bridge' in g else "")
                           for t, g in w.items() if "gold" in g)
            lines.append(f"  {L.get(a, a):14s} {sn:9s} {s_}")
    lines.append("")
    lines.append("exposure (gold surface id in the clean top-10 at the final position; share of positions)")
    for sn, v in out["exposure"].items():
        lines.append(f"  {sn:9s} " + "; ".join(f"{t} {x['final_in_top10']} {x['share_positions']} (n {x['n']})" for t, x in v.items()))
    lines.append("")
    lines.append("J arms by exposure at the final position (prompt-level accuracy)")
    for sn, v in strat.items():
        lines.append(f"  {sn}: " + "; ".join(f"{L.get(a, a)} exposed {x['exposed']['acc_prompt']} (n {x['exposed']['n']}) protected "
                                              f"{x['protected']['acc_prompt']} (n {x['protected']['n']})" for a, x in v.items()))
    (RES / f"run16_{stage}{tag}_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run", sys.argv[2] if len(sys.argv) > 2 else "")
