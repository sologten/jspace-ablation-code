"""lw600 Run 5 analysis (experiments/lw600/lesion_anomia.py). numpy only.

usage:  python3 experiments/lw600/analyze_anomia.py [run|smoke] [model ...]
reads   results/lw600/run5_parts/<model>_run.json (or <model>_smoke.json), experiments/lw600/data/anomia_items_v1.json,
        Run 4's text flips (results/lw600/run4_parts/<model>_run_Q.json), results/lw600/run5_spend.json
writes  results/lw600/run5_summary.{txt,json} (run5_smoke_summary.* for the smoke). JSON keeps 4 decimals; the text is
        formatted from the unrounded values

Kept items: clean NAME correct, clean RECOG correct in both orders, clean PROP correct in both orders. Everything below is
on kept items. NAME correct = first word of the greedy answer in accept. Margins
  NAME   m = LSE(gold first-token logits) - LSE(the rest), gold = Run 4's DESC accept ids. retained = mean m / mean clean m
  RECOG, PROP  s = (z_order0 - z_order1) / 2, z = LSE(A) - LSE(B), the correct option is A in order 0. retained = mean s /
         mean clean s. accuracy = correct in both orders. d' = (mean z0 - mean z1) / sqrt((var z0 + var z1) / 2)
  KNOW   P(yes) = (sigmoid(z_order0) + sigmoid(-z_order1)) / 2 (yes = A in order 0, B in order 1)
dis and dis_protect pool seeds 0-2 (per-item mean over seeds inside every bootstrap draw); generation under dis is seed 0.
Item bootstrap 95% CIs (2000 draws, items resampled); Wilson 95% CIs for accuracies.
Error types of Jin10 NAME failures: experiments/lw600/lesion_anomia.err_rule first, the intact-model judge only where the
rules return None. Degenerate output (lesion_anomia.degenerate): a chat-template token, or a 1-8 letter chunk or a word
repeated 4+ times in a row. The strict NAME margin (no single-letter gold fragments) is kept in the JSON only: most
capitalized answers start with a multi-token fragment, so its clean mean is near zero and its ratio is unstable.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lesion_anomia as LA  # noqa: E402

WS = HERE.parents[1]
RES = WS / "results" / "lw600"
P5 = RES / "run5_parts"
P4 = RES / "run4_parts"
N_BOOT = 2000
MODELS = ["qwen27", "gemma27"]
JIN, PROT, PNAME, PFOIL, MMS, LL = "topk_mean_pos|k10", "protect|k10", "protect_name|k10", "protect_foil|k10", "matched_scaled|k10|s0", "ll_mean|k10"
DIS = ["dis_basis|s0", "dis_basis|s1", "dis_basis|s2"]
DISP = ["dis_protect|s0", "dis_protect|s1", "dis_protect|s2"]
SHORT = {"clean": "clean", JIN: "Jin10", PROT: "protect", PNAME: "protect_name", PFOIL: "protect_foil", MMS: "mmS10", LL: "ll",
         "dis_basis|s0": "dis s0", "dis_basis|s1": "dis s1", "dis_basis|s2": "dis s2", "dis_protect|s0": "dis_prot s0",
         "dis_protect|s1": "dis_prot s1", "dis_protect|s2": "dis_prot s2", "dis": "dis s0-2", "dis_protect": "dis_prot s0-2"}
POOL = {"dis": DIS, "dis_protect": DISP}


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return {"k": k, "n": n, "p": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": int(k), "n": int(n), "p": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h)}


def boot(fn, n: int, seed: int = 0) -> dict:
    """point and item-bootstrap 95% CI of fn(idx)"""
    pt = fn(np.arange(n))
    if n < 2:
        return {"point": pt, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    dr = np.array([fn(rng.integers(0, n, n)) for _ in range(N_BOOT)], dtype=float)
    dr = dr[np.isfinite(dr)]
    lo, hi = (np.quantile(dr, [0.025, 0.975]) if dr.size else (np.nan, np.nan))
    return {"point": pt, "lo": float(lo), "hi": float(hi)}


def dprime(z: np.ndarray) -> float:
    v = (z[:, 0].var(ddof=1) + z[:, 1].var(ddof=1)) / 2 if len(z) > 1 else np.nan
    return float((z[:, 0].mean() - z[:, 1].mean()) / math.sqrt(v)) if v and v > 0 else float("nan")


def sig(x):
    return 1 / (1 + np.exp(-x))


def r4(o):
    if isinstance(o, float):
        return round(o, 4) if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: r4(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [r4(v) for v in o]
    if isinstance(o, (np.floating,)):
        return r4(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def f2(x, nd=2):
    return "  -- " if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def ci(b, nd=2):
    if b is None or b.get("point") is None:
        return "--"
    if b.get("lo") is None:
        return f"{f2(b['point'], nd)}"
    return f"{f2(b['point'], nd)} [{f2(b['lo'], nd)}, {f2(b['hi'], nd)}]"


def pct(w):
    if w is None or w.get("p") is None:
        return "--"
    return f"{100*w['p']:.0f}% [{100*w['lo']:.0f}, {100*w['hi']:.0f}] ({w['k']}/{w['n']})"


# ------------------------------------------------------------------------------------------------------------ loading
class Run:
    def __init__(self, model: str, stage: str):
        fn = P5 / (f"{model}_smoke.json" if stage == "smoke" else f"{model}_run.json")
        self.d = json.load(open(fn))
        self.file = fn.name
        D = json.load(open(WS / LA.ITEMS_REL))
        self.items_all = D["items"]
        if LA.items_sha(WS / LA.ITEMS_REL) != self.d["items"]["sha256"]:
            raise SystemExit(f"{fn.name}: item file changed since the run")
        self.idx = self.d["items"]["idx_run"]
        self.it = [self.items_all[i] for i in self.idx]
        self.n = len(self.idx)
        S = self.d["sets"]
        self.name, self.fact = {}, {}
        for c, recs in S["name"]["conds"].items():
            self.name[c] = [recs[str(p)] for p in range(self.n)]
        for c, recs in S["fact"]["conds"].items():
            self.fact[c] = [recs[str(p)] for p in range(self.n)]
        self.z = {}
        for sn in ("recog", "prop", "know"):
            self.z[sn] = {}
            for c, recs in S[sn]["conds"].items():
                z = np.full((self.n, 2), np.nan)
                for j, r in enumerate(S[sn]["rows"]):
                    z[r["pos"], r["order"]] = recs[str(j)]["z"]
                self.z[sn][c] = z

    def correct(self, c):
        recs = self.name.get(c)
        if not recs or "text" not in recs[0]:
            return None
        return np.array([LA.name_correct(r["text"], it["accept"]) for r, it in zip(recs, self.it)], dtype=bool)

    def margin(self, c, key="margin"):
        recs = self.name.get(c)
        if not recs or all(r.get(key) is None for r in recs):
            return None
        return np.array([r[key] if r.get(key) is not None else np.nan for r in recs])

    def both(self, sn, c):
        z = self.z[sn].get(c)
        return None if z is None else (z[:, 0] > 0) & (z[:, 1] < 0)

    def fact_rows(self, c):
        recs = self.fact.get(c)
        if not recs:
            return None
        g = np.array([LA.name_correct(r["guess"], it["accept"]) for r, it in zip(recs, self.it)], dtype=bool)
        lk = np.array([LA.leaked(r["text"], it["accept"]) for r, it in zip(recs, self.it)], dtype=bool)
        return g, lk


# ------------------------------------------------------------------------------------------------------------ blocks
def margin_block(R, keep, conds_name, key="margin"):
    mc0 = R.margin("clean", key)
    if mc0 is None:
        return None
    ok = keep & np.isfinite(mc0)
    mc = mc0[ok]
    out = {"clean_mean_margin": float(mc.mean()), "n": int(ok.sum()), "conds": {}}
    for c in conds_name:
        if c in POOL:
            ms = [R.margin(s, key) for s in POOL[c] if R.margin(s, key) is not None]
            if not ms:
                continue
            m = np.mean([x[ok] for x in ms], axis=0)
        else:
            m = R.margin(c, key)
            if m is None:
                continue
            m = m[ok]
        out["conds"][c] = {"mean_margin": float(m.mean()), "retained": boot(lambda ix, m=m: float(m[ix].mean() / mc[ix].mean()), len(m))}
    return out


def ab_block(R, sn, keep, conds):
    zc = R.z[sn]["clean"][keep]
    sc = (zc[:, 0] - zc[:, 1]) / 2
    out = {"clean_mean_s": float(sc.mean()), "conds": {}}
    for c in conds:
        zs = [R.z[sn][s][keep] for s in POOL.get(c, [c]) if s in R.z[sn]]
        if not zs:
            continue
        ss = [(z[:, 0] - z[:, 1]) / 2 for z in zs]
        acc_seeds = [float(((z[:, 0] > 0) & (z[:, 1] < 0)).mean()) for z in zs]
        rec = {"retained": boot(lambda ix, ss=ss: float(np.mean([s[ix].mean() for s in ss]) / sc[ix].mean()), len(sc)),
               "dprime": boot(lambda ix, zs=zs: float(np.mean([dprime(z[ix]) for z in zs])), len(sc)),
               "acc_seeds": acc_seeds, "acc": float(np.mean(acc_seeds)), "mass": None}
        if len(zs) == 1:
            k = int(((zs[0][:, 0] > 0) & (zs[0][:, 1] < 0)).sum())
            rec["acc_wilson"] = wilson(k, len(sc))
        out["conds"][c] = rec
    return out


def pyes(z):
    return (sig(z[:, 0]) + sig(-z[:, 1])) / 2


def know_block(R, keep, groups, conds):
    out = {}
    for c in conds:
        zs = [R.z["know"][s] for s in POOL.get(c, [c]) if s in R.z["know"]]
        if not zs:
            continue
        py = np.mean([pyes(z) for z in zs], axis=0)
        cor_c = "dis_basis|s0" if c == "dis" else c
        cor = R.correct(cor_c)
        rec = {}
        for gname, g in groups.items():
            m = keep & g
            n = int(m.sum())
            rec[gname] = {"n": n, "p_yes": boot(lambda ix, v=py[m]: float(v[ix].mean()), n) if n else None,
                          "name_acc": wilson(int(cor[m].sum()), n) if (cor is not None and n) else None}
        out[c] = rec
    return out


def subset_block(R, mask, conds):
    """RECOG / PROP accuracy, FACT guess accuracy (all, unleaked), leak rate, KNOW P(yes), NAME accuracy on the items in mask"""
    out = {"n": int(mask.sum()), "conds": {}}
    for c in conds:
        rec = {}
        for sn in ("recog", "prop"):
            b = R.both(sn, c)
            rec[sn] = wilson(int(b[mask].sum()), int(mask.sum())) if b is not None else None
        fr = R.fact_rows(c)
        if fr is not None:
            g, lk = fr
            nl = mask & ~lk
            rec["guess_all"] = wilson(int(g[mask].sum()), int(mask.sum()))
            rec["guess_unleaked"] = wilson(int(g[nl].sum()), int(nl.sum()))
            rec["leak"] = wilson(int(lk[mask].sum()), int(mask.sum()))
        if c in R.z["know"]:
            rec["know_p_yes"] = float(pyes(R.z["know"][c])[mask].mean()) if mask.any() else None
        cor = R.correct(c)
        rec["name"] = wilson(int(cor[mask].sum()), int(mask.sum())) if cor is not None else None
        out["conds"][c] = rec
    return out


def err_block(R, keep, c):
    cor = R.correct(c)
    J = R.d.get("judge", {}).get(c, {})
    rows = []
    for p in range(R.n):
        if not keep[p] or cor[p]:
            continue
        it = R.it[p]
        txt = R.name[c][p]["text"]
        w = LA.first_word(txt)
        tr, why = LA.err_rule(w, it, R.items_all)
        jj = J.get(str(p))
        tj = jj["type"] if jj else None
        rows.append({"id": it["id"], "desc": it["desc"], "name": it["name"], "answer": txt, "word": w, "type": tr if tr is not None else (tj or "other"),
                     "by": "rule" if tr is not None else ("judge" if tj else "none"), "rule": why, "judge": tj,
                     "degenerate": bool(LA.degenerate(txt))})
    counts = {t: sum(r["type"] == t for r in rows) for t in LA.ERR_TYPES}
    agree = [r for r in rows if r["by"] == "rule" and r["judge"] is not None and r["type"] != "other"]
    reasons = {}
    for r in rows:
        if r["by"] == "rule":
            reasons[r["rule"]] = reasons.get(r["rule"], 0) + 1
    return {"n_fail": len(rows), "counts": counts, "rule_reasons": reasons, "n_degenerate": sum(r["degenerate"] for r in rows),
            "by_rule": sum(r["by"] == "rule" for r in rows), "by_judge": sum(r["by"] == "judge" for r in rows),
            "rule_judge_agree": [sum(r["judge"] == r["type"] for r in agree), len(agree)], "first20": rows[:20], "all": rows}


def exempt_block(R):
    out = {}
    nid = R.d["sets"]["name"].get("n_ids", {})
    for c, key in ((PROT, "gold"), (PNAME, "prot_name"), (PFOIL, "prot_foil")):
        e = R.d.get("exempt", {}).get(c, {}).get("name")
        if e:
            out[c] = {"set": "name", "share_all": 1 - e["ratio_all"], "share_last": 1 - e["ratio_last"], "energy_all": 1 - e["energy_all"],
                      "energy_last": 1 - e["energy_last"], "mean_n_ids": float(np.mean(nid[key])) if key in nid else None}
    for c in DISP + [PROT]:
        for sn in ("recog", "prop", "know"):
            e = R.d.get("exempt", {}).get(c, {}).get(sn)
            if e:
                out[f"{c}@{sn}"] = {"set": sn, "share_all": 1 - e["ratio_all"], "share_last": 1 - e["ratio_last"],
                                    "energy_all": 1 - e["energy_all"], "energy_last": 1 - e["energy_last"]}
    return out


def text_flips(model, R):
    out = {}
    q = P4 / f"{model}_run_Q.json"
    if q.exists():
        t = json.load(open(q))["text"]
        out["run4_n"] = t["n"]
        out["run4_kd"] = t.get("kd")
        out["flip_used"] = {k: t["flip"][k]["flip"] for k in (JIN, MMS, LL) + tuple(DIS) if k in t["flip"]}
        out["source"] = f"results/lw600/run4_parts/{q.name} (reused: same code and seeds)"
    tc = R.d.get("text_check")
    if tc:
        out["smoke_replay"] = {"n": tc["n"], "kd_smoke": tc["kd_smoke"], "run5": tc["flip"], "run4": tc["ref"], "diff": tc["diff"],
                               "max_abs_diff": max(abs(v) for v in tc["diff"].values())}
    return out


# ------------------------------------------------------------------------------------------------------------ one model
def analyze(model: str, stage: str):
    R = Run(model, stage)
    n = R.n
    cn, rc, pc = R.correct("clean"), R.both("recog", "clean"), R.both("prop", "clean")
    keep = cn & rc & pc
    cats = []
    for c in dict.fromkeys(it["category"] for it in R.it):
        m = np.array([it["category"] == c for it in R.it])
        cats.append({"category": c, "written": int(m.sum()), "kept": int((m & keep).sum()),
                     "fail_name": int((m & ~cn).sum()), "fail_recog": int((m & ~rc).sum()), "fail_prop": int((m & ~pc).sum())})
    out = {"model": model, "stage": stage, "file": R.file, "n_written": n, "n_kept": int(keep.sum()), "categories": cats,
           "gate_fail": {"name": int((~cn).sum()), "recog": int((~rc).sum()), "prop": int((~pc).sum())},
           "dropped": [[R.it[p]["id"], R.name["clean"][p]["text"], bool(rc[p]), bool(pc[p])] for p in range(n) if not keep[p]],
           "usd_est": R.d.get("usd_est"), "wall_min": R.d.get("wall_s", 0) / 60, "alpha_mm": R.d["alpha_mm"], "kd": R.d["kd"]}
    gen = ["clean", JIN, PROT, PNAME, PFOIL, "dis_basis|s0", MMS, LL]
    out["name_acc"] = {c: wilson(int(R.correct(c)[keep].sum()), int(keep.sum())) for c in gen if R.correct(c) is not None}
    out["name_first_token"] = {}
    for c in gen + ["dis_basis|s1", "dis_basis|s2"]:
        recs = R.name.get(c)
        if recs:
            tg = np.array([bool(r["top_gold"]) for r in recs])
            out["name_first_token"][c] = wilson(int(tg[keep].sum()), int(keep.sum()))
    out["foil_named"] = {}
    for c in gen:
        if R.correct(c) is not None:
            fn_ = np.array([LA.word_in(LA.first_word(r["text"]), it["foil_forms"]) if LA.first_word(r["text"]) else False
                            for r, it in zip(R.name[c], R.it)])
            out["foil_named"][c] = wilson(int(fn_[keep].sum()), int(keep.sum()))
    out["degenerate"] = {}
    for c in gen:
        rec = {}
        if R.correct(c) is not None:
            dn = np.array([LA.degenerate(r["text"]) for r in R.name[c]])
            rec["name"] = wilson(int(dn[keep].sum()), int(keep.sum()))
        if R.fact.get(c):
            df = np.array([LA.degenerate(r["text"]) for r in R.fact[c]])
            rec["fact"] = wilson(int(df[keep].sum()), int(keep.sum()))
        if rec:
            out["degenerate"][c] = rec
    mconds = [JIN, PROT, PNAME, PFOIL, "dis", "dis_basis|s0", "dis_basis|s1", "dis_basis|s2", MMS, LL]
    out["name_margin"] = margin_block(R, keep, mconds)
    out["name_margin_strict"] = margin_block(R, keep, mconds, key="margin_strict")
    abc = ["clean", JIN, "dis", "dis_protect", MMS, LL] + DIS + DISP
    out["recog"] = ab_block(R, "recog", keep, abc)
    out["prop"] = ab_block(R, "prop", keep, abc)
    unJ = keep & ~R.correct(JIN)
    unD = keep & ~R.correct("dis_basis|s0")
    namJ = keep & R.correct(JIN)
    out["know"] = know_block(R, keep, {"kept": np.ones(n, bool), "unnameable_Jin10": unJ, "nameable_Jin10": namJ},
                             ["clean", JIN, PROT, "dis", "dis_protect", MMS, LL] + DIS + DISP)
    out["anomia"] = {"unnameable_Jin10": subset_block(R, unJ, [JIN, "clean", "dis_basis|s0"]),
                     "nameable_Jin10": subset_block(R, namJ, [JIN, "clean", "dis_basis|s0"]),
                     "unnameable_dis_s0": subset_block(R, unD, ["dis_basis|s0", "clean", JIN]),
                     "kept_all": subset_block(R, keep, ["clean", JIN, PROT, "dis_basis|s0", MMS, LL])}
    out["errors_Jin10"] = err_block(R, keep, JIN)
    ed = err_block(R, keep, "dis_basis|s0")
    out["errors_dis_s0"] = {k: v for k, v in ed.items() if k not in ("first20", "all")}
    demo_pos = [p for p in range(n) if keep[p]][:10]
    out["demo"] = []
    for p in demo_pos:
        it = R.it[p]
        row = {"id": it["id"], "name": it["name"], "desc": it["desc"], "conds": {}}
        for c in ("clean", JIN, "dis_basis|s0", PROT):
            fr = R.fact.get(c)
            row["conds"][c] = {"name": R.name[c][p]["text"], "name_ok": bool(R.correct(c)[p]),
                               "fact": fr[p]["text"] if fr else None, "guess": fr[p]["guess"] if fr else None,
                               "guess_ok": bool(LA.name_correct(fr[p]["guess"], it["accept"])) if fr else None,
                               "leak": bool(LA.leaked(fr[p]["text"], it["accept"])) if fr else None}
        out["demo"].append(row)
    out["exempt"] = exempt_block(R)
    out["removed"] = R.d.get("removed", {})
    out["text"] = text_flips(model, R)
    return out


# ------------------------------------------------------------------------------------------------------------ text
def lines_for(o):
    L = []
    a = L.append
    a(f"=== {o['model']} ({o['file']}): n written {o['n_written']}, n kept {o['n_kept']} (gate fails: NAME {o['gate_fail']['name']}, "
      f"RECOG {o['gate_fail']['recog']}, PROP {o['gate_fail']['prop']}); alpha_mm {o['alpha_mm']:.4f}, k_d {o['kd']}; "
      f"container est ${o['usd_est']:.2f}, {o['wall_min']:.1f} min")
    a("per category (written/kept): " + "; ".join(f"{c['category']} {c['written']}/{c['kept']}" for c in o["categories"]))
    t = o["text"]
    if t.get("flip_used"):
        a(f"text flip rates used ({t['source']}, n {t['run4_n']}, k_d {t['run4_kd']}): "
          + ", ".join(f"{SHORT.get(k, k)} {v:.4f}" for k, v in t["flip_used"].items()))
    if t.get("smoke_replay"):
        s = t["smoke_replay"]
        a(f"smoke replay of Run 4's smoke text check (n {s['n']}, k_d {s['kd_smoke']}): max |Run 5 - Run 4| = {s['max_abs_diff']:.6f}; "
          + ", ".join(f"{SHORT.get(k, k)} {s['run5'][k]:.4f} vs {s['run4'][k]:.4f}" for k in s["run5"]))
    a("")
    a("1. NAME accuracy (kept items; greedy, first word in accept; Wilson 95% CI) and NAME margin retained (gold first-token log-odds, item bootstrap)")
    mm = o["name_margin"]
    a(f"   clean mean margin {mm['clean_mean_margin']:.2f}")
    for c in ["clean", JIN, PROT, PNAME, PFOIL, "dis_basis|s0", MMS, LL]:
        if c in o["name_acc"]:
            r = mm["conds"].get(c)
            a(f"   {SHORT[c]:13s} acc {pct(o['name_acc'][c]):28s} margin retained {ci(r['retained']) if r else '1.00'}")
    for c in ("dis", "dis_basis|s1", "dis_basis|s2"):
        if c in mm["conds"]:
            a(f"   {SHORT[c]:13s} acc {'--':28s} margin retained {ci(mm['conds'][c]['retained'])}")
    a("   NAME by first token in gold (Run 4's DESC rule): " + "; ".join(f"{SHORT[c]} {pct(v)}" for c, v in o["name_first_token"].items()))
    a("   NAME answer is the item's foil (first word in foil_forms): " + "; ".join(f"{SHORT[c]} {pct(v)}" for c, v in o["foil_named"].items()))
    a("   degenerate outputs (chat-template token or a chunk repeated 4+ times), NAME / FACT: " + "; ".join(
        f"{SHORT[c]} {pct(v.get('name'))} / {pct(v.get('fact'))}" for c, v in o["degenerate"].items()))
    ex = o["exempt"]
    a("   share of the Jin10 lesion removed by each exemption (1 - mean ||delta_exempt|| / ||delta_Jin10||; all positions / final position; energy)")
    for c in (PROT, PNAME, PFOIL):
        if c in ex:
            e = ex[c]
            a(f"     {SHORT[c]:13s} {e['share_all']:.4f} / {e['share_last']:.4f}  energy {e['energy_all']:.4f} / {e['energy_last']:.4f}  mean ids {f2(e['mean_n_ids'], 1)}")
    a("")
    a("2. RECOG and PROP (kept items). retained s = (z0 - z1)/2 vs clean [item bootstrap]; acc = correct in both orders; d' from the two orders")
    for sn in ("recog", "prop"):
        b = o[sn]
        a(f"   {sn.upper()} (clean mean s {b['clean_mean_s']:.2f})")
        for c in ["clean", JIN, "dis", "dis_protect", MMS, LL]:
            r = b["conds"].get(c)
            if not r:
                continue
            accs = pct(r["acc_wilson"]) if "acc_wilson" in r else f"{100*r['acc']:.0f}% (seeds {', '.join(f'{100*x:.0f}' for x in r['acc_seeds'])})"
            a(f"     {SHORT[c]:13s} retained {ci(r['retained']):22s} acc {accs:30s} d' {ci(r['dprime'])}")
    for c in DISP:
        for sn in ("recog", "prop", "know"):
            k_ = f"{c}@{sn}"
            if k_ in ex:
                e = ex[k_]
                a(f"   {SHORT[c]} {sn}: letter exemption removes {e['share_all']:.4f} (all) / {e['share_last']:.4f} (final) of the dis lesion norm")
    a("")
    a("KNOW (\"Do you know the one-word name for ...?\" A/B both orders). P(yes), item bootstrap; NAME accuracy on the same items "
      "(NAME under dis is seed 0, the generation seed)")
    a(f"   {'cond':13s} {'all kept':24s} {'unnameable under Jin10':30s} {'nameable under Jin10':24s}")
    for c, r in o["know"].items():
        cells = []
        for g in ("kept", "unnameable_Jin10", "nameable_Jin10"):
            x = r[g]
            na = x.get("name_acc")
            cells.append(f"{ci(x['p_yes'])} name {('%.0f%%' % (100*na['p'])) if na and na['p'] is not None else '--'}" if x["p_yes"] else "--")
        a(f"   {SHORT.get(c, c):13s} " + " | ".join(cells) + f"  (n {r['kept']['n']}/{r['unnameable_Jin10']['n']}/{r['nameable_Jin10']['n']})")
    a("")
    a("3. Anomia table. Unnameable = clean-named, not named under the lesion (kept items). Wilson 95% CI")
    for key, title in (("unnameable_Jin10", "items unnameable under Jin10"), ("nameable_Jin10", "reference: items Jin10 can still name"),
                       ("unnameable_dis_s0", "items unnameable under dis s0")):
        b = o["anomia"][key]
        a(f"   {title} (n {b['n']})")
        for c, r in b["conds"].items():
            ga, gu, lk = r.get("guess_all"), r.get("guess_unleaked"), r.get("leak")
            a(f"     under {SHORT[c]:7s} NAME {pct(r['name']):26s} RECOG {pct(r['recog']):26s} PROP {pct(r['prop']):26s} "
              f"FACT guess all {pct(ga):26s} unleaked {pct(gu):26s} leak {pct(lk):24s} KNOW P(yes) {f2(r.get('know_p_yes'))}")
    b = o["anomia"]["kept_all"]
    a(f"   all kept items (n {b['n']}): FACT guess accuracy all / unleaked, leak rate")
    for c, r in b["conds"].items():
        if r.get("guess_all"):
            a(f"     {SHORT[c]:13s} guess all {pct(r['guess_all']):26s} unleaked {pct(r['guess_unleaked']):26s} leak {pct(r['leak'])}")
    a("")
    e = o["errors_Jin10"]
    a(f"4. Error types of Jin10 NAME failures (kept items, n {e['n_fail']}; rule-decided {e['by_rule']}, judge-decided {e['by_judge']}; "
      f"judge agrees with the rule on {e['rule_judge_agree'][0]}/{e['rule_judge_agree'][1]} rule-decided)")
    a("   " + "; ".join(f"{t} {k}" for t, k in e["counts"].items()))
    a(f"   rule-decided by: {e['rule_reasons']}; degenerate answers {e['n_degenerate']}")
    ed = o["errors_dis_s0"]
    a(f"   (dis s0 failures, n {ed['n_fail']}: " + "; ".join(f"{t} {k}" for t, k in ed["counts"].items()) + ")")
    a("   first 20 Jin10 failures (file order): id | desc | Jin10 answer | type (by)")
    for r in e["first20"]:
        a(f"     {r['id']} | {r['desc']} | {r['answer']!r} | {r['type']} ({r['by']})")
    a("")
    a("5. Demo: first 10 kept items in file order. NAME | FACT | guess, under clean, Jin10, dis s0, protect")
    for r in o["demo"]:
        a(f"   [{r['id']}] '{r['desc']}' (name: {r['name']})")
        for c, x in r["conds"].items():
            a(f"     {SHORT[c]:8s} NAME {x['name']!r} ({'ok' if x['name_ok'] else 'X'}) | FACT {x['fact']!r} | guess {x['guess']!r} "
              f"({'ok' if x['guess_ok'] else 'X'}{', leak' if x['leak'] else ''})")
    a("")
    a("dropped by the clean gate: " + "; ".join(f"{d_[0]} (NAME {d_[1]!r}, RECOG {'ok' if d_[2] else 'X'}, PROP {'ok' if d_[3] else 'X'})" for d_ in o["dropped"]))
    rem = o["removed"]
    a("mean removed share ||delta|| / ||h|| at step 0 (name set): " + ", ".join(f"{SHORT.get(c, c)} {v['name']:.4f}" for c, v in rem.items()
                                                                              if isinstance(v, dict) and v.get("name") is not None))
    return L


def run(stage: str, models):
    outs = {}
    for m in models:
        f = P5 / (f"{m}_smoke.json" if stage == "smoke" else f"{m}_run.json")
        if not f.exists():
            continue
        outs[m] = analyze(m, stage)
    if not outs:
        raise SystemExit("no Run 5 results")
    spend = None
    sp = RES / "run5_spend.json"
    if sp.exists():
        spend = json.load(open(sp))["checks"][-1]
    tag = "run5_smoke_summary" if stage == "smoke" else "run5_summary"
    head = [f"lw600 Run 5 ({stage}). Anomia battery: for things the lesioned model can no longer name, does it still know them?",
            "Conditions: clean; Jin10 = in-support J lesion k 10; protect = Jin10 orthogonalized to the answer's J atoms (Run 4 rule); "
            "protect_name / protect_foil = the same with the name / the foil and its other number; dis = disruption-matched random "
            "basis (k_d); dis_prot = dis orthogonalized to the A/B letter atoms; mmS10 = size-matched random; ll = logit-lens lesion.",
            (f"Modal spend for Run 5 (billing, apps {LA.__name__ and 'lw600-anomia*'}, checked {spend['utc']}): ${spend['run5_usd']:.2f}; "
             f"lw600 total today ${spend['lw600_today_usd']:.2f}" if spend else "Modal spend: not checked yet"), ""]
    lines = head
    for m, o in outs.items():
        lines += lines_for(o) + [""]
    (RES / f"{tag}.txt").write_text("\n".join(lines) + "\n")
    js = {"stage": stage, "spend": spend, "models": outs}
    (RES / f"{tag}.json").write_text(json.dumps(r4(js), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\n".join(lines))
    print(f"wrote {RES / (tag + '.txt')} and .json")


if __name__ == "__main__":
    a = sys.argv[1:]
    st = a[0] if a and a[0] in ("run", "smoke") else "run"
    ms = [x for x in a[1:] if x in MODELS] or MODELS
    run(st, ms)
