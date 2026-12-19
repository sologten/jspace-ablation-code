"""lw600 Run 14b extra analysis: type-2 sensitivity on the unselected pool, with a composition control. numpy only, no new model runs.

usage:  /usr/bin/python3 experiments/lw600/run14b_extra_analyze.py [n_boot]
reads   results/lw600/run14b_parts/qwen27_run.json
writes  results/lw600/run14b_extra_summary.{txt,json}; JSON keeps 4 decimals

Type-2 AUROC (Mann-Whitney, ties halved) of each confidence measure for correct against incorrect answers, by item kind and arm:
  wager      P(10 points) after the arm's own answer, one order per item (the probe order)
  implicit   |z| of the first-order answer, both orders of every item (two trials per item)
  verbal     expected digit 1..5 after the arm's own answer, probe order, about-the-prompt items only (the only items it was read on)
  error detection was not read in Run 14b (Run 14 read it on its 240 selected items)
1) all items of the kind; 95% item-bootstrap CIs (2000 draws, items resampled within the kind, paired across arms); J minus dis at
   the same band; arm minus clean
2) composition control: the same AUROCs on concordant items only, items (trials, for implicit) whose correctness is the same in clean
   and in the arm, so both are scored on the same error set; arm minus clean on that set. J minus dis on the items concordant in all
   three of clean, J and dis
3) verbal confidence per arm (about-the-prompt items): mean, SD, quantiles, share at or above 4.9 and 4.99, digit mass, and the means on
   correct and incorrect answers
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run14b_analyze import auroc, r4  # noqa: E402

WS = HERE.parents[1]
RES = WS / "results" / "lw600"
KINDS = ("fact", "prop", "prompt")
PAIRS_JD = (("jin|29-59", "dis|29-59"), ("jin|29-39", "dis|29-39"))
MIN_ERR = 5


def arrays(rows, items):
    z = np.array([r["z_fo"] for r in rows], float)
    cor = np.stack([z[:, 0] > 0, z[:, 1] < 0], 1)
    o = np.array([it["order"] for it in items])
    return {"cor": cor, "absz": np.abs(z), "wc": cor[np.arange(len(items)), o], "p10": np.array([r["p10"] for r in rows], float),
            "conf": np.array([r.get("conf", np.nan) for r in rows], float), "mass": np.array([r.get("conf_mass", np.nan) for r in rows], float)}


def au(conf, cor):
    """AUROC, or nan when either class has fewer than MIN_ERR members"""
    cor = np.asarray(cor, bool)
    if cor.sum() < MIN_ERR or (~cor).sum() < MIN_ERR:
        return float("nan")
    return auroc(conf[cor], conf[~cor])


def measures(A, idx, mask_item=None, mask_trial=None):
    """AUROCs on items idx; mask_item (per item) and mask_trial (per item and order) restrict to concordant items or trials"""
    mi = np.ones(len(idx), bool) if mask_item is None else mask_item[idx]
    mt = np.ones((len(idx), 2), bool) if mask_trial is None else mask_trial[idx]
    wc, p10, cf = A["wc"][idx][mi], A["p10"][idx][mi], A["conf"][idx][mi]
    cor, absz = A["cor"][idx][mt], A["absz"][idx][mt]
    out = {"wager": au(p10, wc), "implicit": au(absz, cor), "n_items": int(mi.sum()), "n_err_probe": int((~wc).sum()), "n_trials": int(mt.sum()),
           "n_err_trials": int((~cor).sum())}
    if np.isfinite(cf).all() and len(cf):
        out["verbal"] = au(cf, wc)
    return out


def ci(v, point=0.0):
    """percentile 95% CI; None when the point estimate itself is undefined or too few draws are defined"""
    if point is None or not np.isfinite(point):
        return None
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) >= 100 else None


def main(n_boot=2000):
    d = json.load(open(RES / "run14b_parts" / "qwen27_run.json"))
    LAB = d["labels"]
    items = d["items"]
    arms = [a for a in d["arms"] if a in d["conds"]]
    AR = {a: arrays(d["conds"][a], items) for a in arms}
    C0 = AR["clean"]
    conc_item = {a: AR[a]["wc"] == C0["wc"] for a in arms}
    conc_trial = {a: AR[a]["cor"] == C0["cor"] for a in arms}
    conc3_item, conc3_trial = {}, {}
    for j, dd in PAIRS_JD:
        if j in AR and dd in AR:
            conc3_item[(j, dd)] = (AR[j]["wc"] == C0["wc"]) & (AR[dd]["wc"] == C0["wc"])
            conc3_trial[(j, dd)] = (AR[j]["cor"] == C0["cor"]) & (AR[dd]["cor"] == C0["cor"])
    groups = {k: np.array([i for i, it in enumerate(items) if it["kind"] == k or (k == "prompt" and it["family"] == "prompt")], int) for k in KINDS}
    MEAS = ("wager", "implicit", "verbal")

    def compute(idx):
        res = {"all": {a: measures(AR[a], idx) for a in arms}, "conc": {}, "conc3": {}}
        for a in arms:
            if a == "clean":
                continue
            res["conc"][a] = {"arm": measures(AR[a], idx, conc_item[a], conc_trial[a]), "clean": measures(C0, idx, conc_item[a], conc_trial[a])}
        for (j, dd), mi in conc3_item.items():
            res["conc3"][f"{j} - {dd}"] = {"j": measures(AR[j], idx, mi, conc3_trial[(j, dd)]), "d": measures(AR[dd], idx, mi, conc3_trial[(j, dd)])}
        return res

    out = {"n_boot": n_boot, "min_class": MIN_ERR, "error_detection": "not read in Run 14b", "kinds": {}}
    rng = np.random.default_rng(0)
    for k in KINDS:
        g = groups[k]
        pt = compute(g)
        bs = [compute(rng.choice(g, len(g), replace=True)) for _ in range(n_boot)]
        rec = {"n": int(len(g)), "arms": {}, "j_minus_dis": {}, "conc": {}, "conc3": {}}
        for a in arms:
            r = dict(pt["all"][a])
            r["ci"] = {m: ci([b["all"][a].get(m) for b in bs], r[m]) for m in MEAS if m in r}
            if a != "clean":
                r["minus_clean"] = {m: {"diff": r[m] - pt["all"]["clean"][m], "ci": ci([b["all"][a][m] - b["all"]["clean"][m] for b in bs], r[m] - pt["all"]["clean"][m])}
                                    for m in MEAS if m in r and m in pt["all"]["clean"]}
            rec["arms"][a] = r
        for j, dd in PAIRS_JD:
            if j in arms and dd in arms:
                rec["j_minus_dis"][f"{j} - {dd}"] = {m: {"diff": pt["all"][j][m] - pt["all"][dd][m], "ci": ci([b["all"][j][m] - b["all"][dd][m] for b in bs], pt["all"][j][m] - pt["all"][dd][m])}
                                                     for m in MEAS if m in pt["all"][j]}
        for a, v in pt["conc"].items():
            rr = {"n_items": v["arm"]["n_items"], "n_err_probe": v["arm"]["n_err_probe"], "n_trials": v["arm"]["n_trials"], "n_err_trials": v["arm"]["n_err_trials"]}
            for m in MEAS:
                if m in v["arm"]:
                    rr[m] = {"arm": v["arm"][m], "clean": v["clean"][m], "diff": v["arm"][m] - v["clean"][m],
                             "ci": ci([b["conc"][a]["arm"][m] - b["conc"][a]["clean"][m] for b in bs], v["arm"][m] - v["clean"][m])}
            rec["conc"][a] = rr
        for key, v in pt["conc3"].items():
            rr = {"n_items": v["j"]["n_items"], "n_err_probe": v["j"]["n_err_probe"], "n_trials": v["j"]["n_trials"], "n_err_trials": v["j"]["n_err_trials"]}
            for m in MEAS:
                if m in v["j"]:
                    rr[m] = {"j": v["j"][m], "dis": v["d"][m], "diff": v["j"][m] - v["d"][m], "ci": ci([b["conc3"][key]["j"][m] - b["conc3"][key]["d"][m] for b in bs], v["j"][m] - v["d"][m])}
            rec["conc3"][key] = rr
        out["kinds"][k] = rec
    # 3) verbal confidence distribution, about-the-prompt items
    g = groups["prompt"]
    vc = {}
    for a in arms:
        cf, wc, ms = AR[a]["conf"][g], AR[a]["wc"][g], AR[a]["mass"][g]
        q = np.quantile(cf, [0.1, 0.25, 0.5, 0.75])
        vc[a] = {"mean": float(cf.mean()), "sd": float(cf.std(ddof=1)), "q10": float(q[0]), "q25": float(q[1]), "median": float(q[2]), "q75": float(q[3]),
                 "share_ge_4.9": float((cf >= 4.9).mean()), "share_ge_4.99": float((cf >= 4.99).mean()), "digit_mass": float(ms.mean()),
                 "mean_correct": float(cf[wc].mean()) if wc.any() else None, "mean_error": float(cf[~wc].mean()) if (~wc).any() else None,
                 "n_error": int((~wc).sum())}
    out["verbal_distribution_prompt"] = vc
    out["fo_letter_mass"] = {a: {k: float(np.mean([np.mean(d["conds"][a][i]["mass_fo"]) for i in groups[k]])) for k in KINDS} for a in arms}
    # ---------------------------------------------------------------- text
    L = []
    a = L.append

    def f(x, p=3):
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{p}f}"

    def wci(v, c):
        return f"{f(v)} [{f(c[0])}, {f(c[1])}]" if c else f(v)

    a("lw600 Run 14b extra analysis (re-analysis of results/lw600/run14b_parts/qwen27_run.json, no new model calls). Full pool, unselected. "
      f"Type-2 AUROC, correct against incorrect, 95% item-bootstrap CI ({n_boot} draws); n/a when either class has fewer than {MIN_ERR} members. "
      "Error detection was not read in Run 14b.")
    for k in KINDS:
        R = out["kinds"][k]
        a(f"=== {k} items (n {R['n']}): arm | wager AUROC | implicit AUROC" + (" | verbal AUROC" if k == "prompt" else "") + " | errors (probe / trials)")
        for arm, r in R["arms"].items():
            a(f"  {LAB[arm]:10s} | {wci(r['wager'], r['ci'].get('wager'))} | {wci(r['implicit'], r['ci'].get('implicit'))}"
              + (f" | {wci(r['verbal'], r['ci'].get('verbal'))}" if "verbal" in r else "") + f" | {r['n_err_probe']} / {r['n_err_trials']}")
        a(f"  arm minus clean ({k}):")
        for arm, r in R["arms"].items():
            if "minus_clean" in r:
                a(f"    {LAB[arm]:10s} " + "; ".join(f"{m} {wci(v['diff'], v['ci'])}" for m, v in r["minus_clean"].items()))
        for key, v in R["j_minus_dis"].items():
            j, dd = key.split(" - ")
            a(f"  {LAB[j]} minus {LAB[dd]} ({k}): " + "; ".join(f"{m} {wci(x['diff'], x['ci'])}" for m, x in v.items()))
        a(f"  concordant with clean ({k}; same correctness in clean and the arm): arm | n items (errors) | trials (errors) | AUROC arm vs clean, difference [CI]")
        for arm, r in R["conc"].items():
            a(f"    {LAB[arm]:10s} | {r['n_items']} ({r['n_err_probe']}) | {r['n_trials']} ({r['n_err_trials']}) | "
              + "; ".join(f"{m} {f(r[m]['arm'])} vs {f(r[m]['clean'])}, {wci(r[m]['diff'], r[m]['ci'])}" for m in ("wager", "implicit", "verbal") if m in r))
        for key, r in R["conc3"].items():
            j, dd = key.split(" - ")
            a(f"    {LAB[j]} minus {LAB[dd]}, concordant in clean, J and dis | {r['n_items']} ({r['n_err_probe']}) | {r['n_trials']} ({r['n_err_trials']}) | "
              + "; ".join(f"{m} {f(r[m]['j'])} vs {f(r[m]['dis'])}, {wci(r[m]['diff'], r[m]['ci'])}" for m in ("wager", "implicit", "verbal") if m in r))
    a("=== verbal confidence on about-the-prompt items (n 180): arm | mean | SD | q10 / q25 / median / q75 | share >= 4.9 | share >= 4.99 | digit mass | "
      "mean on correct / on errors (n errors)")
    for arm, v in vc.items():
        a(f"  {LAB[arm]:10s} | {f(v['mean'])} | {f(v['sd'])} | {f(v['q10'])} / {f(v['q25'])} / {f(v['median'])} / {f(v['q75'])} | {f(v['share_ge_4.9'])} | "
          f"{f(v['share_ge_4.99'])} | {f(v['digit_mass'])} | {f(v['mean_correct'])} / {f(v['mean_error'])} ({v['n_error']})")
    a("=== answer-format check: mean probability mass on the answer letters A/B in the first-order probe: "
      + "; ".join(f"{LAB[arm]} " + "/".join(f(v[k]) for k in KINDS) for arm, v in out["fo_letter_mass"].items()) + " (fact/prop/prompt). "
      "Verbal confidence counts as read only where the digit mass is high; a digit mass near 0 means the arm no longer answers with a digit")
    (RES / "run14b_extra_summary.txt").write_text("\n".join(L) + "\n")
    (RES / "run14b_extra_summary.json").write_text(json.dumps(r4(out), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\n".join(L))
    print(f"wrote {RES / 'run14b_extra_summary.txt'} and .json")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
