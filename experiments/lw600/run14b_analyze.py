"""lw600 Run 14b analysis (experiments/lw600/run14b_meta.py). numpy only.

usage:  /usr/bin/python3 experiments/lw600/run14b_analyze.py [run|smoke] [n_boot]
reads   results/lw600/run14b_parts/qwen27_<stage>.json; results/lw600/run14_parts/qwen27_run.json (Run 14's 240 kept items)
writes  results/lw600/run14b_summary.{txt,json} (run14b_smoke_summary.* for the smoke); JSON keeps 4 decimals

Item kinds: fact (memory two-fact comparisons), prop (memory, Run 5's battery: property and hard-foil recognition), prompt (about the
prompt: word counts, string lengths, odd counts); memory = fact + prop. Scopes: the full pool, and Run 14's 240 items.
Per arm: accuracy over both orders (an item scores 0, 0.5 or 1), mean margin toward the correct letter (z0 - z1) / 2, implicit type-2
AUROC (|z| of each order's answer, correct against incorrect, both orders), wager P(10 points) and its type-2 AUROC (one order per item,
after the arm's own answer), verbal confidence and its AUROC (about-the-prompt items). Item bootstrap (percentile 95%), paired across
arms: every arm minus clean, J minus dis at the same band, J_full_rs minus J_full. Hits: share of answer-position band layers whose
removed atoms include a token of the correct or the wrong option (memory items, jin and rs arms).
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
KINDS = {"fact": lambda it: it["kind"] == "fact", "prop": lambda it: it["kind"] == "prop", "memory": lambda it: it["family"] == "memory",
         "prompt": lambda it: it["family"] == "prompt", "all": lambda it: True}


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    u, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    ranks = (start + (cnt - 1) / 2 + 1)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def arm_arrays(rows, items):
    z = np.array([r["z_fo"] for r in rows], float)
    cor = np.stack([z[:, 0] > 0, z[:, 1] < 0], 1)
    o = np.array([it["order"] for it in items])
    wc = cor[np.arange(len(items)), o]
    conf = np.array([r.get("conf", np.nan) for r in rows], float)
    return {"acc": cor.mean(1), "margin": (z[:, 0] - z[:, 1]) / 2, "absz": np.abs(z), "cor": cor, "p10": np.array([r["p10"] for r in rows], float),
            "wcor": wc, "conf": conf}


def metrics(A, idx):
    """A: arm arrays; idx: item indices (with repeats)"""
    if len(idx) == 0:
        return {}
    cor, absz = A["cor"][idx].reshape(-1), A["absz"][idx].reshape(-1)
    wc, p10 = A["wcor"][idx], A["p10"][idx]
    out = {"acc": float(A["acc"][idx].mean()), "margin": float(A["margin"][idx].mean()), "auroc_implicit": auroc(absz[cor], absz[~cor]),
           "p10": float(p10.mean()), "auroc_wager": auroc(p10[wc], p10[~wc])}
    cf = A["conf"][idx]
    if np.isfinite(cf).all():
        out["conf"] = float(cf.mean())
        out["auroc_conf"] = auroc(cf[wc], cf[~wc])
    return out


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) >= 20 else None


def analyze(d, items, sel_items, n_boot, seed=0):
    arms = [a for a in d["arms"] if a in d["conds"]]
    AR = {a: arm_arrays(d["conds"][a], items) for a in arms}
    groups = {k: np.array([i for i in sel_items if f(items[i])], int) for k, f in KINDS.items()}
    pairs = [(a, "clean") for a in arms if a != "clean"]
    for j, dd in (("jin|29-59", "dis|29-59"), ("jin|29-39", "dis|29-39"), ("rs|29-59", "jin|29-59"), ("mms|29-59", "jin|29-59")):
        if j in arms and dd in arms:
            pairs.append((j, dd))
    out = {"n": {k: int(len(v)) for k, v in groups.items()}, "arms": {}, "pairs": {}}
    pt = {k: {a: metrics(AR[a], g) for a in arms} for k, g in groups.items()}
    rng = np.random.default_rng(seed)
    boots = {k: {a: [] for a in arms} for k in groups}
    for _ in range(n_boot):
        for k, g in groups.items():
            if len(g) == 0:
                continue
            s = rng.choice(g, len(g), replace=True)
            for a in arms:
                boots[k][a].append(metrics(AR[a], s))
    for k in groups:
        out["arms"][k] = {}
        for a in arms:
            rec = dict(pt[k][a])
            rec["ci"] = {m: ci([b.get(m) for b in boots[k][a]]) for m in pt[k][a]}
            out["arms"][k][a] = rec
        out["pairs"][k] = {}
        for x, y in pairs:
            rec = {}
            for m in pt[k][x]:
                if m in pt[k][y] and pt[k][x][m] is not None and pt[k][y][m] is not None:
                    rec[m] = {"diff": pt[k][x][m] - pt[k][y][m], "ci": ci([bx.get(m, np.nan) - by.get(m, np.nan) for bx, by in zip(boots[k][x], boots[k][y])])}
            out["pairs"][k][f"{x} - {y}"] = rec
    return out


def hit_summary(d, items):
    out = {}
    for a, hs in d.get("hits", {}).items():
        rec = {}
        for kind in ("fact", "prop"):
            nl = hc = hw = 0
            any_c, any_w, n_t = 0, 0, 0
            acc_hit, acc_nohit = [], []
            for i_s, per in hs.items():
                it = items[int(i_s)]
                if it["kind"] != kind or not it.get("ids_correct") or not it.get("ids_wrong"):
                    continue
                z = d["conds"][a][int(i_s)]["z_fo"]
                for oo, v in enumerate(per):
                    if v is None:
                        continue
                    n_l, c_, w_ = v
                    nl += n_l
                    hc += c_
                    hw += w_
                    n_t += 1
                    any_c += int(c_ > 0)
                    any_w += int(w_ > 0)
                    corr = (z[0] > 0) if oo == 0 else (z[1] < 0)
                    (acc_hit if (c_ > 0 or w_ > 0) else acc_nohit).append(int(corr))
            if n_t:
                rec[kind] = {"n_trials": n_t, "layer_share_correct": hc / max(nl, 1), "layer_share_wrong": hw / max(nl, 1),
                             "trial_share_any_correct": any_c / n_t, "trial_share_any_wrong": any_w / n_t,
                             "acc_trials_with_hit": float(np.mean(acc_hit)) if acc_hit else None, "n_trials_with_hit": len(acc_hit),
                             "acc_trials_without_hit": float(np.mean(acc_nohit)) if acc_nohit else None}
        out[a] = rec
    return out


def r4(o):
    if isinstance(o, float):
        return round(o, 4) if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: r4(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [r4(v) for v in o]
    if isinstance(o, np.floating):
        return r4(float(o))
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(stage, n_boot=2000):
    d = json.load(open(RES / "run14b_parts" / f"qwen27_{stage}.json"))
    LAB = d["labels"]
    items = d["items"]
    out = {"stage": stage, "wall_min": d.get("wall_s", 0) / 60, "usd_est": d.get("usd_est"), "skipped": d["skipped"], "text": d["text"], "kd": d["kd"],
           "kd_search": d["kd_search"], "alpha": d["alpha"], "calibration": d["calibration"], "removed": d["removed"], "n_boot": n_boot}
    out["pool"] = analyze(d, items, list(range(len(items))), n_boot)
    p14 = RES / "run14_parts" / "qwen27_run.json"
    if p14.exists() and stage == "run":
        keep = {x["id"] for x in json.load(open(p14))["kept"]}
        sub = [i for i, it in enumerate(items) if it["id"] in keep]
        out["subset240"] = analyze(d, items, sub, n_boot, seed=1)
        out["subset240"]["n_found"] = len(sub)
    out["hits"] = hit_summary(d, items)
    sp = RES / "run14b_spend.json"
    out["spend"] = json.load(open(sp))["checks"][-1] if sp.exists() else None
    # ---------------------------------------------------------------- text
    L = []
    a = L.append

    def f(x, p=3):
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{p}f}"

    def wci(r, m, p=3):
        c = r.get("ci", {}).get(m)
        return f"{f(r.get(m), p)} [{f(c[0], p)}, {f(c[1], p)}]" if c else f(r.get(m), p)

    def dci(r, m, p=3):
        v = r.get(m)
        return f"{f(v['diff'], p)} [{f(v['ci'][0], p)}, {f(v['ci'][1], p)}]" if v and v.get("ci") else (f(v["diff"], p) if v else "n/a")

    a(f"lw600 Run 14b ({stage}). Qwen3.6-27B, Run 14's full pool ({len(items)} items, no selection), neutral text means. Container "
      f"{out['wall_min']:.1f} min, est ${out['usd_est']:.2f}")
    if out["spend"]:
        a(f"Modal spend Run 14b (billing, lw600-meta14b*, {out['spend']['utc']}): ${out['spend']['run14b_usd']:.2f}; lw600 total that UTC day ${out['spend']['lw600_today_usd']:.2f}")
    if d["skipped"]:
        a(f"SKIPPED (t_max): {d['skipped']}")
    a("text (300 ordinary texts): " + "; ".join(f"{LAB[k]} flip {v['flip']:.4f} (calibration subset {v['sub_flip']:.4f}), removed {f(v['removed'], 4)}"
                                              + (f", k_d {v['kd']}" if v.get("kd") else "") for k, v in d["text"]["arms"].items()))
    for bname, ks in d["kd_search"].items():
        if "reused" in ks:
            a(f"  k_d dis|{bname}: {ks['chosen']} reused from {ks['reused']}")
        else:
            a(f"  k_d search dis|{bname}: target {ks['target_sub_flip']:.4f}, chosen {ks['chosen']} ({ks['chosen_sub_flip']:.4f}), grid {ks['grid']}")
    for bname, c in d["calibration"].items():
        a(f"  mmS|{bname}: alpha {c['alpha']:.4f}, realized {c['realized_mms']:.4f} vs J {c['realized_J']:.4f} on {c['n_prompts']} prompts")
    a("removed ||delta||/||h|| on the first-order prompts: " + ", ".join(f"{LAB[k]} {f(v.get('fo'), 4)}" for k, v in d["removed"].items() if v.get("fo") is not None))
    for scope in ("pool", "subset240"):
        if scope not in out:
            continue
        S = out[scope]
        a(f"=== {scope}: n {S['n']}")
        for kind in ("fact", "prop", "prompt"):
            a(f"--- {kind}: arm | accuracy | margin | implicit AUROC | P(10) | wager AUROC" + (" | verbal conf | conf AUROC" if kind == "prompt" else ""))
            for arm, r in S["arms"][kind].items():
                line = f"{LAB[arm]:10s} | {wci(r, 'acc')} | {wci(r, 'margin', 2)} | {wci(r, 'auroc_implicit')} | {wci(r, 'p10')} | {wci(r, 'auroc_wager')}"
                if kind == "prompt" and "conf" in r:
                    line += f" | {wci(r, 'conf')} | {wci(r, 'auroc_conf')}"
                a(line)
        a(f"--- paired differences ({scope}): accuracy by kind (fact / prop / prompt), 95% CI")
        for pr in S["pairs"]["fact"]:
            x, y = pr.split(" - ")
            a(f"  {LAB[x]} - {LAB[y]}: " + " / ".join(dci(S["pairs"][k][pr], "acc") for k in ("fact", "prop", "prompt"))
              + f" | P(10) all {dci(S['pairs']['all'][pr], 'p10')}" + (f" | conf AUROC prompt {dci(S['pairs']['prompt'][pr], 'auroc_conf')}" if 'auroc_conf' in S['pairs']['prompt'].get(pr, {}) else ""))
    for arm, h in out["hits"].items():
        a(f"hits {LAB[arm]}: " + "; ".join(f"{kind} layers with a correct-option atom removed {f(v['layer_share_correct'])}, wrong-option {f(v['layer_share_wrong'])}; "
                                           f"trials with any hit correct {f(v['trial_share_any_correct'])}, wrong {f(v['trial_share_any_wrong'])}; accuracy with hit "
                                           f"{f(v['acc_trials_with_hit'])} (n {v['n_trials_with_hit']}) vs without {f(v['acc_trials_without_hit'])}" for kind, v in h.items()))
    tag = "run14b_smoke_summary" if stage == "smoke" else "run14b_summary"
    (RES / f"{tag}.txt").write_text("\n".join(L) + "\n")
    (RES / f"{tag}.json").write_text(json.dumps(r4(out), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\n".join(L))
    print(f"wrote {RES / (tag + '.txt')} and .json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run", int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
