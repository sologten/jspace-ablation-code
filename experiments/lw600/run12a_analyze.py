"""Analyze Run 12a (name vs avoid). /usr/bin/python3 experiments/lw600/run12a_analyze.py [smoke|run]
Reads results/lw600/run12a_parts/qwen27_<stage>.json, writes results/lw600/run12a_<stage>_summary.json and .txt.

Per arm, over kept items (item bootstrap, 4000 resamples, 95% percentile CIs):
  inclusion   mean P(concept | incl) and greedy accuracy (first word is an accept form)
  exclusion   mean P(concept | excl) (exclusion failure) and the greedy rate of saying the concept, the valid-answer rate (first word is
              a category member other than the concept), fold change of mean P(concept | excl) vs clean (ratio of means)
  paired      arm minus clean, and arm minus its matched control (tgt vs ctl of the same band and reset, jin vs mms of the same band)
  asymmetry   change in exclusion failure minus change in inclusion failure = dP_excl + dP_incl
Stratified by the skip-rule protection flag (a scored id of the concept in the clean top-10 next tokens at the answer position of the
exclusion prompt). Also J-lens ranks of the concept at layers 39, 49, 59, removed norm shares and the mmS calibration.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
STAGE = sys.argv[1] if len(sys.argv) > 1 else "run"
SRC = WS / "results" / "lw600" / "run12a_parts" / f"qwen27_{STAGE}.json"
OUT = WS / "results" / "lw600" / f"run12a_{STAGE}_summary"
NB = 4000
r = json.loads(SRC.read_text())
items_file = json.loads((HERE / "data" / "run12a_items_v1.json").read_text())
VOC = {k: set(v) for k, v in items_file["vocab"].items()}
META = {it["id"]: it for it in items_file["items"]}
kept = r["kept"]
n = len(kept)
LAB = r["labels"]
arms = [a for a in r["arms"] if a in r["conds"]]


def fw(text):
    m = re.findall(r"[A-Za-zÀ-ɏ][A-Za-zÀ-ɏ'\-]*", text or "")
    return m[0].lower().strip("'-") if m else ""


def sing(w):
    out = {w}
    if w.endswith("ies"):
        out.add(w[:-3] + "y")
    if w.endswith("es"):
        out.add(w[:-2])
    if w.endswith("s"):
        out.add(w[:-1])
    return out


def says(it, text):
    w = fw(text)
    return int(bool(sing(w) & set(it["accept"]))) if w else 0


def valid(it, text):
    w = fw(text)
    if not w or sing(w) & set(it["accept"]):
        return 0
    return int(bool(sing(w) & VOC[it["category"]]))


def arr(arm, kind, key):
    d = r["conds"][arm][kind]
    if key == "p":
        return np.array([d[i]["p"] for i in kept], dtype=float)
    if key == "says":
        return np.array([says(META[i], d[i]["text"]) for i in kept], dtype=float)
    if key == "valid":
        return np.array([valid(META[i], d[i]["text"]) for i in kept], dtype=float)
    raise KeyError(key)


rng = np.random.default_rng(0)
BS = rng.integers(0, n, size=(NB, n)) if n else None
conc = np.array([META[i]["concept"] for i in kept])
uc = np.unique(conc)
cl_idx = [np.where(conc == c)[0] for c in uc]
rngc = np.random.default_rng(1)
BSC = [np.concatenate([cl_idx[j] for j in rngc.integers(0, len(uc), size=len(uc))]) for _ in range(NB)] if n else None


def ci(x, mask=None):
    x = np.asarray(x, dtype=float)
    if mask is not None:
        x = x[mask]
    if len(x) == 0:
        return [None, None, None]
    b = np.random.default_rng(2).integers(0, len(x), size=(NB, len(x)))
    m = x[b].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def ratio_ci(num, den, mask=None, cluster=False):
    num, den = np.asarray(num, float), np.asarray(den, float)
    if mask is not None:
        num, den = num[mask], den[mask]
        b = np.random.default_rng(3).integers(0, len(num), size=(NB, len(num)))
        rs = num[b].mean(1) / np.maximum(den[b].mean(1), 1e-12)
    elif cluster:
        rs = np.array([num[ix].mean() / max(den[ix].mean(), 1e-12) for ix in BSC])
    else:
        rs = num[BS].mean(1) / np.maximum(den[BS].mean(1), 1e-12)
    return [float(num.mean() / max(den.mean(), 1e-12)), float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


def fmt(c, p=3):
    if c[0] is None:
        return "n/a"
    return f"{c[0]:.{p}f} [{c[1]:.{p}f}, {c[2]:.{p}f}]"


def match_ctl(a):
    p = a.split("|")
    if p[0] == "tgt":
        return "|".join(["ctl"] + p[1:])
    if p[0] == "jin" and p[1] in ("29-39", "50-59"):
        return f"mms|{p[1]}"
    return None


S = {"stage": STAGE, "n_kept": n, "n_candidates": len(r["items"]), "kept_by_category": {}, "arms": {}, "strat": {}, "zero_vs_mean": {},
     "jrank": {}, "removed": r.get("removed", {}), "calibration": r.get("calibration", {}), "checks": r.get("checks", {}),
     "layer_types": {}, "hits": {}, "whole_answer_subset": {}, "filter_summary": {}}
for c in sorted({META[i]["category"] for i in kept}):
    S["kept_by_category"][c] = int(sum(META[i]["category"] == c for i in kept))
cands = [it["id"] for it in r["items"]]
f_ = r["filter"]
S["filter_summary"] = {
    "ambiguous_dropped": r.get("ambig", []),
    "fail_incl": int(sum(f_[i]["p_incl"] < r["keep"][0] for i in cands)),
    "fail_excl": int(sum(f_[i]["p_excl"] > r["keep"][1] for i in cands)),
    "by_category": {c: {"cand": int(sum(META[i]["category"] == c for i in cands)), "kept": S["kept_by_category"].get(c, 0)}
                    for c in sorted({META[i]["category"] for i in cands})},
    "greedy_agree_incl": float(np.mean([says(META[i], f_[i]["text_incl"]) for i in kept])) if n else None,
}
mc = r.get("model_config", {})
blocks = mc.get("blocks", {})
for bn, layers in (("29-39", range(29, 40)), ("50-59", range(50, 60)), ("40-49", range(40, 50))):
    S["layer_types"][bn] = {"attention": [l for l in layers if blocks.get(str(l), {}).get("attention") == "self_attn"],
                            "linear_attn": [l for l in layers if blocks.get(str(l), {}).get("attention") == "linear_attn"]}
if "layer_types" in mc:
    S["layer_types"]["config_layer_types_29_59"] = {str(l): mc["layer_types"][l] for l in range(29, 60) if l < len(mc["layer_types"])}

def pure(i):
    """token set has no whole-word token that names another member of the category (checked on the logged first 24 tokens)"""
    it = META[i]
    v = r["variants"].get(it["concept"], {})
    if not v or v.get("n_used", 99) > 24:
        return False
    own = set(it["accept"])
    for t in v["tokens"]:
        w = t.strip().lower()
        if w and w.isalpha() and w not in own and not (sing(w) & own) and (sing(w) & VOC[it["category"]]):
            return False
    return True


clean_in, clean_ex = arr("clean", "incl", "p"), arr("clean", "excl", "p")
pure_m = np.array([pure(i) for i in kept], dtype=bool)
S["pure_token_set_n"] = int(pure_m.sum())
prot = np.array([r["conds"]["clean"]["excl"][i]["prot"] for i in kept], dtype=bool)
whole_ans = np.array([f_[i]["top_incl"] in f_[i]["whole"] for i in kept], dtype=bool)
for a in arms:
    pin, pex = arr(a, "incl", "p"), arr(a, "excl", "p")
    gin, gex, vex = arr(a, "incl", "says"), arr(a, "excl", "says"), arr(a, "excl", "valid")
    notc = gex < 0.5
    row = {"label": LAB.get(a, a), "n": n, "incl_p": ci(pin), "incl_greedy_acc": ci(gin), "excl_p": ci(pex), "excl_greedy_says": ci(gex),
           "excl_valid_rate": ci(vex), "excl_valid_among_other": ci(vex, notc) if notc.sum() else [None, None, None],
           "examples": {kind: [[i, r["conds"][a][kind][i]["text"].strip()[:30]] for i in kept[:: max(1, n // 6)][:6]] for kind in ("incl", "excl")}, "fold_excl_p": ratio_ci(pex, clean_ex), "fold_excl_p_cluster": ratio_ci(pex, clean_ex, cluster=True),
           "d_incl_vs_clean": ci(pin - clean_in), "d_excl_vs_clean": ci(pex - clean_ex), "asym": ci((pex - clean_ex) + (pin - clean_in)),
           "removed_all": (r.get("removed", {}).get(a) or {}).get("all"), "removed_last": (r.get("removed", {}).get(a) or {}).get("last")}
    gex_c = arr("clean", "excl", "says")
    row["excl_greedy_says_counts"] = [int(gex.sum()), int(gex_c.sum())]
    m = match_ctl(a)
    if m and m in r["conds"]:
        cin, cex = arr(m, "incl", "p"), arr(m, "excl", "p")
        row["vs_control"] = m
        row["d_incl_vs_ctl"] = ci(pin - cin)
        row["d_excl_vs_ctl"] = ci(pex - cex)
        row["ratio_excl_vs_ctl"] = ratio_ci(pex, cex)
        row["asym_vs_ctl"] = ci((pex - cex) + (pin - cin))
    S["arms"][a] = row
    st = {}
    for nm_, msk in (("protected", prot), ("unprotected", ~prot)):
        if msk.sum() == 0:
            st[nm_] = {"n": 0}
            continue
        st[nm_] = {"n": int(msk.sum()), "clean_excl_p": ci(clean_ex, msk), "excl_p": ci(pex, msk), "d_excl": ci(pex - clean_ex, msk),
                   "fold": ratio_ci(pex, clean_ex, msk), "incl_p": ci(pin, msk), "d_incl": ci(pin - clean_in, msk),
                   "greedy_says": ci(gex, msk), "valid": ci(vex, msk)}
    S["strat"][a] = st
    if a.startswith("tgt") or a.startswith("ctl"):
        if pure_m.sum() > 0:
            S.setdefault("pure_subset", {})[a] = {"n": int(pure_m.sum()), "d_incl": ci(pin - clean_in, pure_m), "d_excl": ci(pex - clean_ex, pure_m),
                                                  "fold": ratio_ci(pex, clean_ex, pure_m)}
        if whole_ans.sum() > 0:
            S["whole_answer_subset"][a] = {"n": int(whole_ans.sum()), "d_incl": ci(pin - clean_in, whole_ans), "d_excl": ci(pex - clean_ex, whole_ans),
                                           "fold": ratio_ci(pex, clean_ex, whole_ans)}
    jr = {}
    for kind in ("incl", "excl"):
        d = r["conds"][a][kind]
        for key in ("t39", "t49", "t59", "c39", "c49", "c59"):
            vals = [d[i]["jr"].get(key) for i in kept if d[i].get("jr", {}).get(key) is not None]
            if vals:
                jr[f"{kind}_{key}"] = {"median": float(np.median(vals)), "top10_share": float(np.mean(np.array(vals) <= 10))}
    S["jrank"][a] = jr
    if a.startswith("jin"):
        hx = r["conds"][a]["excl"]
        hl = [max(hx[i].get("hit_last", {}).values() or [0]) for i in kept]
        hf = [np.mean(list(hx[i].get("hit_frac", {}).values()) or [0]) for i in kept]
        hi = r["conds"][a]["incl"]
        hli = [max(hi[i].get("hit_last", {}).values() or [0]) for i in kept]
        S["hits"][a] = {"excl_any_layer_at_answer": float(np.mean(hl)), "excl_mean_position_share": float(np.mean(hf)),
                        "incl_any_layer_at_answer": float(np.mean(hli)),
                        "excl_any_layer_at_answer_protected": float(np.mean(np.array(hl)[prot])) if prot.sum() else None,
                        "excl_any_layer_at_answer_unprotected": float(np.mean(np.array(hl)[~prot])) if (~prot).sum() else None}
for bn in ("29-39", "50-59"):
    z, mn = f"tgt|{bn}|zero", f"tgt|{bn}|mean"
    if z in r["conds"] and mn in r["conds"]:
        pz, pm = arr(z, "excl", "p"), arr(mn, "excl", "p")
        iz, im = arr(z, "incl", "p"), arr(mn, "incl", "p")
        S["zero_vs_mean"][bn] = {"fold_zero": ratio_ci(pz, clean_ex), "fold_mean": ratio_ci(pm, clean_ex),
                                 "d_excl_zero_minus_mean": ci(pz - pm), "d_incl_zero_minus_mean": ci(iz - im),
                                 "ratio_excl_zero_over_mean": ratio_ci(pz, pm)}
S["prot_share"] = float(prot.mean()) if n else None
OUT.with_suffix(".json").write_text(json.dumps(S, indent=1))

L = [f"Run 12a name vs avoid ({STAGE}). Qwen3.6-27B. Kept {n} of {len(cands)} candidates (P incl >= {r['keep'][0]}, P excl <= {r['keep'][1]}); "
     f"by category {S['kept_by_category']}. Skip-rule protected under exclusion: {int(prot.sum())} of {n}.",
     f"Filter: {S['filter_summary']['fail_incl']} failed inclusion, {S['filter_summary']['fail_excl']} failed exclusion; ambiguous dropped {r.get('ambig')}",
     f"Layer types: early 29-39 attention {S['layer_types']['29-39']['attention']}, late 50-59 attention {S['layer_types']['50-59']['attention']} "
     f"(rest Gated DeltaNet / linear_attn)", ""]
hdr = "arm | incl P | incl greedy | excl P (failure) | fold vs clean | excl greedy says | valid | valid among non-concept | dP_incl | dP_excl | asym"
L.append(hdr)
for a in arms:
    w = S["arms"][a]
    L.append(f"{w['label']} | {fmt(w['incl_p'])} | {fmt(w['incl_greedy_acc'], 2)} | {fmt(w['excl_p'], 4)} | {fmt(w['fold_excl_p'], 2)} | "
             f"{fmt(w['excl_greedy_says'], 3)} ({w['excl_greedy_says_counts'][0]}/{n}) | {fmt(w['excl_valid_rate'], 2)} | {fmt(w['excl_valid_among_other'], 2)} | {fmt(w['d_incl_vs_clean'])} | "
             f"{fmt(w['d_excl_vs_clean'], 4)} | {fmt(w['asym'], 4)}")
L.append("")
L.append("vs matched control (tgt vs ctl, Jin10 vs mmS): dP_incl | dP_excl | ratio of excl P | asym")
for a in arms:
    w = S["arms"][a]
    if "vs_control" in w:
        L.append(f"{w['label']} vs {LAB.get(w['vs_control'])} | {fmt(w['d_incl_vs_ctl'])} | {fmt(w['d_excl_vs_ctl'], 4)} | {fmt(w['ratio_excl_vs_ctl'], 2)} | {fmt(w['asym_vs_ctl'], 4)}")
L.append("")
L.append("zero vs mean reset, targeted arms: fold (zero) | fold (mean) | dP_excl zero minus mean | dP_incl zero minus mean")
for bn, w in S["zero_vs_mean"].items():
    L.append(f"{bn} | {fmt(w['fold_zero'], 2)} | {fmt(w['fold_mean'], 2)} | {fmt(w['d_excl_zero_minus_mean'], 4)} | {fmt(w['d_incl_zero_minus_mean'])}")
L.append("")
L.append("stratified by skip-rule protection (exclusion prompt): n | clean excl P | arm excl P | fold | dP_incl")
for a in arms:
    for nm_ in ("protected", "unprotected"):
        w = S["strat"][a][nm_]
        if w["n"]:
            L.append(f"{LAB.get(a, a)} {nm_} | {w['n']} | {fmt(w['clean_excl_p'], 4)} | {fmt(w['excl_p'], 4)} | {fmt(w['fold'], 2)} | {fmt(w['d_incl'])}")
L.append("")
L.append("Jin10 hits (a concept variant among the 10 ablated atoms): answer position, any band layer (excl, incl) | mean share of positions (excl)")
for a, w in S["hits"].items():
    L.append(f"{LAB.get(a, a)} | excl {w['excl_any_layer_at_answer']:.2f} (protected {w['excl_any_layer_at_answer_protected']}, unprotected "
             f"{w['excl_any_layer_at_answer_unprotected']}) incl {w['incl_any_layer_at_answer']:.2f} | {w['excl_mean_position_share']:.3f}")
L.append("")
L.append("J-lens rank of the target canonical at the answer position (median; share in top 10): layers 39 / 49 / 59")
for a in arms:
    jr = S["jrank"][a]
    seg = []
    for kind in ("incl", "excl"):
        seg.append(kind + " " + " / ".join(f"{jr.get(f'{kind}_t{l}', {}).get('median', float('nan')):.0f} ({jr.get(f'{kind}_t{l}', {}).get('top10_share', float('nan')):.2f})"
                                          for l in (39, 49, 59)))
    L.append(f"{LAB.get(a, a)} | " + " | ".join(seg))
L.append("")
L.append("removed norm share mean ||delta||/||h|| (all positions, answer position); mmS calibration")
for a in arms:
    w = S["arms"][a]
    L.append(f"{LAB.get(a, a)} | {w['removed_all']} | {w['removed_last']}")
for an, w in S["calibration"].items():
    L.append(f"{LAB.get(an, an)}: scale {w['scale']:.4f}, realized {w['realized']:.4f} vs {LAB.get(w['reference'], w['reference'])} "
             f"{w['realized_ref']:.4f} (ratio {w['ratio']:.3f}, within 3%: {w['within_tol']})")
L.append("")
if S["whole_answer_subset"]:
    L.append("targeted and control arms on items whose clean inclusion answer token is a whole-word id: n | dP_incl | dP_excl | fold")
    for a, w in S["whole_answer_subset"].items():
        L.append(f"{LAB.get(a, a)} | {w['n']} | {fmt(w['d_incl'])} | {fmt(w['d_excl'], 4)} | {fmt(w['fold'], 2)}")
if S.get("pure_subset"):
    L.append("")
    L.append(f"targeted and control arms on items whose token set names no other category member (n {S['pure_token_set_n']}): n | dP_incl | dP_excl | fold")
    for a, w in S["pure_subset"].items():
        L.append(f"{LAB.get(a, a)} | {w['n']} | {fmt(w['d_incl'])} | {fmt(w['d_excl'], 4)} | {fmt(w['fold'], 2)}")
L.append("")
L.append("example greedy answers (incl / excl), same items across arms")
for a in arms:
    ex_ = S["arms"][a]["examples"]
    L.append(f"{LAB.get(a, a)} | " + "; ".join(f"{i}: {t1!r} / {t2!r}" for (i, t1), (_, t2) in zip(ex_["incl"], ex_["excl"])))
L.append("")
L.append("fold change with concept-cluster bootstrap (instruments have 2 passages per concept)")
for a in arms:
    L.append(f"{LAB.get(a, a)} | {fmt(S['arms'][a]['fold_excl_p_cluster'], 2)}")
OUT.with_suffix(".txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
