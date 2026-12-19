"""lw600 Run 55, descriptive extra analysis. NOT PRE-REGISTERED (asked for by the orchestrator after stage 1). numpy only.

usage:  /usr/bin/python3 experiments/lw600/run55_extra.py [--res DIR]
reads   <res>/run55_parts/qwen27_run_r55.json, experiments/lw600/data/run55_units_v1.json
writes  <res>/run55_extra.{txt,json}

Uses run55_analyze.py's own functions (units, pairs, AUC, kept, item bootstrap: seed 55, 2000 resamples; one set of resamples for every
statistic, so differences are paired), on ALL items (not on U):
 1 per arm: kept for PROP D, PROP N, LETYN (pairs by letter) with 95% intervals; share named (NAME-E code B) and share of right free first
   letters (LET), each with an item-bootstrap interval
 2 paired differences EARLY - INTACT, LATE - INTACT, EARLY - LATE for those five (INTACT's kept is 1 by definition)
 3 EARLY: kept N - kept D
 4 HEAVY against HEAVY-ZERO: units whose z differs by more than 0.05, correlation of z over units
 5 HEAVY: LET replies on the items it gets wrong; NAME-E replies on U
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run55_analyze as AN  # noqa: E402

HEADER = "NOT PRE-REGISTERED: descriptive analysis requested after stage 1 (no rule, no label)"


def share_boot(vals: dict, ids: list, B):
    """mean of a 0/1 per-item value over the items that have one, point and bootstrap array (item counts as weights)"""
    m = np.array([np.nan if vals.get(i) is None else float(vals[i]) for i in ids])
    ok = np.isfinite(m)
    pt = float(m[ok].mean()) if ok.any() else None
    C = B.C[:, ok]
    den = C.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bb = (C @ m[ok]) / den
    return pt, bb


def main(argv):
    res_dir = Path(argv[argv.index("--res") + 1]) if "--res" in argv else WS / "results" / "lw600"
    res = json.loads((res_dir / "run55_parts" / "qwen27_run_r55.json").read_text())
    D55 = json.loads((HERE / "data" / "run55_units_v1.json").read_text())
    ids = [x["id"] for x in D55["items"]]
    cat = {x["id"]: x["category"] for x in D55["items"]}
    lab2name = {a["label"]: a["name"] for a in res["r55"]["arms"]}
    B = AN.Boot(ids)
    I = AN.intact_tables(res, lab2name["INTACT"])
    U = AN.units_of(I, ids)
    P = {"prop": AN.prop_pairs(U["prop"], cat)}
    P["letyn"], _ = AN.letyn_pairs(U["letyn"])
    IZ = {"D": AN.zmap(I, "r55_propD"), "N": AN.zmap(I, "r55_propN"), "LETYN": AN.zmap(I, "r55_letyn")}
    L, S = [HEADER, ""], {"note": HEADER, "arms": {}, "diffs": {}}
    pr = L.append
    T, ST = {}, {}
    for lab in [a["label"] for a in res["r55"]["arms"]]:
        T[lab] = I if lab == "INTACT" else AN.arm_tables(res, lab2name[lab])
        t = T[lab]
        st = {}
        for typ, sn, pairs in (("D", "r55_propD", P["prop"]), ("N", "r55_propN", P["prop"]), ("LETYN", "r55_letyn", P["letyn"])):
            k = AN.kept_stats(AN.pair_arrays(pairs, AN.zmap(t, sn), IZ[typ], B), B)
            st[f"kept_{typ}"] = (k["kept"], k["kb"])
        st["named"] = share_boot({i: (t["r55_name"][i]["code"] == "B") if i in t.get("r55_name", {}) else None for i in ids}, ids, B)
        st["LET"] = share_boot({i: (t["r55_let"][i]["letter"] == t["r55_let"][i]["right"]) if i in t.get("r55_let", {}) else None for i in ids}, ids, B)
        ST[lab] = st
    stats = ["kept_D", "kept_N", "kept_LETYN", "named", "LET"]
    pr("1. Per arm, all items (95% item-bootstrap intervals)")
    pr(f"{'arm':11s} " + " ".join(f"{s:>22s}" for s in stats))
    for lab, st in ST.items():
        row = []
        for s in stats:
            v, bb = st[s]
            c = None if lab == "INTACT" and s.startswith("kept") else AN.ci(bb)
            row.append(f"{AN.f2(v)} {AN.ci_s(c)}" if not (lab == "INTACT" and s.startswith("kept")) else "1 (by definition)")
        pr(f"{lab:11s} " + " ".join(f"{x:>22s}" for x in row))
        S["arms"][lab] = {s: {"value": st[s][0], "ci": None if lab == "INTACT" and s.startswith("kept") else AN.ci(st[s][1])} for s in stats}

    def dpair(a, b, s):
        va, ba = ST[a][s]
        vb, bb = ST[b][s]
        if a == "INTACT" and s.startswith("kept"):
            va, ba = 1.0, np.ones(len(bb))
        if b == "INTACT" and s.startswith("kept"):
            vb, bb = 1.0, np.ones(len(ba))
        d = va - vb if AN.fin(va) and AN.fin(vb) else None
        return d, AN.diff_ci(ba, bb)

    pr("\n2. Paired differences (same resamples)")
    for a, b in (("EARLY", "INTACT"), ("LATE", "INTACT"), ("EARLY", "LATE")):
        parts = []
        for s in stats:
            d, c = dpair(a, b, s)
            S["diffs"][f"{a}-{b}|{s}"] = {"diff": d, "ci": c}
            parts.append(f"{s} {AN.f2(d)} {AN.ci_s(c)}")
        pr(f"  {a} - {b}: " + "; ".join(parts))
    pr("\n3. EARLY: kept N - kept D")
    kd, kn = ST["EARLY"]["kept_D"], ST["EARLY"]["kept_N"]
    d, c = kn[0] - kd[0], AN.diff_ci(kn[1], kd[1])
    S["early_N_minus_D"] = {"diff": d, "ci": c, "kept_N": kn[0], "kept_D": kd[0]}
    pr(f"  kept N {AN.f2(kn[0])} - kept D {AN.f2(kd[0])} = {AN.f2(d)} {AN.ci_s(c)}")
    pr("\n4. HEAVY against HEAVY-ZERO: are the rows different data?")
    out4 = {}
    for typ, sn, units in (("PROP D", "r55_propD", list(U["prop"])), ("PROP N", "r55_propN", list(U["prop"])), ("LETYN", "r55_letyn", list(U["letyn"]))):
        za, zb = AN.zmap(T["HEAVY"], sn), AN.zmap(T["HEAVY-ZERO"], sn)
        pairs = [(za[k], zb[k]) for k in units if AN.fin(za.get(k)) and AN.fin(zb.get(k))]
        a = np.array(pairs)
        nd = int((np.abs(a[:, 0] - a[:, 1]) > 0.05).sum())
        r = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
        nsame = int((a[:, 0] == a[:, 1]).sum())
        out4[typ] = {"units": len(a), "differ_gt_0.05": nd, "identical": nsame, "corr": r, "mean_abs_diff": float(np.abs(a[:, 0] - a[:, 1]).mean())}
        pr(f"  {typ}: {len(a)} units, {nd} differ by more than 0.05, {nsame} identical, mean |diff| {out4[typ]['mean_abs_diff']:.3f}, correlation {r:.3f}")
    nmH, nmZ = T["HEAVY"]["r55_name"], T["HEAVY-ZERO"]["r55_name"]
    out4["name_lp_differ_gt_0.05"] = sum(1 for i in ids if AN.fin(nmH[i]["lp"]) and abs(nmH[i]["lp"] - nmZ[i]["lp"]) > 0.05)
    out4["name_text_differ"] = sum(1 for i in ids if nmH[i]["text"] != nmZ[i]["text"])
    pr(f"  NAME-E: first-token log-probability differs by more than 0.05 on {out4['name_lp_differ_gt_0.05']} of 77 items; reply text differs on "
       f"{out4['name_text_differ']}")
    S["heavy_vs_zero"] = out4
    pr("\n5. HEAVY replies")
    Lt = T["HEAVY"]["r55_let"]
    wrong = [i for i in ids if Lt[i]["letter"] != Lt[i]["right"]]
    cl = Counter(Lt[i]["text"] for i in wrong)
    pr(f"  LET wrong on {len(wrong)} of 77 items; replies: " + ", ".join(f"{t!r} x{n}" for t, n in cl.most_common(12)))
    cf = Counter(Lt[i]["letter"] or "(no letter)" for i in wrong)
    pr("  first letter written on those items: " + ", ".join(f"{t} x{n}" for t, n in cf.most_common()))
    Ih, Ah = I["r55_name"], T["HEAVY"]["r55_name"]
    UH = [i for i in ids if Ih[i]["code"] == "B" and Ah[i]["code"] != "B" and AN.fin(Ih[i]["lp"]) and AN.fin(Ah[i]["lp"])
          and Ih[i]["lp"] - Ah[i]["lp"] >= AN.LP_DROP]
    cn = Counter(Ah[i]["text"] for i in UH)
    pr(f"  NAME-E on U ({len(UH)} items); replies: " + ", ".join(f"{t!r} x{n}" for t, n in cn.most_common(15)))
    pr("  per item: " + "; ".join(f"{i.split('_', 2)[2]} -> {Ah[i]['text']!r}" for i in UH))
    S["heavy_replies"] = {"let_wrong": dict(cl), "let_wrong_letters": dict(cf), "name_U": {i: Ah[i]["text"] for i in UH}}
    (res_dir / "run55_extra.txt").write_text("\n".join(L) + "\n")
    (res_dir / "run55_extra.json").write_text(json.dumps(S, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
