"""lw600 Run 21 analysis (experiments/lw600/run21_chain.py). numpy only.

usage:  python3 experiments/lw600/run21_analyze.py [run|smoke] [--res DIR] [--nb 2000]
reads   <res>/run21_parts/qwen27_<stage>.json, the items file, and Run 20's results (<res>/run20_parts/*.json) for the greedy flip rates of
        the identical arms
writes  <res>/run21_summary.{txt,json} (run21_smoke_summary.* for the smoke); <res> defaults to results/lw600

Per arm and depth (1, 2, 3 hops), CIs are story bootstrap 95% (60 stories, every story contributes one item per depth, all arms and
depths resampled together, so contrasts are paired):
  A/B   accuracy = right in both orders (Runs 16 and 20's rule; per-prompt accuracy also kept), margin s = (z0 - z1) / 2 with z = LSE(A) -
        LSE(B) and the answer as A in order 0 (the answer-vs-foil log-odds with the letter bias removed), letter mass
  free  lenient (Run 20's score_state: first content word, "not X" fails), foil named, anywhere; failure kinds (Run 20's fail_kind);
        step-0 log-odds answer vs foil first tokens
Chaining cost of arm X at depth d: drop_X(d) = m_X(1) - m_X(d); cost_X(d) = drop_X(d) - drop_clean(d); J minus a control: drop_J(d) -
drop_ctrl(d). For margins the depth retention s_X(d) / s_X(1) is also given (a lesion that shrinks every margin by the same factor keeps it).
Free vs forced: (a) free lenient among items the arm answers right in both A/B orders; (b) Run 20's part D: free lenient against the A/B
margin kept (share of clean's), line through clean, dis k_d 4 and LL, J chat, J raw and mmS minus the line at their margin.
Bands and matched controls: J chat 29-59 (LL chat, random k_d 4, mmS), J chat 24-49 (random 24-49 with k_d matched to its flip), J chat
16-49 (no matched control: cost vs clean only), J raw 29-59 (mmS). Verdict rule per band (printed with the numbers): "chaining needs J"
if, at depths 2 and 3, J's A/B chaining cost exceeds every matched control's with the CI above 0 while J's 1-hop A/B accuracy stays within
10 points of clean; "chaining survives" if J's A/B accuracy is within 10 points of clean at every depth and its chaining cost CI vs clean
includes 0 or lies below 0.10 at both depths; else "mixed".
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_real_modal = sys.modules.get("modal")
sys.modules["modal"] = None
import run21_chain as R21  # noqa: E402

try:  # Run 20's scorer when its file is present, so both runs score free answers with the same code
    import run20_chatmu as SC  # noqa: E402
    SCORER = "run20_chatmu.py"
except Exception:  # noqa: BLE001
    SC = R21
    SCORER = "run21_chain.py (copy of Run 20's scorer)"
if _real_modal is not None:
    sys.modules["modal"] = _real_modal
else:
    sys.modules.pop("modal", None)

WS = HERE.parents[1]
J_CHAT, J_RAW, LL, DIS4, MMS = R21.J_CHAT, R21.J_RAW, R21.LL_ARM, R21.DIS4, R21.MMS
J2449, DIS2449, J1649 = R21.J2449, R21.DIS2449, R21.J1649
CONTROLS = [LL, DIS4, MMS]
BAND_CONTROLS = {J_CHAT: [LL, DIS4, MMS], J2449: [DIS2449], J1649: [], J_RAW: [MMS]}  # each J arm and its matched controls
PAIRS = [(J_CHAT, LL), (J_CHAT, DIS4), (J_CHAT, MMS), (J_RAW, MMS), (J2449, DIS2449), (J_CHAT, J_RAW)]
LABEL = {"clean": "clean", J_CHAT: "J chat 29-59", LL: "LL chat 29-59", DIS4: "random k_d4 29-59", J2449: "J chat 24-49", DIS2449: "random 24-49 matched",
         J1649: "J chat 16-49", J_RAW: "J raw 29-59", MMS: "mmS push raw 29-59"}
DEPTHS = (1, 2, 3)


def score_free(text: str, it: dict) -> dict:
    """Run 20's score_state plus foil: the first content word is the foil's (no negator before it); as run21_chain.score_free"""
    s = SC.score_state(text, it["answer"], it["accept"])
    p = SC.parse_answer(text)
    fw = SC._content(SC.words(it["foil"]))
    s["foil"] = int((not p["neg"]) and bool(p["first"]) and bool(fw) and p["first"] == fw[0])
    return s


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def wilson(k, n, z=1.96):
    if n == 0:
        return {"p": None, "lo": None, "hi": None, "k": 0, "n": 0}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"p": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h), "k": int(k), "n": int(n)}


def load(stage, res):
    p = res / "run21_parts" / f"qwen27_{stage}.json"
    if not p.exists():
        cands = sorted((res / "run21_parts").glob(f"qwen27_{stage}*.json")) if (res / "run21_parts").exists() else []
        cands = [c for c in cands if "partial" not in c.name] or cands
        if not cands:
            raise SystemExit(f"no Run 21 results for stage {stage} in {res / 'run21_parts'}")
        p = cands[-1]
    d = json.load(open(p))
    d["file"] = p.name
    return d


def run20_flips(res):
    """greedy flip rates (raw and chat-wrapped 300 texts) of Run 20's arms, from any Run 20 result file"""
    out = {}
    pdir = res / "run20_parts"
    if not pdir.exists():
        return out
    for p in sorted(pdir.glob("qwen27_*.json")):
        if "smoke" in p.name or "partial" in p.name:
            continue
        try:
            d = json.load(open(p))
        except Exception:  # noqa: BLE001
            continue
        for c, t in (d.get("text") or {}).items():
            if not isinstance(t, dict):
                continue
            for f in ("raw", "chat"):
                if isinstance(t.get(f), dict) and t[f].get("flip") is not None:
                    out.setdefault(c, {})[f] = {"flip": t[f]["flip"], "kl": t[f].get("kl"), "file": p.name,
                                                "n": t[f].get("n") or len(t[f].get("agree", {})) or None, "subset_only": bool(t[f].get("subset_only"))}
        if d.get("ll", {}).get("k") is not None:
            out.setdefault("_ll", {})[p.name] = d["ll"].get("k")
    return out


def main(argv):
    stage = argv[0] if argv and not argv[0].startswith("--") else "run"
    res = Path(_opt(argv, "--res", WS / "results" / "lw600"))
    nb = int(_opt(argv, "--nb", 2000))
    d = load(stage, res)
    items_path = WS / R21.ITEMS_REL
    DATA = json.load(open(items_path))
    byid = {it["id"]: it for it in DATA["items"]}
    ids = d["items"]["ids"]
    its = [byid[i] for i in ids]
    n = len(its)
    depth = np.array([it["depth"] for it in its])
    sid = [it["story_id"] for it in its]
    stories = sorted(set(sid))
    S = len(stories)
    sidx = {s: j for j, s in enumerate(stories)}
    # item index per (story, depth)
    grid = np.full((S, 3), -1)
    for i, it in enumerate(its):
        grid[sidx[it["story_id"]], it["depth"] - 1] = i
    if (grid < 0).any():
        raise SystemExit("every story needs one item per depth")
    vocab = set()
    for it in DATA["items"]:
        for key in ("answer", "foil", "story"):
            vocab.update(SC.words(str(it[key])))
    SE = d["sets"]
    arms = [c for c in d["arms"] if c in SE["ab"]["conds"] or c in SE["free"]["conds"]]
    # ---------------------------------------------------------------- per item arrays per arm
    P = {}
    for c in arms:
        ab = SE["ab"]["conds"].get(c, {})
        z = np.full((n, 2), np.nan)
        m = np.full((n, 2), np.nan)
        for j, rw in enumerate(SE["ab"]["rows"]):
            r = ab.get(str(j))
            if r is not None:
                z[rw["item"], rw["order"]] = r["z"]
                m[rw["item"], rw["order"]] = r["mass"]
        fr = SE["free"]["conds"].get(c, {})
        le, fo, an, ex, lo = (np.full(n, np.nan) for _ in range(5))
        kinds, nn, stops, rk = [None] * n, np.full(n, np.nan), [None] * n, np.full(n, np.nan)
        for j, rw in enumerate(SE["free"]["rows"]):
            r = fr.get(str(j))
            if r is None:
                continue
            i = rw["item"]
            s = score_free(r["text_raw"], its[i])  # rescored from the text
            le[i], fo[i], an[i], ex[i] = s["lenient"], s["foil"], s["anywhere"], s["exact"]
            lo[i] = r.get("lodds", np.nan) if r.get("lodds") is not None else np.nan
            kinds[i] = SC.fail_kind(r["text_raw"], bool(s["lenient"]), r.get("zipf"), vocab)
            nn[i] = r.get("n_new", np.nan)
            stops[i] = r.get("stop")
            rk[i] = r.get("rank", np.nan)
        P[c] = {"s": (z[:, 0] - z[:, 1]) / 2, "both": ((z[:, 0] > 0) & (z[:, 1] < 0)).astype(float), "prompt": np.nanmean(np.stack([(z[:, 0] > 0), (z[:, 1] < 0)], 1).astype(float), 1),
                "mass": np.nanmean(m, 1), "le": le, "foil": fo, "any": an, "ex": ex, "lodds": lo, "kinds": kinds, "n_new": nn, "stop": stops, "rank": rk,
                "has_ab": np.isfinite(z).all(1), "has_free": np.isfinite(le)}
        P[c]["both"][~P[c]["has_ab"]] = np.nan
        P[c]["prompt"][~P[c]["has_ab"]] = np.nan
    rng = np.random.default_rng(0)
    BS = rng.integers(0, S, (nb, S))

    def per_depth(vec, dd, rows=None):
        ix = grid[:, dd - 1] if rows is None else grid[rows, dd - 1]
        return vec[ix]

    def boot(fn):
        """fn(story_rows) -> scalar; point and story-bootstrap 95% CI"""
        pt = fn(np.arange(S))
        vals = np.array([fn(b) for b in BS], float)
        vals = vals[np.isfinite(vals)]
        lo, hi = (np.quantile(vals, [0.025, 0.975]) if vals.size else (np.nan, np.nan))
        return {"point": float(pt) if pt is not None and np.isfinite(pt) else None, "lo": float(lo), "hi": float(hi)}

    def mean_d(c, key, dd):
        return lambda rows: float(np.nanmean(per_depth(P[c][key], dd, rows)))

    out = {"stage": stage, "file": d["file"], "scorer": SCORER, "n_items": n, "n_stories": S, "arms": arms, "labels": LABEL, "wall_s": d.get("wall_s"), "usd_est": d.get("usd_est"),
           "skipped": d.get("skipped"), "means": d.get("means"), "ll": d.get("ll"), "load_s": d.get("load_s"), "per_arm": {}, "cost": {}, "j_minus": {},
           "free_vs_forced": {}, "lineD": {}, "flips": {}, "removed": {}, "by_schema": {}, "kd_match": d.get("kd_match")}
    # ---------------------------------------------------------------- per arm by depth
    for c in arms:
        r = {}
        for dd in DEPTHS:
            q = {}
            for key in ("both", "prompt", "s", "mass", "le", "foil", "any", "ex", "lodds"):
                v = per_depth(P[c][key], dd)
                if np.isfinite(v).any():
                    q[key] = boot(mean_d(c, key, dd))
            ix = grid[:, dd - 1]
            ks = [P[c]["kinds"][i] for i in ix if P[c]["kinds"][i] is not None]
            q["fail_kinds"] = {k_: int(sum(x == k_ for x in ks)) for k_ in SC.FAIL_KINDS}
            q["n_fail"] = int(sum(x != "ok" for x in ks))
            q["n_new_mean"] = float(np.nanmean(P[c]["n_new"][ix])) if np.isfinite(P[c]["n_new"][ix]).any() else None
            q["stops"] = {k_: int(sum(P[c]["stop"][i] == k_ for i in ix)) for k_ in ("eos", "done", "max")}
            rkv = P[c]["rank"][ix]
            q["rank1"] = float(np.nanmean(rkv == 1)) if np.isfinite(rkv).any() else None
            r[str(dd)] = q
        out["per_arm"][c] = r
        out["removed"][c] = d.get("removed", {}).get(c)
    # ---------------------------------------------------------------- chaining cost
    have_clean = "clean" in P

    def drop(c, key, dd):
        return lambda rows: float(np.nanmean(per_depth(P[c][key], 1, rows)) - np.nanmean(per_depth(P[c][key], dd, rows)))

    def ret(c, key, dd):
        return lambda rows: float(np.nanmean(per_depth(P[c][key], dd, rows)) / np.nanmean(per_depth(P[c][key], 1, rows)))

    METRICS = [("both", "A/B accuracy"), ("s", "A/B margin"), ("le", "free lenient"), ("lodds", "free step-0 log-odds")]
    for c in arms:
        o = {}
        for key, _ in METRICS:
            for dd in (2, 3):
                o[f"{key}|drop|{dd}"] = boot(drop(c, key, dd))
                if have_clean and c != "clean":
                    o[f"{key}|cost|{dd}"] = boot(lambda rows, c=c, key=key, dd=dd: drop(c, key, dd)(rows) - drop("clean", key, dd)(rows))
                if key in ("s", "lodds"):
                    o[f"{key}|ret|{dd}"] = boot(ret(c, key, dd))
        out["cost"][c] = o
    for j, ctl in PAIRS:
        if j not in P or ctl not in P:
            continue
        if True:
            o = {}
            for key, _ in METRICS:
                for dd in (2, 3):
                    o[f"{key}|{dd}"] = boot(lambda rows, key=key, dd=dd: drop(j, key, dd)(rows) - drop(ctl, key, dd)(rows))
                    if key in ("s", "lodds"):
                        o[f"{key}|ret|{dd}"] = boot(lambda rows, key=key, dd=dd: ret(j, key, dd)(rows) - ret(ctl, key, dd)(rows))
                for dd in DEPTHS:
                    o[f"{key}|level|{dd}"] = boot(lambda rows, key=key, dd=dd: float(np.nanmean(per_depth(P[j][key], dd, rows)) - np.nanmean(per_depth(P[ctl][key], dd, rows))))
            out["j_minus"][f"{j} - {ctl}"] = o
    # ---------------------------------------------------------------- free vs forced
    for c in arms:
        o = {}
        for dd in DEPTHS:
            ix = grid[:, dd - 1]
            ok = P[c]["both"][ix] == 1
            hv = np.isfinite(P[c]["le"][ix])
            sel = ok & hv
            o[str(dd)] = {"free_given_ab_right": wilson(int(np.nansum(P[c]["le"][ix][sel])), int(sel.sum())),
                          "foil_given_ab_right": wilson(int(np.nansum(P[c]["foil"][ix][sel])), int(sel.sum())),
                          "ab_right_given_free_right": wilson(int(np.nansum(ok[hv & (P[c]["le"][ix] == 1)])), int((hv & (P[c]["le"][ix] == 1)).sum()))}
        out["free_vs_forced"][c] = o
    if have_clean:
        line_arms = [c for c in ("clean", DIS4, DIS2449, LL) if c in P]
        jp = [c for c in (J_CHAT, J2449, J1649, J_RAW, MMS) if c in P]
        for scope, dsel in (("1", (1,)), ("2", (2,)), ("3", (3,)), ("2+3", (2, 3)), ("all", DEPTHS)):
            def pts(rows, dsel=dsel):
                o = {}
                ix = np.concatenate([grid[rows, dd - 1] for dd in dsel])
                s0 = P["clean"]["s"][ix]
                for c in line_arms + jp:
                    sv = P[c]["s"][ix]
                    hv = np.isfinite(sv) & np.isfinite(s0)
                    y = P[c]["le"][ix]
                    o[c] = (float(np.mean(sv[hv]) / np.mean(s0[hv])) if hv.any() and np.mean(s0[hv]) != 0 else np.nan,
                            float(np.nanmean(y)) if np.isfinite(y).any() else np.nan)
                return o

            def fit(o):
                xs = np.array([o[c][0] for c in line_arms])
                ys = np.array([o[c][1] for c in line_arms])
                ok = np.isfinite(xs) & np.isfinite(ys)
                if ok.sum() < 2 or np.ptp(xs[ok]) == 0:
                    return np.nan, np.nan
                b, a_ = np.polyfit(xs[ok], ys[ok], 1)
                return a_, b

            p0 = pts(np.arange(S))
            a0, b0 = fit(p0)
            bs = {c: [] for c in jp}
            for b_rows in BS:
                o = pts(b_rows)
                a_, b_ = fit(o)
                for c in jp:
                    if np.isfinite(a_) and np.isfinite(o[c][0]):
                        bs[c].append(o[c][1] - (a_ + b_ * o[c][0]))
            xs_line = [p0[c][0] for c in line_arms if np.isfinite(p0[c][0])]
            blk = {"line_arms": line_arms, "intercept": a0, "slope": b0, "points": {c: {"x": p0[c][0], "y": p0[c][1]} for c in line_arms + jp}, "minus_line": {}}
            for c in jp:
                v = np.array(bs[c], float)
                pt = p0[c][1] - (a0 + b0 * p0[c][0]) if np.isfinite(a0) else np.nan
                lo, hi = (np.quantile(v, [0.025, 0.975]) if v.size else (np.nan, np.nan))
                blk["minus_line"][c] = {"point": float(pt), "lo": float(lo), "hi": float(hi), "x": p0[c][0],
                                        "inside_line_range": bool(xs_line and min(xs_line) <= p0[c][0] <= max(xs_line))}
            out["lineD"][scope] = blk
    # ---------------------------------------------------------------- by schema (A/B both and free lenient per depth)
    schema = [it["schema"] for it in its]
    for c in arms:
        o = {}
        for sc in sorted(set(schema)):
            rows = np.array([sidx[s] for s in stories if byid[f"{s}_d1"]["schema"] == sc])
            o[sc] = {str(dd): {"ab": float(np.nanmean(per_depth(P[c]["both"], dd, rows))), "free": float(np.nanmean(per_depth(P[c]["le"], dd, rows)))} for dd in DEPTHS}
        out["by_schema"][c] = o
    # ---------------------------------------------------------------- flips
    f20 = run20_flips(res)
    for c in arms:
        if c == "clean":
            continue
        own = d.get("text", {}).get(c)
        if own:
            out["flips"][c] = {f: {"flip": own[f]["flip"], "kl": own[f].get("kl"), "source": "Run 21", "n": len(own[f].get("agree", {})) or None}
                               for f in ("raw", "chat") if f in own}
        elif c in f20:
            out["flips"][c] = {f: dict(v, source=f"Run 20 {v['file']}") for f, v in f20[c].items()}
    out["run20_ll_k"] = f20.get("_ll")
    # ---------------------------------------------------------------- verdict, per band (J arm and its matched controls)
    def verdict_of(j, ctls):
        c1 = out["per_arm"]["clean"]["1"]["both"]["point"]
        j1 = out["per_arm"][j]["1"]["both"]["point"]
        one_ok = j1 is not None and c1 is not None and j1 >= c1 - 0.10
        ctls = [c for c in ctls if f"{j} - {c}" in out["j_minus"]]
        need = bool(ctls) and all(out["j_minus"][f"{j} - {c}"][f"both|{dd}"]["lo"] > 0 for dd in (2, 3) for c in ctls)
        cj = [out["cost"][j][f"both|cost|{dd}"] for dd in (2, 3)]
        lev = [out["per_arm"][j][str(dd)]["both"]["point"] >= out["per_arm"]["clean"][str(dd)]["both"]["point"] - 0.10 for dd in DEPTHS]
        surv = all(lev) and all(v["lo"] <= 0 or v["hi"] < 0.10 for v in cj)
        if one_ok and need:
            pat = "chaining needs J"
        elif surv:
            pat = "chaining survives"
        elif not ctls and one_ok and all(v["lo"] > 0 for v in cj):
            pat = "chaining cost vs clean (no matched control)"
        else:
            pat = "mixed"
        why = [f"1-hop A/B {j1:.2f} vs clean {c1:.2f} (within 10 points: {one_ok})",
               f"A/B chaining cost vs clean d2 {cj[0]['point']:+.2f} [{cj[0]['lo']:+.2f}, {cj[0]['hi']:+.2f}], d3 {cj[1]['point']:+.2f} [{cj[1]['lo']:+.2f}, {cj[1]['hi']:+.2f}]",
               f"A/B within 10 points of clean at depths 1/2/3: {lev}",
               f"cost above every matched control ({', '.join(LABEL.get(c, c) for c in ctls) or 'none'}) with CI > 0 at d2 and d3: {need}"]
        return {"pattern": pat, "why": why, "controls": ctls}

    out["verdict"] = {}
    if have_clean:
        for j, ctls in BAND_CONTROLS.items():
            if j in P:
                out["verdict"][j] = verdict_of(j, ctls)
    # ---------------------------------------------------------------- text
    L = []
    a = L.append

    def f3(v, pct=True):
        if v is None or v.get("point") is None:
            return "  --  "
        if pct:
            return f"{100*v['point']:5.1f} [{100*v['lo']:5.1f}, {100*v['hi']:5.1f}]"
        return f"{v['point']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]"

    a(f"lw600 Run 21: in-context chaining under the J lesion ({stage}; {d['file']}). {S} stories, {n} items (one per story and depth), Qwen3.6-27B,"
      f" chat template, thinking disabled. wall {((d.get('wall_s') or 0)/60):.1f} min, usd_est {d.get('usd_est') or 0:.2f}; skipped {d.get('skipped')}")
    a(f"scorer: {SCORER}")
    a(f"means: {json.dumps((d.get('means') or {}).get('source'))}; artifact {json.dumps((d.get('means') or {}).get('artifact'))[:300]}")
    a(f"LL: {json.dumps(d.get('ll'))[:300]}; Run 20 LL k in its result files: {out['run20_ll_k']}")
    a("")
    a("KEY. Chaining cost per band: drop from 1 hop to d hops (A/B accuracy in points; free answers in points), J minus its matched control "
      "(drop_J - drop_ctrl, > 0 = J hurts deeper chains more) and J vs clean; story bootstrap 95% CI")
    for j, ctls in BAND_CONTROLS.items():
        if j not in P or not have_clean:
            continue
        lv = out["per_arm"][j]
        lvc = out["per_arm"]["clean"]
        a(f"  {LABEL.get(j, j)}: A/B acc d1/d2/d3 {100*lv['1']['both']['point']:.0f}/{100*lv['2']['both']['point']:.0f}/{100*lv['3']['both']['point']:.0f}"
          f" (clean {100*lvc['1']['both']['point']:.0f}/{100*lvc['2']['both']['point']:.0f}/{100*lvc['3']['both']['point']:.0f}); free "
          f"{100*lv['1']['le']['point']:.0f}/{100*lv['2']['le']['point']:.0f}/{100*lv['3']['le']['point']:.0f} (clean "
          f"{100*lvc['1']['le']['point']:.0f}/{100*lvc['2']['le']['point']:.0f}/{100*lvc['3']['le']['point']:.0f})")
        o = out["cost"][j]
        a(f"      vs clean       A/B d2 {f3(o['both|cost|2'])} d3 {f3(o['both|cost|3'])} | free d2 {f3(o['le|cost|2'])} d3 {f3(o['le|cost|3'])}")
        for c in ctls:
            k_ = f"{j} - {c}"
            if k_ not in out["j_minus"]:
                continue
            o = out["j_minus"][k_]
            a(f"      - {LABEL.get(c, c)[:22]:22s} A/B d2 {f3(o['both|2'])} d3 {f3(o['both|3'])} | free d2 {f3(o['le|2'])} d3 {f3(o['le|3'])}")
        if j in out["verdict"]:
            a(f"      verdict: {out['verdict'][j]['pattern']}")
    a("")
    a("Table 1. Accuracy and margin by arm and depth (story bootstrap 95% CI). A/B acc = right in both orders; margin = answer-vs-foil log-odds "
      "(letter bias removed); free = first content word is the answer (32 new tokens, 'not X' fails); foil = free answer names the foil")
    a("arm                  | depth | A/B acc [CI]          | A/B margin [CI]       | letters | free [CI]             | free foil | free step-0 log-odds")
    for c in arms:
        for dd in DEPTHS:
            q = out["per_arm"][c][str(dd)]
            a(f"{LABEL.get(c, c)[:20]:20s} | {dd}     | {f3(q.get('both'))} | {f3(q.get('s'), False):21s} | {(q.get('mass') or {}).get('point') or 0:.3f}   | "
              f"{f3(q.get('le'))} | {100*((q.get('foil') or {}).get('point') or 0):5.1f}%    | {f3(q.get('lodds'), False)}")
    a("")
    a("Table 2. Chaining cost: drop from 1-hop to d hops, minus clean's drop (story bootstrap 95% CI); accuracy in points, margin in log-odds; "
      "retention = margin at d / margin at 1 hop")
    for c in arms:
        if c == "clean":
            o = out["cost"][c]
            a(f"  clean drops: A/B acc d2 {f3(o['both|drop|2'])}, d3 {f3(o['both|drop|3'])}; free d2 {f3(o['le|drop|2'])}, d3 {f3(o['le|drop|3'])}; "
              f"margin retention d2 {f3(o['s|ret|2'], False)}, d3 {f3(o['s|ret|3'], False)}")
            continue
        o = out["cost"][c]
        a(f"  {LABEL.get(c, c):20s} A/B acc cost d2 {f3(o['both|cost|2'])} d3 {f3(o['both|cost|3'])} | free cost d2 {f3(o['le|cost|2'])} d3 {f3(o['le|cost|3'])}"
          f" | margin cost d2 {f3(o['s|cost|2'], False)} d3 {f3(o['s|cost|3'], False)} | margin retention d2 {f3(o['s|ret|2'], False)} d3 {f3(o['s|ret|3'], False)}")
    a("")
    a("Table 3. J's chaining cost minus each control's (drop_J - drop_ctrl; > 0 means J hurts deeper chains more), and J minus control at each depth")
    for k_, o in out["j_minus"].items():
        j, ctl = k_.split(" - ")
        a(f"  {LABEL.get(j, j)} - {LABEL.get(ctl, ctl)}: A/B acc d2 {f3(o['both|2'])} d3 {f3(o['both|3'])} | free d2 {f3(o['le|2'])} d3 {f3(o['le|3'])} | "
          f"margin retention d2 {f3(o['s|ret|2'], False)} d3 {f3(o['s|ret|3'], False)}")
        a(f"      level differences (J - ctl) A/B acc d1 {f3(o['both|level|1'])} d2 {f3(o['both|level|2'])} d3 {f3(o['both|level|3'])}; "
          f"free d1 {f3(o['le|level|1'])} d2 {f3(o['le|level|2'])} d3 {f3(o['le|level|3'])}")
    a("")
    a("Table 4. Free vs forced. (a) free right among items the arm picks right in both A/B orders; foil named among them")
    for c in arms:
        o = out["free_vs_forced"][c]
        a(f"  {LABEL.get(c, c):20s} " + "; ".join(
            f"d{dd} {100*(o[str(dd)]['free_given_ab_right']['p'] or 0):5.1f}% of {o[str(dd)]['free_given_ab_right']['n']} (foil {100*(o[str(dd)]['foil_given_ab_right']['p'] or 0):4.1f}%)"
            for dd in DEPTHS))
    if out["lineD"]:
        a("(b) Run 20's part D: free lenient against the A/B margin kept (share of clean's); line through clean, random k_d4 and LL; J minus the line at "
          "its margin (story bootstrap 95% CI)")
        for scope, blk in out["lineD"].items():
            a(f"  depth {scope}: line y = {blk['intercept']:.3f} + {blk['slope']:.3f} x; points " + ", ".join(
                f"{LABEL.get(c, c)} ({p['x']:.2f}, {p['y']:.2f})" for c, p in blk["points"].items()))
            for c, v in blk["minus_line"].items():
                a(f"      {LABEL.get(c, c)}: {v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] at margin kept {v['x']:.2f}" + ("" if v["inside_line_range"] else " (outside the line's range)"))
    a("")
    a("Free-answer failures by kind (count) and stops (eos/done/max), per depth")
    for c in arms:
        a(f"  {LABEL.get(c, c):20s} " + " | ".join(f"d{dd}: " + " ".join(f"{k_} {v}" for k_, v in out['per_arm'][c][str(dd)]["fail_kinds"].items() if v)
                                               + f" (new tokens {out['per_arm'][c][str(dd)]['n_new_mean'] or 0:.1f}, stops {'/'.join(str(out['per_arm'][c][str(dd)]['stops'][s_]) for s_ in ('eos', 'done', 'max'))})"
                                               for dd in DEPTHS))
    a("")
    a("General damage and edit size: greedy next-token flip on the 300 chat-wrapped (raw) texts; realized mean ||delta|| / ||h|| on this battery (ab, free)")
    for c in arms:
        if c == "clean":
            continue
        fl = out["flips"].get(c, {})
        rm = out["removed"].get(c) or {}
        a(f"  {LABEL.get(c, c):20s} flip chat {fl.get('chat', {}).get('flip', float('nan')):.3f} (n {fl.get('chat', {}).get('n')}) raw "
          f"{fl.get('raw', {}).get('flip', float('nan')):.3f} (n {fl.get('raw', {}).get('n')}) ({(fl.get('chat') or fl.get('raw') or {}).get('source', 'n/a')}); "
          f"removed ab {rm.get('ab') or float('nan'):.4f} free {rm.get('free') or float('nan'):.4f}")
    a("")
    a("By schema (A/B acc / free lenient at depths 1, 2, 3)")
    for c in arms:
        a(f"  {LABEL.get(c, c):20s} " + "; ".join(f"{sc} " + " ".join(f"{v['ab']:.2f}/{v['free']:.2f}" for v in o.values()) for sc, o in out["by_schema"][c].items()))
    a("")
    a("Verdicts (pre-set rule, see the docstring), per band")
    for j, v in out["verdict"].items():
        a(f"  {LABEL.get(j, j)}: {v['pattern']}")
        for w_ in v["why"]:
            a(f"    {w_}")
    kd = d.get("kd_match") or {}
    if kd:
        a(f"random 24-49 k_d: {kd.get('kd')} ({kd.get('source') or kd.get('target_source')}); chat flip {kd.get('chosen_full_flip')} vs J 24-49 chat {kd.get('target_flip')} "
          f"(subset {kd.get('chosen_sub_flip')} vs {kd.get('target_sub_flip')})")
    txt = "\n".join(L)
    print(txt)
    stem = "run21_summary" if stage == "run" else f"run21_{stage}_summary"
    (res / f"{stem}.txt").write_text(txt + "\n")

    def r4(o):
        if isinstance(o, float):
            return None if not np.isfinite(o) else round(o, 4)
        if isinstance(o, dict):
            return {k_: r4(v) for k_, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [r4(v) for v in o]
        if isinstance(o, (np.floating,)):
            return r4(float(o))
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    (res / f"{stem}.json").write_text(json.dumps(r4(out), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
