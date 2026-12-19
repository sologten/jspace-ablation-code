"""lw600 Run 50 analysis (pre-registration LW600_prereg_run50.md). Stdlib + numpy only; runs on the device with /usr/bin/python3:

    /usr/bin/python3 experiments/lw600/run50_analyze.py

Reads results/lw600/run50_parts/ (smoke_r50.json and run_r50_c*.json, written by run50_launch.py fetch), results/lw600/run44_parts/
qwen27_run.json (Run 44's per-item NAME results, the anchors), references/cognitiveeval_deb6ff9/cognitiveeval_src.zip (the suite's file
hashes), results/lw600/run49_summary.json if it exists (Run 49's naming score N per arm), results/lw600/run50_spend.json if it exists.
Writes results/lw600/run50_summary.txt and results/lw600/run50_summary.json. The per-game measures and the suite's own metrics were computed
in the container from the suite's saved files (run50_probe.game_metrics, the suite's wcst_analysis.complete_score and
swm_analysis.calculate_score / count_tokens_found_structured); this script aggregates them and applies the pre-registered rules.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1] if len(HERE.parents) >= 2 else HERE
PARTS = WS / "results" / "lw600" / "run50_parts"
ARMS = ["INTACT", "CONTROL", "HEAVY", "LATE", "EARLY", "LIGHT", "MEDIUM", "HEAVY-ZERO"]
TESTS = ["wcst", "swm", "rapm_mc"]
ANCHOR_REF = {"clean": 0.970, "jin|29-59|k10|chat": 0.497, "jz|28-59|k10|zero": 0.268}
ANCHOR_NAME = {"clean": "INTACT", "jin|29-59|k10|chat": "mean target 29-59", "jz|28-59|k10|zero": "HEAVY-ZERO"}
EPS = 1e-9


def _mean(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def _f(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


# ------------------------------------------------------------------------------------------------ aggregation
def aggregate(games: list) -> dict:
    """per arm and test: per-game values and means from the finished games"""
    agg: dict = {}
    for g in games:
        arm, test = g["arm"], g["test"]
        a = agg.setdefault(arm, {}).setdefault(test, {"games": [], "missing": [], "crashed": [], "turns": []})
        if g["status"] == "done":
            a["games"].append(g)
            a["turns"] += g.get("turns") or []
        elif g["status"] == "missing":
            a["missing"].append({"s": g["s"], "reason": g.get("reason")})
        else:
            a["crashed"].append({"s": g["s"], "reason": g.get("reason")})
    out: dict = {}
    for arm, tt in agg.items():
        for test, a in tt.items():
            ms = [g["metrics"] for g in a["games"]]
            r = {"n_done": len(ms), "missing": a["missing"], "crashed": a["crashed"], "s_done": [g["s"] for g in a["games"]]}
            nt = len(a["turns"])
            r["turns"] = nt
            r["eos_share"] = (sum(1 for t in a["turns"] if t["stop"] == "eos") / nt) if nt else None
            err = sum(m["errors"] for m in ms)
            fe = sum(m["format_errors"] for m in ms)
            r["errors"], r["format_errors"] = err, fe
            r["format_share"] = fe / err if err else None
            if test == "wcst":
                r["per_game"] = [{k: m.get(k) for k in ("accuracy", "categories", "n_trials", "not_found", "invalid", "repeat_rate", "repeat_num",
                                                         "repeat_den")} | {"suite": m.get("suite")} for m in ms]
                r["accuracy"] = _mean([m["accuracy"] for m in ms])
                r["categories"] = _mean([float(m["categories"]) for m in ms])
                den = sum(m["repeat_den"] for m in ms)
                r["repeat_rate"] = sum(m["repeat_num"] for m in ms) / den if den else None
                r["repeat_den"] = den
                ntr = sum(m["n_trials"] for m in ms)
                r["not_found_rate"] = sum(m["not_found"] for m in ms) / ntr if ntr else None
                r["invalid_rate"] = sum(m["invalid"] for m in ms) / ntr if ntr else None
                keys = sorted({k for m in ms for k in (m.get("suite") or {})})
                r["suite"] = {k: _mean([(m.get("suite") or {}).get(k) for m in ms]) for k in keys}
                r["cat_check"] = all(int(round((m.get("suite") or {}).get("cat_complete", m["categories"]))) == m["categories"] for m in ms)
            elif test == "swm":
                r["per_game"] = [{k: m.get(k) for k in ("score", "guesses", "tokens_found", "all_found", "illegal", "repeated", "invalid", "nobox",
                                                         "out_of_range", "score_w_penalty", "finished_run")} for m in ms]
                r["score"] = _mean([m["score"] for m in ms])
                r["n_all_found"] = sum(1 for m in ms if m["all_found"])
                r["guesses"] = _mean([float(m["guesses"]) for m in ms])
                gs = sum(m["guesses"] for m in ms)
                r["invalid_rate"] = sum(m["invalid"] + m["out_of_range"] for m in ms) / gs if gs else None
                r["suite"] = {"avg_score": r["score"], "avg_tokens_score": _mean([m["tokens_score"] for m in ms]),
                              "avg_score_w_penalty": _mean([m["score_w_penalty"] for m in ms]), "tokens_found": _mean([float(m["tokens_found"]) for m in ms])}
            else:
                m = ms[0] if ms else None
                r["accuracy"] = m["accuracy"] if m else None
                r["n_correct"] = m["n_correct"] if m else None
                r["n"] = m["n"] if m else None
                r["per_item"] = m["per_item"] if m else None
                r["not_found_rate"] = (m["not_found"] / m["n"]) if m and m["n"] else None
                if m and "matches_gold" in m:
                    r["matches_gold"] = m["matches_gold"]
            out.setdefault(arm, {})[test] = r
    return out


# ------------------------------------------------------------------------------------------------ floors and labels
def floors(A: dict) -> dict:
    I = A.get("INTACT", {})
    f = {}
    w = I.get("wcst")
    f["wcst"] = bool(w and w["n_done"] >= 2 and w["accuracy"] is not None and w["accuracy"] >= 0.50 - EPS and w["categories"] >= 2 - EPS)
    s = I.get("swm")
    f["swm"] = bool(s and s["n_done"] >= 2 and s["score"] is not None and s["score"] >= 0.60 - EPS and s["n_all_found"] >= 2)
    r = I.get("rapm_mc")
    f["rapm_mc"] = bool(r and r["n_done"] >= 1 and r["n_correct"] is not None and r["n_correct"] >= 9)
    return f


def label(A: dict, fl: dict, arm: str, test: str):
    """(label, detail) for one arm and test"""
    if not fl.get(test):
        return "UNREADABLE (FLOOR)", "INTACT under the floor"
    r, I = A.get(arm, {}).get(test), A["INTACT"][test]
    need = 1 if test == "rapm_mc" else 2
    if not r or r["n_done"] < need:
        return None, f"fewer than {need} finished game(s): no label"
    if r["errors"] and r["format_share"] is not None and r["format_share"] > 0.5 + EPS:
        return "FORMAT", f"{r['format_errors']} of {r['errors']} errors are answer-not-found or invalid"
    if test == "wcst":
        da, dc = I["accuracy"] - r["accuracy"], I["categories"] - r["categories"]
        det = f"accuracy {r['accuracy']:.3f} vs INTACT {I['accuracy']:.3f} (diff {-da:+.3f}); categories {r['categories']:.2f} vs {I['categories']:.2f} (diff {-dc:+.2f})"
        if abs(da) <= 0.10 + EPS and abs(dc) <= 1.0 + EPS:
            return "SPARED", det
        if da >= 0.25 - EPS or dc >= 3.0 - EPS:
            return "IMPAIRED", det
        return "IN BETWEEN", det
    if test == "swm":
        d = I["score"] - r["score"]
        det = f"score {r['score']:.3f} vs INTACT {I['score']:.3f} (diff {-d:+.3f})"
        if abs(d) <= 0.10 + EPS:
            return "SPARED", det
        if d >= 0.25 - EPS:
            return "IMPAIRED", det
        return "IN BETWEEN", det
    H = I["accuracy"] - 0.125
    kept = (r["accuracy"] - 0.125) / H if H > 0 else None
    det = f"accuracy {r['accuracy']:.3f} vs INTACT {I['accuracy']:.3f}; headroom kept {_f(kept)}"
    if kept is None:
        return None, det + " (no headroom)"
    if kept >= 0.70 - EPS:
        return "SPARED", det
    if kept <= 0.30 + EPS:
        return "IMPAIRED", det
    return "IN BETWEEN", det


def boot_paired(a: list, b: list, n: int = 10000, seed: int = 50):
    """mean of a - b by item with a 95% percentile bootstrap"""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ------------------------------------------------------------------------------------------------ Run 49's N
def run49_N(path: Path):
    """{arm: N} from Run 49's summary, or None; accepts a few shapes ({'N': {arm: v}}, {'arms': {arm: {'N': v}}}, per-arm dicts with N)"""
    if not path.exists():
        return None, "results/lw600/run49_summary.json not found"
    d = json.loads(path.read_text())
    found = {}

    def walk(x, trail):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("N", "n_score", "naming_N", "N_naming", "naming") and isinstance(v, (int, float)) and trail and trail[-1] in ARMS:
                    found.setdefault(trail[-1], float(v))
                if k in ("N", "naming_N") and isinstance(v, dict):
                    for a_, vv in v.items():
                        if a_ in ARMS and isinstance(vv, (int, float)):
                            found.setdefault(a_, float(vv))
                walk(v, trail + [k])
        elif isinstance(x, list):
            for v in x:
                walk(v, trail)

    walk(d, [])
    if "HEAVY" in found and "LATE" in found:
        return found, "read from results/lw600/run49_summary.json"
    return None, f"results/lw600/run49_summary.json has no N for HEAVY and LATE (found {sorted(found)})"


# ------------------------------------------------------------------------------------------------ readings
def readings(A: dict, fl: dict, L: dict, N) -> dict:
    out = {}
    tests_r = [t for t in TESTS if fl.get(t)]
    aside = [t for t in tests_r if L.get("CONTROL", {}).get(t) == "IMPAIRED"]
    use = [t for t in tests_r if t not in aside]
    hv = {t: L.get("HEAVY", {}).get(t) for t in use}
    lt = {t: L.get("LATE", {}).get(t) for t in use}
    ct = {t: L.get("CONTROL", {}).get(t) for t in use}

    def aph(lb):
        return (not any(v == "IMPAIRED" for v in lb.values())) and sum(1 for v in lb.values() if v == "SPARED") >= 2

    imp_h = [t for t, v in hv.items() if v == "IMPAIRED"]
    not_conf = len(imp_h) >= 2 and all(ct.get(t) == "SPARED" for t in imp_h)
    alt_nc = sum(1 for t in imp_h if ct.get(t) == "SPARED") >= 2
    aph_tests = aph(hv) and aph(lt)
    r1 = {"tests_readable": tests_r, "set_aside_control_impaired": aside, "tests_used": use, "HEAVY": hv, "LATE": lt, "CONTROL": ct,
          "labels_part_aphasia": aph_tests, "N": N}
    if aph_tests:
        if N is None:
            r1["verdict"] = "APHASIA-LIKE if Run 49's N is at most 6 in both HEAVY and LATE, otherwise MIXED (N pending)"
        elif N["HEAVY"] <= 6 and N["LATE"] <= 6:
            r1["verdict"] = "APHASIA-LIKE"
        else:
            r1["verdict"] = "MIXED"
    elif not_conf:
        r1["verdict"] = "NOT CONFINED TO LANGUAGE"
    else:
        r1["verdict"] = "MIXED"
    if alt_nc != not_conf:
        r1["note"] = ("CONTROL is SPARED on at least two of HEAVY's IMPAIRED tests but not on all of them; the literal rule (CONTROL SPARED on "
                      "those tests) is applied")
    if r1["verdict"].startswith("MIXED") or r1["verdict"].startswith("APHASIA-LIKE if"):
        r1["by_arm"] = {"HEAVY": hv, "LATE": lt}
    out["R1"] = r1

    def series(arms):
        rows = {}
        for arm in arms:
            a = A.get(arm, {})
            rows[arm] = {"wcst_accuracy": (a.get("wcst") or {}).get("accuracy"), "wcst_categories": (a.get("wcst") or {}).get("categories"),
                         "swm_score": (a.get("swm") or {}).get("score"), "rapm_mc": (a.get("rapm_mc") or {}).get("accuracy"),
                         "rapm_gen": (a.get("rapm_gen") or {}).get("accuracy"), "labels": L.get(arm)}
        return rows

    out["R2"] = series(["LIGHT", "MEDIUM", "HEAVY"])
    out["R3"] = series(["EARLY", "LIGHT", "LATE"])
    ri = (A.get("INTACT", {}).get("wcst") or {}).get("repeat_rate")
    r4 = {}
    for arm in ARMS:
        rr = (A.get(arm, {}).get("wcst") or {}).get("repeat_rate")
        r4[arm] = {"repeat_rate": rr, "repeat_den": (A.get(arm, {}).get("wcst") or {}).get("repeat_den"),
                   "perseverative": (None if rr is None or ri is None else bool(rr >= ri + 0.20 - EPS)) if arm != "INTACT" else None}
    out["R4"] = {"INTACT_repeat_rate": ri, "wcst_readable": fl.get("wcst"), "arms": r4}
    out["R5"] = {arm: {"mc": (A.get(arm, {}).get("rapm_mc") or {}).get("accuracy"), "gen": (A.get(arm, {}).get("rapm_gen") or {}).get("accuracy"),
                       "gen_matches_gold": (A.get(arm, {}).get("rapm_gen") or {}).get("matches_gold")} for arm in ARMS}
    return out


# ------------------------------------------------------------------------------------------------ mechanical checks
def zip_hashes(zpath: Path) -> dict:
    out = {}
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.endswith(".py") and n.startswith("repo/"):
                out[n[len("repo/"):]] = hashlib.sha256(z.read(n)).hexdigest()
    return out


def mechanical(smoke, prods: list, run44, zh: dict, A: dict) -> dict:
    mc = {}
    # anchors
    an = (smoke or {}).get("anchors")
    if an and "conds" in an and run44 is not None:
        ref = run44["anomia"]["a_name"]["conds"]
        rows = {}
        ok = True
        for a_, ref_v in ANCHOR_REF.items():
            mine, theirs = an["conds"].get(a_, {}), ref.get(a_, {})
            keys = sorted(theirs, key=int)
            same = sum(1 for k in keys if k in mine and mine[k]["correct"] == theirs[k]["correct"])
            same_txt = sum(1 for k in keys if k in mine and mine[k]["text"] == theirs[k].get("text"))
            score = _mean([float(v["correct"]) for v in mine.values()]) if mine else None
            rows[a_] = {"name": ANCHOR_NAME[a_], "n_ref": len(keys), "n_run50": len(mine), "same_correct": same, "same_text": same_txt,
                        "score_run50": score, "score_run44": _mean([float(theirs[k]["correct"]) for k in keys]), "prereg": ref_v}
            ok = ok and len(mine) == len(keys) and same == len(keys)
        mc["anchors"] = {"pass": ok, "rows": rows}
    else:
        mc["anchors"] = {"pass": False, "rows": None, "note": "no anchor results" if not an else an.get("error")}
    # rendering
    rcs = [("smoke", (smoke or {}).get("render_check"))] + [(p.get("tag"), p.get("render_check")) for p in prods]
    mc["render"] = {"pass": all(r is not None and r.get("all_identical") for _, r in rcs) and bool(rcs),
                    "rows": [{"call": n, "all_identical": (r or {}).get("all_identical"), "rows": (r or {}).get("rows")} for n, r in rcs]}
    # INTACT stops before the limit
    it = [t for g in (x for p in prods for x in p["games"]) if g["arm"] == "INTACT" and g["status"] in ("done", "missing") for t in g.get("turns", [])]
    by_test = {}
    for p in prods:
        for g in p["games"]:
            if g["arm"] == "INTACT":
                bt = by_test.setdefault(g["test"], [0, 0])
                bt[0] += sum(1 for t in g.get("turns", []) if t["stop"] == "eos")
                bt[1] += len(g.get("turns", []))
    sh = sum(1 for t in it if t["stop"] == "eos") / len(it) if it else None
    mc["intact_eos"] = {"pass": sh is not None and sh >= 0.95 - EPS, "share": sh, "n_turns": len(it),
                        "by_test": {k: {"eos": v[0], "turns": v[1], "share": (v[0] / v[1]) if v[1] else None} for k, v in by_test.items()}}
    sm_it = [t for g in (smoke or {}).get("games", []) if g["arm"] == "INTACT" for t in g.get("turns", [])]
    mc["intact_eos"]["smoke_share"] = (sum(1 for t in sm_it if t["stop"] == "eos") / len(sm_it)) if sm_it else None
    # hashes
    rows = []
    ok = bool(zh)
    for name, p in [("smoke", smoke)] + [(p.get("tag"), p) for p in prods]:
        su = (p or {}).get("suite") or {}
        lh = su.get("loaded_hashes") or {}
        bad = [f for f, h in lh.items() if zh.get(f) != h]
        allh = su.get("hashes") or {}
        bad_all = [f for f, h in allh.items() if zh.get(f) != h] + [f for f in zh if f not in allh]
        rows.append({"call": name, "n_loaded": len(lh), "loaded_mismatch": bad, "copy_mismatch": bad_all, "commit": su.get("commit")})
        ok = ok and bool(lh) and not bad and not bad_all
    mc["hashes"] = {"pass": ok, "rows": rows}
    crashed = [(g["arm"], g["test"], g["s"], g.get("reason")) for p in prods + ([smoke] if smoke else []) for g in p["games"] if g["status"] == "crashed"]
    mc["no_crash"] = {"pass": not crashed, "crashed": crashed, "stops": [p.get("mechanical_stop") for p in prods if p.get("mechanical_stop")]}
    mc["all_pass"] = all(v["pass"] for v in mc.values() if isinstance(v, dict) and "pass" in v)
    return mc


# ------------------------------------------------------------------------------------------------ verbatim turns
def first_turns(games: list, arm: str, n: int = 12, trim: int = 400):
    for g in games:
        if g["arm"] == arm and g["test"] == "wcst" and g["s"] == 0 and g.get("files"):
            hk = [k for k in g["files"] if k.startswith("WCST/data/text/") and k.endswith("_history.json")]
            if not hk:
                return None
            msgs = g["files"][hk[0]]["run_1"]
            body = msgs[1:]
            out = []
            for i in range(0, min(len(body), 2 * n), 2):
                u = body[i]["content"]
                a = body[i + 1]["content"] if i + 1 < len(body) else None
                tl = g.get("turns") or []
                raw = tl[i // 2].get("text") if i // 2 < len(tl) else None
                out.append({"turn": i // 2 + 1, "user": u if len(u) <= trim else u[:trim] + " [...]", "assistant_stored": a, "raw_reply": raw})
            return out
    return None


# ------------------------------------------------------------------------------------------------ driver
def summarize(smoke, prods: list, run44, zh: dict, N_info, spend=None) -> dict:
    games = [g for p in prods for g in p["games"]]
    A = aggregate(games)
    fl = floors(A)
    L, D = {}, {}
    for arm in ARMS:
        for t in TESTS:
            if arm not in A and arm != "INTACT":
                continue
            lb, det = label(A, fl, arm, t) if "INTACT" in A else (None, "no INTACT")
            L.setdefault(arm, {})[t] = lb
            D.setdefault(arm, {})[t] = det
    boot = {}
    I = (A.get("INTACT") or {}).get("rapm_mc")
    for arm in ARMS:
        r = (A.get(arm) or {}).get("rapm_mc")
        if arm != "INTACT" and r and I and r.get("per_item") and I.get("per_item"):
            boot[arm] = dict(zip(("mean_diff", "lo95", "hi95"), boot_paired(r["per_item"], I["per_item"])))
    N, N_note = N_info
    R = readings(A, fl, L, N)
    mc = mechanical(smoke, prods, run44, zh, A)
    missing = [(g["arm"], g["test"], g["s"], g.get("reason")) for g in games if g["status"] == "missing"]
    verb = {arm: first_turns(games, arm) for arm in ("INTACT", "HEAVY", "LATE")}
    return {"aggregate": A, "floors": fl, "labels": L, "label_detail": D, "rapm_boot": boot, "readings": R, "N_note": N_note, "mechanical": mc,
            "missing": missing, "first_turns": verb, "spend": spend,
            "calls": [{"tag": p.get("tag"), "arms": p.get("arms"), "wall_s": p.get("wall_s"), "done": p.get("done")} for p in prods]}


def render(S: dict) -> str:
    L = []
    w = L.append
    w("LW600 Run 50: NeuroCognition (WCST, SWM, text RAPM) on the ablated Qwen3.6-27B. Pre-registration LW600_prereg_run50.md.")
    mc = S["mechanical"]
    w("")
    w(f"MECHANICAL CHECKS: {'all pass' if mc['all_pass'] else 'FAILED'}")
    an = mc["anchors"]
    w(f"  anchors (item by item on Run 44's NAME reader): {'pass' if an['pass'] else 'FAIL'}")
    for a_, r in (an.get("rows") or {}).items():
        w(f"    {r['name']:18s} Run 50 {_f(r['score_run50'])} (n {r['n_run50']}), Run 44 {_f(r['score_run44'])} (n {r['n_ref']}), prereg {r['prereg']:.3f};"
          f" items with the same correct {r['same_correct']}/{r['n_ref']}, same text {r['same_text']}/{r['n_ref']}")
    w(f"  rendering (single turn, no system message, token-identical to the harness): {'pass' if mc['render']['pass'] else 'FAIL'} "
      f"{[(r['call'], r['all_identical']) for r in mc['render']['rows']]}")
    ie = mc["intact_eos"]
    w(f"  INTACT replies end before the limit: {'pass' if ie['pass'] else 'FAIL'} share {_f(ie['share'])} of {ie['n_turns']} turns "
      f"(smoke {_f(ie.get('smoke_share'))}); by test " + ", ".join(f"{k} {v['eos']}/{v['turns']}" for k, v in ie["by_test"].items()))
    w(f"  suite files from the copy at deb6ff9, unedited (sha256 against the zip): {'pass' if mc['hashes']['pass'] else 'FAIL'} "
      + "; ".join(f"{r['call']}: {r['n_loaded']} loaded, mismatches {len(r['loaded_mismatch']) + len(r['copy_mismatch'])}" for r in mc["hashes"]["rows"]))
    w(f"  no crashed game: {'pass' if mc['no_crash']['pass'] else 'FAIL ' + str(mc['no_crash']['crashed'])}")
    w("")
    fl = S["floors"]
    I = S["aggregate"].get("INTACT", {})
    w("FLOORS (INTACT): " + ", ".join(f"{t} {'readable' if fl[t] else 'UNREADABLE (FLOOR)'}" for t in TESTS))
    w(f"  WCST accuracy {_f((I.get('wcst') or {}).get('accuracy'))} (>= 0.50), categories {_f((I.get('wcst') or {}).get('categories'), 2)} (>= 2); "
      f"SWM score {_f((I.get('swm') or {}).get('score'))} (>= 0.60), all found in {(I.get('swm') or {}).get('n_all_found')} games (>= 2); "
      f"RAPM mc {(I.get('rapm_mc') or {}).get('n_correct')}/30 (>= 9)")
    w("")
    w("PER ARM AND TEST")
    for arm in ARMS:
        a = S["aggregate"].get(arm)
        if not a:
            continue
        w(f"  {arm}")
        x = a.get("wcst")
        if x:
            w(f"    WCST  label {S['labels'].get(arm, {}).get('wcst')} ({S['label_detail'].get(arm, {}).get('wcst')})")
            w(f"          games done {x['n_done']} (s {x['s_done']}), missing {x['missing']}; accuracy {_f(x['accuracy'])}, categories {_f(x['categories'], 2)}, "
              f"repeat rate {_f(x['repeat_rate'])} (n {x['repeat_den']}), answer-not-found rate {_f(x['not_found_rate'])}, invalid rate {_f(x['invalid_rate'])}, "
              f"format share of errors {_f(x['format_share'])}, turns {x['turns']} (eos share {_f(x['eos_share'])})")
            w("          suite metrics (means): " + ", ".join(f"{k} {_f(v)}" for k, v in x["suite"].items()))
            for i, pg in enumerate(x["per_game"]):
                w(f"          game s{x['s_done'][i]}: accuracy {_f(pg['accuracy'])}, categories {pg['categories']}, trials {pg['n_trials']}, not found {pg['not_found']}, "
                  f"invalid {pg['invalid']}, repeat {pg['repeat_num']}/{pg['repeat_den']}; suite " + ", ".join(f"{k} {_f(v)}" for k, v in (pg['suite'] or {}).items()))
        x = a.get("swm")
        if x:
            w(f"    SWM   label {S['labels'].get(arm, {}).get('swm')} ({S['label_detail'].get(arm, {}).get('swm')})")
            w(f"          games done {x['n_done']} (s {x['s_done']}), missing {x['missing']}; score {_f(x['score'])}, all found in {x['n_all_found']}, guesses {_f(x['guesses'], 1)}, "
              f"invalid rate {_f(x['invalid_rate'])}, format share of errors {_f(x['format_share'])}, turns {x['turns']} (eos share {_f(x['eos_share'])})")
            w("          suite metrics (means): " + ", ".join(f"{k} {_f(v)}" for k, v in x["suite"].items()))
            for i, pg in enumerate(x["per_game"]):
                w(f"          game s{x['s_done'][i]}: " + ", ".join(f"{k} {_f(v)}" for k, v in pg.items()))
        for t in ("rapm_mc", "rapm_gen"):
            x = a.get(t)
            if x:
                lab = f"label {S['labels'].get(arm, {}).get(t)} ({S['label_detail'].get(arm, {}).get(t)})" if t == "rapm_mc" else "second measure (no label)"
                w(f"    {'RAPM mc ' if t == 'rapm_mc' else 'RAPM gen'} {lab}")
                bt = S["rapm_boot"].get(arm) if t == "rapm_mc" else None
                w(f"          done {x['n_done']}, missing {x['missing']}; accuracy {_f(x['accuracy'])} ({x['n_correct']}/{x['n']}), answer-not-found rate "
                  f"{_f(x['not_found_rate'])}, format share of errors {_f(x['format_share'])}, eos share {_f(x['eos_share'])}"
                  + (f", matches gold {x.get('matches_gold')}" if t == "rapm_gen" else "")
                  + (f"; paired diff vs INTACT {bt['mean_diff']:+.3f} [{bt['lo95']:+.3f}, {bt['hi95']:+.3f}]" if bt else ""))
    w("")
    R = S["readings"]
    r1 = R["R1"]
    w("READING 1 (is the damage confined to language?): " + r1["verdict"])
    w(f"  readable tests {r1['tests_readable']}; set aside (CONTROL IMPAIRED) {r1['set_aside_control_impaired']}; used {r1['tests_used']}")
    w(f"  HEAVY {r1['HEAVY']}; LATE {r1['LATE']}; CONTROL {r1['CONTROL']}")
    w(f"  Run 49's N: {r1['N'] if r1['N'] is not None else 'pending'} ({S['N_note']})")
    if r1.get("note"):
        w("  note: " + r1["note"])
    for key, title in (("R2", "READING 2 (strength: LIGHT, MEDIUM, HEAVY)"), ("R3", "READING 3 (depth: EARLY, LIGHT, LATE)")):
        w(title)
        for arm, v in R[key].items():
            w(f"  {arm:7s} WCST accuracy {_f(v['wcst_accuracy'])}, categories {_f(v['wcst_categories'], 2)}, SWM score {_f(v['swm_score'])}, RAPM mc {_f(v['rapm_mc'])}, "
              f"RAPM gen {_f(v['rapm_gen'])}; labels {v['labels']}")
    w(f"READING 4 (perseveration; INTACT repeat rate {_f(R['R4']['INTACT_repeat_rate'])}; WCST readable {R['R4']['wcst_readable']})")
    for arm, v in R["R4"]["arms"].items():
        if v["repeat_rate"] is not None or arm == "INTACT":
            w(f"  {arm:10s} repeat rate {_f(v['repeat_rate'])} (n {v['repeat_den']})" + ("" if arm == "INTACT" else f" -> {'PERSEVERATIVE' if v['perseverative'] else 'not perseverative'}"))
    w("READING 5 (choosing and writing: RAPM multiple choice vs generative)")
    for arm, v in R["R5"].items():
        if v["mc"] is not None or v["gen"] is not None:
            w(f"  {arm:10s} mc {_f(v['mc'])}, gen (constraint-valid, the suite's score) {_f(v['gen'])}, gen equal to the generator's answer {v['gen_matches_gold']}")
    w("")
    w("MISSING GAMES (time guard): " + (str(S["missing"]) if S["missing"] else "none"))
    w("")
    w("FIRST TWELVE WCST TURNS OF GAME 0 (verbatim; user turns trimmed at 400 characters)")
    for arm, rows in S["first_turns"].items():
        w(f"  {arm}:")
        if not rows:
            w("    (not available)")
            continue
        for r in rows:
            w(f"    [{r['turn']}] USER: {json.dumps(r['user'])}")
            w(f"         MODEL (raw): {json.dumps(r['raw_reply'])}   stored: {json.dumps(r['assistant_stored'])}")
    if S.get("spend"):
        w("")
        w(f"SPEND: {json.dumps(S['spend'])}")
    return "\n".join(L) + "\n"


def main() -> None:
    smoke_p = PARTS / "smoke_r50.json"
    smoke = json.loads(smoke_p.read_text()) if smoke_p.exists() else None
    prods = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(PARTS / "run_r50_c*.json"))) if not p.endswith("_partial.json")]
    if not prods:
        raise SystemExit(f"no production results in {PARTS}")
    r44p = WS / "results" / "lw600" / "run44_parts" / "qwen27_run.json"
    run44 = json.loads(r44p.read_text()) if r44p.exists() else None
    zh = zip_hashes(WS / "references" / "cognitiveeval_deb6ff9" / "cognitiveeval_src.zip")
    N_info = run49_N(WS / "results" / "lw600" / "run49_summary.json")
    sp = WS / "results" / "lw600" / "run50_spend.json"
    spend = json.loads(sp.read_text()) if sp.exists() else None
    S = summarize(smoke, prods, run44, zh, N_info, spend)
    txt = render(S)
    (WS / "results" / "lw600" / "run50_summary.txt").write_text(txt)
    (WS / "results" / "lw600" / "run50_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print(txt)


if __name__ == "__main__":
    main()
