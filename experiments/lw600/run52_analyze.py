"""Run 52 analysis (pre-registered: LW600_prereg_run52.md). /usr/bin/python3, stdlib and numpy only.

usage: /usr/bin/python3 experiments/lw600/run52_analyze.py [--qwen <json>] [--gemma <json>] [--ref46 <json>] [--ref48 <json>]
                                                          [--compound <txt>] [--out <prefix>] [--no-write] [--smoke]
Defaults: results/lw600/run52_parts/{qwen27,gemma27}_run_r52.json against results/lw600/run46_parts/qwen27_run_r46.json and
results/lw600/run48_parts/gemma27_run_r48.json; T of results/lw600/compound_null_v1.txt printed beside T2. Writes results/lw600/<prefix>_summary.txt
and .json (prefix default run52). --smoke: the smoke files against the smokes of Runs 46 / 48 (reproduction and accuracies only, no readings).

Definitions (the pre-registration's):
  Triples: kept two-step items with a matched one-step (second-hop) row and a first-hop row, clean-correct on all three prompts.
  Per band and arm (L0 mean = the mean target; L0 zero = the zero target), on the triples; control = rand_raw (zero-target norm, Run 46's control):
    s2 = acc(two-step, arm) / acc(two-step, control); h1 = the same for the first hop; h2 = the same for the second hop.
    T2 = s2 - h1 * h2.
    u  = [n(two-step right and second hop right | arm) / n(second hop right | arm)] / [the same under the control]: the share of two-step items
         answered correctly among the triples whose second hop is answered correctly under the same arm, over that share under the control.
         Not available when n(second hop right) is 0 under the arm or the control, or the control's share is 0.
  Paired bootstrap over triples (10000 resamples, numpy default_rng seed 34, 2.5 / 97.5 percentiles of the resamples where the statistic is
  defined; the number of undefined resamples is printed). Same resamples for T2 and u - h1 within a band and target.
  Damage: s2 under the mean target <= 0.85.
  Reading 1 per damaged band (mean target): FURTHER T2 <= -0.10 and hi < 0; AS ITS HOPS |T2| <= 0.10 and lo <= 0 <= hi; LESS T2 >= +0.10 and
    lo > 0; else UNCLEAR. Per model: COMPOSITION HIT (>= 1 FURTHER, no LESS); RECALL EXPLAINS IT (no FURTHER, at least half AS ITS HOPS or LESS);
    else MIXED; no damaged band: NOT APPLICABLE.
  Reading 2 per damaged band: d = u - h1. USED WHERE IT CANNOT BE SAID: d >= 0.15 and lo > 0. SAID WHERE IT CANNOT BE USED: h1 - u >= 0.15 and
    its interval above 0 (d <= -0.15 and hi < 0). Else ABOUT THE SAME. u not available: NOT AVAILABLE.
  Reading 3: per band the 2 x 2 table, two-step right against both hops right, over the triples.
  Credence C: before 0.12; COMPOSITION HIT in either model 0.45; RECALL EXPLAINS IT in both 0.05; otherwise 0.12.
  Mechanical checks: the two-step and second-hop streams equal Run 46 / Run 48 item by item for every band and arm both have; >= 40 triples per model.
    Addendum 1 (LW600_prereg_run52_addendum.md), Gemma only: a condition reproduces Run 48 if at most 3 items differ and the accuracy differs by
    at most 0.03; the number of differing items and both accuracies are printed for every condition. Rows and targets of the two streams stay
    exact; the clean_ok lists are held to the same item tolerance (at most 3 rows), an application of the addendum to the clean pass. Qwen: exact.
    The determinism probe (result r52_det: the two-step clean pass run twice in the same container) is printed.
  Also printed: Reading 3's 2 x 2 counts for every band (damaged bands marked), and per damaged band the ten most frequent wrong first-hop
    replies under the mean target (greedy token pred_str) with their bridges, on the first-hop rows that are clean-correct.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
RES = WS / "results" / "lw600"
MODELS = {"qwen27": {"label": "Qwen3.6-27B", "ref_run": "Run 46", "cn": "Qwen3.6-27B (Run 46)",
                     "bands": {"EARLY-O": (24, 39), "MID": (40, 47), "EM": (24, 47), "LATE-P": (48, 59), "LATE-W": (40, 59), "HEAVY": (28, 59),
                               "FULL": (24, 59)}},
          "gemma27": {"label": "Gemma-3-27B-it", "ref_run": "Run 48", "cn": "Gemma-3-27B-it (Run 48)",
                      "bands": {"EARLY": (24, 38), "EM": (24, 46), "LATE-W": (39, 57), "LATE-P": (47, 57), "FULL": (24, 57)}}}
QWEN_LATE = ("LATE-P", "LATE-W", "HEAVY", "FULL")  # 48-59, 40-59, 28-59, 24-59
ARMS = [("L0", "mean", "mean"), ("L0", "zero", "zero")]
CTRL = ("rand_raw", "zero")
STREAMS = ("two", "one", "hop1")
NBOOT = 10000
SEED = 34
DAMAGE = 0.85
MIN_TRIPLES = 40
EPS = 1e-12
CRED_BEFORE = {"qwen27": {"COMPOSITION HIT": 0.07, "RECALL EXPLAINS IT": 0.70}, "gemma27": {"COMPOSITION HIT": 0.12, "RECALL EXPLAINS IT": 0.60}}
OUT: list = []
TOL = {"gemma27": {"items": 3, "acc": 0.03}}  # addendum 1; Qwen exact


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def f3(x, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def iv(v, sign=True):
    return "n/a" if v is None else f"{f3(v[0], sign)} [{f3(v[1], sign)},{f3(v[2], sign)}]"


# ------------------------------------------------------------------------------------------------ pure functions (run52_cputest.py tests them)
def ratio(a, b):
    return None if b == 0 else a / b


def stats_point(t2a, t2c, h1a, h1c, h2a, h2c):
    """per-triple 0/1 lists (two-step, first hop, second hop; arm and control) -> dict of s2, h1, h2, T2, u and counts"""
    n = len(t2a)
    s2 = ratio(sum(t2a), sum(t2c))
    h1 = ratio(sum(h1a), sum(h1c))
    h2 = ratio(sum(h2a), sum(h2c))
    T2 = None if None in (s2, h1, h2) else s2 - h1 * h2
    na = sum(h2a)
    ka = sum(1 for x, y in zip(t2a, h2a) if x and y)
    nc = sum(h2c)
    kc = sum(1 for x, y in zip(t2c, h2c) if x and y)
    sha, shc = ratio(ka, na), ratio(kc, nc)
    u = None if (sha is None or shc is None or shc == 0) else sha / shc
    return {"n": n, "acc": {"two": [sum(t2a) / n if n else None, sum(t2c) / n if n else None],
                            "hop1": [sum(h1a) / n if n else None, sum(h1c) / n if n else None],
                            "hop2": [sum(h2a) / n if n else None, sum(h2c) / n if n else None]},
            "s2": s2, "h1": h1, "h2": h2, "T2": T2, "u": u, "u_minus_h1": None if (u is None or h1 is None) else u - h1,
            "u_counts": {"arm": [ka, na], "ctrl": [kc, nc]}}


def boot_stats(t2a, t2c, h1a, h1c, h2a, h2c, nboot: int = NBOOT, seed: int = SEED):
    """paired bootstrap over triples: 95% intervals of T2 and u - h1 (and s2, h1, h2, u). Returns {stat: (lo, hi, n_undefined)}"""
    X = np.array([t2a, t2c, h1a, h1c, h2a, h2c], dtype=np.int64)  # [6, n]
    n = X.shape[1]
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(nboot, n))
    S = X[:, idx].sum(-1).astype(float)  # [6, nboot]
    both_a = (X[0] * X[4])[idx].sum(-1).astype(float)
    both_c = (X[1] * X[5])[idx].sum(-1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = np.where(S[1] > 0, S[0] / S[1], np.nan)
        h1 = np.where(S[3] > 0, S[2] / S[3], np.nan)
        h2 = np.where(S[5] > 0, S[4] / S[5], np.nan)
        sha = np.where(S[4] > 0, both_a / S[4], np.nan)
        shc = np.where(S[5] > 0, both_c / S[5], np.nan)
        u = np.where(shc > 0, sha / shc, np.nan)
    T2 = s2 - h1 * h2
    out = {}
    for k, v in (("s2", s2), ("h1", h1), ("h2", h2), ("T2", T2), ("u", u), ("u_minus_h1", u - h1)):
        ok = np.sort(v[~np.isnan(v)])
        m = len(ok)
        out[k] = (float(ok[int(0.025 * m)]), float(ok[int(0.975 * m) - 1]), int(nboot - m)) if m else (None, None, nboot)
    return out


def damaged(s2_mean) -> bool:
    return s2_mean is not None and s2_mean <= DAMAGE + EPS


def label_r1(T2, lo, hi):
    if T2 is None or lo is None:
        return "NOT AVAILABLE"
    if T2 <= -0.10 + EPS and hi < 0 - EPS:
        return "FURTHER"
    if abs(T2) <= 0.10 + EPS and lo <= 0 + EPS and hi >= 0 - EPS:
        return "AS ITS HOPS"
    if T2 >= 0.10 - EPS and lo > 0 + EPS:
        return "LESS"
    return "UNCLEAR"


def label_r1_model(labels: list) -> str:
    """labels of the damaged bands"""
    if not labels:
        return "NOT APPLICABLE"
    if "FURTHER" in labels and "LESS" not in labels:
        return "COMPOSITION HIT"
    if "FURTHER" not in labels and sum(1 for x in labels if x in ("AS ITS HOPS", "LESS")) * 2 >= len(labels):
        return "RECALL EXPLAINS IT"
    return "MIXED"


def label_r2(d, lo, hi):
    if d is None or lo is None:
        return "NOT AVAILABLE"
    if d >= 0.15 - EPS and lo > 0 + EPS:
        return "USED WHERE IT CANNOT BE SAID"
    if -d >= 0.15 - EPS and hi < 0 - EPS:
        return "SAID WHERE IT CANNOT BE USED"
    return "ABOUT THE SAME"


def credence_c(model_labels: dict) -> tuple:
    v = list(model_labels.values())
    if "COMPOSITION HIT" in v:
        return 0.45, "COMPOSITION HIT in at least one model"
    if len(v) == 2 and all(x == "RECALL EXPLAINS IT" for x in v):
        return 0.05, "RECALL EXPLAINS IT in both models"
    return 0.12, "otherwise (" + ", ".join(f"{k} {x}" for k, x in model_labels.items()) + ")"


def triples_of(r: dict) -> list:
    """[(kept index i, two row, one row, hop1 row)] for the items clean-correct on all three prompts"""
    S = r["streams"]
    if "hop1" not in S:
        return []
    one = {it: j for j, it in enumerate(S["one"]["row_item"])}
    hop = {it: k for k, it in enumerate(S["hop1"]["row_item"])}
    two = {it: i for i, it in enumerate(S["two"]["row_item"])}
    out = []
    for it in sorted(two):
        if it in one and it in hop:
            i, j, k = two[it], one[it], hop[it]
            if S["two"]["clean_ok"][i] and S["one"]["clean_ok"][j] and S["hop1"]["clean_ok"][k]:
                out.append((it, i, j, k))
    return out


def reproduce(r: dict, ref: dict, tol: dict | None = None) -> dict:
    """the two-step and second-hop streams against a reference run, item by item; tol None = exact, else {"items": k, "acc": a} (addendum 1)"""
    res = {"streams_same": {}, "conds": {}, "n_compared": 0, "n_same": 0, "missing": [], "tol": tol, "clean_ok_diff": {}, "streams_within": {}}
    for s in ("two", "one"):
        a, b = r["streams"].get(s, {}), ref["streams"].get(s, {})
        res["streams_same"][s] = (a.get("row_item") == b.get("row_item") and a.get("clean_ok") == b.get("clean_ok") and a.get("tgt") == b.get("tgt"))
        ca, cb = a.get("clean_ok") or [], b.get("clean_ok") or []
        res["clean_ok_diff"][s] = sum(1 for x, y in zip(ca, cb) if x != y) if len(ca) == len(cb) else None
        res["streams_within"][s] = (a.get("row_item") == b.get("row_item") and a.get("tgt") == b.get("tgt") and res["clean_ok_diff"][s] is not None
                                    and (res["clean_ok_diff"][s] == 0 if tol is None else res["clean_ok_diff"][s] <= tol["items"]))
    for c, v in r["conds"].items():
        if c.split("|")[0] not in ("two", "one"):
            continue
        if c not in ref["conds"]:
            res["missing"].append(c)
            continue
        a, b = v["vals"], ref["conds"][c]["vals"]
        same = a == b
        nd = sum(1 for x, y in zip(a, b) if x != y) if len(a) == len(b) else None
        acc_a, acc_b = v.get("acc"), ref["conds"][c].get("acc")
        dacc = None if (acc_a is None or acc_b is None) else abs(acc_a - acc_b)
        within = same if tol is None else (nd is not None and nd <= tol["items"] and dacc is not None and dacc <= tol["acc"] + EPS)
        res["conds"][c] = {"same": same, "n_diff": nd, "acc": acc_a, "ref_acc": acc_b, "acc_absdiff": dacc, "within": within,
                           "removed_same": v.get("removed_old") == ref["conds"][c].get("removed_old")}
        res["n_compared"] += 1
        res["n_same"] += int(same)
    res["n_within"] = sum(1 for v in res["conds"].values() if v["within"])
    if tol is None:
        res["ok"] = res["n_compared"] > 0 and res["n_same"] == res["n_compared"] and all(res["streams_same"].values()) and not res["missing"]
    else:
        res["ok"] = res["n_compared"] > 0 and res["n_within"] == res["n_compared"] and all(res["streams_within"].values()) and not res["missing"]
    return res


def parse_compound(path: Path) -> dict:
    """{(section label, band, target): (T, lo, hi)} from compound_null_v1.txt"""
    out = {}
    if not path.exists():
        return out
    sec = None
    for ln in path.read_text().splitlines():
        m = re.match(r"== (.+): \d+ matched pairs", ln)
        if m:
            sec = m.group(1)
            continue
        m = re.match(r"\s+(\S+)\s+\((\d+)-(\d+)\)\s+(mean|zero)\s+\S+\s+\S+\s+\S+\s+([+-]\d\.\d+) \[([+-]\d\.\d+),([+-]\d\.\d+)\]", ln)
        if m and sec:
            out[(sec, m.group(1), m.group(4))] = (float(m.group(5)), float(m.group(6)), float(m.group(7)))
    return out


# ------------------------------------------------------------------------------------------------------------------------------- per model
def analyze_model(mk: str, r: dict, ref: dict | None, comp: dict, smoke: bool = False) -> dict:
    M = MODELS[mk]
    C = r["conds"]
    bands = [b for b in M["bands"] if any(c.split("|")[1] == b for c in C)]
    say(f"\n################ {M['label']} ({mk}): {r.get('model_id')}, stage {r.get('stage')}, done {r.get('done')}, {len(C)} conditions, "
        f"skipped {len(r.get('skipped') or [])}, errors {len(r.get('errors') or {})}, wall {r.get('wall_s', 0) / 60:.1f} min")
    out = {"model": mk, "bands": {}, "mech": {}}
    # ---- mechanical
    say("\n== 0. Mechanical checks")
    mech_ok = True
    exp = [f"{s}|{b}|{a}|{t}" for b in (bands if smoke else M["bands"]) for s in STREAMS for a, t in (("L0", "zero"), ("rand_raw", "zero"), ("L0", "mean"))]
    miss = [c for c in exp if c not in C]
    inc = [c for c, v in C.items() if not v.get("complete", True) or any(x is None for x in v["vals"])]
    run_ok = bool(r.get("done")) and not r.get("errors") and not r.get("skipped") and not miss and not inc
    say(f"  run complete: done {r.get('done')}, errors {len(r.get('errors') or {})}, skipped {len(r.get('skipped') or [])}, expected conditions missing "
        f"{len(miss)}, incomplete {len(inc)} -> {'OK' if run_ok else 'NOT OK'}")
    mech_ok &= run_ok
    if ref is not None:
        tol = None if smoke else TOL.get(mk)
        rp = reproduce(r, ref, tol)
        bad = [c for c, v in rp["conds"].items() if not v["same"]]
        say(f"  reproduction of {M['ref_run']} ({ref.get('stage')}), rule: "
            + ("exact, item by item" if tol is None else f"addendum 1: per condition at most {tol['items']} items differ and |acc difference| <= {tol['acc']}; "
               f"rows and targets exact, clean_ok at most {tol['items']} rows") + ": "
            f"streams two / one rows, targets and clean_ok identical {rp['streams_same']} (clean_ok rows differing {rp['clean_ok_diff']}); "
            f"{rp['n_same']} of {rp['n_compared']} conditions (two-step and second hop, every band and arm both runs have) equal item by item; "
            + (f"{rp['n_within']} of {rp['n_compared']} within the tolerance; " if tol is not None else "")
            + f"removed norm identical in {sum(1 for v in rp['conds'].values() if v['removed_same'])} of {rp['n_compared']}"
            + (f"; not in the reference: {rp['missing']}" if rp["missing"] else ""))
        if tol is not None:
            say("    per condition: items differing, acc Run 52 / reference, |difference|, within")
            for c, v in rp["conds"].items():
                say(f"    {c:28s} {v['n_diff']} items  acc {f3(v['acc'])} / {f3(v['ref_acc'])}  |d| {f3(v['acc_absdiff'])}  {'within' if v['within'] else 'OUTSIDE'}")
        for c in bad:
            say(f"    DIFFERS {c}: {rp['conds'][c]['n_diff']} items, acc {rp['conds'][c]['acc']} vs {rp['conds'][c]['ref_acc']}")
        say(f"  REPRODUCED{' (within the addendum-1 tolerance)' if tol is not None else ''}: {rp['ok']}")
        mech_ok &= rp["ok"]
        out["mech"]["reproduction"] = {k: rp[k] for k in ("streams_same", "n_compared", "n_same", "missing", "ok", "tol", "clean_ok_diff", "streams_within", "n_within")}
        out["mech"]["reproduction"]["differs"] = bad
        out["mech"]["reproduction"]["per_cond"] = {c: {k: v[k] for k in ("n_diff", "acc", "ref_acc", "acc_absdiff", "within")} for c, v in rp["conds"].items()}
    else:
        say("  reproduction: reference file missing -> NOT CHECKED")
        mech_ok = False
    S = r["streams"]
    TR = triples_of(r)
    n2, n1, nh = S["two"]["n"], S["one"]["n"], S.get("hop1", {}).get("n", 0)
    say(f"  rows: two-step {n2} (clean re-check {sum(S['two']['clean_ok'])}), second hop {n1} (clean-correct {sum(S['one']['clean_ok'])}), first hop {nh} "
        f"(clean-correct {sum(S.get('hop1', {}).get('clean_ok', []))}); triples (clean-correct on all three) {len(TR)}")
    if not smoke:
        tri_ok = len(TR) >= MIN_TRIPLES
        say(f"  triples >= {MIN_TRIPLES}: {'PASS' if tri_ok else 'FAIL'}")
        mech_ok &= tri_ok
    if mk == "gemma27" and r.get("normchk"):
        say(f"  (Run 48's norm check, reported: rand_raw vs L0 zero removed norm max relative difference {r['normchk'].get('max_rel')} over {r['normchk'].get('n')})")
    dp = r.get("r52_det")
    if dp is not None:
        say(f"  (addendum 1 determinism probe, reported: the two-step clean pass run twice in the same container on the same batches, {dp.get('n')} rows: "
            + (f"ERROR {dp['error']}" if "error" in dp else
               f"greedy tokens agree {dp.get('pred_agree')} ({len(dp.get('items_pred_differ') or [])} rows differ), clean ranks agree {dp.get('ranks_agree')} "
               f"({len(dp.get('items_rank_differ') or [])} rows, {dp.get('rank_cells_differ')} rank cells differ), any difference {len(dp.get('items_any_differ') or [])} rows; "
               f"clean-correct pass 1 {dp.get('clean_ok_1')}, pass 2 {dp.get('clean_ok_2')}; AGREE {dp.get('agree')})"))
        out["mech"]["det_probe"] = {k: v for k, v in dp.items() if k not in ("pred2", "rank_cells_differ_first")}
    elif mk == "gemma27" and not smoke:
        say("  (addendum 1 determinism probe: not in the results file)")
    say("MECHANICAL CHECKS PASS" if mech_ok else "MECHANICAL FAILURE")
    out["mech"]["ok"] = mech_ok
    out["mech"]["n_triples"] = len(TR)
    out["mech"]["run_complete"] = run_ok
    # hop1 rows listing
    items = r.get("items") or []
    rows = []
    for k, it in enumerate(S.get("hop1", {}).get("row_item", [])):
        h = items[it].get("hop1") or {}
        rows.append({"item": it, "id": items[it].get("id"), "prompt": h.get("prompt"), "fed": h.get("fed"), "bridge": h.get("bridge"), "target": h.get("target"),
                     "target_str": h.get("target_str"), "clean_ok": S["hop1"]["clean_ok"][k], "clean_pred_str": h.get("clean_pred_str")})
    out["hop1_rows"] = rows
    say(f"  first-hop rows not clean-correct ({sum(1 for x in rows if not x['clean_ok'])}): "
        + "; ".join(f"{x['id']} {x['bridge']!r} target {x['target_str']!r} clean wrote {x['clean_pred_str']!r}" for x in rows if not x["clean_ok"]))
    # ---- per band
    hop_all = [k for k, ok in enumerate(S.get("hop1", {}).get("clean_ok", [])) if ok]
    say(f"\n== 1. Per band, on the {len(TR)} triples (control = rand_raw). acc arm / control for two-step, first hop, second hop; s2, h1, h2; "
        "T2 = s2 - h1 h2 [95%]; u [95%] with its counts (two-step right and second hop right / second hop right, arm and control); u - h1 [95%]; "
        "T of compound_null_v1 (second-hop squared, Runs 46 / 48) beside")
    for b in bands:
        lo_, hi_ = M["bands"][b]
        say(f"\n  {b} ({lo_}-{hi_})")
        bo = {}
        for arm, tgt, tn in ARMS:
            ka, kc = f"{arm}|{tgt}", f"{CTRL[0]}|{CTRL[1]}"
            keys = [f"{s}|{b}|{x}" for s in STREAMS for x in (ka, kc)]
            if any(k not in C for k in keys):
                say(f"    {tn}: conditions missing")
                continue
            V = {k: C[k]["vals"] for k in keys}
            t2a = [V[f"two|{b}|{ka}"][i] for _, i, j, k in TR]
            t2c = [V[f"two|{b}|{kc}"][i] for _, i, j, k in TR]
            h1a = [V[f"hop1|{b}|{ka}"][k] for _, i, j, k in TR]
            h1c = [V[f"hop1|{b}|{kc}"][k] for _, i, j, k in TR]
            h2a = [V[f"one|{b}|{ka}"][j] for _, i, j, k in TR]
            h2c = [V[f"one|{b}|{kc}"][j] for _, i, j, k in TR]
            pt = stats_point(t2a, t2c, h1a, h1c, h2a, h2c)
            bs = boot_stats(t2a, t2c, h1a, h1c, h2a, h2c) if TR else {}
            T2v = [pt["T2"], *(bs.get("T2", (None, None, 0))[:2])] if pt["T2"] is not None else None
            dv = [pt["u_minus_h1"], *(bs.get("u_minus_h1", (None, None, 0))[:2])] if pt["u_minus_h1"] is not None else None
            uv = [pt["u"], *(bs.get("u", (None, None, 0))[:2])] if pt["u"] is not None else None
            cn = comp.get((M["cn"], b, tn))
            a = pt["acc"]
            say(f"    {tn:4s} acc two {f3(a['two'][0])}/{f3(a['two'][1])}  hop1 {f3(a['hop1'][0])}/{f3(a['hop1'][1])}  hop2 {f3(a['hop2'][0])}/{f3(a['hop2'][1])}"
                f" | s2 {f3(pt['s2'])} h1 {f3(pt['h1'])} h2 {f3(pt['h2'])} h1*h2 {f3(None if None in (pt['h1'], pt['h2']) else pt['h1'] * pt['h2'])}")
            say(f"         T2 {iv(T2v)} (undefined resamples {bs.get('T2', (0, 0, 0))[2]})"
                + (f" | compound_null_v1 T {cn[0]:+.3f} [{cn[1]:+.3f},{cn[2]:+.3f}]" if cn else " | compound_null_v1 T: none for this band"))
            say(f"         u {iv(uv, sign=False) if uv else 'NOT AVAILABLE'} (arm {pt['u_counts']['arm'][0]}/{pt['u_counts']['arm'][1]} triples, control "
                f"{pt['u_counts']['ctrl'][0]}/{pt['u_counts']['ctrl'][1]}; undefined resamples {bs.get('u', (0, 0, 0))[2]}); u - h1 "
                f"{iv(dv) if dv else 'NOT AVAILABLE'} (undefined resamples {bs.get('u_minus_h1', (0, 0, 0))[2]})")
            # Reading 3 table
            tab = {"both_two": 0, "both_not": 0, "notboth_two": 0, "notboth_not": 0}
            for x2, x1, xh in zip(t2a, h1a, h2a):
                tab[("both" if (x1 and xh) else "notboth") + ("_two" if x2 else "_not")] += 1
            # first hop on all clean-correct first-hop rows
            hv = C[f"hop1|{b}|{ka}"]["vals"]
            hc = C[f"hop1|{b}|{kc}"]["vals"]
            hk = sum(hv[k] for k in hop_all)
            bo[tn] = {**pt, "T2_ci": T2v, "u_ci": uv, "u_minus_h1_ci": dv, "boot": bs, "compound_T": cn, "r3": tab,
                      "hop1_all": {"n": len(hop_all), "arm": hk / len(hop_all) if hop_all else None, "ctrl": sum(hc[k] for k in hop_all) / len(hop_all) if hop_all else None,
                                   "wilson": wilson(hk, len(hop_all))},
                      "removed_hop1": C[f"hop1|{b}|{ka}"].get("removed_old"), "removed_hop1_ctrl": C[f"hop1|{b}|{kc}"].get("removed_old")}
        m = bo.get("mean")
        if m is not None and not smoke:
            dmg = damaged(m["s2"])
            bo["damage"] = dmg
            if dmg:
                bo["r1"] = label_r1(m["T2"], *(m["T2_ci"][1:] if m["T2_ci"] else (None, None)))
                bo["r2"] = label_r2(m["u_minus_h1"], *(m["u_minus_h1_ci"][1:] if m["u_minus_h1_ci"] else (None, None)))
            say(f"    damage (s2 mean {f3(m['s2'])} <= {DAMAGE}): {'yes' if dmg else 'no'}" + (f"; Reading 1: {bo['r1']}; Reading 2: {bo['r2']}" if dmg else ""))
            z = bo.get("zero")
            if z is not None:
                say(f"    (zero target, beside, no rule: s2 {f3(z['s2'])}, T2 {iv(z['T2_ci'])} -> would read {label_r1(z['T2'], *(z['T2_ci'][1:] if z['T2_ci'] else (None, None)))}; "
                    f"u - h1 {iv(z['u_minus_h1_ci']) if z['u_minus_h1_ci'] else 'NOT AVAILABLE'} -> would read "
                    f"{label_r2(z['u_minus_h1'], *(z['u_minus_h1_ci'][1:] if z['u_minus_h1_ci'] else (None, None)))})")
        if bo.get("damage") and "mean" in bo:
            wr = wrong_hop1(r, b, hop_all)
            bo["hop1_wrong_top10"] = wr
            say(f"    first hop under the mean target, wrong replies on the {len(hop_all)} clean-correct first-hop rows ({wr['n_wrong']} wrong, {wr['n_distinct']} distinct); "
                "ten most frequent: " + "; ".join(f"{x['reply']!r} x{x['n']} (bridges {', '.join(f'{k} {n}' for k, n in x['bridges'])})" for x in wr["top"]))
        out["bands"][b] = bo
    return out


def wrong_hop1(r: dict, b: str, rows: list, k: int = 10) -> dict:
    """the most frequent greedy replies of the first hop under L0 mean on band b among the given rows where the reply is wrong, with bridges"""
    c = r["conds"][f"hop1|{b}|L0|mean"]
    ps = c.get("pred_str") or [None] * len(c["vals"])
    items = r.get("items") or []
    ri = r["streams"]["hop1"]["row_item"]
    cnt: dict = {}
    for row in rows:
        if c["vals"][row]:
            continue
        rep = ps[row]
        br = (items[ri[row]].get("hop1") or {}).get("bridge")
        cnt.setdefault(rep, {})
        cnt[rep][br] = cnt[rep].get(br, 0) + 1
    tot = sorted(cnt.items(), key=lambda x: (-sum(x[1].values()), str(x[0])))
    top = [{"reply": rep, "n": sum(d.values()), "bridges": sorted(d.items(), key=lambda x: (-x[1], str(x[0])))} for rep, d in tot[:k]]
    return {"n_wrong": sum(sum(d.values()) for d in cnt.values()), "n_distinct": len(cnt), "top": top}


def main(argv) -> None:
    def opt(n, d=None):
        return argv[argv.index(n) + 1] if n in argv else d

    smoke = "--smoke" in argv
    st = "smoke" if smoke else "run"
    paths = {"qwen27": Path(opt("--qwen", RES / "run52_parts" / f"qwen27_{st}_r52.json")),
             "gemma27": Path(opt("--gemma", RES / "run52_parts" / f"gemma27_{st}_r52.json"))}
    refs = {"qwen27": Path(opt("--ref46", RES / "run46_parts" / f"qwen27_{st}_r46.json")),
            "gemma27": Path(opt("--ref48", RES / "run48_parts" / f"gemma27_{st}_r48.json"))}
    comp = parse_compound(Path(opt("--compound", RES / "compound_null_v1.txt")))
    prefix = opt("--out", "run52_smoke" if smoke else "run52")
    OUT.clear()
    say(f"Run 52 analysis{' (SMOKE: reproduction and accuracies only, no readings)' if smoke else ''} (LW600_prereg_run52.md)")
    say(f"inputs: {', '.join(f'{k} {v.name}' for k, v in paths.items())}; references {', '.join(f'{k} {v.name}' for k, v in refs.items())}; "
        f"compound_null_v1 entries {len(comp)}")
    res = {"models": {}}
    for mk, p in paths.items():
        if not p.exists():
            say(f"\n################ {MODELS[mk]['label']}: no results file {p} -> not analysed")
            continue
        r = json.loads(p.read_text())
        ref = json.loads(refs[mk].read_text()) if refs[mk].exists() else None
        res["models"][mk] = analyze_model(mk, r, ref, comp, smoke)
        res["models"][mk]["examples_src"] = {"items": r.get("items"), "streams": {s: {"row_item": r["streams"][s]["row_item"]} for s in r["streams"]}}
    if not smoke:
        readings(res)
        examples(res, paths)
        reported(res)
    for m in res["models"].values():
        m.pop("examples_src", None)
    if "--no-write" not in argv:
        (RES / f"{prefix}_summary.txt").write_text("\n".join(OUT) + "\n")
        (RES / f"{prefix}_summary.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"wrote results/lw600/{prefix}_summary.txt / .json")


def readings(res: dict) -> None:
    say("\n== PRE-REGISTERED READINGS (mean target decides; the zero target is reported beside every number above)")
    mlab = {}
    for mk, m in res["models"].items():
        M = MODELS[mk]
        if not m["mech"]["ok"]:
            say(f"  {M['label']}: MECHANICAL FAILURE -> readings not made for this model")
            continue
        dmg = [b for b, v in m["bands"].items() if v.get("damage")]
        say(f"\n  {M['label']}: bands with damage (s2 mean <= {DAMAGE}): {dmg or 'none'}; without: {[b for b in m['bands'] if b not in dmg]}")
        say("  Reading 1 (per damaged band, mean target): " + "; ".join(f"{b} T2 {iv(m['bands'][b]['mean']['T2_ci'])} -> {m['bands'][b]['r1']}" for b in dmg))
        lab = label_r1_model([m["bands"][b]["r1"] for b in dmg])
        mlab[mk] = lab
        m["reading1"] = lab
        say(f"  LABEL READING 1 ({M['label']}): {lab}   (credence before: COMPOSITION HIT {CRED_BEFORE[mk]['COMPOSITION HIT']}, RECALL EXPLAINS IT "
            f"{CRED_BEFORE[mk]['RECALL EXPLAINS IT']})")
        say("  Reading 2 (per damaged band, u - h1, mean target): " + "; ".join(
            f"{b} {iv(m['bands'][b]['mean']['u_minus_h1_ci']) if m['bands'][b]['mean']['u_minus_h1_ci'] else 'u not available'} -> {m['bands'][b]['r2']}" for b in dmg))
        say("  Reading 3 (mean target; zero beside): two-step right against both hops right, item by item over the triples")
        for b, v in m["bands"].items():
            t, z = v["mean"]["r3"], v["zero"]["r3"]
            nb, nn = t["both_two"] + t["both_not"], t["notboth_two"] + t["notboth_not"]
            zb, zn = z["both_two"] + z["both_not"], z["notboth_two"] + z["notboth_not"]
            say(f"    {b:8s} {'[damage]' if v.get('damage') else '[no damage]'} mean: both hops right {nb} (two-step right {t['both_two']}, wrong {t['both_not']}); not both {nn} (two-step right {t['notboth_two']}, "
                f"wrong {t['notboth_not']}) | zero: both {zb} ({z['both_two']} right, {z['both_not']} wrong); not both {zn} ({z['notboth_two']} right, {z['notboth_not']} wrong)")
    say("\n  Credences")
    if "qwen27" in res["models"] and res["models"]["qwen27"]["mech"]["ok"]:
        q = res["models"]["qwen27"]["bands"]
        hit = [b for b in QWEN_LATE if q.get(b, {}).get("r2") == "USED WHERE IT CANNOT BE SAID"]
        say(f"    USED WHERE IT CANNOT BE SAID in at least one late Qwen band (48-59, 40-59, 28-59, 24-59) (before 0.45): {'yes ' + str(hit) if hit else 'no'}")
    said = [(mk, b) for mk, m in res["models"].items() if m["mech"]["ok"] for b, v in m["bands"].items() if v.get("r2") == "SAID WHERE IT CANNOT BE USED"]
    say(f"    SAID WHERE IT CANNOT BE USED in any band of either model (before 0.10): {'yes ' + str(said) if said else 'no'}")
    if len(mlab) == 2:
        c, why = credence_c(mlab)
        say(f"    CREDENCE C = \"the paper's ablation hits the combining of two facts beyond its cost on recalling each\": before 0.12 -> {c} ({why})")
    else:
        say(f"    CREDENCE C: not updated (readings for {sorted(mlab)} only); stays 0.12")
    res["credence_C"] = credence_c(mlab)[0] if len(mlab) == 2 else 0.12
    res["reading1"] = mlab


def examples(res: dict, paths: dict) -> None:
    if "qwen27" not in res["models"]:
        return
    r = json.loads(paths["qwen27"].read_text())
    m = res["models"]["qwen27"]
    b = "LATE-P"
    C = r["conds"]
    TR = triples_of(r)
    pats = {}
    for it, i, j, k in TR:
        p = (C[f"two|{b}|L0|mean"]["vals"][i], C[f"hop1|{b}|L0|mean"]["vals"][k], C[f"one|{b}|L0|mean"]["vals"][j])
        pats.setdefault(p, []).append((it, i, j, k))
    pick = []
    for p in sorted(pats, key=lambda x: (-sum(x), x)):
        pick.append(pats[p][0])
    for p in sorted(pats):
        for x in pats[p][1:]:
            if len(pick) >= 5:
                break
            if x not in pick:
                pick.append(x)
    pick = pick[:5]
    say(f"\n== Examples: Qwen, {b} (48-59), mean target; the first triple of each outcome pattern (two-step, first hop, second hop), then the next in "
        f"pattern order, five in all. Patterns over {len(TR)} triples: " + ", ".join(f"{''.join('R' if v else 'W' for v in p)} {len(x)}" for p, x in sorted(pats.items())))
    for it, i, j, k in pick:
        I = r["items"][it]
        def w(s, row):
            c = C[f"{s}|{b}|L0|mean"]
            return f"{'RIGHT' if c['vals'][row] else 'WRONG'} (wrote {c.get('pred_str', [None] * (row + 1))[row]!r})"
        say(f"  {I['id']}: two-step '...{I['fed_tail'][-60:]}' -> {I['answer']!r}: {w('two', i)}; first hop {I['hop1']['prompt']!r} -> {I['hop1']['bridge']!r}: "
            f"{w('hop1', k)}; second hop {I['one']['prompt']!r}: {w('one', j)}")


def reported(res: dict) -> None:
    say("\n== Reported without a rule")
    for mk, m in res["models"].items():
        say(f"  {MODELS[mk]['label']}: triples {m['mech']['n_triples']}")
        say("   first-hop accuracy on all rows clean-correct on the first hop (n), L0 mean / L0 zero / rand_raw; removed ||d||/||h|| on the first-hop stream (mean, zero, rand_raw)")
        for b, v in m["bands"].items():
            hm, hz = v["mean"]["hop1_all"], v["zero"]["hop1_all"]
            say(f"    {b:8s} n {hm['n']}: mean {f3(hm['arm'])} [{f3(hm['wilson'][0])},{f3(hm['wilson'][1])}]  zero {f3(hz['arm'])} [{f3(hz['wilson'][0])},{f3(hz['wilson'][1])}]  "
                f"rand_raw {f3(hm['ctrl'])} | removed mean {f3(v['mean']['removed_hop1'])}, zero {f3(v['zero']['removed_hop1'])}, rand_raw {f3(v['mean']['removed_hop1_ctrl'])}")


if __name__ == "__main__":
    main(sys.argv[1:])
