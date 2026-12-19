"""Run 52b analysis (pre-registered: LW600_prereg_run52b.md). /usr/bin/python3, stdlib and numpy only. Reuses run52_analyze.py's pure functions by import
(stats_point, boot_stats, label_r1, label_r1_model, label_r2, damaged: Run 52's definitions and thresholds, unchanged).

usage: /usr/bin/python3 experiments/lw600/run52b_analyze.py [--qwen <json>] [--gemma <json>] [--ref52q <json>] [--ref52g <json>] [--forms <json>] [--out <prefix>]
                                                           [--no-write] [--smoke]
Defaults: results/lw600/run52b_parts/{qwen27,gemma27}_run_r52b.json against results/lw600/run52_parts/{qwen27,gemma27}_run_r52.json; forms
experiments/lw600/data/run52b_forms_v2.json. Writes results/lw600/<prefix>_summary.txt / .json, results/lw600/<prefix>_peritem.json,
results/lw600/run52b_judge/replies_blind.jsonl and results/lw600/run52b_private/key.json (never overwritten; refused if they exist). --smoke: reproduction,
SAID8 / FIRST accuracies and timings only.

Scores (the pre-registration's): SAID8 = one of the target's accepted forms appears as a whole word (or whole phrase) in the eight written tokens (text cut at the first
end token), case ignored, accents folded, punctuation read as a space. FIRST = Run 52's first-token score (the step-0 value, "vals").
Forms: run52b_forms_v2.json (Run 22 accept lists where the item has an entry by prompt, else the paper's answer alone). Two-step and second hop: two_accept /
hop2_accept; first hop: hop1_accept (the item's bridge_accept).
Triples: items clean-correct by SAID8 on all three prompts (clean text = the clean eight-token generation). Statistics on the triples, mean target and zero target
side by side, SAID8 and FIRST side by side; labels from SAID8. Control = rand_raw. Reading 4's blind file: triples, mean target, bands with damage (s2 SAID8 mean <= 0.85),
first hop and two-step, replies without the target, both models mixed, shuffled with random.Random(52).
"""
from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run52_analyze as A  # noqa: E402

WS = HERE.parents[1]
RES = WS / "results" / "lw600"
MODELS = A.MODELS
STREAMS = ("two", "one", "hop1")
TARGETS = ("mean", "zero")
OUT: list = []
TOL = {"gemma27": {"items": 3, "acc": 0.03}}  # the pre-registration's mechanical check; Qwen exact
LATE12 = {"qwen27": ("LATE-P", "LATE-W", "HEAVY", "FULL")}  # Qwen bands that hold layers 48-59


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


# ------------------------------------------------------------------------------------------------------------------------ scores
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def said(text: str, forms: list) -> bool:
    t = " " + norm(text) + " "
    return any(f and (" " + f + " ") in t for f in (norm(x) for x in forms))


def load_forms(path: Path) -> dict:
    d = json.loads(path.read_text())["items"]
    by_loader = {}
    for p, e in d.items():
        if e["loader_id"] in by_loader:
            raise SystemExit(f"loader id {e['loader_id']} is not unique in the forms file")
        by_loader[e["loader_id"]] = {"prompt": p, **e}
    return by_loader


def forms_of(F: dict, loader_id: str, stream: str):
    e = F.get(loader_id)
    if e is None:
        return None
    return e.get({"two": "two_accept", "one": "hop2_accept", "hop1": "hop1_accept"}[stream])


def build_scores(r: dict, F: dict) -> dict:
    """per stream: forms per row, clean said per row, and said[cond][row]"""
    items = r["items"]
    out = {}
    for s in STREAMS:
        S = r["streams"][s]
        fm = [forms_of(F, items[it]["id"], s) for it in S["row_item"]]
        cl = [bool(f) and said(t or "", f) if t is not None else False for f, t in zip(fm, S["gen_clean_text"])]
        out[s] = {"forms": fm, "clean": cl}
    sd = {}
    for c, v in r["conds"].items():
        s = c.split("|")[0]
        fm = out[s]["forms"]
        sd[c] = [None if t is None else int(bool(f) and said(t, f)) for f, t in zip(fm, v["gen_text"])]
    out["cond"] = sd
    return out


def triples_said(r: dict, sc: dict) -> list:
    S = r["streams"]
    one = {it: j for j, it in enumerate(S["one"]["row_item"])}
    hop = {it: k for k, it in enumerate(S["hop1"]["row_item"])}
    two = {it: i for i, it in enumerate(S["two"]["row_item"])}
    out = []
    for it in sorted(two):
        if it in one and it in hop:
            i, j, k = two[it], one[it], hop[it]
            if sc["two"]["clean"][i] and sc["one"]["clean"][j] and sc["hop1"]["clean"][k]:
                out.append((it, i, j, k))
    return out


def repro3(r: dict, ref: dict, tol) -> dict:
    """FIRST values of all three streams against Run 52's production call, item by item; tol None = exact"""
    res = {"conds": {}, "streams": {}, "missing": []}
    for s in STREAMS:
        a, b = r["streams"].get(s, {}), ref["streams"].get(s, {})
        ca, cb = a.get("clean_ok") or [], b.get("clean_ok") or []
        d = sum(1 for x, y in zip(ca, cb) if x != y) if len(ca) == len(cb) else None
        res["streams"][s] = {"rows_targets_same": a.get("row_item") == b.get("row_item") and a.get("tgt") == b.get("tgt"), "clean_ok_diff": d}
    for c, v in r["conds"].items():
        if c not in ref["conds"]:
            res["missing"].append(c)
            continue
        x, y = v["vals"], ref["conds"][c]["vals"]
        nd = sum(1 for p, q in zip(x, y) if p != q) if len(x) == len(y) else None
        dacc = abs(v["acc"] - ref["conds"][c]["acc"]) if v.get("acc") is not None and ref["conds"][c].get("acc") is not None else None
        within = (x == y) if tol is None else (nd is not None and nd <= tol["items"] and dacc is not None and dacc <= tol["acc"] + 1e-12)
        res["conds"][c] = {"same": x == y, "n_diff": nd, "acc": v.get("acc"), "ref_acc": ref["conds"][c].get("acc"), "within": within,
                           "removed_same": v.get("removed_old") == ref["conds"][c].get("removed_old")}
    st_ok = all(v["rows_targets_same"] and v["clean_ok_diff"] is not None and (v["clean_ok_diff"] == 0 if tol is None else v["clean_ok_diff"] <= tol["items"])
                for v in res["streams"].values())
    res["n_compared"] = len(res["conds"])
    res["n_same"] = sum(1 for v in res["conds"].values() if v["same"])
    res["n_within"] = sum(1 for v in res["conds"].values() if v["within"])
    res["ok"] = res["n_compared"] > 0 and res["n_within"] == res["n_compared"] and st_ok
    return res


# ------------------------------------------------------------------------------------------------------------------------ per model
def vec(vals, TR, idx):
    return [vals[t[idx]] for t in TR]


def table(sd_or_first, C, TR, b, tgt):
    """(stats point, bootstrap) for one band / target using the per-condition value lists in `sd_or_first` {cond: list}"""
    ka = f"L0|{tgt}"
    kc = "rand_raw|zero"
    g = lambda s, k: sd_or_first[f"{s}|{b}|{k}"]  # noqa: E731
    t2a, t2c = vec(g("two", ka), TR, 1), vec(g("two", kc), TR, 1)
    h1a, h1c = vec(g("hop1", ka), TR, 3), vec(g("hop1", kc), TR, 3)
    h2a, h2c = vec(g("one", ka), TR, 2), vec(g("one", kc), TR, 2)
    pt = A.stats_point(t2a, t2c, h1a, h1c, h2a, h2c)
    bs = A.boot_stats(t2a, t2c, h1a, h1c, h2a, h2c) if TR else {}
    ci = lambda k: [pt[k], *bs.get(k, (None, None, 0))[:2]] if pt.get(k) is not None else None  # noqa: E731
    both_a = [i for i in range(len(TR)) if h1a[i] and h2a[i]]
    both_c = [i for i in range(len(TR)) if h1c[i] and h2c[i]]
    qa = sum(t2a[i] for i in both_a)
    qc = sum(t2c[i] for i in both_c)
    q = {"arm": [qa, len(both_a)], "ctrl": [qc, len(both_c)],
         "q_arm": qa / len(both_a) if both_a else None, "q_ctrl": qc / len(both_c) if both_c else None}
    q["ratio"] = q["q_arm"] / q["q_ctrl"] if q["q_arm"] is not None and q["q_ctrl"] else None
    notboth = [i for i in range(len(TR)) if not (h1a[i] and h2a[i])]
    return {"pt": pt, "T2": ci("T2"), "u": ci("u"), "d": ci("u_minus_h1"), "q": q, "notboth_two_right": sum(t2a[i] for i in notboth), "n_notboth": len(notboth),
            "undef": {k: bs.get(k, (0, 0, 0))[2] for k in ("T2", "u", "u_minus_h1")}}


def fmt_row(tag, t):
    pt = t["pt"]
    a = pt["acc"]
    h = f"{A.f3(pt['h1'] * pt['h2']) if pt['h1'] is not None and pt['h2'] is not None else 'n/a'}"
    return [f"      {tag:6s} acc two {A.f3(a['two'][0])}/{A.f3(a['two'][1])} hop1 {A.f3(a['hop1'][0])}/{A.f3(a['hop1'][1])} hop2 {A.f3(a['hop2'][0])}/{A.f3(a['hop2'][1])}"
            f" | s2 {A.f3(pt['s2'])} h1 {A.f3(pt['h1'])} h2 {A.f3(pt['h2'])} h1*h2 {h}",
            f"             T2 {A.iv(t['T2'])} | u {A.iv(t['u'], sign=False) if t['u'] else 'NOT AVAILABLE'} (arm {pt['u_counts']['arm'][0]}/{pt['u_counts']['arm'][1]}, "
            f"control {pt['u_counts']['ctrl'][0]}/{pt['u_counts']['ctrl'][1]}) | u - h1 {A.iv(t['d']) if t['d'] else 'NOT AVAILABLE'}"]


def labels(t):
    r1 = A.label_r1(t["pt"]["T2"], *(t["T2"][1:] if t["T2"] else (None, None)))
    r2 = A.label_r2(t["pt"]["u_minus_h1"], *(t["d"][1:] if t["d"] else (None, None)))
    return r1, r2


def analyze_model(mk: str, r: dict, ref, F: dict, smoke: bool) -> dict:
    M = MODELS[mk]
    C = r["conds"]
    bands = [b for b in M["bands"] if any(c.split("|")[1] == b for c in C)]
    say(f"\n################ {M['label']} ({mk}): {r.get('model_id')}, stage {r.get('stage')}, done {r.get('done')}, {len(C)} conditions, skipped "
        f"{len(r.get('skipped') or [])}, errors {len(r.get('errors') or {})}, wall {r.get('wall_s', 0) / 60:.1f} min")
    out = {"model": mk, "bands": {}, "mech": {}}
    sc = build_scores(r, F)
    TR = triples_said(r, sc)
    say("\n== 0. Mechanical checks")
    exp = [f"{s}|{b}|{a}|{t}" for b in (bands if smoke else M["bands"]) for s in STREAMS for a, t in (("L0", "zero"), ("rand_raw", "zero"), ("L0", "mean"))]
    miss = [c for c in exp if c not in C]
    inc = [c for c, v in C.items() if not v.get("complete", True) or any(x is None for x in v["vals"]) or any(x is None for x in v.get("gen_text") or [None])]
    run_ok = bool(r.get("done")) and not r.get("errors") and not r.get("skipped") and not miss and not inc
    say(f"  run complete: done {r.get('done')}, errors {len(r.get('errors') or {})}, skipped {len(r.get('skipped') or [])}, expected conditions missing {len(miss)}, "
        f"incomplete {len(inc)} -> {'OK' if run_ok else 'NOT OK'}")
    ok = run_ok
    if ref is not None:
        tol = None if smoke else TOL.get(mk)
        rp = repro3(r, ref, tol)
        say(f"  reproduction of Run 52's production call (FIRST values, all three streams, every condition both have), rule: "
            + ("exact, item by item" if tol is None else f"at most {tol['items']} items differ and |acc difference| <= {tol['acc']} per condition; rows and targets exact; clean_ok at most {tol['items']} rows")
            + f": streams {rp['streams']}; {rp['n_same']} of {rp['n_compared']} conditions equal item by item; {rp['n_within']} within; removed norm identical in "
            f"{sum(1 for v in rp['conds'].values() if v['removed_same'])}" + (f"; not in the reference: {len(rp['missing'])}" if rp["missing"] else ""))
        for c, v in rp["conds"].items():
            if not v["same"]:
                say(f"    DIFFERS {c}: {v['n_diff']} items, acc {A.f3(v['acc'])} vs {A.f3(v['ref_acc'])}, {'within' if v['within'] else 'OUTSIDE'}")
        say(f"  REPRODUCED: {rp['ok']}")
        ok &= rp["ok"]
        out["mech"]["reproduction"] = {"ok": rp["ok"], "n_compared": rp["n_compared"], "n_same": rp["n_same"], "n_within": rp["n_within"], "streams": rp["streams"],
                                       "per_cond": {c: {k: v[k] for k in ("n_diff", "acc", "ref_acc", "within")} for c, v in rp["conds"].items()}}
    else:
        say("  reproduction: reference file missing -> NOT CHECKED")
        ok = False
    S = r["streams"]
    n_first = len(A.triples_of(r))
    say(f"  rows: two-step {S['two']['n']}, second hop {S['one']['n']}, first hop {S['hop1']['n']}; clean-correct by SAID8: "
        f"{sum(sc['two']['clean'])} / {sum(sc['one']['clean'])} / {sum(sc['hop1']['clean'])}; by FIRST (Run 52's): {sum(S['two']['clean_ok'])} / "
        f"{sum(S['one']['clean_ok'])} / {sum(S['hop1']['clean_ok'])}; triples by SAID8 {len(TR)} (by FIRST {n_first})")
    nof = [(r['items'][it]['id'], s) for s in STREAMS for k, it in enumerate(S[s]["row_item"]) if sc[s]["forms"][k] is None]
    if nof:
        say(f"  rows without accepted forms: {nof[:8]}")
        ok = False
    if not smoke:
        tri_ok = len(TR) >= A.MIN_TRIPLES
        say(f"  triples >= {A.MIN_TRIPLES}: {'PASS' if tri_ok else 'FAIL (no labels for this model; numbers descriptive)'}")
        out["mech"]["triples_ok"] = tri_ok
    say("MECHANICAL CHECKS PASS" if ok else "MECHANICAL FAILURE")
    out["mech"].update({"ok": ok, "n_triples": len(TR), "n_triples_first": n_first, "run_complete": run_ok})
    sd = sc["cond"]
    first = {c: v["vals"] for c, v in C.items()}
    # timings
    secs = {c: (v.get("secs"), v.get("gen_secs")) for c, v in C.items()}
    out["timing"] = {"secs": secs, "seconds": r.get("seconds"), "load_s": r.get("load_s"), "wall_s": r.get("wall_s")}
    if smoke:
        say("\n== Timings (smoke): per condition total seconds and of which the steps 2-8")
        for c, (a_, g_) in secs.items():
            say(f"  {c:26s} {a_:.1f}s (steps 2-8 {g_:.1f}s)  rows {S[c.split('|')[0]]['n']}")
        say(f"  load {r.get('load_s'):.0f}s; seconds {r.get('seconds')}; wall {r.get('wall_s'):.0f}s; peak GPU {r.get('peak_gpu_gb')}")
    # per band accuracy of both scores on the triples (every band, every stream, arm, target)
    say(f"\n== 1. Per band, on the {len(TR)} triples by SAID8 (control = rand_raw). SAID8 row, then FIRST row, for the mean target and the zero target; s2, h1, h2, T2 [95%], u [95%] and u - h1 [95%]")
    for b in bands:
        lo, hi = M["bands"][b]
        say(f"\n  {b} ({lo}-{hi})")
        bo = {}
        for tgt in TARGETS:
            if any(f"{s}|{b}|{k}" not in C for s in STREAMS for k in (f"L0|{tgt}", "rand_raw|zero")):
                say(f"    {tgt}: conditions missing")
                continue
            tS, tF = table(sd, C, TR, b, tgt), table(first, C, TR, b, tgt)
            say(f"    {tgt} target")
            for ln in fmt_row("SAID8", tS) + fmt_row("FIRST", tF):
                say(ln)
            dmg = A.damaged(tS["pt"]["s2"])
            r1, r2 = labels(tS)
            say(f"      damage (s2 SAID8 {A.f3(tS['pt']['s2'])} <= {A.DAMAGE}): {'yes' if dmg else 'no'}" + (f"; Reading 1: {r1}; Reading 2: {r2}" if dmg else
                f"  (would read Reading 1 {r1}, Reading 2 {r2} if damaged)"))
            q = tS["q"]
            say(f"      Reading 2b (SAID8): among triples with both hops right under the arm, two-step right {q['arm'][0]}/{q['arm'][1]} = {A.f3(q['q_arm'])}; control "
                f"{q['ctrl'][0]}/{q['ctrl'][1]} = {A.f3(q['q_ctrl'])}; q over control {A.f3(q['ratio'])}; triples not both right: {tS['n_notboth']} (two-step right {tS['notboth_two_right']})")
            pS, pF = tS["pt"]["acc"], tF["pt"]["acc"]
            ctrl_ratio = lambda p: p["two"][0] / p["two"][1] if p["two"][1] else None  # noqa: E731
            lines = []
            for s, key in (("two-step", "two"), ("second hop", "hop2"), ("first hop", "hop1")):
                lines.append(f"{s}: SAID8 {A.f3(pS[key][0])} FIRST {A.f3(pF[key][0])} difference {A.f3(None if pS[key][0] is None else pS[key][0] - pF[key][0], True)}")
            s2S, s2F = tS["pt"]["s2"], tF["pt"]["s2"]
            later = (tgt == "mean") and s2S is not None and s2F is not None and s2S > 0.85 and s2F <= 0.70
            say("      Reading 3 (arm accuracy on the triples): " + "; ".join(lines) + f"; two-step over control SAID8 {A.f3(s2S)} FIRST {A.f3(s2F)}"
                + (f" -> {'LATER, NOT LOST' if later else 'not LATER, NOT LOST'}" if tgt == "mean" else ""))
            bo[tgt] = {"SAID8": {k: tS[k] for k in ("pt", "T2", "u", "d", "q", "undef", "n_notboth", "notboth_two_right")},
                       "FIRST": {k: tF[k] for k in ("pt", "T2", "u", "d", "q", "undef")}, "damage": dmg, "r1": r1 if dmg else None, "r2": r2 if dmg else None,
                       "later_not_lost": later if tgt == "mean" else None}
        out["bands"][b] = bo
    return out, TR, sc


def blind_and_names(res: dict, runs: dict, F: dict, write: bool) -> None:
    say("\n== Reading 4 inputs and the two-candidate share")
    rows, key = [], {}
    for mk, (r, TR, sc) in runs.items():
        m = res["models"][mk]
        if "mean" not in {t for b in m["bands"].values() for t in b}:
            continue
        for b, bo in m["bands"].items():
            if "mean" not in bo:
                continue
            dmg = bo["mean"]["damage"]
            if not dmg:
                continue
            for s in ("hop1", "two"):
                c = f"{s}|{b}|L0|mean"
                S = r["streams"][s]
                rowidx = {"hop1": 3, "two": 1}[s]
                n_miss = 0
                cand = {}
                for t in TR:
                    row = t[rowidx]
                    it = r["items"][t[0]]
                    e = F[it["id"]]
                    txt = r["conds"][c]["gen_text"][row]
                    if sc["cond"][c][row]:
                        continue
                    n_miss += 1
                    exp_t = e["bridge"] if s == "hop1" else e["paper_answer"]
                    prompt = r["items"][t[0]]["hop1"]["prompt"] if s == "hop1" else e["prompt"]
                    rows.append({"prompt": prompt, "expected_target": exp_t, "reply": (txt or "").strip()})
                    key[len(rows) - 1] = {"model": mk, "band": b, "stream": s, "item": it["id"]}
                say(f"  {MODELS[mk]['label']} {b} {s}: replies without the target under the mean target, on the triples: {n_miss}")
    rnd = random.Random(52)
    order = list(range(len(rows)))
    rnd.shuffle(order)
    blind, kmap = [], {}
    for pos, i in enumerate(order):
        oid = f"r52b-{rnd.randrange(10**8):08d}-{pos:04d}"
        blind.append({"id": oid, **rows[i]})
        kmap[oid] = key[i]
    say(f"  blind file: {len(blind)} replies (both models mixed, shuffled with random.Random(52))")
    res["blind"] = {"n": len(blind)}
    if write and blind:
        bp = RES / "run52b_judge" / "replies_blind.jsonl"
        kp = RES / "run52b_private" / "key.json"
        if bp.exists() or kp.exists():
            raise SystemExit("blind file or key exists: not overwritten")
        bp.parent.mkdir(parents=True, exist_ok=True)
        kp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text("\n".join(json.dumps(x) for x in blind) + "\n")
        kp.write_text(json.dumps(kmap, indent=1))
        say(f"  wrote {bp.relative_to(WS)} and {kp.relative_to(WS)}")
    # two-candidate share: replies satisfying SAID8 that also name an accepted form of another item of the same stream (different item), mean target, damaged bands
    say("  names two candidates (SAID8 replies that also contain an accepted form of another item of the same stream, forms of the item itself excluded), mean target, bands with damage:")
    res["two_cand"] = {}
    for mk, (r, TR, sc) in runs.items():
        m = res["models"][mk]
        for b, bo in m["bands"].items():
            if "mean" not in bo or not bo["mean"]["damage"]:
                continue
            for s in ("hop1", "two"):
                c = f"{s}|{b}|L0|mean"
                rowidx = {"hop1": 3, "two": 1}[s]
                pool = {t[0]: forms_of(F, r["items"][t[0]]["id"], s) for t in TR}
                n_said = n_two = 0
                for t in TR:
                    row = t[rowidx]
                    if not sc["cond"][c][row]:
                        continue
                    n_said += 1
                    own = {norm(x) for x in pool[t[0]]}
                    txt = r["conds"][c]["gen_text"][row]
                    others = [x for it, fl in pool.items() if it != t[0] for x in fl if norm(x) not in own]
                    if said(txt, others):
                        n_two += 1
                res["two_cand"][f"{mk}|{b}|{s}"] = [n_two, n_said]
                say(f"    {MODELS[mk]['label']} {b} {s}: {n_two} of {n_said} SAID8 replies ({A.f3(n_two / n_said) if n_said else 'n/a'})")


def readings(res: dict) -> None:
    say("\n== PRE-REGISTERED READINGS (every label for the mean target and for the zero target side by side)")
    mlab = {}
    for mk, m in res["models"].items():
        M = MODELS[mk]
        if not m["mech"]["ok"]:
            say(f"  {M['label']}: MECHANICAL FAILURE -> readings not made for this model")
            continue
        if not m["mech"].get("triples_ok"):
            say(f"  {M['label']}: fewer than {A.MIN_TRIPLES} triples -> no labels; numbers above are descriptive")
            continue
        for tgt in TARGETS:
            dmg = [b for b, v in m["bands"].items() if tgt in v and v[tgt]["damage"]]
            say(f"\n  {M['label']}, {tgt} target: bands with damage {dmg or 'none'}")
            say("  Reading 1: " + "; ".join(f"{b} T2 {A.iv(m['bands'][b][tgt]['SAID8']['T2'])} -> {m['bands'][b][tgt]['r1']}" for b in dmg))
            lab = A.label_r1_model([m["bands"][b][tgt]["r1"] for b in dmg])
            m.setdefault("reading1", {})[tgt] = lab
            say(f"  LABEL READING 1 ({M['label']}, {tgt} target): {lab}")
            say("  Reading 2: " + "; ".join(f"{b} {A.iv(m['bands'][b][tgt]['SAID8']['d']) if m['bands'][b][tgt]['SAID8']['d'] else 'u not available'} -> {m['bands'][b][tgt]['r2']}" for b in dmg))
            say("  Reading 2b: " + "; ".join(f"{b} q {A.f3(m['bands'][b][tgt]['SAID8']['q']['q_arm'])} over control {A.f3(m['bands'][b][tgt]['SAID8']['q']['q_ctrl'])} = "
                                              f"{A.f3(m['bands'][b][tgt]['SAID8']['q']['ratio'])} (n both right {m['bands'][b][tgt]['SAID8']['q']['arm'][1]})" for b in dmg))
        later = [b for b, v in m["bands"].items() if "mean" in v and v["mean"]["later_not_lost"]]
        say(f"  Reading 3, mean target: bands labelled LATER, NOT LOST: {later or 'none'}")
        m["later_bands"] = later
        mlab[mk] = m["reading1"]["mean"]
    say("\n  Credence items")
    if "qwen27" in res["models"] and res["models"]["qwen27"]["mech"].get("ok") and res["models"]["qwen27"]["mech"].get("triples_ok"):
        q = res["models"]["qwen27"]["bands"]
        hit = [b for b in LATE12["qwen27"] if q.get(b, {}).get("mean", {}).get("r2") == "USED WHERE IT CANNOT BE SAID"]
        lat = [b for b in LATE12["qwen27"] if q.get(b, {}).get("mean", {}).get("later_not_lost")]
        say(f"    Qwen USED WHERE IT CANNOT BE SAID in at least one band that holds the last twelve layers (before 0.25): {'yes ' + str(hit) if hit else 'no'}")
        say(f"    Qwen at least one such band LATER, NOT LOST (before 0.15): {'yes ' + str(lat) if lat else 'no'}")
    g = res["models"].get("gemma27")
    if g and g["mech"].get("ok"):
        say(f"    Gemma at least 40 triples (before 0.80): {'yes' if g['mech'].get('triples_ok') else 'no'} ({g['mech']['n_triples']})")
        if g["mech"].get("triples_ok"):
            e = g["bands"].get("EARLY", {}).get("mean", {})
            say(f"    Gemma SAID WHERE IT CANNOT BE USED in the early band 24-38 (before 0.30): {'yes' if e.get('r2') == 'SAID WHERE IT CANNOT BE USED' else 'no'}")
    if len(mlab) == 2:
        v = list(mlab.values())
        c = 0.45 if "COMPOSITION HIT" in v else (0.06 if all(x == "RECALL EXPLAINS IT" for x in v) else 0.15)
        say(f"    CREDENCE C (before 0.20) -> {c} (mean-target labels {mlab})")
        res["credence_C"] = c
    else:
        say(f"    CREDENCE C: not updated (labels for {sorted(mlab)} only); stays 0.20")
        res["credence_C"] = 0.20
    res["reading1_mean"] = mlab


def main(argv) -> None:
    def opt(n, d=None):
        return argv[argv.index(n) + 1] if n in argv else d

    smoke = "--smoke" in argv
    st = "smoke" if smoke else "run"
    paths = {"qwen27": Path(opt("--qwen", RES / "run52b_parts" / f"qwen27_{st}_r52b.json")), "gemma27": Path(opt("--gemma", RES / "run52b_parts" / f"gemma27_{st}_r52b.json"))}
    refs = {"qwen27": Path(opt("--ref52q", RES / "run52_parts" / f"qwen27_{st}_r52.json")), "gemma27": Path(opt("--ref52g", RES / "run52_parts" / f"gemma27_{st}_r52.json"))}
    F = load_forms(Path(opt("--forms", WS / "experiments" / "lw600" / "data" / "run52b_forms_v2.json")))
    prefix = opt("--out", "run52b_smoke" if smoke else "run52b")
    OUT.clear()
    say(f"Run 52b analysis{' (SMOKE: reproduction, accuracies and timings only)' if smoke else ''} (LW600_prereg_run52b.md)")
    say(f"inputs: {', '.join(f'{k} {v.name}' for k, v in paths.items())}; references (Run 52) {', '.join(f'{k} {v.name}' for k, v in refs.items())}; forms {len(F)} prompts")
    res = {"models": {}}
    runs = {}
    peritem = {}
    for mk, p in paths.items():
        if not p.exists():
            say(f"\n################ {MODELS[mk]['label']}: no results file {p} -> not analysed")
            continue
        r = json.loads(p.read_text())
        ref = json.loads(refs[mk].read_text()) if refs[mk].exists() else None
        m, TR, sc = analyze_model(mk, r, ref, F, smoke)
        res["models"][mk] = m
        runs[mk] = (r, TR, sc)
        pi = {}
        for c, v in r["conds"].items():
            s, b, a, t = c.split("|")
            rows = r["streams"][s]["row_item"]
            for k, it in enumerate(rows):
                pi.setdefault(b, {}).setdefault(f"{a}|{t}", {}).setdefault(s, {})[r["items"][it]["id"]] = {
                    "text": v["gen_text"][k], "first": v["vals"][k], "said8": sc["cond"][c][k]}
        for s in STREAMS:
            for k, it in enumerate(r["streams"][s]["row_item"]):
                pi.setdefault("clean", {}).setdefault(s, {})[r["items"][it]["id"]] = {"text": r["streams"][s]["gen_clean_text"][k], "first": r["streams"][s]["clean_ok"][k], "said8": int(sc[s]["clean"][k])}
        peritem[mk] = pi
    if not smoke:
        blind_and_names(res, runs, F, "--no-write" not in argv)
        readings(res)
    if "--no-write" not in argv:
        (RES / f"{prefix}_summary.txt").write_text("\n".join(OUT) + "\n")
        (RES / f"{prefix}_summary.json").write_text(json.dumps(res, indent=1, default=str))
        (RES / f"{prefix}_peritem.json").write_text(json.dumps(peritem))
        print(f"wrote results/lw600/{prefix}_summary.txt / .json / _peritem.json")


if __name__ == "__main__":
    main(sys.argv[1:])
