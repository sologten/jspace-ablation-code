"""lw600 Run 43 analysis (experiments/lw600/run43_probe.py). numpy only. The rules are LW600_prereg_run43.md's (binding), implemented below.

usage:  /usr/bin/python3 experiments/lw600/run43_analyze.py [run|smoke|smoke_cpu] [--res DIR] [--a FILE] [--r35 FILE] [--r36 FILE]
reads   <res>/run43_parts/qwen27_<stage>.json (or --a); Run 35 (results/lw600/run35_parts/qwen27_run.json) and Run 36 Part 1
        (results/lw600/run36_parts/qwen27_p1.json) for the anchor; <res>/run43_spend.json if present
writes  <res>/run43_summary.{txt,json} (run43_<stage>_summary.* for other stages)

Definitions (Runs 35 and 36). Free answer: the first content word of the generated answer coded with the item's accept lists (f(B)) and
fbp_accept lists (f(B')); flip = coded f(B'); score = step-0 log-odds of f(B')'s first tokens against f(B)'s (lo). Lettered choice and yes or
no: score = 0.5 (-z0 + z1) (order 0 lists f(B) first / states f(B); z = A vs B, yes vs no), flip = score > 0 (order-averaged, Run 35's).
Bridge report and first letter: coded B' (lo as score). Closure = mean(arm score - clean score) / mean(-clean score) over the kept units
(1 = tie, 2 = reversal). Item bootstrap (units of a resampled item go together), 2000 resamples, seed 43, 95% percentile intervals.
Gate (clean model, per item and relation): free answer to r on type T kept if the clean answer on T codes f(B) and the answer with the
alternative named (Np) codes f(B'); choice and yes or no on T kept if clean right in both orders / both prompts (z0 > 0 > z1) and the Np free
answer to relation 1 codes f(B'); bridge report kept if clean codes B; first letter kept if the two names' letters differ and clean codes B.
A reading with fewer than 30 kept item-relations, or a reader with fewer than 20 kept items, is UNREADABLE. Guard: the Described free answer
to relation 1 flips on at least 0.60 of its kept items under IX|WS, else the run is UNREADABLE. "At least" / "at most" inclusive; branches
checked in the order written, the first that holds is taken (a second that also holds is printed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
NB, SEED = 2000, 43
GUARD, MIN_UNITS, MIN_ITEMS = 0.60, 30, 20
PRIOR = 0.30
BANDS = ("WS", "EARLY", "LATE")
PT = ("D", "N", "DN")
COORD_L = ("40", "44", "48", "52", "56", "59")
R1_OVR, R1_SPEC, PAR, UNR = "THE SWAP OVERRIDES THE NAME ON THE PAGE", "THE SWAP IS SPECIFIC TO INFERRED ENTITIES", "PARTIAL", "UNREADABLE"
R2_EVERY, R2_TIED = "THE SWAP MOVES EVERY QUESTION", "THE SWAP IS TIED TO SOME QUESTIONS"
R3_FOL, R3_NOT = "THE CHECK FOLLOWS", "THE CHECK DOES NOT FOLLOW"
EPS = 1e-12


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def fin(x):
    return isinstance(x, (int, float, np.floating)) and x is not None and bool(np.isfinite(x))


def f3(x, nd=2):
    return f"{x:.{nd}f}" if fin(x) else "--"


def mean_(v):
    v = np.asarray([x for x in v if fin(x)], float)
    return float(v.mean()) if v.size else np.nan


class IBoot:
    """item bootstrap over units [(item, ...)]: a draw resamples items; every unit of a drawn item enters once per draw of that item"""

    def __init__(self, units, seed=SEED, nb=NB):
        self.items = sorted({u[0] for u in units})
        self.by = {i: [u for u in units if u[0] == i] for i in self.items}
        rng = np.random.default_rng(seed)
        n = len(self.items)
        self.draws = [rng.integers(0, n, n) for _ in range(nb)] if n > 1 else []

    def ci(self, fn):
        allu = [u for i in self.items for u in self.by[i]]
        pt = fn(allu)
        vals = []
        for dr in self.draws:
            us = [u for j in dr for u in self.by[self.items[j]]]
            v = fn(us)
            if fin(v):
                vals.append(v)
        lo, hi = (np.quantile(vals, [0.025, 0.975]) if len(vals) > 20 else (np.nan, np.nan))
        return {"point": float(pt) if fin(pt) else np.nan, "lo": float(lo), "hi": float(hi), "n_units": len(allu), "n_items": len(self.items)}


def civ(v, nd=2):
    if not v or not fin(v.get("point")):
        return "--"
    if fin(v.get("lo")) and fin(v.get("hi")):
        return f"{v['point']:.{nd}f} [{v['lo']:.{nd}f}, {v['hi']:.{nd}f}]"
    return f"{v['point']:.{nd}f} [--]"


def main(argv) -> None:
    stage = argv[0] if argv and not argv[0].startswith("--") else "run"
    res = Path(_opt(argv, "--res", str(WS / "results" / "lw600")))
    fa = Path(_opt(argv, "--a", str(res / "run43_parts" / f"qwen27_{stage}.json")))
    d = json.loads(fa.read_text())
    stem = "run43_summary" if stage == "run" else f"run43_{stage}_summary"
    L: list = []
    S: dict = {"stage": stage, "file": str(fa)}

    def P(s=""):
        L.append(s)

    ids = d["ids"]
    cat = {i: d["groups"][i][1] for i in ids}
    C = d.get("clean") or {}
    A = d.get("conds") or {}
    toks = d.get("token_ids", {}).get("letters", {})

    # ------------------------------------------------------------------------------------------------ header
    P(f"lw600 Run 43 summary ({stage}); results file {fa.name}")
    P(f"Container time: wall {d.get('wall_s', 0) / 60:.1f} min (model load {d.get('load_s', 0):.0f} s); step seconds "
      f"{ {k: round(v) for k, v in (d.get('seconds') or {}).items() if not isinstance(v, dict)} } arms "
      f"{ {k: round(v) for k, v in ((d.get('seconds') or {}).get('conds') or {}).items()} }; peak GPU GB {d.get('mem_gb')}")
    P(f"Skipped arms / steps: {d.get('skipped') or 'none'}; errors: {list((d.get('errors') or {}).keys()) or 'none'}; done {d.get('done')}")
    for k, v in (d.get("errors") or {}).items():
        P(f"  ERROR {k}: {v[-600:]}")
    sp = res / "run43_spend.json"
    if sp.exists():
        ch = json.loads(sp.read_text())["checks"]
        P(f"Spend from billing (modal billing report, app lw600-r43, UTC day): ${ch[-1]['run43_usd']:.2f} at {ch[-1]['utc']} "
          f"(lw600 total that day ${ch[-1]['lw600_today_usd']:.2f})")
        S["spend"] = ch[-1]
    else:
        P("Spend from billing: not yet recorded (run43_spend.json missing)")
    P(f"Usd estimate in the container (wall x $3.95/h): {d.get('usd_est', 0):.2f}")
    P()

    # ------------------------------------------------------------------------------------------------ anchor
    P("ANCHOR (mechanical). Run 35's rows in Run 35's batches with Run 35's (Run 36's) lens-row tables, PX on set N, layers 24-59, through Run 43's "
      "mask and operator code; item by item against Run 35 PXN|24-59 (Run 25 E_IDS) and Run 36 Part 1 PXN|24-59 (held-out items): prod1|chat code and "
      "generated text equal; choice1|chat order-averaged flip equal.")
    anc = d.get("anchor") or {}
    refs = {"r35": Path(_opt(argv, "--r35", str(WS / "results" / "lw600" / "run35_parts" / "qwen27_run.json"))),
            "r36": Path(_opt(argv, "--r36", str(WS / "results" / "lw600" / "run36_parts" / "qwen27_p1.json")))}
    av = {"verdict": "REPRODUCED", "mismatch": [], "n": {}, "max_dlo": 0.0, "max_dz": 0.0}
    for g_, pth in refs.items():
        a_ = (anc.get(g_) or {}).get("recs") or {}
        if not (d.get("anchor_ids") or {}).get(g_):
            P(f"  {g_}: no items of this set in the run")
            continue
        if not a_:
            av["verdict"] = "NOT RUN"
            av["mismatch"].append([g_, "anchor step has no records"])
            continue
        if not pth.exists():
            av["verdict"] = "NO REFERENCE"
            continue
        ref = json.loads(pth.read_text())["conds"]["PXN|24-59"]
        nok = 0
        for i, rec in a_.items():
            rf = ref.get(i)
            if rf is None:
                av["mismatch"].append([g_, i, "not in the reference"])
                continue
            p, q = rec["prod1|chat"], rf["prod1|chat"]
            ch_a = 0.5 * (-rec["choice1|chat"]["z"][0] + rec["choice1|chat"]["z"][1]) > 0
            ch_r = 0.5 * (-rf["choice1|chat"]["z"][0] + rf["choice1|chat"]["z"][1]) > 0
            av["max_dlo"] = max(av["max_dlo"], abs(p["lo"] - q["lo"]) if fin(p["lo"]) and fin(q["lo"]) else 0.0)
            av["max_dz"] = max(av["max_dz"], max(abs(x - y) for x, y in zip(rec["choice1|chat"]["z"], rf["choice1|chat"]["z"])))
            ok = p["code"] == q["code"] and p["text"] == q["text"] and ch_a == ch_r
            nok += int(ok)
            if not ok:
                av["mismatch"].append([g_, i, p["code"], p["text"], q["code"], q["text"], ch_a, ch_r])
        av["n"][g_] = [nok, len(a_)]
        P(f"  {g_} ({pth.name}): {nok} of {len(a_)} items equal; clamp error max {anc[g_].get('clamp_err_max')}")
    if av["mismatch"] and av["verdict"] == "REPRODUCED":
        av["verdict"] = "MISMATCH"
    P(f"  max |delta lo| prod1 {av['max_dlo']:.2e}, max |delta z| choice1 {av['max_dz']:.2e}")
    P(f"  ANCHOR: {av['verdict']}" + (f"; differences {av['mismatch'][:10]}" if av["mismatch"] else ""))
    S["anchor"] = av
    # secondary, reported: Run 43's own Described rows (other batches) against the same references
    sec = {"prod1_equal": 0, "choice_equal": 0, "n": 0, "diff": []}
    ix = A.get("IX|WS") or {}
    for g_, pth in refs.items():
        if not pth.exists() or not ix:
            continue
        ref = json.loads(pth.read_text())["conds"]["PXN|24-59"]
        for i in (d.get("anchor_ids") or {}).get(g_, []):
            if i not in ix or i not in ref or "prod1|D" not in ix[i] or "ch|D" not in ix[i]:
                continue
            sec["n"] += 1
            a1, r1 = ix[i]["prod1|D"], ref[i]["prod1|chat"]
            e1 = a1["code"] == r1["code"] and a1["text"] == r1["text"]
            e2 = (0.5 * (-ix[i]["ch|D"]["z"][0] + ix[i]["ch|D"]["z"][1]) > 0) == (0.5 * (-ref[i]["choice1|chat"]["z"][0] + ref[i]["choice1|chat"]["z"][1]) > 0)
            sec["prod1_equal"] += int(e1)
            sec["choice_equal"] += int(e2)
            if not (e1 and e2):
                sec["diff"].append([i, a1["text"], r1["text"]])
    P(f"  Reported beside (no rule): Run 43's own Described rows under IX|WS (Run 43's batches) against the same runs: prod1 code and text equal "
      f"{sec['prod1_equal']} of {sec['n']}, choice flip equal {sec['choice_equal']} of {sec['n']}" + (f"; differ {sec['diff'][:6]}" if sec["diff"] else ""))
    S["anchor_main_rows"] = sec
    P()

    # ------------------------------------------------------------------------------------------------ gate
    def npok(i, r):
        return (C.get(i, {}).get(f"prod{r}|Np") or {}).get("code") == "fBp"

    KEEP: dict = {}
    DROP: dict = {}

    def keep(reader, i, why):
        if why is None:
            KEEP.setdefault(reader, []).append(i)
        else:
            DROP.setdefault(reader, []).append([i, why])

    for i in ids:
        c = C.get(i, {})
        for pt in PT:
            for r in (1, 2, 3):
                x = c.get(f"prod{r}|{pt}")
                npx = c.get(f"prod{r}|Np") or {}
                why = None
                if x is None:
                    why = "no clean record"
                elif x["code"] != "fB":
                    why = f"clean {pt} {x['code']} {x['text']!r}"
                elif npx.get("code") != "fBp":
                    why = f"alternative named {npx.get('code')} {npx.get('text')!r}"
                keep(f"prod{r}|{pt}", i, why)
        for pt in ("D", "N"):
            for base in ("ch", "yn"):
                x = c.get(f"{base}|{pt}")
                why = None
                if x is None:
                    why = "no clean record"
                elif not (x["z"][0] > 0 > x["z"][1]):
                    why = f"clean z {x['z']}" + (f" {x.get('ans')}" if base == "yn" else "")
                elif not npok(i, 1):
                    why = f"alternative named prod1 {(c.get('prod1|Np') or {}).get('code')} {(c.get('prod1|Np') or {}).get('text')!r}"
                keep(f"{base}|{pt}", i, why)
        x = c.get("br|D")
        keep("br|D", i, None if x and x["code"] == "B" else f"clean {x and x['code']} {x and x['text']!r}")
        x = c.get("let|D")
        lets = list((toks.get(i) or {}).keys())
        same = len(lets) < 2
        keep("let|D", i, "same first letter" if same else (None if x and x["code"] == "B" else f"clean {x and x['code']} {x and x['text']!r}"))
    P("KEPT (gate on the clean model; free answers also need the alternative-named answer f(B'); choice and yes or no need z0 > 0 > z1 and the "
      "alternative-named relation 1 answer)")
    for rd in sorted(set(KEEP) | set(DROP)):
        P(f"  {rd:10s} kept {len(KEEP.get(rd, [])):3d} of {len(ids)}; dropped {len(DROP.get(rd, []))}")
    S["kept"] = {k: v for k, v in KEEP.items()}
    S["dropped"] = DROP
    P()

    # ------------------------------------------------------------------------------------------------ per-unit flips and scores
    def unit_vals(arm: str, reader: str, i: str):
        """(flip, score) of the reader for item i under arm ('clean' for the clean pass); reader like prod2|N, ch|D, yn|N, br|D, let|D"""
        recs = C if arm == "clean" else (A.get(arm) or {})
        x = (recs.get(i) or {}).get(reader)
        if x is None:
            return np.nan, np.nan
        if "z" in x:
            s = 0.5 * (-x["z"][0] + x["z"][1])
            return float(s > 0), s
        code_alt = "fBp" if reader.startswith("prod") else "Bp"
        lo = x.get("lo")
        return float(x["code"] == code_alt), (float(lo) if lo is not None else np.nan)

    def stats(arm: str, units):
        """units [(item, reader)] -> flip rate CI, closure CI, n"""
        U = [u for u in units if fin(unit_vals(arm, u[1], u[0])[0])]
        if not U:
            return {"flip": None, "closure": None, "n": 0, "n_items": 0}
        bt = IBoot(U)

        def flip(us):
            return mean_([unit_vals(arm, u[1], u[0])[0] for u in us])

        def clo(us):
            a_ = [(unit_vals(arm, u[1], u[0])[1], unit_vals("clean", u[1], u[0])[1]) for u in us]
            a_ = [(x, y) for x, y in a_ if fin(x) and fin(y)]
            if not a_:
                return np.nan
            num = np.mean([x - y for x, y in a_])
            den = np.mean([-y for _, y in a_])
            return float(num / den) if den > 0 else np.nan

        fr, cl = bt.ci(flip), bt.ci(clo)
        return {"flip": fr, "closure": cl, "n": len(U), "n_items": len(bt.items)}

    def units_of(reader: str, ids_=None):
        return [(i, reader) for i in (KEEP.get(reader, []) if ids_ is None else [x for x in KEEP.get(reader, []) if x in ids_])]

    def fmt(st):
        if not st or not st.get("n"):
            return "--"
        return f"{civ(st['flip'])} clo {f3(st['closure']['point'])} (n {st['n']})"

    # ------------------------------------------------------------------------------------------------ guard
    g = stats("IX|WS", units_of("prod1|D"))
    gv = g["flip"]["point"] if g.get("flip") else np.nan
    guard_ok = fin(gv) and gv >= GUARD - EPS and g["n"] >= MIN_ITEMS
    P(f"GUARD. Described free answer, relation 1, IX|WS flip on kept items: {fmt(g)} -> {'PASSES (>= 0.60)' if guard_ok else 'FAILS: the run is UNREADABLE'}"
      + ("" if g["n"] >= MIN_ITEMS else f" (fewer than {MIN_ITEMS} kept items)"))
    S["guard"] = {"stats": g, "passes": bool(guard_ok)}
    P()

    # ------------------------------------------------------------------------------------------------ table
    P("TABLE. The intermediate's exchange (IX): flip rate [95% CI], closure, n kept, per reader x prompt type x band (kept units of that reader and type)")
    T: dict = {}
    readers = [("prod1", PT), ("prod2", PT), ("prod3", PT), ("prod (pooled r)", PT), ("ch", ("D", "N")), ("yn", ("D", "N")), ("br", ("D",)), ("let", ("D",))]
    for band in BANDS:
        arm = f"IX|{band}"
        P(f"  {arm}" + ("" if arm in A else "  (arm missing)"))
        for rd, pts in readers:
            cells = []
            for pt in pts:
                if rd.startswith("prod (pooled"):
                    us = [u for r in (1, 2, 3) for u in units_of(f"prod{r}|{pt}")]
                    key = f"prod|{pt}"
                else:
                    us = units_of(f"{rd}|{pt}")
                    key = f"{rd}|{pt}"
                st = stats(arm, us)
                T[f"{arm}|{key}"] = st
                cells.append(f"{pt}: {fmt(st)}")
            P(f"    {rd:16s} " + " | ".join(cells))
    S["table"] = T
    P()

    # ------------------------------------------------------------------------------------------------ readings
    P("PRE-REGISTERED READINGS (band WS, arm IX|WS)")
    # Reading 1
    both = [(i, r) for r in (1, 2, 3) for i in ids if i in KEEP.get(f"prod{r}|D", []) and i in KEEP.get(f"prod{r}|N", [])]
    r1u = [(i, r) for i, r in both]

    def fl(arm, i, rd):
        return unit_vals(arm, rd, i)[0]

    R1 = {"n_units": len(r1u), "n_items": len({u[0] for u in r1u})}
    if r1u:
        bt = IBoot(r1u)
        R1["F_desc"] = bt.ci(lambda us: mean_([fl("IX|WS", u[0], f"prod{u[1]}|D") for u in us]))
        R1["F_name"] = bt.ci(lambda us: mean_([fl("IX|WS", u[0], f"prod{u[1]}|N") for u in us]))
        R1["d"] = bt.ci(lambda us: mean_([fl("IX|WS", u[0], f"prod{u[1]}|D") - fl("IX|WS", u[0], f"prod{u[1]}|N") for u in us]))
    lab1, conf1 = UNR, None
    if guard_ok and R1["n_units"] >= MIN_UNITS and R1["n_items"] >= MIN_ITEMS and fin((R1.get("d") or {}).get("point")):
        Fn, dd = R1["F_name"]["point"], R1["d"]
        ovr = Fn >= 0.60 - EPS and dd["point"] <= 0.15 + EPS and fin(dd["hi"]) and dd["hi"] < 0.30
        spec = dd["point"] >= 0.30 - EPS and fin(dd["lo"]) and dd["lo"] > 0.15
        lab1 = R1_OVR if ovr else R1_SPEC if spec else PAR
        conf1 = "both OVERRIDES and SPECIFIC hold; the first written is taken" if (ovr and spec) else None
    R1["label"] = lab1
    P(f"  Reading 1 (named against described; free answers pooled over relations, item-relations kept on both D and N: {R1['n_units']} units, "
      f"{R1['n_items']} items)")
    P(f"    F_desc {civ(R1.get('F_desc'))}; F_name {civ(R1.get('F_name'))}; d = F_desc - F_name {civ(R1.get('d'))}")
    P(f"    -> {lab1}" + (f" ({conf1})" if conf1 else ""))
    # Reading 2
    R2 = {}
    for r in (1, 2, 3):
        st = stats("IX|WS", units_of(f"prod{r}|D"))
        R2[f"F{r}"] = st
    Fs = [R2[f"F{r}"]["flip"]["point"] if R2[f"F{r}"].get("flip") else np.nan for r in (1, 2, 3)]
    n2 = sum(R2[f"F{r}"]["n"] for r in (1, 2, 3))
    lab2 = UNR
    if guard_ok and n2 >= MIN_UNITS and all(R2[f"F{r}"]["n"] >= MIN_ITEMS for r in (1, 2, 3)) and all(fin(x) for x in Fs):
        lo_, hi_ = min(Fs), max(Fs)
        every = lo_ >= 0.60 - EPS and hi_ - lo_ <= 0.20 + EPS
        tied = lo_ <= 0.5 * hi_ + EPS
        lab2 = R2_EVERY if every else R2_TIED if tied else PAR
    R2["label"] = lab2
    P(f"  Reading 2 (across questions; Described free answers, kept per relation)")
    P(f"    F1 {fmt(R2['F1'])}; F2 {fmt(R2['F2'])}; F3 {fmt(R2['F3'])}")
    P(f"    -> {lab2}")
    # Reading 3
    r3i = [i for i in KEEP.get("yn|D", []) if i in KEEP.get("prod1|D", [])]
    R3 = {"n_items": len(r3i)}
    if r3i:
        R3["yn"] = stats("IX|WS", [(i, "yn|D") for i in r3i])
        R3["free"] = stats("IX|WS", [(i, "prod1|D") for i in r3i])
    lab3, conf3 = UNR, None
    if guard_ok and len(r3i) >= MIN_UNITS and R3.get("yn", {}).get("flip"):
        fy, cy = R3["yn"]["flip"]["point"], R3["yn"]["closure"]["point"]
        ff, cf = R3["free"]["flip"]["point"], R3["free"]["closure"]["point"]
        fol = fin(fy) and fin(ff) and fy >= 0.5 * ff - EPS
        nt = fin(fy) and fin(cy) and fin(cf) and fy <= 0.15 + EPS and cy <= 0.5 * cf + EPS
        lab3 = R3_FOL if fol else R3_NOT if nt else PAR
        conf3 = "both FOLLOWS and DOES NOT FOLLOW hold; the first written is taken" if (fol and nt) else None
    R3["label"] = lab3
    P(f"  Reading 3 (yes or no, relation 1, Described; items kept for both the yes or no reader and the free answer: {len(r3i)})")
    P(f"    yes or no: flip {fmt(R3.get('yn'))}; free answer on the same items: flip {fmt(R3.get('free'))}")
    P(f"    -> {lab3}" + (f" ({conf3})" if conf3 else ""))
    # credence
    if lab1 == R1_SPEC and lab2 == R2_EVERY and lab3 == R3_FOL:
        H, why = 0.65, "SPECIFIC TO INFERRED, EVERY QUESTION, CHECK FOLLOWS"
    elif lab1 == R1_SPEC and lab2 == R2_EVERY and lab3 in (R3_NOT, PAR):
        H, why = 0.45, "SPECIFIC TO INFERRED, EVERY QUESTION, the check does not follow or is partial"
    elif lab1 == R1_OVR:
        H, why = 0.22, "OVERRIDES THE NAME, whatever else"
    elif lab2 == R2_TIED:
        H, why = 0.15, "TIED TO SOME QUESTIONS, whatever else"
    else:
        H, why = PRIOR, "any other combination (unchanged)"
    P(f"  CREDENCE H (the intermediate's two lens coordinates are what the model relies on to carry an inferred entity to whatever is asked next): "
      f"{PRIOR:.2f} -> {H:.2f} ({why}; Reading 1 {lab1}, Reading 2 {lab2}, Reading 3 {lab3}" + ("" if guard_ok else "; guard failed: run UNREADABLE") + ")")
    S["readings"] = {"R1": R1, "R2": R2, "R3": R3, "H": H, "H_branch": why}
    P()

    # ------------------------------------------------------------------------------------------------ reported without a rule
    P("REPORTED WITHOUT A RULE")
    # DN
    P("  Described and named (DN), IX by band: free answers per relation and pooled (kept on DN); beside D and N on the units kept for all three types")
    for band in BANDS:
        arm = f"IX|{band}"
        cells = [f"r{r} {fmt(stats(arm, units_of(f'prod{r}|DN')))}" for r in (1, 2, 3)]
        P(f"    {arm} DN: " + "; ".join(cells))
        u3 = [(i, r) for r in (1, 2, 3) for i in ids if all(i in KEEP.get(f"prod{r}|{pt}", []) for pt in PT)]
        cc = [f"{pt} {fmt(stats(arm, [(i, f'prod{r}|{pt}') for i, r in u3]))}" for pt in PT]
        P(f"    {arm} pooled on units kept for D, N and DN ({len(u3)}): " + "; ".join(cc))
    # early vs late, IX and AX
    P("  EARLY against LATE against WS, free answers pooled over relations (kept per type); IX = the intermediate's exchange, AX = the answer exchange "
      "(units with a one-token form for both answers)")
    axok = set(d.get("ax_tokens", {}).keys())
    for pt in ("D", "N"):
        us = [(i, f"prod{r}|{pt}") for r in (1, 2, 3) for i in KEEP.get(f"prod{r}|{pt}", []) if f"{i}|{r}" in axok]
        for fam in ("IX", "AX"):
            P(f"    {fam} {pt} ({len(us)} units): " + "; ".join(f"{b} {fmt(stats(f'{fam}|{b}', us))}" for b in BANDS))
        for r in (1, 2, 3):
            ur = [u for u in us if u[1] == f"prod{r}|{pt}"]
            P(f"      relation {r}: IX " + ", ".join(f"{b} {f3((stats(f'IX|{b}', ur).get('flip') or {}).get('point'))}" for b in BANDS)
              + "; AX " + ", ".join(f"{b} {f3((stats(f'AX|{b}', ur).get('flip') or {}).get('point'))}" for b in BANDS) + f" (n {len(ur)})")
    P(f"    AX left out (no one-token form or same token): {d.get('ax_dropped')}")
    # coordinates after the early swap
    P("  Coordinates after the EARLY swap (nothing edited from layer 40 on), prod rows of kept units: mean c_B, c_B' clean -> EARLY, and the share of "
      "units where c_B' > c_B (clean, EARLY)")
    CO = d.get("coords") or {}
    rows43 = d.get("rows43") or {}
    keymap = {(v["item"], f"{v['name']}|{v['ptype']}"): k for k, v in rows43.items()}
    for pt in PT:
        ks = [keymap.get((i, f"prod{r}|{pt}")) for r in (1, 2, 3) for i in KEEP.get(f"prod{r}|{pt}", [])]
        ks = [k for k in ks if k and k in (CO.get("clean") or {}) and k in (CO.get("IX|EARLY") or {})]
        for pi, pname in ((0, "last filler token"), (1, "final position")):
            cells = []
            for l in COORD_L:
                c0 = [CO["clean"][k][l][pi] for k in ks if l in CO["clean"][k]]
                c1 = [CO["IX|EARLY"][k][l][pi] for k in ks if l in CO["IX|EARLY"][k]]
                if not c0 or not c1:
                    continue
                cells.append(f"L{l} {np.mean([x[0] for x in c0]):+.2f}/{np.mean([x[1] for x in c0]):+.2f} -> {np.mean([x[0] for x in c1]):+.2f}/"
                             f"{np.mean([x[1] for x in c1]):+.2f} share {np.mean([x[1] > x[0] for x in c0]):.2f}->{np.mean([x[1] > x[0] for x in c1]):.2f}")
            P(f"    {pt} {pname} (n {len(ks)}): " + "; ".join(cells))
    # categories and relations, cosine split
    P("  Reading 2 by category and relation (Described, IX|WS, kept units): flip rate (n)")
    for cg in sorted(set(cat.values())):
        cells = []
        for r in (1, 2, 3):
            st = stats("IX|WS", [(i, f"prod{r}|D") for i in KEEP.get(f"prod{r}|D", []) if cat[i] == cg])
            cells.append(f"r{r} {f3((st.get('flip') or {}).get('point'))} ({st['n']})")
        P(f"    {cg:8s} " + "; ".join(cells))
    cos = d.get("cos32") or {}
    cu = [(i, r, cos[f"{i}|{r}"]) for r in (1, 2, 3) for i in KEEP.get(f"prod{r}|D", []) if f"{i}|{r}" in cos]
    if cu:
        med = float(np.median([c for _, _, c in cu]))
        hi_ = [(i, f"prod{r}|D") for i, r, c in cu if c > med]
        lo_ = [(i, f"prod{r}|D") for i, r, c in cu if c <= med]
        P(f"  Cosine at layer 32 between v_B' - v_B and a_f(B') - a_f(B) (raw lens rows): median {med:+.3f} over {len(cu)} kept Described units; IX|WS "
          f"flip higher half {fmt(stats('IX|WS', hi_))}; lower half {fmt(stats('IX|WS', lo_))}")
        S["cos_split"] = {"median": med, "high": stats("IX|WS", hi_), "low": stats("IX|WS", lo_)}
    # answer part and remainder
    P("  Answer part (APART) and remainder (AREM) of the intermediate's WS edit, each alone, beside the full exchange (IX|WS), on kept units with "
      "answer forms; and the shares of the full exchange's flips also flipped by the answer part alone, by the remainder alone, by neither")
    fok = set((d.get("forms") or {}).keys())
    for pt in ("D", "N"):
        for r in (1, 2, 3, None):
            us = [(i, f"prod{rr}|{pt}") for rr in ((1, 2, 3) if r is None else (r,)) for i in KEEP.get(f"prod{rr}|{pt}", []) if f"{i}|{rr}" in fok]
            full = [u for u in us if fl("IX|WS", u[0], u[1]) == 1.0]
            sa = mean_([fl("APART|WS", u[0], u[1]) for u in full]) if full else np.nan
            sr = mean_([fl("AREM|WS", u[0], u[1]) for u in full]) if full else np.nan
            sn = mean_([float(fl("APART|WS", u[0], u[1]) != 1.0 and fl("AREM|WS", u[0], u[1]) != 1.0) for u in full]) if full else np.nan
            P(f"    {pt} {'pooled' if r is None else 'r' + str(r)} (n {len(us)}): full {fmt(stats('IX|WS', us))}; answer part {fmt(stats('APART|WS', us))}; "
              f"remainder {fmt(stats('AREM|WS', us))}; of {len(full)} full flips: part {f3(sa)}, remainder {f3(sr)}, neither {f3(sn)}")
    dgA = (d.get("diag") or {}).get("APART|WS") or {}
    if dgA:
        sh = [v[0] for x in dgA.values() for v in x.values()]
        cm = [v[1] for x in dgA.values() for v in x.values()]
        pm = [v[4] for x in dgA.values() for v in x.values()]
        P(f"    answer part's share of the edit energy (mean over rows and layers, step 0) {np.mean(sh):.4f}; largest |cos(remainder, answer form row)| "
          f"{max(cm):.1e}; largest |PX edit (this run) - Run 30 px_fn edit| {max(pm):.1e}")
    P(f"    item-relations without any one-token answer form (left out): {d.get('no_forms')}")
    # choice named vs described
    P("  Lettered choice (relation 1), Named against Described, by band: " + "; ".join(
        f"{b}: D {fmt(stats(f'IX|{b}', units_of('ch|D')))}, N {fmt(stats(f'IX|{b}', units_of('ch|N')))}" for b in BANDS))
    P("  Yes or no (relation 1), Named against Described, by band: " + "; ".join(
        f"{b}: D {fmt(stats(f'IX|{b}', units_of('yn|D')))}, N {fmt(stats(f'IX|{b}', units_of('yn|N')))}" for b in BANDS))
    # LL
    P("  Logit-lens exchange at equal norm (LL|WS), free answers pooled over relations, kept units: " + "; ".join(
        f"{pt} {fmt(stats('LL|WS', [(i, f'prod{r}|{pt}') for r in (1, 2, 3) for i in KEEP.get(f'prod{r}|{pt}', [])]))}" for pt in ("D", "N")))
    # edit norms
    P("  Edit norm over activation norm (mean ||delta||/||h|| over rows and edited positions, step 0), by arm, prompt type and layer "
      "(layers 24, 28, ..., 56, 59)")
    EF = d.get("eff") or {}
    for arm, ef in EF.items():
        for pt in PT:
            ks = [k for k, v in rows43.items() if v["ptype"] == pt and k in ef]
            if not ks:
                continue
            cells = []
            for l in ("24", "28", "32", "36", "40", "44", "48", "52", "56", "59"):
                v = [ef[k]["rr"][l] for k in ks if l in ef[k]["rr"]]
                if v:
                    cells.append(f"{l}:{np.mean(v):.3f}")
            P(f"    {arm:9s} {pt:2s} (rows {len(ks)}) " + " ".join(cells))
    P("  Edited positions per prompt type at step 0 (IX|WS): mean [min, max] by reader kind")
    ef = EF.get("IX|WS") or {}
    for pt in PT:
        for kind in ("fprod", "fch", "fyn", "fbr", "flet"):
            v = [ef[k]["n"] for k, x in rows43.items() if x["ptype"] == pt and x["kind"] == kind and k in ef and isinstance(ef[k]["n"], int)]
            if v:
                P(f"    {pt:2s} {kind:5s} {np.mean(v):.1f} [{min(v)}, {max(v)}] (rows {len(v)})")
    nonconst = [k for k, x in ef.items() if not isinstance(x["n"], int)]
    if nonconst:
        P(f"    rows whose edited-position count differs across layers: {nonconst[:10]}")
    P("  Kept item-relations per reading and why each dropped one was dropped")
    P(f"    Reading 1 units (kept on D and N): {sorted(f'{i}|{r}' for i, r in r1u)}")
    for r in (1, 2, 3):
        P(f"    Reading 2 r{r} kept: {sorted(KEEP.get(f'prod{r}|D', []))}")
    P(f"    Reading 3 items: {sorted(r3i)}")
    for rd in sorted(DROP):
        P(f"    dropped {rd}: " + "; ".join(f"{i}: {w}" for i, w in DROP[rd]))
    P()

    # ------------------------------------------------------------------------------------------------ smoke / any stage: examples
    if stage != "run":
        P("EXAMPLES (prompts, mask start, edited positions under IX|WS, clean and edited answers per arm)")
        for i, ex in (d.get("examples") or {}).items():
            for nm_, txt in ex.items():
                k = keymap.get((i, nm_))
                v = rows43.get(k, {})
                n_e = (EF.get("IX|WS") or {}).get(k, {}).get("n")
                P(f"  {i} {nm_}: mask from token {v.get('fill0')} {v.get('fill0_tok')!r}; filler tokens {v.get('n_fill')}; tokens {v.get('n_ids')}; "
                  f"candidates {v.get('cand_tok')}; edited at step 0 (IX|WS) {n_e}")
                P(f"      {txt!r}")
            for arm in ["clean"] + list(A):
                recs = C if arm == "clean" else A[arm]
                rec = recs.get(i) or {}
                P(f"  {i} {arm}: " + "; ".join(f"{k}={(v.get('code'), v.get('text')) if 'code' in v else [round(z, 2) for z in v['z']]}" for k, v in sorted(rec.items())))
    out_t = res / f"{stem}.txt"
    out_j = res / f"{stem}.json"
    out_t.write_text("\n".join(L) + "\n")
    out_j.write_text(json.dumps(S, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
    print("\n".join(L))
    print(f"wrote {out_t} and {out_j}")


if __name__ == "__main__":
    main(sys.argv[1:])
