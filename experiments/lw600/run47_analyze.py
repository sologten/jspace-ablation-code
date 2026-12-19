"""lw600 Run 47 analysis (experiments/lw600/run47_probe.py, Gemma-3-27B-it). numpy only. The rules are LW600_prereg_run47.md's (binding).

usage:  /usr/bin/python3 experiments/lw600/run47_analyze.py [run|smoke|<stage>] [--res DIR] [--a FILE] [--out STEM]
reads   <res>/run47_parts/gemma27_<stage>.json (or --a); <res>/run47_spend.json if present
writes  <res>/run47_summary.{txt,json} (run47_<stage>_summary.* for other stages)

Reused unchanged from run45_analyze.py (imported): IBoot (item bootstrap, 2000 draws, seed 45, 95% percentile), prop_flip, prop_closure,
prop_changed, label_r1 (Run 45's PROP labels and thresholds) and the label strings.
Gate (Run 43's, on this run's clean2 pass): free answer prod1|T kept if the clean code is f(B) and the alternative-named prompt prod1|Np
answers f(B'); naming br|D kept if the clean code is B; first letter let|D kept if the clean code is B and the two names' first letters differ;
yes or no yn|D and lettered choice ch|D kept if clean z0 > 0 > z1 and prod1|Np answers f(B'). Flip: free answer code f(B'); naming and letter
code B'; yes or no and choice 0.5 (-z0 + z1) > 0.
PROP: Run 45's units, chosen in the run from clean1; DIFF unit flip, AGREE unit changed; F = plain average of F_yn and F_ny; closure.
Rules (pre-registration):
  mechanical  clamp error below 1e-4 at edited positions in every arm; at least 40 usable items (fewer: everything UNREADABLE); every step ran
              without an error (an arm that did not run is a mechanical failure)
  guard       the described free answer (prod1|D) is kept for at least 30 items and flips at least 0.50 under IX|WS; otherwise every reading
              is UNREADABLE
  Reading 1   flip rates (free answer D and N, naming, first letter) with intervals; no label beyond the guard
  Reading 2   PROP types D and N: readable if at least 25 items give a DIFF unit of that type and there are at least 15 DIFF units of that
              type in each direction; label_r1 (FOLLOW, SHIFT, DO NOT FOLLOW, PARTIAL, checked in that order)
  Reading 3   REPLICATES: free answer D >= 0.60 and PROP D (F), yes or no on the answer and lettered choice each <= 0.25.
              DOES NOT REPLICATE: PROP D (F) >= 0.50 or the yes or no on the answer >= 0.50. Otherwise PARTIAL. A value that cannot be
              computed (PROP D unreadable, or no kept unit) cannot satisfy a condition; if then neither label can be decided while the
              other values would allow it, the reading is UNREADABLE (implementation choice, stated: see reading3()).
  Credence    T before 0.55; REPLICATES 0.85, DOES NOT REPLICATE 0.15, PARTIAL 0.50, UNREADABLE unchanged.
"At least" / "at most" inclusive (1e-12 tolerance).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run45_analyze as A45  # noqa: E402

IBoot, civ, fin, f2, mean_ = A45.IBoot, A45.civ, A45.fin, A45.f2, A45.mean_
prop_flip, prop_closure, prop_changed, label_r1 = A45.prop_flip, A45.prop_closure, A45.prop_changed, A45.label_r1
R1_FOL, R1_SHIFT, R1_NOT, PAR, UNR = A45.R1_FOL, A45.R1_SHIFT, A45.R1_NOT, A45.PAR, A45.UNR
EPS = 1e-12
VALID_MASS = 0.5
ARMS = ("IX|WS", "IX|EARLY", "IX|LATE", "IX2|WS")
DIRS = ("yn", "ny", "ay", "an")
ANC = ("prod1|D", "prod1|N", "br|D", "let|D", "yn|D", "ch|D")
ANC_NAME = {"prod1|D": "free answer D", "prod1|N": "free answer N", "br|D": "naming D", "let|D": "first letter D", "yn|D": "yes/no on answer D",
            "ch|D": "lettered choice D"}
MIN_USABLE, GUARD_N, GUARD_FLIP = 40, 30, 0.50
PROP_ITEMS, PROP_DIR = 25, 15
CLAMP_MAX = 1e-4
REP, NOTREP = "THE SPLIT REPLICATES", "THE SPLIT DOES NOT REPLICATE"
PRIOR = 0.55
CRED = {REP: 0.85, NOTREP: 0.15, PAR: 0.50}
CAP_USD = 4.00


def _opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


# ------------------------------------------------------------------------------------------------ pure rules (run47_cputest.py tests them)
def guard(n_kept: int, flip) -> bool:
    return n_kept >= GUARD_N and fin(flip) and flip >= GUARD_FLIP - EPS


def prop_readable(n_items_diff: int, n_yn: int, n_ny: int) -> bool:
    return n_items_diff >= PROP_ITEMS and n_yn >= PROP_DIR and n_ny >= PROP_DIR


def reading2(guard_ok: bool, readable: bool, F, Fyn, Fny) -> str:
    if not (guard_ok and readable):
        return UNR
    return label_r1(F, Fyn, Fny)


def reading3(guard_ok: bool, fa, propD, yn, ch) -> str:
    """fa: described free answer flip; propD: PROP type D F (nan if PROP D is unreadable); yn, ch: flips (nan if no kept unit)"""
    if not guard_ok:
        return UNR
    if fin(fa) and fin(propD) and fin(yn) and fin(ch) and fa >= 0.60 - EPS and propD <= 0.25 + EPS and yn <= 0.25 + EPS and ch <= 0.25 + EPS:
        return REP
    if (fin(propD) and propD >= 0.50 - EPS) or (fin(yn) and yn >= 0.50 - EPS):
        return NOTREP
    # neither label holds; PARTIAL needs every value, else the reading cannot be decided
    if not all(fin(x) for x in (fa, propD, yn, ch)):
        return UNR
    return PAR


def credence(r3: str):
    if r3 in CRED:
        return CRED[r3]
    return PRIOR


def mech_ok_of(clamp: dict, n_usable: int, arms_run: list, errors: dict) -> dict:
    c_ok = all(fin(clamp.get(a)) and clamp[a] < CLAMP_MAX for a in ARMS if a in arms_run)
    return {"clamp": c_ok, "usable": n_usable >= MIN_USABLE, "arms": all(a in arms_run for a in ARMS), "errors": not errors,
            "ok": bool(c_ok and n_usable >= MIN_USABLE and all(a in arms_run for a in ARMS) and not errors)}


# ------------------------------------------------------------------------------------------------ main
def main(argv) -> None:
    stage = argv[0] if argv and not argv[0].startswith("--") else "run"
    res = Path(_opt(argv, "--res", str(WS / "results" / "lw600")))
    fa = Path(_opt(argv, "--a", str(res / "run47_parts" / f"gemma27_{stage}.json")))
    stem = _opt(argv, "--out", "run47_summary" if stage == "run" else f"run47_{stage}_summary")
    d = json.loads(fa.read_text())
    L: list = []
    S: dict = {"stage": stage, "file": str(fa)}

    def P(s=""):
        L.append(s)

    ids = d["ids"]
    cat = {i: d["groups"][i][1] for i in ids}
    bank = d["bank"]
    C1 = d.get("clean1") or {}
    C2 = d.get("clean2") or {}
    A = d.get("conds") or {}
    U = d.get("units") or {}
    rows = d.get("rows47") or {}
    P(f"lw600 Run 47 summary ({stage}); results file {fa.name}; model {d.get('model_id')} lens {d.get('lens_rev')}")
    sec = d.get("seconds", {})
    P(f"Container time: wall {d.get('wall_s', 0) / 60:.1f} min (model load {d.get('load_s', 0):.0f} s); steps "
      f"{ {k: round(v) for k, v in sec.items() if not isinstance(v, dict)} } arms { {k: round(v) for k, v in (sec.get('conds') or {}).items()} }; "
      f"peak GPU {max((d.get('mem_gb') or {0: 0}).values())} GB")
    P(f"Skipped steps: {d.get('skipped') or 'none'}; errors: {list((d.get('errors') or {}).keys()) or 'none'}; done {d.get('done')}")
    sp = res / "run47_spend.json"
    if sp.exists():
        try:
            last = json.loads(sp.read_text())["checks"][-1]
            P(f"Spend from billing (modal billing report, app lw600-r47, UTC days {last['periods']}): ${last['run47_usd']:.2f} at {last['utc']} "
              f"(cap ${CAP_USD:.2f})")
            S["spend"] = last
        except Exception as e:  # noqa: BLE001
            P(f"Spend file unreadable: {e!r}")
    P(f"Usd estimate in the container (wall x $3.95/h): {d.get('usd_est', 0):.2f}")
    ll = d.get("lens_layers")
    P(f"Lens layers {ll}; bands used {d.get('bands')}; " + (f"BANDS CUT to the lens's layers, missing {d['band_missing']}" if d.get("band_missing")
                                                            else "no band cut (the lens covers every band layer)"))
    P()

    # ------------------------------------------------------------------------------------------------ items
    unus = d.get("unusable") or []
    P(f"ITEMS: usable {len(ids)} of {len(d.get('ids_requested') or ids)} requested; unusable (skipped, not single tokens): {unus or 'none'}")
    if d.get("c_fallback"):
        P(f"  control entities C/C' not single tokens (first token stands in; unused by every arm): {d['c_fallback']}")
    P(f"  usable items: {', '.join(ids)}")
    S["usable"] = ids
    S["unusable"] = unus
    P()

    # ------------------------------------------------------------------------------------------------ mechanical checks
    P("MECHANICAL CHECKS")
    ce = d.get("clamp_err_max") or {}
    arms_run = [a for a in ARMS if a in A]
    M = mech_ok_of(ce, len(ids), arms_run, d.get("errors") or {})
    P(f"  (a) clamp error (relative, max over rows, layers, positions) by arm: { {a: f'{v:.2e}' for a, v in ce.items()} } -> "
      f"{'ALL < 1e-4' if M['clamp'] else 'FAILS'}")
    for a, v in (d.get("clamp_err_layer") or {}).items():
        worst = sorted(v.items(), key=lambda t: -t[1])[:3]
        P(f"      {a}: largest by layer {[(l, f'{x:.1e}') for l, x in worst]}")
    P(f"  (b) usable items {len(ids)} (needs >= {MIN_USABLE}) -> {'OK' if M['usable'] else 'FEWER THAN 40: UNREADABLE'}")
    P(f"  (c) arms run {arms_run} of {list(ARMS)}; step errors {list((d.get('errors') or {}).keys()) or 'none'} -> "
      f"{'OK' if (M['arms'] and M['errors']) else 'FAILS'}")
    bad_n, bad_n1, n_rows = [], [], 0
    for arm in arms_run:
        for k, v in ((d.get("eff") or {}).get(arm) or {}).items():
            r = rows[k]
            want = r["n_ids"] - r["fill0"] - len(r["cand_tok"])
            n_rows += 1
            if v["n"] != want:
                bad_n.append([arm, r["item"], r["name"], v["n"], want])
            n1 = ((d.get("n1") or {}).get(arm) or {}).get(k)
            if n1 is not None and n1[0] != want + (n1[1] - r["n_ids"]):
                bad_n1.append([arm, r["item"], r["name"], n1, want])
    P(f"  (d) edited positions = tokens from the first slot token to the end minus stated or listed candidates, step 0 ({n_rows} row-arms): "
      f"{'OK' if not bad_n else 'differs ' + str(bad_n[:4])}; step 1 (one generated position more): {'OK' if not bad_n1 else 'differs ' + str(bad_n1[:4])}")
    cand_rows = [r for r in rows.values() if r["name"] in ("yn0", "yn1", "ch0", "ch1")]
    cand_ok = all(r["cand_tok"] and min(r["cand_pos"]) > r["fill_last"] for r in cand_rows)
    P(f"  (e) candidate tokens present and after the slot on every yes/no and choice row ({len(cand_rows)} rows): {'OK' if cand_ok else 'FAILS'}")
    chk = (d.get("checks") or {}).get("a1_identity") or {}
    P(f"  (f) a = 1 equals Run 43's px_fn with Run 43's mask (largest |difference| over {chk.get('n_calls', 0)} edit calls): {chk.get('max_abs_diff')} "
      f"(reported)")
    mech_ok = M["ok"] and not bad_n and cand_ok
    P(f"  MECHANICAL: {'ALL CHECKS PASS' if mech_ok else 'MECHANICAL FAILURE (see above): stop and report'}")
    S["mech"] = {**M, "setN_bad": bad_n, "setN1_bad": bad_n1, "cand_ok": cand_ok, "a1_identity": chk, "clamp_by_arm": ce, "ok": bool(mech_ok)}
    P()

    # ------------------------------------------------------------------------------------------------ Run 43's gate
    def npok(i):
        return ((C2.get(i) or {}).get("prod1|Np") or {}).get("code") == "fBp"

    def keep(i: str, reader: str):
        c = C2.get(i) or {}
        x = c.get(reader)
        if x is None:
            return "no clean record"
        if reader in ("prod1|D", "prod1|N"):
            if x["code"] != "fB":
                return f"clean {x['code']} {x.get('text')!r}"
            return None if npok(i) else f"alternative named {(c.get('prod1|Np') or {}).get('code')} {(c.get('prod1|Np') or {}).get('text')!r}"
        if reader in ("yn|D", "ch|D"):
            if not (x["z"][0] > 0 > x["z"][1]):
                return f"clean z {x['z']}" + (f" {x.get('ans')}" if "ans" in x else "")
            return None if npok(i) else f"alternative named {(c.get('prod1|Np') or {}).get('code')} {(c.get('prod1|Np') or {}).get('text')!r}"
        if reader == "br|D":
            return None if x["code"] == "B" else f"clean {x['code']} {x.get('text')!r}"
        if reader == "let|D":
            lets = list(((d.get("token_ids") or {}).get("letters") or {}).get(i, {}).keys())
            if len(lets) < 2:
                return "same first letter"
            return None if x["code"] == "B" else f"clean {x['code']} {x.get('text')!r}"
        raise KeyError(reader)

    K = {r: [i for i in ids if keep(i, r) is None] for r in ANC}
    DROP = {r: [[i, keep(i, r)] for i in ids if keep(i, r) is not None] for r in ANC}

    def anc_val(recs: dict, i: str, reader: str):
        x = (recs.get(i) or {}).get(reader)
        if x is None:
            return np.nan
        if "z" in x:
            return float(0.5 * (-x["z"][0] + x["z"][1]) > 0)
        return float(x["code"] == ("fBp" if reader.startswith("prod") else "Bp"))

    def anc_stats(arm: str, reader: str, ids_=None):
        us = [(i,) for i in K[reader] if (ids_ is None or i in ids_)]
        us = [u for u in us if fin(anc_val(A.get(arm) or {}, u[0], reader))]
        if not us:
            return {"point": np.nan, "n_units": 0, "n_items": 0}
        return IBoot(us).ci(lambda uu: mean_([anc_val(A.get(arm) or {}, u[0], reader) for u in uu]))

    P("KEPT (Run 43's gate on Gemma's own clean pass, clean2)")
    for r in ANC:
        P(f"  {r:8s} {ANC_NAME[r]:20s} kept {len(K[r]):3d} of {len(ids)}; dropped {len(DROP[r])}: "
          + "; ".join(f"{i} ({w[:60]})" for i, w in DROP[r][:6]) + (" ..." if len(DROP[r]) > 6 else ""))
    S["kept"] = K
    S["dropped"] = DROP
    P()

    # ------------------------------------------------------------------------------------------------ PROP units
    def cz(i, j, pt):
        return C1[i]["props"][str(j)][pt]

    UNITS = []
    for i in ids:
        u = U.get(i) or {}
        for dr in DIRS:
            if u.get(dr) is not None:
                for pt in ("D", "N"):
                    UNITS.append((i, u[dr], dr, pt))
    cats = sorted({cat[i] for i in ids})
    P("PROP UNITS (chosen in the run from clean1 by Run 45's rule; one type D and one type N unit per kept property)")
    for c in cats:
        ii = [i for i in ids if cat[i] == c]
        P(f"  {c:8s} items {len(ii):2d}: " + ", ".join(f"{dr} {sum((U.get(i) or {}).get(dr) is not None for i in ii)}" for dr in DIRS))
    tot = {dr: sum((U.get(i) or {}).get(dr) is not None for i in ids) for dr in DIRS}
    P(f"  all      items {len(ids):2d}: " + ", ".join(f"{dr} {tot[dr]}" for dr in DIRS))
    sk = d.get("skips") or {}
    P(f"  properties skipped by the word-overlap rule: {sum(len(v) for v in sk.values())}")
    S["unit_counts"] = tot
    P()

    def unit_val(arm, u):
        i, j, dr, pt = u
        x = ((A.get(arm) or {}).get(i) or {}).get(f"C{j}|{pt}")
        if x is None:
            return np.nan, np.nan
        z, m = x
        zb = cz(i, j, pt)[0]
        za = cz(i, j, "Np")[0]
        if dr in ("yn", "ny"):
            return prop_flip(z, m, za), prop_closure(zb, z, za)
        return prop_changed(z, m, zb), np.nan

    def prop_stats(arm, pt, ids_=None):
        us = [u for u in UNITS if u[3] == pt and (ids_ is None or u[0] in ids_)]
        us = [u for u in us if fin(unit_val(arm, u)[0])]
        out = {"n": {dr: sum(u[2] == dr for u in us) for dr in DIRS}, "n_items_diff": len({u[0] for u in us if u[2] in ("yn", "ny")})}
        if not us:
            return out
        bt = IBoot(us)

        def rate(dr):
            return lambda uu: mean_([unit_val(arm, u)[0] for u in uu if u[2] == dr])

        def avg(a_, b_):
            return lambda uu: (rate(a_)(uu) + rate(b_)(uu)) / 2

        def clo(dr=None):
            return lambda uu: mean_([unit_val(arm, u)[1] for u in uu if u[2] in (("yn", "ny") if dr is None else (dr,))])

        out.update({"F_yn": bt.ci(rate("yn")), "F_ny": bt.ci(rate("ny")), "F": bt.ci(avg("yn", "ny")), "G_yes": bt.ci(rate("ay")),
                    "G_no": bt.ci(rate("an")), "G": bt.ci(avg("ay", "an")), "closure": bt.ci(clo()), "closure_yn": bt.ci(clo("yn")),
                    "closure_ny": bt.ci(clo("ny"))})
        return out

    def pt_(st, k):
        return (st.get(k) or {}).get("point", np.nan)

    def prop_line(st):
        if not st.get("F"):
            return f"-- (units {st.get('n')})"
        return (f"F {civ(st['F'])}; F_yn {civ(st['F_yn'])} (n {st['n']['yn']}); F_ny {civ(st['F_ny'])} (n {st['n']['ny']}); G_yes {civ(st['G_yes'])} "
                f"(n {st['n']['ay']}); G_no {civ(st['G_no'])} (n {st['n']['an']}); closure {civ(st['closure'])} "
                f"(yn {f2(pt_(st, 'closure_yn'))}, ny {f2(pt_(st, 'closure_ny'))})")

    def anc_line(arm):
        return "; ".join(f"{ANC_NAME[rd]} {civ(anc_stats(arm, rd))} (n {anc_stats(arm, rd).get('n_units', 0)})" for rd in ANC)

    # ------------------------------------------------------------------------------------------------ guard
    g_fa = anc_stats("IX|WS", "prod1|D")
    g_ok = guard(len(K["prod1|D"]), g_fa.get("point", np.nan)) and M["usable"]
    P(f"GUARD. Described free answer (prod1|D) kept {len(K['prod1|D'])} items (needs >= {GUARD_N}); flip under IX|WS {civ(g_fa)} "
      f"(n {g_fa.get('n_units', 0)}; needs >= {GUARD_FLIP:.2f}); usable items {len(ids)} (needs >= {MIN_USABLE}) -> "
      f"{'PASSES' if g_ok else 'FAILS: every reading is UNREADABLE'}")
    S["guard"] = {"kept": len(K["prod1|D"]), "flip": g_fa, "passes": bool(g_ok)}
    P()

    # ------------------------------------------------------------------------------------------------ readings
    P("PRE-REGISTERED READINGS")
    if not mech_ok:
        P("  NOTE: a mechanical check failed (see MECHANICAL CHECKS). The readings below are printed for the record only.")
    R = {}
    r1 = {rd: anc_stats("IX|WS", rd) for rd in ("prod1|D", "prod1|N", "br|D", "let|D")}
    P(f"  GUARD: {'PASSES' if g_ok else 'UNREADABLE'}")
    P(f"  Reading 1 (what is said, IX|WS): {'reported (no label beyond the guard)' if g_ok else UNR}")
    for rd, v in r1.items():
        P(f"    {ANC_NAME[rd]:16s} flip {civ(v)} (n {v.get('n_units', 0)})")
    R["reading1"] = {"label": "reported" if g_ok else UNR, "flips": r1}
    st2 = {pt: prop_stats("IX|WS", pt) for pt in ("D", "N")}
    labs = {}
    for pt in ("D", "N"):
        st = st2[pt]
        rd_ok = prop_readable(st["n_items_diff"], st["n"]["yn"], st["n"]["ny"])
        labs[pt] = reading2(g_ok, rd_ok, pt_(st, "F"), pt_(st, "F_yn"), pt_(st, "F_ny"))
        P(f"  Reading 2 (PROP, IX|WS), type {pt}: {labs[pt]}")
        P(f"    readable: items giving a DIFF unit {st['n_items_diff']} (needs >= {PROP_ITEMS}); DIFF units yes-to-no {st['n']['yn']}, no-to-yes "
          f"{st['n']['ny']} (needs >= {PROP_DIR} each) -> {'yes' if rd_ok else 'NO: UNREADABLE'}")
        P(f"    {prop_line(st)}")
        R.setdefault("reading2", {})[pt] = {"label": labs[pt], "readable": rd_ok, "stats": st}
    propD = pt_(st2["D"], "F") if R["reading2"]["D"]["readable"] else np.nan
    v_yn, v_ch = anc_stats("IX|WS", "yn|D"), anc_stats("IX|WS", "ch|D")
    r3 = reading3(g_ok, g_fa.get("point", np.nan), propD, v_yn.get("point", np.nan), v_ch.get("point", np.nan))
    P(f"  Reading 3 (the split): {r3}")
    P(f"    free answer D {civ(g_fa)} (REPLICATES needs >= 0.60); PROP D F {f2(propD)}; yes or no on the answer {civ(v_yn)} (n {v_yn.get('n_units', 0)}); "
      f"lettered choice {civ(v_ch)} (n {v_ch.get('n_units', 0)}) (REPLICATES needs each <= 0.25; DOES NOT REPLICATE: PROP D or yes/no >= 0.50)")
    R["reading3"] = {"label": r3, "free_answer_D": g_fa, "propD_F": propD, "yn": v_yn, "ch": v_ch}
    cr = credence(r3)
    P(f"  CREDENCE in T ('the split between what the swap makes the model say and what it makes it judge holds in a second model family'): "
      f"before {PRIOR:.2f}, after {cr:.2f} ({r3}{': unchanged' if r3 == UNR else ''})")
    R["credence"] = {"before": PRIOR, "after": cr}
    S["readings"] = R
    S["labels"] = {"guard": "PASSES" if g_ok else UNR, "reading1": R["reading1"]["label"], "reading2_D": labs["D"], "reading2_N": labs["N"],
                   "reading3": r3, "credence": cr}
    P()

    # ------------------------------------------------------------------------------------------------ reported without a rule
    P("REPORTED WITHOUT A RULE")
    P("  Every reader by arm (Run 43's gate from this run's clean pass):")
    T = {}
    for arm in ARMS:
        if arm not in A:
            P(f"  {arm}: not run")
            continue
        T[arm] = {"PROP": {pt: prop_stats(arm, pt) for pt in ("D", "N")}, "anchors": {rd: anc_stats(arm, rd) for rd in ANC}}
        P(f"  {arm}")
        for pt in ("D", "N"):
            P(f"    PROP {pt}: {prop_line(T[arm]['PROP'][pt])}")
        P(f"    {anc_line(arm)}")
    S["table"] = T
    P()
    P("  Summary of flip rates by arm (point estimates):")
    hdr = ["PROP F D", "PROP F N"] + [ANC_NAME[r] for r in ANC]
    for arm in T:
        vals = [pt_(T[arm]["PROP"]["D"], "F"), pt_(T[arm]["PROP"]["N"], "F")] + [T[arm]["anchors"][r].get("point", np.nan) for r in ANC]
        P(f"    {arm:9s} " + "; ".join(f"{h} {f2(v)}" for h, v in zip(hdr, vals)))
    P()
    P("  PROP by category (IX|WS):")
    for c in cats:
        ii = {i for i in ids if cat[i] == c}
        for pt in ("D", "N"):
            P(f"    {c:8s} {pt}: {prop_line(prop_stats('IX|WS', pt, ii))}")
    P()
    P("  Kept counts per reader: " + "; ".join(f"{ANC_NAME[r]} {len(K[r])}" for r in ANC) + f"; PROP units {tot}")
    P()
    P("  Edit norm over activation norm (mean over rows of the per-layer mean ||delta|| / ||h|| at the edited positions), by arm and layer:")
    for arm, v in (d.get("eff_layer") or {}).items():
        P(f"    {arm:9s} " + " ".join(f"{l}:{x:.3f}" for l, x in v.items()))
    S["eff_layer"] = d.get("eff_layer")
    P()
    P("  Clean answers (clean2) per item: free answer D / N / Np, naming, letter, yes/no z, choice z")
    for i in ids:
        c = C2.get(i) or {}

        def tx(k):
            x = c.get(k)
            return f"{x['code']}:{(x.get('text') or '').strip()[:18]!r}" if x else "-"

        def zz(k):
            x = c.get(k)
            return "/".join(f"{v:+.1f}" for v in x["z"]) if x else "-"
        P(f"    {i:26s} {tx('prod1|D')} {tx('prod1|N')} {tx('prod1|Np')} br {tx('br|D')} let {tx('let|D')} yn {zz('yn|D')} ch {zz('ch|D')}")
    P()
    P("  Clean PROP table (clean1): per property in bank order D/N/Np answer (y, n, ? invalid), class (D DIFF, A AGREE, . neither, s skipped)")
    for i in ids:
        cells = []
        for j in range(len(bank[cat[i]])):
            p = (C1.get(i) or {}).get("props", {}).get(str(j))
            if p is None:
                cells.append("s")
                continue
            a_ = "".join(("y" if p[pt][0] > 0 else "n") if p[pt][1] > VALID_MASS else "?" for pt in ("D", "N", "Np"))
            cl = {"DIFF": "D", "AGREE": "A"}.get((U.get(i) or {}).get("class", {}).get(str(j)), ".")
            mk = [dr for dr in DIRS if (U.get(i) or {}).get(dr) == j]
            cells.append(f"{a_}{cl}{('*' + mk[0]) if mk else ''}")
        P(f"    {i:26s} " + " ".join(f"{c_:9s}" for c_ in cells))
    S["clean1"] = C1
    S["units"] = U

    out_t, out_j = res / f"{stem}.txt", res / f"{stem}.json"
    out_t.write_text("\n".join(L) + "\n")
    out_j.write_text(json.dumps(S, default=lambda o: float(o) if isinstance(o, np.floating) else str(o), indent=1))
    print("\n".join(L[:90]))
    print(f"wrote {out_t} and {out_j}")


if __name__ == "__main__":
    main(sys.argv[1:])
